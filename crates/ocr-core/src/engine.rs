//! Warm pure-ONNX Runtime (`ort`) inference engine for:
//! - `PP-OCRv6` detection + multilingual recognition
//! - `metrika-labs/PP-OCRv6_medium_rec_cyrillic_onnx` (min width 640px, 1.5x horizontal scaling)
//! - Optional `PP-LCNet_x1_0_doc_ori` (0°/90°/180°/270°) & `PP-LCNet_x0_25_textline_ori` (0°/180°)

use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use image::{RgbImage, imageops};
use ort::environment::Environment;
use ort::ep::CPU;
#[cfg(windows)]
use ort::ep::directml::{DirectML, PerformancePreference};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use tracing::{debug, warn};

use crate::dict::{self, CharDict, DecodedToken, WordCandidate};
use crate::postprocess::{self, DetectedBox};
use crate::preprocess;
use crate::table::TableRecognizer;
use crate::{
    ExplicitLang, LanguageMode, ModelPaths, OcrConfig, OcrError, OcrOutput, OcrTimings, Quad,
    TextLine,
};

const CYRILLIC_ASPECT_SCALE: f32 = 1.0;
// `PP-OCRv6_medium_rec_cyrillic_onnx` drops characters when ink spans >~360px inside its
// 640px tensor; keep chunks <= 340px to preserve Ukrainian/Russian accuracy.
const CYRILLIC_CHUNK_TARGET_W: u32 = 340;

/// Process-wide ONNX Runtime environment: `ort` permits only one `Environment` per process,
/// so reloading `OcrEngine` after model switches in Settings must reuse it.
static ORT_ENV: Mutex<Option<Environment>> = Mutex::new(None);

pub struct OcrEngine {
    paths: ModelPaths,
    det_session: Session,
    rec_session: Session,
    dict: CharDict,
    cyr_session: Option<Session>,
    cyr_dict: Option<CharDict>,
    cyr_load_failed: bool,
    cyr_min_width: u32,
    doc_ori_session: Option<Session>,
    doc_ori_load_failed: bool,
    textline_ori_session: Option<Session>,
    textline_ori_load_failed: bool,
    /// Set when most lines of the last image needed a 180-degree flip.
    upside_down: bool,
    table_rec: Option<TableRecognizer>,
    table_load_failed: bool,
    using_gpu: bool,
    gpu_backend: &'static str,
    config: OcrConfig,
}

impl OcrEngine {
    pub fn new(paths: &ModelPaths, config: OcrConfig) -> Result<Self, OcrError> {
        paths.validate()?;
        config.validate()?;

        let dict = CharDict::from_path(&paths.rec_config)?;

        let (det_session, det_ep, rec_session, rec_ep) = with_ort_env(|env| {
            let (det_s, det_e) =
                build_session(env, &paths.det_model, config.intra_threads, config.use_gpu)?;
            let (rec_s, rec_e) =
                build_session(env, &paths.rec_model, config.intra_threads, config.use_gpu)?;
            Ok((det_s, det_e, rec_s, rec_e))
        })?;

        let gpu_backend = if rec_ep != "cpu" { rec_ep } else { det_ep };
        let using_gpu = gpu_backend != "cpu";

        // Auxiliary models (Cyrillic, Table, Orientation) load lazily on first actual use
        // so everyday captures avoid pinning 300-600 MB of unused ONNX weights in RAM.
        debug!(
            rec_classes = dict.len(),
            cyrillic_available = paths.cyrillic_rec_model.is_some(),
            cyrillic_min_width = paths.cyrillic_min_width,
            doc_ori_available = paths.doc_ori_model.is_some(),
            textline_ori_available = paths.textline_ori_model.is_some(),
            table_available = paths.table_model.is_some()
                || paths.slanext_wired_model.is_some()
                || paths.slanext_wireless_model.is_some(),
            gpu_backend,
            intra_threads = config.intra_threads,
            "loaded core ONNX OCR engine (auxiliary models lazy)"
        );

        Ok(Self {
            paths: paths.clone(),
            det_session,
            rec_session,
            dict,
            cyr_session: None,
            cyr_dict: None,
            cyr_load_failed: false,
            cyr_min_width: paths.cyrillic_min_width,
            doc_ori_session: None,
            doc_ori_load_failed: false,
            textline_ori_session: None,
            textline_ori_load_failed: false,
            upside_down: false,
            table_rec: None,
            table_load_failed: false,
            using_gpu,
            gpu_backend,
            config,
        })
    }

    fn ensure_cyrillic_loaded(&mut self) -> Result<bool, OcrError> {
        if self.cyr_session.is_some() && self.cyr_dict.is_some() {
            return Ok(true);
        }
        if self.cyr_load_failed {
            return Ok(false);
        }
        let (Some(model_p), Some(dict_p)) =
            (&self.paths.cyrillic_rec_model, &self.paths.cyrillic_rec_dict)
        else {
            return Ok(false);
        };
        let dict = match CharDict::from_path(dict_p) {
            Ok(d) => d,
            Err(err) => {
                warn!(error = %err, "failed to load Cyrillic dict; continuing without Cyrillic model");
                self.cyr_load_failed = true;
                return Ok(false);
            }
        };
        let threads = self.config.intra_threads;
        let use_gpu = self.using_gpu;
        match with_ort_env(|env| build_session(env, model_p, threads, use_gpu)) {
            Ok((sess, _)) => {
                self.cyr_session = Some(sess);
                self.cyr_dict = Some(dict);
                Ok(true)
            }
            Err(err) => {
                warn!(error = %err, "failed to load Cyrillic model; continuing without Cyrillic model");
                self.cyr_load_failed = true;
                Ok(false)
            }
        }
    }

    fn ensure_doc_ori_loaded(&mut self) -> bool {
        if self.doc_ori_session.is_some() {
            return true;
        }
        if self.doc_ori_load_failed {
            return false;
        }
        let Some(p) = &self.paths.doc_ori_model else {
            return false;
        };
        let threads = self.config.intra_threads;
        match with_ort_env(|env| build_session(env, p, threads, false)) {
            Ok((sess, _)) => {
                self.doc_ori_session = Some(sess);
                true
            }
            Err(err) => {
                warn!(error = %err, "failed to load doc_ori model");
                self.doc_ori_load_failed = true;
                false
            }
        }
    }

    fn ensure_textline_ori_loaded(&mut self) -> bool {
        if self.textline_ori_session.is_some() {
            return true;
        }
        if self.textline_ori_load_failed {
            return false;
        }
        let Some(p) = &self.paths.textline_ori_model else {
            return false;
        };
        let threads = self.config.intra_threads;
        match with_ort_env(|env| build_session(env, p, threads, false)) {
            Ok((sess, _)) => {
                self.textline_ori_session = Some(sess);
                true
            }
            Err(err) => {
                warn!(error = %err, "failed to load textline_ori model");
                self.textline_ori_load_failed = true;
                false
            }
        }
    }

    fn ensure_table_loaded(&mut self) -> bool {
        if self.table_rec.is_some() {
            return true;
        }
        if self.table_load_failed {
            return false;
        }
        let threads = self.config.intra_threads;
        let paths = &self.paths;
        match with_ort_env(|env| TableRecognizer::load_optional(env, paths, threads)) {
            Ok(Some(t)) => {
                self.table_rec = Some(t);
                true
            }
            Ok(None) => {
                self.table_load_failed = true;
                false
            }
            Err(err) => {
                warn!(error = %err, "failed to load table structure model; falling back to geometric tables");
                self.table_load_failed = true;
                false
            }
        }
    }

    /// Rebuild GPU sessions on CPU when DirectML fails or emits non-finite tensors on unstable drivers.
    fn fallback_to_cpu(&mut self) -> Result<(), OcrError> {
        let threads = self.config.intra_threads;
        let paths = &self.paths;
        let (det_s, rec_s) = with_ort_env(|env| {
            let (d, _) = build_session(env, &paths.det_model, threads, false)?;
            let (r, _) = build_session(env, &paths.rec_model, threads, false)?;
            Ok((d, r))
        })?;
        self.det_session = det_s;
        self.rec_session = rec_s;
        self.cyr_session = None;
        self.cyr_dict = None;
        self.cyr_load_failed = false;
        self.using_gpu = false;
        self.gpu_backend = "cpu";
        self.config.use_gpu = false;
        Ok(())
    }

    #[must_use]
    pub fn config(&self) -> &OcrConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut OcrConfig {
        &mut self.config
    }

    pub fn set_language(&mut self, language: LanguageMode) {
        self.config.language = language;
    }

    #[must_use]
    pub fn has_cyrillic_model(&self) -> bool {
        (self.cyr_session.is_some() && self.cyr_dict.is_some())
            || (!self.cyr_load_failed
                && self.paths.cyrillic_rec_model.is_some()
                && self.paths.cyrillic_rec_dict.is_some())
    }

    #[must_use]
    pub fn has_doc_ori(&self) -> bool {
        self.doc_ori_session.is_some()
            || (!self.doc_ori_load_failed && self.paths.doc_ori_model.is_some())
    }

    #[must_use]
    pub fn has_textline_ori(&self) -> bool {
        self.textline_ori_session.is_some()
            || (!self.textline_ori_load_failed && self.paths.textline_ori_model.is_some())
    }

    #[must_use]
    pub fn using_gpu(&self) -> bool {
        self.using_gpu
    }

    #[must_use]
    pub fn gpu_backend(&self) -> &'static str {
        self.gpu_backend
    }

    /// Retained as a no-op for API compatibility; eager GPU warmup inflated idle VRAM/RAM
    /// by pre-allocating unused shader caches and arenas before any capture ran.
    pub fn warmup(&mut self) {}

    #[must_use]
    pub fn has_table_model(&self) -> bool {
        self.table_rec.is_some()
            || (!self.table_load_failed
                && (self.paths.table_model.is_some()
                    || self.paths.slanext_wired_model.is_some()
                    || self.paths.slanext_wireless_model.is_some()))
    }

    #[must_use]
    pub fn has_pp_structure_v3(&self) -> bool {
        self.table_rec
            .as_ref()
            .is_some_and(TableRecognizer::has_pp_structure_v3)
            || (!self.table_load_failed
                && (self.paths.slanext_wired_model.is_some()
                    || self.paths.slanext_wireless_model.is_some()))
    }

    /// Run neural table structure recognition (`SLANet_plus`, with `SLANeXt` fallback)
    /// aligned with already-recognized `PP-OCRv6` lines, returning `(tsv_or_markdown, html_table)`.
    pub fn recognize_table_with_html_from_output(
        &mut self,
        image: &RgbImage,
        ocr_output: &OcrOutput,
        markdown: bool,
    ) -> Result<Option<(String, String)>, OcrError> {
        if !self.ensure_table_loaded() {
            return Ok(None);
        }
        let Some(table_rec) = &mut self.table_rec else {
            return Ok(None);
        };
        let res = table_rec.recognize_table_with_html(image, &ocr_output.lines, markdown)?;
        if std::env::var_os("OCR_DEBUG_TABLE").is_some() {
            eprintln!(
                "[table] in_lines={} out_chars={} html_len={}",
                ocr_output.lines.len(),
                res.0.len(),
                res.1.len(),
            );
        }
        Ok(Some(res))
    }

    /// Run neural table structure recognition (`SLANet_plus` or `PP-StructureV3` `SLANeXt`)
    /// aligned with already-recognized `PP-OCRv6` lines. Returns `Ok(None)` if no table model is loaded.
    pub fn recognize_table_from_output(
        &mut self,
        image: &RgbImage,
        ocr_output: &OcrOutput,
        markdown: bool,
    ) -> Result<Option<String>, OcrError> {
        self.recognize_table_with_html_from_output(image, ocr_output, markdown)
            .map(|opt| opt.map(|(plain, _)| plain))
    }

    #[must_use]
    pub fn dict(&self) -> &CharDict {
        &self.dict
    }

    pub fn recognize_file(&mut self, path: impl AsRef<Path>) -> Result<OcrOutput, OcrError> {
        let path_ref = path.as_ref();
        let dyn_img = image::open(path_ref)
            .map_err(|e| OcrError::Image(format!("failed to open {}: {e}", path_ref.display())))?;
        let rgb = dyn_img.to_rgb8();
        self.recognize_rgb(&rgb)
    }

    pub fn recognize_rgb(&mut self, image: &RgbImage) -> Result<OcrOutput, OcrError> {
        match self.recognize_rgb_inner(image) {
            Ok(out) => Ok(out),
            Err(err) if self.using_gpu => {
                warn!(error = %err, "GPU OCR inference failed; falling back to CPU");
                self.fallback_to_cpu()?;
                self.recognize_rgb_inner(image)
            }
            Err(err) => Err(err),
        }
    }

    fn recognize_rgb_inner(&mut self, image: &RgbImage) -> Result<OcrOutput, OcrError> {
        let total_start = Instant::now();

        let t_pre = Instant::now();
        let oriented_cow;
        let working_img = if self.config.enable_doc_orientation && self.has_doc_ori() {
            if let Some(rot) = self.detect_doc_rotation(image)? {
                oriented_cow = rot;
                &oriented_cow
            } else {
                image
            }
        } else {
            image
        };

        let mut prep = preprocess::prepare_image(working_img, &self.config)?;
        let det_tensor = preprocess::build_det_tensor(&prep, &self.config)?;
        let preprocess_ms = elapsed_ms(t_pre);

        let t_det = Instant::now();
        let mut det_boxes = self.run_detection(det_tensor, &prep)?;

        // Rescue Stage 2: if primary + relaxed detection found 0 boxes on a dark-background crop
        // with `normalize_dark_mode` off, retry detection once on the inverted image.
        if det_boxes.is_empty() && !prep.inverted && preprocess::is_dark_background(working_img) {
            let mut inv_cfg = self.config.clone();
            inv_cfg.normalize_dark_mode = true;
            if let Ok(inv_prep) = preprocess::prepare_image(working_img, &inv_cfg) {
                if let Ok(inv_tensor) = preprocess::build_det_tensor(&inv_prep, &inv_cfg) {
                    if let Ok(inv_boxes) = self.run_detection(inv_tensor, &inv_prep) {
                        if !inv_boxes.is_empty() {
                            prep = inv_prep;
                            det_boxes = inv_boxes;
                        }
                    }
                }
            }
        }
        let detect_ms = elapsed_ms(t_det);

        let t_rec = Instant::now();
        self.upside_down = false;
        let mut lines = self.run_recognition(&prep.rgb, &det_boxes)?;

        // The crops were flipped before recognition; rotate the line positions too,
        // otherwise an upside-down page is assembled from its last line to its first.
        if self.upside_down {
            let (w, h) = (working_img.width() as f32, working_img.height() as f32);
            for line in &mut lines {
                let [tl, tr, br, bl] = line.quad.corners;
                line.quad.corners = [br, bl, tl, tr].map(|mut pt| {
                    pt.x = w - pt.x;
                    pt.y = h - pt.y;
                    pt
                });
            }
        }

        // Rescue Stage 3: if DBNet still missed a tight single-line / single-word / bold-title crop,
        // feed the crop directly into the recognizer so clear text never comes back empty.
        if lines.is_empty() && is_direct_rec_candidate(working_img) {
            if let Some(direct) = self.try_direct_line_recognition(working_img)? {
                lines.push(direct);
            }
        }
        let recognize_ms = elapsed_ms(t_rec);

        let total_ms = elapsed_ms(total_start);
        let timings = OcrTimings {
            preprocess_ms,
            detect_ms,
            recognize_ms,
            total_ms,
        };

        debug!(
            lines = lines.len(),
            lang = ?self.config.language,
            explicit = ?self.config.explicit_lang,
            inverted = prep.inverted,
            scale = prep.scale,
            preprocess_ms,
            detect_ms,
            recognize_ms,
            total_ms,
            "ocr inference complete"
        );

        Ok(OcrOutput {
            lines,
            image_width: working_img.width(),
            image_height: working_img.height(),
            timings,
        })
    }

    fn try_direct_line_recognition(
        &mut self,
        working_img: &RgbImage,
    ) -> Result<Option<TextLine>, OcrError> {
        let full_quad = Quad::from_rect(crate::Rect {
            x: 0.0,
            y: 0.0,
            width: working_img.width() as f32,
            height: working_img.height() as f32,
        });
        let single_box = vec![DetectedBox {
            prep_quad: full_quad,
            orig_quad: full_quad,
            score: 1.0,
            spine: None,
        }];
        let mut best_lines = self.run_recognition(working_img, &single_box)?;
        let mean_conf = |ls: &[TextLine]| -> f32 {
            if ls.is_empty() {
                0.0
            } else {
                ls.iter().map(|l| l.confidence).sum::<f32>() / ls.len() as f32
            }
        };

        if mean_conf(&best_lines) < 0.65 && preprocess::is_dark_background(working_img) {
            let inv_raw: Vec<u8> = working_img.as_raw().iter().map(|&v| 255 - v).collect();
            if let Some(inv_img) =
                RgbImage::from_raw(working_img.width(), working_img.height(), inv_raw)
            {
                let cand = self.run_recognition(&inv_img, &single_box)?;
                if !cand.is_empty() && mean_conf(&cand) > mean_conf(&best_lines) {
                    best_lines = cand;
                }
            }
        }

        best_lines.retain(|l| !l.text.trim().is_empty() && l.confidence >= 0.45);
        if best_lines.len() == 1 {
            return Ok(best_lines.into_iter().next());
        }
        // Multiple stacked lines rescued from a tall narrow crop: preserve top-to-bottom order.
        if best_lines.len() > 1 {
            let joined = best_lines
                .iter()
                .map(|l| l.text.trim())
                .collect::<Vec<_>>()
                .join("\n");
            let conf = mean_conf(&best_lines);
            return Ok(Some(TextLine {
                quad: full_quad,
                text: joined,
                confidence: conf,
                chars: Vec::new(),
            }));
        }
        Ok(None)
    }

    fn detect_doc_rotation(&mut self, image: &RgbImage) -> Result<Option<RgbImage>, OcrError> {
        if image.width().min(image.height()) < 96 {
            return Ok(None);
        }
        if !self.ensure_doc_ori_loaded() {
            return Ok(None);
        }
        let Some(sess) = &mut self.doc_ori_session else {
            return Ok(None);
        };
        let data = preprocess::build_doc_ori_tensor(image)?;
        let input = Tensor::from_array(([1_usize, 3, 224, 224], data))?;
        let outputs = sess.run(ort::inputs![input])?;
        let (_, scores) = outputs[0].try_extract_tensor::<f32>()?;
        if scores.len() < 4 {
            return Ok(None);
        }

        let (best_idx, prob) = argmax_prob(&scores[..4]);
        if prob < 0.95 || best_idx == 0 {
            return Ok(None);
        }

        let rotated = match best_idx {
            1 => imageops::rotate270(image),
            2 => imageops::rotate180(image),
            3 => imageops::rotate90(image),
            _ => return Ok(None),
        };
        Ok(Some(rotated))
    }

    fn orient_textlines(&mut self, crops: &mut [RgbImage]) -> Result<(), OcrError> {
        if !self.config.enable_textline_orientation || !self.has_textline_ori() {
            return Ok(());
        }
        if !self.ensure_textline_ori_loaded() {
            return Ok(());
        }
        let Some(sess) = &mut self.textline_ori_session else {
            return Ok(());
        };

        let total = crops.len();
        let mut flips = 0_usize;
        for chunk in crops.chunks_mut(16) {
            let refs: Vec<&RgbImage> = chunk.iter().collect();
            let data = preprocess::build_textline_ori_batch(&refs)?;
            let input = Tensor::from_array(([chunk.len(), 3_usize, 80, 160], data))?;
            let outputs = sess.run(ort::inputs![input])?;
            let (_, scores) = outputs[0].try_extract_tensor::<f32>()?;

            for (i, crop) in chunk.iter_mut().enumerate() {
                let off = i * 2;
                if off + 1 >= scores.len() {
                    break;
                }
                let (cls, prob) = argmax_prob(&scores[off..off + 2]);
                if cls == 1 && prob >= 0.95 {
                    imageops::rotate180_in_place(crop);
                    flips += 1;
                }
            }
        }
        self.upside_down = flips * 2 > total;
        Ok(())
    }

    fn run_detection(
        &mut self,
        det_tensor: preprocess::DetTensor,
        prep: &preprocess::PreparedImage,
    ) -> Result<Vec<DetectedBox>, OcrError> {
        let det_meta = preprocess::DetTensor {
            data: Vec::new(),
            width: det_tensor.width,
            height: det_tensor.height,
            resized_w: det_tensor.resized_w,
            resized_h: det_tensor.resized_h,
            scale_x: det_tensor.scale_x,
            scale_y: det_tensor.scale_y,
        };
        let shape = [
            1_usize,
            3,
            det_tensor.height as usize,
            det_tensor.width as usize,
        ];
        let input = Tensor::from_array((shape, det_tensor.data))?;
        let outputs = self.det_session.run(ort::inputs![input])?;

        let (out_shape, prob_map) = outputs[0].try_extract_tensor::<f32>()?;
        if out_shape.len() != 4 {
            return Err(OcrError::Image(format!(
                "unexpected det output rank: expected 4, got {}",
                out_shape.len()
            )));
        }

        if self.using_gpu && has_non_finite_sample(prob_map) {
            return Err(OcrError::Image(
                "GPU det output contained non-finite values".into(),
            ));
        }

        let map_h = usize::try_from(out_shape[2]).unwrap_or(0) as u32;
        let map_w = usize::try_from(out_shape[3]).unwrap_or(0) as u32;
        let mut boxes = postprocess::extract_boxes_from_det(
            prob_map,
            map_w,
            map_h,
            &det_meta,
            prep,
            &self.config,
        );

        // Rescue Stage 1: zero-cost re-scan of the same probability map with relaxed thresholds
        // catches thin ClearType / low-contrast / large-title text that DBNet scores at 0.25-0.49.
        if boxes.is_empty() {
            let relaxed_thresh = (self.config.det_thresh * 0.55).clamp(0.12, self.config.det_thresh);
            let relaxed_box =
                (self.config.det_box_thresh * 0.58).clamp(0.24, self.config.det_box_thresh);
            boxes = postprocess::extract_boxes_from_det_with_thresholds(
                prob_map,
                map_w,
                map_h,
                &det_meta,
                prep,
                relaxed_thresh,
                relaxed_box,
                self.config.det_unclip_ratio,
            );
        }
        Ok(boxes)
    }

    fn run_recognition(
        &mut self,
        prep_rgb: &RgbImage,
        det_boxes: &[DetectedBox],
    ) -> Result<Vec<TextLine>, OcrError> {
        if det_boxes.is_empty() {
            return Ok(Vec::new());
        }

        let has_cyr = self.has_cyrillic_model();
        let explicit = self.config.explicit_lang;
        let lang = explicit.map_or(self.config.language, ExplicitLang::script_mode);

        let profile = std::env::var_os("OCR_PROFILE").is_some();
        let t_crop = Instant::now();
        let mut line_quads: Vec<Quad> = Vec::with_capacity(det_boxes.len());
        let mut line_crops: Vec<RgbImage> = Vec::with_capacity(det_boxes.len());
        for b in det_boxes {
            let crop = match &b.spine {
                Some(spine) => preprocess::crop_spine(prep_rgb, spine),
                None => preprocess::crop_quad(prep_rgb, &b.prep_quad),
            };
            if let Some(crop) = crop {
                // OCR_DUMP_CROPS=<dir> saves exactly what the recognizer receives.
                if let Some(dir) = std::env::var_os("OCR_DUMP_CROPS") {
                    let name = format!("line{:03}.png", line_crops.len());
                    if let Err(err) = crop.save(Path::new(&dir).join(name)) {
                        warn!(error = %err, "failed to dump line crop");
                    }
                }
                line_quads.push(b.orig_quad);
                line_crops.push(crop);
            }
        }
        if line_crops.is_empty() {
            return Ok(Vec::new());
        }
        let crop_ms = elapsed_ms(t_crop);

        let total_items = line_crops.len();
        let mut horiz_indices: Vec<usize> = Vec::with_capacity(total_items);
        let mut horiz_quads: Vec<Quad> = Vec::with_capacity(total_items);
        let mut horiz_crops: Vec<RgbImage> = Vec::with_capacity(total_items);
        let mut vert_items: Vec<(usize, Quad, RgbImage)> = Vec::new();

        for (idx, (q, c)) in line_quads.into_iter().zip(line_crops).enumerate() {
            if is_tall_vertical_crop(&c) {
                vert_items.push((idx, q, c));
            } else {
                horiz_indices.push(idx);
                horiz_quads.push(q);
                horiz_crops.push(c);
            }
        }

        let t_ori = Instant::now();
        if !horiz_crops.is_empty() {
            self.orient_textlines(&mut horiz_crops)?;
        }
        let ori_ms = elapsed_ms(t_ori);
        if profile {
            eprintln!(
                "[profile] lines={} vert={} crop={crop_ms:.1}ms line_ori={ori_ms:.1}ms",
                total_items,
                vert_items.len()
            );
        }

        // Keep recognition batches compact so `[B, T, 18708]` output tensors stay <= ~25-40 MB
        // instead of spiking 500+ MB on low-RAM machines or integrated GPUs.
        let batch_size = if self.using_gpu {
            self.config.rec_batch_size.clamp(1, 6)
        } else {
            self.config.rec_batch_size.clamp(1, 4)
        };
        let rec_height = self.config.rec_height;
        let dual_mode = explicit.is_none() && lang == LanguageMode::Mixed && has_cyr;

        let mut slots: Vec<Vec<TextLine>> = vec![Vec::new(); total_items];

        if !horiz_crops.is_empty() {
            let line_items: Vec<(Quad, RgbImage)> =
                horiz_quads.into_iter().zip(horiz_crops).collect();
            let decoded = if !dual_mode {
                let refs: Vec<&RgbImage> = line_items.iter().map(|(_, c)| c).collect();
                self.run_single_model_lines(lang, explicit, &refs, batch_size, rec_height)?
            } else {
                self.run_dual_script_lines(&line_items, batch_size, rec_height)?
            };
            for ((slot_idx, (orig_quad, _)), tokens) in
                horiz_indices.into_iter().zip(line_items).zip(decoded)
            {
                let (text, confidence, chars) = dict::tokens_to_line(&tokens);
                if !text.trim().is_empty() {
                    slots[slot_idx].push(TextLine {
                        quad: orig_quad,
                        text,
                        confidence,
                        chars,
                    });
                }
            }
        }

        for (slot_idx, orig_quad, crop) in vert_items {
            slots[slot_idx] = self.recognize_vertical_crop(
                orig_quad, &crop, lang, explicit, dual_mode, batch_size, rec_height,
            )?;
        }

        Ok(slots.into_iter().flatten().collect())
    }

    /// Resolve a tall vertical crop (`h > 64 && h >= 2 * w`) by comparing the original upright
    /// crop against upright stacked row slices, 90° CW (bottom-to-top labels), and 270° CW
    /// (top-to-bottom labels), never overriding a clean upright reading unless another wins clearly.
    #[allow(clippy::too_many_arguments)]
    fn recognize_vertical_crop(
        &mut self,
        orig_quad: Quad,
        crop: &RgbImage,
        lang: LanguageMode,
        explicit: Option<ExplicitLang>,
        dual_mode: bool,
        batch_size: usize,
        rec_height: u32,
    ) -> Result<Vec<TextLine>, OcrError> {
        let rot90 = imageops::rotate90(crop);
        let rot270 = imageops::rotate270(crop);
        let row_slices = preprocess::split_vertical_crop_into_rows(crop);

        let mut all_crops: Vec<&RgbImage> = Vec::with_capacity(3 + row_slices.len());
        all_crops.push(crop);
        all_crops.push(&rot90);
        all_crops.push(&rot270);
        for slice in &row_slices {
            all_crops.push(&slice.image);
        }

        let decoded = if !dual_mode {
            self.run_single_model_lines(lang, explicit, &all_crops, batch_size, rec_height)?
        } else {
            let items: Vec<(Quad, RgbImage)> = all_crops
                .iter()
                .map(|&c| (orig_quad, c.clone()))
                .collect();
            self.run_dual_script_lines(&items, batch_size, rec_height)?
        };

        let tok_upright = decoded.first().cloned().unwrap_or_default();
        let tok90 = decoded.get(1).cloned().unwrap_or_default();
        let tok270 = decoded.get(2).cloned().unwrap_or_default();
        let stacked_toks: &[Vec<DecodedToken>] = if decoded.len() > 3 {
            &decoded[3..]
        } else {
            &[]
        };

        let s_up = score_vertical_candidate(std::slice::from_ref(&tok_upright), false);
        let s90 = score_vertical_candidate(std::slice::from_ref(&tok90), false);
        let s270 = score_vertical_candidate(std::slice::from_ref(&tok270), false);
        let s_stack = if stacked_toks.len() >= 2 {
            score_vertical_candidate(stacked_toks, true)
        } else {
            -1.0
        };

        let best_rot_score = s90.max(s270);
        if s_stack > best_rot_score && s_stack > s_up + 0.02 && s_stack > 0.0 {
            let orig_r = orig_quad.bounding_rect();
            let crop_h = crop.height().max(1) as f32;
            let mut out = Vec::with_capacity(stacked_toks.len());
            for (slice, toks) in row_slices.iter().zip(stacked_toks.iter()) {
                let (text, confidence, chars) = dict::tokens_to_line(toks);
                if text.trim().is_empty() {
                    continue;
                }
                let sub_y0 = orig_r.y + (slice.y0 as f32 / crop_h) * orig_r.height;
                let sub_y1 = orig_r.y + (slice.y1 as f32 / crop_h) * orig_r.height;
                let sub_quad = Quad::from_rect(crate::Rect {
                    x: orig_r.x,
                    y: sub_y0,
                    width: orig_r.width,
                    height: (sub_y1 - sub_y0).max(1.0),
                });
                out.push(TextLine {
                    quad: sub_quad,
                    text,
                    confidence,
                    chars,
                });
            }
            if !out.is_empty() {
                return Ok(out);
            }
        }

        let chosen = if best_rot_score > s_up + 0.04 {
            if s90 >= s270 { tok90 } else { tok270 }
        } else {
            tok_upright
        };
        let (text, confidence, chars) = dict::tokens_to_line(&chosen);
        if text.trim().is_empty() {
            Ok(Vec::new())
        } else {
            Ok(vec![TextLine {
                quad: orig_quad,
                text,
                confidence,
                chars,
            }])
        }
    }

    fn run_dual_script_lines(
        &mut self,
        line_items: &[(Quad, RgbImage)],
        batch_size: usize,
        rec_height: u32,
    ) -> Result<Vec<Vec<DecodedToken>>, OcrError> {
        const CYR_PROBE_MIN_LINES: usize = 6;
        const PROBE_COUNT: usize = 3;

        let n = line_items.len();
        let use_gpu = self.using_gpu;
        let mut primary_lines: Vec<Vec<DecodedToken>> = vec![Vec::new(); n];
        let mut final_lines: Vec<Option<Vec<DecodedToken>>> = vec![None; n];
        let mut cyr_full_lines: Vec<Option<Vec<DecodedToken>>> = vec![None; n];
        let mut mixed_line_idxs: Vec<usize> = Vec::new();

        // On medium/large captures (>= 6 lines), probe the first 3 lines: if pure Cyrillic,
        // switch to Cyrillic-first for the remaining lines to avoid wasted Stage 1 Latin passes.
        if n >= CYR_PROBE_MIN_LINES {
            let probe_refs: Vec<&RgbImage> =
                line_items[..PROBE_COUNT].iter().map(|(_, c)| c).collect();
            let probe_pri = run_sorted_batches(
                &mut self.rec_session,
                &self.dict,
                &probe_refs,
                batch_size,
                rec_height,
                128,
                3072,
                1.0,
                None,
                use_gpu,
            )?;
            let probe_has_clean_latin = probe_pri.iter().any(|t| dict::full_line_primary_is_clean(t));

            if !probe_has_clean_latin {
                let probe_cyr =
                    self.run_cyrillic_lines(&probe_refs, batch_size, rec_height, None)?;
                let clean_cyr = probe_pri
                    .iter()
                    .zip(&probe_cyr)
                    .filter(|(p, c)| {
                        dict::full_line_cyrillic_is_clean(p, c)
                            && dict::standalone_cyrillic_line_is_clean(c)
                    })
                    .count();

                for (i, (p, c)) in probe_pri.into_iter().zip(probe_cyr).enumerate() {
                    primary_lines[i] = p;
                    classify_dual_line(
                        i,
                        &primary_lines[i],
                        c,
                        &mut final_lines,
                        &mut cyr_full_lines,
                        &mut mixed_line_idxs,
                    );
                }

                if clean_cyr >= PROBE_COUNT - 1 {
                    let rest_refs: Vec<&RgbImage> =
                        line_items[PROBE_COUNT..].iter().map(|(_, c)| c).collect();
                    let rest_cyr =
                        self.run_cyrillic_lines(&rest_refs, batch_size, rec_height, None)?;
                    let mut need_primary: Vec<usize> = Vec::new();

                    for (offset, cyr_toks) in rest_cyr.into_iter().enumerate() {
                        let idx = PROBE_COUNT + offset;
                        if dict::standalone_cyrillic_line_is_clean(&cyr_toks) {
                            final_lines[idx] = Some(cyr_toks);
                        } else {
                            cyr_full_lines[idx] = Some(cyr_toks);
                            need_primary.push(idx);
                        }
                    }

                    if !need_primary.is_empty() {
                        let need_refs: Vec<&RgbImage> =
                            need_primary.iter().map(|&i| &line_items[i].1).collect();
                        let pri_fallback = run_sorted_batches(
                            &mut self.rec_session,
                            &self.dict,
                            &need_refs,
                            batch_size,
                            rec_height,
                            128,
                            3072,
                            1.0,
                            None,
                            use_gpu,
                        )?;
                        for (&idx, pri_toks) in need_primary.iter().zip(pri_fallback) {
                            let cyr_toks = cyr_full_lines[idx].take().unwrap_or_default();
                            primary_lines[idx] = pri_toks;
                            if dict::full_line_primary_is_clean(&primary_lines[idx]) {
                                final_lines[idx] = Some(primary_lines[idx].clone());
                            } else {
                                classify_dual_line(
                                    idx,
                                    &primary_lines[idx],
                                    cyr_toks,
                                    &mut final_lines,
                                    &mut cyr_full_lines,
                                    &mut mixed_line_idxs,
                                );
                            }
                        }
                    }

                    if !mixed_line_idxs.is_empty() {
                        self.resolve_mixed_lines(
                            line_items,
                            &mixed_line_idxs,
                            &primary_lines,
                            &cyr_full_lines,
                            &mut final_lines,
                            batch_size,
                            rec_height,
                        )?;
                    }
                    return Ok(final_lines
                        .into_iter()
                        .enumerate()
                        .map(|(i, opt)| opt.unwrap_or_else(|| primary_lines[i].clone()))
                        .collect());
                }

                // Probe was mixed/non-Cyrillic: finish Stage 1/2 on `PROBE_COUNT..n` without repeating `0..PROBE_COUNT`.
                let rest_refs: Vec<&RgbImage> =
                    line_items[PROBE_COUNT..].iter().map(|(_, c)| c).collect();
                let rest_pri = run_sorted_batches(
                    &mut self.rec_session,
                    &self.dict,
                    &rest_refs,
                    batch_size,
                    rec_height,
                    128,
                    3072,
                    1.0,
                    None,
                    use_gpu,
                )?;
                let mut suspect_rest: Vec<usize> = Vec::new();
                for (offset, toks) in rest_pri.into_iter().enumerate() {
                    let idx = PROBE_COUNT + offset;
                    if dict::full_line_primary_is_clean(&toks) {
                        final_lines[idx] = Some(toks.clone());
                    } else {
                        suspect_rest.push(idx);
                    }
                    primary_lines[idx] = toks;
                }
                if !suspect_rest.is_empty() {
                    let s_refs: Vec<&RgbImage> =
                        suspect_rest.iter().map(|&i| &line_items[i].1).collect();
                    let cyr_lines =
                        self.run_cyrillic_lines(&s_refs, batch_size, rec_height, None)?;
                    for (&idx, cyr_toks) in suspect_rest.iter().zip(cyr_lines) {
                        classify_dual_line(
                            idx,
                            &primary_lines[idx],
                            cyr_toks,
                            &mut final_lines,
                            &mut cyr_full_lines,
                            &mut mixed_line_idxs,
                        );
                    }
                }
            } else {
                // Probe already proved Latin/European presence: finish Stage 1 on `PROBE_COUNT..n`.
                for (i, toks) in probe_pri.into_iter().enumerate() {
                    primary_lines[i] = toks;
                }
                let rest_refs: Vec<&RgbImage> =
                    line_items[PROBE_COUNT..].iter().map(|(_, c)| c).collect();
                let rest_pri = run_sorted_batches(
                    &mut self.rec_session,
                    &self.dict,
                    &rest_refs,
                    batch_size,
                    rec_height,
                    128,
                    3072,
                    1.0,
                    None,
                    use_gpu,
                )?;
                for (offset, toks) in rest_pri.into_iter().enumerate() {
                    primary_lines[PROBE_COUNT + offset] = toks;
                }

                let mut suspect_idxs: Vec<usize> = Vec::new();
                for (idx, toks) in primary_lines.iter().enumerate() {
                    if dict::full_line_primary_is_clean(toks) {
                        final_lines[idx] = Some(toks.clone());
                    } else {
                        suspect_idxs.push(idx);
                    }
                }
                if !suspect_idxs.is_empty() {
                    let s_refs: Vec<&RgbImage> =
                        suspect_idxs.iter().map(|&i| &line_items[i].1).collect();
                    let cyr_lines =
                        self.run_cyrillic_lines(&s_refs, batch_size, rec_height, None)?;
                    for (&idx, cyr_toks) in suspect_idxs.iter().zip(cyr_lines) {
                        classify_dual_line(
                            idx,
                            &primary_lines[idx],
                            cyr_toks,
                            &mut final_lines,
                            &mut cyr_full_lines,
                            &mut mixed_line_idxs,
                        );
                    }
                }
            }
        } else {
            let line_refs: Vec<&RgbImage> = line_items.iter().map(|(_, c)| c).collect();
            primary_lines = run_sorted_batches(
                &mut self.rec_session,
                &self.dict,
                &line_refs,
                batch_size,
                rec_height,
                128,
                3072,
                1.0,
                None,
                use_gpu,
            )?;

            let mut suspect_idxs: Vec<usize> = Vec::new();
            for (idx, toks) in primary_lines.iter().enumerate() {
                if dict::full_line_primary_is_clean(toks) {
                    final_lines[idx] = Some(toks.clone());
                } else {
                    suspect_idxs.push(idx);
                }
            }
            if !suspect_idxs.is_empty() {
                let s_refs: Vec<&RgbImage> =
                    suspect_idxs.iter().map(|&i| &line_items[i].1).collect();
                let cyr_lines =
                    self.run_cyrillic_lines(&s_refs, batch_size, rec_height, None)?;
                for (&idx, cyr_toks) in suspect_idxs.iter().zip(cyr_lines) {
                    classify_dual_line(
                        idx,
                        &primary_lines[idx],
                        cyr_toks,
                        &mut final_lines,
                        &mut cyr_full_lines,
                        &mut mixed_line_idxs,
                    );
                }
            }
        }

        if !mixed_line_idxs.is_empty() {
            self.resolve_mixed_lines(
                line_items,
                &mixed_line_idxs,
                &primary_lines,
                &cyr_full_lines,
                &mut final_lines,
                batch_size,
                rec_height,
            )?;
        }

        Ok(final_lines
            .into_iter()
            .enumerate()
            .map(|(i, opt)| opt.unwrap_or_else(|| primary_lines[i].clone()))
            .collect())
    }

    fn run_single_model_lines(
        &mut self,
        lang: LanguageMode,
        explicit: Option<ExplicitLang>,
        line_refs: &[&RgbImage],
        batch_size: usize,
        rec_height: u32,
    ) -> Result<Vec<Vec<DecodedToken>>, OcrError> {
        if lang == LanguageMode::Cyrillic && self.has_cyrillic_model() {
            return self.run_cyrillic_lines(line_refs, batch_size, rec_height, explicit);
        }
        run_sorted_batches(
            &mut self.rec_session,
            &self.dict,
            line_refs,
            batch_size,
            rec_height,
            128,
            3072,
            1.0,
            explicit,
            self.using_gpu,
        )
    }

    fn run_cyrillic_lines(
        &mut self,
        line_refs: &[&RgbImage],
        batch_size: usize,
        rec_height: u32,
        prior: Option<ExplicitLang>,
    ) -> Result<Vec<Vec<DecodedToken>>, OcrError> {
        if !self.ensure_cyrillic_loaded()? {
            return Ok(vec![Vec::new(); line_refs.len()]);
        }
        let Some(sess) = &mut self.cyr_session else {
            return Ok(vec![Vec::new(); line_refs.len()]);
        };
        let Some(dict) = &self.cyr_dict else {
            return Ok(vec![Vec::new(); line_refs.len()]);
        };

        let max_w = self.cyr_min_width.max(640);
        let mut chunks: Vec<preprocess::BoundedChunk> = Vec::with_capacity(line_refs.len() * 3);
        let mut line_ranges: Vec<(usize, usize)> = Vec::with_capacity(line_refs.len());

        for line in line_refs {
            let start = chunks.len();
            let sub = preprocess::split_line_into_bounded_chunks_with_meta(
                line,
                rec_height,
                CYRILLIC_CHUNK_TARGET_W,
            );
            chunks.extend(sub);
            line_ranges.push((start, chunks.len()));
        }

        let chunk_refs: Vec<&RgbImage> = chunks.iter().map(|c| &c.image).collect();
        let chunk_toks = run_sorted_batches(
            sess,
            dict,
            &chunk_refs,
            batch_size,
            rec_height,
            self.cyr_min_width,
            max_w,
            CYRILLIC_ASPECT_SCALE,
            prior,
            self.using_gpu,
        )?;

        let debug_chunks = std::env::var_os("OCR_DEBUG_CHUNKS").is_some();
        let mut stitched = Vec::with_capacity(line_ranges.len());
        for (line_idx, (start, end)) in line_ranges.into_iter().enumerate() {
            let mut combined: Vec<DecodedToken> = Vec::new();
            let mut pending_space = false;
            for (c_idx, toks) in chunk_toks[start..end].iter().enumerate() {
                let chunk_meta = &chunks[start + c_idx];
                if chunk_meta.preceded_by_space {
                    pending_space = true;
                }
                let start_ws = toks
                    .iter()
                    .position(|t| !t.ch.chars().all(char::is_whitespace))
                    .unwrap_or(toks.len());
                let end_ws = toks
                    .iter()
                    .rposition(|t| !t.ch.chars().all(char::is_whitespace))
                    .map_or(start_ws, |p| p + 1);
                let trimmed = &toks[start_ws..end_ws];
                if trimmed.is_empty() {
                    continue;
                }
                if debug_chunks {
                    let s: String = trimmed.iter().map(|t| t.ch.as_str()).collect();
                    let crop = &chunk_meta.image;
                    eprintln!(
                        "[cyr-chunk line={line_idx} idx={c_idx} space={} {}x{}] {:?}",
                        chunk_meta.preceded_by_space,
                        crop.width(),
                        crop.height(),
                        s
                    );
                }
                if !combined.is_empty() && pending_space {
                    combined.push(DecodedToken {
                        ch: " ".to_string(),
                        confidence: 1.0,
                    });
                }
                pending_space = false;
                combined.extend(trimmed.iter().cloned());
            }
            stitched.push(combined);
        }

        Ok(stitched)
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_mixed_lines(
        &mut self,
        line_items: &[(Quad, RgbImage)],
        mixed_line_idxs: &[usize],
        primary_full: &[Vec<DecodedToken>],
        cyr_full: &[Option<Vec<DecodedToken>>],
        final_lines: &mut [Option<Vec<DecodedToken>>],
        batch_size: usize,
        rec_height: u32,
    ) -> Result<(), OcrError> {
        let mut word_crops: Vec<RgbImage> = Vec::new();
        let mut line_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(mixed_line_idxs.len());

        for &line_idx in mixed_line_idxs {
            let subs = preprocess::split_line_into_word_crops(&line_items[line_idx].1);
            if subs.len() <= 1 {
                let pri = &primary_full[line_idx];
                let cyr = cyr_full[line_idx].as_deref().unwrap_or(&[]);
                final_lines[line_idx] = Some(pick_better_full_line(pri, cyr));
                continue;
            }
            let start = word_crops.len();
            word_crops.extend(subs);
            line_ranges.push((line_idx, start, word_crops.len()));
        }

        if word_crops.is_empty() {
            return Ok(());
        }

        let use_gpu = self.using_gpu;
        let word_refs: Vec<&RgbImage> = word_crops.iter().collect();
        let multi_words = run_sorted_batches(
            &mut self.rec_session,
            &self.dict,
            &word_refs,
            batch_size,
            rec_height,
            128,
            3072,
            1.0,
            None,
            use_gpu,
        )?;

        let mut candidates: Vec<WordCandidate> = multi_words
            .into_iter()
            .map(|multi| WordCandidate { multi, cyr: None })
            .collect();

        let suspect_w: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| dict::should_try_cyrillic_word(&c.multi).then_some(i))
            .collect();

        if !suspect_w.is_empty() && self.ensure_cyrillic_loaded()? {
            let cyr_min_w = self.cyr_min_width;
            let max_w = cyr_min_w.max(640);
            if let (Some(sess), Some(dict)) = (&mut self.cyr_session, &self.cyr_dict) {
                let s_refs: Vec<&RgbImage> = suspect_w.iter().map(|&i| &word_crops[i]).collect();
                let cyr_words = run_sorted_batches(
                    sess,
                    dict,
                    &s_refs,
                    batch_size,
                    rec_height,
                    cyr_min_w,
                    max_w,
                    CYRILLIC_ASPECT_SCALE,
                    None,
                    use_gpu,
                )?;
                for (&wi, cyr_toks) in suspect_w.iter().zip(cyr_words) {
                    candidates[wi].cyr = Some(cyr_toks);
                }
            }
        }

        for (line_idx, start, end) in line_ranges {
            let word_fused = dict::resolve_line_word_candidates(&candidates[start..end]);
            let fused_conf = mean_decoded_conf(&word_fused);

            let pri = &primary_full[line_idx];
            let cyr = cyr_full[line_idx].as_deref().unwrap_or(&[]);
            let best_full = pick_better_full_line(pri, cyr);
            let best_full_conf = mean_decoded_conf(&best_full);

            if !dict::has_franken_word(&best_full)
                && best_full_conf > fused_conf + 0.04
                && best_full_conf >= 0.88
            {
                final_lines[line_idx] = Some(best_full);
            } else {
                final_lines[line_idx] = Some(word_fused);
            }
        }

        Ok(())
    }
}

fn classify_dual_line(
    line_idx: usize,
    pri: &[DecodedToken],
    cyr_toks: Vec<DecodedToken>,
    final_lines: &mut [Option<Vec<DecodedToken>>],
    cyr_full_lines: &mut [Option<Vec<DecodedToken>>],
    mixed_line_idxs: &mut Vec<usize>,
) {
    if !dict::has_any_cyrillic(&cyr_toks) {
        final_lines[line_idx] = Some(pri.to_vec());
    } else if dict::full_line_cyrillic_is_clean(pri, &cyr_toks) {
        final_lines[line_idx] = Some(cyr_toks);
    } else if dict::should_run_word_arbitration(pri, &cyr_toks) {
        cyr_full_lines[line_idx] = Some(cyr_toks);
        mixed_line_idxs.push(line_idx);
    } else {
        final_lines[line_idx] = Some(pick_better_full_line(pri, &cyr_toks));
    }
}

fn is_tall_vertical_crop(crop: &RgbImage) -> bool {
    let w = crop.width().max(1);
    let h = crop.height();
    h > 64 && h >= w * 2
}

fn score_vertical_candidate(rows: &[Vec<DecodedToken>], is_stacked_rows: bool) -> f32 {
    let mut conf_sum = 0.0_f32;
    let mut tok_count = 0usize;
    let mut non_ws_chars = 0usize;
    let mut alnum_chars = 0usize;
    let mut multi_char_rows = 0usize;
    let mut non_empty_rows = 0usize;

    for row in rows {
        let mut row_chars = 0usize;
        for t in row {
            let trimmed = t.ch.trim();
            if trimmed.is_empty() {
                continue;
            }
            conf_sum += t.confidence;
            tok_count += 1;
            for c in trimmed.chars() {
                non_ws_chars += 1;
                row_chars += 1;
                if c.is_alphanumeric() {
                    alnum_chars += 1;
                }
            }
        }
        if row_chars > 0 {
            non_empty_rows += 1;
            if row_chars >= 2 {
                multi_char_rows += 1;
            }
        }
    }

    if tok_count == 0 || non_ws_chars == 0 {
        return -1.0;
    }

    let mean_conf = conf_sum / tok_count as f32;
    let alnum_ratio = alnum_chars as f32 / non_ws_chars as f32;
    let mut score = mean_conf * (0.65 + 0.35 * alnum_ratio);

    if is_stacked_rows {
        // Multi-character upright rows fused into a tall box cannot be rotated single-line text.
        if multi_char_rows >= 2 {
            score += 0.06;
        }
        // Penalize stacked hypothesis if most sliced rows came back empty/garbage.
        if rows.len() >= 3 && non_empty_rows * 2 < rows.len() {
            score -= 0.15;
        }
    } else if non_ws_chars >= 3 {
        // Slight tie-breaker for contiguous rotated words on symmetric glyphs (`H`, `I`, `O`, `X`).
        score += 0.03;
    }

    score
}

/// Height the model insists on (NCHW input), or `None` when it is dynamic.
fn model_input_height(session: &Session) -> Option<u32> {
    let shape = session.inputs().first()?.dtype().tensor_shape()?;
    let height = *shape.get(2)?;
    u32::try_from(height).ok().filter(|h| (8..=512).contains(h))
}

#[allow(clippy::too_many_arguments)]
/// Lines wider than `max_width` (after scaling to `rec_height`) would be squeezed
/// horizontally into unreadable glyphs: split them at word gaps and stitch the tokens back.
#[allow(clippy::too_many_arguments)]
fn run_sorted_batches(
    session: &mut Session,
    dict: &CharDict,
    crops: &[&RgbImage],
    batch_size: usize,
    rec_height: u32,
    min_width: u32,
    max_width: u32,
    aspect_scale: f32,
    prior: Option<ExplicitLang>,
    use_gpu: bool,
) -> Result<Vec<Vec<DecodedToken>>, OcrError> {
    let height = model_input_height(session).unwrap_or(rec_height);
    let scale_width = |w: u32| (u64::from(w) * u64::from(height) / u64::from(rec_height.max(1))) as u32;
    let (min_width, max_width) = (scale_width(min_width), scale_width(max_width));
    let rec_height = height;

    let mut chunks: Vec<preprocess::BoundedChunk> = Vec::with_capacity(crops.len());
    let mut ranges = Vec::with_capacity(crops.len());
    for crop in crops {
        let start = chunks.len();
        chunks.extend(preprocess::split_line_into_bounded_chunks_with_meta(
            crop, rec_height, max_width,
        ));
        ranges.push(start..chunks.len());
    }
    let refs: Vec<&RgbImage> = chunks.iter().map(|c| &c.image).collect();
    let mut tokens = run_sorted_batches_unsplit(
        session, dict, &refs, batch_size, rec_height, min_width, max_width, aspect_scale,
        prior, use_gpu,
    )?;

    Ok(ranges
        .into_iter()
        .map(|range| {
            if range.len() == 1 {
                return std::mem::take(&mut tokens[range.start]);
            }
            let mut line: Vec<DecodedToken> = Vec::new();
            for i in range {
                let part = std::mem::take(&mut tokens[i]);
                let has_space = line.last().is_some_and(|t| t.ch == " ")
                    || part.first().is_some_and(|t| t.ch == " ");
                if chunks[i].preceded_by_space && !line.is_empty() && !has_space {
                    line.push(DecodedToken { ch: " ".to_string(), confidence: 1.0 });
                }
                line.extend(part);
            }
            line
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn run_sorted_batches_unsplit(
    session: &mut Session,
    dict: &CharDict,
    crops: &[&RgbImage],
    batch_size: usize,
    rec_height: u32,
    min_width: u32,
    max_width: u32,
    aspect_scale: f32,
    prior: Option<ExplicitLang>,
    use_gpu: bool,
) -> Result<Vec<Vec<DecodedToken>>, OcrError> {
    if crops.is_empty() {
        return Ok(Vec::new());
    }
    let mut order: Vec<usize> = (0..crops.len()).collect();
    order.sort_by(|&a, &b| {
        let aa = crops[a].width() as f32 / crops[a].height().max(1) as f32;
        let bb = crops[b].width() as f32 / crops[b].height().max(1) as f32;
        aa.total_cmp(&bb)
    });
    let sorted: Vec<&RgbImage> = order.iter().map(|&i| crops[i]).collect();
    let res = run_rec_batches(
        session,
        dict,
        &sorted,
        batch_size,
        rec_height,
        min_width,
        max_width,
        aspect_scale,
        prior,
        use_gpu,
    )?;
    let mut out: Vec<Vec<DecodedToken>> = vec![Vec::new(); crops.len()];
    for (orig_i, toks) in order.into_iter().zip(res) {
        out[orig_i] = toks;
    }
    Ok(out)
}

fn pick_better_full_line(primary: &[DecodedToken], cyr: &[DecodedToken]) -> Vec<DecodedToken> {
    if cyr.is_empty() {
        return primary.to_vec();
    }
    if primary.is_empty() {
        return cyr.to_vec();
    }
    let cyr_unambig = dict::count_unambig_cyrillic(cyr);
    let pri_excl = dict::count_exclusive_script_chars(primary);

    let p_score = mean_decoded_conf(primary)
        - if dict::has_primary_glitch(primary) {
            0.12
        } else {
            0.0
        }
        + if pri_excl >= 2 || (pri_excl >= 1 && cyr_unambig == 0) {
            0.10
        } else {
            0.0
        };
    let c_score = mean_decoded_conf(cyr)
        + if cyr_unambig >= 1 && !dict::has_franken_word(cyr) {
            0.10
        } else {
            0.0
        }
        - if dict::has_franken_word(cyr) {
            0.30
        } else {
            0.0
        };
    if c_score > p_score + 0.02 {
        cyr.to_vec()
    } else {
        primary.to_vec()
    }
}

fn mean_decoded_conf(tokens: &[DecodedToken]) -> f32 {
    if tokens.is_empty() {
        return 0.0;
    }
    tokens.iter().map(|t| t.confidence).sum::<f32>() / tokens.len() as f32
}

fn argmax_prob(slice: &[f32]) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut max_v = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > max_v {
            max_v = v;
            best_i = i;
        }
    }
    let min_v = slice.iter().copied().fold(f32::INFINITY, f32::min);
    let sum: f32 = slice.iter().sum();
    let prob = if min_v >= -1e-4 && max_v <= 1.0001 && (0.95..=1.05).contains(&sum) {
        max_v.clamp(0.0, 1.0)
    } else {
        let denom: f32 = slice.iter().map(|&v| (v - max_v).exp()).sum();
        if denom > 0.0 && denom.is_finite() {
            (1.0 / denom).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    (best_i, prob)
}

#[allow(clippy::too_many_arguments)]
fn run_rec_batches(
    session: &mut Session,
    dict: &CharDict,
    crops: &[&RgbImage],
    batch_size: usize,
    rec_height: u32,
    min_width: u32,
    max_width: u32,
    aspect_scale: f32,
    prior: Option<ExplicitLang>,
    use_gpu: bool,
) -> Result<Vec<Vec<DecodedToken>>, OcrError> {
    let mut results = Vec::with_capacity(crops.len());
    let ranges = plan_width_bounded_batches(
        crops,
        batch_size.max(1),
        rec_height,
        min_width,
        max_width,
        aspect_scale,
        use_gpu,
    );

    if ranges.len() <= 1 {
        for (start, end) in ranges {
            let chunk = &crops[start..end];
            let batch = preprocess::build_rec_batch_refs_for_device(
                chunk,
                rec_height,
                min_width,
                max_width,
                aspect_scale,
                use_gpu,
            )?;
            decode_rec_batch(session, dict, batch, chunk.len(), prior, use_gpu, &mut results)?;
        }
        return Ok(results);
    }

    // Pipeline CPU resize/pack of batch k+1 with GPU/ORT inference of batch k (1-slot bound).
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<
            Result<(usize, preprocess::RecBatchTensor), OcrError>,
        >(1);
        let ranges_ref = &ranges;
        scope.spawn(move || {
            for &(start, end) in ranges_ref {
                let chunk = &crops[start..end];
                let prepared = preprocess::build_rec_batch_refs_for_device(
                    chunk,
                    rec_height,
                    min_width,
                    max_width,
                    aspect_scale,
                    use_gpu,
                )
                .map(|b| (chunk.len(), b));
                if tx.send(prepared).is_err() {
                    break;
                }
            }
        });

        for item in rx {
            let (chunk_len, batch) = item?;
            decode_rec_batch(session, dict, batch, chunk_len, prior, use_gpu, &mut results)?;
        }
        Ok(results)
    })
}

fn decode_rec_batch(
    session: &mut Session,
    dict: &CharDict,
    batch: preprocess::RecBatchTensor,
    chunk_len: usize,
    prior: Option<ExplicitLang>,
    use_gpu: bool,
    results: &mut Vec<Vec<DecodedToken>>,
) -> Result<(), OcrError> {
    let profile = std::env::var_os("OCR_PROFILE").is_some();
    let shape = [
        batch.batch_size,
        3,
        batch.height as usize,
        batch.width as usize,
    ];
    let t_run = Instant::now();
    let input = Tensor::from_array((shape, batch.data))?;
    let outputs = session.run(ort::inputs![input])?;
    let run_ms = elapsed_ms(t_run);

    let t_ctc = Instant::now();

    // Auto-detect GPU-reduced 2-output models (`ArgMax`+`ReduceMax` [N,T] or `TopK` [N,T,K]),
    // which shrink VRAM->RAM transfers from ~172 MB down to ~18-108 KB.
    if outputs.len() >= 2 {
        let pair = if let (Ok((is, id)), Ok((ss, sd))) = (
            outputs[0].try_extract_tensor::<i64>(),
            outputs[1].try_extract_tensor::<f32>(),
        ) {
            Some((is, id, ss, sd))
        } else if let (Ok((ss, sd)), Ok((is, id))) = (
            outputs[0].try_extract_tensor::<f32>(),
            outputs[1].try_extract_tensor::<i64>(),
        ) {
            Some((is, id, ss, sd))
        } else {
            None
        };

        if let Some((idx_shape, idx_data, score_shape, score_data)) = pair {
            if idx_shape.len() == 2 && score_shape.len() == 2 {
                let out_batch = usize::try_from(idx_shape[0]).unwrap_or(0);
                let time_steps = usize::try_from(idx_shape[1]).unwrap_or(0);
                for i in 0..chunk_len {
                    let start = i * time_steps;
                    let end = start + time_steps;
                    if i >= out_batch || end > idx_data.len() || end > score_data.len() {
                        results.push(Vec::new());
                        continue;
                    }
                    results.push(dict.decode_ctc_argmax_row(
                        &idx_data[start..end],
                        &score_data[start..end],
                        time_steps,
                    ));
                }
                if profile {
                    eprintln!(
                        "[profile] rec_batch shape={shape:?} valid={chunk_len} mode=gpu_argmax T={time_steps} ort={run_ms:.1}ms ctc={:.2}ms",
                        elapsed_ms(t_ctc)
                    );
                }
                return Ok(());
            } else if idx_shape.len() == 3 && score_shape.len() == 3 {
                let out_batch = usize::try_from(idx_shape[0]).unwrap_or(0);
                let time_steps = usize::try_from(idx_shape[1]).unwrap_or(0);
                let k = usize::try_from(idx_shape[2]).unwrap_or(0);
                let row_stride = time_steps * k;
                for i in 0..chunk_len {
                    let start = i * row_stride;
                    let end = start + row_stride;
                    if i >= out_batch || end > idx_data.len() || end > score_data.len() {
                        results.push(Vec::new());
                        continue;
                    }
                    results.push(dict.decode_ctc_topk_row(
                        &idx_data[start..end],
                        &score_data[start..end],
                        time_steps,
                        k,
                        prior,
                    ));
                }
                if profile {
                    eprintln!(
                        "[profile] rec_batch shape={shape:?} valid={chunk_len} mode=gpu_topk(k={k}) T={time_steps} ort={run_ms:.1}ms ctc={:.2}ms",
                        elapsed_ms(t_ctc)
                    );
                }
                return Ok(());
            }
        }
    }

    let (out_shape, rec_data) = outputs[0].try_extract_tensor::<f32>()?;
    if out_shape.len() != 3 {
        return Err(OcrError::Image(format!(
            "unexpected rec output rank: expected 3, got {}",
            out_shape.len()
        )));
    }
    if use_gpu && has_non_finite_sample(rec_data) {
        return Err(OcrError::Image(
            "GPU rec output contained non-finite values".into(),
        ));
    }

    let out_batch = usize::try_from(out_shape[0]).unwrap_or(0);
    let time_steps = usize::try_from(out_shape[1]).unwrap_or(0);
    let num_classes = usize::try_from(out_shape[2]).unwrap_or(0);
    let row_stride = time_steps * num_classes;

    for i in 0..chunk_len {
        if i >= out_batch {
            results.push(Vec::new());
            continue;
        }
        let start = i * row_stride;
        let end = start + row_stride;
        if end > rec_data.len() {
            results.push(Vec::new());
            continue;
        }
        results.push(dict.decode_ctc_tokens_with_prior(
            &rec_data[start..end],
            time_steps,
            num_classes,
            prior,
        ));
    }
    if profile {
        eprintln!(
            "[profile] rec_batch shape={shape:?} valid={chunk_len} classes={num_classes} T={time_steps} ort={run_ms:.1}ms ctc={:.1}ms",
            elapsed_ms(t_ctc)
        );
    }
    Ok(())
}

fn with_ort_env<T, F>(f: F) -> Result<T, OcrError>
where
    F: FnOnce(&Environment) -> Result<T, OcrError>,
{
    let mut env_guard = ORT_ENV
        .lock()
        .map_err(|_| OcrError::InvalidConfig("ONNX Runtime environment lock poisoned".into()))?;
    if env_guard.is_none() {
        *env_guard = Some(ort::init().build()?);
    }
    let env = env_guard
        .as_ref()
        .ok_or_else(|| OcrError::InvalidConfig("ONNX Runtime environment unavailable".into()))?;
    f(env)
}

fn is_direct_rec_candidate(img: &RgbImage) -> bool {
    let w = img.width();
    let h = img.height();
    w >= 8 && h >= 8 && (h <= 180 || w <= 180 || (w <= 640 && h <= 220))
}

fn has_non_finite_sample(slice: &[f32]) -> bool {
    if slice.is_empty() {
        return false;
    }
    let step = (slice.len() / 256).max(1);
    slice.iter().step_by(step).any(|v| !v.is_finite())
}

fn build_session(
    env: &Environment,
    model_path: &Path,
    intra_threads: usize,
    use_gpu: bool,
) -> Result<(Session, &'static str), OcrError> {
    #[cfg(windows)]
    if use_gpu {
        let dml_attempt = (|| -> Result<Session, OcrError> {
            let mut dml = DirectML::default();
            if let Some(dev_id) = std::env::var("OCR_DML_DEVICE")
                .ok()
                .and_then(|s| s.trim().parse::<i32>().ok())
            {
                dml = dml.with_device_id(dev_id);
            } else {
                dml = dml.with_performance_preference(PerformancePreference::HighPerformance);
            }
            let mut builder = Session::builder(env)?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(ort::Error::<()>::from)?
                // DirectML requires memory pattern optimization and parallel execution disabled;
                // disabling CPU fallback arena prevents retained RAM spikes after inference.
                .with_memory_pattern(false)
                .map_err(ort::Error::<()>::from)?
                .with_parallel_execution(false)
                .map_err(ort::Error::<()>::from)?
                .with_intra_threads(intra_threads)
                .map_err(ort::Error::<()>::from)?
                .with_execution_providers([
                    dml.build().error_on_failure(),
                    CPU::default().with_arena_allocator(false).build(),
                ])
                .map_err(ort::Error::<()>::from)?;
            builder = builder
                .with_config_entry("session.intra_op.allow_spinning", "0")
                .unwrap_or_else(|e| e.recover());
            Ok(builder.commit_from_file(model_path)?)
        })();

        match dml_attempt {
            Ok(session) => return Ok((session, "directml")),
            Err(err) => {
                warn!(
                    model = %model_path.display(),
                    error = %err,
                    "DirectML EP unavailable; falling back to CPU"
                );
            }
        }
    }
    #[cfg(all(not(windows), feature = "webgpu"))]
    if use_gpu {
        let attempt = (|| -> Result<Session, OcrError> {
            let mut builder = Session::builder(env)?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(ort::Error::<()>::from)?
                // Every capture has new tensor shapes: caching plans and buffers for each
                // one makes memory grow with the number of captures.
                .with_memory_pattern(false)
                .map_err(ort::Error::<()>::from)?
                .with_intra_threads(intra_threads)
                .map_err(ort::Error::<()>::from)?
                .with_execution_providers([
                    ort::ep::webgpu::WebGPU::default()
                        .with_storage_buffer_cache_mode(ort::ep::webgpu::BufferCacheMode::Disabled)
                        .with_uniform_buffer_cache_mode(ort::ep::webgpu::BufferCacheMode::Disabled)
                        .with_default_buffer_cache_mode(ort::ep::webgpu::BufferCacheMode::Disabled)
                        .build()
                        .error_on_failure(),
                    CPU::default().with_arena_allocator(false).build(),
                ])
                .map_err(ort::Error::<()>::from)?;
            Ok(builder.commit_from_file(model_path)?)
        })();
        match attempt {
            Ok(session) => return Ok((session, "webgpu")),
            Err(err) => warn!(
                model = %model_path.display(),
                error = %err,
                "WebGPU unavailable; falling back to CPU"
            ),
        }
    }
    let _ = use_gpu;

    // Disable CPU BFC arena & dynamic-shape memory pattern so every intermediate/output
    // tensor is freed immediately back to the OS instead of staying pinned at peak size.
    let mut builder = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(ort::Error::<()>::from)?
        .with_memory_pattern(false)
        .map_err(ort::Error::<()>::from)?
        .with_intra_threads(intra_threads)
        .map_err(ort::Error::<()>::from)?
        .with_execution_providers([CPU::default().with_arena_allocator(false).build()])
        .map_err(ort::Error::<()>::from)?;
    builder = builder
        .with_config_entry("session.intra_op.allow_spinning", "0")
        .unwrap_or_else(|e| e.recover());

    let session = builder.commit_from_file(model_path)?;
    Ok((session, "cpu"))
}

fn effective_crop_width(
    crop: &RgbImage,
    rec_height: u32,
    min_width: u32,
    max_width: u32,
    aspect_scale: f32,
    use_gpu: bool,
) -> u32 {
    let cap_w = max_width.max(min_width).max(64);
    let ratio = (crop.width() as f32 / crop.height().max(1) as f32) * aspect_scale;
    let target_w = ((rec_height as f32 * ratio).ceil() as u32).clamp(1, cap_w);
    let eff = target_w.max(min_width.max(64));
    preprocess::bucket_rec_width(eff, cap_w, use_gpu)
}

/// Partition aspect-ratio-sorted crops into batches of at most `max_batch`, splitting early
/// when width jumps `> 1.35x` or total `batch * width` exceeds the memory budget so peak
/// `[B, T, 18708]` output tensors stay compact (~20-30 MB) on low-RAM computers.
fn plan_width_bounded_batches(
    crops: &[&RgbImage],
    max_batch: usize,
    rec_height: u32,
    min_width: u32,
    max_width: u32,
    aspect_scale: f32,
    use_gpu: bool,
) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut i = 0usize;
    let ratio_limit = if use_gpu { 1.65 } else { 1.35 };
    let max_batch_px: u32 = if use_gpu { 3072 } else { 2048 };
    while i < crops.len() {
        let first_w =
            effective_crop_width(crops[i], rec_height, min_width, max_width, aspect_scale, use_gpu);
        let max_allowed = ((first_w as f32) * ratio_limit).ceil() as u32;
        let mut end = i + 1;
        while end < crops.len() && (end - i) < max_batch {
            let next_w = effective_crop_width(
                crops[end],
                rec_height,
                min_width,
                max_width,
                aspect_scale,
                use_gpu,
            );
            let next_count = (end - i + 1) as u32;
            if next_w > max_allowed || next_count.saturating_mul(next_w) > max_batch_px {
                break;
            }
            end += 1;
        }
        ranges.push((i, end));
        i = end;
    }
    ranges
}

fn elapsed_ms(start: Instant) -> f32 {
    start.elapsed().as_secs_f32() * 1000.0
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use image::{Rgb, RgbImage};

    use super::*;

    #[test]
    fn splits_sorted_batches_before_wide_outlier_to_avoid_zero_padding() {
        let a = RgbImage::from_pixel(160, 24, Rgb([255, 255, 255])); // 320px at h=48
        let b = RgbImage::from_pixel(190, 24, Rgb([255, 255, 255])); // 384px at h=48
        let c = RgbImage::from_pixel(800, 24, Rgb([255, 255, 255])); // 1600px at h=48
        let refs = [&a, &b, &c];

        let batches = plan_width_bounded_batches(&refs, 8, 48, 320, 3072, 1.0, false);
        assert_eq!(batches, vec![(0, 2), (2, 3)]);
    }
}