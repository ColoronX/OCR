//! Neural table structure recognition for `PP-Structure`:
//! - Base lightweight model: `PaddlePaddle/SLANet_plus_onnx` (~7.8 MB, 488x488)
//! - Optional `PP-StructureV3` upgrade: `PP-LCNet_x1_0_table_cls` (wired/wireless) +
//!   `SLANeXt_wired` / `SLANeXt_wireless` (512x512)
//!
//! Aligns `PP-OCRv6` `TextLine` boxes to predicted `<td>` cell boxes (`TableMatch`) and renders
//! `colspan`/`rowspan`-aware TSV or Markdown tables.

use std::fs;
use std::path::Path;

use fast_image_resize::FilterType;
use image::RgbImage;
use ort::environment::Environment;
use ort::ep::CPU;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use yaml_rust2::{Yaml, YamlLoader};

use crate::preprocess;
use crate::{OcrError, Rect, TextLine};

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoxShape {
    /// Coordinates normalized to original image `(orig_w, orig_h)` (`SLANet` / `SLANet_plus` default).
    Ori,
    /// Coordinates normalized to square padded input `(max_len, max_len)` (`TableMaster`).
    Pad,
}

#[derive(Debug, Clone)]
struct TableModelConfig {
    max_len: u32,
    raw_dict: Vec<String>,
    merge_no_span_structure: bool,
    box_shape: BoxShape,
}

impl TableModelConfig {
    fn from_path(path: &Path) -> Result<Self, OcrError> {
        let raw = fs::read_to_string(path).map_err(|source| OcrError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let is_yaml = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("yml") || e.eq_ignore_ascii_case("yaml"));
        if is_yaml {
            Self::from_yaml_str(&raw)
        } else {
            Self::from_dict_txt(&raw)
        }
    }

    fn from_dict_txt(txt: &str) -> Result<Self, OcrError> {
        let stripped = txt.strip_prefix('\u{feff}').unwrap_or(txt);
        let raw_dict: Vec<String> = stripped
            .lines()
            .map(|l| l.trim_end_matches('\r').to_string())
            .filter(|l| !l.is_empty())
            .collect();
        if raw_dict.is_empty() {
            return Err(OcrError::ConfigParse("table structure dict is empty".into()));
        }
        Ok(Self {
            max_len: 488,
            raw_dict,
            merge_no_span_structure: true,
            box_shape: BoxShape::Ori,
        })
    }

    fn from_yaml_str(yaml_text: &str) -> Result<Self, OcrError> {
        let stripped = yaml_text.strip_prefix('\u{feff}').unwrap_or(yaml_text);
        let docs = YamlLoader::load_from_str(stripped)
            .map_err(|e| OcrError::ConfigParse(e.to_string()))?;
        let doc = docs
            .first()
            .ok_or_else(|| OcrError::ConfigParse("empty table inference.yml".into()))?;

        let mut max_len = 488u32;
        if let Some(ops) = doc["PreProcess"]["transform_ops"].as_vec() {
            for op in ops {
                if let Some(len) = op["ResizeTableImage"]["max_len"].as_i64() {
                    if (128..=1024).contains(&len) {
                        max_len = len as u32;
                    }
                }
            }
        }

        let post = &doc["PostProcess"];
        let list_node = post["character_dict"]
            .as_vec()
            .or_else(|| doc["character_dict"].as_vec())
            .ok_or_else(|| {
                OcrError::ConfigParse(
                    "missing `PostProcess.character_dict` in table inference.yml".into(),
                )
            })?;

        let mut raw_dict = Vec::with_capacity(list_node.len());
        for item in list_node {
            if let Some(s) = yaml_str(item) {
                raw_dict.push(s);
            }
        }
        if raw_dict.is_empty() {
            return Err(OcrError::ConfigParse(
                "table character_dict in inference.yml is empty".into(),
            ));
        }

        let merge_no_span_structure = post["merge_no_span_structure"]
            .as_bool()
            .or_else(|| doc["merge_no_span_structure"].as_bool())
            .unwrap_or(true);

        let box_shape = match post["box_shape"]
            .as_str()
            .or_else(|| doc["Global"]["box_shape"].as_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("pad") => BoxShape::Pad,
            _ => BoxShape::Ori,
        };

        Ok(Self {
            max_len,
            raw_dict,
            merge_no_span_structure,
            box_shape,
        })
    }

    /// Reconcile the YAML vocabulary with the exact ONNX `structure_probs` class dimension.
    fn resolve_vocab(&self, num_classes: usize) -> Vec<String> {
        let merged = build_merged_dict(&self.raw_dict);
        let mut cand_merged = Vec::with_capacity(merged.len() + 2);
        cand_merged.push("sos".to_string());
        cand_merged.extend(merged);
        cand_merged.push("eos".to_string());

        let mut cand_plain = Vec::with_capacity(self.raw_dict.len() + 2);
        cand_plain.push("sos".to_string());
        cand_plain.extend(self.raw_dict.iter().cloned());
        cand_plain.push("eos".to_string());

        if self.merge_no_span_structure && cand_merged.len() == num_classes {
            cand_merged
        } else if cand_plain.len() == num_classes {
            cand_plain
        } else if cand_merged.len() == num_classes {
            cand_merged
        } else if self.raw_dict.len() == num_classes {
            self.raw_dict.clone()
        } else if self.merge_no_span_structure {
            cand_merged
        } else {
            cand_plain
        }
    }
}

struct StructureModel {
    session: Session,
    config: TableModelConfig,
    /// `SLANet_plus` trains `loc_preds` (`loc_weight = 2.0`), whereas `SLANeXt_wired`/`wireless`
    /// are trained with `loc_weight = 0.0` (structure-only; cell bboxes must be synthesized).
    has_trained_bboxes: bool,
}

impl StructureModel {
    fn load(
        env: &Environment,
        model_path: &Path,
        config_path: &Path,
        intra_threads: usize,
        has_trained_bboxes: bool,
    ) -> Result<Self, OcrError> {
        let config = TableModelConfig::from_path(config_path)?;
        // Run SLANet/SLANeXt on CPU: their ONNX `Loop` nodes avoid DirectML Loop compatibility issues
        // while staying ~80-150ms per table capture.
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
        Ok(Self {
            session,
            config,
            has_trained_bboxes,
        })
    }

    fn predict(&mut self, image: &RgbImage) -> Result<StructurePrediction, OcrError> {
        let max_len = self.config.max_len;
        let data = build_table_tensor(image, max_len)?;
        let input = Tensor::from_array(([1_usize, 3, max_len as usize, max_len as usize], data))?;
        let outputs = self.session.run(ort::inputs![input])?;
        if outputs.len() < 2 {
            return Err(OcrError::Image(format!(
                "expected 2 table structure outputs (loc_preds, structure_probs), got {}",
                outputs.len()
            )));
        }

        let (s0, d0) = outputs[0].try_extract_tensor::<f32>()?;
        let (s1, d1) = outputs[1].try_extract_tensor::<f32>()?;
        if s0.len() != 3 || s1.len() != 3 {
            return Err(OcrError::Image(
                "unexpected table structure output rank (expected rank 3)".into(),
            ));
        }

        let dim0 = usize::try_from(s0[2]).unwrap_or(0);
        let dim1 = usize::try_from(s1[2]).unwrap_or(0);
        let (loc_shape, loc_data, prob_shape, prob_data) = if dim0 <= 8 && dim1 > 8 {
            (s0, d0, s1, d1)
        } else if dim1 <= 8 && dim0 > 8 {
            (s1, d1, s0, d0)
        } else {
            return Err(OcrError::Image(format!(
                "could not distinguish loc_preds and structure_probs (dims {dim0}, {dim1})"
            )));
        };

        let seq_len = usize::try_from(prob_shape[1])
            .unwrap_or(0)
            .min(usize::try_from(loc_shape[1]).unwrap_or(0));
        let num_classes = usize::try_from(prob_shape[2]).unwrap_or(0);
        let loc_dim = usize::try_from(loc_shape[2]).unwrap_or(0);
        let vocab = self.config.resolve_vocab(num_classes);

        Ok(decode_structure(
            loc_data,
            loc_dim,
            prob_data,
            seq_len,
            num_classes,
            &vocab,
            image.width(),
            image.height(),
            self.config.box_shape,
            self.has_trained_bboxes,
        ))
    }
}

#[derive(Debug, Clone)]
struct StructurePrediction {
    tokens: Vec<String>,
    cell_boxes: Vec<Rect>,
    has_trained_bboxes: bool,
}

/// Resolved table HTML structure tokens and pixel-space cell bounding boxes.
#[derive(Debug, Clone)]
pub(crate) struct PredictedTable {
    pub tokens: Vec<String>,
    pub cell_boxes: Vec<Rect>,
}

/// Optional neural table-structure engine held by `OcrEngine`.
pub struct TableRecognizer {
    base_slanet: Option<StructureModel>,
    table_cls: Option<Session>,
    slanext_wired: Option<StructureModel>,
    slanext_wireless: Option<StructureModel>,
}

impl TableRecognizer {
    pub fn load_optional(
        env: &Environment,
        paths: &crate::ModelPaths,
        intra_threads: usize,
    ) -> Result<Option<Self>, OcrError> {
        let base_slanet = match (&paths.table_model, &paths.table_config) {
            (Some(m), Some(c)) => Some(StructureModel::load(env, m, c, intra_threads, true)?),
            _ => None,
        };
        let slanext_wired = match (&paths.slanext_wired_model, &paths.slanext_wired_config) {
            (Some(m), Some(c)) => Some(StructureModel::load(env, m, c, intra_threads, false)?),
            _ => None,
        };
        let slanext_wireless = match (&paths.slanext_wireless_model, &paths.slanext_wireless_config)
        {
            (Some(m), Some(c)) => Some(StructureModel::load(env, m, c, intra_threads, false)?),
            _ => None,
        };
        let table_cls = match &paths.table_cls_model {
            Some(p) => {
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
                Some(builder.commit_from_file(p)?)
            }
            None => None,
        };

        if base_slanet.is_none() && slanext_wired.is_none() && slanext_wireless.is_none() {
            return Ok(None);
        }

        Ok(Some(Self {
            base_slanet,
            table_cls,
            slanext_wired,
            slanext_wireless,
        }))
    }

    #[must_use]
    pub fn has_pp_structure_v3(&self) -> bool {
        self.slanext_wired.is_some() || self.slanext_wireless.is_some()
    }

    /// Predict table HTML structure tokens and pixel-space cell bounding boxes.
    ///
    /// Prefers `SLANet_plus` (`base_slanet`) whenever available because it is trained with
    /// both HTML structure and cell bounding boxes (`loc_weight = 2.0`), falling back to
    /// `SLANeXt` + geometric cell projection only when `SLANet_plus` is absent or misses.
    pub(crate) fn predict_for_ocr(
        &mut self,
        image: &RgbImage,
        ocr_lines: &[TextLine],
    ) -> Result<PredictedTable, OcrError> {
        let mut pred = if let Some(base) = &mut self.base_slanet {
            base.predict(image)?
        } else {
            let is_wired = self.classify_wired(image)?;
            if is_wired {
                if let Some(m) = &mut self.slanext_wired {
                    m.predict(image)?
                } else if let Some(m) = &mut self.slanext_wireless {
                    m.predict(image)?
                } else {
                    return Err(OcrError::Image("no table structure model loaded".into()));
                }
            } else if let Some(m) = &mut self.slanext_wireless {
                m.predict(image)?
            } else if let Some(m) = &mut self.slanext_wired {
                m.predict(image)?
            } else {
                return Err(OcrError::Image("no table structure model loaded".into()));
            }
        };

        // If SLANet_plus returned degenerate structure (< 2 cells or collapsed all rows into 1 <tr>)
        // and SLANeXt is installed, retry with SLANeXt.
        let tr_count = pred.tokens.iter().filter(|t| t.as_str() == "<tr>").count();
        if pred.has_trained_bboxes
            && (pred.cell_boxes.len() < 2 || tr_count < 2)
            && self.has_pp_structure_v3()
        {
            let is_wired = self.classify_wired(image).unwrap_or(true);
            let alt = if is_wired {
                self.slanext_wired
                    .as_mut()
                    .or(self.slanext_wireless.as_mut())
            } else {
                self.slanext_wireless
                    .as_mut()
                    .or(self.slanext_wired.as_mut())
            };
            if let Some(m) = alt {
                if let Ok(cand) = m.predict(image) {
                    let cand_tr = cand.tokens.iter().filter(|t| t.as_str() == "<tr>").count();
                    if cand_tr > tr_count
                        || (cand_tr == tr_count && cand.cell_boxes.len() > pred.cell_boxes.len())
                    {
                        pred = cand;
                    }
                }
            }
        }

        let fw = image.width() as f32;
        let fh = image.height() as f32;
        let boxes_valid =
            pred.has_trained_bboxes && cell_boxes_look_valid(&pred.cell_boxes, fw, fh);
        let cell_boxes = if boxes_valid {
            pred.cell_boxes
        } else {
            synthesize_cell_boxes_from_structure(&pred.tokens, ocr_lines, fw, fh)
        };

        Ok(PredictedTable {
            tokens: pred.tokens,
            cell_boxes,
        })
    }

    /// Predict table HTML structure + cells and match `ocr_lines` into `(tsv_or_markdown, html)`.
    pub fn recognize_table_with_html(
        &mut self,
        image: &RgbImage,
        ocr_lines: &[TextLine],
        markdown: bool,
    ) -> Result<(String, String), OcrError> {
        let pred = self.predict_for_ocr(image, ocr_lines)?;
        let html = assemble_table_html(&pred.tokens, &pred.cell_boxes, ocr_lines);
        let plain = render_html_table(&html, markdown);
        Ok((plain, html))
    }

    /// Predict table HTML structure + cells and match `ocr_lines` into a clean TSV or Markdown table.
    pub fn recognize_table(
        &mut self,
        image: &RgbImage,
        ocr_lines: &[TextLine],
        markdown: bool,
    ) -> Result<String, OcrError> {
        self.recognize_table_with_html(image, ocr_lines, markdown)
            .map(|(plain, _)| plain)
    }

    fn classify_wired(&mut self, image: &RgbImage) -> Result<bool, OcrError> {
        let Some(sess) = &mut self.table_cls else {
            return Ok(self.slanext_wired.is_some() && self.base_slanet.is_none());
        };
        let data = preprocess::build_doc_ori_tensor(image)?;
        let input = Tensor::from_array(([1_usize, 3, 224, 224], data))?;
        let outputs = sess.run(ort::inputs![input])?;
        let (_, scores) = outputs[0].try_extract_tensor::<f32>()?;
        if scores.len() < 2 {
            return Ok(true);
        }
        // Class 0 = wired_table, class 1 = wireless_table.
        Ok(scores[0] >= scores[1])
    }
}

fn build_table_tensor(src: &RgbImage, max_len: u32) -> Result<Vec<f32>, OcrError> {
    let w = src.width();
    let h = src.height();
    if w == 0 || h == 0 {
        return Err(OcrError::Image("table image has zero dimensions".into()));
    }

    let max_dim = w.max(h) as f32;
    let scale = max_len as f32 / max_dim;
    let rw = ((w as f32 * scale).round() as u32).clamp(1, max_len);
    let rh = ((h as f32 * scale).round() as u32).clamp(1, max_len);
    let resized = preprocess::resize_rgb(src, rw, rh, FilterType::Bilinear)?;

    let side = max_len as usize;
    let plane = side * side;
    let mut data = vec![0.0_f32; 3 * plane];
    let raw = resized.as_raw();
    let rw_u = rw as usize;

    for y in 0..(rh as usize) {
        let dst_row = y * side;
        let src_row = y * rw_u;
        for x in 0..rw_u {
            let s = (src_row + x) * 3;
            let d = dst_row + x;
            let b = f32::from(raw[s + 2]) / 255.0;
            let g = f32::from(raw[s + 1]) / 255.0;
            let r = f32::from(raw[s]) / 255.0;

            data[d] = (b - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
            data[plane + d] = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
            data[2 * plane + d] = (r - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
        }
    }

    Ok(data)
}

#[allow(clippy::too_many_arguments)]
fn decode_structure(
    loc_data: &[f32],
    loc_dim: usize,
    prob_data: &[f32],
    seq_len: usize,
    num_classes: usize,
    vocab: &[String],
    orig_w: u32,
    orig_h: u32,
    box_shape: BoxShape,
    has_trained_bboxes: bool,
) -> StructurePrediction {
    let fw = orig_w.max(1) as f32;
    let fh = orig_h.max(1) as f32;

    let mut tokens = Vec::new();
    let mut cell_boxes = Vec::new();

    for t in 0..seq_len {
        let p_start = t * num_classes;
        let p_end = p_start + num_classes;
        if p_end > prob_data.len() {
            break;
        }
        let step = &prob_data[p_start..p_end];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in step.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }

        let Some(tok) = vocab.get(best_idx) else {
            continue;
        };
        if t > 0 && tok == "eos" {
            break;
        }
        if tok == "sos" || tok == "eos" {
            continue;
        }

        if tok == "<td>" || tok == "<td" || tok == "<td></td>" {
            let l_start = t * loc_dim;
            let l_end = l_start + loc_dim;
            let rect = if l_end <= loc_data.len() {
                decode_cell_rect(&loc_data[l_start..l_end], fw, fh, box_shape)
            } else {
                Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 0.0,
                    height: 0.0,
                }
            };
            cell_boxes.push(rect);
        }

        tokens.push(tok.clone());
    }

    StructurePrediction {
        tokens,
        cell_boxes,
        has_trained_bboxes,
    }
}

/// Decode a single normalized `loc_preds` vector into original image pixels.
///
/// In `SLANet` / `SLANet_plus`, `TableBoxEncode` runs before `ResizeTableImage` and
/// `PaddingTableImage`, so `x` is normalized by `orig_w` and `y` by `orig_h` (`BoxShape::Ori`).
/// Only `TableMaster` (`BoxShape::Pad`) normalizes both axes by `max(orig_w, orig_h)`.
fn decode_cell_rect(loc: &[f32], fw: f32, fh: f32, box_shape: BoxShape) -> Rect {
    if loc.iter().any(|v| !v.is_finite()) {
        return Rect {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 0.0,
        };
    }
    let (scale_x, scale_y) = match box_shape {
        BoxShape::Ori => (fw, fh),
        BoxShape::Pad => {
            let max_dim = fw.max(fh);
            (max_dim, max_dim)
        }
    };

    if loc.len() >= 8 {
        let xs = [loc[0], loc[2], loc[4], loc[6]];
        let ys = [loc[1], loc[3], loc[5], loc[7]];
        let x0 = (xs.into_iter().fold(f32::INFINITY, f32::min) * scale_x).clamp(0.0, fw);
        let x1 = (xs.into_iter().fold(f32::NEG_INFINITY, f32::max) * scale_x).clamp(0.0, fw);
        let y0 = (ys.into_iter().fold(f32::INFINITY, f32::min) * scale_y).clamp(0.0, fh);
        let y1 = (ys.into_iter().fold(f32::NEG_INFINITY, f32::max) * scale_y).clamp(0.0, fh);
        Rect {
            x: x0,
            y: y0,
            width: (x1 - x0).max(0.0),
            height: (y1 - y0).max(0.0),
        }
    } else if loc.len() >= 4 {
        let (x0, y0, x1, y1) = if loc[2] > loc[0] && loc[3] > loc[1] {
            (
                loc[0] * scale_x,
                loc[1] * scale_y,
                loc[2] * scale_x,
                loc[3] * scale_y,
            )
        } else {
            let cx = loc[0] * scale_x;
            let cy = loc[1] * scale_y;
            let hw = loc[2].abs() * scale_x * 0.5;
            let hh = loc[3].abs() * scale_y * 0.5;
            (cx - hw, cy - hh, cx + hw, cy + hh)
        };
        let x0 = x0.clamp(0.0, fw);
        let y0 = y0.clamp(0.0, fh);
        let x1 = x1.clamp(0.0, fw);
        let y1 = y1.clamp(0.0, fh);
        Rect {
            x: x0,
            y: y0,
            width: (x1 - x0).max(0.0),
            height: (y1 - y0).max(0.0),
        }
    } else {
        Rect {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 0.0,
        }
    }
}

/// Reject degenerate / untrained `loc_preds` (e.g. collapsed zero-area boxes).
fn cell_boxes_look_valid(boxes: &[Rect], fw: f32, fh: f32) -> bool {
    if boxes.is_empty() {
        return false;
    }
    let valid_count = boxes
        .iter()
        .filter(|b| b.width >= 2.0 && b.height >= 2.0)
        .count();
    if valid_count * 2 < boxes.len() {
        return false;
    }
    if boxes.len() >= 2 {
        let mut min_cx = f32::INFINITY;
        let mut max_cx = f32::NEG_INFINITY;
        let mut min_cy = f32::INFINITY;
        let mut max_cy = f32::NEG_INFINITY;
        for b in boxes {
            if b.width >= 2.0 && b.height >= 2.0 {
                min_cx = min_cx.min(b.center_x());
                max_cx = max_cx.max(b.center_x());
                min_cy = min_cy.min(b.center_y());
                max_cy = max_cy.max(b.center_y());
            }
        }
        let span_x = (max_cx - min_cx).max(0.0);
        let span_y = (max_cy - min_cy).max(0.0);
        if span_x < fw * 0.12 && span_y < fh * 0.12 {
            return false;
        }
    }
    true
}

/// Synthesize pixel-accurate cell bounding boxes for structure-only models (`SLANeXt`) by
/// projecting the predicted `(row, col, colspan, rowspan)` grid onto visual row/column bands
/// derived from the OCR line boxes.
fn synthesize_cell_boxes_from_structure(
    structure_tokens: &[String],
    ocr_lines: &[TextLine],
    fw: f32,
    fh: f32,
) -> Vec<Rect> {
    // 1. Extract per-row `(cell_idx, colspan, rowspan)` tuples from structure tokens.
    let mut raw_rows: Vec<Vec<(usize, usize, usize)>> = Vec::new();
    let mut cur_row: Vec<(usize, usize, usize)> = Vec::new();
    let mut cell_idx = 0usize;
    let mut i = 0usize;
    while i < structure_tokens.len() {
        let tok = structure_tokens[i].as_str();
        if tok == "<tr>" {
            if !cur_row.is_empty() {
                raw_rows.push(std::mem::take(&mut cur_row));
            }
        } else if tok == "</tr>" {
            if !cur_row.is_empty() {
                raw_rows.push(std::mem::take(&mut cur_row));
            }
        } else if tok == "<td></td>" || tok == "<td>" {
            cur_row.push((cell_idx, 1, 1));
            cell_idx += 1;
        } else if tok == "<td" {
            let mut attrs = String::new();
            i += 1;
            while i < structure_tokens.len() && structure_tokens[i] != ">" {
                attrs.push_str(&structure_tokens[i]);
                i += 1;
            }
            let lower = attrs.to_ascii_lowercase();
            let cs = parse_span_attr(&lower, "colspan");
            let rs = parse_span_attr(&lower, "rowspan");
            cur_row.push((cell_idx, cs, rs));
            cell_idx += 1;
        }
        i += 1;
    }
    if !cur_row.is_empty() {
        raw_rows.push(cur_row);
    }

    let total_cells = cell_idx;
    if total_cells == 0 || raw_rows.is_empty() {
        return Vec::new();
    }

    // 2. Map every `cell_idx` to `(row_start, row_end, col_start, col_end)`.
    let mut occupied: Vec<Vec<bool>> = Vec::new();
    let mut placements: Vec<(usize, usize, usize, usize)> = vec![(0, 1, 0, 1); total_cells];
    let mut max_cols = 1usize;

    for (r_idx, row) in raw_rows.iter().enumerate() {
        if occupied.len() <= r_idx {
            occupied.resize_with(r_idx + 1, Vec::new);
        }
        let mut c_idx = 0usize;
        for &(cid, colspan, rowspan) in row {
            while c_idx < occupied[r_idx].len() && occupied[r_idx][c_idx] {
                c_idx += 1;
            }
            for dr in 0..rowspan {
                let tr = r_idx + dr;
                if occupied.len() <= tr {
                    occupied.resize_with(tr + 1, Vec::new);
                }
                if occupied[tr].len() < c_idx + colspan {
                    occupied[tr].resize(c_idx + colspan, false);
                }
                for dc in 0..colspan {
                    occupied[tr][c_idx + dc] = true;
                }
            }
            placements[cid] = (r_idx, r_idx + rowspan, c_idx, c_idx + colspan);
            max_cols = max_cols.max(c_idx + colspan);
            c_idx += colspan;
        }
    }
    let num_rows = occupied.len().max(1);
    let num_cols = max_cols.max(1);

    // 3. Derive row Y-bands and column X-bands from OCR line geometry, falling back to uniform grids.
    let rects: Vec<Rect> = ocr_lines
        .iter()
        .filter(|l| !l.text.trim().is_empty())
        .map(|l| l.quad.bounding_rect())
        .collect();

    let row_bands = estimate_row_bands(&rects, num_rows, fh);
    let col_bands = estimate_col_bands(&rects, num_cols, fw);

    placements
        .into_iter()
        .map(|(r0, r1, c0, c1)| {
            let (y0, _) = row_bands[r0.min(num_rows - 1)];
            let (_, y1) = row_bands[(r1.saturating_sub(1)).min(num_rows - 1)];
            let (x0, _) = col_bands[c0.min(num_cols - 1)];
            let (_, x1) = col_bands[(c1.saturating_sub(1)).min(num_cols - 1)];
            Rect {
                x: x0,
                y: y0,
                width: (x1 - x0).max(1.0),
                height: (y1 - y0).max(1.0),
            }
        })
        .collect()
}

fn estimate_row_bands(rects: &[Rect], num_rows: usize, fh: f32) -> Vec<(f32, f32)> {
    let mut y_clusters: Vec<(f32, f32)> = Vec::new();
    let mut sorted = rects.to_vec();
    sorted.sort_by(|a, b| a.center_y().total_cmp(&b.center_y()));

    for r in &sorted {
        if let Some(last) = y_clusters.last_mut() {
            let row_rect = Rect {
                x: 0.0,
                y: last.0,
                width: 1.0,
                height: (last.1 - last.0).max(1.0),
            };
            if r.y_overlap_ratio(&row_rect) >= 0.45 {
                last.0 = last.0.min(r.y);
                last.1 = last.1.max(r.bottom());
                continue;
            }
        }
        y_clusters.push((r.y, r.bottom()));
    }

    if !y_clusters.is_empty() {
        // Merge closest vertical bands (e.g. stacked multi-line text inside a single row)
        // or split widest bands until the cluster count matches the model's `num_rows`.
        let adapted = adapt_clusters_to_target(y_clusters, num_rows);
        return expand_band_boundaries(&adapted, 0.0, fh);
    }

    let step = fh.max(1.0) / num_rows as f32;
    (0..num_rows)
        .map(|idx| (idx as f32 * step, (idx + 1) as f32 * step))
        .collect()
}

fn estimate_col_bands(rects: &[Rect], num_cols: usize, fw: f32) -> Vec<(f32, f32)> {
    if !rects.is_empty() && num_cols >= 2 {
        let mut widths: Vec<f32> = rects.iter().map(|r| r.width).collect();
        widths.sort_by(f32::total_cmp);
        let med_w = widths[widths.len() / 2].max(1.0);

        let mut intervals: Vec<(f32, f32)> = rects
            .iter()
            .filter(|r| r.width <= (med_w * 2.4).max(fw / num_cols as f32 * 1.15))
            .map(|r| (r.x, r.right()))
            .collect();
        if intervals.is_empty() {
            intervals = rects.iter().map(|r| (r.x, r.right())).collect();
        }
        intervals.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut x_clusters: Vec<(f32, f32)> = Vec::new();
        for (x0, x1) in intervals {
            if let Some(last) = x_clusters.last_mut() {
                if x0 <= last.1 + 2.0 {
                    last.1 = last.1.max(x1);
                    continue;
                }
            }
            x_clusters.push((x0, x1));
        }

        if !x_clusters.is_empty() {
            let adapted = adapt_clusters_to_target(x_clusters, num_cols);
            return expand_band_boundaries(&adapted, 0.0, fw);
        }
    }

    let step = fw.max(1.0) / num_cols as f32;
    (0..num_cols)
        .map(|idx| (idx as f32 * step, (idx + 1) as f32 * step))
        .collect()
}

/// Merge the closest adjacent intervals (when `clusters.len() > target`, e.g. multi-line cells
/// or multi-word columns) or bisect the widest interval (when `< target`, e.g. empty column)
/// while preserving non-uniform column/row widths.
fn adapt_clusters_to_target(mut clusters: Vec<(f32, f32)>, target: usize) -> Vec<(f32, f32)> {
    let target = target.max(1);
    while clusters.len() > target {
        let mut best_idx = 0usize;
        let mut best_gap = f32::INFINITY;
        for i in 0..(clusters.len() - 1) {
            let gap = clusters[i + 1].0 - clusters[i].1;
            if gap < best_gap {
                best_gap = gap;
                best_idx = i;
            }
        }
        let next = clusters.remove(best_idx + 1);
        clusters[best_idx].1 = clusters[best_idx].1.max(next.1);
    }
    while clusters.len() < target {
        let Some((widest_idx, &(lo, hi))) = clusters
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| (a.1 - a.0).total_cmp(&(b.1 - b.0)))
        else {
            break;
        };
        let mid = (lo + hi) * 0.5;
        clusters[widest_idx] = (lo, mid);
        clusters.insert(widest_idx + 1, (mid, hi));
    }
    clusters
}

fn expand_band_boundaries(clusters: &[(f32, f32)], min_bound: f32, max_bound: f32) -> Vec<(f32, f32)> {
    let n = clusters.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let lo = if i == 0 {
            min_bound
        } else {
            (clusters[i - 1].1 + clusters[i].0) * 0.5
        };
        let hi = if i + 1 == n {
            max_bound
        } else {
            (clusters[i].1 + clusters[i + 1].0) * 0.5
        };
        out.push((lo, hi.max(lo + 1.0)));
    }
    out
}

/// Align `ocr_lines` to `cell_boxes` (`TableMatch`) and assemble an HTML `<table>`.
#[must_use]
pub fn assemble_table_html(
    structure_tokens: &[String],
    cell_boxes: &[Rect],
    ocr_lines: &[TextLine],
) -> String {
    let mut cell_items: Vec<Vec<(Rect, &str)>> = vec![Vec::new(); cell_boxes.len()];

    if !cell_boxes.is_empty() {
        for line in ocr_lines {
            let text = line.text.trim();
            if text.is_empty() {
                continue;
            }
            let r = line.quad.bounding_rect();
            let mut best_cell = 0usize;
            let mut best_key = (0.0_f32, f32::INFINITY, f32::INFINITY, f32::INFINITY);

            for (c_idx, &cb) in cell_boxes.iter().enumerate() {
                if cb.width <= 0.5 || cb.height <= 0.5 {
                    continue;
                }
                let ix0 = r.x.max(cb.x);
                let iy0 = r.y.max(cb.y);
                let ix1 = r.right().min(cb.right());
                let iy1 = r.bottom().min(cb.bottom());
                let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
                let containment = inter / r.area().max(1.0);
                let area = cb.area();
                // Distance from OCR center to the cell's boundary (0 when inside, small near edge
                // of a wide column instead of jumping to a narrow neighbor's closer center).
                let edge_dx = (cb.x - r.center_x())
                    .max(r.center_x() - cb.right())
                    .max(0.0);
                let edge_dy = (cb.y - r.center_y())
                    .max(r.center_y() - cb.bottom())
                    .max(0.0);
                let edge_dist = edge_dx + edge_dy;
                let center_dist =
                    (r.center_x() - cb.center_x()).abs() + (r.center_y() - cb.center_y()).abs();

                let better = if containment > best_key.0 + 0.05 {
                    true
                } else if (containment - best_key.0).abs() <= 0.05 {
                    if containment > 0.5 {
                        // When multiple overlapping cells contain the line, prefer the tighter cell.
                        area + 1e-3 < best_key.1
                            || ((area - best_key.1).abs() <= 1e-3 && center_dist < best_key.3)
                    } else {
                        edge_dist + 1e-3 < best_key.2
                            || ((edge_dist - best_key.2).abs() <= 1e-3
                                && center_dist < best_key.3)
                    }
                } else {
                    false
                };
                if better {
                    best_key = (containment, area, edge_dist, center_dist);
                    best_cell = c_idx;
                }
            }
            cell_items[best_cell].push((r, text));
        }
    }

    let cell_texts: Vec<String> = cell_items
        .into_iter()
        .map(|mut items| {
            items.sort_by(|(a, _), (b, _)| {
                let tol = a.height.min(b.height) * 0.5;
                if (a.center_y() - b.center_y()).abs() <= tol {
                    a.x.total_cmp(&b.x)
                } else {
                    a.center_y().total_cmp(&b.center_y())
                }
            });
            items
                .into_iter()
                .map(|(_, s)| escape_html_text(s))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();

    let mut html = String::from("<table>");
    let mut cell_idx = 0usize;
    let mut i = 0usize;
    while i < structure_tokens.len() {
        let tok = structure_tokens[i].as_str();
        if tok == "<td></td>" {
            let txt = cell_texts.get(cell_idx).map_or("", String::as_str);
            cell_idx += 1;
            html.push_str("<td>");
            html.push_str(txt);
            html.push_str("</td>");
        } else if tok == "<td>" {
            let txt = cell_texts.get(cell_idx).map_or("", String::as_str);
            cell_idx += 1;
            html.push_str("<td>");
            html.push_str(txt);
        } else if tok == "<td" {
            let txt = cell_texts.get(cell_idx).map_or("", String::as_str);
            cell_idx += 1;
            html.push_str("<td");
            i += 1;
            while i < structure_tokens.len() && structure_tokens[i] != ">" {
                html.push_str(&structure_tokens[i]);
                i += 1;
            }
            html.push('>');
            html.push_str(txt);
        } else {
            html.push_str(tok);
        }
        i += 1;
    }
    html.push_str("</table>");
    html
}

/// Render an HTML `<table>` (handling both `colspan` and `rowspan`) as clean TSV or Markdown.
#[must_use]
pub fn render_html_table(raw: &str, markdown: bool) -> String {
    let lower = raw.to_ascii_lowercase();
    if !lower.contains("<tr") {
        // Never emit raw empty `<table></table>` tags when the structure model produced no rows.
        if lower.contains("<table") {
            return String::new();
        }
        return raw.trim().to_string();
    }

    // Parse rows with `(text, colspan, rowspan)` tuples.
    let mut parsed_rows: Vec<Vec<(String, usize, usize)>> = Vec::new();
    let mut pos = 0usize;
    while let Some(rel_tr) = lower[pos..].find("<tr") {
        let tr_open = pos + rel_tr;
        let Some(rel_gt) = lower[tr_open..].find('>') else {
            break;
        };
        let row_start = tr_open + rel_gt + 1;
        let row_end = lower[row_start..]
            .find("</tr>")
            .map_or(raw.len(), |r| row_start + r);

        let mut cells = Vec::new();
        let mut cpos = row_start;
        while cpos < row_end {
            let next_td = lower[cpos..row_end].find("<td");
            let next_th = lower[cpos..row_end].find("<th");
            let next_cell = match (next_td, next_th) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            };
            let Some(rel_c) = next_cell else {
                break;
            };
            let tag_start = cpos + rel_c;
            let is_th = lower[tag_start..].starts_with("<th");
            let Some(rel_cgt) = lower[tag_start..row_end].find('>') else {
                break;
            };
            let header = &lower[tag_start..tag_start + rel_cgt];
            let colspan = parse_span_attr(header, "colspan");
            let rowspan = parse_span_attr(header, "rowspan");
            let body_start = tag_start + rel_cgt + 1;
            let close_tag = if is_th { "</th>" } else { "</td>" };
            let body_end = lower[body_start..row_end]
                .find(close_tag)
                .map_or(row_end, |r| body_start + r);

            let text = strip_and_decode_html(&raw[body_start..body_end]);
            cells.push((text, colspan, rowspan));
            cpos = (body_end + close_tag.len()).min(row_end);
        }

        if !cells.is_empty() {
            parsed_rows.push(cells);
        }
        pos = (row_end + 5).min(raw.len());
    }

    if parsed_rows.is_empty() {
        return raw.trim().to_string();
    }

    // Expand `colspan` and `rowspan` onto a regular 2D grid.
    let mut grid: Vec<Vec<Option<String>>> = Vec::new();
    for (r_idx, row) in parsed_rows.into_iter().enumerate() {
        if grid.len() <= r_idx {
            grid.resize_with(r_idx + 1, Vec::new);
        }
        let mut c_idx = 0usize;
        for (text, colspan, rowspan) in row {
            while c_idx < grid[r_idx].len() && grid[r_idx][c_idx].is_some() {
                c_idx += 1;
            }
            for dr in 0..rowspan {
                let tr = r_idx + dr;
                if grid.len() <= tr {
                    grid.resize_with(tr + 1, Vec::new);
                }
                if grid[tr].len() < c_idx + colspan {
                    grid[tr].resize(c_idx + colspan, None);
                }
                for dc in 0..colspan {
                    grid[tr][c_idx + dc] = Some(if dr == 0 && dc == 0 {
                        text.clone()
                    } else {
                        String::new()
                    });
                }
            }
            c_idx += colspan;
        }
    }

    let mut num_cols = grid.iter().map(Vec::len).max().unwrap_or(1);
    let mut rows: Vec<Vec<String>> = grid
        .into_iter()
        .map(|mut r| {
            r.resize(num_cols, None);
            r.into_iter().map(Option::unwrap_or_default).collect()
        })
        .collect();

    // Trim completely empty trailing columns predicted by padding cells.
    while num_cols > 1 && rows.iter().all(|r| r[num_cols - 1].is_empty()) {
        num_cols -= 1;
        for r in &mut rows {
            r.pop();
        }
    }

    if rows.iter().all(|r| r.iter().all(String::is_empty)) {
        return String::new();
    }

    if markdown {
        let mut out = String::new();
        for (i, row) in rows.iter().enumerate() {
            let escaped: Vec<String> = row.iter().map(|c| c.replace('|', "\\|")).collect();
            out.push_str("| ");
            out.push_str(&escaped.join(" | "));
            out.push_str(" |");
            if i + 1 < rows.len() {
                out.push('\n');
            }
            if i == 0 && rows.len() > 1 {
                out.push_str("| ");
                out.push_str(&vec!["---"; num_cols].join(" | "));
                out.push_str(" |\n");
            }
        }
        out
    } else {
        rows.iter()
            .map(|r| r.join("\t"))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Matches PaddleOCR's `TableLabelDecode.add_special_char(merge_no_span_structure=True)`:
/// appends `"<td></td>"` at the end of the dict (right before `"eos"`) and removes `"<td>"`
/// while keeping `"</td>"` for spanned cells (`<td colspan=...></td>`).
fn build_merged_dict(raw: &[String]) -> Vec<String> {
    let mut out = raw.to_vec();
    if !out.iter().any(|t| t == "<td></td>") {
        out.push("<td></td>".to_string());
    }
    if let Some(pos) = out.iter().position(|t| t == "<td>") {
        out.remove(pos);
    }
    out
}

fn parse_span_attr(tag_lower: &str, name: &str) -> usize {
    let Some(pos) = tag_lower.find(name) else {
        return 1;
    };
    let rest = &tag_lower[pos + name.len()..];
    let digits: String = rest
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<usize>().unwrap_or(1).clamp(1, 32)
}

fn escape_html_text(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn strip_and_decode_html(cell: &str) -> String {
    let mut out = String::with_capacity(cell.len());
    let mut in_tag = false;
    let mut tag = String::new();
    for ch in cell.chars() {
        if ch == '<' {
            in_tag = true;
            tag.clear();
        } else if ch == '>' && in_tag {
            in_tag = false;
            if tag.trim().to_ascii_lowercase().starts_with("br") {
                out.push(' ');
            }
        } else if in_tag {
            tag.push(ch);
        } else {
            out.push(ch);
        }
    }
    out.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn yaml_str(v: &Yaml) -> Option<String> {
    match v {
        Yaml::String(s) => Some(s.clone()),
        Yaml::Integer(i) => Some(i.to_string()),
        Yaml::Real(r) => Some(r.clone()),
        Yaml::Boolean(b) => Some(b.to_string()),
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use crate::Quad;

    use super::*;

    fn mk_line(text: &str, x: f32, y: f32, w: f32, h: f32) -> TextLine {
        TextLine {
            quad: Quad::from_rect(Rect {
                x,
                y,
                width: w,
                height: h,
            }),
            text: text.to_string(),
            confidence: 0.96,
            chars: Vec::new(),
        }
    }

    #[test]
    fn matches_ocr_boxes_into_slanet_cells_with_colspan_and_rowspan() {
        let tokens: Vec<String> = [
            "<thead>", "<tr>", "<td", " rowspan=\"2\"", ">", "</td>", "<td", " colspan=\"2\"",
            ">", "</td>", "</tr>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</thead>",
            "<tbody>", "<tr>", "<td></td>", "<td></td>", "<td></td>", "</tr>", "</tbody>",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let cells = vec![
            Rect { x: 0.0, y: 0.0, width: 80.0, height: 60.0 },    // Item (rowspan=2)
            Rect { x: 80.0, y: 0.0, width: 160.0, height: 30.0 },  // Q1 (colspan=2)
            Rect { x: 80.0, y: 30.0, width: 80.0, height: 30.0 },  // Qty
            Rect { x: 160.0, y: 30.0, width: 80.0, height: 30.0 }, // Price
            Rect { x: 0.0, y: 60.0, width: 80.0, height: 30.0 },   // Apple
            Rect { x: 80.0, y: 60.0, width: 80.0, height: 30.0 },  // 10
            Rect { x: 160.0, y: 60.0, width: 80.0, height: 30.0 }, // $5
        ];

        let ocr = vec![
            mk_line("Item", 10.0, 20.0, 40.0, 16.0),
            mk_line("Q1", 140.0, 6.0, 24.0, 16.0),
            mk_line("Qty", 95.0, 36.0, 30.0, 16.0),
            mk_line("Price", 170.0, 36.0, 40.0, 16.0),
            mk_line("Apple", 10.0, 66.0, 45.0, 16.0),
            mk_line("10", 100.0, 66.0, 20.0, 16.0),
            mk_line("$5", 180.0, 66.0, 20.0, 16.0),
        ];

        let html = assemble_table_html(&tokens, &cells, &ocr);
        assert_eq!(
            render_html_table(&html, false),
            "Item\tQ1\t\n\tQty\tPrice\nApple\t10\t$5"
        );
        assert_eq!(
            render_html_table(&html, true),
            "| Item | Q1 |  |\n| --- | --- | --- |\n|  | Qty | Price |\n| Apple | 10 | $5 |"
        );
    }

    #[test]
    fn merged_vocab_places_empty_td_at_end_matching_paddleocr_indices() {
        let mut raw = vec![
            "<thead>", "</thead>", "<tbody>", "</tbody>", "<tr>", "</tr>", "<td>", "<td", ">",
            "</td>",
        ]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
        for n in 2..=20 {
            raw.push(format!(" colspan=\"{n}\""));
        }
        for n in 2..=20 {
            raw.push(format!(" rowspan=\"{n}\""));
        }
        assert_eq!(raw.len(), 48);

        let cfg = TableModelConfig {
            max_len: 488,
            raw_dict: raw,
            merge_no_span_structure: true,
            box_shape: BoxShape::Ori,
        };
        let vocab = cfg.resolve_vocab(50);
        assert_eq!(vocab.len(), 50);
        assert_eq!(vocab[0], "sos");
        assert_eq!(vocab[5], "<tr>");
        assert_eq!(vocab[6], "</tr>");
        assert_eq!(vocab[9], "</td>");
        assert_eq!(vocab[47], " rowspan=\"20\"");
        assert_eq!(vocab[48], "<td></td>");
        assert_eq!(vocab[49], "eos");
    }

    #[test]
    fn decodes_slanet_ori_coords_independently_on_wide_non_square_tables() {
        // Wide 1000x200 table: cell at x=[0.10..0.30], y=[0.50..0.90] must map to x=100..300, y=100..180
        // (NOT clamped to y=200 by multiplying by max_dim=1000).
        let loc = [0.10_f32, 0.50, 0.30, 0.50, 0.30, 0.90, 0.10, 0.90];
        let r = decode_cell_rect(&loc, 1000.0, 200.0, BoxShape::Ori);
        assert!((r.x - 100.0).abs() < 1e-2);
        assert!((r.y - 100.0).abs() < 1e-2);
        assert!((r.width - 200.0).abs() < 1e-2);
        assert!((r.height - 80.0).abs() < 1e-2);
    }

    #[test]
    fn synthesizes_accurate_cells_for_structure_only_slanext_models() {
        let tokens: Vec<String> = [
            "<thead>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</thead>",
            "<tbody>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</tbody>",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let ocr = vec![
            mk_line("Name", 10.0, 10.0, 60.0, 18.0),
            mk_line("Value", 180.0, 10.0, 60.0, 18.0),
            mk_line("CPU", 10.0, 48.0, 40.0, 18.0),
            mk_line("42%", 180.0, 48.0, 40.0, 18.0),
        ];
        let boxes = synthesize_cell_boxes_from_structure(&tokens, &ocr, 260.0, 80.0);
        assert_eq!(boxes.len(), 4);
        let html = assemble_table_html(&tokens, &boxes, &ocr);
        assert_eq!(render_html_table(&html, false), "Name\tValue\nCPU\t42%");
    }

    #[test]
    fn adapts_non_uniform_columns_and_multiline_rows_for_slanext() {
        // 2-row x 2-col table with a wide left description column (0..420) and narrow right
        // value column (460..500), plus 2 stacked lines inside Row 2's description cell.
        let tokens: Vec<String> = [
            "<thead>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</thead>",
            "<tbody>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</tbody>",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let ocr = vec![
            mk_line("Description", 10.0, 8.0, 120.0, 16.0),
            mk_line("Cost", 460.0, 8.0, 36.0, 16.0),
            mk_line("Long first line of item", 10.0, 44.0, 380.0, 16.0),
            mk_line("continuation line", 10.0, 62.0, 160.0, 16.0),
            mk_line("$9", 468.0, 50.0, 24.0, 16.0),
        ];
        let boxes = synthesize_cell_boxes_from_structure(&tokens, &ocr, 510.0, 90.0);
        let html = assemble_table_html(&tokens, &boxes, &ocr);
        assert_eq!(
            render_html_table(&html, false),
            "Description\tCost\nLong first line of item continuation line\t$9"
        );
    }
}