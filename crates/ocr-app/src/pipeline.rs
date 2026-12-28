//! Shared OCR capture orchestration (HD VLM + PP-OCRv6 + SLANet+/PP-StructureV3 + ocr-parser)
//! reused identically across Windows and Linux frontends.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use image::RgbImage;
use ocr_core::{HdEngine, HdModelPaths, HdTask, OcrConfig, OcrEngine};
use ocr_parser::ContentMode;

use crate::settings::{AppSettings, FormatMode};

/// Thread-safe handle to the lazily started `llama-server` HD VLM sidecar.
pub type SharedHdEngine = Arc<Mutex<Option<HdEngine>>>;

/// Unified output produced by either the HD VLM or standard ONNX + SLANet+ pipeline.
#[derive(Debug, Clone)]
pub struct CaptureOutcome {
    pub text: String,
    pub html_table: Option<String>,
    pub toast_title: String,
    pub mode: ContentMode,
    pub mean_confidence: f32,
    pub detect_ms: f32,
    pub recognize_ms: f32,
    pub parse_ms: f32,
    pub total_ms: f32,
    pub fixes_applied: usize,
    pub used_hd: bool,
}

/// Construct a validated `OcrConfig` from persisted `AppSettings` and optional CLI thread count.
pub fn build_ocr_config(settings: &AppSettings, threads: Option<usize>) -> Result<OcrConfig, String> {
    let mut cfg = OcrConfig {
        language: settings.language,
        explicit_lang: settings.explicit_lang,
        normalize_dark_mode: settings.dark_mode_fix,
        upscale_small_crops: settings.upscale_small,
        ..OcrConfig::default()
    };
    if let Some(t) = threads {
        cfg.intra_threads = t;
    }
    cfg.validate().map_err(|e| e.to_string())?;
    Ok(cfg)
}

/// Fast NormCap-style pre-pass detecting QR, DataMatrix, PDF417, Aztec, and 1D barcodes before
/// running ONNX or HD VLM inference. Skips `Raw`/`Table` modes and giant full-screen text crops.
#[must_use]
pub fn try_barcode_capture(crop_rgb: &RgbImage, settings: &AppSettings) -> Option<CaptureOutcome> {
    if !settings.parsing_enabled
        || matches!(
            settings.format,
            FormatMode::Table | FormatMode::Markdown | FormatMode::Raw
        )
    {
        return None;
    }

    let area = u64::from(crop_rgb.width()) * u64::from(crop_rgb.height());
    if settings.format != FormatMode::Url && area > 900_000 {
        return None;
    }

    let t0 = Instant::now();
    let codes = crate::barcode::decode_barcodes(crop_rgb);
    if codes.is_empty() {
        return None;
    }

    let joiner = if settings.format == FormatMode::SingleLine {
        " "
    } else {
        "\n"
    };
    let text = codes
        .iter()
        .map(|c| c.text.as_str())
        .collect::<Vec<_>>()
        .join(joiner);
    let toast_title = crate::barcode::toast_title_for_codes(&codes);
    let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

    Some(CaptureOutcome {
        text,
        html_table: None,
        toast_title,
        mode: ContentMode::Raw,
        mean_confidence: 1.0,
        detect_ms: 0.0,
        recognize_ms: elapsed_ms,
        parse_ms: 0.0,
        total_ms: elapsed_ms,
        fixes_applied: 0,
        used_hd: false,
    })
}

/// Format raw HD VLM text according to `settings`, returning `(plain_text, optional_html_table)`.
#[must_use]
pub fn format_hd_output(raw: &str, settings: &AppSettings) -> (String, Option<String>) {
    if !settings.parsing_enabled {
        return (raw.to_string(), None);
    }
    match settings.format {
        FormatMode::Table => ocr_core::hd::format_hd_table_with_html(raw, false),
        FormatMode::Markdown => ocr_core::hd::format_hd_table_with_html(raw, true),
        FormatMode::Url => {
            let lines: Vec<(String, bool)> = raw
                .lines()
                .map(|l| (l.trim().to_string(), true))
                .filter(|(l, _)| !l.is_empty())
                .collect();
            (ocr_parser::url::extract_and_clean_urls(&lines).0, None)
        }
        FormatMode::SingleLine => {
            let mut single = String::new();
            for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
                let (clean, _) = ocr_parser::url::repair_url_spacing(line);
                if single.is_empty() {
                    single.push_str(&clean);
                } else if ocr_parser::url::should_join_url_without_space(&single, &clean, true) {
                    single.push_str(&clean);
                } else {
                    single.push(' ');
                    single.push_str(&clean);
                }
            }
            (ocr_parser::url::repair_url_spacing(&single).0, None)
        }
        FormatMode::Auto | FormatMode::Code | FormatMode::Raw => (raw.trim().to_string(), None),
    }
}

/// Run HD VLM recognition (lazily starting or switching `HdEngine` when `hd_paths.model_id` changes).
pub fn run_hd_capture(
    hd_engine: &SharedHdEngine,
    hd_paths: &HdModelPaths,
    threads: Option<usize>,
    crop_rgb: &RgbImage,
    settings: &AppSettings,
) -> Result<CaptureOutcome, String> {
    let mut guard = hd_engine
        .lock()
        .map_err(|_| "HD engine lock poisoned".to_string())?;
    if guard
        .as_ref()
        .is_some_and(|e| e.selection_key() != hd_paths.selection_key())
    {
        if let Some(mut old) = guard.take() {
            old.shutdown();
        }
    }
    if guard.is_none() {
        let eff_threads = threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(4)
                .clamp(1, 8)
        });
        let engine = HdEngine::new(hd_paths.clone(), eff_threads).map_err(|e| e.to_string())?;
        *guard = Some(engine);
    }
    let engine = guard
        .as_mut()
        .ok_or_else(|| "HD engine unavailable".to_string())?;

    let task = if settings.parsing_enabled
        && matches!(settings.format, FormatMode::Table | FormatMode::Markdown)
    {
        HdTask::Table
    } else {
        HdTask::Ocr
    };

    let out = engine
        .recognize_rgb(crop_rgb, task)
        .map_err(|e| e.to_string())?;
    let (text, html_table) = format_hd_output(&out.text, settings);

    let model_lbl = hd_paths.display_label();
    let toast_title = if !settings.parsing_enabled {
        format!("OCR - VL ({model_lbl}) - RAW")
    } else if settings.format == FormatMode::Auto {
        format!("OCR - VL ({model_lbl})")
    } else {
        format!("OCR - VL ({model_lbl}) - {}", settings.format.label())
    };

    let mode = if !settings.parsing_enabled {
        ContentMode::Raw
    } else {
        settings.format.to_parser_config().mode
    };

    Ok(CaptureOutcome {
        text,
        html_table,
        toast_title,
        mode,
        mean_confidence: 1.0,
        detect_ms: 0.0,
        recognize_ms: out.elapsed_ms,
        parse_ms: 0.0,
        total_ms: out.elapsed_ms,
        fixes_applied: 0,
        used_hd: true,
    })
}

/// Run standard `PP-OCRv6` + `ocr-parser` + optional `SLANet+`/`PP-StructureV3` table recognition.
pub fn run_onnx_capture(
    engine: &mut OcrEngine,
    crop_rgb: &RgbImage,
    zoom: f32,
    settings: &AppSettings,
) -> Result<CaptureOutcome, String> {
    if let Some(dir) = std::env::var_os("OCR_DUMP_CROPS") {
        let _ = crop_rgb.save(std::path::Path::new(&dir).join("capture.png"));
        eprintln!("[ocr] capture {}x{} zoom={zoom} upscale={}",
            crop_rgb.width(), crop_rgb.height(), settings.upscale_small);
    }
    engine.set_language(settings.language);
    let cfg_mut = engine.config_mut();
    cfg_mut.explicit_lang = settings.explicit_lang;
    cfg_mut.normalize_dark_mode = settings.dark_mode_fix;
    cfg_mut.upscale_small_crops = settings.upscale_small;
    cfg_mut.user_zoom_scale = zoom.clamp(1.0, 4.0);

    let out = engine.recognize_rgb(crop_rgb).map_err(|e| e.to_string())?;

    let parser_cfg = settings.effective_parser_config();
    let t_parse = Instant::now();
    let mut doc = ocr_parser::parse(&out, &parser_cfg);
    let mut html_table: Option<String> = None;

    if settings.parsing_enabled
        && matches!(settings.format, FormatMode::Table | FormatMode::Markdown)
        && engine.has_table_model()
        && out.image_width == crop_rgb.width()
        && out.image_height == crop_rgb.height()
    {
        let (clean_lines, _) = ocr_parser::filter_artifacts(&out.lines, &parser_cfg);
        let filtered_out = ocr_core::OcrOutput {
            lines: clean_lines,
            image_width: out.image_width,
            image_height: out.image_height,
            timings: out.timings,
        };
        let want_md = settings.format == FormatMode::Markdown || settings.markdown_tables;
        match engine.recognize_table_with_html_from_output(crop_rgb, &filtered_out, want_md) {
            Ok(Some((tbl, html)))
                if neural_table_is_usable(&tbl, &doc.text, doc.mode == ContentMode::Table) =>
            {
                doc.text = tbl;
                doc.mode = ContentMode::Table;
                html_table = Some(html);
            }
            Ok(_) => {}
            Err(err) => {
                eprintln!("[ocr] table structure error ({err}); using geometric layout");
            }
        }
    }
    if html_table.is_none() && doc.mode == ContentMode::Table {
        html_table = ocr_core::hd::table_text_to_html(&doc.text);
    }
    let parse_ms = t_parse.elapsed().as_secs_f32() * 1000.0;

    let lang_lbl = settings.active_language_label();
    let toast_title = if !settings.parsing_enabled {
        format!("OCR - {lang_lbl} - RAW")
    } else if settings.format == FormatMode::Auto {
        format!("OCR - {lang_lbl}")
    } else {
        format!("OCR - {lang_lbl} - {}", settings.format.label())
    };

    Ok(CaptureOutcome {
        text: doc.text,
        html_table,
        toast_title,
        mode: doc.mode,
        mean_confidence: doc.mean_confidence,
        detect_ms: out.timings.detect_ms,
        recognize_ms: out.timings.recognize_ms,
        parse_ms,
        total_ms: out.timings.total_ms + parse_ms,
        fixes_applied: doc.fixes_applied,
        used_hd: false,
    })
}

/// Run ONNX OCR first (zero `rxing` latency on normal text captures), falling back to
/// QR/barcode decoding only when ONNX yields sparse/empty/low-confidence output or in URL mode.
pub fn run_onnx_with_barcode_fallback(
    engine: &mut OcrEngine,
    crop_rgb: &RgbImage,
    zoom: f32,
    settings: &AppSettings,
) -> Result<CaptureOutcome, String> {
    let outcome = run_onnx_capture(engine, crop_rgb, zoom, settings)?;
    if should_check_barcode_after_onnx(&outcome, settings) {
        if let Some(barcode_outcome) = try_barcode_capture(crop_rgb, settings) {
            return Ok(barcode_outcome);
        }
    }
    Ok(outcome)
}

/// Guard against degenerate neural table outputs (`SLANet_plus` / `SLANeXt`) that drop text
/// or collapse a multi-row/multi-column table (such as borderless dark-mode Explorer/UI tables)
/// into fewer rows or columns than the geometric layout already recovered.
#[must_use]
pub fn neural_table_is_usable(
    neural_tbl: &str,
    fallback_text: &str,
    fallback_is_table: bool,
) -> bool {
    let trimmed = neural_tbl.trim();
    if trimmed.is_empty() {
        return false;
    }
    let neural_alnum = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
    if neural_alnum == 0 {
        return false;
    }
    let fallback_alnum = fallback_text.chars().filter(|c| c.is_alphanumeric()).count();
    if fallback_alnum >= 4 && neural_alnum * 10 < fallback_alnum * 8 {
        return false;
    }

    let (n_rows, n_cols, n_max_cell) = measure_table_shape(trimmed);
    let (f_rows, f_cols, f_max_cell) = measure_table_shape(fallback_text);

    // Reject neural table if it collapsed multiple visual rows into 1 row or dropped >1/3 of rows.
    if f_rows >= 2 && (n_rows <= 1 || n_rows * 3 < f_rows * 2) {
        return false;
    }
    if fallback_is_table && n_rows <= 1 {
        return false;
    }

    if fallback_is_table {
        // Reject neural table if it dropped columns or smashed multiple rows/columns into a giant cell.
        if f_cols >= 2 && n_cols < f_cols {
            return false;
        }
        if f_max_cell >= 8 && n_max_cell > f_max_cell.saturating_mul(3) {
            return false;
        }
    }

    true
}

fn measure_table_shape(text: &str) -> (usize, usize, usize) {
    let mut rows = 0usize;
    let mut max_cols = 0usize;
    let mut max_cell = 0usize;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('|') && line.ends_with('|') {
            let inner = &line[1..line.len() - 1];
            let cells: Vec<&str> = inner.split('|').map(str::trim).collect();
            let is_sep = !cells.is_empty()
                && cells.iter().all(|c| {
                    !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' '))
                });
            if is_sep {
                continue;
            }
            rows += 1;
            max_cols = max_cols.max(cells.len());
            for c in cells {
                max_cell = max_cell.max(c.chars().count());
            }
        } else {
            rows += 1;
            let cells: Vec<&str> = raw_line.split('\t').map(str::trim).collect();
            max_cols = max_cols.max(cells.len());
            for c in cells {
                max_cell = max_cell.max(c.chars().count());
            }
        }
    }

    (rows, max_cols, max_cell)
}

#[must_use]
fn should_check_barcode_after_onnx(outcome: &CaptureOutcome, settings: &AppSettings) -> bool {
    if !settings.parsing_enabled
        || matches!(
            settings.format,
            FormatMode::Table | FormatMode::Markdown | FormatMode::Raw
        )
    {
        return false;
    }
    if settings.format == FormatMode::Url {
        return true;
    }
    let trimmed = outcome.text.trim();
    if trimmed.is_empty() || outcome.mean_confidence < 0.82 {
        return true;
    }
    let line_count = trimmed.lines().count();
    let char_count = trimmed.chars().count();
    // Catch QR/DataMatrix/1D barcodes accompanied by a short caption or human-readable digits.
    line_count <= 2 && char_count <= 32
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn formats_hd_table_url_and_single_line_cleanly() {
        let mut s = AppSettings {
            format: FormatMode::Table,
            ..AppSettings::default()
        };
        let md = "| A | B |\n| --- | --- |\n| 1 | 2 |";
        let (tsv, html) = format_hd_output(md, &s);
        assert_eq!(tsv, "A\tB\n1\t2");
        assert!(html.is_some());

        s.format = FormatMode::SingleLine;
        let (line, h2) = format_hd_output("https://example.com/my-cool-\npost", &s);
        assert_eq!(line, "https://example.com/my-cool-post");
        assert!(h2.is_none());
    }

    #[test]
    fn rejects_slanet_row_and_column_collapse_in_favor_of_geometric_table() {
        let geometric = "crates\t11/29/2026 6:17 PM\tFile folder\t\n\
                         ocr\t11/26/2026 5:34 PM\tFile folder\t\n\
                         Cargo.lock\t11/30/2026 12:51 PM\tLOCK File\t62 KB\n\
                         ocr-linux\t12/10/2026 9:30 PM\tFile\t37,743 KB";
        let collapsed = "crates ocr Cargo.lock ocr-linux\t\
                         11/29/2026 6:17 PM 11/26/2026 5:34 PM 11/30/2026 12:51 PM 12/10/2026 9:30 PM\t\
                         File folder File folder LOCK File 62 KB File 37,743 KB";
        assert!(!neural_table_is_usable(collapsed, geometric, true));
        assert!(neural_table_is_usable(geometric, geometric, true));
    }
}