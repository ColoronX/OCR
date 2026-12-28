//! Core PP-OCRv6 + Paddle orientation + Cyrillic + SLANet/PP-StructureV3 + HD GGUF inference contracts.

pub mod dict;
pub mod engine;
pub mod hd;
pub mod postprocess;
pub mod preprocess;
pub mod table;

pub use engine::OcrEngine;
pub use hd::{HdEngine, HdModelId, HdModelPaths, HdOutput, HdTask};

use std::path::{Path, PathBuf};
use thiserror::Error;

/// Selectable ONNX PP-OCRv6 model size variant (`Medium` vs `Small`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelVariant {
    #[default]
    Medium,
    Small,
}

impl ModelVariant {
    #[must_use]
    pub fn as_key(self) -> &'static str {
        match self {
            Self::Medium => "medium",
            Self::Small => "small",
        }
    }

    #[must_use]
    pub fn from_key(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "medium" | "med" => Some(Self::Medium),
            "small" | "fast" => Some(Self::Small),
            _ => None,
        }
    }
}

/// Typed errors returned by `ocr-core` boundaries.
#[derive(Debug, Error)]
pub enum OcrError {
    #[error("required model file not found: {0}")]
    MissingFile(PathBuf),

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("failed to read file {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to parse model config YAML: {0}")]
    ConfigParse(String),

    #[error("image processing failed: {0}")]
    Image(String),

    #[error("ONNX Runtime error: {0}")]
    Runtime(#[from] ort::Error),

    #[error("HD OCR backend error: {0}")]
    HdBackend(String),
}

/// Language / script routing mode for recognition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LanguageMode {
    /// Default everyday mode: European Latin + Cyrillic mix (`PP-OCRv6` + `PP-OCRv6_cyrillic`).
    #[default]
    LatinCyrillic,
    /// European Latin only (`PP-OCRv6`).
    LatinCjk,
    /// Cyrillic only (`PP-OCRv6_medium_rec_cyrillic`).
    Cyrillic,
    /// Chinese / Japanese / multilingual (`PP-OCRv6`).
    Cjk,
}

/// Explicit single-language selection enabling targeted soft CTC alphabet disambiguation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExplicitLang {
    English,
    Swedish,
    Ukrainian,
    Russian,
    German,
    French,
    Spanish,
    Norwegian,
    Danish,
    Finnish,
    Polish,
    Dutch,
    Italian,
    Portuguese,
    Czech,
    Turkish,
    Chinese,
    Japanese,
}

impl ExplicitLang {
    pub const ALL: [Self; 18] = [
        Self::English,
        Self::Swedish,
        Self::Ukrainian,
        Self::Russian,
        Self::German,
        Self::French,
        Self::Spanish,
        Self::Norwegian,
        Self::Danish,
        Self::Finnish,
        Self::Polish,
        Self::Dutch,
        Self::Italian,
        Self::Portuguese,
        Self::Czech,
        Self::Turkish,
        Self::Chinese,
        Self::Japanese,
    ];

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::English => "English",
            Self::Swedish => "Swedish",
            Self::Ukrainian => "Ukrainian",
            Self::Russian => "Russian",
            Self::German => "German",
            Self::French => "French",
            Self::Spanish => "Spanish",
            Self::Norwegian => "Norwegian",
            Self::Danish => "Danish",
            Self::Finnish => "Finnish",
            Self::Polish => "Polish",
            Self::Dutch => "Dutch",
            Self::Italian => "Italian",
            Self::Portuguese => "Portuguese",
            Self::Czech => "Czech",
            Self::Turkish => "Turkish",
            Self::Chinese => "Chinese",
            Self::Japanese => "Japanese",
        }
    }

    #[must_use]
    pub fn code(self) -> &'static str {
        match self {
            Self::English => "en",
            Self::Swedish => "sv",
            Self::Ukrainian => "uk",
            Self::Russian => "ru",
            Self::German => "de",
            Self::French => "fr",
            Self::Spanish => "es",
            Self::Norwegian => "no",
            Self::Danish => "da",
            Self::Finnish => "fi",
            Self::Polish => "pl",
            Self::Dutch => "nl",
            Self::Italian => "it",
            Self::Portuguese => "pt",
            Self::Czech => "cs",
            Self::Turkish => "tr",
            Self::Chinese => "zh",
            Self::Japanese => "ja",
        }
    }

    #[must_use]
    pub fn from_key(s: &str) -> Option<Self> {
        let lower = s.trim().to_ascii_lowercase();
        Self::ALL
            .into_iter()
            .find(|lang| lang.code() == lower || lang.name().eq_ignore_ascii_case(&lower))
    }

    #[must_use]
    pub fn matches_query(self, query: &str) -> bool {
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return true;
        }
        self.name().to_ascii_lowercase().contains(&q) || self.code().contains(&q)
    }

    #[must_use]
    pub fn script_mode(self) -> LanguageMode {
        match self {
            Self::Ukrainian | Self::Russian => LanguageMode::Cyrillic,
            Self::Chinese | Self::Japanese => LanguageMode::Cjk,
            _ => LanguageMode::LatinCjk,
        }
    }

    #[must_use]
    pub fn is_preferred_char(self, ch: char) -> bool {
        if !ch.is_alphabetic() {
            return true;
        }
        match self {
            Self::Chinese | Self::Japanese => true,
            Self::English => ch.is_ascii_alphabetic(),
            Self::Swedish => {
                ch.is_ascii_alphabetic()
                    || matches!(ch, 'Å' | 'Ä' | 'Ö' | 'å' | 'ä' | 'ö' | 'É' | 'é')
            }
            Self::Norwegian | Self::Danish => {
                ch.is_ascii_alphabetic()
                    || matches!(ch, 'Æ' | 'Ø' | 'Å' | 'æ' | 'ø' | 'å' | 'É' | 'é')
            }
            Self::Finnish => {
                ch.is_ascii_alphabetic() || matches!(ch, 'Ä' | 'Ö' | 'Å' | 'ä' | 'ö' | 'å')
            }
            Self::German => {
                ch.is_ascii_alphabetic() || matches!(ch, 'Ä' | 'Ö' | 'Ü' | 'ä' | 'ö' | 'ü' | 'ß')
            }
            Self::French => {
                ch.is_ascii_alphabetic()
                    || matches!(
                        ch,
                        'À' | 'Â' | 'Æ' | 'Ç' | 'É' | 'È' | 'Ê' | 'Ë' | 'Î' | 'Ï' | 'Ô' | 'Œ'
                            | 'Ù' | 'Û' | 'Ü' | 'Ÿ' | 'à' | 'â' | 'æ' | 'ç' | 'é' | 'è' | 'ê'
                            | 'ë' | 'î' | 'ï' | 'ô' | 'œ' | 'ù' | 'û' | 'ü' | 'ÿ'
                    )
            }
            Self::Spanish => {
                ch.is_ascii_alphabetic()
                    || matches!(
                        ch,
                        'Á' | 'É' | 'Í' | 'Ó' | 'Ú' | 'Ü' | 'Ñ' | 'á' | 'é' | 'í' | 'ó' | 'ú'
                            | 'ü' | 'ñ'
                    )
            }
            Self::Polish => {
                ch.is_ascii_alphabetic()
                    || matches!(
                        ch,
                        'Ą' | 'Ć' | 'Ę' | 'Ł' | 'Ń' | 'Ó' | 'Ś' | 'Ź' | 'Ż' | 'ą' | 'ć' | 'ę'
                            | 'ł' | 'ń' | 'ó' | 'ś' | 'ź' | 'ż'
                    )
            }
            Self::Dutch => {
                ch.is_ascii_alphabetic()
                    || matches!(
                        ch,
                        'É' | 'Ë' | 'Ï' | 'Ó' | 'Ö' | 'Ü' | 'é' | 'ë' | 'ï' | 'ó' | 'ö' | 'ü'
                    )
            }
            Self::Italian => {
                ch.is_ascii_alphabetic()
                    || matches!(
                        ch,
                        'À' | 'È' | 'É' | 'Ì' | 'Ò' | 'Ó' | 'Ù' | 'à' | 'è' | 'é' | 'ì' | 'ò'
                            | 'ó' | 'ù'
                    )
            }
            Self::Portuguese => {
                ch.is_ascii_alphabetic()
                    || matches!(
                        ch,
                        'Á' | 'Â' | 'Ã' | 'À' | 'Ç' | 'É' | 'Ê' | 'Í' | 'Ó' | 'Ô' | 'Õ' | 'Ú'
                            | 'á' | 'â' | 'ã' | 'à' | 'ç' | 'é' | 'ê' | 'í' | 'ó' | 'ô' | 'õ'
                            | 'ú'
                    )
            }
            Self::Czech => {
                ch.is_ascii_alphabetic()
                    || matches!(
                        ch,
                        'Á' | 'Č' | 'Ď' | 'É' | 'Ě' | 'Í' | 'Ň' | 'Ó' | 'Ř' | 'Š' | 'Ť' | 'Ú'
                            | 'Ů' | 'Ý' | 'Ž' | 'á' | 'č' | 'ď' | 'é' | 'ě' | 'í' | 'ň' | 'ó'
                            | 'ř' | 'š' | 'ť' | 'ú' | 'ů' | 'ý' | 'ž'
                    )
            }
            Self::Turkish => {
                ch.is_ascii_alphabetic()
                    || matches!(
                        ch,
                        'Ç' | 'Ğ' | 'İ' | 'Ö' | 'Ş' | 'Ü' | 'ç' | 'ğ' | 'ı' | 'ö' | 'ş' | 'ü'
                    )
            }
            Self::Ukrainian => {
                (ch.is_ascii_alphabetic() && !is_latin_cyrillic_homoglyph(ch))
                    || (('\u{0410}'..='\u{044F}').contains(&ch)
                        && !matches!(ch, 'Ы' | 'ы' | 'Ъ' | 'ъ' | 'Э' | 'э'))
                    || matches!(ch, 'Ґ' | 'ґ' | 'Є' | 'є' | 'І' | 'і' | 'Ї' | 'ї')
            }
            Self::Russian => {
                (ch.is_ascii_alphabetic() && !is_latin_cyrillic_homoglyph(ch))
                    || ('\u{0410}'..='\u{044F}').contains(&ch)
                    || matches!(ch, 'Ё' | 'ё')
            }
        }
    }
}

fn is_latin_cyrillic_homoglyph(ch: char) -> bool {
    matches!(
        ch,
        'A' | 'B' | 'C' | 'E' | 'H' | 'I' | 'K' | 'M' | 'O' | 'P' | 'T' | 'X'
            | 'a' | 'c' | 'e' | 'i' | 'o' | 'p' | 'x' | 'y'
    )
}

/// Filesystem paths for the ONNX OCR bundle:
/// - `det[_med|_small]/inference.onnx`: PP-OCRv6 text detector
/// - `rec[_med|_small]/inference.{onnx,yml}`: PP-OCRv6 recognizer
/// - `rec_cyrillic/{inference.onnx|model.onnx, inference.yml}` (optional): Metrika Labs Cyrillic
/// - `doc_ori/inference.onnx`, `textline_ori/inference.onnx` (optional): orientation classifiers
/// - `table/inference.{onnx,yml}` (base `SLANet_plus` ~7.8 MB)
/// - `table_cls/inference.onnx`, `slanext_{wired,wireless}/inference.{onnx,yml}` (optional `PP-StructureV3`)
#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub det_model: PathBuf,
    pub rec_model: PathBuf,
    pub rec_config: PathBuf,
    pub cyrillic_rec_model: Option<PathBuf>,
    pub cyrillic_rec_dict: Option<PathBuf>,
    pub cyrillic_min_width: u32,
    pub doc_ori_model: Option<PathBuf>,
    pub textline_ori_model: Option<PathBuf>,
    pub table_model: Option<PathBuf>,
    pub table_config: Option<PathBuf>,
    pub table_cls_model: Option<PathBuf>,
    pub slanext_wired_model: Option<PathBuf>,
    pub slanext_wired_config: Option<PathBuf>,
    pub slanext_wireless_model: Option<PathBuf>,
    pub slanext_wireless_config: Option<PathBuf>,
}

impl ModelPaths {
    #[must_use]
    pub fn from_dir(dir: impl AsRef<Path>) -> Self {
        Self::from_dir_with_options(
            dir,
            ModelVariant::Medium,
            ModelVariant::Medium,
            true,
            true,
            true,
        )
    }

    /// Resolve ONNX paths honoring user-selected `Medium`/`Small` variants (with fallback
    /// to legacy `models/det/` & `models/rec/`) and optional add-on enable flags.
    #[must_use]
    pub fn with_cyrillic_variant(mut self, dir: &std::path::Path, variant: ModelVariant) -> Self {
        if self.cyrillic_rec_model.is_none() {
            return self; // Cyrillic is switched off or not installed.
        }
        let folder = dir.join(match variant {
            ModelVariant::Medium => "rec/cyrillic-medium",
            ModelVariant::Small => "rec/cyrillic-small",
        });
        let (model, dict) = (folder.join("inference.onnx"), folder.join("inference.yml"));
        if model.is_file() && dict.is_file() {
            self.cyrillic_rec_model = Some(model);
            self.cyrillic_rec_dict = Some(dict);
        }
        self
    }

    pub fn from_dir_with_options(
        dir: impl AsRef<Path>,
        det_variant: ModelVariant,
        rec_variant: ModelVariant,
        use_cyrillic: bool,
        use_doc_ori: bool,
        use_line_ori: bool,
    ) -> Self {
        migrate_layout(dir.as_ref());
        let root = dir.as_ref();

        let det_var_path = root
            .join(match det_variant {
                ModelVariant::Medium => "det/medium",
                ModelVariant::Small => "det/small",
            })
            .join("inference.onnx");
        let det_alt_path = root
            .join(match det_variant {
                ModelVariant::Medium => "det/small",
                ModelVariant::Small => "det/medium",
            })
            .join("inference.onnx");
        let det_legacy = root.join("det").join("inference.onnx");
        let det_model = if det_var_path.is_file() {
            det_var_path
        } else if det_legacy.is_file() {
            det_legacy
        } else if det_alt_path.is_file() {
            det_alt_path
        } else {
            root.join("det").join("inference.onnx")
        };

        let rec_var_dir = root.join(match rec_variant {
            ModelVariant::Medium => "rec/medium",
            ModelVariant::Small => "rec/small",
        });
        let rec_alt_dir = root.join(match rec_variant {
            ModelVariant::Medium => "rec/small",
            ModelVariant::Small => "rec/medium",
        });
        let rec_legacy_dir = root.join("rec");
        let chosen_rec_dir = if rec_var_dir.join("inference.onnx").is_file()
            && rec_var_dir.join("inference.yml").is_file()
        {
            rec_var_dir
        } else if rec_legacy_dir.join("inference.onnx").is_file()
            && rec_legacy_dir.join("inference.yml").is_file()
        {
            rec_legacy_dir
        } else if rec_alt_dir.join("inference.onnx").is_file()
            && rec_alt_dir.join("inference.yml").is_file()
        {
            rec_alt_dir
        } else {
            root.join("rec")
        };

        let (cyrillic_rec_model, cyrillic_rec_dict) = if use_cyrillic {
            let (first, second) = match rec_variant {
                ModelVariant::Medium => ("rec/cyrillic-medium", "rec/cyrillic-small"),
                ModelVariant::Small => ("rec/cyrillic-small", "rec/cyrillic-medium"),
            };
            let preferred = root.join(first);
            let cyr_dir = if preferred.join("inference.onnx").is_file() {
                preferred
            } else {
                root.join(second)
            };
            let cyr_inf = cyr_dir.join("inference.onnx");
            let cyr_mod = cyr_dir.join("model.onnx");
            let cyr_yml = cyr_dir.join("inference.yml");
            let cyr_keys = cyr_dir.join("rec_keys.txt");

            let cyr_onnx = if cyr_inf.is_file() {
                Some(cyr_inf)
            } else if cyr_mod.is_file() {
                Some(cyr_mod)
            } else {
                None
            };
            let cyr_dict = if cyr_yml.is_file() {
                Some(cyr_yml)
            } else if cyr_keys.is_file() {
                Some(cyr_keys)
            } else {
                None
            };

            match (cyr_onnx, cyr_dict) {
                (Some(m), Some(d)) => (Some(m), Some(d)),
                _ => (None, None),
            }
        } else {
            (None, None)
        };

        let doc_ori_candidate = root.join("ori/document").join("inference.onnx");
        let textline_ori_candidate = root.join("ori/textline").join("inference.onnx");
        let (table_model, table_config) = find_onnx_pair(&root.join("table"));
        let table_cls_cand = root.join("table_cls").join("inference.onnx");
        let (slanext_wired_model, slanext_wired_config) =
            find_onnx_pair(&root.join("slanext_wired"));
        let (slanext_wireless_model, slanext_wireless_config) =
            find_onnx_pair(&root.join("slanext_wireless"));

        Self {
            det_model,
            rec_model: chosen_rec_dir.join("inference.onnx"),
            rec_config: chosen_rec_dir.join("inference.yml"),
            cyrillic_rec_model,
            cyrillic_rec_dict,
            cyrillic_min_width: 640,
            doc_ori_model: (use_doc_ori && doc_ori_candidate.is_file()).then_some(doc_ori_candidate),
            textline_ori_model: (use_line_ori && textline_ori_candidate.is_file())
                .then_some(textline_ori_candidate),
            table_model,
            table_config,
            table_cls_model: table_cls_cand.is_file().then_some(table_cls_cand),
            slanext_wired_model,
            slanext_wired_config,
            slanext_wireless_model,
            slanext_wireless_config,
        }
    }

    /// Enable or disable the optional `PP-StructureV3` (`table_cls` + `SLANeXt`) upgrade while
    /// keeping the lightweight base `SLANet_plus` model active.
    #[must_use]
    pub fn with_pp_structure_table(mut self, enabled: bool) -> Self {
        if !enabled {
            self.table_cls_model = None;
            self.slanext_wired_model = None;
            self.slanext_wired_config = None;
            self.slanext_wireless_model = None;
            self.slanext_wireless_config = None;
        }
        self
    }

    pub fn validate(&self) -> Result<(), OcrError> {
        for path in [&self.det_model, &self.rec_model, &self.rec_config] {
            if !path.is_file() {
                return Err(OcrError::MissingFile(path.clone()));
            }
        }
        for p in [
            &self.cyrillic_rec_model,
            &self.cyrillic_rec_dict,
            &self.doc_ori_model,
            &self.textline_ori_model,
            &self.table_model,
            &self.table_config,
            &self.table_cls_model,
            &self.slanext_wired_model,
            &self.slanext_wired_config,
            &self.slanext_wireless_model,
            &self.slanext_wireless_config,
        ]
        .into_iter()
        .flatten()
        {
            if !p.is_file() {
                return Err(OcrError::MissingFile(p.clone()));
            }
        }
        Ok(())
    }
}

fn find_onnx_pair(dir: &Path) -> (Option<PathBuf>, Option<PathBuf>) {
    let onnx = dir.join("inference.onnx");
    let yml = dir.join("inference.yml");
    let txt = dir.join("dict.txt");
    let cfg = if yml.is_file() {
        Some(yml)
    } else if txt.is_file() {
        Some(txt)
    } else {
        None
    };
    if onnx.is_file() {
        if let Some(c) = cfg {
            return (Some(onnx), Some(c));
        }
    }
    (None, None)
}

/// Tuning parameters for PP-OCRv6 inference, orientation, and preprocessing.
#[derive(Debug, Clone)]
pub struct OcrConfig {
    pub language: LanguageMode,
    pub explicit_lang: Option<ExplicitLang>,
    pub intra_threads: usize,
    pub det_max_side: u32,
    pub det_thresh: f32,
    pub det_box_thresh: f32,
    pub det_unclip_ratio: f32,
    pub rec_height: u32,
    pub rec_batch_size: usize,
    pub crop_padding_px: u32,
    pub upscale_small_crops: bool,
    pub user_zoom_scale: f32,
    pub normalize_dark_mode: bool,
    pub enable_doc_orientation: bool,
    pub enable_textline_orientation: bool,
    /// Use DirectML DX12 GPU execution provider on Windows (with automatic CPU fallback).
    pub use_gpu: bool,
}

impl Default for OcrConfig {
    fn default() -> Self {
        let cores = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4);
        let intra_threads = if cores <= 2 {
            cores.max(1)
        } else {
            (cores / 2).clamp(2, 4)
        };
        Self {
            language: LanguageMode::LatinCyrillic,
            explicit_lang: None,
            intra_threads,
            det_max_side: 1280,
            // Official `PP-OCRv6_medium_det_onnx/inference.yml` DBNet defaults.
            det_thresh: 0.2,
            det_box_thresh: 0.45,
            det_unclip_ratio: 1.4,
            rec_height: 48,
            rec_batch_size: 4,
            crop_padding_px: 24,
            upscale_small_crops: true,
            user_zoom_scale: 1.0,
            normalize_dark_mode: false,
            enable_doc_orientation: true,
            enable_textline_orientation: true,
            use_gpu: (cfg!(windows) || cfg!(feature = "webgpu") || std::env::var_os("OCR_WEBGPU").is_some())
                && std::env::var_os("OCR_CPU").is_none(),
        }
    }
}

impl OcrConfig {
    pub fn validate(&self) -> Result<(), OcrError> {
        if self.intra_threads == 0 {
            return Err(OcrError::InvalidConfig("intra_threads must be >= 1".into()));
        }
        if self.det_max_side < 64 {
            return Err(OcrError::InvalidConfig("det_max_side must be >= 64".into()));
        }
        if !(0.0..=1.0).contains(&self.det_thresh) || !(0.0..=1.0).contains(&self.det_box_thresh) {
            return Err(OcrError::InvalidConfig(
                "det thresholds must be within 0.0..=1.0".into(),
            ));
        }
        if self.rec_height == 0 || self.rec_batch_size == 0 {
            return Err(OcrError::InvalidConfig(
                "rec_height and rec_batch_size must be >= 1".into(),
            ));
        }
        if !(1.0..=4.0).contains(&self.user_zoom_scale) {
            return Err(OcrError::InvalidConfig(
                "user_zoom_scale must be within 1.0..=4.0".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Rect {
    #[must_use]
    pub fn right(&self) -> f32 {
        self.x + self.width
    }

    #[must_use]
    pub fn bottom(&self) -> f32 {
        self.y + self.height
    }

    #[must_use]
    pub fn center_x(&self) -> f32 {
        self.x + self.width * 0.5
    }

    #[must_use]
    pub fn center_y(&self) -> f32 {
        self.y + self.height * 0.5
    }

    #[must_use]
    pub fn area(&self) -> f32 {
        self.width.max(0.0) * self.height.max(0.0)
    }

    #[must_use]
    pub fn y_overlap_ratio(&self, other: &Self) -> f32 {
        let top = self.y.max(other.y);
        let bottom = self.bottom().min(other.bottom());
        let overlap = (bottom - top).max(0.0);
        let min_h = self.height.min(other.height);
        if min_h <= f32::EPSILON {
            0.0
        } else {
            (overlap / min_h).clamp(0.0, 1.0)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quad {
    pub corners: [Point; 4],
}

impl Quad {
    #[must_use]
    pub fn from_rect(rect: Rect) -> Self {
        Self {
            corners: [
                Point { x: rect.x, y: rect.y },
                Point {
                    x: rect.right(),
                    y: rect.y,
                },
                Point {
                    x: rect.right(),
                    y: rect.bottom(),
                },
                Point {
                    x: rect.x,
                    y: rect.bottom(),
                },
            ],
        }
    }

    #[must_use]
    pub fn bounding_rect(&self) -> Rect {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for p in self.corners {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        Rect {
            x: min_x,
            y: min_y,
            width: (max_x - min_x).max(0.0),
            height: (max_y - min_y).max(0.0),
        }
    }

    #[must_use]
    pub fn width(&self) -> f32 {
        let top = hypot_dist(self.corners[0], self.corners[1]);
        let bottom = hypot_dist(self.corners[3], self.corners[2]);
        (top + bottom) * 0.5
    }

    #[must_use]
    pub fn height(&self) -> f32 {
        let left = hypot_dist(self.corners[0], self.corners[3]);
        let right = hypot_dist(self.corners[1], self.corners[2]);
        (left + right) * 0.5
    }
}

fn hypot_dist(a: Point, b: Point) -> f32 {
    (a.x - b.x).hypot(a.y - b.y)
}

#[derive(Debug, Clone, PartialEq)]
pub struct CharScore {
    pub ch: String,
    pub confidence: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextLine {
    pub quad: Quad,
    pub text: String,
    pub confidence: f32,
    pub chars: Vec<CharScore>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OcrTimings {
    pub preprocess_ms: f32,
    pub detect_ms: f32,
    pub recognize_ms: f32,
    pub total_ms: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OcrOutput {
    pub lines: Vec<TextLine>,
    pub image_width: u32,
    pub image_height: u32,
    pub timings: OcrTimings,
}

/// Hint the OS and C allocator to release unused freed heap pages back to the system
/// so idle RSS/working-set drops immediately after captures or engine unloads.
pub fn trim_process_memory() {
    #[cfg(windows)]
    unsafe {
        use std::ffi::c_void;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn SetProcessWorkingSetSize(
                h_process: *mut c_void,
                min_working_set_size: usize,
                max_working_set_size: usize,
            ) -> i32;
        }
        let _ = SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        let _ = malloc_trim(0);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn quad_bounding_rect_and_dimensions() {
        let quad = Quad::from_rect(Rect {
            x: 10.0,
            y: 20.0,
            width: 100.0,
            height: 24.0,
        });
        let rect = quad.bounding_rect();
        assert_eq!(rect.x, 10.0);
        assert_eq!(rect.y, 20.0);
        assert_eq!(rect.width, 100.0);
        assert_eq!(rect.height, 24.0);
        assert!((quad.width() - 100.0).abs() < 1e-4);
        assert!((quad.height() - 24.0).abs() < 1e-4);
    }

    #[test]
    fn y_overlap_ratio_distinguishes_same_vs_different_lines() {
        let a = Rect {
            x: 0.0,
            y: 10.0,
            width: 80.0,
            height: 20.0,
        };
        let same_line = Rect {
            x: 90.0,
            y: 12.0,
            width: 60.0,
            height: 20.0,
        };
        let next_line = Rect {
            x: 0.0,
            y: 35.0,
            width: 80.0,
            height: 20.0,
        };
        assert!((a.y_overlap_ratio(&same_line) - 0.9).abs() < 1e-4);
        assert_eq!(a.y_overlap_ratio(&next_line), 0.0);
    }

    #[test]
    fn model_paths_validate_reports_missing_file() {
        let paths = ModelPaths::from_dir("nonexistent-models-dir-for-test");
        let err = paths.validate().expect_err("expected missing file error");
        assert!(matches!(err, OcrError::MissingFile(_)));
    }

    #[test]
    fn default_config_is_valid() {
        let cfg = OcrConfig::default();
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn explicit_cyrillic_langs_reject_latin_homoglyphs_and_foreign_cyrillic() {
        assert!(!ExplicitLang::Ukrainian.is_preferred_char('a'));
        assert!(!ExplicitLang::Ukrainian.is_preferred_char('y'));
        assert!(!ExplicitLang::Ukrainian.is_preferred_char('ы'));
        assert!(ExplicitLang::Ukrainian.is_preferred_char('ї'));
        assert!(ExplicitLang::Ukrainian.is_preferred_char('а'));

        assert!(!ExplicitLang::Russian.is_preferred_char('o'));
        assert!(!ExplicitLang::Russian.is_preferred_char('ї'));
        assert!(ExplicitLang::Russian.is_preferred_char('ё'));
        assert!(ExplicitLang::Russian.is_preferred_char('о'));
    }
}
/// Folder names used before the `det/`, `rec/`, `ori/`, `vlm/` layout.
const LAYOUT_MOVES: &[(&str, &str)] = &[
    ("det_med", "det/medium"),
    ("det_small", "det/small"),
    ("rec_med", "rec/medium"),
    ("rec_small", "rec/small"),
    ("rec_cyrillic_small", "rec/cyrillic-small"),
    ("rec_cyrillic", "rec/cyrillic-medium"),
    ("doc_ori", "ori/document"),
    ("textline_ori", "ori/textline"),
    ("hd", "vlm"),
];

/// Rewrite old relative paths inside a saved JSON document.
#[must_use]
pub fn migrate_layout_paths(json: &str) -> String {
    LAYOUT_MOVES.iter().fold(json.to_string(), |text, (old, new)| {
        text.replace(&format!("\"{old}/"), &format!("\"{new}/"))
    })
}

/// Move an existing models folder to the current layout. Nothing is overwritten or downloaded.
pub fn migrate_layout(root: &std::path::Path) {
    let mut moved = false;
    for (old, new) in LAYOUT_MOVES {
        let (from, to) = (root.join(old), root.join(new));
        if !from.is_dir() || to.exists() {
            continue;
        }
        let parent_ok = to.parent().is_none_or(|p| std::fs::create_dir_all(p).is_ok());
        if parent_ok && std::fs::rename(&from, &to).is_ok() {
            moved = true;
        }
    }
    let manifest = root.join("installed.json");
    if moved && let Ok(json) = std::fs::read_to_string(&manifest) {
        let _ = std::fs::write(manifest, migrate_layout_paths(&json));
    }
}
