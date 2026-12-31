//! Cross-platform persisted OCR preferences (`%APPDATA%\ocr\config.ini` on Windows,
//! `$XDG_CONFIG_HOME/ocr/config.ini` or `~/.config/ocr/config.ini` on Linux).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use ocr_core::{ExplicitLang, HdModelId, LanguageMode, ModelPaths, ModelVariant};
use ocr_parser::{ContentMode, ParserConfig};

// Modifier bitflags matching Win32 `RegisterHotKey` (`MOD_ALT`, `MOD_CONTROL`, `MOD_SHIFT`, `MOD_WIN`).
pub const HOTKEY_MOD_ALT: u32 = 0x0001;
pub const HOTKEY_MOD_CTRL: u32 = 0x0002;
pub const HOTKEY_MOD_SHIFT: u32 = 0x0004;
pub const HOTKEY_MOD_WIN: u32 = 0x0008;

/// Default accent/selection color (`0x00BBGGRR` for `#CCCCDD`).
pub const DEFAULT_ACCENT_BGR: u32 = 0x00DD_CCCC;
/// Default selection frame colour, #62A0EA.
pub const DEFAULT_SELECTION_BGR: u32 = 0x00EA_A062;

/// Optional hosted `models.json` URL (e.g. `https://raw.githubusercontent.com/<owner>/<repo>/main/crates/ocr-app/models.json`)
/// checked automatically by Settings for curated catalog bumps and new model repos.
pub const DEFAULT_CATALOG_URL: &str = "";

/// User-facing output format mode selectable on the overlay toolbar or via `config.ini`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FormatMode {
    #[default]
    Auto,
    SingleLine,
    Url,
    Table,
    Markdown,
    Code,
    Raw,
}

impl FormatMode {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::SingleLine => "1-Line",
            Self::Url => "URL",
            Self::Table => "Table",
            Self::Markdown => "MD",
            Self::Code => "Code",
            Self::Raw => "Raw",
        }
    }

    #[must_use]
    pub fn as_key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::SingleLine => "single-line",
            Self::Url => "url",
            Self::Table => "table",
            Self::Markdown => "markdown",
            Self::Code => "code",
            Self::Raw => "raw",
        }
    }

    #[must_use]
    pub fn from_key(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "single-line" | "singleline" | "one-line" | "oneline" | "1-line" => {
                Some(Self::SingleLine)
            }
            "url" | "urls" | "link" | "links" => Some(Self::Url),
            "table" | "tsv" => Some(Self::Table),
            "markdown" | "md" => Some(Self::Markdown),
            "code" => Some(Self::Code),
            "raw" => Some(Self::Raw),
            _ => None,
        }
    }

    #[must_use]
    pub fn to_parser_config(self) -> ParserConfig {
        match self {
            Self::Auto => ParserConfig {
                mode: ContentMode::Auto,
                markdown_tables: false,
                ..ParserConfig::default()
            },
            Self::SingleLine => ParserConfig {
                mode: ContentMode::SingleLine,
                detect_tables: false,
                enable_xy_cut: false,
                ..ParserConfig::default()
            },
            Self::Url => ParserConfig {
                mode: ContentMode::Url,
                detect_tables: false,
                enable_xy_cut: false,
                ..ParserConfig::default()
            },
            Self::Table => ParserConfig {
                mode: ContentMode::Table,
                markdown_tables: false,
                ..ParserConfig::default()
            },
            Self::Markdown => ParserConfig {
                mode: ContentMode::Table,
                markdown_tables: true,
                ..ParserConfig::default()
            },
            Self::Code => ParserConfig {
                mode: ContentMode::Code,
                detect_tables: false,
                ..ParserConfig::default()
            },
            Self::Raw => ParserConfig {
                mode: ContentMode::Raw,
                detect_tables: false,
                enable_xy_cut: false,
                ..ParserConfig::default()
            },
        }
    }
}

/// Entry selectable in the searchable language dropdown: either one of the 4 core modes
/// or an explicit single language.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LangChoice {
    Mode(LanguageMode),
    Explicit(ExplicitLang),
}

impl LangChoice {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Mode(m) => AppSettings::mode_label(m),
            Self::Explicit(lang) => lang.name(),
        }
    }
}

/// Persisted OCR settings editable from the overlay toolbar & Settings window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppSettings {
    pub parsing_enabled: bool,
    pub format: FormatMode,
    pub markdown_tables: bool,
    pub language: LanguageMode,
    pub explicit_lang: Option<ExplicitLang>,
    pub toast_preview: bool,
    pub open_editor_after_grab: bool,
    pub dark_mode_fix: bool,
    pub upscale_small: bool,
    pub hd_mode: bool,
    pub hd_model: HdModelId,
    /// Optional data-driven `models.json` VL pack ID (e.g. `"hd_qwen3_q4"` or a future remote ID).
    pub vl_pack_id: Option<String>,
    /// Optional custom VL GGUF folder name under `models/hd/custom/<name>/`.
    pub custom_vl_model: Option<String>,
    pub custom_det: Option<String>,
    pub custom_rec: Option<String>,
    /// Optional HTTPS URL for refreshing `models.json` remotely (empty = offline embedded catalog).
    pub catalog_url: String,
    pub det_variant: ModelVariant,
    pub rec_variant: ModelVariant,
    pub use_cyrillic_model: bool,
    pub cyrillic_variant: ModelVariant,
    pub use_doc_ori: bool,
    pub use_line_ori: bool,
    pub use_pp_structure_table: bool,
    pub hotkey_mods: u32,
    pub hotkey_vk: u32,
    /// UI accent color in `0x00BBGGRR` format (stored as `#RRGGBB` in `config.ini`).
    pub accent_color: u32,
    /// Selection rectangle dash color in `0x00BBGGRR` format (stored as `#RRGGBB` in `config.ini`).
    pub selection_color: u32,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            parsing_enabled: true,
            format: FormatMode::Auto,
            markdown_tables: false,
            language: LanguageMode::Mixed,
            explicit_lang: None,
            toast_preview: true,
            open_editor_after_grab: false,
            dark_mode_fix: false,
            upscale_small: true,
            hd_mode: false,
            hd_model: HdModelId::default(),
            vl_pack_id: None,
            custom_vl_model: None,
            custom_det: None,
            custom_rec: None,
            catalog_url: DEFAULT_CATALOG_URL.to_string(),
            det_variant: ModelVariant::Small,
            rec_variant: ModelVariant::Small,
            use_cyrillic_model: true,
            cyrillic_variant: ModelVariant::Small,
            use_doc_ori: false,
            use_line_ori: false,
            use_pp_structure_table: true,
            hotkey_mods: 0,
            hotkey_vk: 0,
            accent_color: DEFAULT_ACCENT_BGR,
            selection_color: DEFAULT_SELECTION_BGR,
        }
    }
}

impl AppSettings {
    pub const ALL_MODES: [LanguageMode; 3] = [
        LanguageMode::Mixed,
        LanguageMode::Main,
        LanguageMode::Cyrillic,
    ];

    #[must_use]
    pub fn mode_label(lang: LanguageMode) -> &'static str {
        match lang {
            LanguageMode::Mixed => "Mixed",
            LanguageMode::Main => "Main",
            LanguageMode::Cyrillic => "Cyrillic",
        }
    }

    #[must_use]
    pub fn active_choice(&self) -> LangChoice {
        match self.explicit_lang {
            Some(lang) => LangChoice::Explicit(lang),
            None => LangChoice::Mode(self.language),
        }
    }

    #[must_use]
    pub fn active_language_label(&self) -> &'static str {
        self.active_choice().label()
    }

    #[must_use]
    pub fn has_hotkey(&self) -> bool {
        self.hotkey_mods != 0 && is_supported_hotkey_vk(self.hotkey_vk)
    }

    #[must_use]
    pub fn hotkey_display(&self) -> String {
        format_hotkey(self.hotkey_mods, self.hotkey_vk)
    }

    /// Subtle dark-surface tint derived from `accent_color` (`0x00BBGGRR`).
    #[must_use]
    pub fn accent_tint(&self) -> u32 {
        Self::tint_on_dark(self.accent_color)
    }

    /// Blend a `0x00BBGGRR` accent color ~16% over `#202020` for active button backgrounds.
    #[must_use]
    pub fn tint_on_dark(bgr: u32) -> u32 {
        let blend = |ch: u32| -> u32 {
            let c = ch as i32;
            (32 + ((c - 32) * 16) / 100).clamp(0, 255) as u32
        };
        let r = blend(bgr & 0xFF);
        let g = blend((bgr >> 8) & 0xFF);
        let b = blend((bgr >> 16) & 0xFF);
        (b << 16) | (g << 8) | r
    }

    /// Short display label for the currently selected catalog or custom VL model.
    #[must_use]
    pub fn active_vl_label(&self) -> String {
        if let Some(custom) = &self.custom_vl_model {
            return custom.clone();
        }
        if let Some(pack_id) = &self.vl_pack_id {
            let catalog = crate::models::load_catalog_with_cached_repos();
            if let Some(pack) = catalog.find_pack(pack_id) {
                return pack.display_short_label().to_string();
            }
            return pack_id.clone();
        }
        self.hd_model.short_label().to_string()
    }

    /// Resolve the preferred (or any installed) catalog or custom VL GGUF model.
    #[must_use]
    pub fn resolve_vl_paths(&self, models_dir: &Path) -> Option<ocr_core::HdModelPaths> {
        let catalog = crate::models::load_catalog_with_cached_repos();
        self.resolve_vl_paths_with_catalog(models_dir, &catalog)
    }

    /// Resolve the preferred (or any installed) VL GGUF model against an already-loaded `ModelCatalog`.
    #[must_use]
    pub fn resolve_vl_paths_with_catalog(
        &self,
        models_dir: &Path,
        catalog: &crate::catalog::ModelCatalog,
    ) -> Option<ocr_core::HdModelPaths> {
        catalog.resolve_vl_paths(
            models_dir,
            self.vl_pack_id.as_deref(),
            self.hd_model,
            self.custom_vl_model.as_deref(),
        )
    }

    /// Resolve ONNX `ModelPaths` honoring selected `Medium`/`Small` variants and add-on toggles.
    #[must_use]
    pub fn resolve_model_paths(&self, models_dir: &Path) -> ModelPaths {
        let mut paths = ModelPaths::from_dir_with_options(
            models_dir,
            self.det_variant,
            self.rec_variant,
            self.use_cyrillic_model,
            self.use_doc_ori,
            self.use_line_ori,
        )
        .with_cyrillic_variant(models_dir, self.cyrillic_variant)
        .with_pp_structure_table(self.use_pp_structure_table);

        // Your own models replace the built-in ones while their files exist.
        if let Some(name) = &self.custom_det {
            let model = models_dir.join("custom/det").join(name).join("inference.onnx");
            if model.is_file() {
                paths.det_model = model;
            }
        }
        if let Some(name) = &self.custom_rec {
            let dir = models_dir.join("custom/rec").join(name);
            let (model, dict) = (dir.join("inference.onnx"), dir.join("inference.yml"));
            if model.is_file() && dict.is_file() {
                paths.rec_model = model;
                paths.rec_config = dict;
            }
        }
        paths
    }

    /// Build the effective `ParserConfig`, bypassing all formatting/cleanup when `parsing_enabled` is OFF.
    #[must_use]
    pub fn effective_parser_config(&self) -> ParserConfig {
        if !self.parsing_enabled {
            return FormatMode::Raw.to_parser_config();
        }
        let mut cfg = self.format.to_parser_config();
        if self.markdown_tables {
            cfg.markdown_tables = true;
        }
        cfg
    }

    pub fn apply_choice(&mut self, choice: LangChoice) -> bool {
        let prev = (self.language, self.explicit_lang);
        match choice {
            LangChoice::Mode(mode) => {
                self.language = mode;
                self.explicit_lang = None;
            }
            LangChoice::Explicit(lang) => {
                self.language = lang.script_mode();
                self.explicit_lang = Some(lang);
            }
        }
        (self.language, self.explicit_lang) != prev
    }

    #[must_use]
    pub fn filter_language_choices(&self, query: &str) -> Vec<LangChoice> {
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            let mut out: Vec<LangChoice> =
                Self::ALL_MODES.into_iter().map(LangChoice::Mode).collect();
            if let Some(active_exp) = self.explicit_lang {
                out.push(LangChoice::Explicit(active_exp));
            }
            return out;
        }

        let mut out = Vec::with_capacity(8);
        for mode in Self::ALL_MODES {
            let main_alias = mode == LanguageMode::Main
                && ["chinese", "japanese"].iter().any(|name| name.starts_with(&q));
            if Self::mode_label(mode).to_ascii_lowercase().contains(&q) || main_alias {
                out.push(LangChoice::Mode(mode));
            }
        }
        for lang in ExplicitLang::ALL {
            if !matches!(lang, ExplicitLang::Chinese | ExplicitLang::Japanese) && lang.matches_query(&q) {
                out.push(LangChoice::Explicit(lang));
                if out.len() >= 8 {
                    break;
                }
            }
        }
        out
    }

    #[must_use]
    pub fn default_config_path() -> PathBuf {
        #[cfg(windows)]
        {
            if let Ok(appdata) = env::var("APPDATA") {
                return PathBuf::from(appdata).join("ocr").join("config.ini");
            }
            PathBuf::from("ocr.ini")
        }
        #[cfg(not(windows))]
        {
            if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
                if !xdg.is_empty() {
                    return PathBuf::from(xdg).join("ocr").join("config.ini");
                }
            }
            if let Ok(home) = env::var("HOME") {
                return PathBuf::from(home).join(".config").join("ocr").join("config.ini");
            }
            PathBuf::from("ocr.ini")
        }
    }

    #[must_use]
    pub fn load_or_default(path: &Path) -> Self {
        if let Ok(raw) = fs::read_to_string(path) {
            return Self::from_ini(&raw);
        }
        #[cfg(windows)]
        if let Ok(appdata) = env::var("APPDATA") {
            let legacy = PathBuf::from(appdata).join("snapocr").join("config.ini");
            if legacy != path {
                if let Ok(raw) = fs::read_to_string(&legacy) {
                    return Self::from_ini(&raw);
                }
            }
        }
        Self::default()
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create config dir {}: {e}", parent.display()))?;
            }
        }
        fs::write(path, self.to_ini())
            .map_err(|e| format!("failed to write settings {}: {e}", path.display()))
    }

    #[must_use]
    pub fn to_ini(&self) -> String {
        let lang = match self.language {
            LanguageMode::Mixed => "mixed",
            LanguageMode::Main => "main",
            LanguageMode::Cyrillic => "cyrillic",
        };
        let explicit = self.explicit_lang.map_or("", ExplicitLang::code);
        format!(
            "# OCR persisted settings\n\
             parsing_enabled={}\n\
             format={}\n\
             markdown_tables={}\n\
             language={}\n\
             explicit_lang={}\n\
             toast_preview={}\n\
             open_editor_after_grab={}\n\
             dark_mode_fix={}\n\
             upscale_small={}\n\
             hd_mode={}\n\
             hd_model={}\n\
             catalog_url={}\n\
             custom_det={}\n\
             custom_rec={}\n\
             det_variant={}\n\
             rec_variant={}\n\
             use_cyrillic_model={}\n\
             cyrillic_variant={}\n\
             use_doc_ori={}\n\
             use_line_ori={}\n\
             use_pp_structure_table={}\n\
             hotkey_mods={}\n\
             hotkey_vk={}\n\
             accent_color={}\n\
             selection_color={}\n",
            self.parsing_enabled,
            self.format.as_key(),
            self.markdown_tables,
            lang,
            explicit,
            self.toast_preview,
            self.open_editor_after_grab,
            self.dark_mode_fix,
            self.upscale_small,
            self.hd_mode,
            self.custom_vl_model
                .as_deref()
                .map(|c| format!("custom:{c}"))
                .or_else(|| self.vl_pack_id.clone())
                .unwrap_or_else(|| self.hd_model.key().to_string()),
            self.catalog_url,
            self.custom_det.as_deref().unwrap_or(""),
            self.custom_rec.as_deref().unwrap_or(""),
            self.det_variant.as_key(),
            self.rec_variant.as_key(),
            self.use_cyrillic_model,
            self.cyrillic_variant.as_key(),
            self.use_doc_ori,
            self.use_line_ori,
            self.use_pp_structure_table,
            self.hotkey_mods,
            self.hotkey_vk,
            format_hex_rgb(self.accent_color),
            format_hex_rgb(self.selection_color),
        )
    }

    #[must_use]
    pub fn from_ini(raw: &str) -> Self {
        let mut cfg = Self::default();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((k, v)) = trimmed.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            match key {
                "parsing_enabled" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.parsing_enabled = b;
                    }
                }
                "format" => {
                    if let Some(f) = FormatMode::from_key(val) {
                        cfg.format = f;
                    }
                }
                "markdown_tables" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.markdown_tables = b;
                    }
                }
                "language" => {
                    cfg.language = match val.to_ascii_lowercase().as_str() {
                        "mixed" | "auto" | "all" | "latin-cyrillic" | "latin/cyrillic" => {
                            LanguageMode::Mixed
                        }
                        "main" | "latin" | "latin-cjk" | "cjk" => LanguageMode::Main,
                        "cyrillic" | "eslav" => LanguageMode::Cyrillic,
                        _ => cfg.language,
                    };
                }
                "explicit_lang" => {
                    cfg.explicit_lang = if val.is_empty() {
                        None
                    } else {
                        ExplicitLang::from_key(val)
                            .filter(|l| !matches!(l, ExplicitLang::Chinese | ExplicitLang::Japanese))
                    };
                }
                "toast_preview" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.toast_preview = b;
                    }
                }
                "open_editor_after_grab" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.open_editor_after_grab = b;
                    }
                }
                "dark_mode_fix" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.dark_mode_fix = b;
                    }
                }
                "upscale_small" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.upscale_small = b;
                    }
                }
                "hd_mode" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.hd_mode = b;
                    }
                }
                "hd_model" => {
                    if let Some(custom) = val.strip_prefix("custom:") {
                        if !custom.is_empty() {
                            cfg.custom_vl_model = Some(custom.to_string());
                            cfg.vl_pack_id = None;
                        }
                    } else if let Some(id) = HdModelId::from_key(val) {
                        cfg.hd_model = id;
                        cfg.vl_pack_id =
                            Some(crate::catalog::hd_model_id_to_pack_id(id).to_string());
                        cfg.custom_vl_model = None;
                    } else if !val.is_empty() {
                        cfg.vl_pack_id = Some(val.to_string());
                        cfg.custom_vl_model = None;
                    }
                }
                "custom_det" => cfg.custom_det = Some(val.to_string()).filter(|v| !v.is_empty()),
                "custom_rec" => cfg.custom_rec = Some(val.to_string()).filter(|v| !v.is_empty()),
                "catalog_url" => {
                    if !val.is_empty() {
                        cfg.catalog_url = val.to_string();
                    }
                }
                "det_variant" => {
                    if let Some(v) = ModelVariant::from_key(val) {
                        cfg.det_variant = v;
                    }
                }
                "rec_variant" => {
                    if let Some(v) = ModelVariant::from_key(val) {
                        cfg.rec_variant = v;
                    }
                }
                "cyrillic_variant" => {
                    if let Some(v) = ModelVariant::from_key(val) {
                        cfg.cyrillic_variant = v;
                    }
                }
                "use_cyrillic_model" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.use_cyrillic_model = b;
                    }
                }
                "use_doc_ori" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.use_doc_ori = b;
                    }
                }
                "use_line_ori" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.use_line_ori = b;
                    }
                }
                "use_pp_structure_table" => {
                    if let Some(b) = parse_bool(val) {
                        cfg.use_pp_structure_table = b;
                    }
                }
                "hotkey_mods" => {
                    if let Ok(m) = val.parse::<u32>() {
                        cfg.hotkey_mods = m & 0x0F;
                    }
                }
                "hotkey_vk" => {
                    if let Ok(vk) = val.parse::<u32>() {
                        if vk == 0 || is_supported_hotkey_vk(vk) {
                            cfg.hotkey_vk = vk;
                        }
                    }
                }
                "accent_color" => {
                    if let Some(c) = parse_hex_rgb(val) {
                        cfg.accent_color = c;
                    }
                }
                "selection_color" => {
                    if let Some(c) = parse_hex_rgb(val) {
                        cfg.selection_color = c;
                    }
                }
                _ => {}
            }
        }
        cfg
    }
}

/// Check if `vk` is a valid non-modifier virtual-key code (`A-Z`, `0-9`, `F1-F12`).
#[must_use]
pub fn is_supported_hotkey_vk(vk: u32) -> bool {
    (0x41..=0x5A).contains(&vk)
        || (0x30..=0x39).contains(&vk)
        || (0x70..=0x7B).contains(&vk)
}

/// Format modifier bitflags + virtual key as a readable label (e.g. `"Win + Shift + A"`),
/// or `"Not set"` when no global shortcut is configured.
#[must_use]
pub fn format_hotkey(mods: u32, vk: u32) -> String {
    if mods == 0 || !is_supported_hotkey_vk(vk) {
        return "Not set".to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    if (mods & HOTKEY_MOD_WIN) != 0 {
        parts.push(if cfg!(windows) { "Win" } else { "Super" }.to_string());
    }
    if (mods & HOTKEY_MOD_CTRL) != 0 {
        parts.push("Ctrl".to_string());
    }
    if (mods & HOTKEY_MOD_SHIFT) != 0 {
        parts.push("Shift".to_string());
    }
    if (mods & HOTKEY_MOD_ALT) != 0 {
        parts.push("Alt".to_string());
    }
    parts.push(format_vk(vk));
    parts.join(" + ")
}

fn format_vk(vk: u32) -> String {
    if (0x41..=0x5A).contains(&vk) || (0x30..=0x39).contains(&vk) {
        return char::from_u32(vk).map_or_else(|| "?".to_string(), |c| c.to_string());
    }
    if (0x70..=0x7B).contains(&vk) {
        return format!("F{}", vk - 0x6F);
    }
    format!("Key({vk})")
}

fn format_hex_rgb(bgr: u32) -> String {
    let r = bgr & 0xFF;
    let g = (bgr >> 8) & 0xFF;
    let b = (bgr >> 16) & 0xFF;
    format!("#{r:02X}{g:02X}{b:02X}")
}

fn parse_hex_rgb(s: &str) -> Option<u32> {
    let hex = s.trim().trim_start_matches('#');
    if hex.len() != 6 {
        return None;
    }
    let rgb = u32::from_str_radix(hex, 16).ok()?;
    let (r, g, b) = ((rgb >> 16) & 0xFF, (rgb >> 8) & 0xFF, rgb & 0xFF);
    Some((b << 16) | (g << 8) | r)
}

fn parse_bool(s: &str) -> Option<bool> {
    match s.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_settings_ini_with_custom_hotkey_and_models() {
        let orig = AppSettings {
            parsing_enabled: false,
            format: FormatMode::SingleLine,
            markdown_tables: true,
            language: LanguageMode::Main,
            explicit_lang: Some(ExplicitLang::Spanish),
            toast_preview: true,
            open_editor_after_grab: true,
            dark_mode_fix: false,
            upscale_small: true,
            hd_mode: true,
            hd_model: HdModelId::Qwen3Vl2bQ4,
            vl_pack_id: Some("hd_qwen3_q4".to_string()),
            custom_vl_model: None,
            custom_det: None,
            custom_rec: None,
            catalog_url: "https://raw.githubusercontent.com/example/ocr/main/models.json".to_string(),
            det_variant: ModelVariant::Small,
            rec_variant: ModelVariant::Medium,
            use_cyrillic_model: true,
            cyrillic_variant: ModelVariant::Small,
            use_doc_ori: false,
            use_line_ori: true,
            use_pp_structure_table: true,
            hotkey_mods: HOTKEY_MOD_CTRL | HOTKEY_MOD_SHIFT,
            hotkey_vk: u32::from(b'S'),
            accent_color: 0x0032_59FF,
            selection_color: 0x00FF_9933,
        };
        let parsed = AppSettings::from_ini(&orig.to_ini());
        assert_eq!(parsed, orig);
        assert_eq!(parsed.hotkey_display(), "Ctrl + Shift + S");
        assert_eq!(parsed.effective_parser_config().mode, ContentMode::Raw);
    }

    #[test]
    fn default_has_no_global_hotkey_and_round_trips_unset() {
        let def = AppSettings::default();
        assert!(!def.has_hotkey());
        assert_eq!(def.hotkey_display(), "Not set");
        let parsed = AppSettings::from_ini(&def.to_ini());
        assert!(!parsed.has_hotkey());
        assert_eq!(parsed.hotkey_display(), "Not set");
    }

    #[test]
    fn search_filters_three_modes_and_explicit_languages() {
        let settings = AppSettings::default();
        assert_eq!(settings.filter_language_choices("").len(), 3);
        assert_eq!(
            settings.filter_language_choices("sp"),
            vec![LangChoice::Explicit(ExplicitLang::Spanish)]
        );
    }
}
