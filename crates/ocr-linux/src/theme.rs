//! Linux theme detection (`System` / `Dark` / `Light`) and KDE Breeze Dark / Light GTK4 CSS.

use std::cell::Cell;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use ocr_app::settings::{AppSettings, DEFAULT_ACCENT_BGR};

thread_local! {
    static LAST_APPLIED_THEME: Cell<Option<(bool, u32)>> = const { Cell::new(None) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThemeMode {
    #[default]
    System,
    Dark,
    Light,
}

impl ThemeMode {
    pub const ALL: [Self; 3] = [Self::System, Self::Dark, Self::Light];

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::System => "System",
            Self::Dark => "Dark",
            Self::Light => "Light",
        }
    }

    #[must_use]
    pub fn as_key(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }

    #[must_use]
    pub fn from_key(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "system" => Some(Self::System),
            "dark" => Some(Self::Dark),
            "light" => Some(Self::Light),
            _ => None,
        }
    }
}

fn theme_pref_path() -> PathBuf {
    let cfg = AppSettings::default_config_path();
    cfg.parent()
        .map_or_else(|| PathBuf::from("theme"), |p| p.join("theme"))
}

#[must_use]
pub fn load_theme_mode() -> ThemeMode {
    fs::read_to_string(theme_pref_path())
        .ok()
        .and_then(|raw| ThemeMode::from_key(&raw))
        .unwrap_or(ThemeMode::System)
}

pub fn save_theme_mode(mode: ThemeMode) {
    let path = theme_pref_path();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let _ = fs::write(path, mode.as_key());
}

#[must_use]
pub fn effective_accent(accent_bgr: u32, is_dark: bool) -> u32 {
    if !is_dark && accent_bgr == DEFAULT_ACCENT_BGR {
        0x00B9_8029 // Breeze Light #2980b9
    } else {
        accent_bgr
    }
}

/// Resolve whether the UI should render in dark mode for `mode`.
#[must_use]
pub fn resolve_is_dark(mode: ThemeMode) -> bool {
    match mode {
        ThemeMode::Dark => true,
        ThemeMode::Light => false,
        ThemeMode::System => detect_system_dark().unwrap_or(true),
    }
}

/// Apply the resolved Dark/Light GTK4 CSS and window decoration hint when theme or accent changes.
pub fn apply_theme(provider: &gtk4::CssProvider, settings: &AppSettings) {
    let is_dark = resolve_is_dark(load_theme_mode());
    let accent = effective_accent(settings.accent_color, is_dark);
    let key = (is_dark, accent);
    let unchanged = LAST_APPLIED_THEME.with(|cell| cell.get() == Some(key));
    if unchanged {
        return;
    }
    LAST_APPLIED_THEME.with(|cell| cell.set(Some(key)));
    if let Some(gtk_settings) = gtk4::Settings::default() {
        gtk_settings.set_gtk_application_prefer_dark_theme(is_dark);
    }
    provider.load_from_data(&build_app_css(accent, is_dark));
}

#[must_use]
pub fn build_app_css(accent_bgr: u32, is_dark: bool) -> String {
    let r = accent_bgr & 0xFF;
    let g = (accent_bgr >> 8) & 0xFF;
    let b = (accent_bgr >> 16) & 0xFF;
    let luma = r * 299 + g * 587 + b * 114;
    let active_fg = if luma >= 128_000 { "#141414" } else { "#ffffff" };
    let accent_hex = format!("#{r:02x}{g:02x}{b:02x}");

    let (
        win_bg,
        fg,
        muted,
        surface_bg,
        btn_bg,
        btn_hover,
        border,
        sep_bg,
        tab_track_bg,
        tab_active_bg,
        tab_active_hover,
        list_bg,
        list_border,
        check_bg,
        check_checked_bg,
        check_checked_border,
        banner_bg,
        pop_active_bg,
        raw_bg,
        raw_fg,
        highlight,
    ) = if is_dark {
        (
            "#232629", "#eff0f1", "#a1a9b1", "#1b1e20", "#2a2e32", "#31363b", "#42474d",
            "#31363b", "#1b1e20", "#353a40", "#3d434a", "#1b1e20", "#31363b", "#1b1e20",
            "#2a2e32", "#6c7278", "#234963", "#2b3137", "#483418", "#eff0f1", "#3daee9",
        )
    } else {
        (
            "#eff0f1", "#232629", "#6c7278", "#fcfcfc", "#fcfcfc", "#e3e5e7", "#bcbebf",
            "#d5d7d9", "#e3e5e7", "#dcebf5", "#cde3f2", "#fcfcfc", "#d0d2d4", "#fcfcfc",
            "#dcebf5", "#2980b9", "#dcebf5", "#dcebf5", "#fde8cc", "#6b3a00", "#2980b9",
        )
    };

    format!(
        r"
        @define-color theme_fg_color {fg};
        @define-color theme_text_color {fg};
        @define-color theme_bg_color {win_bg};
        @define-color theme_base_color {list_bg};
        @define-color theme_unfocused_fg_color {fg};
        @define-color theme_unfocused_text_color {fg};
        @define-color theme_unfocused_bg_color {win_bg};
        @define-color theme_unfocused_base_color {list_bg};
        @define-color theme_selected_bg_color {highlight};
        @define-color theme_selected_fg_color #ffffff;
        @define-color theme_unfocused_selected_bg_color {highlight};
        @define-color theme_unfocused_selected_fg_color #ffffff;
        @define-color borders {border};
        @define-color unfocused_borders {border};
        @define-color window_bg_color {win_bg};
        @define-color window_fg_color {fg};
        @define-color view_bg_color {list_bg};
        @define-color view_fg_color {fg};
        @define-color headerbar_bg_color {win_bg};
        @define-color headerbar_fg_color {fg};
        @define-color headerbar_backdrop_color {win_bg};

        .ocr-overlay-win, .ocr-overlay-win:backdrop {{ background-color: #000000; }}
        .ocr-toolbar, .ocr-toolbar:backdrop {{ background-color: {win_bg}; border: 1px solid {border}; border-radius: 6px; padding: 5px 6px; }}
        .ocr-sep, .ocr-sep:backdrop {{ background-color: {sep_bg}; min-width: 1px; margin: 5px 2px; }}
        .ocr-mode-btn, .ocr-mode-btn:backdrop, .ocr-lang-btn, .ocr-lang-btn:backdrop {{
            background-color: {btn_bg}; background-image: none; color: {fg}; border: 1px solid {border};
            border-radius: 4px; padding: 3px 8px; min-height: 24px; min-width: 24px;
            box-shadow: none; outline-style: none; opacity: 1;
        }}
        .ocr-mode-btn:hover, .ocr-lang-btn:hover {{ background-color: {btn_hover}; border-color: {highlight}; color: {fg}; }}
        .ocr-overlay-win .ocr-active, .ocr-overlay-win .ocr-active:backdrop {{ background-color: {accent_hex}; border-color: {accent_hex}; color: {active_fg}; }}
        .ocr-close-btn:hover {{ background-color: #da4453; border-color: #da4453; color: #ffffff; }}
        .ocr-badge, .ocr-badge:backdrop {{ background-color: {win_bg}; border: 1px solid {accent_hex}; border-radius: 4px; padding: 2px 8px; font-size: 12px; color: {fg}; }}
        .ocr-raw-badge, .ocr-raw-badge:backdrop {{ background-color: {raw_bg}; border: 1px solid #f67400; border-radius: 4px; padding: 2px 8px; font-weight: 600; font-size: 12px; color: {raw_fg}; }}
        .ocr-popover > contents, .ocr-popover:backdrop > contents {{ background-color: {win_bg}; border: 1px solid {border}; border-radius: 4px; color: {fg}; padding: 4px; }}
        .ocr-popover entry, .ocr-popover entry:backdrop, .ocr-popover searchentry, .ocr-popover searchentry:backdrop {{
            background-color: {surface_bg}; background-image: none; color: {fg};
            border: 1px solid {border}; border-radius: 4px;
            padding: 4px 8px; min-height: 24px; box-shadow: none; outline-style: none;
        }}
        .ocr-popover searchentry:focus-within, .ocr-popover entry:focus-within {{ border-color: {highlight}; }}
        .ocr-popover searchentry > image, .ocr-popover searchentry:backdrop > image {{ margin-right: 6px; color: {muted}; }}
        .ocr-popover list, .ocr-popover row {{ background: transparent; border: none; padding: 0; }}
        .ocr-pop-item, .ocr-pop-item:backdrop {{ background: transparent; background-image: none; border: none; border-radius: 4px; color: {fg}; padding: 5px 10px; box-shadow: none; outline-style: none; }}
        .ocr-pop-item:hover {{ background-color: {btn_hover}; }}
        .ocr-pop-item.ocr-active, .ocr-pop-item.ocr-active:backdrop {{ background-color: {pop_active_bg}; border-left: 3px solid {highlight}; color: {fg}; }}

        window.ocr-kde-win, window.ocr-kde-win:backdrop {{
            background-color: {win_bg}; color: {fg}; filter: none; transition: none;
        }}
        window.ocr-kde-win *, window.ocr-kde-win:backdrop * {{
            filter: none; transition: none;
        }}
        window.ocr-kde-win label, window.ocr-kde-win:backdrop label, window.ocr-kde-win label:backdrop {{
            color: inherit; opacity: 1;
        }}
        window.ocr-kde-win button, window.ocr-kde-win:backdrop button, window.ocr-kde-win button:backdrop {{
            background-color: {btn_bg}; background-image: none; color: {fg};
            border: 1px solid {border}; border-radius: 4px; padding: 4px 10px;
            min-height: 24px; box-shadow: none; outline-style: none; opacity: 1;
        }}
        window.ocr-kde-win button > label, window.ocr-kde-win:backdrop button > label,
        window.ocr-kde-win button:backdrop > label, window.ocr-kde-win button:backdrop label {{
            color: inherit; opacity: 1;
        }}
        .ocr-kde-win button:hover {{ background-color: {btn_hover}; border-color: {highlight}; }}
        .ocr-kde-win button:disabled, .ocr-kde-win button:disabled:backdrop {{ opacity: 0.48; }}
        .ocr-kde-win colorbutton > button, .ocr-kde-win colorbutton > button:backdrop {{ padding: 2px 4px; min-width: 36px; }}
        .ocr-kde-win button.flat, .ocr-kde-win button.flat:backdrop {{ background-color: transparent; border-color: transparent; }}
        .ocr-kde-win button.flat:hover {{ background-color: {btn_hover}; border-color: transparent; }}
        .ocr-kde-win button.suggested-action, .ocr-kde-win button.suggested-action:backdrop {{
            background-color: {tab_active_bg}; border-color: {highlight}; color: {fg};
        }}
        .ocr-kde-win button.suggested-action:hover {{
            background-color: {tab_active_hover}; border-color: {highlight};
        }}
        .ocr-kde-win .ocr-tabs, .ocr-kde-win .ocr-tabs:backdrop {{
            background-color: {tab_track_bg}; border: 1px solid {list_border};
            border-radius: 4px; padding: 2px;
        }}
        .ocr-kde-win .ocr-tabs > button, .ocr-kde-win .ocr-tabs > button:backdrop {{
            background-color: transparent; border: 1px solid transparent;
            border-radius: 3px; padding: 3px 10px; min-height: 22px; color: {muted};
        }}
        .ocr-kde-win .ocr-tabs > button:hover {{
            background-color: {btn_hover}; border-color: transparent; color: {fg};
        }}
        .ocr-kde-win .ocr-tabs > button.suggested-action, .ocr-kde-win .ocr-tabs > button.suggested-action:backdrop {{
            background-color: {tab_active_bg}; border-color: {highlight}; color: {fg};
        }}
        .ocr-kde-win .ocr-tabs > button.suggested-action:hover {{
            background-color: {tab_active_hover}; border-color: {highlight};
        }}
        window.ocr-kde-win checkbutton, window.ocr-kde-win:backdrop checkbutton, window.ocr-kde-win checkbutton:backdrop {{
            border-radius: 4px; padding: 3px 4px; outline-style: none; color: {fg}; opacity: 1;
        }}
        window.ocr-kde-win checkbutton label, window.ocr-kde-win:backdrop checkbutton label, window.ocr-kde-win checkbutton:backdrop label {{
            color: {fg}; opacity: 1;
        }}
        .ocr-kde-win checkbutton:hover {{ background-color: {btn_hover}; }}
        .ocr-kde-win checkbutton check, .ocr-kde-win checkbutton check:backdrop {{
            min-width: 15px; min-height: 15px; border-radius: 3px;
            background-color: {check_bg}; background-image: none;
            border: 1px solid {border}; box-shadow: none; opacity: 1;
        }}
        .ocr-kde-win checkbutton check:checked, .ocr-kde-win checkbutton check:checked:backdrop {{
            background-color: {check_checked_bg}; border-color: {check_checked_border}; color: {fg}; opacity: 1;
        }}
        .ocr-kde-win entry, .ocr-kde-win entry:backdrop {{
            background-color: {surface_bg}; background-image: none; color: {fg};
            border: 1px solid {border}; border-radius: 4px;
            padding: 4px 10px; min-height: 24px; box-shadow: none; outline-style: none; opacity: 1;
        }}
        window.ocr-kde-win entry > text, window.ocr-kde-win:backdrop entry > text, window.ocr-kde-win entry:backdrop > text {{
            color: {fg}; opacity: 1;
        }}
        .ocr-kde-win entry placeholder, .ocr-kde-win entry:backdrop placeholder {{ color: {muted}; opacity: 1; }}
        .ocr-kde-win entry:focus-within {{ border-color: {highlight}; }}
        .ocr-kde-win scrolledwindow, .ocr-kde-win scrolledwindow:backdrop {{ border: none; background: transparent; }}
        .ocr-kde-list, .ocr-kde-list:backdrop {{
            background-color: {list_bg}; border: 1px solid {list_border}; border-radius: 4px;
        }}
        .ocr-kde-win separator, .ocr-kde-win separator:backdrop {{ background-color: {sep_bg}; min-height: 1px; }}
        window.ocr-kde-win .ocr-editor-view, window.ocr-kde-win:backdrop .ocr-editor-view,
        window.ocr-kde-win .ocr-editor-view:backdrop,
        window.ocr-kde-win .ocr-editor-view text, window.ocr-kde-win:backdrop .ocr-editor-view text,
        window.ocr-kde-win .ocr-editor-view:backdrop text, window.ocr-kde-win .ocr-editor-view text:backdrop {{
            background-color: {list_bg}; color: {fg}; font-size: 14px; opacity: 1;
        }}
        .ocr-list-row {{ padding: 7px 10px; }}
        .ocr-active-bar, .ocr-active-bar:backdrop {{ background-color: {highlight}; border-radius: 2px; min-width: 3px; }}
        .ocr-banner, .ocr-banner:backdrop {{ background-color: {banner_bg}; border-bottom: 1px solid {highlight}; padding: 8px 12px; }}
        .ocr-kde-win .ocr-section-title, .ocr-kde-win .ocr-section-title:backdrop {{ font-weight: 600; font-size: 14px; color: {fg}; }}
        .ocr-kde-win .ocr-muted, .ocr-kde-win .ocr-muted:backdrop {{ color: {muted}; font-size: 12px; }}
        .ocr-kde-win .ocr-accent-text, .ocr-kde-win .ocr-accent-text:backdrop,
        .ocr-kde-win .ocr-green-text, .ocr-kde-win .ocr-green-text:backdrop {{ color: {highlight}; font-size: 12px; }}
        .ocr-kde-win .ocr-warn-text, .ocr-kde-win .ocr-warn-text:backdrop {{ color: #d66000; font-size: 12px; }}
        .ocr-kde-win .ocr-link-remove, .ocr-kde-win .ocr-link-remove:backdrop {{ color: {muted}; font-size: 12px; padding: 2px 6px; }}
        .ocr-kde-win .ocr-link-remove:hover {{ color: {fg}; }}
        .ocr-kde-win .ocr-link-update, .ocr-kde-win .ocr-link-update:backdrop {{ color: {highlight}; font-size: 12px; padding: 2px 6px; }}
        .ocr-folder-btn {{ font-weight: 600; padding: 2px 4px; }}
        .ocr-history-item {{ font-weight: 400; padding: 2px 4px; }}
        "
    )
}

fn detect_system_dark() -> Option<bool> {
    if let Some(kde_dark) = detect_kde_dark() {
        return Some(kde_dark);
    }
    if let Some(gnome_dark) = detect_gnome_dark() {
        return Some(gnome_dark);
    }
    if let Ok(theme) = env::var("GTK_THEME") {
        let lower = theme.to_ascii_lowercase();
        if lower.contains("dark") {
            return Some(true);
        }
        if lower.contains("light") {
            return Some(false);
        }
    }
    None
}

fn kdeglobals_path() -> Option<PathBuf> {
    if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg).join("kdeglobals"));
        }
    }
    env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".config").join("kdeglobals"))
}

fn detect_kde_dark() -> Option<bool> {
    let raw = fs::read_to_string(kdeglobals_path()?).ok()?;
    let mut section = String::new();
    let mut scheme_hint: Option<bool> = None;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        if let Some(sec) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            section = sec.trim().to_string();
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        if section == "Colors:Window" && key == "BackgroundNormal" {
            let nums: Vec<u32> = val
                .split(',')
                .filter_map(|n| n.trim().parse::<u32>().ok())
                .collect();
            if nums.len() >= 3 {
                let luma = nums[0] * 299 + nums[1] * 587 + nums[2] * 114;
                return Some(luma < 128_000);
            }
        }
        if section == "General" && key == "ColorScheme" {
            let lower = val.to_ascii_lowercase();
            if lower.contains("dark") {
                scheme_hint = Some(true);
            } else if lower.contains("light") || lower == "breeze" {
                scheme_hint = Some(false);
            }
        }
    }
    scheme_hint
}

fn detect_gnome_dark() -> Option<bool> {
    let out = Command::new("gsettings")
        .args(["get", "org.gnome.desktop.interface", "color-scheme"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let val = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
    if val.contains("prefer-dark") {
        Some(true)
    } else if val.contains("prefer-light") || val.contains("default") {
        Some(false)
    } else {
        None
    }
}