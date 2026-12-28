//! Native KDE Plasma `StatusNotifierItem` system tray (`ksni`) and XDG autostart management
//! (`~/.config/autostart/ocr.desktop`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use ksni::blocking::TrayMethods;

/// Actions dispatched from the KDE system tray back into the GTK4 daemon loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayCommand {
    Grab,
    OpenEditor,
    OpenShortcuts,
    OpenSettings,
    ToggleAutostart,
    Exit,
}

type CmdCallback = Arc<dyn Fn(TrayCommand) + Send + Sync>;

struct OcrTray {
    on_cmd: CmdCallback,
}

impl ksni::Tray for OcrTray {
    fn id(&self) -> String {
        "ocr-linux".to_string()
    }

    fn title(&self) -> String {
        "OCR".to_string()
    }

    fn tool_tip(&self) -> ksni::ToolTip {
        ksni::ToolTip {
            title: "OCR".to_string(),
            description: "Click to grab screen text".to_string(),
            ..Default::default()
        }
    }

    fn icon_pixmap(&self) -> Vec<ksni::Icon> {
        vec![
            build_tray_icon_pixmap(16),
            build_tray_icon_pixmap(22),
            build_tray_icon_pixmap(32),
            build_tray_icon_pixmap(48),
        ]
    }

    fn activate(&mut self, _x: i32, _y: i32) {
        (self.on_cmd)(TrayCommand::Grab);
    }

    fn menu(&self) -> Vec<ksni::MenuItem<Self>> {
        use ksni::menu::{CheckmarkItem, StandardItem};
        vec![
            StandardItem {
                label: "Grab Text".to_string(),
                activate: Box::new(|this: &mut Self| (this.on_cmd)(TrayCommand::Grab)),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: "Text Window".to_string(),
                activate: Box::new(|this: &mut Self| (this.on_cmd)(TrayCommand::OpenEditor)),
                ..Default::default()
            }
            .into(),
            ksni::MenuItem::Separator,
            StandardItem {
                label: "Shortcuts...".to_string(),
                activate: Box::new(|this: &mut Self| (this.on_cmd)(TrayCommand::OpenShortcuts)),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: "Settings...".to_string(),
                activate: Box::new(|this: &mut Self| (this.on_cmd)(TrayCommand::OpenSettings)),
                ..Default::default()
            }
            .into(),
            CheckmarkItem {
                label: "Run at Login".to_string(),
                checked: is_autostart_enabled(),
                activate: Box::new(|this: &mut Self| (this.on_cmd)(TrayCommand::ToggleAutostart)),
                ..Default::default()
            }
            .into(),
            ksni::MenuItem::Separator,
            StandardItem {
                label: "Exit".to_string(),
                activate: Box::new(|this: &mut Self| (this.on_cmd)(TrayCommand::Exit)),
                ..Default::default()
            }
            .into(),
        ]
    }
}

/// Owns the running `ksni` KDE tray service handle.
pub struct TrayGuard {
    handle: ksni::blocking::Handle<OcrTray>,
}

impl TrayGuard {
    pub fn spawn(on_cmd: CmdCallback) -> Result<Self, String> {
        let tray = OcrTray { on_cmd };
        let handle = tray
            .spawn()
            .map_err(|e| format!("failed to register KDE tray icon: {e}"))?;
        Ok(Self { handle })
    }

    pub fn refresh(&self) {
        self.handle.update(|_| {});
    }
}

impl Drop for TrayGuard {
    fn drop(&mut self) {
        self.handle.shutdown();
    }
}

#[must_use]
pub fn autostart_desktop_path() -> PathBuf {
    if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("autostart").join("ocr.desktop");
        }
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home)
            .join(".config")
            .join("autostart")
            .join("ocr.desktop");
    }
    PathBuf::from("ocr.desktop")
}

#[must_use]
pub fn is_autostart_enabled() -> bool {
    autostart_desktop_path().is_file()
}

pub fn set_autostart_enabled(enable: bool) -> Result<(), String> {
    let path = autostart_desktop_path();
    if !enable {
        if path.exists() {
            fs::remove_file(&path)
                .map_err(|e| format!("failed to remove {}: {e}", path.display()))?;
        }
        return Ok(());
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let exe = env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let desktop = format!(
        "[Desktop Entry]\n\
         Type=Application\n\
         Name=OCR\n\
         Comment=Offline screen OCR background daemon\n\
         Exec=\"{}\"\n\
         Icon=org.openocr.linux\n\
         StartupWMClass=org.openocr.linux\n\
         Terminal=false\n\
         X-KDE-autostart-phase=2\n",
        exe.display()
    );
    fs::write(&path, desktop).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn data_home_dir() -> PathBuf {
    if let Ok(xdg) = env::var("XDG_DATA_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg);
        }
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home).join(".local").join("share");
    }
    PathBuf::from(".local/share")
}

/// Ensure `~/.local/share/icons/.../org.openocr.linux.svg` and
/// `~/.local/share/applications/org.openocr.linux.desktop` (with `[Desktop Action Grab]`)
/// exist so Wayland/KDE/GNOME taskbars show the app icon and KDE Shortcuts lists `Grab Text`.
pub fn ensure_desktop_integration() {
    let Ok(exe) = env::current_exe() else {
        return;
    };
    let data_home = data_home_dir();
    let icon_dir = data_home.join("icons/hicolor/scalable/apps");
    let icon_png_dir = data_home.join("icons/hicolor/48x48/apps");
    let apps_dir = data_home.join("applications");
    let _ = fs::create_dir_all(&icon_dir);
    let _ = fs::create_dir_all(&icon_png_dir);
    let _ = fs::create_dir_all(&apps_dir);

    let svg = concat!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 64 64\">\n",
        "  <rect x=\"4\" y=\"4\" width=\"56\" height=\"56\" rx=\"14\" fill=\"#18181b\" stroke=\"#4a4a55\" stroke-width=\"2.5\"/>\n",
        "  <path d=\"M18 25V18h7M39 18h7v7M46 39v7h-7M25 46h-7v-7\" fill=\"none\" stroke=\"#f4f4f6\" stroke-width=\"4\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\n",
        "  <rect x=\"25\" y=\"25\" width=\"14\" height=\"14\" rx=\"3\" fill=\"#ccccdd\"/>\n",
        "</svg>\n",
    );
    let exe_str = exe.display();
    let desktop = format!(
        "[Desktop Entry]\n\
         Type=Application\n\
         Version=1.0\n\
         Name=OCR\n\
         Comment=Offline screen OCR\n\
         Exec=\"{exe_str}\"\n\
         TryExec={exe_str}\n\
         Icon=org.openocr.linux\n\
         Terminal=false\n\
         Categories=Utility;\n\
         StartupNotify=false\n\
         StartupWMClass=org.openocr.linux\n\
         X-KDE-DBUS-Restricted-Interfaces=org.kde.KWin.ScreenShot2\n\
         Actions=Grab;Editor;Settings;\n\n\
         [Desktop Action Grab]\n\
         Name=Grab Text\n\
         Exec=\"{exe_str}\" --grab\n\n\
         [Desktop Action Editor]\n\
         Name=Text Window\n\
         Exec=\"{exe_str}\" --editor\n\n\
         [Desktop Action Settings]\n\
         Name=Settings\n\
         Exec=\"{exe_str}\" --settings\n"
    );

    let svg_main = icon_dir.join("org.openocr.linux.svg");
    let png_main = icon_png_dir.join("org.openocr.linux.png");
    let desktop_path = apps_dir.join("org.openocr.linux.desktop");

    let already_current = svg_main.is_file()
        && png_main.is_file()
        && fs::read_to_string(&desktop_path)
            .map(|cur| cur == desktop)
            .unwrap_or(false);
    if already_current {
        return;
    }

    let _ = fs::write(&svg_main, svg);
    let _ = fs::write(icon_dir.join("ocr.svg"), svg);
    save_tray_png(&png_main, 48);
    save_tray_png(&icon_png_dir.join("ocr.png"), 48);
    let _ = fs::write(&desktop_path, desktop);

    refresh_desktop_caches(&data_home.join("icons/hicolor"), &apps_dir);
}

fn save_tray_png(path: &Path, sz: i32) {
    let icon = build_tray_icon_pixmap(sz);
    let mut rgba = Vec::with_capacity(icon.data.len());
    for argb in icon.data.chunks_exact(4) {
        rgba.extend_from_slice(&[argb[1], argb[2], argb[3], argb[0]]);
    }
    if let Some(img) = image::RgbaImage::from_raw(sz as u32, sz as u32, rgba) {
        let _ = img.save(path);
    }
}

fn refresh_desktop_caches(hicolor_dir: &Path, apps_dir: &Path) {
    let _ = Command::new("gtk-update-icon-cache")
        .args(["-f", "-t"])
        .arg(hicolor_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let _ = Command::new("update-desktop-database")
        .arg(apps_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    for sycoca in ["kbuildsycoca6", "kbuildsycoca5"] {
        if Command::new(sycoca)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok()
        {
            break;
        }
    }
}

/// Refresh `.desktop` integration (so `OCR -> Grab Text` appears in KDE Shortcuts) and open the
/// system shortcut configuration window directly.
pub fn open_system_shortcuts() {
    std::thread::spawn(|| {
        ensure_desktop_integration();
        let candidates: &[(&str, &[&str])] = &[
            ("kcmshell6", &["kcm_keys"]),
            ("kcmshell5", &["kcm_keys"]),
            ("systemsettings", &["kcm_keys"]),
            ("systemsettings5", &["kcm_keys"]),
            ("gnome-control-center", &["keyboard"]),
        ];
        for &(bin, args) in candidates {
            if Command::new(bin)
                .args(args)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .is_ok()
            {
                return;
            }
        }
    });
}

/// 4x supersampled ARGB32 network-byte-order (`[A, R, G, B]`) rounded viewfinder icon for SNI.
fn build_tray_icon_pixmap(sz: i32) -> ksni::Icon {
    let mut data = vec![0u8; (sz * sz * 4) as usize];
    let fsz = sz as f32;
    let half = fsz * 0.5;
    let outer_hw = half - fsz * 0.06;
    let rad = fsz * 0.22;

    for y in 0..sz {
        for x in 0..sz {
            let mut cov_bg = 0.0_f32;
            let mut cov_border = 0.0_f32;
            let mut cov_glyph = 0.0_f32;

            for sy in 0..4 {
                let py = y as f32 + (sy as f32 + 0.5) * 0.25;
                let dy = (py - half).abs();
                for sx in 0..4 {
                    let px = x as f32 + (sx as f32 + 0.5) * 0.25;
                    let dx = (px - half).abs();

                    let qx = dx - (outer_hw - rad);
                    let qy = dy - (outer_hw - rad);
                    let dist = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - rad;
                    if dist <= 0.0 {
                        cov_bg += 1.0;
                        if dist >= -(fsz * 0.055).max(0.8) {
                            cov_border += 1.0;
                        }
                    }

                    // Normalized coordinates [0..1] for viewfinder brackets + inner square.
                    let nx = px / fsz;
                    let ny = py / fsz;
                    let ax = (nx - 0.5).abs();
                    let ay = (ny - 0.5).abs();
                    let in_corner_box = ax >= 0.20 && ax <= 0.30 && ay >= 0.20 && ay <= 0.30;
                    let on_bracket = (ax >= 0.21 && ax <= 0.29 && ay >= 0.09 && ay <= 0.30)
                        || (ay >= 0.21 && ay <= 0.29 && ax >= 0.09 && ax <= 0.30);
                    let in_center = ax <= 0.11 && ay <= 0.11;
                    if (on_bracket && !in_corner_box && (ax >= 0.12 || ay >= 0.12)) || in_center {
                        cov_glyph += 1.0;
                    }
                }
            }

            let bg_a = (cov_bg / 16.0).clamp(0.0, 1.0);
            let bd_a = (cov_border / 16.0).clamp(0.0, 1.0);
            let gl_a = (cov_glyph / 16.0).clamp(0.0, 1.0);

            // Surface #18181b, rim #52525b, viewfinder #f4f4f6.
            let mut r = 24.0 * (1.0 - bd_a) + 82.0 * bd_a;
            let mut g = 24.0 * (1.0 - bd_a) + 82.0 * bd_a;
            let mut b = 27.0 * (1.0 - bd_a) + 91.0 * bd_a;
            r = r * (1.0 - gl_a) + 244.0 * gl_a;
            g = g * (1.0 - gl_a) + 244.0 * gl_a;
            b = b * (1.0 - gl_a) + 246.0 * gl_a;

            let a = (bg_a.max(gl_a) * 255.0).round().clamp(0.0, 255.0) as u8;
            let off = ((y * sz + x) * 4) as usize;
            data[off] = a;
            data[off + 1] = r.round().clamp(0.0, 255.0) as u8;
            data[off + 2] = g.round().clamp(0.0, 255.0) as u8;
            data[off + 3] = b.round().clamp(0.0, 255.0) as u8;
        }
    }
    ksni::Icon {
        width: sz,
        height: sz,
        data,
    }
}