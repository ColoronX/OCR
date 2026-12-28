//! Fast Linux screen capture:
//! 1. Direct KDE KWin D-Bus (`org.kde.KWin.ScreenShot2.CaptureActiveScreen`) via pipe (~15ms,
//!    zero process spawn, zero disk I/O, native BGRA for Cairo).
//! 2. wlroots (`grim -t ppm -` over stdout).
//! 3. Uncompressed BMP via `spectacle` (skips PNG zlib encode/decode) with PNG/X11 fallbacks.

use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::os::fd::FromRawFd;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU8, Ordering};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use gtk4::gio;
use gtk4::gio::prelude::UnixFDListExtManual;
use gtk4::glib;
use gtk4::glib::prelude::*;
use image::{Rgb, RgbImage};

pub const MIN_ZOOM: f32 = 1.0;
pub const MAX_ZOOM: f32 = 4.0;

const FALLBACK_UNKNOWN: u8 = 0;
const FALLBACK_GRIM_PPM: u8 = 1;
const FALLBACK_SPECTACLE_BMP_MON: u8 = 2;
const FALLBACK_SPECTACLE_BMP_FULL: u8 = 3;
const FALLBACK_SPECTACLE_PNG_MON: u8 = 4;
const FALLBACK_SPECTACLE_PNG_FULL: u8 = 5;
const FALLBACK_MAIM_PNG: u8 = 6;
const FALLBACK_IMPORT_PNG: u8 = 7;

static CACHED_FALLBACK: AtomicU8 = AtomicU8::new(FALLBACK_UNKNOWN);

/// Selected rectangle in capture physical-pixel coordinates (`0..capture.width`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Frozen desktop snapshot stored in Cairo `Format::ARgb32` little-endian `[B, G, R, 255]` order.
pub struct ScreenCapture {
    pub width: i32,
    pub height: i32,
    pub bgra: Vec<u8>,
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

impl ScreenCapture {
    /// Capture the active screen silently using the fastest available compositor path.
    pub fn capture_active_screen() -> Result<Self, String> {
        // 1. Direct KDE KWin D-Bus (`org.kde.KWin.ScreenShot2`): ~15ms, zero process spawn.
        if let Ok(cap) = capture_via_kwin_dbus() {
            return Ok(cap);
        }

        let gnome_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some()
            && std::env::var("XDG_CURRENT_DESKTOP").is_ok_and(|d| d.contains("GNOME"));
        if gnome_wayland {
            return capture_via_portal();
        }

        // 2. Try cached CLI fallback directly so we never retry unsupported backends.
        let cached = CACHED_FALLBACK.load(Ordering::Relaxed);
        if cached != FALLBACK_UNKNOWN {
            if let Ok(cap) = run_fallback_backend(cached) {
                return Ok(cap);
            }
            CACHED_FALLBACK.store(FALLBACK_UNKNOWN, Ordering::Relaxed);
        }

        // 3. Probe fallbacks fastest-first: wlroots stdout PPM -> spectacle uncompressed BMP -> PNG.
        let mut last_err = String::from("no screenshot backend available");
        for backend in [
            FALLBACK_GRIM_PPM,
            FALLBACK_SPECTACLE_BMP_MON,
            FALLBACK_SPECTACLE_BMP_FULL,
            FALLBACK_SPECTACLE_PNG_MON,
            FALLBACK_SPECTACLE_PNG_FULL,
            FALLBACK_MAIM_PNG,
            FALLBACK_IMPORT_PNG,
        ] {
            match run_fallback_backend(backend) {
                Ok(cap) => {
                    CACHED_FALLBACK.store(backend, Ordering::Relaxed);
                    return Ok(cap);
                }
                Err(err) => {
                    last_err = err;
                }
            }
        }

        Err(format!(
            "screen capture failed ({last_err}). On KDE Plasma ensure `spectacle` is installed."
        ))
    }

    #[must_use]
    pub fn from_rgb(rgb: RgbImage) -> Self {
        let width = rgb.width() as i32;
        let height = rgb.height() as i32;
        let raw = rgb.as_raw();
        let px_count = (width as usize) * (height as usize);
        let mut bgra = vec![0u8; px_count * 4];

        for (src, dst) in raw.chunks_exact(3).zip(bgra.chunks_exact_mut(4)) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = 255;
        }
        Self {
            width,
            height,
            bgra,
        }
    }

    /// Crop `rect` in physical capture pixels directly into an `RgbImage` for `ocr-core`.
    #[must_use]
    pub fn crop_to_rgb(&self, rect: CropRect) -> Option<RgbImage> {
        let x0 = rect.x.clamp(0, self.width) as u32;
        let y0 = rect.y.clamp(0, self.height) as u32;
        let x1 = (rect.x + rect.width).clamp(0, self.width) as u32;
        let y1 = (rect.y + rect.height).clamp(0, self.height) as u32;
        let w = x1.saturating_sub(x0);
        let h = y1.saturating_sub(y0);
        if w == 0 || h == 0 {
            return None;
        }

        let stride = self.width as usize;
        let mut out = RgbImage::new(w, h);
        for dy in 0..h {
            let sy = (y0 as usize) + (dy as usize);
            let row_base = sy * stride;
            for dx in 0..w {
                let sx = (x0 as usize) + (dx as usize);
                let idx = (row_base + sx) * 4;
                out.put_pixel(
                    dx,
                    dy,
                    Rgb([self.bgra[idx + 2], self.bgra[idx + 1], self.bgra[idx]]),
                );
            }
        }
        Some(out)
    }
}

/// Cursor-anchored scroll-wheel zoom viewport mapping between GTK widget coordinates
/// (`0..widget_w`, `0..widget_h`) and capture physical pixels (`0..cap_w`, `0..cap_h`).
#[derive(Debug, Clone, Copy)]
pub struct ZoomViewport {
    pub cap_w: f32,
    pub cap_h: f32,
    pub zoom: f32,
    pub view_x: f32,
    pub view_y: f32,
}

impl ZoomViewport {
    #[must_use]
    pub fn new(cap_w: i32, cap_h: i32) -> Self {
        Self {
            cap_w: (cap_w.max(1)) as f32,
            cap_h: (cap_h.max(1)) as f32,
            zoom: MIN_ZOOM,
            view_x: 0.0,
            view_y: 0.0,
        }
    }

    #[must_use]
    pub fn is_zoomed(&self) -> bool {
        self.zoom > 1.01
    }

    #[must_use]
    pub fn widget_to_capture(&self, wx: f64, wy: f64, widget_w: f64, widget_h: f64) -> (f32, f32) {
        let nx = (wx / widget_w.max(1.0)).clamp(0.0, 1.0) as f32;
        let ny = (wy / widget_h.max(1.0)).clamp(0.0, 1.0) as f32;
        let vis_w = self.cap_w / self.zoom;
        let vis_h = self.cap_h / self.zoom;
        let cx = (self.view_x + nx * vis_w).clamp(0.0, self.cap_w);
        let cy = (self.view_y + ny * vis_h).clamp(0.0, self.cap_h);
        (cx, cy)
    }

    #[must_use]
    pub fn capture_to_widget(&self, cx: f32, cy: f32, widget_w: f64, widget_h: f64) -> (f64, f64) {
        let vis_w = self.cap_w / self.zoom;
        let vis_h = self.cap_h / self.zoom;
        let nx = f64::from((cx - self.view_x) / vis_w.max(1.0));
        let ny = f64::from((cy - self.view_y) / vis_h.max(1.0));
        (nx * widget_w, ny * widget_h)
    }

    /// Apply scroll delta (`dy < 0` = scroll up / zoom in) anchored under `(wx, wy)`.
    pub fn zoom_at(&mut self, wx: f64, wy: f64, widget_w: f64, widget_h: f64, dy: f64) -> bool {
        if dy.abs() < 1e-4 {
            return false;
        }
        let steps = (-dy) as f32;
        let factor = 1.25_f32.powf(steps);
        let mut next = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        if next < 1.05 {
            next = MIN_ZOOM;
        }
        if (next - self.zoom).abs() < 1e-4 {
            return false;
        }

        let (anchor_x, anchor_y) = self.widget_to_capture(wx, wy, widget_w, widget_h);
        self.zoom = next;

        let vis_w = self.cap_w / self.zoom;
        let vis_h = self.cap_h / self.zoom;
        let nx = (wx / widget_w.max(1.0)).clamp(0.0, 1.0) as f32;
        let ny = (wy / widget_h.max(1.0)).clamp(0.0, 1.0) as f32;
        let max_vx = (self.cap_w - vis_w).max(0.0);
        let max_vy = (self.cap_h - vis_h).max(0.0);

        self.view_x = (anchor_x - nx * vis_w).clamp(0.0, max_vx);
        self.view_y = (anchor_y - ny * vis_h).clamp(0.0, max_vy);
        true
    }

    pub fn reset(&mut self) -> bool {
        if !self.is_zoomed() {
            return false;
        }
        self.zoom = MIN_ZOOM;
        self.view_x = 0.0;
        self.view_y = 0.0;
        true
    }
}

/// Capture directly from KWin's `org.kde.KWin.ScreenShot2` D-Bus interface over an OS pipe.
fn capture_via_kwin_dbus() -> Result<ScreenCapture, String> {
    let conn = gio::bus_get_sync(gio::BusType::Session, gio::Cancellable::NONE)
        .map_err(|e| format!("session bus unavailable: {e}"))?;

    let (mut read_file, write_file) = create_unix_pipe()?;
    let fd_list = gio::UnixFDList::new();
    let fd_idx = fd_list
        .append(write_file)
        .map_err(|e| format!("UnixFDList::append failed: {e}"))?;

    let reader = thread::spawn(move || {
        let mut buf = Vec::with_capacity(16 * 1024 * 1024);
        let _ = read_file.read_to_end(&mut buf);
        buf
    });

    let mut opts: HashMap<&str, glib::Variant> = HashMap::with_capacity(2);
    opts.insert("include-cursor", false.to_variant());
    opts.insert("native-resolution", true.to_variant());
    let params = (opts, glib::variant::Handle(fd_idx)).to_variant();

    let call_res = conn.call_with_unix_fd_list_sync(
        Some("org.kde.KWin.ScreenShot2"),
        "/org/kde/KWin/ScreenShot2",
        "org.kde.KWin.ScreenShot2",
        "CaptureActiveScreen",
        Some(&params),
        None,
        gio::DBusCallFlags::NONE,
        1500,
        Some(&fd_list),
        gio::Cancellable::NONE,
    );
    // Drop our write-end duplicate immediately so the reader hits EOF as soon as KWin finishes.
    drop(fd_list);

    let (reply, _) = match call_res {
        Ok(r) => r,
        Err(e) => {
            let _ = reader.join();
            return Err(format!("KWin ScreenShot2: {e}"));
        }
    };

    let dict_var = reply.child_value(0);
    let dict = glib::VariantDict::new(Some(&dict_var));
    let width = dict_u32(&dict, "width").ok_or_else(|| "KWin reply missing width".to_string())?;
    let height = dict_u32(&dict, "height").ok_or_else(|| "KWin reply missing height".to_string())?;
    let stride = dict_u32(&dict, "stride").ok_or_else(|| "KWin reply missing stride".to_string())?;
    let format = dict_u32(&dict, "format").ok_or_else(|| "KWin reply missing format".to_string())?;

    let raw = reader
        .join()
        .map_err(|_| "KWin pipe reader panicked".to_string())?;
    kwin_raw_to_capture(raw, width, height, stride, format)
}

fn create_unix_pipe() -> Result<(File, File), String> {
    unsafe extern "C" {
        fn pipe(fds: *mut i32) -> i32;
    }
    let mut fds = [0i32; 2];
    if unsafe { pipe(fds.as_mut_ptr()) } != 0 {
        return Err("pipe() failed".to_string());
    }
    let read_file = unsafe { File::from_raw_fd(fds[0]) };
    let write_file = unsafe { File::from_raw_fd(fds[1]) };
    Ok((read_file, write_file))
}

fn dict_u32(dict: &glib::VariantDict, key: &str) -> Option<u32> {
    let val = dict.lookup_value(key, None)?;
    val.get::<u32>()
        .or_else(|| val.get::<i32>().and_then(|v| u32::try_from(v).ok()))
        .or_else(|| val.get::<u64>().and_then(|v| u32::try_from(v).ok()))
}

fn kwin_raw_to_capture(
    mut raw: Vec<u8>,
    width: u32,
    height: u32,
    stride: u32,
    qimage_format: u32,
) -> Result<ScreenCapture, String> {
    let w = width as usize;
    let h = height as usize;
    let st = stride as usize;
    if w == 0 || h == 0 || st == 0 || raw.len() < st.saturating_mul(h) {
        return Err("KWin raw frame truncated".to_string());
    }

    let mut bgra = match qimage_format {
        // QImage::Format_RGB32 (4), Format_ARGB32 (5), Format_ARGB32_Premultiplied (6)
        // On little-endian x86_64/aarch64, memory order is [B, G, R, A] — already Cairo ARgb32.
        4 | 5 | 6 => {
            if st == w * 4 {
                raw.truncate(w * h * 4);
                for px in raw.chunks_exact_mut(4) {
                    px[3] = 255;
                }
                raw
            } else {
                let mut out = vec![0u8; w * h * 4];
                for y in 0..h {
                    let srow = &raw[y * st..y * st + w * 4];
                    let drow = &mut out[y * w * 4..(y + 1) * w * 4];
                    drow.copy_from_slice(srow);
                    for px in drow.chunks_exact_mut(4) {
                        px[3] = 255;
                    }
                }
                out
            }
        }
        // QImage::Format_RGBX8888 (16), Format_RGBA8888 (17), Format_RGBA8888_Premultiplied (18)
        16 | 17 | 18 => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                let srow = &raw[y * st..y * st + w * 4];
                let drow = &mut out[y * w * 4..(y + 1) * w * 4];
                for (src, dst) in srow.chunks_exact(4).zip(drow.chunks_exact_mut(4)) {
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                    dst[3] = 255;
                }
            }
            out
        }
        // QImage::Format_RGB888 (13)
        13 => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                let srow = &raw[y * st..y * st + w * 3];
                let drow = &mut out[y * w * 4..(y + 1) * w * 4];
                for (src, dst) in srow.chunks_exact(3).zip(drow.chunks_exact_mut(4)) {
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                    dst[3] = 255;
                }
            }
            out
        }
        // QImage::Format_BGR888 (29)
        29 => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                let srow = &raw[y * st..y * st + w * 3];
                let drow = &mut out[y * w * 4..(y + 1) * w * 4];
                for (src, dst) in srow.chunks_exact(3).zip(drow.chunks_exact_mut(4)) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    dst[3] = 255;
                }
            }
            out
        }
        other => return Err(format!("unsupported KWin QImage format {other}")),
    };

    if bgra.len() != w * h * 4 {
        bgra.resize(w * h * 4, 255);
    }
    Ok(ScreenCapture {
        width: width as i32,
        height: height as i32,
        bgra,
    })
}

fn run_fallback_backend(backend: u8) -> Result<ScreenCapture, String> {
    match backend {
        FALLBACK_GRIM_PPM => {
            let out = Command::new("grim")
                .args(["-t", "ppm", "-"])
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .output()
                .map_err(|e| format!("grim: {e}"))?;
            if !out.status.success() {
                return Err(format!("grim exited with {}", out.status));
            }
            parse_ppm_p6_to_capture(&out.stdout)
                .ok_or_else(|| "grim PPM output unreadable".to_string())
        }
        FALLBACK_SPECTACLE_BMP_MON => capture_spectacle_bmp(&["-b", "-n", "-m", "-o"]),
        FALLBACK_SPECTACLE_BMP_FULL => capture_spectacle_bmp(&["-b", "-n", "-f", "-o"]),
        FALLBACK_SPECTACLE_PNG_MON => capture_png_cmd("spectacle", &["-b", "-n", "-m", "-o"]),
        FALLBACK_SPECTACLE_PNG_FULL => capture_png_cmd("spectacle", &["-b", "-n", "-f", "-o"]),
        FALLBACK_MAIM_PNG => capture_png_cmd("maim", &[]),
        FALLBACK_IMPORT_PNG => capture_png_cmd("import", &["-window", "root"]),
        _ => Err("unknown screenshot backend".to_string()),
    }
}

fn capture_spectacle_bmp(args: &[&str]) -> Result<ScreenCapture, String> {
    let tmp = unique_private_temp("bmp");
    let _guard = TempFileGuard(tmp.clone());
    let status = Command::new("spectacle")
        .args(args)
        .arg(&tmp)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| format!("spectacle: {e}"))?;
    if !status.success() || !tmp.is_file() {
        return Err(format!("spectacle BMP exited with {status}"));
    }
    let bytes = fs::read(&tmp).map_err(|e| format!("read BMP failed: {e}"))?;
    parse_bmp_to_capture(&bytes).ok_or_else(|| "spectacle BMP unreadable".to_string())
}

fn capture_png_cmd(bin: &str, args: &[&str]) -> Result<ScreenCapture, String> {
    let tmp = unique_private_temp("png");
    let _guard = TempFileGuard(tmp.clone());
    let status = Command::new(bin)
        .args(args)
        .arg(&tmp)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| format!("{bin}: {e}"))?;
    if !status.success() || !tmp.is_file() {
        return Err(format!("{bin} exited with {status}"));
    }
    let rgb = image::open(&tmp)
        .map_err(|e| format!("failed to decode captured PNG: {e}"))?
        .to_rgb8();
    Ok(ScreenCapture::from_rgb(rgb))
}

fn unique_private_temp(ext: &str) -> PathBuf {
    let dir = env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir);
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    dir.join(format!("ocr-cap-{pid}-{nanos}.{ext}"))
}

/// Decode uncompressed 24-bit or 32-bit BMP directly into top-down Cairo BGRA (`< 3ms`).
fn parse_bmp_to_capture(bytes: &[u8]) -> Option<ScreenCapture> {
    if bytes.len() < 54 || &bytes[0..2] != b"BM" {
        return None;
    }
    let data_off = u32::from_le_bytes(bytes[10..14].try_into().ok()?) as usize;
    let dib_size = u32::from_le_bytes(bytes[14..18].try_into().ok()?);
    if dib_size < 40 {
        return None;
    }
    let width = i32::from_le_bytes(bytes[18..22].try_into().ok()?);
    let raw_height = i32::from_le_bytes(bytes[22..26].try_into().ok()?);
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().ok()?);
    let compression = u32::from_le_bytes(bytes[30..34].try_into().ok()?);

    if width <= 0 || raw_height == 0 || !matches!(bpp, 24 | 32) {
        return None;
    }
    // Accept BI_RGB (0) for 24/32-bit and BI_BITFIELDS (3) for standard 32-bit BGRA.
    if compression != 0 && !(compression == 3 && bpp == 32) {
        return None;
    }

    let w = width as usize;
    let h = raw_height.unsigned_abs() as usize;
    let top_down = raw_height < 0;
    let bytes_per_px = (bpp / 8) as usize;
    let src_stride = (w * bytes_per_px).div_ceil(4) * 4;
    let pixels = bytes.get(data_off..data_off.checked_add(src_stride.checked_mul(h)?)?)?;

    let mut bgra = vec![0u8; w * h * 4];
    for y in 0..h {
        let sy = if top_down { y } else { h - 1 - y };
        let srow = &pixels[sy * src_stride..sy * src_stride + w * bytes_per_px];
        let drow = &mut bgra[y * w * 4..(y + 1) * w * 4];
        if bytes_per_px == 4 {
            drow.copy_from_slice(srow);
            for px in drow.chunks_exact_mut(4) {
                px[3] = 255;
            }
        } else {
            for (src, dst) in srow.chunks_exact(3).zip(drow.chunks_exact_mut(4)) {
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = 255;
            }
        }
    }

    Some(ScreenCapture {
        width,
        height: h as i32,
        bgra,
    })
}

/// Decode uncompressed binary P6 PPM (`maxval == 255`) directly into Cairo BGRA.
fn parse_ppm_p6_to_capture(bytes: &[u8]) -> Option<ScreenCapture> {
    if bytes.len() < 11 || !bytes.starts_with(b"P6") {
        return None;
    }
    let mut pos = 2usize;
    let mut header_nums = [0u32; 3];
    for slot in &mut header_nums {
        loop {
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < bytes.len() && bytes[pos] == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
            } else {
                break;
            }
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if start == pos {
            return None;
        }
        let token = std::str::from_utf8(&bytes[start..pos]).ok()?;
        *slot = token.parse::<u32>().ok()?;
    }

    let [w, h, maxval] = header_nums;
    if w == 0 || h == 0 || maxval != 255 {
        return None;
    }
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return None;
    }
    pos += 1;
    let px_count = (w as usize).checked_mul(h as usize)?;
    let pixel_slice = bytes.get(pos..pos.checked_add(px_count.checked_mul(3)?)?)?;

    let mut bgra = vec![0u8; px_count * 4];
    for (src, dst) in pixel_slice.chunks_exact(3).zip(bgra.chunks_exact_mut(4)) {
        dst[0] = src[2];
        dst[1] = src[1];
        dst[2] = src[0];
        dst[3] = 255;
    }
    Some(ScreenCapture {
        width: w as i32,
        height: h as i32,
        bgra,
    })
}
/// `org.freedesktop.portal.Screenshot`: the request answers later with a `Response` signal.
fn capture_via_portal() -> Result<ScreenCapture, String> {
    use gtk4::{gio, glib};
    use gtk4::prelude::{FileExt, ToVariant};
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::time::{Duration, Instant};

    const DEST: &str = "org.freedesktop.portal.Desktop";
    let context = glib::MainContext::new();
    let uri = context
        .with_thread_default(|| -> Result<String, String> {
            let fail = |e: glib::Error| format!("screenshot portal: {e}");
            let conn = gio::bus_get_sync(gio::BusType::Session, gio::Cancellable::NONE)
                .map_err(fail)?;
            let sender = conn
                .unique_name()
                .ok_or("screenshot portal: no bus name")?
                .trim_start_matches(':')
                .replace('.', "_");
            let nanos = std::time::UNIX_EPOCH
                .elapsed()
                .map_or(0, |d| d.subsec_nanos());
            let token = format!("ocr{}_{nanos}", std::process::id());
            let path = format!("/org/freedesktop/portal/desktop/request/{sender}/{token}");

            // Subscribe before calling, so a fast reply cannot be missed.
            let reply: Rc<RefCell<Option<(u32, Option<String>)>>> = Rc::default();
            let slot = Rc::clone(&reply);
            #[allow(deprecated)]
            let subscription = conn.signal_subscribe(
                Some(DEST),
                Some("org.freedesktop.portal.Request"),
                Some("Response"),
                Some(&path),
                None,
                gio::DBusSignalFlags::NONE,
                move |_, _, _, _, _, params| {
                    let code = params.child_value(0).get::<u32>().unwrap_or(2);
                    let uri = glib::VariantDict::new(Some(&params.child_value(1)))
                        .lookup::<String>("uri")
                        .ok()
                        .flatten();
                    *slot.borrow_mut() = Some((code, uri));
                },
            );

            let options = glib::VariantDict::new(None);
            options.insert("handle_token", token.as_str());
            options.insert("interactive", false);
            let args = glib::Variant::tuple_from_iter(["".to_variant(), options.end()]);
            conn.call_sync(
                Some(DEST),
                "/org/freedesktop/portal/desktop",
                "org.freedesktop.portal.Screenshot",
                "Screenshot",
                Some(&args),
                None,
                gio::DBusCallFlags::NONE,
                5_000,
                gio::Cancellable::NONE,
            )
            .map_err(fail)?;

            // Long enough for the user to answer a first-time permission dialog.
            let deadline = Instant::now() + Duration::from_secs(30);
            while reply.borrow().is_none() && Instant::now() < deadline {
                if !context.iteration(false) {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            #[allow(deprecated)]
            conn.signal_unsubscribe(subscription);

            match reply.take() {
                Some((0, Some(uri))) => Ok(uri),
                Some(_) => Err("screenshot portal: request denied or cancelled".to_string()),
                None => Err("screenshot portal: no answer".to_string()),
            }
        })
        .map_err(|e| format!("screenshot portal: {e}"))??;

    let file = gio::File::for_uri(&uri)
        .path()
        .ok_or("screenshot portal: not a local file")?;
    let image = image::open(&file).map_err(|e| format!("screenshot portal: {e}"));
    // The portal saves a new file for every request; do not let them pile up.
    let _ = std::fs::remove_file(&file);
    Ok(ScreenCapture::from_rgb(image?.to_rgb8()))
}
