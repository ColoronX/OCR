//! Quiet, stationary bottom-right anti-aliased `#FF5932` activity pill (`UpdateLayeredWindow`):
//! - Never chases the cursor (`0` `SetWindowPos` polling, zero cursor lag).
//! - Pre-renders 8 supersampled ARGB frames once; delayed 150ms so fast grabs show no flicker.
//! - Dismisses immediately on completion so `toast.rs` takes over cleanly.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{copy_nonoverlapping, null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Once};
use std::thread;

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION,
    CreateCompatibleDC, CreateDIBSection, CreateFontW, DIB_RGB_COLORS, DT_LEFT, DT_NOPREFIX,
    DT_SINGLELINE, DT_VCENTER, DeleteDC, DeleteObject, DrawTextW, HBITMAP, HDC, HGDIOBJ,
    SelectObject, SetBkMode, SetTextColor, TRANSPARENT,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::HiDpi::GetDpiForWindow;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CS_HREDRAW, CS_VREDRAW, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
    GWLP_USERDATA, GetMessageW, GetSystemMetrics, GetWindowLongPtrW, KillTimer, MSG, PostMessageW,
    RegisterClassExW, SM_CXSCREEN, SM_CYSCREEN, SPI_GETWORKAREA, SW_SHOWNOACTIVATE, SetTimer,
    SetWindowLongPtrW, ShowWindow, SystemParametersInfoW, TranslateMessage, ULW_ALPHA,
    UpdateLayeredWindow, WM_DESTROY, WM_TIMER, WM_USER, WNDCLASSEXW, WS_EX_LAYERED,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};

use crate::settings::AppSettings;

const TIMER_SHOW_DELAY: usize = 1;
const TIMER_ANIM: usize = 2;
const SHOW_DELAY_MS: u32 = 150;
const ANIM_FRAME_MS: u32 = 120;
const FRAMES: usize = 8;

const WM_USER_DISMISS: u32 = WM_USER + 1;

static REGISTER_INDICATOR_CLASS: Once = Once::new();

struct SharedSignal {
    dismissed: AtomicBool,
    hwnd: AtomicIsize,
}

impl SharedSignal {
    fn dismiss(&self) {
        self.dismissed.store(true, Ordering::Release);
        let raw = self.hwnd.load(Ordering::Acquire);
        if raw != 0 {
            unsafe {
                PostMessageW(raw as HWND, WM_USER_DISMISS, 0, 0);
            }
        }
    }
}

/// Handle controlling the lightweight stationary bottom-right reading pill.
pub struct LoadingIndicator {
    signal: Arc<SharedSignal>,
}

impl LoadingIndicator {
    /// Start the delayed, zero-lag activity indicator in the bottom-right corner.
    #[must_use]
    pub fn start() -> Self {
        let signal = Arc::new(SharedSignal {
            dismissed: AtomicBool::new(false),
            hwnd: AtomicIsize::new(0),
        });
        let worker_signal = Arc::clone(&signal);
        let _ = thread::Builder::new()
            .name("ocr-indicator".to_string())
            .spawn(move || {
                run_indicator_window(worker_signal);
            });
        Self { signal }
    }

    /// Dismiss immediately when OCR text is copied.
    pub fn finish_copied(self) {
        self.signal.dismiss();
    }

    /// Dismiss immediately when no text was detected.
    pub fn finish_empty(self) {
        self.signal.dismiss();
    }

    /// Dismiss immediately on error.
    pub fn finish_error(self) {
        self.signal.dismiss();
    }
}

impl Drop for LoadingIndicator {
    fn drop(&mut self) {
        self.signal.dismiss();
    }
}

struct FrameBitmap {
    hbmp: HBITMAP,
}

impl Drop for FrameBitmap {
    fn drop(&mut self) {
        if !self.hbmp.is_null() {
            unsafe {
                DeleteObject(self.hbmp);
            }
        }
    }
}

struct IndicatorState {
    signal: Arc<SharedSignal>,
    mem_dc: HDC,
    frames: Vec<FrameBitmap>,
    pt_dst: POINT,
    size: SIZE,
    frame_idx: usize,
    shown: bool,
    finished: bool,
}

impl Drop for IndicatorState {
    fn drop(&mut self) {
        self.signal.hwnd.store(0, Ordering::Release);
        self.frames.clear();
        if !self.mem_dc.is_null() {
            unsafe {
                DeleteDC(self.mem_dc);
            }
        }
    }
}

fn run_indicator_window(signal: Arc<SharedSignal>) {
    if signal.dismissed.load(Ordering::Acquire) {
        return;
    }

    let class_name = to_wide("OcrLayeredIndicatorClass");

    unsafe {
        let hinstance = GetModuleHandleW(null());
        REGISTER_INDICATOR_CLASS.call_once(|| {
            let wc = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(indicator_wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinstance,
                hIcon: null_mut(),
                hCursor: null_mut(),
                hbrBackground: null_mut(),
                lpszMenuName: null(),
                lpszClassName: class_name.as_ptr(),
                hIconSm: null_mut(),
            };
            RegisterClassExW(&wc);
        });

        let mut work = RECT {
            left: 0,
            top: 0,
            right: GetSystemMetrics(SM_CXSCREEN),
            bottom: GetSystemMetrics(SM_CYSCREEN),
        };
        SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut work as *mut RECT).cast(), 0);

        let title = to_wide("OCR");
        let hwnd = CreateWindowExW(
            WS_EX_TOPMOST
                | WS_EX_TOOLWINDOW
                | WS_EX_NOACTIVATE
                | WS_EX_TRANSPARENT
                | WS_EX_LAYERED,
            class_name.as_ptr(),
            title.as_ptr(),
            WS_POPUP,
            0,
            0,
            116,
            34,
            null_mut(),
            null_mut(),
            hinstance,
            null(),
        );
        if hwnd.is_null() {
            return;
        }

        let dpi = GetDpiForWindow(hwnd);
        let s = if dpi == 0 {
            1.0
        } else {
            (dpi as f32 / 96.0).clamp(1.0, 3.0)
        };
        let px = |v: i32| (v as f32 * s).round() as i32;

        let width = px(116).max(60);
        let height = px(34).max(20);
        let dst_x = (work.right - width - px(16)).max(work.left);
        let dst_y = (work.bottom - height - px(16)).max(work.top);

        let mem_dc = CreateCompatibleDC(null_mut());
        if mem_dc.is_null() {
            DestroyWindow(hwnd);
            return;
        }

        let accent_bgr =
            AppSettings::load_or_default(&AppSettings::default_config_path()).accent_color;
        let frames = build_pill_frames(mem_dc, width, height, s, accent_bgr);
        if frames.is_empty() {
            DeleteDC(mem_dc);
            DestroyWindow(hwnd);
            return;
        }

        let mut state = Box::new(IndicatorState {
            signal: Arc::clone(&signal),
            mem_dc,
            frames,
            pt_dst: POINT { x: dst_x, y: dst_y },
            size: SIZE {
                cx: width,
                cy: height,
            },
            frame_idx: 0,
            shown: false,
            finished: false,
        });
        let state_ptr: *mut IndicatorState = &mut *state;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr as isize);
        signal.hwnd.store(hwnd as isize, Ordering::Release);

        if signal.dismissed.load(Ordering::Acquire) {
            DestroyWindow(hwnd);
            return;
        }

        SetTimer(hwnd, TIMER_SHOW_DELAY, SHOW_DELAY_MS, None);

        let mut msg: MSG = std::mem::zeroed();
        while !state.finished && GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

unsafe extern "system" fn indicator_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let state_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut IndicatorState };
    if state_ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let state = unsafe { &mut *state_ptr };

    match msg {
        WM_USER_DISMISS => unsafe {
            KillTimer(hwnd, TIMER_SHOW_DELAY);
            KillTimer(hwnd, TIMER_ANIM);
            DestroyWindow(hwnd);
            0
        },
        WM_TIMER => unsafe {
            if state.signal.dismissed.load(Ordering::Acquire) {
                KillTimer(hwnd, TIMER_SHOW_DELAY);
                KillTimer(hwnd, TIMER_ANIM);
                DestroyWindow(hwnd);
                return 0;
            }
            if wparam == TIMER_SHOW_DELAY {
                KillTimer(hwnd, TIMER_SHOW_DELAY);
                state.shown = true;
                push_layered_frame(hwnd, state);
                ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                SetTimer(hwnd, TIMER_ANIM, ANIM_FRAME_MS, None);
            } else if wparam == TIMER_ANIM {
                state.frame_idx = (state.frame_idx + 1) % state.frames.len();
                push_layered_frame(hwnd, state);
            }
            0
        },
        WM_DESTROY => {
            state.signal.hwnd.store(0, Ordering::Release);
            state.finished = true;
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

unsafe fn push_layered_frame(hwnd: HWND, state: &IndicatorState) {
    let Some(frame) = state.frames.get(state.frame_idx) else {
        return;
    };
    unsafe {
        let old = SelectObject(state.mem_dc, frame.hbmp);
        let pt_src = POINT { x: 0, y: 0 };
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        UpdateLayeredWindow(
            hwnd,
            null_mut(),
            &state.pt_dst,
            &state.size,
            state.mem_dc,
            &pt_src,
            0,
            &blend,
            ULW_ALPHA,
        );
        SelectObject(state.mem_dc, old);
    }
}

unsafe fn build_pill_frames(
    dc: HDC,
    width: i32,
    height: i32,
    s: f32,
    accent_bgr: u32,
) -> Vec<FrameBitmap> {
    let accent_r = (accent_bgr & 0xFF) as f32;
    let accent_g = ((accent_bgr >> 8) & 0xFF) as f32;
    let accent_b = ((accent_bgr >> 16) & 0xFF) as f32;
    let text_alpha = unsafe { render_text_alpha_mask(dc, width, height, s) };
    let w = width as usize;
    let h = height as usize;
    let mut base_bgra = vec![0u8; w * h * 4];

    let cx = width as f32 * 0.5;
    let cy = height as f32 * 0.5;
    let hw = width as f32 * 0.5 - 1.0;
    let hh = height as f32 * 0.5 - 1.0;
    let rad = (10.0 * s).min(hh);
    let border_w = (1.0 * s).max(1.0);

    for y in 0..h {
        let py = y as f32 + 0.5;
        for x in 0..w {
            let px = x as f32 + 0.5;
            let qx = (px - cx).abs() - (hw - rad);
            let qy = (py - cy).abs() - (hh - rad);
            let dist = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - rad;

            let outer_cov = (0.5 - dist).clamp(0.0, 1.0);
            if outer_cov <= 0.0 {
                continue;
            }
            let inner_cov = (0.5 - (dist + border_w)).clamp(0.0, 1.0);
            let border_cov = (outer_cov - inner_cov).max(0.0);

            // Surface `#202020` (alpha 240), border `#404040`, text `#F5F5F5`.
            let mut r = (32.0 * inner_cov + 64.0 * border_cov) / outer_cov;
            let mut g = r;
            let mut b = r;
            let a = outer_cov * (240.0 / 255.0);

            let t_cov = f32::from(text_alpha[y * w + x]) / 255.0;
            if t_cov > 0.0 {
                r = r * (1.0 - t_cov) + 245.0 * t_cov;
                g = g * (1.0 - t_cov) + 245.0 * t_cov;
                b = b * (1.0 - t_cov) + 245.0 * t_cov;
            }

            let p = (y * w + x) * 4;
            base_bgra[p] = (b * a).round().clamp(0.0, 255.0) as u8;
            base_bgra[p + 1] = (g * a).round().clamp(0.0, 255.0) as u8;
            base_bgra[p + 2] = (r * a).round().clamp(0.0, 255.0) as u8;
            base_bgra[p + 3] = (a * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }

    let ring_cx = 17.5 * s;
    let ring_cy = height as f32 * 0.5;
    let r_in = 5.0 * s;
    let r_out = 7.3 * s;
    let arc_span = std::f32::consts::TAU * 0.68;

    let x0 = ((ring_cx - r_out - 2.0).floor() as i32).clamp(0, width) as usize;
    let x1 = ((ring_cx + r_out + 2.0).ceil() as i32).clamp(0, width) as usize;
    let y0 = ((ring_cy - r_out - 2.0).floor() as i32).clamp(0, height) as usize;
    let y1 = ((ring_cy + r_out + 2.0).ceil() as i32).clamp(0, height) as usize;

    let mut frames = Vec::with_capacity(FRAMES);
    for f in 0..FRAMES {
        let mut pixels = base_bgra.clone();
        let head = (f as f32) * (std::f32::consts::TAU / FRAMES as f32);

        for y in y0..y1 {
            for x in x0..x1 {
                let mut tr_sum = 0.0_f32;
                let mut fg_sum = 0.0_f32;

                // 4x4 supersampled AA for smooth spinner edges.
                for sy in 0..4 {
                    let py = y as f32 + (sy as f32 + 0.5) * 0.25;
                    let dy = py - ring_cy;
                    for sx in 0..4 {
                        let px = x as f32 + (sx as f32 + 0.5) * 0.25;
                        let dx = px - ring_cx;
                        let dist = dx.hypot(dy);
                        if dist >= r_in && dist <= r_out {
                            tr_sum += 1.0;
                            let angle = dy.atan2(dx).rem_euclid(std::f32::consts::TAU);
                            let lag = (head - angle).rem_euclid(std::f32::consts::TAU);
                            if lag < arc_span {
                                let fade = (1.0 - lag / arc_span).powf(1.3);
                                fg_sum += fade;
                            }
                        }
                    }
                }

                let tr_cov = tr_sum / 16.0;
                if tr_cov <= 0.0 {
                    continue;
                }
                let fg_cov = (fg_sum / 16.0).clamp(0.0, 1.0);

                let p = (y * w + x) * 4;
                let a = f32::from(pixels[p + 3]) / 255.0;
                let base_r = if a > 0.0 { f32::from(pixels[p + 2]) / a } else { 32.0 };
                let base_g = if a > 0.0 { f32::from(pixels[p + 1]) / a } else { 32.0 };
                let base_b = if a > 0.0 { f32::from(pixels[p]) / a } else { 32.0 };

                let track_cov = (tr_cov - fg_cov).max(0.0);
                let out_r = base_r * (1.0 - tr_cov) + 58.0 * track_cov + accent_r * fg_cov;
                let out_g = base_g * (1.0 - tr_cov) + 58.0 * track_cov + accent_g * fg_cov;
                let out_b = base_b * (1.0 - tr_cov) + 58.0 * track_cov + accent_b * fg_cov;

                pixels[p] = (out_b * a).round().clamp(0.0, 255.0) as u8;
                pixels[p + 1] = (out_g * a).round().clamp(0.0, 255.0) as u8;
                pixels[p + 2] = (out_r * a).round().clamp(0.0, 255.0) as u8;
            }
        }

        if let Some(hbmp) = unsafe { create_argb_bitmap(dc, width, height, &pixels) } {
            frames.push(FrameBitmap { hbmp });
        }
    }

    frames
}

unsafe fn render_text_alpha_mask(dc: HDC, width: i32, height: i32, s: f32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut alpha = vec![0u8; w * h];

    let mut bmi: BITMAPINFO = unsafe { std::mem::zeroed() };
    bmi.bmiHeader = BITMAPINFOHEADER {
        biSize: size_of::<BITMAPINFOHEADER>() as u32,
        biWidth: width,
        biHeight: -height,
        biPlanes: 1,
        biBitCount: 32,
        biCompression: BI_RGB,
        biSizeImage: 0,
        biXPelsPerMeter: 0,
        biYPelsPerMeter: 0,
        biClrUsed: 0,
        biClrImportant: 0,
    };

    unsafe {
        let mut bits: *mut c_void = null_mut();
        let bmp = CreateDIBSection(dc, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
        if bmp.is_null() || bits.is_null() {
            return alpha;
        }
        let raw = std::slice::from_raw_parts_mut(bits.cast::<u8>(), w * h * 4);
        raw.fill(0);

        let old_bmp = SelectObject(dc, bmp);
        let face = to_wide("Segoe UI");
        let font = CreateFontW(
            -(12.5 * s).round() as i32,
            0,
            0,
            0,
            400,
            0,
            0,
            0,
            1,
            0,
            0,
            4, // ANTIALIASED_QUALITY (grayscale coverage in RGB)
            0,
            face.as_ptr(),
        );
        let old_font: HGDIOBJ = if font.is_null() {
            null_mut()
        } else {
            SelectObject(dc, font)
        };

        SetBkMode(dc, TRANSPARENT as i32);
        SetTextColor(dc, 0x00FF_FFFF);
        let mut rc = RECT {
            left: (31.0 * s).round() as i32,
            top: 0,
            right: width - (10.0 * s).round() as i32,
            bottom: height,
        };
        let label = to_wide("Reading...");
        DrawTextW(
            dc,
            label.as_ptr(),
            (label.len() - 1) as i32,
            &mut rc,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
        );

        for i in 0..(w * h) {
            alpha[i] = raw[i * 4 + 1];
        }

        if !old_font.is_null() {
            SelectObject(dc, old_font);
        }
        if !font.is_null() {
            DeleteObject(font);
        }
        SelectObject(dc, old_bmp);
        DeleteObject(bmp);
    }

    alpha
}

unsafe fn create_argb_bitmap(
    dc: HDC,
    width: i32,
    height: i32,
    bgra: &[u8],
) -> Option<HBITMAP> {
    let mut bmi: BITMAPINFO = unsafe { std::mem::zeroed() };
    bmi.bmiHeader = BITMAPINFOHEADER {
        biSize: size_of::<BITMAPINFOHEADER>() as u32,
        biWidth: width,
        biHeight: -height,
        biPlanes: 1,
        biBitCount: 32,
        biCompression: BI_RGB,
        biSizeImage: 0,
        biXPelsPerMeter: 0,
        biYPelsPerMeter: 0,
        biClrUsed: 0,
        biClrImportant: 0,
    };
    unsafe {
        let mut bits: *mut c_void = null_mut();
        let hbmp = CreateDIBSection(dc, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
        if hbmp.is_null() || bits.is_null() {
            return None;
        }
        copy_nonoverlapping(bgra.as_ptr(), bits.cast::<u8>(), bgra.len());
        Some(hbmp)
    }
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}