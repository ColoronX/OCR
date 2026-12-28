//! Bottom-right slate-dark Fluent Toast Preview matching the Settings & Text Window palette.
//!
//! Appears non-blocking above the taskbar without stealing focus, pauses dismissal on hover,
//! and opens the Text Window when clicked.

use std::mem::size_of;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};
use std::thread;

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Dwm::DwmSetWindowAttribute;
use windows_sys::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, CreateFontW, CreateSolidBrush,
    DEFAULT_GUI_FONT, DT_CENTER, DT_END_ELLIPSIS, DT_LEFT, DT_NOPREFIX, DT_WORDBREAK, DeleteDC,
    DeleteObject, DrawTextW, EndPaint, FillRect, GetDC, GetStockObject, HFONT, HGDIOBJ,
    InvalidateRect, PAINTSTRUCT, ReleaseDC, SRCCOPY, SelectObject, SetBkMode, SetTextColor,
    TRANSPARENT, UpdateWindow,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::HiDpi::GetDpiForWindow;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CS_HREDRAW, CS_VREDRAW, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
    GWLP_USERDATA, GetCursorPos, GetMessageW, GetSystemMetrics, GetWindowLongPtrW, GetWindowRect,
    IDC_ARROW, IDC_HAND, KillTimer, LoadCursorW, MSG, RegisterClassExW, SM_CXSCREEN, SM_CYSCREEN,
    SPI_GETWORKAREA, SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SWP_NOZORDER, SetCursor, SetTimer,
    SetWindowLongPtrW, SetWindowPos, ShowWindow, SystemParametersInfoW, TranslateMessage,
    WM_DESTROY, WM_ERASEBKGND, WM_LBUTTONDOWN, WM_MOUSEMOVE, WM_PAINT, WM_SETCURSOR, WM_TIMER,
    WNDCLASSEXW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
};

use crate::gfx::{create_icon_font, draw_rounded_box, draw_text_in_rect, load_app_icon, to_wide};
use crate::settings::AppSettings;

const TIMER_ID: usize = 1;
const TICK_MS: u32 = 160;
/// ~4.5 seconds auto-dismiss when mouse is not hovering over the toast.
const AUTO_HIDE_TICKS: u32 = 28;

// Cohesive slate dark palette (`0x00BBGGRR`), matching `manager.rs` & `editor.rs`.
const BG_CARD: u32 = 0x001F_1C1C;
const BG_HEADER: u32 = 0x0018_1515;
const BORDER_CARD: u32 = 0x0034_2E2E;
const DIVIDER: u32 = 0x002B_2626;
const BTN_HOVER: u32 = 0x0037_3030;
const CLOSE_HOVER: u32 = 0x002B_23C4;
const TEXT_WHITE: u32 = 0x00F6_F4F4;
const TEXT_BODY: u32 = 0x00E4_E0E0;
const TEXT_MUTED: u32 = 0x00A3_9898;

// Segoe Fluent Icons / Segoe MDL2 Assets codepoints.
const GLYPH_COPY: &str = "\u{E8C8}";
const GLYPH_MORE: &str = "\u{E712}";
const GLYPH_CLOSE: &str = "\u{E711}";

static REGISTER_TOAST_CLASS: Once = Once::new();

/// Spawn a bottom-right slate-dark Toast Preview card.
/// Invokes `on_open_editor` if the user clicks the toast body or the `...` button.
pub fn show_toast<F>(title: String, preview_text: String, on_open_editor: F)
where
    F: FnOnce() + Send + 'static,
{
    let preview_text = preview_text.replace('•', "-");
    let _ = thread::Builder::new()
        .name("ocr-toast".to_string())
        .spawn(move || {
            let clicked_edit = Arc::new(AtomicBool::new(false));
            run_toast_window(title, preview_text, Arc::clone(&clicked_edit));
            if clicked_edit.load(Ordering::Acquire) {
                on_open_editor();
            }
        });
}

struct ToastState {
    width: i32,
    height: i32,
    dpi_scale: f32,
    accent_color: u32,
    title: String,
    preview_text: String,
    font_title: HFONT,
    font_body: HFONT,
    font_icon: HFONT,
    edit_btn: RECT,
    close_btn: RECT,
    hover_x: i32,
    hover_y: i32,
    ticks_idle: u32,
    clicked_edit: Arc<AtomicBool>,
    finished: bool,
}

impl Drop for ToastState {
    fn drop(&mut self) {
        unsafe {
            for f in [self.font_title, self.font_body, self.font_icon] {
                if !f.is_null() {
                    DeleteObject(f);
                }
            }
        }
    }
}

fn font_or_default(f: HFONT) -> HGDIOBJ {
    if f.is_null() {
        unsafe { GetStockObject(DEFAULT_GUI_FONT) }
    } else {
        f
    }
}

fn run_toast_window(title: String, preview_text: String, clicked_edit: Arc<AtomicBool>) {
    let class_name = to_wide("OcrToastClass");

    unsafe {
        let hinstance = GetModuleHandleW(null());
        REGISTER_TOAST_CLASS.call_once(|| {
            let wc = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(toast_wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinstance,
                hIcon: load_app_icon(hinstance, false),
                hCursor: LoadCursorW(null_mut(), IDC_HAND),
                hbrBackground: null_mut(),
                lpszMenuName: null(),
                lpszClassName: class_name.as_ptr(),
                hIconSm: load_app_icon(hinstance, true),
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

        let title_w = to_wide("OCR Toast");
        let hwnd = CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            class_name.as_ptr(),
            title_w.as_ptr(),
            WS_POPUP,
            (work.right - 344 - 16).max(work.left),
            (work.bottom - 138 - 16).max(work.top),
            344,
            138,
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

        let width = px(344);
        let height = px(138);
        let x = (work.right - width - px(16)).max(work.left);
        let y = (work.bottom - height - px(16)).max(work.top);
        SetWindowPos(hwnd, null_mut(), x, y, width, height, SWP_NOACTIVATE | SWP_NOZORDER);

        // Native Windows 11 rounded corners + hairline slate border.
        let corner_pref: i32 = 2; // DWMWCP_ROUND
        DwmSetWindowAttribute(hwnd, 33, (&corner_pref as *const i32).cast(), 4);
        let border: u32 = BORDER_CARD;
        DwmSetWindowAttribute(hwnd, 34, (&border as *const u32).cast(), 4);

        let face = to_wide("Segoe UI");
        let font_title = CreateFontW(-px(13), 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr());
        let font_body = CreateFontW(-px(13), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr());
        let screen_dc = GetDC(null_mut());
        let font_icon = create_icon_font(screen_dc, px(12));
        ReleaseDC(null_mut(), screen_dc);

        let btn_s = px(24);
        let btn_y = px(7);
        let close_btn = RECT {
            left: width - px(10) - btn_s,
            top: btn_y,
            right: width - px(10),
            bottom: btn_y + btn_s,
        };
        let edit_btn = RECT {
            left: close_btn.left - px(4) - btn_s,
            top: btn_y,
            right: close_btn.left - px(4),
            bottom: btn_y + btn_s,
        };

        let accent_color =
            AppSettings::load_or_default(&AppSettings::default_config_path()).accent_color;
        let mut state = Box::new(ToastState {
            width,
            height,
            dpi_scale: s,
            accent_color,
            title,
            preview_text,
            font_title,
            font_body,
            font_icon,
            edit_btn,
            close_btn,
            hover_x: -1,
            hover_y: -1,
            ticks_idle: 0,
            clicked_edit,
            finished: false,
        });
        let state_ptr: *mut ToastState = &mut *state;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr as isize);

        ShowWindow(hwnd, SW_SHOWNOACTIVATE);
        UpdateWindow(hwnd);
        SetTimer(hwnd, TIMER_ID, TICK_MS, None);

        let mut msg: MSG = std::mem::zeroed();
        while !state.finished && GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

unsafe extern "system" fn toast_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let state_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut ToastState };
    if state_ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let state = unsafe { &mut *state_ptr };

    match msg {
        WM_ERASEBKGND => 1,
        WM_SETCURSOR => unsafe {
            let id = if pt_in_rect(state.close_btn, state.hover_x, state.hover_y)
                || pt_in_rect(state.edit_btn, state.hover_x, state.hover_y)
            {
                IDC_HAND
            } else {
                IDC_ARROW
            };
            SetCursor(LoadCursorW(null_mut(), id));
            1
        },
        WM_MOUSEMOVE => {
            state.hover_x = (lparam & 0xFFFF) as i16 as i32;
            state.hover_y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
            0
        }
        WM_LBUTTONDOWN => {
            let x = (lparam & 0xFFFF) as i16 as i32;
            let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            if pt_in_rect(state.close_btn, x, y) {
                unsafe {
                    KillTimer(hwnd, TIMER_ID);
                    DestroyWindow(hwnd);
                }
                return 0;
            }
            state.clicked_edit.store(true, Ordering::Release);
            unsafe {
                KillTimer(hwnd, TIMER_ID);
                DestroyWindow(hwnd);
            }
            0
        }
        WM_TIMER => unsafe {
            let mut wr: RECT = std::mem::zeroed();
            let mut pt = POINT { x: 0, y: 0 };
            if GetWindowRect(hwnd, &mut wr) != 0
                && GetCursorPos(&mut pt) != 0
                && pt_in_rect(wr, pt.x, pt.y)
            {
                state.ticks_idle = 0;
                return 0;
            }
            state.hover_x = -1;
            state.hover_y = -1;
            state.ticks_idle += 1;
            if state.ticks_idle >= AUTO_HIDE_TICKS {
                KillTimer(hwnd, TIMER_ID);
                DestroyWindow(hwnd);
            }
            0
        },
        WM_PAINT => {
            unsafe {
                paint_toast(hwnd, state);
            }
            0
        }
        WM_DESTROY => {
            state.finished = true;
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

unsafe fn paint_toast(hwnd: HWND, state: &ToastState) {
    let px = |v: i32| (v as f32 * state.dpi_scale).round() as i32;
    let accent = state.accent_color;
    let accent_tint = AppSettings::tint_on_dark(accent);

    unsafe {
        let mut ps: PAINTSTRUCT = std::mem::zeroed();
        let hdc = BeginPaint(hwnd, &mut ps);
        if hdc.is_null() {
            return;
        }

        let mem_dc = CreateCompatibleDC(hdc);
        let bmp = CreateCompatibleBitmap(hdc, state.width, state.height);
        let old_bmp = SelectObject(mem_dc, bmp);

        let header_h = px(38);

        let bg = CreateSolidBrush(BG_CARD);
        let full = RECT {
            left: 0,
            top: 0,
            right: state.width,
            bottom: state.height,
        };
        FillRect(mem_dc, &full, bg);
        DeleteObject(bg);

        let hdr_bg = CreateSolidBrush(BG_HEADER);
        let hdr = RECT {
            left: 0,
            top: 0,
            right: state.width,
            bottom: header_h,
        };
        FillRect(mem_dc, &hdr, hdr_bg);
        DeleteObject(hdr_bg);

        let div_br = CreateSolidBrush(DIVIDER);
        let div = RECT {
            left: 0,
            top: header_h - 1,
            right: state.width,
            bottom: header_h,
        };
        FillRect(mem_dc, &div, div_br);
        DeleteObject(div_br);

        // Accent-tinted icon pill.
        let icon_font = font_or_default(state.font_icon);
        let ix = px(12);
        let badge_s = px(22);
        let badge_y = (header_h - badge_s) / 2;
        let glyph_rect = RECT {
            left: ix,
            top: badge_y,
            right: ix + badge_s,
            bottom: badge_y + badge_s,
        };
        draw_rounded_box(mem_dc, glyph_rect, accent_tint, accent, px(5));
        draw_text_in_rect(mem_dc, glyph_rect, GLYPH_COPY, icon_font, accent, DT_CENTER);

        // Title (`OCR · Auto`, `OCR · QR`, etc.).
        let title_rect = RECT {
            left: glyph_rect.right + px(8),
            top: 0,
            right: state.edit_btn.left - px(6),
            bottom: header_h,
        };
        draw_text_in_rect(
            mem_dc,
            title_rect,
            &state.title,
            font_or_default(state.font_title),
            TEXT_WHITE,
            DT_LEFT,
        );

        let edit_hovered = pt_in_rect(state.edit_btn, state.hover_x, state.hover_y);
        if edit_hovered {
            draw_rounded_box(mem_dc, state.edit_btn, BTN_HOVER, BTN_HOVER, px(5));
        }
        draw_text_in_rect(
            mem_dc,
            state.edit_btn,
            GLYPH_MORE,
            icon_font,
            if edit_hovered { TEXT_WHITE } else { TEXT_MUTED },
            DT_CENTER,
        );

        let close_hovered = pt_in_rect(state.close_btn, state.hover_x, state.hover_y);
        if close_hovered {
            draw_rounded_box(mem_dc, state.close_btn, CLOSE_HOVER, CLOSE_HOVER, px(5));
        }
        draw_text_in_rect(
            mem_dc,
            state.close_btn,
            GLYPH_CLOSE,
            icon_font,
            if close_hovered { TEXT_WHITE } else { TEXT_MUTED },
            DT_CENTER,
        );

        // Body preview text.
        SetBkMode(mem_dc, TRANSPARENT as i32);
        SetTextColor(mem_dc, TEXT_BODY);
        let old_font = SelectObject(mem_dc, font_or_default(state.font_body));
        let mut body_rect = RECT {
            left: px(14),
            top: header_h + px(9),
            right: state.width - px(14),
            bottom: state.height - px(10),
        };
        let wide_body = to_wide(&state.preview_text);
        DrawTextW(
            mem_dc,
            wide_body.as_ptr(),
            (wide_body.len() - 1) as i32,
            &mut body_rect,
            DT_LEFT | DT_WORDBREAK | DT_END_ELLIPSIS | DT_NOPREFIX,
        );
        SelectObject(mem_dc, old_font);

        BitBlt(hdc, 0, 0, state.width, state.height, mem_dc, 0, 0, SRCCOPY);
        SelectObject(mem_dc, old_bmp);
        DeleteObject(bmp);
        DeleteDC(mem_dc);
        EndPaint(hwnd, &ps);
    }
}

fn pt_in_rect(r: RECT, x: i32, y: i32) -> bool {
    x >= r.left && x < r.right && y >= r.top && y < r.bottom
}