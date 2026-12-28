//! Borderless slate-dark Text & History Window matching the Settings & Toast design system:
//! - Custom header with segmented `Text` / `History` tabs, dynamic accent styling, and Copy / Clear / Min / Close.
//! - Auto-sizes snugly around the latest grabbed text and copies edits back on `Esc` or close.
//! - Scrollable in-memory session History tab with click-to-open and inline quick-copy.

use std::mem::size_of;
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex, Once};
use std::thread;
use std::time::Instant;

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute};
use windows_sys::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, CreateFontW, CreateSolidBrush,
    DEFAULT_GUI_FONT, DT_CALCRECT, DT_CENTER, DT_END_ELLIPSIS, DT_LEFT, DT_NOPREFIX, DT_SINGLELINE,
    DT_VCENTER, DT_WORDBREAK, DeleteDC, DeleteObject, DrawTextW, EndPaint, FillRect, GetDC,
    GetStockObject, HBRUSH, HDC, HFONT, HGDIOBJ, InvalidateRect, PAINTSTRUCT, ReleaseDC, SRCCOPY,
    ScreenToClient, SelectObject, SetBkColor, SetBkMode, SetTextColor, TRANSPARENT,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Controls::{EM_SETSEL, WM_MOUSELEAVE};
use windows_sys::Win32::UI::HiDpi::GetDpiForWindow;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, SetFocus, TME_LEAVE, TRACKMOUSEEVENT, TrackMouseEvent, VK_CONTROL, VK_ESCAPE,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CS_HREDRAW, CS_VREDRAW, CreateWindowExW, DefWindowProcW, DispatchMessageW, ES_AUTOVSCROLL,
    ES_MULTILINE, ES_WANTRETURN, GWLP_USERDATA, GetMessageW, GetSystemMetrics, GetWindowLongPtrW,
    HTBOTTOM, HTBOTTOMLEFT, HTBOTTOMRIGHT, HTCAPTION, HTCLIENT, HTLEFT, HTRIGHT, HTTOP, HTTOPLEFT,
    HTTOPRIGHT, IDC_ARROW, IDC_HAND, IsIconic, KillTimer, LoadCursorW, MINMAXINFO, MSG, MoveWindow,
    PostMessageW, RegisterClassExW, SM_CXSCREEN, SM_CYSCREEN, SPI_GETWORKAREA, SW_HIDE,
    SW_MINIMIZE, SW_RESTORE, SW_SHOW, SWP_NOACTIVATE, SWP_NOZORDER, SendMessageW, SetCursor,
    SetForegroundWindow, SetTimer, SetWindowLongPtrW, SetWindowPos, ShowWindow,
    SystemParametersInfoW, TranslateMessage, WM_ACTIVATE, WM_CLOSE, WM_CTLCOLOREDIT, WM_DESTROY,
    WM_ERASEBKGND, WM_GETMINMAXINFO, WM_GETTEXT, WM_GETTEXTLENGTH, WM_KEYDOWN, WM_LBUTTONDOWN,
    WM_MOUSEMOVE, WM_MOUSEWHEEL, WM_NCHITTEST, WM_PAINT, WM_SETCURSOR, WM_SETFONT, WM_SETTEXT,
    WM_SIZE, WM_TIMER, WM_USER, WNDCLASSEXW, WS_CHILD, WS_CLIPCHILDREN, WS_POPUP, WS_VISIBLE,
};

use crate::capture::set_clipboard_text;
use crate::gfx::{create_icon_font, draw_rounded_box, draw_text_in_rect, load_app_icon, to_wide};
use crate::settings::AppSettings;

const WM_USER_SYNC_AND_FIT: u32 = WM_USER + 10;
const WM_USER_SHOW: u32 = WM_USER + 11;

const TIMER_COPIED_FLASH: usize = 1;
const MAX_HISTORY_ITEMS: usize = 50;

// Cohesive slate dark palette (`0x00BBGGRR`), matching `manager.rs` & `toast.rs`.
const BG_WINDOW: u32 = 0x0016_1414;
const BG_CARD: u32 = 0x001F_1C1C;
const BG_PILL: u32 = 0x0029_2525;
const INPUT_BG: u32 = 0x0013_1111;
const BORDER_SUBTLE: u32 = 0x0030_2B2B;
const BORDER_LIGHT: u32 = 0x0042_3B3B;
const BTN_IDLE: u32 = 0x002B_2626;
const BTN_HOVER: u32 = 0x0037_3030;
const CLOSE_HOVER: u32 = 0x002B_23C4;
const SCROLL_THUMB: u32 = 0x004A_4343;
const TEXT_WHITE: u32 = 0x00F6_F4F4;
const TEXT_MUTED: u32 = 0x00A3_9898;
const CLEAR_HOVER_TEXT: u32 = 0x0075_6CE0;

// Segoe Fluent Icons / Segoe MDL2 Assets codepoints.
const GLYPH_COPY: &str = "\u{E8C8}";
const GLYPH_MINIMIZE: &str = "\u{E921}";
const GLYPH_CLOSE: &str = "\u{E711}";

static REGISTER_EDITOR_CLASS: Once = Once::new();

#[derive(Clone)]
struct HistoryEntry {
    text: String,
    captured_at: Instant,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EditorTab {
    Text,
    History,
}

struct SharedInner {
    hwnd: isize,
    text: String,
    history: Vec<HistoryEntry>,
    active_history_idx: Option<usize>,
}

/// Thread-safe handle to the lazy-spawned borderless Text & History Window.
#[derive(Clone)]
pub struct EditorHandle {
    inner: Arc<Mutex<SharedInner>>,
}

impl Default for EditorHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl EditorHandle {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(SharedInner {
                hwnd: 0,
                text: String::new(),
                history: Vec::new(),
                active_history_idx: None,
            })),
        }
    }

    /// Record the latest grabbed text into session history and optionally open the Text Window.
    pub fn push_grab(&self, text: &str, open_now: bool) {
        let target_hwnd = {
            let Ok(mut guard) = self.inner.lock() else {
                return;
            };
            guard.text = text.to_string();
            if !text.trim().is_empty() {
                if guard.history.first().map(|e| e.text.as_str()) == Some(text) {
                    if let Some(first) = guard.history.first_mut() {
                        first.captured_at = Instant::now();
                    }
                } else {
                    guard.history.insert(
                        0,
                        HistoryEntry {
                            text: text.to_string(),
                            captured_at: Instant::now(),
                        },
                    );
                    guard.history.truncate(MAX_HISTORY_ITEMS);
                }
                guard.active_history_idx = Some(0);
            }
            guard.hwnd
        };

        if target_hwnd != 0 {
            unsafe {
                PostMessageW(target_hwnd as HWND, WM_USER_SYNC_AND_FIT, 0, 0);
                if open_now {
                    PostMessageW(target_hwnd as HWND, WM_USER_SHOW, 0, 0);
                }
            }
        } else if open_now {
            self.open_or_focus();
        }
    }

    /// Open the Text Window (spawning its thread on first call) or bring it to the front.
    pub fn open_or_focus(&self) {
        let existing = self.inner.lock().map(|g| g.hwnd).unwrap_or(0);
        if existing != 0 {
            unsafe {
                PostMessageW(existing as HWND, WM_USER_SHOW, 0, 0);
            }
            return;
        }

        let handle = self.clone();
        let _ = thread::Builder::new()
            .name("ocr-editor".to_string())
            .spawn(move || {
                run_editor_window(handle);
            });
    }
}

struct HistoryRowHit {
    idx: usize,
    row_rect: RECT,
    copy_rect: RECT,
}

struct EditorState {
    shared: Arc<Mutex<SharedInner>>,
    dpi_scale: f32,
    client_w: i32,
    client_h: i32,
    tab: EditorTab,
    scroll_y: i32,
    accent_color: u32,
    main_edit: HWND,
    bg_window_brush: HBRUSH,
    bg_card_brush: HBRUSH,
    font: HFONT,
    font_title: HFONT,
    font_regular: HFONT,
    font_small: HFONT,
    font_icon: HFONT,
    tab_track: RECT,
    tab_text_btn: RECT,
    tab_history_btn: RECT,
    copy_btn: RECT,
    clear_btn: RECT,
    min_btn: RECT,
    close_btn: RECT,
    hover_x: i32,
    hover_y: i32,
    tracking_mouse: bool,
    copied_flash: bool,
    original_text: String,
}

impl EditorState {
    fn px(&self, logical: i32) -> i32 {
        (logical as f32 * self.dpi_scale).round() as i32
    }

    fn header_h(&self) -> i32 {
        self.px(42)
    }

    fn list_top(&self) -> i32 {
        self.header_h() + self.px(10)
    }

    fn history_row_stride(&self) -> i32 {
        self.px(60)
    }

    fn editor_card_rect(&self) -> RECT {
        let pad_x = self.px(12);
        let pad_t = self.px(10);
        let pad_b = self.px(12);
        RECT {
            left: pad_x,
            top: self.header_h() + pad_t,
            right: (self.client_w - pad_x).max(pad_x + 40),
            bottom: (self.client_h - pad_b).max(self.header_h() + pad_t + 32),
        }
    }

    fn layout_child(&mut self, client_w: i32, client_h: i32) {
        self.client_w = client_w.max(1);
        self.client_h = client_h.max(1);

        let btn_s = self.px(26);
        let top = self.px(8);
        let gap = self.px(4);
        let margin_r = self.px(10);

        self.close_btn = RECT {
            left: self.client_w - margin_r - btn_s,
            top,
            right: self.client_w - margin_r,
            bottom: top + btn_s,
        };
        self.min_btn = RECT {
            left: self.close_btn.left - gap - btn_s,
            top,
            right: self.close_btn.left - gap,
            bottom: top + btn_s,
        };
        self.copy_btn = RECT {
            left: self.min_btn.left - gap - btn_s,
            top,
            right: self.min_btn.left - gap,
            bottom: top + btn_s,
        };
        let clear_w = self.px(52);
        self.clear_btn = RECT {
            left: self.min_btn.left - gap - clear_w,
            top,
            right: self.min_btn.left - gap,
            bottom: top + btn_s,
        };

        let track_l = self.px(12);
        let track_t = self.px(7);
        let track_h = self.px(28);
        let pad_in = self.px(2);
        let text_w = self.px(54);
        let hist_w = self.px(96);
        self.tab_track = RECT {
            left: track_l,
            top: track_t,
            right: track_l + pad_in * 2 + text_w + self.px(2) + hist_w,
            bottom: track_t + track_h,
        };
        self.tab_text_btn = RECT {
            left: track_l + pad_in,
            top: track_t + pad_in,
            right: track_l + pad_in + text_w,
            bottom: track_t + track_h - pad_in,
        };
        self.tab_history_btn = RECT {
            left: self.tab_text_btn.right + self.px(2),
            top: track_t + pad_in,
            right: self.tab_text_btn.right + self.px(2) + hist_w,
            bottom: track_t + track_h - pad_in,
        };

        let card = self.editor_card_rect();
        let inner_x = self.px(12);
        let inner_y = self.px(10);
        let ew = (card.right - card.left - inner_x * 2).max(24);
        let eh = (card.bottom - card.top - inner_y * 2).max(20);
        unsafe {
            MoveWindow(self.main_edit, card.left + inner_x, card.top + inner_y, ew, eh, 1);
        }
        self.scroll_y = self.scroll_y.clamp(0, self.max_history_scroll());
    }

    fn history_count(&self) -> usize {
        self.shared.lock().map(|g| g.history.len()).unwrap_or(0)
    }

    fn max_history_scroll(&self) -> i32 {
        let count = self.history_count() as i32;
        let total_h = count * self.history_row_stride() + self.px(10);
        let vis_h = (self.client_h - self.list_top()).max(60);
        (total_h - vis_h).max(0)
    }

    fn compute_history_hits(&self) -> Vec<HistoryRowHit> {
        let count = self.history_count();
        let mut out = Vec::with_capacity(count);
        let pad = self.px(12);
        let top = self.list_top();
        let stride = self.history_row_stride();
        let card_h = stride - self.px(6);
        let copy_s = self.px(28);

        for idx in 0..count {
            let ry = top + (idx as i32) * stride - self.scroll_y;
            if ry + card_h < top || ry > self.client_h {
                continue;
            }
            let row_rect = RECT {
                left: pad,
                top: ry,
                right: (self.client_w - pad).max(pad + 60),
                bottom: ry + card_h,
            };
            let copy_y = ry + (card_h - copy_s) / 2;
            let copy_rect = RECT {
                left: row_rect.right - self.px(8) - copy_s,
                top: copy_y,
                right: row_rect.right - self.px(8),
                bottom: copy_y + copy_s,
            };
            out.push(HistoryRowHit {
                idx,
                row_rect,
                copy_rect,
            });
        }
        out
    }

    fn over_header_control(&self, x: i32, y: i32) -> bool {
        pt_in_rect(self.tab_text_btn, x, y)
            || pt_in_rect(self.tab_history_btn, x, y)
            || pt_in_rect(self.min_btn, x, y)
            || pt_in_rect(self.close_btn, x, y)
            || (self.tab == EditorTab::Text && pt_in_rect(self.copy_btn, x, y))
            || (self.tab == EditorTab::History
                && self.history_count() > 0
                && pt_in_rect(self.clear_btn, x, y))
    }

    fn over_interactive(&self, x: i32, y: i32) -> bool {
        if self.over_header_control(x, y) {
            return true;
        }
        if self.tab == EditorTab::History && y >= self.list_top() {
            return self
                .compute_history_hits()
                .iter()
                .any(|h| pt_in_rect(h.row_rect, x, y));
        }
        false
    }

    fn commit_edits_if_modified(&mut self) {
        let current = read_edit_text(self.main_edit);
        if current != self.original_text && !current.trim().is_empty() {
            let _ = set_clipboard_text(&current);
            self.original_text = current.clone();
            if let Ok(mut guard) = self.shared.lock() {
                guard.text = current.clone();
                if let Some(idx) = guard.active_history_idx {
                    if let Some(entry) = guard.history.get_mut(idx) {
                        entry.text = current;
                    }
                }
            }
        }
    }

    fn flash_copied(&mut self, hwnd: HWND) {
        self.copied_flash = true;
        unsafe {
            SetTimer(hwnd, TIMER_COPIED_FLASH, 1200, None);
            InvalidateRect(hwnd, null(), 0);
        }
    }

    fn refresh_accent(&mut self) {
        self.accent_color =
            AppSettings::load_or_default(&AppSettings::default_config_path()).accent_color;
    }

    fn switch_to_text_tab(&mut self, hwnd: HWND) {
        self.tab = EditorTab::Text;
        unsafe {
            ShowWindow(self.main_edit, SW_SHOW);
            SetFocus(self.main_edit);
            InvalidateRect(hwnd, null(), 0);
        }
    }

    fn switch_to_history_tab(&mut self, hwnd: HWND) {
        self.commit_edits_if_modified();
        self.tab = EditorTab::History;
        self.scroll_y = 0;
        unsafe {
            ShowWindow(self.main_edit, SW_HIDE);
            SetFocus(hwnd);
        }
        ensure_min_history_size(hwnd, self);
        unsafe {
            InvalidateRect(hwnd, null(), 0);
        }
    }
}

impl Drop for EditorState {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.hwnd = 0;
        }
        unsafe {
            for b in [self.bg_window_brush, self.bg_card_brush] {
                if !b.is_null() {
                    DeleteObject(b);
                }
            }
            for f in [
                self.font,
                self.font_title,
                self.font_regular,
                self.font_small,
                self.font_icon,
            ] {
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

fn run_editor_window(handle: EditorHandle) {
    let class_name = to_wide("OcrPlainTextWindow");

    unsafe {
        let hinstance = GetModuleHandleW(null());
        REGISTER_EDITOR_CLASS.call_once(|| {
            let wc = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(editor_wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinstance,
                hIcon: load_app_icon(hinstance, false),
                hCursor: LoadCursorW(null_mut(), IDC_ARROW),
                hbrBackground: null_mut(),
                lpszMenuName: null(),
                lpszClassName: class_name.as_ptr(),
                hIconSm: load_app_icon(hinstance, true),
            };
            RegisterClassExW(&wc);
        });

        let title = to_wide("OCR");
        let hwnd = CreateWindowExW(
            0,
            class_name.as_ptr(),
            title.as_ptr(),
            WS_POPUP | WS_CLIPCHILDREN,
            180,
            140,
            500,
            260,
            null_mut(),
            null_mut(),
            hinstance,
            null(),
        );
        if hwnd.is_null() {
            return;
        }

        let dark: i32 = 1;
        DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE as u32,
            (&dark as *const i32).cast(),
            size_of::<i32>() as u32,
        );
        let corner_pref: i32 = 2; // DWMWCP_ROUND
        DwmSetWindowAttribute(hwnd, 33, (&corner_pref as *const i32).cast(), 4);
        let border: u32 = BORDER_SUBTLE;
        DwmSetWindowAttribute(hwnd, 34, (&border as *const u32).cast(), 4);

        let dpi = GetDpiForWindow(hwnd);
        let dpi_scale = if dpi == 0 {
            1.0
        } else {
            (dpi as f32 / 96.0).clamp(1.0, 3.0)
        };

        let edit_class = to_wide("EDIT");
        let empty = to_wide("");
        let main_edit = CreateWindowExW(
            0,
            edit_class.as_ptr(),
            empty.as_ptr(),
            WS_CHILD | WS_VISIBLE | (ES_MULTILINE | ES_AUTOVSCROLL | ES_WANTRETURN) as u32,
            0,
            0,
            300,
            120,
            hwnd,
            null_mut(),
            hinstance,
            null(),
        );

        let screen_dc = GetDC(null_mut());
        let font_icon = if screen_dc.is_null() {
            null_mut()
        } else {
            let f = create_icon_font(screen_dc, (12.0 * dpi_scale).round() as i32);
            ReleaseDC(null_mut(), screen_dc);
            f
        };

        let accent_color =
            AppSettings::load_or_default(&AppSettings::default_config_path()).accent_color;
        let zero_rect = RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        let mut state = Box::new(EditorState {
            shared: Arc::clone(&handle.inner),
            dpi_scale,
            client_w: 500,
            client_h: 260,
            tab: EditorTab::Text,
            scroll_y: 0,
            accent_color,
            main_edit,
            bg_window_brush: CreateSolidBrush(BG_WINDOW),
            bg_card_brush: CreateSolidBrush(BG_CARD),
            font: create_ui_font((14.5 * dpi_scale).round() as i32, 400),
            font_title: create_ui_font((12.5 * dpi_scale).round() as i32, 400),
            font_regular: create_ui_font((13.0 * dpi_scale).round() as i32, 400),
            font_small: create_ui_font((11.0 * dpi_scale).round() as i32, 400),
            font_icon,
            tab_track: zero_rect,
            tab_text_btn: zero_rect,
            tab_history_btn: zero_rect,
            copy_btn: zero_rect,
            clear_btn: zero_rect,
            min_btn: zero_rect,
            close_btn: zero_rect,
            hover_x: -1,
            hover_y: -1,
            tracking_mouse: false,
            copied_flash: false,
            original_text: String::new(),
        });

        let state_ptr: *mut EditorState = &mut *state;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr as isize);

        if let Ok(mut guard) = handle.inner.lock() {
            guard.hwnd = hwnd as isize;
        }

        sync_and_fit_window(hwnd, &mut state);
        ShowWindow(hwnd, SW_SHOW);
        SetForegroundWindow(hwnd);
        SetFocus(main_edit);

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            if msg.message == WM_KEYDOWN {
                let ctrl = GetKeyState(i32::from(VK_CONTROL)) < 0;
                if ctrl && msg.wParam == usize::from(b'A') && state.tab == EditorTab::Text {
                    SendMessageW(main_edit, EM_SETSEL, 0, -1);
                    continue;
                }
                if msg.wParam == usize::from(VK_ESCAPE) {
                    state.commit_edits_if_modified();
                    ShowWindow(hwnd, SW_HIDE);
                    continue;
                }
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

unsafe extern "system" fn editor_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let state_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut EditorState };
    if state_ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let state = unsafe { &mut *state_ptr };

    match msg {
        WM_ERASEBKGND => 1,
        WM_GETMINMAXINFO => {
            let mmi = unsafe { &mut *(lparam as *mut MINMAXINFO) };
            mmi.ptMinTrackSize.x = state.px(320);
            mmi.ptMinTrackSize.y = state.px(124);
            0
        }
        WM_SIZE => {
            let cw = (lparam & 0xFFFF) as i16 as i32;
            let ch = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            state.layout_child(cw, ch);
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
            0
        }
        WM_NCHITTEST => unsafe {
            let mut pt = POINT {
                x: (lparam & 0xFFFF) as i16 as i32,
                y: ((lparam >> 16) & 0xFFFF) as i16 as i32,
            };
            ScreenToClient(hwnd, &mut pt);

            if state.over_header_control(pt.x, pt.y) {
                return HTCLIENT as isize;
            }

            let b = state.px(5);
            let left = pt.x < b;
            let right = pt.x >= state.client_w - b;
            let top = pt.y < b;
            let bottom = pt.y >= state.client_h - b;

            let hit = match (left, right, top, bottom) {
                (true, _, true, _) => HTTOPLEFT,
                (_, true, true, _) => HTTOPRIGHT,
                (true, _, _, true) => HTBOTTOMLEFT,
                (_, true, _, true) => HTBOTTOMRIGHT,
                (true, _, _, _) => HTLEFT,
                (_, true, _, _) => HTRIGHT,
                (_, _, true, _) => HTTOP,
                (_, _, _, true) => HTBOTTOM,
                _ if pt.y < state.header_h() => HTCAPTION,
                _ => HTCLIENT,
            };
            hit as isize
        },
        WM_SETCURSOR => unsafe {
            let hit = (lparam & 0xFFFF) as u16 as u32;
            if hit == HTCLIENT {
                let id = if state.over_interactive(state.hover_x, state.hover_y) {
                    IDC_HAND
                } else {
                    IDC_ARROW
                };
                SetCursor(LoadCursorW(null_mut(), id));
                1
            } else {
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
        },
        WM_MOUSEMOVE => unsafe {
            state.hover_x = (lparam & 0xFFFF) as i16 as i32;
            state.hover_y = ((lparam >> 16) & 0xFFFF) as i16 as i32;

            if !state.tracking_mouse {
                let mut tme = TRACKMOUSEEVENT {
                    cbSize: size_of::<TRACKMOUSEEVENT>() as u32,
                    dwFlags: TME_LEAVE,
                    hwndTrack: hwnd,
                    dwHoverTime: 0,
                };
                if TrackMouseEvent(&mut tme) != 0 {
                    state.tracking_mouse = true;
                }
            }
            InvalidateRect(hwnd, null(), 0);
            0
        },
        WM_MOUSELEAVE => unsafe {
            state.tracking_mouse = false;
            state.hover_x = -1;
            state.hover_y = -1;
            InvalidateRect(hwnd, null(), 0);
            0
        },
        WM_MOUSEWHEEL => {
            if state.tab == EditorTab::History {
                let delta = ((wparam >> 16) & 0xFFFF) as i16;
                let step = state.history_row_stride();
                let next = if delta > 0 {
                    state.scroll_y - step
                } else {
                    state.scroll_y + step
                };
                state.scroll_y = next.clamp(0, state.max_history_scroll());
                unsafe {
                    InvalidateRect(hwnd, null(), 0);
                }
            }
            0
        }
        WM_LBUTTONDOWN => unsafe {
            let x = (lparam & 0xFFFF) as i16 as i32;
            let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;

            if pt_in_rect(state.close_btn, x, y) {
                state.commit_edits_if_modified();
                ShowWindow(hwnd, SW_HIDE);
                return 0;
            }
            if pt_in_rect(state.min_btn, x, y) {
                ShowWindow(hwnd, SW_MINIMIZE);
                return 0;
            }
            if pt_in_rect(state.tab_text_btn, x, y) {
                if state.tab != EditorTab::Text {
                    state.switch_to_text_tab(hwnd);
                }
                return 0;
            }
            if pt_in_rect(state.tab_history_btn, x, y) {
                if state.tab != EditorTab::History {
                    state.switch_to_history_tab(hwnd);
                }
                return 0;
            }

            if state.tab == EditorTab::Text && pt_in_rect(state.copy_btn, x, y) {
                let current = read_edit_text(state.main_edit);
                if !current.is_empty() && set_clipboard_text(&current).is_ok() {
                    state.original_text = current.clone();
                    if let Ok(mut guard) = state.shared.lock() {
                        guard.text = current;
                    }
                    state.flash_copied(hwnd);
                }
                return 0;
            }

            if state.tab == EditorTab::History {
                if state.history_count() > 0 && pt_in_rect(state.clear_btn, x, y) {
                    if let Ok(mut guard) = state.shared.lock() {
                        guard.history.clear();
                        guard.active_history_idx = None;
                    }
                    state.scroll_y = 0;
                    InvalidateRect(hwnd, null(), 0);
                    return 0;
                }

                if y >= state.list_top() {
                    for hit in state.compute_history_hits() {
                        if pt_in_rect(hit.copy_rect, x, y) {
                            let entry_text = state
                                .shared
                                .lock()
                                .ok()
                                .and_then(|g| g.history.get(hit.idx).map(|e| e.text.clone()));
                            if let Some(txt) = entry_text {
                                if set_clipboard_text(&txt).is_ok() {
                                    state.flash_copied(hwnd);
                                }
                            }
                            return 0;
                        }
                        if pt_in_rect(hit.row_rect, x, y) {
                            let loaded = state.shared.lock().ok().and_then(|mut g| {
                                let txt = g.history.get(hit.idx)?.text.clone();
                                g.text = txt.clone();
                                g.active_history_idx = Some(hit.idx);
                                Some(txt)
                            });
                            if let Some(txt) = loaded {
                                let _ = set_clipboard_text(&txt);
                                state.original_text = txt.clone();
                                let wide = to_wide(&normalize_crlf(&txt));
                                SendMessageW(
                                    state.main_edit,
                                    WM_SETTEXT,
                                    0,
                                    wide.as_ptr() as isize,
                                );
                                state.switch_to_text_tab(hwnd);
                                state.flash_copied(hwnd);
                            }
                            return 0;
                        }
                    }
                }
            }
            0
        },
        WM_TIMER => unsafe {
            if wparam == TIMER_COPIED_FLASH {
                KillTimer(hwnd, TIMER_COPIED_FLASH);
                state.copied_flash = false;
                InvalidateRect(hwnd, null(), 0);
            }
            0
        },
        WM_ACTIVATE => {
            if (wparam & 0xFFFF) != 0 {
                state.refresh_accent();
                unsafe {
                    InvalidateRect(hwnd, null(), 0);
                }
            }
            0
        }
        WM_CTLCOLOREDIT => {
            let hdc = wparam as HDC;
            unsafe {
                SetTextColor(hdc, TEXT_WHITE);
                SetBkColor(hdc, BG_CARD);
            }
            state.bg_card_brush as isize
        }
        WM_USER_SYNC_AND_FIT => {
            state.copied_flash = false;
            state.refresh_accent();
            state.tab = EditorTab::Text;
            unsafe {
                ShowWindow(state.main_edit, SW_SHOW);
            }
            sync_and_fit_window(hwnd, state);
            0
        }
        WM_USER_SHOW => unsafe {
            state.refresh_accent();
            let was_iconic = IsIconic(hwnd) != 0;
            ShowWindow(hwnd, SW_RESTORE);
            if was_iconic && state.tab == EditorTab::Text {
                sync_and_fit_window(hwnd, state);
            }
            ShowWindow(hwnd, SW_SHOW);
            SetForegroundWindow(hwnd);
            if state.tab == EditorTab::Text {
                SetFocus(state.main_edit);
            } else {
                SetFocus(hwnd);
            }
            InvalidateRect(hwnd, null(), 0);
            0
        },
        WM_CLOSE => unsafe {
            state.commit_edits_if_modified();
            ShowWindow(hwnd, SW_HIDE);
            0
        },
        WM_PAINT => unsafe {
            paint_editor(hwnd, state);
            0
        },
        WM_DESTROY => 0,
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

unsafe fn paint_editor(hwnd: HWND, state: &EditorState) {
    let accent = state.accent_color;
    let accent_tint = AppSettings::tint_on_dark(accent);
    let (history_snapshot, active_idx) = state
        .shared
        .lock()
        .map(|g| (g.history.clone(), g.active_history_idx))
        .unwrap_or_else(|_| (Vec::new(), None));
    let hist_count = history_snapshot.len();

    unsafe {
        let mut ps: PAINTSTRUCT = std::mem::zeroed();
        let hdc = BeginPaint(hwnd, &mut ps);
        if hdc.is_null() {
            return;
        }

        let w = state.client_w.max(1);
        let h = state.client_h.max(1);
        let mem_dc = CreateCompatibleDC(hdc);
        let bmp = CreateCompatibleBitmap(hdc, w, h);
        let old_bmp = SelectObject(mem_dc, bmp);

        let full = RECT {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        };
        FillRect(mem_dc, &full, state.bg_window_brush);

        let icon_font = font_or_default(state.font_icon);
        let rad = state.px(6);

        // Paint body first so header mask cleanly clips scrolled history cards.
        if state.tab == EditorTab::Text {
            let card = state.editor_card_rect();
            draw_rounded_box(mem_dc, card, BG_CARD, BORDER_SUBTLE, state.px(8));
        } else if history_snapshot.is_empty() {
            let empty_r = RECT {
                left: state.px(20),
                top: state.list_top() + state.px(16),
                right: w - state.px(20),
                bottom: h - state.px(20),
            };
            draw_text_in_rect(
                mem_dc,
                empty_r,
                "No OCR history yet — capture text to populate history",
                font_or_default(state.font_regular),
                TEXT_MUTED,
                DT_CENTER,
            );
        } else {
            let hits = state.compute_history_hits();
            for hit in hits {
                let Some(entry) = history_snapshot.get(hit.idx) else {
                    continue;
                };
                let is_active = active_idx == Some(hit.idx);
                let row_hot = pt_in_rect(hit.row_rect, state.hover_x, state.hover_y);
                let copy_hot = pt_in_rect(hit.copy_rect, state.hover_x, state.hover_y);

                draw_rounded_box(
                    mem_dc,
                    hit.row_rect,
                    if row_hot { BG_PILL } else { BG_CARD },
                    if is_active || row_hot {
                        BORDER_LIGHT
                    } else {
                        BORDER_SUBTLE
                    },
                    state.px(7),
                );

                if is_active {
                    let bar = RECT {
                        left: hit.row_rect.left + state.px(3),
                        top: hit.row_rect.top + state.px(9),
                        right: hit.row_rect.left + state.px(5),
                        bottom: hit.row_rect.bottom - state.px(9),
                    };
                    let ab = CreateSolidBrush(accent);
                    FillRect(mem_dc, &bar, ab);
                    DeleteObject(ab);
                }

                let text_l = hit.row_rect.left + state.px(12);
                let text_r = hit.copy_rect.left - state.px(10);

                let preview = format_history_preview(&entry.text);
                let prev_rect = RECT {
                    left: text_l,
                    top: hit.row_rect.top + state.px(7),
                    right: text_r,
                    bottom: hit.row_rect.top + state.px(27),
                };
                draw_ellipsis_text(
                    mem_dc,
                    prev_rect,
                    &preview,
                    font_or_default(state.font_regular),
                    TEXT_WHITE,
                );

                let meta = format_entry_meta(entry);
                let meta_rect = RECT {
                    left: text_l,
                    top: hit.row_rect.top + state.px(29),
                    right: text_r,
                    bottom: hit.row_rect.bottom - state.px(7),
                };
                draw_ellipsis_text(
                    mem_dc,
                    meta_rect,
                    &meta,
                    font_or_default(state.font_small),
                    TEXT_MUTED,
                );

                if copy_hot || row_hot {
                    draw_rounded_box(
                        mem_dc,
                        hit.copy_rect,
                        if copy_hot { BTN_HOVER } else { BTN_IDLE },
                        if copy_hot { accent } else { BORDER_SUBTLE },
                        state.px(5),
                    );
                }
                draw_text_in_rect(
                    mem_dc,
                    hit.copy_rect,
                    GLYPH_COPY,
                    icon_font,
                    if copy_hot { TEXT_WHITE } else { TEXT_MUTED },
                    DT_CENTER,
                );
            }

            let max_sc = state.max_history_scroll();
            if max_sc > 0 {
                let top = state.list_top();
                let track_h = (h - top - state.px(10)).max(24);
                let content_h = track_h + max_sc;
                let thumb_h = ((track_h as f32 * track_h as f32) / content_h as f32)
                    .round()
                    .clamp(state.px(22) as f32, track_h as f32) as i32;
                let thumb_y = top
                    + ((state.scroll_y as f32 / max_sc as f32) * (track_h - thumb_h) as f32)
                        .round() as i32;
                let thumb = RECT {
                    left: w - state.px(7),
                    top: thumb_y,
                    right: w - state.px(3),
                    bottom: thumb_y + thumb_h,
                };
                draw_rounded_box(mem_dc, thumb, SCROLL_THUMB, SCROLL_THUMB, state.px(2));
            }
        }

        // Top header mask + hairline divider.
        let hdr_rect = RECT {
            left: 0,
            top: 0,
            right: w,
            bottom: state.header_h(),
        };
        FillRect(mem_dc, &hdr_rect, state.bg_window_brush);
        let div = RECT {
            left: 0,
            top: state.header_h() - 1,
            right: w,
            bottom: state.header_h(),
        };
        let div_br = CreateSolidBrush(BORDER_SUBTLE);
        FillRect(mem_dc, &div, div_br);
        DeleteObject(div_br);

        // Segmented `Text` / `History` tab control.
        draw_rounded_box(mem_dc, state.tab_track, INPUT_BG, BORDER_SUBTLE, state.px(7));

        let text_active = state.tab == EditorTab::Text;
        let text_hot = pt_in_rect(state.tab_text_btn, state.hover_x, state.hover_y);
        if text_active {
            draw_rounded_box(mem_dc, state.tab_text_btn, accent_tint, accent, state.px(5));
        } else if text_hot {
            draw_rounded_box(mem_dc, state.tab_text_btn, BG_PILL, BG_PILL, state.px(5));
        }
        draw_text_in_rect(
            mem_dc,
            state.tab_text_btn,
            "Text",
            font_or_default(state.font_title),
            if text_active || text_hot {
                TEXT_WHITE
            } else {
                TEXT_MUTED
            },
            DT_CENTER,
        );

        let hist_active = state.tab == EditorTab::History;
        let hist_hot = pt_in_rect(state.tab_history_btn, state.hover_x, state.hover_y);
        if hist_active {
            draw_rounded_box(
                mem_dc,
                state.tab_history_btn,
                accent_tint,
                accent,
                state.px(5),
            );
        } else if hist_hot {
            draw_rounded_box(mem_dc, state.tab_history_btn, BG_PILL, BG_PILL, state.px(5));
        }
        let hist_lbl = if hist_count > 0 {
            format!("History ({hist_count})")
        } else {
            "History".to_string()
        };
        draw_text_in_rect(
            mem_dc,
            state.tab_history_btn,
            &hist_lbl,
            font_or_default(state.font_title),
            if hist_active || hist_hot {
                TEXT_WHITE
            } else {
                TEXT_MUTED
            },
            DT_CENTER,
        );

        if state.copied_flash {
            let status_r = RECT {
                left: state.tab_track.right + state.px(10),
                top: state.px(8),
                right: (if state.tab == EditorTab::History {
                    state.clear_btn.left
                } else {
                    state.copy_btn.left
                }) - state.px(8),
                bottom: state.px(34),
            };
            if status_r.right > status_r.left + state.px(36) {
                draw_text_in_rect(
                    mem_dc,
                    status_r,
                    "Copied",
                    font_or_default(state.font_small),
                    accent,
                    DT_LEFT,
                );
            }
        }

        if state.tab == EditorTab::Text {
            let copy_hot = pt_in_rect(state.copy_btn, state.hover_x, state.hover_y);
            if copy_hot {
                draw_rounded_box(mem_dc, state.copy_btn, BTN_HOVER, BTN_HOVER, rad);
            }
            draw_text_in_rect(
                mem_dc,
                state.copy_btn,
                GLYPH_COPY,
                icon_font,
                if copy_hot { TEXT_WHITE } else { TEXT_MUTED },
                DT_CENTER,
            );
        } else if hist_count > 0 {
            let clr_hot = pt_in_rect(state.clear_btn, state.hover_x, state.hover_y);
            draw_rounded_box(
                mem_dc,
                state.clear_btn,
                if clr_hot { BTN_HOVER } else { BTN_IDLE },
                if clr_hot { BORDER_LIGHT } else { BORDER_SUBTLE },
                rad,
            );
            draw_text_in_rect(
                mem_dc,
                state.clear_btn,
                "Clear",
                font_or_default(state.font_small),
                if clr_hot { CLEAR_HOVER_TEXT } else { TEXT_MUTED },
                DT_CENTER,
            );
        }

        let min_hot = pt_in_rect(state.min_btn, state.hover_x, state.hover_y);
        if min_hot {
            draw_rounded_box(mem_dc, state.min_btn, BTN_HOVER, BTN_HOVER, rad);
        }
        draw_text_in_rect(
            mem_dc,
            state.min_btn,
            GLYPH_MINIMIZE,
            icon_font,
            if min_hot { TEXT_WHITE } else { TEXT_MUTED },
            DT_CENTER,
        );

        let close_hot = pt_in_rect(state.close_btn, state.hover_x, state.hover_y);
        if close_hot {
            draw_rounded_box(mem_dc, state.close_btn, CLOSE_HOVER, CLOSE_HOVER, rad);
        }
        draw_text_in_rect(
            mem_dc,
            state.close_btn,
            GLYPH_CLOSE,
            icon_font,
            if close_hot { TEXT_WHITE } else { TEXT_MUTED },
            DT_CENTER,
        );

        BitBlt(hdc, 0, 0, w, h, mem_dc, 0, 0, SRCCOPY);
        SelectObject(mem_dc, old_bmp);
        DeleteObject(bmp);
        DeleteDC(mem_dc);
        EndPaint(hwnd, &ps);
    }
}

unsafe fn draw_ellipsis_text(dc: HDC, mut rect: RECT, text: &str, font: HGDIOBJ, color: u32) {
    unsafe {
        let old = SelectObject(dc, font);
        SetBkMode(dc, TRANSPARENT as i32);
        SetTextColor(dc, color);
        let wide = to_wide(text);
        DrawTextW(
            dc,
            wide.as_ptr(),
            (wide.len() - 1) as i32,
            &mut rect,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX,
        );
        SelectObject(dc, old);
    }
}

/// Ensure the window is large enough to browse History rows comfortably if it was sized for a tiny grab.
fn ensure_min_history_size(hwnd: HWND, state: &mut EditorState) {
    let min_w = state.px(440);
    let min_h = state.px(340);
    if state.client_w >= min_w && state.client_h >= min_h {
        return;
    }
    unsafe {
        let mut work = RECT {
            left: 0,
            top: 0,
            right: GetSystemMetrics(SM_CXSCREEN),
            bottom: GetSystemMetrics(SM_CYSCREEN),
        };
        SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut work as *mut RECT).cast(), 0);
        let work_w = (work.right - work.left).max(400);
        let work_h = (work.bottom - work.top).max(300);
        let target_w = state.client_w.max(min_w).min(work_w);
        let target_h = state.client_h.max(min_h).min(work_h);
        let x = work.left + (work_w - target_w) / 2;
        let y = work.top + (work_h - target_h) / 2;
        SetWindowPos(
            hwnd,
            null_mut(),
            x,
            y,
            target_w,
            target_h,
            SWP_NOZORDER | SWP_NOACTIVATE,
        );
        state.layout_child(target_w, target_h);
    }
}

/// Measure exact text bounds, shrink font smoothly if huge, resize the window snugly,
/// and sync the `EDIT` control inside the elevated card.
fn sync_and_fit_window(hwnd: HWND, state: &mut EditorState) {
    let text = state
        .shared
        .lock()
        .map(|g| g.text.clone())
        .unwrap_or_default();
    state.original_text = text.clone();

    unsafe {
        let mut work = RECT {
            left: 0,
            top: 0,
            right: GetSystemMetrics(SM_CXSCREEN),
            bottom: GetSystemMetrics(SM_CYSCREEN),
        };
        SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut work as *mut RECT).cast(), 0);
        let work_w = (work.right - work.left).max(400);
        let work_h = (work.bottom - work.top).max(300);

        let pad_x = state.px(24);
        let pad_v = state.px(42);
        let header_h = state.header_h();
        let max_client_w = ((work_w * 72) / 100).min(state.px(880));
        let max_client_h = (work_h * 75) / 100;
        let max_text_w = (max_client_w - pad_x * 2).max(240);
        let max_text_h = (max_client_h - header_h - pad_v).max(100);

        let display = if text.is_empty() { " " } else { text.as_str() };
        let wide_measure = to_wide(&normalize_crlf(display));

        let hdc = GetDC(hwnd);
        let mut chosen_font = create_ui_font(state.px(14), 400);
        let mut fit_w = state.px(320);
        let mut fit_h = state.px(90);

        if !hdc.is_null() {
            for logical_pt in [14, 13, 11, 10] {
                let candidate = create_ui_font(state.px(logical_pt), 400);
                let old_f = SelectObject(hdc, candidate as HGDIOBJ);
                let mut rc = RECT {
                    left: 0,
                    top: 0,
                    right: max_text_w,
                    bottom: 0,
                };
                DrawTextW(
                    hdc,
                    wide_measure.as_ptr(),
                    (wide_measure.len() - 1) as i32,
                    &mut rc,
                    DT_CALCRECT | DT_WORDBREAK | DT_NOPREFIX,
                );
                SelectObject(hdc, old_f);

                fit_w = (rc.right + state.px(16)).clamp(state.px(300), max_text_w);
                fit_h = (rc.bottom + state.px(10)).clamp(state.px(56), max_text_h);

                if !chosen_font.is_null() {
                    DeleteObject(chosen_font);
                }
                chosen_font = candidate;

                if rc.bottom <= max_text_h {
                    break;
                }
            }
            ReleaseDC(hwnd, hdc);
        }

        if !state.font.is_null() {
            DeleteObject(state.font);
        }
        state.font = chosen_font;
        SendMessageW(state.main_edit, WM_SETFONT, state.font as usize, 1);

        let wide_edit = to_wide(&normalize_crlf(&text));
        SendMessageW(state.main_edit, WM_SETTEXT, 0, wide_edit.as_ptr() as isize);

        let target_client_w = (fit_w + pad_x * 2).clamp(state.px(340), max_client_w);
        let target_client_h = (fit_h + header_h + pad_v).clamp(state.px(136), max_client_h);
        let x = work.left + (work_w - target_client_w) / 2;
        let y = work.top + (work_h - target_client_h) / 2;

        SetWindowPos(
            hwnd,
            null_mut(),
            x,
            y,
            target_client_w,
            target_client_h,
            SWP_NOZORDER | SWP_NOACTIVATE,
        );
        state.layout_child(target_client_w, target_client_h);
        InvalidateRect(hwnd, null(), 0);
    }
}

fn format_history_preview(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if !out.is_empty() {
            out.push_str(" - ");
        }
        out.push_str(line);
        if out.chars().count() >= 140 {
            break;
        }
    }
    if out.is_empty() {
        "(empty)".to_string()
    } else {
        out
    }
}

fn format_entry_meta(entry: &HistoryEntry) -> String {
    let secs = entry.captured_at.elapsed().as_secs();
    let age = if secs < 60 {
        "Just now".to_string()
    } else if secs < 3600 {
        format!("{}m ago", secs / 60)
    } else if secs < 86_400 {
        format!("{}h ago", secs / 3600)
    } else {
        format!("{}d ago", secs / 86_400)
    };
    let lines = entry.text.lines().count().max(1);
    let chars = entry.text.chars().count();
    if lines > 1 {
        format!("{age} - {lines} lines - {chars} chars")
    } else {
        format!("{age} - {chars} chars")
    }
}

fn read_edit_text(edit: HWND) -> String {
    unsafe {
        let len = SendMessageW(edit, WM_GETTEXTLENGTH, 0, 0);
        if len <= 0 {
            return String::new();
        }
        let mut buf = vec![0u16; (len as usize) + 1];
        let copied = SendMessageW(edit, WM_GETTEXT, buf.len(), buf.as_mut_ptr() as isize);
        if copied <= 0 {
            return String::new();
        }
        String::from_utf16_lossy(&buf[..copied as usize]).replace("\r\n", "\n")
    }
}

unsafe fn create_ui_font(height_px: i32, weight: i32) -> HFONT {
    let face = to_wide("Segoe UI");
    unsafe {
        CreateFontW(
            -height_px,
            0,
            0,
            0,
            weight,
            0,
            0,
            0,
            1,
            0,
            0,
            5,
            0,
            face.as_ptr(),
        )
    }
}

fn pt_in_rect(r: RECT, x: i32, y: i32) -> bool {
    x >= r.left && x < r.right && y >= r.top && y < r.bottom
}

fn normalize_crlf(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    let mut prev_cr = false;
    for ch in s.chars() {
        if ch == '\n' && !prev_cr {
            out.push('\r');
        }
        out.push(ch);
        prev_cr = ch == '\r';
    }
    out
}