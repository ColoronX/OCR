//! Native Win32 Windows 11 PowerToys Fluent–style fullscreen selection overlay
//! with searchable language dropdown, 7 clean DPI-scaled icons
//! (`1-Line`, `URL`, `Code`, `Table`, `HD`, `Settings`, `Close`),
//! and cursor-anchored mouse scroll-wheel zoom.
//!
//! Icons are glyphs from the "Segoe Fluent Icons" font (Windows 11), falling back to
//! "Segoe MDL2 Assets" (Windows 10). Same look as PowerToys, one character per icon.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{copy_nonoverlapping, null, null_mut};
use std::sync::{Mutex, Once};
use std::time::Instant;

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, COLORONCOLOR, CreateCompatibleBitmap, CreateCompatibleDC,
    CreateDIBSection, CreateFontW, CreateSolidBrush, DEFAULT_GUI_FONT, DIB_RGB_COLORS, DT_CENTER,
    DT_LEFT, DeleteDC, DeleteObject, EndPaint, FillRect, GetDC, GetStockObject, HBITMAP, HDC,
    HFONT, HGDIOBJ, InvalidateRect, PAINTSTRUCT, ReleaseDC, SRCCOPY, SelectObject,
    SetStretchBltMode, StretchBlt, UpdateWindow,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::HiDpi::GetDpiForWindow;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    ReleaseCapture, SetCapture, SetFocus, VK_BACK, VK_DOWN, VK_ESCAPE, VK_RETURN, VK_UP,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CS_HREDRAW, CS_VREDRAW, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
    GWLP_USERDATA, GetMessageW, GetSystemMetrics, GetWindowLongPtrW, IDC_CROSS, IDC_HAND,
    IDC_SIZEALL, LoadCursorW, MSG, RegisterClassExW, SM_CXSCREEN, SW_SHOW, SetCursor,
    SetForegroundWindow, SetWindowLongPtrW, ShowWindow, TranslateMessage, WM_CANCELMODE, WM_CHAR,
    WM_DESTROY, WM_ERASEBKGND, WM_KEYDOWN, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE,
    WM_MOUSEWHEEL, WM_PAINT, WM_RBUTTONDOWN, WM_SETCURSOR, WNDCLASSEXW, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_POPUP,
};

use crate::capture::{CropRect, ScreenCapture, top_down_bmi};
use crate::gfx::{
    create_icon_font, draw_alternating_dashed_frame, draw_rounded_box, draw_text_in_rect, to_wide,
};
use crate::settings::{AppSettings, FormatMode, LangChoice};
use crate::zoom::ZoomViewport;

const MIN_SELECTION_PX: i32 = 6;
const MAX_SEARCH_CHARS: usize = 20;

// ShareX-style dark toolbar palette (`0x00BBGGRR`) with configurable accent & selection colors.
const BAR_BG: u32 = 0x001B_1818;
const BAR_BORDER: u32 = 0x0036_3030;
const TILE_BG: u32 = 0x002B_2626;
const TILE_BORDER: u32 = 0x003D_3636;
const TILE_HOVER_BG: u32 = 0x0038_3232;
const TILE_HOVER_BORDER: u32 = 0x0052_4A4A;
const SEP_COLOR: u32 = 0x0034_2E2E;
const GRIP_DOT: u32 = 0x00A8_A0A0;
const GRIP_DOT_HOT: u32 = 0x00F6_F4F4;
const DROPDOWN_BG: u32 = 0x002B_2626;
const DROPDOWN_HOVER: u32 = 0x0038_3232;
const DROPDOWN_BORDER: u32 = 0x003D_3636;
const SEARCH_BG: u32 = 0x0015_1313;
const ICON_IDLE: u32 = 0x00E8_E6E6;
const ICON_DISABLED: u32 = 0x006D_6262;
const ACTIVE_DARK_FG: u32 = 0x0014_1414;
const RAW_AMBER: u32 = 0x002B_A8F5;
const RAW_TINT: u32 = 0x0018_3448;
const TEXT_WHITE: u32 = 0x00F6_F4F4;
const TEXT_MUTED: u32 = 0x00A3_9898;
const CLOSE_HOVER: u32 = 0x002B_23C4;

// Segoe Fluent Icons / Segoe MDL2 Assets codepoints.
// Browse the full set in Character Map (pick "Segoe Fluent Icons") to swap any of these.
const GLYPH_SINGLE_LINE: char = '\u{E8E4}'; // AlignLeft
const GLYPH_URL: char = '\u{E71B}'; // Link
const GLYPH_TABLE: char = '\u{E80A}'; // GridView
const GLYPH_CODE: char = '\u{E943}'; // Code
const GLYPH_SETTINGS: char = '\u{E713}'; // Settings
const GLYPH_CLOSE: char = '\u{E711}'; // Cancel
const GLYPH_SEARCH: char = '\u{E721}'; // Search
const GLYPH_CHEVRON_DOWN: char = '\u{E70D}'; // ChevronDown

static REGISTER_CLASS: Once = Once::new();
static SAVED_BAR_OFFSET: Mutex<(i32, i32)> = Mutex::new((0, 0));

#[derive(Debug, Clone)]
pub struct OverlayResult {
    pub selection: Option<CropRect>,
    pub zoom: f32,
    pub settings: AppSettings,
    pub settings_changed: bool,
    pub open_manager_requested: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenMenu {
    None,
    Language,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiAction {
    ToggleLangMenu,
    SelectChoice(LangChoice),
    ToggleSingleLine,
    ToggleUrl,
    ToggleCode,
    ToggleTable,
    ToggleHd,
    ToggleParsing,
    OpenManager,
    Close,
}

#[derive(Clone, Copy)]
struct UiButton {
    rect: RECT,
    action: UiAction,
    active: bool,
    highlighted: bool,
}

struct GdiSurface {
    dc: HDC,
    bmp: HBITMAP,
    old: HGDIOBJ,
}

impl GdiSurface {
    unsafe fn from_bgra(ref_dc: HDC, width: i32, height: i32, pixels: &[u8]) -> Result<Self, String> {
        unsafe {
            let dc = CreateCompatibleDC(ref_dc);
            if dc.is_null() {
                return Err("CreateCompatibleDC failed".to_string());
            }
            let bmi = top_down_bmi(width, height);
            let mut bits: *mut c_void = null_mut();
            let bmp = CreateDIBSection(dc, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
            if bmp.is_null() || bits.is_null() {
                DeleteDC(dc);
                return Err("CreateDIBSection for overlay surface failed".to_string());
            }
            let old = SelectObject(dc, bmp);
            copy_nonoverlapping(pixels.as_ptr(), bits.cast::<u8>(), pixels.len());
            Ok(Self { dc, bmp, old })
        }
    }

    unsafe fn backbuffer(ref_dc: HDC, width: i32, height: i32) -> Result<Self, String> {
        unsafe {
            let dc = CreateCompatibleDC(ref_dc);
            if dc.is_null() {
                return Err("CreateCompatibleDC(backbuffer) failed".to_string());
            }
            let bmp = CreateCompatibleBitmap(ref_dc, width, height);
            if bmp.is_null() {
                DeleteDC(dc);
                return Err("CreateCompatibleBitmap failed".to_string());
            }
            let old = SelectObject(dc, bmp);
            Ok(Self { dc, bmp, old })
        }
    }
}

impl Drop for GdiSurface {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.dc, self.old);
            DeleteObject(self.bmp);
            DeleteDC(self.dc);
        }
    }
}

struct OverlayFont {
    hfont: HFONT,
}

impl OverlayFont {
    unsafe fn new(height_px: i32, semibold: bool) -> Self {
        let face = to_wide("Segoe UI");
        let weight = if semibold { 600 } else { 400 };
        let hfont = unsafe {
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
        };
        Self { hfont }
    }

    /// Segoe Fluent Icons / Segoe MDL2 Assets (null handle falls back to the GUI font).
    unsafe fn icon(ref_dc: HDC, height_px: i32) -> Self {
        Self {
            hfont: unsafe { create_icon_font(ref_dc, height_px) },
        }
    }

    fn handle(&self) -> HGDIOBJ {
        if self.hfont.is_null() {
            unsafe { GetStockObject(DEFAULT_GUI_FONT) }
        } else {
            self.hfont
        }
    }
}

impl Drop for OverlayFont {
    fn drop(&mut self) {
        if !self.hfont.is_null() {
            unsafe {
                DeleteObject(self.hfont);
            }
        }
    }
}

struct ToolbarLayout {
    bar_rect: RECT,
    grip_rect: RECT,
    separators: [i32; 4],
    default_bar_x: i32,
    default_bar_y: i32,
    popover_rect: Option<RECT>,
    search_rect: Option<RECT>,
    empty_search: bool,
    buttons: Vec<UiButton>,
}

struct OverlayState {
    vp: ZoomViewport,
    dpi_scale: f32,
    primary_center_x: i32,
    primary_top_y: i32,
    bar_offset_x: i32,
    bar_offset_y: i32,
    dragging_bar: bool,
    bar_drag_start_x: i32,
    bar_drag_start_y: i32,
    bar_drag_orig_ox: i32,
    bar_drag_orig_oy: i32,
    last_grip_click: Option<Instant>,
    bright: GdiSurface,
    back: GdiSurface,
    font_small: OverlayFont,
    font_regular: OverlayFont,
    font_semibold: OverlayFont,
    font_icon: OverlayFont,
    font_icon_small: OverlayFont,
    settings: AppSettings,
    vl_label: String,
    hd_available: bool,
    open_menu: OpenMenu,
    search_query: String,
    lang_cursor: usize,
    settings_changed: bool,
    open_manager_requested: bool,
    hover_x: i32,
    hover_y: i32,
    dragging: bool,
    start_dx: f32,
    start_dy: f32,
    curr_dx: f32,
    curr_dy: f32,
    finished: bool,
    selection: Option<CropRect>,
}

impl OverlayState {
    fn px(&self, logical: i32) -> i32 {
        (logical as f32 * self.dpi_scale).round() as i32
    }

    fn current_rect(&self) -> Option<CropRect> {
        if !self.dragging {
            return None;
        }
        let x0 = (self.start_dx.min(self.curr_dx).floor() as i32).clamp(0, self.vp.width);
        let y0 = (self.start_dy.min(self.curr_dy).floor() as i32).clamp(0, self.vp.height);
        let x1 = (self.start_dx.max(self.curr_dx).ceil() as i32).clamp(0, self.vp.width);
        let y1 = (self.start_dy.max(self.curr_dy).ceil() as i32).clamp(0, self.vp.height);
        let w = x1 - x0;
        let h = y1 - y0;
        (w >= 2 && h >= 2).then_some(CropRect {
            x: x0,
            y: y0,
            width: w,
            height: h,
        })
    }

    fn compute_toolbar(&self) -> ToolbarLayout {
        let pad_x = self.px(6);
        let pad_y = self.px(5);
        let grip_w = self.px(18);
        let sep_w = self.px(9);
        let btn_h = self.px(32);
        let lang_w = self.px(156);
        let icon_w = self.px(32);
        let icon_gap = self.px(4);

        let total_w = pad_x * 2 + grip_w + lang_w + icon_w * 7 + icon_gap * 4 + sep_w * 4;
        let bar_h = btn_h + pad_y * 2;
        let margin = self.px(8);

        let default_bar_x = (self.primary_center_x - total_w / 2)
            .clamp(margin, (self.vp.width - total_w - margin).max(margin));
        let default_bar_y = (self.primary_top_y + self.px(14))
            .clamp(margin, (self.vp.height - bar_h - margin).max(margin));

        let bar_x = (default_bar_x + self.bar_offset_x)
            .clamp(margin, (self.vp.width - total_w - margin).max(margin));
        let bar_y = (default_bar_y + self.bar_offset_y)
            .clamp(margin, (self.vp.height - bar_h - margin).max(margin));

        let bar_rect = RECT {
            left: bar_x,
            top: bar_y,
            right: bar_x + total_w,
            bottom: bar_y + bar_h,
        };

        let cy = bar_y + pad_y;
        let mut cx = bar_x + pad_x;

        let grip_rect = RECT {
            left: bar_x,
            top: bar_y,
            right: cx + grip_w + sep_w / 2,
            bottom: bar_y + bar_h,
        };
        cx += grip_w;
        let sep0 = cx + sep_w / 2;
        cx += sep_w;

        let mut buttons = Vec::with_capacity(22);
        let lang_left = cx;
        buttons.push(UiButton {
            rect: RECT {
                left: lang_left,
                top: cy,
                right: lang_left + lang_w,
                bottom: cy + btn_h,
            },
            action: UiAction::ToggleLangMenu,
            active: self.open_menu == OpenMenu::Language,
            highlighted: false,
        });
        cx += lang_w;
        let sep1 = cx + sep_w / 2;
        cx += sep_w;

        buttons.push(UiButton {
            rect: RECT {
                left: cx,
                top: cy,
                right: cx + icon_w,
                bottom: cy + btn_h,
            },
            action: UiAction::ToggleSingleLine,
            active: self.settings.parsing_enabled
                && self.settings.format == FormatMode::SingleLine,
            highlighted: false,
        });
        cx += icon_w + icon_gap;

        buttons.push(UiButton {
            rect: RECT {
                left: cx,
                top: cy,
                right: cx + icon_w,
                bottom: cy + btn_h,
            },
            action: UiAction::ToggleUrl,
            active: self.settings.parsing_enabled && self.settings.format == FormatMode::Url,
            highlighted: false,
        });
        cx += icon_w + icon_gap;

        buttons.push(UiButton {
            rect: RECT {
                left: cx,
                top: cy,
                right: cx + icon_w,
                bottom: cy + btn_h,
            },
            action: UiAction::ToggleCode,
            active: self.settings.parsing_enabled && self.settings.format == FormatMode::Code,
            highlighted: false,
        });
        cx += icon_w + icon_gap;

        buttons.push(UiButton {
            rect: RECT {
                left: cx,
                top: cy,
                right: cx + icon_w,
                bottom: cy + btn_h,
            },
            action: UiAction::ToggleTable,
            active: self.settings.parsing_enabled
                && matches!(self.settings.format, FormatMode::Table | FormatMode::Markdown),
            highlighted: false,
        });
        cx += icon_w;
        let sep2 = cx + sep_w / 2;
        cx += sep_w;

        buttons.push(UiButton {
            rect: RECT {
                left: cx,
                top: cy,
                right: cx + icon_w,
                bottom: cy + btn_h,
            },
            action: UiAction::ToggleHd,
            active: self.hd_available && self.settings.hd_mode,
            highlighted: false,
        });
        cx += icon_w;
        let sep3 = cx + sep_w / 2;
        cx += sep_w;

        buttons.push(UiButton {
            rect: RECT {
                left: cx,
                top: cy,
                right: cx + icon_w,
                bottom: cy + btn_h,
            },
            action: UiAction::OpenManager,
            active: false,
            highlighted: false,
        });
        cx += icon_w + icon_gap;

        buttons.push(UiButton {
            rect: RECT {
                left: cx,
                top: cy,
                right: cx + icon_w,
                bottom: cy + btn_h,
            },
            action: UiAction::Close,
            active: false,
            highlighted: false,
        });

        let mut search_rect = None;
        let mut empty_search = false;

        let popover_rect = match self.open_menu {
            OpenMenu::None => None,
            OpenMenu::Language => {
                let choices = self.settings.filter_language_choices(&self.search_query);
                empty_search = choices.is_empty();
                let active_choice = self.settings.active_choice();

                let pop_pad_x = self.px(8);
                let pop_pad_y = self.px(8);
                let search_h = self.px(30);
                let row_h = self.px(30);
                let pw = lang_w + pop_pad_x * 2;
                let list_rows = choices.len().max(1) as i32;
                let ph = pop_pad_y * 2 + search_h + self.px(6) + row_h * list_rows;
                let pop_x = (lang_left - pop_pad_x)
                    .clamp(margin, (self.vp.width - pw - margin).max(margin));
                let below_y = bar_rect.bottom + self.px(6);
                let pop_y = if below_y + ph <= self.vp.height - margin {
                    below_y
                } else {
                    (bar_rect.top - self.px(6) - ph).max(margin)
                };

                let s_rect = RECT {
                    left: pop_x + pop_pad_x,
                    top: pop_y + pop_pad_y,
                    right: pop_x + pw - pop_pad_x,
                    bottom: pop_y + pop_pad_y + search_h,
                };
                search_rect = Some(s_rect);

                let list_top = s_rect.bottom + self.px(6);
                let clamped_cursor = self.lang_cursor.min(choices.len().saturating_sub(1));

                for (i, choice) in choices.into_iter().enumerate() {
                    let ry = list_top + i as i32 * row_h;
                    buttons.push(UiButton {
                        rect: RECT {
                            left: pop_x + pop_pad_x,
                            top: ry,
                            right: pop_x + pw - pop_pad_x,
                            bottom: ry + row_h - self.px(2),
                        },
                        action: UiAction::SelectChoice(choice),
                        active: choice == active_choice,
                        highlighted: i == clamped_cursor && !self.search_query.is_empty(),
                    });
                }

                Some(RECT {
                    left: pop_x,
                    top: pop_y,
                    right: pop_x + pw,
                    bottom: pop_y + ph,
                })
            }
        };

        ToolbarLayout {
            bar_rect,
            grip_rect,
            separators: [sep0, sep1, sep2, sep3],
            default_bar_x,
            default_bar_y,
            popover_rect,
            search_rect,
            empty_search,
            buttons,
        }
    }

    fn set_clamped_bar_offset(&mut self, ox: i32, oy: i32) {
        let layout = self.compute_toolbar();
        let total_w = layout.bar_rect.right - layout.bar_rect.left;
        let bar_h = layout.bar_rect.bottom - layout.bar_rect.top;
        let margin = self.px(8);
        let min_x = margin;
        let max_x = (self.vp.width - total_w - margin).max(margin);
        let min_y = margin;
        let max_y = (self.vp.height - bar_h - margin).max(margin);
        let clamped_x = (layout.default_bar_x + ox).clamp(min_x, max_x);
        let clamped_y = (layout.default_bar_y + oy).clamp(min_y, max_y);
        self.bar_offset_x = clamped_x - layout.default_bar_x;
        self.bar_offset_y = clamped_y - layout.default_bar_y;
    }

    fn hit_test_ui(&self, x: i32, y: i32) -> (bool, Option<UiButton>) {
        let layout = self.compute_toolbar();
        for btn in &layout.buttons {
            if pt_in_rect(btn.rect, x, y) {
                return (true, Some(*btn));
            }
        }
        if pt_in_rect(layout.bar_rect, x, y) {
            return (true, None);
        }
        if let Some(pop) = layout.popover_rect {
            if pt_in_rect(pop, x, y) {
                return (true, None);
            }
        }
        (false, None)
    }

    fn apply_action(&mut self, action: UiAction, hwnd: HWND) {
        match action {
            UiAction::ToggleLangMenu => {
                if self.open_menu == OpenMenu::Language {
                    self.open_menu = OpenMenu::None;
                } else {
                    self.open_menu = OpenMenu::Language;
                    self.search_query.clear();
                    self.lang_cursor = 0;
                }
            }
            UiAction::SelectChoice(choice) => {
                if self.settings.apply_choice(choice) {
                    self.settings_changed = true;
                }
                self.search_query.clear();
                self.lang_cursor = 0;
                self.open_menu = OpenMenu::None;
            }
            UiAction::ToggleSingleLine => {
                self.settings.parsing_enabled = true;
                self.settings.format = if self.settings.format == FormatMode::SingleLine {
                    FormatMode::Auto
                } else {
                    FormatMode::SingleLine
                };
                self.settings_changed = true;
                self.open_menu = OpenMenu::None;
            }
            UiAction::ToggleUrl => {
                self.settings.parsing_enabled = true;
                self.settings.format = if self.settings.format == FormatMode::Url {
                    FormatMode::Auto
                } else {
                    FormatMode::Url
                };
                self.settings_changed = true;
                self.open_menu = OpenMenu::None;
            }
            UiAction::ToggleCode => {
                self.settings.parsing_enabled = true;
                self.settings.format = if self.settings.format == FormatMode::Code {
                    FormatMode::Auto
                } else {
                    FormatMode::Code
                };
                self.settings_changed = true;
                self.open_menu = OpenMenu::None;
            }
            UiAction::ToggleTable => {
                self.settings.parsing_enabled = true;
                let table_fmt = if self.settings.markdown_tables {
                    FormatMode::Markdown
                } else {
                    FormatMode::Table
                };
                self.settings.format =
                    if matches!(self.settings.format, FormatMode::Table | FormatMode::Markdown) {
                        FormatMode::Auto
                    } else {
                        table_fmt
                    };
                self.settings_changed = true;
                self.open_menu = OpenMenu::None;
            }
            UiAction::ToggleHd => {
                if self.hd_available {
                    self.settings.hd_mode = !self.settings.hd_mode;
                    self.settings_changed = true;
                    self.open_menu = OpenMenu::None;
                } else {
                    self.open_manager_requested = true;
                    self.dragging = false;
                    self.selection = None;
                    unsafe {
                        ReleaseCapture();
                        DestroyWindow(hwnd);
                    }
                    return;
                }
            }
            UiAction::ToggleParsing => {
                self.settings.parsing_enabled = !self.settings.parsing_enabled;
                self.settings_changed = true;
            }
            UiAction::OpenManager => {
                self.open_manager_requested = true;
                self.dragging = false;
                self.selection = None;
                unsafe {
                    ReleaseCapture();
                    DestroyWindow(hwnd);
                }
                return;
            }
            UiAction::Close => {
                self.dragging = false;
                self.selection = None;
                unsafe {
                    ReleaseCapture();
                    DestroyWindow(hwnd);
                }
                return;
            }
        }
        unsafe {
            InvalidateRect(hwnd, null(), 0);
        }
    }
}

/// Show the Windows 11 PowerToys Fluent–style fullscreen selection overlay.
pub fn select_region(
    capture: &ScreenCapture,
    initial_settings: AppSettings,
    hd_available: bool,
) -> Result<OverlayResult, String> {
    let class_name = to_wide("OcrOverlayClass");

    unsafe {
        let hinstance = GetModuleHandleW(null());
        REGISTER_CLASS.call_once(|| {
            let wc = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(overlay_wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinstance,
                hIcon: null_mut(),
                hCursor: LoadCursorW(null_mut(), IDC_CROSS),
                hbrBackground: null_mut(),
                lpszMenuName: null(),
                lpszClassName: class_name.as_ptr(),
                hIconSm: null_mut(),
            };
            RegisterClassExW(&wc);
        });

        let title = to_wide("OCR");
        let hwnd = CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
            class_name.as_ptr(),
            title.as_ptr(),
            WS_POPUP,
            capture.origin_x,
            capture.origin_y,
            capture.width,
            capture.height,
            null_mut(),
            null_mut(),
            hinstance,
            null(),
        );
        if hwnd.is_null() {
            return Err("CreateWindowExW failed for overlay".to_string());
        }

        let dpi = GetDpiForWindow(hwnd);
        let dpi_scale = if dpi == 0 {
            1.0
        } else {
            (dpi as f32 / 96.0).clamp(1.0, 3.0)
        };

        let screen_dc = GetDC(null_mut());
        if screen_dc.is_null() {
            DestroyWindow(hwnd);
            return Err("GetDC failed while creating overlay surfaces".to_string());
        }
        let bright = GdiSurface::from_bgra(screen_dc, capture.width, capture.height, &capture.bgra);
        let back = GdiSurface::backbuffer(screen_dc, capture.width, capture.height);
        let font_icon = OverlayFont::icon(screen_dc, (16.0 * dpi_scale).round() as i32);
        let font_icon_small = OverlayFont::icon(screen_dc, (12.0 * dpi_scale).round() as i32);
        ReleaseDC(null_mut(), screen_dc);

        let primary_w = GetSystemMetrics(SM_CXSCREEN).max(640);
        let (saved_ox, saved_oy) = SAVED_BAR_OFFSET.lock().map(|g| *g).unwrap_or((0, 0));
        let vl_label = initial_settings.active_vl_label();
        let mut state = Box::new(OverlayState {
            vp: ZoomViewport::new(
                capture.origin_x,
                capture.origin_y,
                capture.width,
                capture.height,
            ),
            dpi_scale,
            primary_center_x: (-capture.origin_x) + primary_w / 2,
            primary_top_y: (-capture.origin_y).max(0),
            bar_offset_x: saved_ox,
            bar_offset_y: saved_oy,
            dragging_bar: false,
            bar_drag_start_x: 0,
            bar_drag_start_y: 0,
            bar_drag_orig_ox: 0,
            bar_drag_orig_oy: 0,
            last_grip_click: None,
            bright: bright?,
            back: back?,
            font_small: OverlayFont::new((12.0 * dpi_scale).round() as i32, false),
            font_regular: OverlayFont::new((13.5 * dpi_scale).round() as i32, false),
            font_semibold: OverlayFont::new((13.0 * dpi_scale).round() as i32, true),
            font_icon,
            font_icon_small,
            settings: initial_settings,
            vl_label,
            hd_available,
            open_menu: OpenMenu::None,
            search_query: String::new(),
            lang_cursor: 0,
            settings_changed: false,
            open_manager_requested: false,
            hover_x: -1,
            hover_y: -1,
            dragging: false,
            start_dx: 0.0,
            start_dy: 0.0,
            curr_dx: 0.0,
            curr_dy: 0.0,
            finished: false,
            selection: None,
        });
        state.set_clamped_bar_offset(saved_ox, saved_oy);

        let state_ptr: *mut OverlayState = &mut *state;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr as isize);

        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);
        SetForegroundWindow(hwnd);
        SetFocus(hwnd);

        let mut msg: MSG = std::mem::zeroed();
        while !state.finished && GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        Ok(OverlayResult {
            selection: state.selection,
            zoom: state.vp.zoom,
            settings: state.settings.clone(),
            settings_changed: state.settings_changed,
            open_manager_requested: state.open_manager_requested,
        })
    }
}

unsafe extern "system" fn overlay_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let state_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut OverlayState };
    if state_ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let state = unsafe { &mut *state_ptr };

    match msg {
        WM_ERASEBKGND => 1,
        WM_SETCURSOR => unsafe {
            let layout = state.compute_toolbar();
            let (over_ui, btn) = state.hit_test_ui(state.hover_x, state.hover_y);
            let cursor_id = if state.dragging_bar
                || (!state.dragging
                    && btn.is_none()
                    && pt_in_rect(layout.bar_rect, state.hover_x, state.hover_y))
            {
                IDC_SIZEALL
            } else if !state.dragging && over_ui && btn.is_some() {
                IDC_HAND
            } else {
                IDC_CROSS
            };
            SetCursor(LoadCursorW(null_mut(), cursor_id));
            1
        },
        WM_LBUTTONDOWN => {
            let (x, y) = unpack_lparam_xy(lparam);
            state.hover_x = x;
            state.hover_y = y;

            let layout = state.compute_toolbar();
            let (over_ui, btn) = state.hit_test_ui(x, y);
            if over_ui {
                if let Some(b) = btn {
                    state.last_grip_click = None;
                    state.apply_action(b.action, hwnd);
                } else if pt_in_rect(layout.bar_rect, x, y) {
                    let on_grip = pt_in_rect(layout.grip_rect, x, y);
                    let now = Instant::now();
                    if on_grip
                        && state
                            .last_grip_click
                            .is_some_and(|prev| now.duration_since(prev).as_millis() <= 350)
                    {
                        state.last_grip_click = None;
                        state.bar_offset_x = 0;
                        state.bar_offset_y = 0;
                        if let Ok(mut g) = SAVED_BAR_OFFSET.lock() {
                            *g = (0, 0);
                        }
                        unsafe {
                            InvalidateRect(hwnd, null(), 0);
                        }
                        return 0;
                    }
                    state.last_grip_click = on_grip.then_some(now);
                    state.open_menu = OpenMenu::None;
                    state.search_query.clear();
                    state.dragging_bar = true;
                    state.bar_drag_start_x = x;
                    state.bar_drag_start_y = y;
                    state.bar_drag_orig_ox = state.bar_offset_x;
                    state.bar_drag_orig_oy = state.bar_offset_y;
                    unsafe {
                        SetCapture(hwnd);
                        InvalidateRect(hwnd, null(), 0);
                    }
                }
                return 0;
            }

            state.last_grip_click = None;
            state.open_menu = OpenMenu::None;
            state.search_query.clear();
            state.dragging = true;
            let (dx, dy) = state.vp.screen_to_desktop(x, y);
            state.start_dx = dx;
            state.start_dy = dy;
            state.curr_dx = dx;
            state.curr_dy = dy;
            unsafe {
                SetCapture(hwnd);
                InvalidateRect(hwnd, null(), 0);
            }
            0
        }
        WM_MOUSEMOVE => {
            let (x, y) = unpack_lparam_xy(lparam);
            if state.dragging_bar {
                state.hover_x = x;
                state.hover_y = y;
                let nx = state.bar_drag_orig_ox + (x - state.bar_drag_start_x);
                let ny = state.bar_drag_orig_oy + (y - state.bar_drag_start_y);
                if (x - state.bar_drag_start_x).abs() > 3 || (y - state.bar_drag_start_y).abs() > 3
                {
                    state.last_grip_click = None;
                }
                state.set_clamped_bar_offset(nx, ny);
                unsafe {
                    InvalidateRect(hwnd, null(), 0);
                }
                return 0;
            }

            let prev_layout = state.compute_toolbar();
            let prev_grip = pt_in_rect(prev_layout.grip_rect, state.hover_x, state.hover_y);
            let prev_act = state
                .hit_test_ui(state.hover_x, state.hover_y)
                .1
                .map(|b| b.action);
            state.hover_x = x;
            state.hover_y = y;

            if state.dragging {
                let (dx, dy) = state.vp.screen_to_desktop(x, y);
                state.curr_dx = dx;
                state.curr_dy = dy;
                unsafe {
                    InvalidateRect(hwnd, null(), 0);
                }
            } else {
                let curr_grip = pt_in_rect(prev_layout.grip_rect, x, y);
                let curr_act = state.hit_test_ui(x, y).1.map(|b| b.action);
                if curr_act != prev_act || curr_grip != prev_grip {
                    unsafe {
                        InvalidateRect(hwnd, null(), 0);
                    }
                }
            }
            0
        }
        WM_MOUSEWHEEL => {
            let (scr_x, scr_y) = unpack_lparam_xy(lparam);
            let x = (scr_x - state.vp.origin_x).clamp(0, state.vp.width - 1);
            let y = (scr_y - state.vp.origin_y).clamp(0, state.vp.height - 1);
            state.hover_x = x;
            state.hover_y = y;

            let delta = ((wparam >> 16) & 0xFFFF) as i16;
            if state.vp.zoom_at_screen(x, y, delta) {
                if state.dragging {
                    let (dx, dy) = state.vp.screen_to_desktop(x, y);
                    state.curr_dx = dx;
                    state.curr_dy = dy;
                }
                unsafe {
                    InvalidateRect(hwnd, null(), 0);
                }
            }
            0
        }
        WM_LBUTTONUP => {
            if state.dragging_bar {
                state.dragging_bar = false;
                if let Ok(mut g) = SAVED_BAR_OFFSET.lock() {
                    *g = (state.bar_offset_x, state.bar_offset_y);
                }
                unsafe {
                    ReleaseCapture();
                    InvalidateRect(hwnd, null(), 0);
                }
                return 0;
            }
            if state.dragging {
                let (x, y) = unpack_lparam_xy(lparam);
                let (dx, dy) = state.vp.screen_to_desktop(x, y);
                state.curr_dx = dx;
                state.curr_dy = dy;
                let rect = state.current_rect();
                state.dragging = false;
                unsafe {
                    ReleaseCapture();
                }
                if let Some(r) = rect {
                    if r.width >= MIN_SELECTION_PX && r.height >= MIN_SELECTION_PX {
                        state.selection = Some(r);
                    }
                }
                unsafe {
                    DestroyWindow(hwnd);
                }
            }
            0
        }
        WM_CANCELMODE => {
            if state.dragging_bar {
                state.dragging_bar = false;
                unsafe {
                    ReleaseCapture();
                    InvalidateRect(hwnd, null(), 0);
                }
            } else {
                state.apply_action(UiAction::Close, hwnd);
            }
            0
        }
        WM_RBUTTONDOWN => {
            state.apply_action(UiAction::Close, hwnd);
            0
        }
        WM_CHAR => {
            if state.open_menu == OpenMenu::Language {
                if let Some(ch) = char::from_u32(wparam as u32) {
                    if (ch.is_ascii_alphanumeric() || ch == '/' || ch == '-' || ch == ' ')
                        && state.search_query.len() < MAX_SEARCH_CHARS
                    {
                        state.search_query.push(ch);
                        state.lang_cursor = 0;
                        unsafe {
                            InvalidateRect(hwnd, null(), 0);
                        }
                    }
                }
            }
            0
        }
        WM_KEYDOWN => {
            if state.open_menu == OpenMenu::Language {
                if wparam == usize::from(VK_ESCAPE) {
                    if !state.search_query.is_empty() {
                        state.search_query.clear();
                        state.lang_cursor = 0;
                    } else {
                        state.open_menu = OpenMenu::None;
                    }
                    unsafe {
                        InvalidateRect(hwnd, null(), 0);
                    }
                    return 0;
                }
                if wparam == usize::from(VK_BACK) {
                    if state.search_query.pop().is_some() {
                        state.lang_cursor = 0;
                        unsafe {
                            InvalidateRect(hwnd, null(), 0);
                        }
                    }
                    return 0;
                }
                let choices = state.settings.filter_language_choices(&state.search_query);
                if wparam == usize::from(VK_DOWN) && !choices.is_empty() {
                    state.lang_cursor = (state.lang_cursor + 1) % choices.len();
                    unsafe {
                        InvalidateRect(hwnd, null(), 0);
                    }
                    return 0;
                }
                if wparam == usize::from(VK_UP) && !choices.is_empty() {
                    state.lang_cursor = state
                        .lang_cursor
                        .checked_sub(1)
                        .unwrap_or(choices.len() - 1);
                    unsafe {
                        InvalidateRect(hwnd, null(), 0);
                    }
                    return 0;
                }
                if wparam == usize::from(VK_RETURN) {
                    if let Some(&choice) =
                        choices.get(state.lang_cursor.min(choices.len().saturating_sub(1)))
                    {
                        state.apply_action(UiAction::SelectChoice(choice), hwnd);
                    }
                    return 0;
                }
                return 0;
            }

            if wparam == usize::from(VK_ESCAPE) {
                if state.open_menu != OpenMenu::None {
                    state.open_menu = OpenMenu::None;
                    unsafe {
                        InvalidateRect(hwnd, null(), 0);
                    }
                } else {
                    state.apply_action(UiAction::Close, hwnd);
                }
                return 0;
            }
            if wparam == usize::from(b'0') && state.vp.reset() {
                if state.dragging {
                    let (dx, dy) = state.vp.screen_to_desktop(state.hover_x, state.hover_y);
                    state.curr_dx = dx;
                    state.curr_dy = dy;
                }
                unsafe {
                    InvalidateRect(hwnd, null(), 0);
                }
                return 0;
            }
            let action = match wparam {
                k if k == usize::from(b'1') => Some(UiAction::ToggleSingleLine),
                k if k == usize::from(b'2') || k == usize::from(b'U') => Some(UiAction::ToggleUrl),
                k if k == usize::from(b'3') => Some(UiAction::ToggleCode),
                k if k == usize::from(b'4') => Some(UiAction::ToggleTable),
                k if k == usize::from(b'5')
                    || k == usize::from(b'V')
                    || k == usize::from(b'H') =>
                {
                    Some(UiAction::ToggleHd)
                }
                k if k == usize::from(b'P') => Some(UiAction::ToggleParsing),
                k if k == usize::from(b'L') => Some(UiAction::ToggleLangMenu),
                k if k == usize::from(b'S') || k == usize::from(b'M') => Some(UiAction::OpenManager),
                _ => None,
            };
            if let Some(act) = action {
                state.apply_action(act, hwnd);
            }
            0
        }
        WM_PAINT => {
            unsafe {
                paint_overlay(hwnd, state);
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

unsafe fn paint_overlay(hwnd: HWND, state: &OverlayState) {
    unsafe {
        let mut ps: PAINTSTRUCT = std::mem::zeroed();
        let hdc = BeginPaint(hwnd, &mut ps);
        if hdc.is_null() {
            return;
        }

        // Full-brightness desktop (no screen dimming); thin solid border on screen edges.
        if state.vp.is_zoomed() {
            SetStretchBltMode(state.back.dc, COLORONCOLOR);
            let r = state.vp.visible_source_rect();
            StretchBlt(
                state.back.dc,
                0,
                0,
                state.vp.width,
                state.vp.height,
                state.bright.dc,
                r.0,
                r.1,
                r.2,
                r.3,
                SRCCOPY,
            );
        } else {
            BitBlt(
                state.back.dc,
                0,
                0,
                state.vp.width,
                state.vp.height,
                state.bright.dc,
                0,
                0,
                SRCCOPY,
            );
        }

        if let Some(sel) = state.current_rect() {
            let (sx, sy, sw, sh) = state.vp.project_crop_to_screen(sel);

            draw_alternating_dashed_frame(
                state.back.dc,
                sx,
                sy,
                sw,
                sh,
                state.px(1).max(1),
                state.px(6),
                state.settings.selection_color,
                state.settings.selection_color,
                false,
            );

            let label = if state.vp.is_zoomed() {
                format!("{} × {} · {:.1}x", sel.width, sel.height, state.vp.zoom)
            } else {
                format!("{} × {}", sel.width, sel.height)
            };
            let lbl_w = state.px(((label.len() as i32) * 7 + 16).clamp(72, 168));
            let lbl_h = state.px(22);
            let lbl_x = sx.clamp(
                state.px(8),
                (state.vp.width - lbl_w - state.px(8)).max(state.px(8)),
            );
            let below_y = sy + sh + state.px(6);
            let lbl_y = if below_y + lbl_h <= state.vp.height - state.px(8) {
                below_y
            } else {
                (sy - lbl_h - state.px(6)).max(state.px(8))
            };
            let lbl_rect = RECT {
                left: lbl_x,
                top: lbl_y,
                right: lbl_x + lbl_w,
                bottom: lbl_y + lbl_h,
            };
            draw_rounded_box(state.back.dc, lbl_rect, BAR_BG, BAR_BORDER, state.px(5));
            draw_text_in_rect(
                state.back.dc,
                lbl_rect,
                &label,
                state.font_small.handle(),
                TEXT_WHITE,
                DT_CENTER,
            );
        } else if !state.dragging {
            // Thin solid screen-edge border when idle; hides while selecting an area.
            draw_alternating_dashed_frame(
                state.back.dc,
                0,
                0,
                state.vp.width,
                state.vp.height,
                state.px(1).max(1),
                state.px(6),
                state.settings.selection_color,
                state.settings.selection_color,
                true,
            );
        }

        paint_toolbar(state);

        BitBlt(
            hdc,
            0,
            0,
            state.vp.width,
            state.vp.height,
            state.back.dc,
            0,
            0,
            SRCCOPY,
        );

        EndPaint(hwnd, &ps);
    }
}

unsafe fn paint_toolbar(state: &OverlayState) {
    let layout = state.compute_toolbar();
    let dc = state.back.dc;
    let accent = state.settings.accent_color;
    let active_fg = contrast_fg(accent);

    unsafe {
        draw_rounded_box(dc, layout.bar_rect, BAR_BG, BAR_BORDER, state.px(8));

        // ShareX-style 2x3 (6-pip) dotted drag handle on the far left.
        let grip_hot = state.dragging_bar
            || (!state.dragging && pt_in_rect(layout.grip_rect, state.hover_x, state.hover_y));
        let dot_br = CreateSolidBrush(if grip_hot { GRIP_DOT_HOT } else { GRIP_DOT });
        let dot_s = state.px(2).max(2);
        let step_x = state.px(5).max(dot_s + 2);
        let step_y = state.px(5).max(dot_s + 2);
        let grip_cx = layout.bar_rect.left + state.px(6) + state.px(9);
        let grip_cy = (layout.bar_rect.top + layout.bar_rect.bottom) / 2;
        let x_left = grip_cx - step_x / 2 - dot_s / 2;
        let x_right = x_left + step_x;
        let y_start = grip_cy - step_y - dot_s / 2;
        for row in 0..3 {
            let dy = y_start + row * step_y;
            for dx in [x_left, x_right] {
                let d_rect = RECT {
                    left: dx,
                    top: dy,
                    right: dx + dot_s,
                    bottom: dy + dot_s,
                };
                FillRect(dc, &d_rect, dot_br);
            }
        }
        DeleteObject(dot_br);

        // Subtle 1px vertical group dividers matching ShareX.
        let sep_br = CreateSolidBrush(SEP_COLOR);
        let sep_top = layout.bar_rect.top + state.px(9);
        let sep_bot = layout.bar_rect.bottom - state.px(9);
        let sep_thick = state.px(1).max(1);
        for sx in layout.separators {
            let s_rect = RECT {
                left: sx,
                top: sep_top,
                right: sx + sep_thick,
                bottom: sep_bot,
            };
            FillRect(dc, &s_rect, sep_br);
        }
        DeleteObject(sep_br);

        // Status badges (`RAW`, `Zoom`) dock on the right of the movable bar (or left near screen edge).
        let r_w = if !state.settings.parsing_enabled {
            state.px(44)
        } else {
            0
        };
        let z_w = if state.vp.is_zoomed() {
            state.px(50)
        } else {
            0
        };
        let badge_gap = state.px(6);
        let total_badges_w = r_w + z_w + if r_w > 0 && z_w > 0 { badge_gap } else { 0 };
        let place_right =
            layout.bar_rect.right + state.px(8) + total_badges_w <= state.vp.width - state.px(8);
        let mut badge_x = if place_right {
            layout.bar_rect.right + state.px(8)
        } else {
            (layout.bar_rect.left - state.px(8) - total_badges_w).max(state.px(8))
        };
        let badge_h = state.px(26);
        let badge_y = (layout.bar_rect.top + layout.bar_rect.bottom - badge_h) / 2;

        if r_w > 0 {
            let r_rect = RECT {
                left: badge_x,
                top: badge_y,
                right: badge_x + r_w,
                bottom: badge_y + badge_h,
            };
            draw_rounded_box(dc, r_rect, RAW_TINT, RAW_AMBER, state.px(6));
            draw_text_in_rect(
                dc,
                r_rect,
                "RAW",
                state.font_semibold.handle(),
                TEXT_WHITE,
                DT_CENTER,
            );
            badge_x += r_w + badge_gap;
        }

        if z_w > 0 {
            let z_rect = RECT {
                left: badge_x,
                top: badge_y,
                right: badge_x + z_w,
                bottom: badge_y + badge_h,
            };
            draw_rounded_box(dc, z_rect, BAR_BG, accent, state.px(6));
            draw_text_in_rect(
                dc,
                z_rect,
                &format!("{:.1}x", state.vp.zoom),
                state.font_small.handle(),
                TEXT_WHITE,
                DT_CENTER,
            );
        }

        if let Some(pop) = layout.popover_rect {
            draw_rounded_box(dc, pop, BAR_BG, BAR_BORDER, state.px(8));

            if let Some(s_rect) = layout.search_rect {
                draw_rounded_box(dc, s_rect, SEARCH_BG, accent, state.px(6));
                draw_glyph(
                    dc,
                    state,
                    s_rect.left + state.px(13),
                    (s_rect.top + s_rect.bottom) / 2,
                    GLYPH_SEARCH,
                    true,
                    TEXT_MUTED,
                );
                let input_rect = RECT {
                    left: s_rect.left + state.px(26),
                    top: s_rect.top,
                    right: s_rect.right - state.px(8),
                    bottom: s_rect.bottom,
                };
                if state.search_query.is_empty() {
                    draw_text_in_rect(
                        dc,
                        input_rect,
                        "Search language...",
                        state.font_small.handle(),
                        TEXT_MUTED,
                        DT_LEFT,
                    );
                } else {
                    let display = format!("{}|", state.search_query);
                    draw_text_in_rect(
                        dc,
                        input_rect,
                        &display,
                        state.font_regular.handle(),
                        TEXT_WHITE,
                        DT_LEFT,
                    );
                }
                if layout.empty_search {
                    let msg_rect = RECT {
                        left: s_rect.left + state.px(6),
                        top: s_rect.bottom + state.px(6),
                        right: s_rect.right - state.px(6),
                        bottom: s_rect.bottom + state.px(32),
                    };
                    draw_text_in_rect(
                        dc,
                        msg_rect,
                        "No matching language",
                        state.font_small.handle(),
                        TEXT_MUTED,
                        DT_LEFT,
                    );
                }
            }
        }

        let mut hovered_top_btn: Option<UiButton> = None;

        for btn in &layout.buttons {
            let hovered = !state.dragging
                && !state.dragging_bar
                && pt_in_rect(btn.rect, state.hover_x, state.hover_y);

            match btn.action {
                UiAction::ToggleLangMenu => {
                    let fill = if hovered || btn.active {
                        DROPDOWN_HOVER
                    } else {
                        DROPDOWN_BG
                    };
                    let border = if btn.active {
                        accent
                    } else if hovered {
                        TILE_HOVER_BORDER
                    } else {
                        DROPDOWN_BORDER
                    };
                    draw_rounded_box(dc, btn.rect, fill, border, state.px(6));

                    let label = state.settings.active_language_label();
                    let text_rect = RECT {
                        left: btn.rect.left + state.px(10),
                        top: btn.rect.top,
                        right: btn.rect.right - state.px(24),
                        bottom: btn.rect.bottom,
                    };
                    draw_text_in_rect(
                        dc,
                        text_rect,
                        label,
                        state.font_regular.handle(),
                        TEXT_WHITE,
                        DT_LEFT,
                    );
                    draw_glyph(
                        dc,
                        state,
                        btn.rect.right - state.px(13),
                        (btn.rect.top + btn.rect.bottom) / 2,
                        GLYPH_CHEVRON_DOWN,
                        true,
                        TEXT_WHITE,
                    );
                }
                UiAction::ToggleSingleLine
                | UiAction::ToggleUrl
                | UiAction::ToggleCode
                | UiAction::ToggleTable
                | UiAction::ToggleHd
                | UiAction::OpenManager
                | UiAction::Close => {
                    if hovered {
                        hovered_top_btn = Some(*btn);
                    }
                    let (fill, border) = if btn.action == UiAction::Close && hovered {
                        (CLOSE_HOVER, CLOSE_HOVER)
                    } else if btn.active {
                        (accent, accent)
                    } else if hovered {
                        (TILE_HOVER_BG, TILE_HOVER_BORDER)
                    } else {
                        (TILE_BG, TILE_BORDER)
                    };
                    draw_rounded_box(dc, btn.rect, fill, border, state.px(6));

                    let cx = (btn.rect.left + btn.rect.right) / 2;
                    let cy = (btn.rect.top + btn.rect.bottom) / 2;
                    let color = if btn.active {
                        active_fg
                    } else if btn.action == UiAction::Close && hovered {
                        TEXT_WHITE
                    } else if (btn.action == UiAction::ToggleHd && !state.hd_available)
                        || (!state.settings.parsing_enabled
                            && matches!(
                                btn.action,
                                UiAction::ToggleSingleLine
                                    | UiAction::ToggleUrl
                                    | UiAction::ToggleCode
                                    | UiAction::ToggleTable
                            ))
                    {
                        ICON_DISABLED
                    } else {
                        ICON_IDLE
                    };
                    if btn.action == UiAction::ToggleHd {
                        draw_text_in_rect(
                            dc,
                            btn.rect,
                            "VL",
                            state.font_semibold.handle(),
                            color,
                            DT_CENTER,
                        );
                    } else {
                        let glyph = match btn.action {
                            UiAction::ToggleSingleLine => GLYPH_SINGLE_LINE,
                            UiAction::ToggleUrl => GLYPH_URL,
                            UiAction::ToggleCode => GLYPH_CODE,
                            UiAction::ToggleTable => GLYPH_TABLE,
                            UiAction::OpenManager => GLYPH_SETTINGS,
                            _ => GLYPH_CLOSE,
                        };
                        draw_glyph(dc, state, cx, cy, glyph, false, color);
                    }
                }
                UiAction::SelectChoice(choice) => {
                    let fill = if hovered || btn.highlighted {
                        DROPDOWN_HOVER
                    } else if btn.active {
                        DROPDOWN_BG
                    } else {
                        BAR_BG
                    };
                    if hovered || btn.active || btn.highlighted {
                        draw_rounded_box(dc, btn.rect, fill, fill, state.px(5));
                    }
                    if btn.active {
                        let bar = RECT {
                            left: btn.rect.left + state.px(2),
                            top: btn.rect.top + state.px(6),
                            right: btn.rect.left + state.px(5),
                            bottom: btn.rect.bottom - state.px(6),
                        };
                        let ab = CreateSolidBrush(accent);
                        FillRect(dc, &bar, ab);
                        DeleteObject(ab);
                    }
                    let text_rect = RECT {
                        left: btn.rect.left + state.px(12),
                        top: btn.rect.top,
                        right: btn.rect.right - state.px(8),
                        bottom: btn.rect.bottom,
                    };
                    draw_text_in_rect(
                        dc,
                        text_rect,
                        choice.label(),
                        state.font_regular.handle(),
                        TEXT_WHITE,
                        DT_LEFT,
                    );
                }
                UiAction::ToggleParsing => {}
            }
        }

        if state.open_menu == OpenMenu::None && !state.dragging_bar {
            if let Some(btn) = hovered_top_btn {
                let tip = tooltip_text(
                    btn.action,
                    state.settings.format,
                    state.settings.parsing_enabled,
                    state.settings.markdown_tables,
                    state.settings.hd_mode,
                    &state.vl_label,
                    state.hd_available,
                );
                let tip_w = state.px(((tip.len() as i32) * 7 + 18).clamp(80, 240));
                let tip_h = state.px(24);
                let cx = (btn.rect.left + btn.rect.right) / 2;
                let tip_x = (cx - tip_w / 2)
                    .clamp(px_scale(8, state.dpi_scale), (state.vp.width - tip_w - 8).max(8));
                let below_y = layout.bar_rect.bottom + state.px(8);
                let tip_y = if below_y + tip_h <= state.vp.height - state.px(8) {
                    below_y
                } else {
                    (layout.bar_rect.top - state.px(8) - tip_h).max(state.px(8))
                };
                let tip_rect = RECT {
                    left: tip_x,
                    top: tip_y,
                    right: tip_x + tip_w,
                    bottom: tip_y + tip_h,
                };
                draw_rounded_box(dc, tip_rect, BAR_BG, BAR_BORDER, state.px(6));
                draw_text_in_rect(
                    dc,
                    tip_rect,
                    &tip,
                    state.font_small.handle(),
                    TEXT_WHITE,
                    DT_CENTER,
                );
            }
        }
    }
}

fn contrast_fg(bgr: u32) -> u32 {
    let luma = (bgr & 0xFF) * 299 + ((bgr >> 8) & 0xFF) * 587 + ((bgr >> 16) & 0xFF) * 114;
    if luma >= 128_000 {
        ACTIVE_DARK_FG
    } else {
        TEXT_WHITE
    }
}

/// Draw one icon glyph centered on (cx, cy). `small` uses the 12px icon font.
unsafe fn draw_glyph(dc: HDC, state: &OverlayState, cx: i32, cy: i32, glyph: char, small: bool, color: u32) {
    let half = state.px(16);
    let rect = RECT {
        left: cx - half,
        top: cy - half,
        right: cx + half,
        bottom: cy + half,
    };
    let font = if small {
        state.font_icon_small.handle()
    } else {
        state.font_icon.handle()
    };
    let mut buf = [0u8; 4];
    unsafe {
        draw_text_in_rect(dc, rect, glyph.encode_utf8(&mut buf), font, color, DT_CENTER);
    }
}

fn tooltip_text(
    action: UiAction,
    format: FormatMode,
    parsing_enabled: bool,
    markdown_tables: bool,
    hd_mode: bool,
    vl_label: &str,
    hd_available: bool,
) -> String {
    match action {
        UiAction::ToggleSingleLine => {
            if parsing_enabled && format == FormatMode::SingleLine {
                "Single Line: ON".to_string()
            } else {
                "Single Line".to_string()
            }
        }
        UiAction::ToggleUrl => {
            if parsing_enabled && format == FormatMode::Url {
                "URL Only: ON".to_string()
            } else {
                "URL Only".to_string()
            }
        }
        UiAction::ToggleCode => {
            if parsing_enabled && format == FormatMode::Code {
                "Code Mode: ON".to_string()
            } else {
                "Code Mode".to_string()
            }
        }
        UiAction::ToggleTable => {
            let kind = if markdown_tables { "Markdown" } else { "TSV" };
            if parsing_enabled && matches!(format, FormatMode::Table | FormatMode::Markdown) {
                format!("Table ({kind}): ON")
            } else {
                format!("Table ({kind})")
            }
        }
        UiAction::ToggleHd => {
            if !hd_available {
                "VL Mode (Install in Settings)".to_string()
            } else if hd_mode {
                format!("VL ({vl_label}): ON")
            } else {
                format!("VL ({vl_label})")
            }
        }
        UiAction::OpenManager => "Settings".to_string(),
        UiAction::Close => "Cancel".to_string(),
        _ => String::new(),
    }
}

fn px_scale(logical: i32, scale: f32) -> i32 {
    (logical as f32 * scale).round() as i32
}

fn pt_in_rect(r: RECT, x: i32, y: i32) -> bool {
    x >= r.left && x < r.right && y >= r.top && y < r.bottom
}

fn unpack_lparam_xy(lparam: LPARAM) -> (i32, i32) {
    let x = (lparam & 0xFFFF) as i16 as i32;
    let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
    (x, y)
}