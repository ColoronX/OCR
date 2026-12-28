//! Windows 11 dark Fluent "Settings & Model Manager" window:
//! - Live global shortcut recorder (`Win/Ctrl/Shift/Alt` + `A-Z/0-9/F1-F12`)
//! - Core toggles, custom accent/selection color picker
//! - Multi-model selector & installer driven by `models.json` + live Hugging Face repo folders
//! - First-run "Download Recommended Models" starter prompt and add-by-URL / repo bar.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs;
use std::mem::size_of;
use std::path::PathBuf;
use std::process::Command;
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex, Once};
use std::thread;

use ocr_app::catalog::{CatalogVlRepo, CustomVlRepoStore};
use ocr_app::hf::{
    ParsedVlLink, RepoTreeCache, parse_user_vl_link, resolve_direct_gguf_pack,
    resolve_folder_packs, sanitize_id,
};
use ocr_app::models::{
    CatalogTab, ModelCatalog, ModelPackSpec, PackKind, PackStatus, RECOMMENDED_STARTER_IDS,
    can_remove_pack, check_all_updates, download_model_pack, ensure_llama_server_installed,
    has_core_onnx_models, load_catalog_with_cached_repos, merge_updates, refresh_pack_states,
    remove_custom_vl_model, remove_pack_files, update_llama_server,
};
use ocr_core::HdModelId;
use ocr_core::hd::{CustomVlModel, discover_custom_vl_models};
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute};
use windows_sys::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, CreateDIBSection, CreateFontW,
    CreateSolidBrush, DEFAULT_GUI_FONT, DIB_RGB_COLORS, DT_CENTER, DT_END_ELLIPSIS, DT_LEFT,
    DT_RIGHT, DT_SINGLELINE, DT_VCENTER, DeleteDC, DeleteObject, DrawTextW, EndPaint, FillRect,
    GetDC, GetStockObject, HBRUSH, HDC, HFONT, HGDIOBJ, InvalidateRect, PAINTSTRUCT, ReleaseDC,
    SRCCOPY, ScreenToClient, SelectObject, SetBkColor, SetBkMode, SetTextColor, TRANSPARENT,
    UpdateWindow,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Controls::{EM_SETSEL, WM_MOUSELEAVE};
use windows_sys::Win32::UI::HiDpi::GetDpiForWindow;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, ReleaseCapture, SetCapture, SetFocus, TME_LEAVE, TRACKMOUSEEVENT,
    TrackMouseEvent, VK_CONTROL, VK_ESCAPE, VK_RETURN,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CS_HREDRAW, CS_VREDRAW, CreateWindowExW, DefWindowProcW, DispatchMessageW, GWLP_USERDATA,
    GetClientRect, GetMessageW, GetSystemMetrics, GetWindowLongPtrW, HTBOTTOM, HTBOTTOMLEFT,
    HTBOTTOMRIGHT, HTCAPTION, HTCLIENT, HTLEFT, HTRIGHT, HTTOP, HTTOPLEFT, HTTOPRIGHT, IDC_ARROW,
    IDC_HAND, LoadCursorW, MINMAXINFO, MSG, MoveWindow, PostMessageW, RegisterClassExW,
    SM_CXSCREEN, SM_CYSCREEN, SPI_GETWORKAREA, SW_HIDE, SW_MINIMIZE, SW_RESTORE, SW_SHOW,
    SWP_NOZORDER, SendMessageW, SetCursor, SetForegroundWindow, SetWindowLongPtrW, SetWindowPos,
    ShowWindow, SystemParametersInfoW, TranslateMessage, WM_ACTIVATE, WM_CANCELMODE, WM_CLOSE,
    WM_COMMAND, WM_CTLCOLOREDIT, WM_DESTROY, WM_ERASEBKGND, WM_GETMINMAXINFO, WM_GETTEXT,
    WM_GETTEXTLENGTH, WM_KEYDOWN, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_MOUSEWHEEL,
    WM_NCHITTEST, WM_PAINT, WM_SETCURSOR, WM_SETFONT, WM_SETTEXT, WM_SIZE, WM_SYSKEYDOWN, WM_USER,
    WNDCLASSEXW, WS_CHILD, WS_CLIPCHILDREN, WS_POPUP,
};

use crate::capture::top_down_bmi;
use crate::gfx::{
    create_icon_font, draw_rounded_box, draw_text_in_rect, load_app_icon, to_wide,
};
use crate::settings::{
    AppSettings, DEFAULT_ACCENT_BGR, DEFAULT_SELECTION_BGR, FormatMode, HOTKEY_MOD_ALT, HOTKEY_MOD_CTRL, HOTKEY_MOD_SHIFT,
    HOTKEY_MOD_WIN, format_hotkey, is_supported_hotkey_vk,
};
use crate::tray::{is_run_at_startup, set_run_at_startup};

const WM_USER_REFRESH: u32 = WM_USER + 20;
const WM_USER_SHOW: u32 = WM_USER + 21;
const WM_USER_CLOSE_PICKER: u32 = WM_USER + 22;
const WM_USER_SUBMIT_VL_URL: u32 = WM_USER + 23;
const WM_USER_CLEAR_VL_URL: u32 = WM_USER + 24;
const EN_SETFOCUS: usize = 0x0100;
const EN_KILLFOCUS: usize = 0x0200;
const EN_CHANGE: usize = 0x0300;
const ES_AUTOHSCROLL: u32 = 0x0080;

// Cohesive slate dark palette (`0x00BBGGRR`), harmonizing with any custom accent color.
const BG_WINDOW: u32 = 0x0029_2623;
const BG_CARD: u32 = 0x0020_1E1B;
const BG_CHILD_ROW: u32 = 0x0026_2320;
const BG_PILL: u32 = 0x0032_2E2A;
const BORDER_SUBTLE: u32 = 0x003B_3631;
const BORDER_LIGHT: u32 = 0x004D_4742;
const BTN_IDLE: u32 = 0x0032_2E2A;
const BTN_HOVER: u32 = 0x003B_3631;
const CLOSE_HOVER: u32 = 0x002B_23C4;
const READY_DIM: u32 = 0x005B_544D;
const AMBER_WARN: u32 = 0x0038_A8F0;
const SCROLL_THUMB: u32 = 0x0078_726C;
const TEXT_WHITE: u32 = 0x00F1_F0EF;
const TEXT_MUTED: u32 = 0x00B1_A9A1;
const TEXT_DIM: u32 = 0x00CA_C5C0;
const REMOVE_TEXT: u32 = 0x0096_8A8A;
const REMOVE_TEXT_HOVER: u32 = 0x0075_6CE0;

const PICKER_BG: u32 = 0x0032_2E2A;
const INPUT_BG: u32 = 0x0020_1E1B;

const GLYPH_MINIMIZE: &str = "\u{E921}";
const GLYPH_CLOSE: &str = "\u{E711}";
const GLYPH_CHECK: &str = "\u{E73E}";
const GLYPH_CHEVRON_RIGHT: &str = "\u{E76C}";
const GLYPH_CHEVRON_DOWN: &str = "\u{E70D}";

static REGISTER_MANAGER_CLASS: Once = Once::new();

type RebindFn = Arc<dyn Fn(u32, u32) -> Result<(), String> + Send + Sync>;
type ReloadFn = Arc<dyn Fn() -> Result<(), String> + Send + Sync>;

struct SharedManager {
    hwnd: isize,
    models_dir: PathBuf,
    catalog: ModelCatalog,
    updates: HashSet<String>,
    upstream_updates: HashSet<String>,
    llama_update_tag: Option<String>,
    checking_updates: bool,
    updating_all: bool,
    update_status: String,
    loading_folders: HashSet<String>,
    fetched_folders: HashSet<String>,
    expanded_folders: HashSet<String>,
    folder_errors: HashMap<String, String>,
    starter_status: Option<String>,
    link_status: String,
    hotkey_mods: u32,
    hotkey_vk: u32,
    shortcut_status: String,
    recording_hotkey: bool,
    pack_states: HashMap<String, PackStatus>,
    on_rebind: RebindFn,
    on_models_changed: ReloadFn,
}

/// Thread-safe handle to the lazy-spawned Settings & Model Manager window.
#[derive(Clone)]
pub struct ManagerHandle {
    shared: Arc<Mutex<SharedManager>>,
}

impl ManagerHandle {
    pub fn new(
        models_dir: PathBuf,
        hotkey_mods: u32,
        hotkey_vk: u32,
        on_rebind: RebindFn,
        on_models_changed: ReloadFn,
    ) -> Self {
        let catalog = load_catalog_with_cached_repos();
        let mut pack_states = HashMap::new();
        let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
        let updates = refresh_pack_states(&models_dir, &catalog, &cfg, &mut pack_states);

        Self {
            shared: Arc::new(Mutex::new(SharedManager {
                hwnd: 0,
                models_dir,
                catalog,
                updates,
                upstream_updates: HashSet::new(),
                llama_update_tag: None,
                checking_updates: false,
                updating_all: false,
                update_status: String::new(),
                loading_folders: HashSet::new(),
                fetched_folders: HashSet::new(),
                expanded_folders: HashSet::new(),
                folder_errors: HashMap::new(),
                starter_status: None,
                link_status: String::new(),
                hotkey_mods,
                hotkey_vk,
                shortcut_status: String::new(),
                recording_hotkey: false,
                pack_states,
                on_rebind,
                on_models_changed,
            })),
        }
    }

    pub fn open_or_focus(&self) {
        let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
        let existing = {
            let Ok(mut guard) = self.shared.lock() else {
                return;
            };
            let dir = guard.models_dir.clone();
            let cat = guard.catalog.clone();
            let cat_upd = refresh_pack_states(&dir, &cat, &cfg, &mut guard.pack_states);
            guard.updates = merge_updates(cat_upd, &guard.upstream_updates, &guard.pack_states);
            guard.hwnd
        };

        spawn_update_check(Arc::clone(&self.shared));

        if existing != 0 {
            unsafe {
                PostMessageW(existing as HWND, WM_USER_REFRESH, 0, 0);
                PostMessageW(existing as HWND, WM_USER_SHOW, 0, 0);
            }
            return;
        }

        let handle = self.clone();
        let _ = thread::Builder::new()
            .name("ocr-manager".to_string())
            .spawn(move || {
                run_manager_window(handle);
            });
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ModelTab {
    Core,
    TablesOther,
    Vl,
}

impl ModelTab {
    const ALL: [Self; 3] = [Self::Core, Self::TablesOther, Self::Vl];

    fn label(self) -> &'static str {
        match self {
            Self::Core => "Core",
            Self::TablesOther => "Tables / Other",
            Self::Vl => "VL",
        }
    }

    fn catalog_tab(self) -> CatalogTab {
        match self {
            Self::Core => CatalogTab::Core,
            Self::TablesOther => CatalogTab::TablesOther,
            Self::Vl => CatalogTab::Vl,
        }
    }
}

fn packs_for_tab(catalog: &ModelCatalog, tab: ModelTab) -> Vec<ModelPackSpec> {
    catalog
        .packs_for_tab(tab.catalog_tab())
        .into_iter()
        .cloned()
        .collect()
}

enum VlListRow {
    Folder {
        folder: CatalogVlRepo,
        expanded: bool,
        loading: bool,
        pack_count: usize,
        installed_count: usize,
        has_active: bool,
    },
    Pack(ModelPackSpec),
    Message {
        text: String,
        is_error: bool,
    },
    CustomLocal(CustomVlModel),
}

fn custom_onnx_rows(models_dir: &std::path::Path) -> Vec<(&'static str, String)> {
    let kinds: [(&'static str, &[&str]); 2] = [
        ("det", &["inference.onnx"]),
        ("rec", &["inference.onnx", "inference.yml"]),
    ];
    kinds
        .into_iter()
        .flat_map(|(kind, needed)| {
            ocr_app::models::discover_custom_onnx(models_dir, kind, needed)
                .into_iter()
                .map(move |name| (kind, name))
        })
        .collect()
}

fn build_vl_rows(
    catalog: &ModelCatalog,
    models_dir: &std::path::Path,
    pack_states: &HashMap<String, PackStatus>,
    expanded_folders: &HashSet<String>,
    loading_folders: &HashSet<String>,
    folder_errors: &HashMap<String, String>,
) -> Vec<VlListRow> {
    let mut rows = Vec::new();
    for folder in catalog.all_vl_repos() {
        let folder_packs: Vec<ModelPackSpec> = catalog
            .packs_for_vl_folder(&folder.id)
            .into_iter()
            .cloned()
            .collect();
        let mut installed_count = 0usize;
        let mut has_active = false;
        for p in &folder_packs {
            match pack_states.get(&p.id) {
                Some(PackStatus::InUse) => {
                    installed_count += 1;
                    has_active = true;
                }
                Some(PackStatus::Installed) => {
                    installed_count += 1;
                }
                _ => {}
            }
        }
        if folder_packs.len() == 1 && !folder.user_added {
            rows.extend(folder_packs.into_iter().map(VlListRow::Pack));
            continue;
        }
        let expanded = expanded_folders.contains(&folder.id);
        let loading = loading_folders.contains(&folder.id);
        let pack_count = folder_packs.len();
        let folder_err = (expanded && folder_packs.is_empty() && !loading)
            .then(|| folder_errors.get(&folder.id).cloned())
            .flatten();
        rows.push(VlListRow::Folder {
            folder,
            expanded,
            loading,
            pack_count,
            installed_count,
            has_active,
        });
        if expanded {
            if folder_packs.is_empty() {
                let (text, is_error) = if loading {
                    ("Loading models from Hugging Face...".to_string(), false)
                } else if let Some(err) = folder_err {
                    (err, true)
                } else {
                    ("No compatible GGUF models found".to_string(), false)
                };
                rows.push(VlListRow::Message { text, is_error });
            } else {
                for p in folder_packs {
                    rows.push(VlListRow::Pack(p));
                }
            }
        }
    }

    for cm in discover_custom_vl_models(models_dir) {
        rows.push(VlListRow::CustomLocal(cm));
    }

    rows
}

#[derive(Clone)]
enum HitAction {
    UseCustomOnnx(&'static str, String),
    ToggleRecordHotkey,
    SelectTab(ModelTab),
    ToggleParsing,
    ToggleMarkdownTables,
    ToggleToastPreview,
    ToggleOpenEditor,
    ToggleDarkFix,
    ToggleUpscale,
    ToggleHdMode,
    ToggleStartup,
    EditAccentColor,
    EditSelectionColor,
    ResetColors,
    DownloadRecommendedStarter,
    CheckUpdates,
    UpdateAll,
    ToggleVlFolder(String),
    RemoveVlFolder(String),
    FocusVlUrlInput,
    SubmitVlLink,
    InstallPack(String),
    UpdatePack(String),
    UsePack(String),
    EnablePack(String),
    DisablePack(String),
    RemovePack(String),
    UseCustomVl(String),
    RemoveCustomVl(String),
    OpenCustomVlFolder,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColorTarget {
    Accent,
    Selection,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PickerDrag {
    None,
    Sv,
    Hue,
}

struct ColorPickerState {
    target: ColorTarget,
    hue: f32,
    sat: f32,
    val: f32,
    drag: PickerDrag,
}

struct HitRect {
    rect: RECT,
    action: HitAction,
}

struct ManagerState {
    shared: Arc<Mutex<SharedManager>>,
    settings: AppSettings,
    picker: Option<ColorPickerState>,
    hex_edit: HWND,
    vl_url_edit: HWND,
    vl_url_focused: bool,
    input_brush: HBRUSH,
    syncing_hex: bool,
    dpi_scale: f32,
    client_w: i32,
    client_h: i32,
    active_tab: ModelTab,
    scroll_y: i32,
    hover_x: i32,
    hover_y: i32,
    tracking_mouse: bool,
    min_btn: RECT,
    close_btn: RECT,
    font_header: HFONT,
    font_title: HFONT,
    font_regular: HFONT,
    font_small: HFONT,
    font_icon: HFONT,
}

impl ManagerState {
    fn px(&self, logical: i32) -> i32 {
        (logical as f32 * self.dpi_scale).round() as i32
    }

    fn header_h(&self) -> i32 {
        self.px(40)
    }

    fn list_top(&self) -> i32 {
        self.header_h() + self.px(326)
    }

    /// Top Y of scrollable model rows (below the VL link input bar on the VL tab).
    fn rows_top(&self) -> i32 {
        if self.active_tab != ModelTab::TablesOther {
            let has_msg = self
                .shared
                .lock()
                .map(|g| !g.link_status.is_empty())
                .unwrap_or(false);
            self.list_top() + self.px(if has_msg { 60 } else { 42 })
        } else {
            self.list_top()
        }
    }

    /// Geometry of the inline VL add-by-link bar `(input_box, add_btn, folder_btn)`.
    fn vl_bar_rects(&self) -> (RECT, RECT, RECT) {
        let pad = self.px(16);
        let card_w = (self.client_w - pad * 2).max(260);
        let top = self.list_top();
        let h = self.px(32);
        let gap = self.px(6);
        let folder_w = self.px(64);
        let add_w = self.px(56);
        let right = pad + card_w;

        let folder_btn = RECT {
            left: right - folder_w,
            top,
            right,
            bottom: top + h,
        };
        let add_btn = RECT {
            left: folder_btn.left - gap - add_w,
            top,
            right: folder_btn.left - gap,
            bottom: top + h,
        };
        let input_box = RECT {
            left: pad,
            top,
            right: (add_btn.left - gap).max(pad + self.px(60)),
            bottom: top + h,
        };
        (input_box, add_btn, folder_btn)
    }

    /// Geometry of the two right-hand slots of a model row whose top edge is `ry`.
    fn pack_row_rects(&self, ry: i32, wide_info: bool) -> (RECT, RECT) {
        let pad = self.px(16);
        let card_w = (self.client_w - pad * 2).max(260);
        let right_edge = pad + card_w - self.px(10);
        let btn_w = self.px(92);
        let btn_h = self.px(30);
        let row_inner = self.px(44) - self.px(6);
        let top = ry + (row_inner - btn_h) / 2;
        let btn = RECT {
            left: right_edge - btn_w,
            top,
            right: right_edge,
            bottom: top + btn_h,
        };
        let info_w = if wide_info { self.px(150) } else { self.px(64) };
        let info_right = btn.left - self.px(10);
        let info = RECT {
            left: info_right - info_w,
            top,
            right: info_right,
            bottom: btn.bottom,
        };
        (btn, info)
    }

    fn remove_rect(&self, info: RECT) -> RECT {
        RECT {
            left: info.right - self.px(52),
            top: info.top,
            right: info.right,
            bottom: info.bottom,
        }
    }

    fn picker_geometry(&self) -> Option<(RECT, RECT, RECT, RECT)> {
        let picker = self.picker.as_ref()?;
        let pw = self.px(252);
        let ph = self.px(214);
        let pad = self.px(12);
        let px = match picker.target {
            ColorTarget::Accent => self.px(16),
            ColorTarget::Selection => (self.client_w - self.px(16) - pw).max(self.px(16)),
        };
        let py = (self.header_h() + self.px(278))
            .min((self.client_h - ph - self.px(12)).max(self.header_h()));
        let card = RECT {
            left: px,
            top: py,
            right: px + pw,
            bottom: py + ph,
        };
        let hue_w = self.px(20);
        let sv_h = self.px(148);
        let sv_w = pw - pad * 2 - hue_w - self.px(10);
        let sv = RECT {
            left: px + pad,
            top: py + pad,
            right: px + pad + sv_w,
            bottom: py + pad + sv_h,
        };
        let hue = RECT {
            left: sv.right + self.px(10),
            top: py + pad,
            right: sv.right + self.px(10) + hue_w,
            bottom: py + pad + sv_h,
        };
        let done = RECT {
            left: card.right - pad - self.px(64),
            top: sv.bottom + self.px(12),
            right: card.right - pad,
            bottom: sv.bottom + self.px(12) + self.px(28),
        };
        Some((card, sv, hue, done))
    }

    fn update_chrome_rects(&mut self, client_w: i32, client_h: i32) {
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
    }

    fn over_chrome_button(&self, x: i32, y: i32) -> bool {
        pt_in_rect(self.min_btn, x, y) || pt_in_rect(self.close_btn, x, y)
    }

    fn show_starter_banner(&self) -> bool {
        if self.active_tab != ModelTab::Core {
            return false;
        }
        self.shared
            .lock()
            .map(|g| !has_core_onnx_models(&g.models_dir) || g.starter_status.is_some())
            .unwrap_or(false)
    }

    fn max_scroll(&self) -> i32 {
        let rows_top = self.rows_top();
        let row_h = self.px(44);
        let count = match self.active_tab {
            ModelTab::Vl => self
                .shared
                .lock()
                .map(|g| {
                    build_vl_rows(
                        &g.catalog,
                        &g.models_dir,
                        &g.pack_states,
                        &g.expanded_folders,
                        &g.loading_folders,
                        &g.folder_errors,
                    )
                    .len() as i32
                })
                .unwrap_or(0),
            tab => {
                let base = self
                    .shared
                    .lock()
                    .map(|g| g.catalog.packs_for_tab(tab.catalog_tab()).len() as i32)
                    .unwrap_or(0);
                let custom = if tab == ModelTab::Core {
                    self.shared
                        .lock()
                        .map(|g| custom_onnx_rows(&g.models_dir).len() as i32)
                        .unwrap_or(0)
                } else {
                    0
                };
                base + custom + i32::from(self.show_starter_banner())
            }
        };
        let total_h = count * row_h + self.px(12);
        let visible_h = (self.client_h - rows_top).max(100);
        (total_h - visible_h).max(0)
    }

    fn compute_buttons(&self) -> Vec<HitRect> {
        let mut out = Vec::with_capacity(64);
        let pad = self.px(16);
        let card_w = (self.client_w - pad * 2).max(260);
        let top_off = self.header_h();

        let btn_w = self.px(96);
        let btn_h = self.px(30);
        out.push(HitRect {
            rect: RECT {
                left: pad + card_w - self.px(12) - btn_w,
                top: top_off + self.px(25),
                right: pad + card_w - self.px(12),
                bottom: top_off + self.px(25) + btn_h,
            },
            action: HitAction::ToggleRecordHotkey,
        });

        let col_w = (card_w - self.px(28)) / 2;
        let row_h = self.px(30);
        let left_x = pad + self.px(10);
        let right_x = left_x + col_w + self.px(8);
        let toggles = [
            (left_x, top_off + self.px(90), HitAction::ToggleParsing),
            (left_x, top_off + self.px(120), HitAction::ToggleMarkdownTables),
            (left_x, top_off + self.px(150), HitAction::ToggleToastPreview),
            (left_x, top_off + self.px(180), HitAction::ToggleHdMode),
            (right_x, top_off + self.px(90), HitAction::ToggleOpenEditor),
            (right_x, top_off + self.px(120), HitAction::ToggleDarkFix),
            (right_x, top_off + self.px(150), HitAction::ToggleUpscale),
            (right_x, top_off + self.px(180), HitAction::ToggleStartup),
        ];
        for (x, y, action) in toggles {
            out.push(HitRect {
                rect: RECT {
                    left: x,
                    top: y,
                    right: x + col_w,
                    bottom: y + row_h - self.px(2),
                },
                action,
            });
        }

        // Compact single-row Appearance card: Accent | Selection | Reset.
        let app_y = top_off + self.px(238);
        let pill_w = self.px(34);
        let pill_h = self.px(22);
        let reset_w = self.px(48);
        let reset_left = pad + card_w - self.px(10) - reset_w;
        let colors_area_w = (reset_left - self.px(10) - pad).max(self.px(160));
        let mid_x = pad + colors_area_w / 2;
        out.push(HitRect {
            rect: RECT {
                left: mid_x - self.px(10) - pill_w,
                top: app_y,
                right: mid_x - self.px(10),
                bottom: app_y + pill_h,
            },
            action: HitAction::EditAccentColor,
        });
        out.push(HitRect {
            rect: RECT {
                left: reset_left - self.px(12) - pill_w,
                top: app_y,
                right: reset_left - self.px(12),
                bottom: app_y + pill_h,
            },
            action: HitAction::EditSelectionColor,
        });
        out.push(HitRect {
            rect: RECT {
                left: reset_left,
                top: app_y,
                right: reset_left + reset_w,
                bottom: app_y + pill_h,
            },
            action: HitAction::ResetColors,
        });

        let tab_h = self.px(24);
        let tab_y = top_off + self.px(289);
        let tab_gap = self.px(2);
        let tab_widths = [self.px(56), self.px(108), self.px(44)];
        let total_tabs_w: i32 = tab_widths.iter().sum::<i32>() + tab_gap * 2;
        let tabs_left = (pad + card_w - total_tabs_w - self.px(3)).max(pad + self.px(76));
        let upd_w = self.px(104);
        let upd_right = tabs_left - self.px(10);
        if upd_right - upd_w >= pad + self.px(62) {
            let (has_updates, busy) = self
                .shared
                .lock()
                .map(|g| {
                    (
                        !g.updates.is_empty() || g.llama_update_tag.is_some(),
                        g.checking_updates || g.updating_all,
                    )
                })
                .unwrap_or((false, false));
            if !busy {
                out.push(HitRect {
                    rect: RECT {
                        left: upd_right - upd_w,
                        top: tab_y - self.px(1),
                        right: upd_right,
                        bottom: tab_y + tab_h + self.px(1),
                    },
                    action: if has_updates {
                        HitAction::UpdateAll
                    } else {
                        HitAction::CheckUpdates
                    },
                });
            }
        }
        let mut tx = tabs_left;
        for (&tab, &tw) in ModelTab::ALL.iter().zip(tab_widths.iter()) {
            out.push(HitRect {
                rect: RECT {
                    left: tx,
                    top: tab_y,
                    right: tx + tw,
                    bottom: tab_y + tab_h,
                },
                action: HitAction::SelectTab(tab),
            });
            tx += tw + tab_gap;
        }

        let rows_top = self.rows_top();
        let pack_row_h = self.px(44);

        if self.active_tab == ModelTab::Core {
            let (input_box, add_btn, folder_btn) = self.vl_bar_rects();
            for (rect, action) in [
                (input_box, HitAction::FocusVlUrlInput),
                (add_btn, HitAction::SubmitVlLink),
                (folder_btn, HitAction::OpenCustomVlFolder),
            ] {
                out.push(HitRect { rect, action });
            }
        }
        if self.active_tab == ModelTab::Vl {
            let (input_box, add_btn, folder_btn) = self.vl_bar_rects();
            out.push(HitRect {
                rect: input_box,
                action: HitAction::FocusVlUrlInput,
            });
            out.push(HitRect {
                rect: add_btn,
                action: HitAction::SubmitVlLink,
            });
            out.push(HitRect {
                rect: folder_btn,
                action: HitAction::OpenCustomVlFolder,
            });

            let snapshot = self.shared.lock().ok().map(|g| {
                let rows = build_vl_rows(
                    &g.catalog,
                    &g.models_dir,
                    &g.pack_states,
                    &g.expanded_folders,
                    &g.loading_folders,
                    &g.folder_errors,
                );
                (
                    g.models_dir.clone(),
                    rows,
                    g.pack_states.clone(),
                    g.updates.clone(),
                )
            });

            if let Some((models_dir, vl_rows, pack_states, updates)) = snapshot {
                for (idx, row) in vl_rows.into_iter().enumerate() {
                    let ry = rows_top + (idx as i32) * pack_row_h - self.scroll_y;
                    if ry + pack_row_h < rows_top || ry > self.client_h {
                        continue;
                    }
                    let (btn, info) = self.pack_row_rects(ry, false);
                    if btn.top < rows_top {
                        continue;
                    }
                    match row {
                        VlListRow::Folder { folder, .. } => {
                            let row_rect = RECT {
                                left: pad,
                                top: ry,
                                right: pad + card_w,
                                bottom: ry + pack_row_h - self.px(6),
                            };
                            if folder.user_added {
                                let rm = RECT {
                                    left: row_rect.right - self.px(64),
                                    top: btn.top,
                                    right: row_rect.right - self.px(12),
                                    bottom: btn.bottom,
                                };
                                out.push(HitRect {
                                    rect: rm,
                                    action: HitAction::RemoveVlFolder(folder.id.clone()),
                                });
                            }
                            out.push(HitRect {
                                rect: row_rect,
                                action: HitAction::ToggleVlFolder(folder.id),
                            });
                        }
                        VlListRow::Pack(pack) => {
                            push_pack_row_hits(
                                &mut out,
                                self,
                                &pack,
                                &models_dir,
                                &pack_states,
                                &updates,
                                btn,
                                info,
                            );
                        }
                        VlListRow::Message { .. } => {}
                        VlListRow::CustomLocal(cm) => {
                            let is_active =
                                self.settings.custom_vl_model.as_deref() == Some(cm.name.as_str());
                            if !is_active {
                                out.push(HitRect {
                                    rect: btn,
                                    action: HitAction::UseCustomVl(cm.name.clone()),
                                });
                            }
                            out.push(HitRect {
                                rect: self.remove_rect(info),
                                action: HitAction::RemoveCustomVl(cm.name),
                            });
                        }
                    }
                }
            }
            return out;
        }

        let (models_dir, visible_packs, pack_states, updates, starter_busy) = self
            .shared
            .lock()
            .map(|g| {
                (
                    Some(g.models_dir.clone()),
                    packs_for_tab(&g.catalog, self.active_tab),
                    g.pack_states.clone(),
                    g.updates.clone(),
                    g.starter_status.is_some(),
                )
            })
            .unwrap_or_else(|_| (None, Vec::new(), HashMap::new(), HashSet::new(), false));

        let mut row_offset = 0i32;
        if self.show_starter_banner() {
            let ry = rows_top - self.scroll_y;
            if ry + pack_row_h >= rows_top && ry <= self.client_h {
                let row_inner = pack_row_h - self.px(6);
                let b_h = self.px(28);
                let b_w = self.px(158);
                let b_r = pad + card_w - self.px(10);
                let b_top = ry + (row_inner - b_h) / 2;
                if !starter_busy && b_top >= rows_top {
                    out.push(HitRect {
                        rect: RECT {
                            left: b_r - b_w,
                            top: b_top,
                            right: b_r,
                            bottom: b_top + b_h,
                        },
                        action: HitAction::DownloadRecommendedStarter,
                    });
                }
            }
            row_offset = 1;
        }

        if let Some(dir) = models_dir {
            for (idx, pack) in visible_packs.iter().enumerate() {
                let ry = rows_top + (idx as i32 + row_offset) * pack_row_h - self.scroll_y;
                if ry + pack_row_h < rows_top || ry > self.client_h {
                    continue;
                }
                let (btn, info) = self.pack_row_rects(ry, false);
                if btn.top < rows_top {
                    continue;
                }
                push_pack_row_hits(
                    &mut out,
                    self,
                    pack,
                    &dir,
                    &pack_states,
                    &updates,
                    btn,
                    info,
                );
            }
            if self.active_tab == ModelTab::Core {
                for (j, (kind, name)) in custom_onnx_rows(&dir).into_iter().enumerate() {
                    let idx = visible_packs.len() + j;
                    let ry = rows_top + (idx as i32 + row_offset) * pack_row_h - self.scroll_y;
                    let (btn, _) = self.pack_row_rects(ry, false);
                    if btn.top >= rows_top && ry <= self.client_h {
                        out.push(HitRect {
                            rect: btn,
                            action: HitAction::UseCustomOnnx(kind, name),
                        });
                    }
                }
            }
        }

        out
    }
}

#[allow(clippy::too_many_arguments)]
fn push_pack_row_hits(
    out: &mut Vec<HitRect>,
    state: &ManagerState,
    pack: &ModelPackSpec,
    models_dir: &std::path::Path,
    pack_states: &HashMap<String, PackStatus>,
    updates: &HashSet<String>,
    btn: RECT,
    info: RECT,
) {
    let status = pack_states
        .get(&pack.id)
        .cloned()
        .unwrap_or(PackStatus::Available);
    let optional = pack.kind == PackKind::OptionalAddon;
    let removable = can_remove_pack(pack, models_dir);
    let has_update = updates.contains(&pack.id);

    match status {
        PackStatus::Available | PackStatus::Failed(_) => {
            out.push(HitRect {
                rect: btn,
                action: HitAction::InstallPack(pack.id.clone()),
            });
        }
        PackStatus::Installed => {
            out.push(HitRect {
                rect: btn,
                action: if optional {
                    HitAction::EnablePack(pack.id.clone())
                } else {
                    HitAction::UsePack(pack.id.clone())
                },
            });
            if has_update {
                out.push(HitRect {
                    rect: state.remove_rect(info),
                    action: HitAction::UpdatePack(pack.id.clone()),
                });
            } else if removable {
                out.push(HitRect {
                    rect: state.remove_rect(info),
                    action: HitAction::RemovePack(pack.id.clone()),
                });
            }
        }
        PackStatus::InUse => {
            if optional {
                out.push(HitRect {
                    rect: btn,
                    action: HitAction::DisablePack(pack.id.clone()),
                });
            }
            if has_update {
                out.push(HitRect {
                    rect: state.remove_rect(info),
                    action: HitAction::UpdatePack(pack.id.clone()),
                });
            } else if removable {
                out.push(HitRect {
                    rect: state.remove_rect(info),
                    action: HitAction::RemovePack(pack.id.clone()),
                });
            }
        }
        PackStatus::Downloading(_) => {}
    }
}

impl Drop for ManagerState {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.hwnd = 0;
            guard.recording_hotkey = false;
        }
        unsafe {
            if !self.input_brush.is_null() {
                DeleteObject(self.input_brush);
            }
            for f in [
                self.font_header,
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

fn run_manager_window(handle: ManagerHandle) {
    let class_name = to_wide("OcrOnnxManagerClass");

    unsafe {
        let hinstance = GetModuleHandleW(null());
        REGISTER_MANAGER_CLASS.call_once(|| {
            let wc = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(manager_wnd_proc),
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

        let title = to_wide("OCR — Settings");
        let hwnd = CreateWindowExW(
            0,
            class_name.as_ptr(),
            title.as_ptr(),
            WS_POPUP | WS_CLIPCHILDREN,
            200,
            100,
            600,
            760,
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
        let corner_pref: i32 = 2;
        DwmSetWindowAttribute(hwnd, 33, (&corner_pref as *const i32).cast(), 4);
        let border: u32 = BORDER_SUBTLE;
        DwmSetWindowAttribute(hwnd, 34, (&border as *const u32).cast(), 4);

        let dpi = GetDpiForWindow(hwnd);
        let dpi_scale = if dpi == 0 {
            1.0
        } else {
            (dpi as f32 / 96.0).clamp(1.0, 3.0)
        };
        let px = |v: i32| (v as f32 * dpi_scale).round() as i32;

        let mut work = RECT {
            left: 0,
            top: 0,
            right: GetSystemMetrics(SM_CXSCREEN),
            bottom: GetSystemMetrics(SM_CYSCREEN),
        };
        SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut work as *mut RECT).cast(), 0);
        let win_w = px(560).min((work.right - work.left).max(340));
        let win_h = px(640).min((work.bottom - work.top).max(360));
        let wx = work.left + ((work.right - work.left) - win_w) / 2;
        let wy = work.top + ((work.bottom - work.top) - win_h) / 2;
        SetWindowPos(hwnd, null_mut(), wx, wy, win_w, win_h, SWP_NOZORDER);

        let mut cr: RECT = std::mem::zeroed();
        GetClientRect(hwnd, &mut cr);

        let screen_dc = GetDC(null_mut());
        let font_icon = if screen_dc.is_null() {
            null_mut()
        } else {
            let f = create_icon_font(screen_dc, px(12));
            ReleaseDC(null_mut(), screen_dc);
            f
        };
        let disk_cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
        let edit_class = to_wide("EDIT");
        let empty = to_wide("");
        let hex_edit = CreateWindowExW(
            0,
            edit_class.as_ptr(),
            empty.as_ptr(),
            WS_CHILD | ES_AUTOHSCROLL,
            0,
            0,
            96,
            18,
            hwnd,
            null_mut(),
            hinstance,
            null(),
        );
        let vl_url_edit = CreateWindowExW(
            0,
            edit_class.as_ptr(),
            empty.as_ptr(),
            WS_CHILD | ES_AUTOHSCROLL,
            0,
            0,
            260,
            18,
            hwnd,
            null_mut(),
            hinstance,
            null(),
        );
        let font_small = create_font(px(12), 400);
        if !font_small.is_null() {
            if !hex_edit.is_null() {
                SendMessageW(hex_edit, WM_SETFONT, font_small as usize, 1);
            }
            if !vl_url_edit.is_null() {
                SendMessageW(vl_url_edit, WM_SETFONT, font_small as usize, 1);
            }
        }

        let zero_rect = RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        let mut state = Box::new(ManagerState {
            shared: Arc::clone(&handle.shared),
            settings: disk_cfg,
            picker: None,
            hex_edit,
            vl_url_edit,
            vl_url_focused: false,
            input_brush: CreateSolidBrush(INPUT_BG),
            syncing_hex: false,
            dpi_scale,
            client_w: cr.right - cr.left,
            client_h: cr.bottom - cr.top,
            active_tab: ModelTab::Core,
            scroll_y: 0,
            hover_x: -1,
            hover_y: -1,
            tracking_mouse: false,
            min_btn: zero_rect,
            close_btn: zero_rect,
            font_header: create_font(px(13), 600),
            font_title: create_font(px(15), 600),
            font_regular: create_font(px(13), 400),
            font_small,
            font_icon,
        });
        state.update_chrome_rects(cr.right - cr.left, cr.bottom - cr.top);
        sync_vl_url_edit(&state);

        let state_ptr: *mut ManagerState = &mut *state;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr as isize);

        if let Ok(mut guard) = handle.shared.lock() {
            guard.hwnd = hwnd as isize;
            let dir = guard.models_dir.clone();
            let cat = guard.catalog.clone();
            let cat_upd =
                refresh_pack_states(&dir, &cat, &state.settings, &mut guard.pack_states);
            guard.updates = merge_updates(cat_upd, &guard.upstream_updates, &guard.pack_states);
        }

        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);
        SetForegroundWindow(hwnd);

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            if msg.message == WM_KEYDOWN && !hex_edit.is_null() && msg.hwnd == hex_edit {
                let ctrl = GetKeyState(i32::from(VK_CONTROL)) < 0;
                if ctrl && msg.wParam == usize::from(b'A') {
                    SendMessageW(hex_edit, EM_SETSEL, 0, -1);
                    continue;
                }
                if msg.wParam == usize::from(VK_ESCAPE) || msg.wParam == usize::from(VK_RETURN) {
                    PostMessageW(hwnd, WM_USER_CLOSE_PICKER, 0, 0);
                    continue;
                }
            } else if msg.message == WM_KEYDOWN && !vl_url_edit.is_null() && msg.hwnd == vl_url_edit
            {
                let ctrl = GetKeyState(i32::from(VK_CONTROL)) < 0;
                if ctrl && msg.wParam == usize::from(b'A') {
                    SendMessageW(vl_url_edit, EM_SETSEL, 0, -1);
                    continue;
                }
                if msg.wParam == usize::from(VK_RETURN) {
                    PostMessageW(hwnd, WM_USER_SUBMIT_VL_URL, 0, 0);
                    continue;
                }
                if msg.wParam == usize::from(VK_ESCAPE) {
                    SetFocus(hwnd);
                    continue;
                }
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

unsafe extern "system" fn manager_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let state_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut ManagerState };
    if state_ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let state = unsafe { &mut *state_ptr };

    match msg {
        WM_ERASEBKGND => 1,
        WM_GETMINMAXINFO => {
            let mmi = unsafe { &mut *(lparam as *mut MINMAXINFO) };
            mmi.ptMinTrackSize.x = state.px(480);
            mmi.ptMinTrackSize.y = state.px(420);
            0
        }
        WM_SIZE => {
            let cw = (lparam & 0xFFFF) as i16 as i32;
            let ch = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            state.update_chrome_rects(cw, ch);
            state.scroll_y = state.scroll_y.clamp(0, state.max_scroll());
            position_picker_edit(state);
            sync_vl_url_edit(state);
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
            0
        }
        WM_CTLCOLOREDIT => {
            let hdc = wparam as HDC;
            unsafe {
                SetTextColor(hdc, TEXT_WHITE);
                SetBkColor(hdc, INPUT_BG);
            }
            state.input_brush as isize
        }
        WM_COMMAND => {
            let code = (wparam >> 16) & 0xFFFF;
            if code == EN_CHANGE && lparam == state.hex_edit as isize && !state.syncing_hex {
                apply_hex_edit_text(hwnd, state);
            } else if lparam == state.vl_url_edit as isize {
                if code == EN_SETFOCUS {
                    state.vl_url_focused = true;
                    unsafe {
                        InvalidateRect(hwnd, null(), 0);
                    }
                } else if code == EN_KILLFOCUS {
                    state.vl_url_focused = false;
                    sync_vl_url_edit(state);
                    unsafe {
                        InvalidateRect(hwnd, null(), 0);
                    }
                }
            }
            0
        }
        WM_NCHITTEST => unsafe {
            let mut pt = POINT {
                x: (lparam & 0xFFFF) as i16 as i32,
                y: ((lparam >> 16) & 0xFFFF) as i16 as i32,
            };
            ScreenToClient(hwnd, &mut pt);

            if state.over_chrome_button(pt.x, pt.y) {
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
                let over_btn = if let Some((_, sv, hue, done)) = state.picker_geometry() {
                    pt_in_rect(sv, state.hover_x, state.hover_y)
                        || pt_in_rect(hue, state.hover_x, state.hover_y)
                        || pt_in_rect(done, state.hover_x, state.hover_y)
                        || state.over_chrome_button(state.hover_x, state.hover_y)
                } else {
                    state.over_chrome_button(state.hover_x, state.hover_y)
                        || state
                            .compute_buttons()
                            .iter()
                            .any(|b| pt_in_rect(b.rect, state.hover_x, state.hover_y))
                };
                SetCursor(LoadCursorW(null_mut(), if over_btn { IDC_HAND } else { IDC_ARROW }));
                1
            } else {
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
        },
        WM_MOUSEMOVE => unsafe {
            state.hover_x = (lparam & 0xFFFF) as i16 as i32;
            state.hover_y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            if let Some((_, sv, hue, _)) = state.picker_geometry() {
                if let Some(p) = &mut state.picker {
                    match p.drag {
                        PickerDrag::Sv => {
                            let sw = (sv.right - sv.left).max(1) as f32;
                            let sh = (sv.bottom - sv.top).max(1) as f32;
                            p.sat = ((state.hover_x - sv.left) as f32 / sw).clamp(0.0, 1.0);
                            p.val = (1.0 - (state.hover_y - sv.top) as f32 / sh).clamp(0.0, 1.0);
                            apply_picker_color(state);
                        }
                        PickerDrag::Hue => {
                            let hh = (hue.bottom - hue.top).max(1) as f32;
                            p.hue = (((state.hover_y - hue.top) as f32 / hh) * 360.0)
                                .clamp(0.0, 359.9);
                            apply_picker_color(state);
                        }
                        PickerDrag::None => {}
                    }
                }
            }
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
            let delta = ((wparam >> 16) & 0xFFFF) as i16;
            let step = state.px(44);
            let next = if delta > 0 {
                state.scroll_y - step
            } else {
                state.scroll_y + step
            };
            state.scroll_y = next.clamp(0, state.max_scroll());
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
            0
        }
        WM_LBUTTONDOWN => {
            let x = (lparam & 0xFFFF) as i16 as i32;
            let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            if pt_in_rect(state.close_btn, x, y) {
                if let Ok(mut g) = state.shared.lock() {
                    g.recording_hotkey = false;
                }
                close_picker_ui(hwnd, state);
                unsafe {
                    ShowWindow(hwnd, SW_HIDE);
                }
                return 0;
            }
            if pt_in_rect(state.min_btn, x, y) {
                unsafe {
                    ShowWindow(hwnd, SW_MINIMIZE);
                }
                return 0;
            }
            if let Some((card, sv, hue, done)) = state.picker_geometry() {
                if pt_in_rect(done, x, y) || !pt_in_rect(card, x, y) {
                    close_picker_ui(hwnd, state);
                    return 0;
                }
                if let Some(p) = &mut state.picker {
                    if pt_in_rect(sv, x, y) {
                        p.drag = PickerDrag::Sv;
                        let sw = (sv.right - sv.left).max(1) as f32;
                        let sh = (sv.bottom - sv.top).max(1) as f32;
                        p.sat = ((x - sv.left) as f32 / sw).clamp(0.0, 1.0);
                        p.val = (1.0 - (y - sv.top) as f32 / sh).clamp(0.0, 1.0);
                        apply_picker_color(state);
                        unsafe {
                            SetCapture(hwnd);
                            InvalidateRect(hwnd, null(), 0);
                        }
                    } else if pt_in_rect(hue, x, y) {
                        p.drag = PickerDrag::Hue;
                        let hh = (hue.bottom - hue.top).max(1) as f32;
                        p.hue = (((y - hue.top) as f32 / hh) * 360.0).clamp(0.0, 359.9);
                        apply_picker_color(state);
                        unsafe {
                            SetCapture(hwnd);
                            InvalidateRect(hwnd, null(), 0);
                        }
                    }
                }
                return 0;
            }
            if let Some(hit) = state
                .compute_buttons()
                .into_iter()
                .find(|b| pt_in_rect(b.rect, x, y))
            {
                handle_button(hwnd, state, hit.action);
            }
            0
        }
        WM_LBUTTONUP | WM_CANCELMODE => {
            if let Some(p) = &mut state.picker {
                if p.drag != PickerDrag::None {
                    p.drag = PickerDrag::None;
                    unsafe {
                        ReleaseCapture();
                    }
                    save_settings_to_config(&state.settings);
                }
            }
            0
        }
        WM_KEYDOWN | WM_SYSKEYDOWN => {
            let vk = wparam as u32;
            let recording = state
                .shared
                .lock()
                .map(|g| g.recording_hotkey)
                .unwrap_or(false);
            if !recording {
                if state.picker.is_some()
                    && (vk == u32::from(VK_ESCAPE) || vk == u32::from(VK_RETURN))
                {
                    close_picker_ui(hwnd, state);
                } else if vk == u32::from(VK_ESCAPE) {
                    unsafe {
                        ShowWindow(hwnd, SW_HIDE);
                    }
                }
                return 0;
            }

            if vk == u32::from(VK_ESCAPE) {
                if let Ok(mut g) = state.shared.lock() {
                    g.recording_hotkey = false;
                    g.shortcut_status.clear();
                }
                unsafe {
                    InvalidateRect(hwnd, null(), 0);
                }
                return 0;
            }

            // Backspace (0x08) or Delete (0x2E) clears the global shortcut.
            if vk == 0x08 || vk == 0x2E {
                let rebind_cb = state.shared.lock().ok().map(|g| Arc::clone(&g.on_rebind));
                if let Some(cb) = rebind_cb {
                    if cb(0, 0).is_ok() {
                        if let Ok(mut g) = state.shared.lock() {
                            g.hotkey_mods = 0;
                            g.hotkey_vk = 0;
                            g.recording_hotkey = false;
                            g.shortcut_status = "Shortcut cleared".to_string();
                        }
                    }
                }
                unsafe {
                    InvalidateRect(hwnd, null(), 0);
                }
                return 0;
            }

            if !is_supported_hotkey_vk(vk) {
                return 0;
            }

            let mods = unsafe { current_key_modifiers() };
            if mods == 0 {
                if let Ok(mut g) = state.shared.lock() {
                    g.shortcut_status = "Include Win, Ctrl, Shift, or Alt".to_string();
                }
                unsafe {
                    InvalidateRect(hwnd, null(), 0);
                }
                return 0;
            }

            let rebind_cb = state.shared.lock().ok().map(|g| Arc::clone(&g.on_rebind));
            if let Some(cb) = rebind_cb {
                match cb(mods, vk) {
                    Ok(()) => {
                        if let Ok(mut g) = state.shared.lock() {
                            g.hotkey_mods = mods;
                            g.hotkey_vk = vk;
                            g.recording_hotkey = false;
                            g.shortcut_status = "Shortcut updated".to_string();
                        }
                    }
                    Err(err) => {
                        if let Ok(mut g) = state.shared.lock() {
                            g.recording_hotkey = false;
                            g.shortcut_status = err;
                        }
                    }
                }
            }
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
            0
        }
        WM_ACTIVATE => {
            if (wparam & 0xFFFF) != 0 {
                if let Ok(mut g) = state.shared.lock() {
                    let dir = g.models_dir.clone();
                    let cat = g.catalog.clone();
                    let cat_upd =
                        refresh_pack_states(&dir, &cat, &state.settings, &mut g.pack_states);
                    g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                }
                unsafe {
                    InvalidateRect(hwnd, null(), 0);
                }
            }
            0
        }
        WM_USER_REFRESH => {
            state.settings = AppSettings::load_or_default(&AppSettings::default_config_path());
            if let Ok(mut g) = state.shared.lock() {
                let dir = g.models_dir.clone();
                let cat = g.catalog.clone();
                let cat_upd =
                    refresh_pack_states(&dir, &cat, &state.settings, &mut g.pack_states);
                g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
            }
            state.scroll_y = state.scroll_y.clamp(0, state.max_scroll());
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
            0
        }
        WM_USER_SUBMIT_VL_URL => {
            handle_button(hwnd, state, HitAction::SubmitVlLink);
            0
        }
        WM_USER_CLEAR_VL_URL => {
            if !state.vl_url_edit.is_null() {
                let empty = to_wide("");
                unsafe {
                    SendMessageW(state.vl_url_edit, WM_SETTEXT, 0, empty.as_ptr() as isize);
                }
                sync_vl_url_edit(state);
            }
            0
        }
        WM_USER_CLOSE_PICKER => {
            close_picker_ui(hwnd, state);
            0
        }
        WM_USER_SHOW => unsafe {
            ShowWindow(hwnd, SW_RESTORE);
            ShowWindow(hwnd, SW_SHOW);
            SetForegroundWindow(hwnd);
            0
        },
        WM_CLOSE => unsafe {
            if let Ok(mut g) = state.shared.lock() {
                g.recording_hotkey = false;
            }
            ShowWindow(hwnd, SW_HIDE);
            0
        },
        WM_PAINT => {
            unsafe {
                paint_manager(hwnd, state);
            }
            0
        }
        WM_DESTROY => 0,
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn handle_button(hwnd: HWND, state: &mut ManagerState, action: HitAction) {
    match action {
        HitAction::ToggleRecordHotkey => {
            if let Ok(mut g) = state.shared.lock() {
                g.recording_hotkey = !g.recording_hotkey;
                g.shortcut_status = if g.recording_hotkey {
                    "Press new key combo (Esc cancels)...".to_string()
                } else {
                    String::new()
                };
            }
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::ToggleParsing => {
            state.settings.parsing_enabled = !state.settings.parsing_enabled;
            save_settings_to_config(&state.settings);
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::ToggleMarkdownTables => {
            state.settings.markdown_tables = !state.settings.markdown_tables;
            if matches!(state.settings.format, FormatMode::Table | FormatMode::Markdown) {
                state.settings.format = if state.settings.markdown_tables {
                    FormatMode::Markdown
                } else {
                    FormatMode::Table
                };
            }
            save_settings_to_config(&state.settings);
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::ToggleToastPreview => {
            state.settings.toast_preview = !state.settings.toast_preview;
            save_settings_to_config(&state.settings);
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::ToggleOpenEditor => {
            state.settings.open_editor_after_grab = !state.settings.open_editor_after_grab;
            save_settings_to_config(&state.settings);
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::ToggleDarkFix => {
            state.settings.dark_mode_fix = !state.settings.dark_mode_fix;
            save_settings_to_config(&state.settings);
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::ToggleUpscale => {
            state.settings.upscale_small = !state.settings.upscale_small;
            save_settings_to_config(&state.settings);
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::ToggleStartup => {
            let cur = is_run_at_startup();
            if let Err(err) = set_run_at_startup(!cur) {
                if let Ok(mut g) = state.shared.lock() {
                    g.shortcut_status = err;
                }
            }
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::FocusVlUrlInput => {
            if !state.vl_url_edit.is_null() {
                state.vl_url_focused = true;
                sync_vl_url_edit(state);
                unsafe {
                    SetFocus(state.vl_url_edit);
                    InvalidateRect(hwnd, null(), 0);
                }
            }
        }
        HitAction::SelectTab(tab) => {
            if state.active_tab != tab {
                state.active_tab = tab;
                state.scroll_y = 0;
                sync_vl_url_edit(state);
                unsafe {
                    InvalidateRect(hwnd, null(), 0);
                }
            }
        }
        HitAction::ToggleHdMode => {
            let ready = state.shared.lock().ok().and_then(|g| {
                state
                    .settings
                    .resolve_vl_paths_with_catalog(&g.models_dir, &g.catalog)
            });
            if let Some(hp) = ready {
                state.settings.hd_model = hp.model_id;
                state.settings.vl_pack_id = hp.custom_name.is_none().then(|| hp.key_id);
                state.settings.custom_vl_model = hp.custom_name;
                state.settings.hd_mode = !state.settings.hd_mode;
                save_settings_to_config(&state.settings);
            } else {
                state.settings.hd_mode = false;
                state.active_tab = ModelTab::Vl;
                state.scroll_y = 0;
                sync_vl_url_edit(state);
                if let Ok(mut g) = state.shared.lock() {
                    g.shortcut_status = "Install any VL model below first".to_string();
                }
            }
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::EditAccentColor => {
            let color = state.settings.accent_color;
            let (h, s, v) = bgr_to_hsv(color);
            state.picker = Some(ColorPickerState {
                target: ColorTarget::Accent,
                hue: h,
                sat: s,
                val: v,
                drag: PickerDrag::None,
            });
            sync_vl_url_edit(state);
            open_picker_edit(hwnd, state, color);
        }
        HitAction::EditSelectionColor => {
            let color = state.settings.selection_color;
            let (h, s, v) = bgr_to_hsv(color);
            state.picker = Some(ColorPickerState {
                target: ColorTarget::Selection,
                hue: h,
                sat: s,
                val: v,
                drag: PickerDrag::None,
            });
            sync_vl_url_edit(state);
            open_picker_edit(hwnd, state, color);
        }
        HitAction::ResetColors => {
            state.settings.accent_color = DEFAULT_ACCENT_BGR;
            state.settings.selection_color = DEFAULT_SELECTION_BGR;
            save_settings_to_config(&state.settings);
            close_picker_ui(hwnd, state);
        }
        HitAction::DownloadRecommendedStarter => {
            spawn_starter_install(Arc::clone(&state.shared));
        }
        HitAction::CheckUpdates => {
            spawn_update_check(Arc::clone(&state.shared));
        }
        HitAction::UpdateAll => {
            spawn_update_all(Arc::clone(&state.shared));
        }
        HitAction::ToggleVlFolder(folder_id) => {
            let fetch_spec = {
                let Ok(mut g) = state.shared.lock() else {
                    return;
                };
                if g.expanded_folders.contains(&folder_id) {
                    g.expanded_folders.remove(&folder_id);
                    None
                } else {
                    g.expanded_folders.insert(folder_id.clone());
                    let has_packs = !g.catalog.packs_for_vl_folder(&folder_id).is_empty();
                    let already_fetched = (g.fetched_folders.contains(&folder_id) && has_packs)
                        || g.loading_folders.contains(&folder_id);
                    if !already_fetched {
                        let spec = g
                            .catalog
                            .all_vl_repos()
                            .into_iter()
                            .find(|r| r.id == folder_id);
                        if spec.is_some() {
                            g.loading_folders.insert(folder_id.clone());
                        }
                        spec
                    } else {
                        None
                    }
                }
            };
            if let Some(folder) = fetch_spec {
                spawn_vl_folder_fetch(Arc::clone(&state.shared), folder);
            }
            state.scroll_y = state.scroll_y.clamp(0, state.max_scroll());
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::RemoveVlFolder(folder_id) => {
            let mut store = CustomVlRepoStore::load();
            if store.remove_by_id(&folder_id) {
                if let Ok(mut g) = state.shared.lock() {
                    g.expanded_folders.remove(&folder_id);
                    g.fetched_folders.remove(&folder_id);
                    g.catalog.packs.retain(|p| p.folder_id.as_deref() != Some(folder_id.as_str()));
                    let dir = g.models_dir.clone();
                    let cat = g.catalog.clone();
                    let cat_upd =
                        refresh_pack_states(&dir, &cat, &state.settings, &mut g.pack_states);
                    g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                }
                state.scroll_y = state.scroll_y.clamp(0, state.max_scroll());
                unsafe {
                    InvalidateRect(hwnd, null(), 0);
                }
            }
        }
        HitAction::SubmitVlLink if state.active_tab == ModelTab::Core => {
            let input = read_edit_text(state.vl_url_edit);
            let Ok((dir, hwnd_raw)) = state.shared.lock().map(|mut g| {
                g.link_status = "Downloading ONNX model...".to_string();
                (g.models_dir.clone(), g.hwnd)
            }) else {
                return;
            };
            let shared = Arc::clone(&state.shared);
            thread::spawn(move || {
                let result = ocr_app::models::add_custom_onnx(&dir, &input);
                let ok = result.is_ok();
                if let Ok(mut g) = shared.lock() {
                    g.link_status = result.unwrap_or_else(|e| e);
                }
                unsafe {
                    if ok {
                        PostMessageW(hwnd_raw as HWND, WM_USER_CLEAR_VL_URL, 0, 0);
                    }
                    PostMessageW(hwnd_raw as HWND, WM_USER_REFRESH, 0, 0);
                }
            });
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::OpenCustomVlFolder if state.active_tab == ModelTab::Core => {
            if let Ok(g) = state.shared.lock() {
                let custom = g.models_dir.join("custom");
                let _ = fs::create_dir_all(custom.join("det"));
                let _ = fs::create_dir_all(custom.join("rec"));
                let _ = std::process::Command::new("explorer").arg(&custom).spawn();
            }
        }
        HitAction::UseCustomOnnx(kind, name) => {
            let field = if kind == "det" {
                &mut state.settings.custom_det
            } else {
                &mut state.settings.custom_rec
            };
            *field = (field.as_deref() != Some(name.as_str())).then_some(name);
            save_settings_to_config(&state.settings);
            let reload_cb = {
                let Ok(mut g) = state.shared.lock() else {
                    return;
                };
                let (d, cat) = (g.models_dir.clone(), g.catalog.clone());
                let cat_upd = refresh_pack_states(&d, &cat, &state.settings, &mut g.pack_states);
                g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                Arc::clone(&g.on_models_changed)
            };
            let _ = reload_cb();
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::SubmitVlLink => {
            let raw = read_edit_text(state.vl_url_edit);
            match parse_user_vl_link(&raw) {
                Ok(parsed) => {
                    if let Ok(mut g) = state.shared.lock() {
                        g.link_status = "Fetching Hugging Face repo...".to_string();
                    }
                    unsafe {
                        InvalidateRect(hwnd, null(), 0);
                    }
                    spawn_add_vl_link(Arc::clone(&state.shared), parsed);
                }
                Err(err) => {
                    if let Ok(mut g) = state.shared.lock() {
                        g.link_status = err;
                    }
                    unsafe {
                        InvalidateRect(hwnd, null(), 0);
                    }
                }
            }
        }
        HitAction::InstallPack(id) => {
            spawn_pack_install(Arc::clone(&state.shared), id, false);
        }
        HitAction::UpdatePack(id) => {
            spawn_pack_install(Arc::clone(&state.shared), id, true);
        }
        HitAction::UsePack(id) | HitAction::EnablePack(id) => {
            apply_pack_selection(hwnd, state, &id, true);
        }
        HitAction::DisablePack(id) => {
            apply_pack_selection(hwnd, state, &id, false);
        }
        HitAction::RemovePack(id) => {
            remove_pack(Arc::clone(&state.shared), &id);
        }
        HitAction::UseCustomVl(name) => {
            state.settings.custom_vl_model = Some(name);
            state.settings.vl_pack_id = None;
            state.settings.hd_mode = true;
            save_settings_to_config(&state.settings);
            let (dir, reload_cb) = {
                let Ok(mut g) = state.shared.lock() else {
                    return;
                };
                let d = g.models_dir.clone();
                let cat = g.catalog.clone();
                let cat_upd = refresh_pack_states(&d, &cat, &state.settings, &mut g.pack_states);
                g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                (d, Arc::clone(&g.on_models_changed))
            };
            thread::spawn(move || {
                let _ = ensure_llama_server_installed(&dir);
            });
            let _ = reload_cb();
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::RemoveCustomVl(name) => {
            let (dir, cat, reload_cb) = {
                let Ok(g) = state.shared.lock() else {
                    return;
                };
                (
                    g.models_dir.clone(),
                    g.catalog.clone(),
                    Arc::clone(&g.on_models_changed),
                )
            };
            let _ = reload_cb();
            let cfg_path = AppSettings::default_config_path();
            let mut cfg = AppSettings::load_or_default(&cfg_path);
            if remove_custom_vl_model(&dir, &cat, &name, &mut cfg) {
                let _ = cfg.save(&cfg_path);
                state.settings = cfg;
            }
            if let Ok(mut g) = state.shared.lock() {
                let c = g.catalog.clone();
                let cat_upd = refresh_pack_states(&dir, &c, &state.settings, &mut g.pack_states);
                g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
            }
            unsafe {
                InvalidateRect(hwnd, null(), 0);
            }
        }
        HitAction::OpenCustomVlFolder => {
            if let Ok(g) = state.shared.lock() {
                let custom_dir = g.models_dir.join("vlm").join("custom");
                let _ = fs::create_dir_all(&custom_dir);
                let readme = custom_dir.join("README.txt");
                if !readme.exists() {
                    let _ = fs::write(
                        &readme,
                        "Place each custom GGUF VL model in its own subfolder here:\r\n\
                         \r\n\
                         models\\hd\\custom\\MyModel\\\r\n\
                           - model.gguf         (any vision GGUF supported by llama.cpp)\r\n\
                           - mmproj-model.gguf  (matching vision projector containing 'mmproj')\r\n\
                           - prompt.txt         (optional custom OCR prompt)\r\n\
                           - template.jinja     (optional chat template)\r\n",
                    );
                }
                let _ = Command::new("explorer.exe").arg(&custom_dir).spawn();
                let dir_clone = g.models_dir.clone();
                thread::spawn(move || {
                    let _ = ensure_llama_server_installed(&dir_clone);
                });
            }
        }
    }
}

fn sync_vl_url_edit(state: &ManagerState) {
    if state.vl_url_edit.is_null() {
        return;
    }
    let has_text = !read_edit_text(state.vl_url_edit).is_empty();
    let visible = state.active_tab != ModelTab::TablesOther
        && state.picker.is_none()
        && (state.vl_url_focused || has_text);
    if visible {
        let (input_box, _, _) = state.vl_bar_rects();
        let edit_h = state.px(16).min((input_box.bottom - input_box.top - state.px(6)).max(12));
        let edit_x = input_box.left + state.px(10);
        let edit_y = (input_box.top + input_box.bottom - edit_h) / 2;
        let edit_w = (input_box.right - input_box.left - state.px(20)).max(32);
        unsafe {
            MoveWindow(state.vl_url_edit, edit_x, edit_y, edit_w, edit_h, 1);
            ShowWindow(state.vl_url_edit, SW_SHOW);
        }
    } else {
        unsafe {
            ShowWindow(state.vl_url_edit, SW_HIDE);
        }
    }
}

fn apply_pack_selection(hwnd: HWND, state: &mut ManagerState, pack_id: &str, enable: bool) {
    let spec = state
        .shared
        .lock()
        .ok()
        .and_then(|g| g.catalog.find_pack(pack_id).cloned());
    let Some(spec) = spec else {
        return;
    };

    match spec.kind {
        PackKind::DetectorMedium | PackKind::DetectorSmall => {
            state.settings.custom_det = None;
            if let Some(v) = spec.kind.detector_variant() {
                state.settings.det_variant = v;
            }
        }
        PackKind::RecognizerMedium | PackKind::RecognizerSmall => {
            state.settings.custom_rec = None;
            if let Some(v) = spec.kind.recognizer_variant() {
                state.settings.rec_variant = v;
            }
        }
        PackKind::BaseTable => {}
        PackKind::OptionalAddon => match pack_id {
            "cyr_v6" | "cyr_small" => {
                    state.settings.use_cyrillic_model = enable;
                    if enable {
                        state.settings.cyrillic_variant = if pack_id == "cyr_small" {
                            ocr_core::ModelVariant::Small
                        } else {
                            ocr_core::ModelVariant::Medium
                        };
                    }
                }
            "doc_ori" => state.settings.use_doc_ori = enable,
            "line_ori" => state.settings.use_line_ori = enable,
            "table_ppv3_wired" | "table_ppv3_wireless" => {
                state.settings.use_pp_structure_table = enable;
            }
            _ => return,
        },
        PackKind::VlGguf => {
            if let Some(id) = HdModelId::from_key(&spec.id) {
                state.settings.hd_model = id;
            }
            state.settings.vl_pack_id = Some(spec.id.clone());
            state.settings.custom_vl_model = None;
            state.settings.hd_mode = true;
        }
    }

    save_settings_to_config(&state.settings);

    let reload_cb = {
        let Ok(mut g) = state.shared.lock() else {
            return;
        };
        let dir = g.models_dir.clone();
        let cat = g.catalog.clone();
        let cat_upd = refresh_pack_states(&dir, &cat, &state.settings, &mut g.pack_states);
        g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
        Arc::clone(&g.on_models_changed)
    };
    let _ = reload_cb();
    unsafe {
        InvalidateRect(hwnd, null(), 0);
    }
}

fn position_picker_edit(state: &ManagerState) {
    if state.hex_edit.is_null() {
        return;
    }
    let Some((card, _, _, done)) = state.picker_geometry() else {
        return;
    };
    let preview_right = card.left + state.px(36);
    let hex_left = preview_right + state.px(8);
    let hex_right = done.left - state.px(8);
    let edit_h = state.px(16).min((done.bottom - done.top - state.px(4)).max(12));
    let edit_x = hex_left + state.px(7);
    let edit_y = (done.top + done.bottom - edit_h) / 2;
    let edit_w = (hex_right - hex_left - state.px(14)).max(24);
    unsafe {
        MoveWindow(state.hex_edit, edit_x, edit_y, edit_w, edit_h, 1);
    }
}

fn open_picker_edit(hwnd: HWND, state: &mut ManagerState, bgr: u32) {
    position_picker_edit(state);
    if !state.hex_edit.is_null() {
        state.syncing_hex = true;
        let wide = to_wide(&format_bgr_hex(bgr));
        unsafe {
            SendMessageW(state.hex_edit, WM_SETTEXT, 0, wide.as_ptr() as isize);
            ShowWindow(state.hex_edit, SW_SHOW);
            SetFocus(state.hex_edit);
            SendMessageW(state.hex_edit, EM_SETSEL, 0, -1);
        }
        state.syncing_hex = false;
    }
    unsafe {
        InvalidateRect(hwnd, null(), 0);
    }
}

fn close_picker_ui(hwnd: HWND, state: &mut ManagerState) {
    state.picker = None;
    if !state.hex_edit.is_null() {
        unsafe {
            ShowWindow(state.hex_edit, SW_HIDE);
            SetFocus(hwnd);
        }
    }
    sync_vl_url_edit(state);
    unsafe {
        InvalidateRect(hwnd, null(), 0);
    }
}

fn apply_hex_edit_text(hwnd: HWND, state: &mut ManagerState) {
    let raw = read_edit_text(state.hex_edit);
    let trimmed = raw.trim().trim_start_matches('#');
    let cleaned = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if cleaned.len() != 6 {
        return;
    }
    let Ok(rgb) = u32::from_str_radix(cleaned, 16) else {
        return;
    };
    let (r, g, b) = ((rgb >> 16) & 0xFF, (rgb >> 8) & 0xFF, rgb & 0xFF);
    let bgr = (b << 16) | (g << 8) | r;
    let Some(p) = &mut state.picker else {
        return;
    };
    let (h, s, v) = bgr_to_hsv(bgr);
    p.hue = h;
    p.sat = s;
    p.val = v;
    match p.target {
        ColorTarget::Accent => state.settings.accent_color = bgr,
        ColorTarget::Selection => state.settings.selection_color = bgr,
    }
    save_settings_to_config(&state.settings);
    unsafe {
        InvalidateRect(hwnd, null(), 0);
    }
}

fn apply_picker_color(state: &mut ManagerState) {
    let Some(p) = &state.picker else {
        return;
    };
    let bgr = hsv_to_bgr(p.hue, p.sat, p.val);
    match p.target {
        ColorTarget::Accent => state.settings.accent_color = bgr,
        ColorTarget::Selection => state.settings.selection_color = bgr,
    }
    if !state.hex_edit.is_null() {
        state.syncing_hex = true;
        let wide = to_wide(&format_bgr_hex(bgr));
        unsafe {
            SendMessageW(state.hex_edit, WM_SETTEXT, 0, wide.as_ptr() as isize);
        }
        state.syncing_hex = false;
    }
    save_settings_to_config(&state.settings);
}

fn save_settings_to_config(updated: &AppSettings) {
    let path = AppSettings::default_config_path();
    let mut cfg = AppSettings::load_or_default(&path);
    cfg.parsing_enabled = updated.parsing_enabled;
    cfg.markdown_tables = updated.markdown_tables;
    if matches!(cfg.format, FormatMode::Table | FormatMode::Markdown) {
        cfg.format = if cfg.markdown_tables {
            FormatMode::Markdown
        } else {
            FormatMode::Table
        };
    }
    cfg.toast_preview = updated.toast_preview;
    cfg.open_editor_after_grab = updated.open_editor_after_grab;
    cfg.dark_mode_fix = updated.dark_mode_fix;
    cfg.upscale_small = updated.upscale_small;
    cfg.hd_mode = updated.hd_mode;
    cfg.hd_model = updated.hd_model;
    cfg.vl_pack_id = updated.vl_pack_id.clone();
    cfg.custom_vl_model = updated.custom_vl_model.clone();
    cfg.custom_det = updated.custom_det.clone();
    cfg.custom_rec = updated.custom_rec.clone();
    cfg.det_variant = updated.det_variant;
    cfg.rec_variant = updated.rec_variant;
    cfg.use_cyrillic_model = updated.use_cyrillic_model;
    cfg.cyrillic_variant = updated.cyrillic_variant;
    cfg.use_doc_ori = updated.use_doc_ori;
    cfg.use_line_ori = updated.use_line_ori;
    cfg.use_pp_structure_table = updated.use_pp_structure_table;
    cfg.accent_color = updated.accent_color;
    cfg.selection_color = updated.selection_color;
    let _ = cfg.save(&path);
}

fn spawn_update_check(shared: Arc<Mutex<SharedManager>>) {
    let (dir, cat, hwnd) = {
        let Ok(mut g) = shared.lock() else {
            return;
        };
        if g.checking_updates || g.updating_all {
            return;
        }
        g.checking_updates = true;
        g.update_status = "Checking...".to_string();
        (g.models_dir.clone(), g.catalog.clone(), g.hwnd)
    };
    if hwnd != 0 {
        unsafe {
            PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
        }
    }

    thread::spawn(move || {
        let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
        let res = check_all_updates(&dir, &cat, &cfg);
        let hwnd = {
            let Ok(mut g) = shared.lock() else {
                return;
            };
            g.checking_updates = false;
            if let Some(new_cat) = res.catalog {
                g.catalog = new_cat;
            }
            g.upstream_updates = res.upstream_updates;
            g.llama_update_tag = res.llama_update_tag;
            let c = g.catalog.clone();
            let cat_upd = refresh_pack_states(&dir, &c, &cfg, &mut g.pack_states);
            g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
            let total = g.updates.len() + usize::from(g.llama_update_tag.is_some());
            g.update_status = if total > 0 {
                String::new()
            } else if let Some(newer) = res.newer_vl_release {
                format!("{newer} in VL")
            } else if res.error.is_some() {
                "Check failed".to_string()
            } else {
                "Up to date".to_string()
            };
            g.hwnd
        };
        if hwnd != 0 {
            unsafe {
                PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
            }
        }
    });
}

fn spawn_update_all(shared: Arc<Mutex<SharedManager>>) {
    let (dir, packs, update_llama, has_vl, reload_cb) = {
        let Ok(mut g) = shared.lock() else {
            return;
        };
        if g.updating_all || g.checking_updates {
            return;
        }
        let packs: Vec<ModelPackSpec> = g
            .catalog
            .packs
            .iter()
            .filter(|p| g.updates.contains(&p.id))
            .cloned()
            .collect();
        let update_llama = g.llama_update_tag.is_some();
        if packs.is_empty() && !update_llama {
            return;
        }
        let has_vl = update_llama || packs.iter().any(|p| p.kind == PackKind::VlGguf);
        g.updating_all = true;
        let total = packs.len() + usize::from(update_llama);
        g.update_status = format!("Updating 1/{total}...");
        let hwnd = g.hwnd;
        if hwnd != 0 {
            unsafe {
                PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
            }
        }
        (
            g.models_dir.clone(),
            packs,
            update_llama,
            has_vl,
            Arc::clone(&g.on_models_changed),
        )
    };

    thread::spawn(move || {
        // Stop any running `llama-server.exe` before updating VL weights or runtime binaries.
        if has_vl {
            let _ = reload_cb();
        }
        let total = packs.len() + usize::from(update_llama);
        let mut any_ok = false;
        let mut failures = 0usize;

        for (idx, spec) in packs.into_iter().enumerate() {
            let pid = spec.id.clone();
            if let Ok(mut g) = shared.lock() {
                g.update_status = format!("Updating {}/{total}...", idx + 1);
                g.pack_states
                    .insert(pid.clone(), PackStatus::Downloading("Starting...".to_string()));
                let hwnd = g.hwnd;
                if hwnd != 0 {
                    unsafe {
                        PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
                    }
                }
            }

            let prog_shared = Arc::clone(&shared);
            let prog_id = pid.clone();
            let res = download_model_pack(&dir, &spec, true, |step| {
                if let Ok(mut g) = prog_shared.lock() {
                    g.pack_states
                        .insert(prog_id.clone(), PackStatus::Downloading(step.to_string()));
                    let hwnd = g.hwnd;
                    if hwnd != 0 {
                        unsafe {
                            PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
                        }
                    }
                }
            });

            let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
            if let Ok(mut g) = shared.lock() {
                match res {
                    Ok(()) => {
                        any_ok = true;
                        g.pack_states.remove(&pid);
                        g.upstream_updates.remove(&pid);
                    }
                    Err(err) => {
                        failures += 1;
                        g.pack_states.insert(pid.clone(), PackStatus::Failed(err));
                    }
                }
                let cat = g.catalog.clone();
                let cat_upd = refresh_pack_states(&dir, &cat, &cfg, &mut g.pack_states);
                g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                let hwnd = g.hwnd;
                if hwnd != 0 {
                    unsafe {
                        PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
                    }
                }
            }
        }

        if update_llama {
            if let Ok(mut g) = shared.lock() {
                g.update_status = format!("Updating {total}/{total}...");
                let hwnd = g.hwnd;
                if hwnd != 0 {
                    unsafe {
                        PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
                    }
                }
            }
            match update_llama_server(&dir) {
                Ok(_) => {
                    any_ok = true;
                    if let Ok(mut g) = shared.lock() {
                        g.llama_update_tag = None;
                    }
                }
                Err(_) => {
                    failures += 1;
                }
            }
        }

        let hwnd = {
            let Ok(mut g) = shared.lock() else {
                return;
            };
            g.updating_all = false;
            g.update_status = if failures > 0 {
                format!("{failures} failed")
            } else {
                "Updated".to_string()
            };
            g.hwnd
        };
        if any_ok {
            let _ = reload_cb();
        }
        if hwnd != 0 {
            unsafe {
                PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
            }
        }
    });
}

fn spawn_vl_folder_fetch(shared: Arc<Mutex<SharedManager>>, folder: CatalogVlRepo) {
    thread::spawn(move || {
        let mut cache = RepoTreeCache::load();
        let res = resolve_folder_packs(&folder, &mut cache, true);
        let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
        let hwnd = {
            let Ok(mut g) = shared.lock() else {
                return;
            };
            g.loading_folders.remove(&folder.id);
            match res {
                Ok(packs) => {
                    g.fetched_folders.insert(folder.id.clone());
                    g.folder_errors.remove(&folder.id);
                    g.catalog.merge_dynamic_packs(packs);
                    let dir = g.models_dir.clone();
                    let cat = g.catalog.clone();
                    let cat_upd = refresh_pack_states(&dir, &cat, &cfg, &mut g.pack_states);
                    g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                }
                Err(err) => {
                    g.folder_errors.insert(folder.id.clone(), err);
                }
            }
            g.hwnd
        };
        if hwnd != 0 {
            unsafe {
                PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
            }
        }
    });
}

fn spawn_add_vl_link(shared: Arc<Mutex<SharedManager>>, parsed: ParsedVlLink) {
    thread::spawn(move || {
        let mut cache = RepoTreeCache::load();
        match parsed {
            ParsedVlLink::HfRepo { owner, repo } => {
                let repo_id = format!("{owner}/{repo}");
                let folder = CatalogVlRepo {
                    id: sanitize_id(&repo_id),
                    name: repo.clone(),
                    repos: vec![repo_id.clone()],
                    mmproj_rel: None,
                    mmproj_url: None,
                    mmproj_min_bytes: None,
                    chat_template_repo: None,
                    chat_template_rel: None,
                    chat_template_url: None,
                    prompt_preset: "verbatim".to_string(),
                    flash_attn: true,
                    user_added: true,
                };
                match resolve_folder_packs(&folder, &mut cache, true) {
                    Ok(packs) if !packs.is_empty() => {
                        let count = packs.len();
                        let mut store = CustomVlRepoStore::load();
                        store.add_or_update(folder.clone());
                        let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
                        let hwnd = {
                            let Ok(mut g) = shared.lock() else {
                                return;
                            };
                            g.catalog.merge_dynamic_packs(packs);
                            g.expanded_folders.insert(folder.id.clone());
                            g.fetched_folders.insert(folder.id.clone());
                            g.link_status = format!("Added {repo_id} ({count} quants)");
                            let dir = g.models_dir.clone();
                            let cat = g.catalog.clone();
                            g.updates = refresh_pack_states(&dir, &cat, &cfg, &mut g.pack_states);
                            g.hwnd
                        };
                        if hwnd != 0 {
                            unsafe {
                                PostMessageW(hwnd as HWND, WM_USER_CLEAR_VL_URL, 0, 0);
                                PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
                            }
                        }
                    }
                    Ok(_) => set_link_status(&shared, format!("No GGUF models found in {repo_id}")),
                    Err(err) => set_link_status(&shared, err),
                }
            }
            ParsedVlLink::HfGgufFile {
                owner,
                repo,
                branch,
                file_path,
            } => match resolve_direct_gguf_pack(&owner, &repo, &branch, &file_path, &mut cache) {
                Ok((folder, pack)) => {
                    let pack_id = pack.id.clone();
                    let pack_name = pack.name.clone();
                    let mut store = CustomVlRepoStore::load();
                    store.add_or_update(folder.clone());
                    let all_folder_packs = resolve_folder_packs(&folder, &mut cache, false)
                        .unwrap_or_default();
                    let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
                    let hwnd = {
                        let Ok(mut g) = shared.lock() else {
                            return;
                        };
                        g.catalog.merge_dynamic_packs(vec![pack]);
                        g.catalog.merge_dynamic_packs(all_folder_packs);
                        g.expanded_folders.insert(folder.id.clone());
                        g.fetched_folders.insert(folder.id.clone());
                        g.link_status = format!("Installing {pack_name}...");
                        let dir = g.models_dir.clone();
                        let cat = g.catalog.clone();
                        g.updates = refresh_pack_states(&dir, &cat, &cfg, &mut g.pack_states);
                        g.hwnd
                    };
                    if hwnd != 0 {
                        unsafe {
                            PostMessageW(hwnd as HWND, WM_USER_CLEAR_VL_URL, 0, 0);
                            PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
                        }
                    }
                    spawn_pack_install(shared, pack_id, false);
                }
                Err(err) => set_link_status(&shared, err),
            },
        }
    });
}

fn set_link_status(shared: &Arc<Mutex<SharedManager>>, msg: String) {
    if let Ok(mut g) = shared.lock() {
        g.link_status = msg;
        let hwnd = g.hwnd;
        if hwnd != 0 {
            unsafe {
                PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
            }
        }
    }
}

fn spawn_starter_install(shared: Arc<Mutex<SharedManager>>) {
    let (dir, packs, reload_cb) = {
        let Ok(mut g) = shared.lock() else {
            return;
        };
        if g.starter_status.is_some() {
            return;
        }
        let missing: Vec<ModelPackSpec> = RECOMMENDED_STARTER_IDS
            .iter()
            .filter_map(|&id| {
                let st = g.pack_states.get(id);
                if matches!(st, Some(PackStatus::InUse | PackStatus::Installed)) {
                    return None;
                }
                g.catalog.find_pack(id).cloned()
            })
            .collect();
        if missing.is_empty() {
            return;
        }
        g.starter_status = Some(format!("Downloading 1/{}...", missing.len()));
        let hwnd = g.hwnd;
        if hwnd != 0 {
            unsafe {
                PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
            }
        }
        (g.models_dir.clone(), missing, Arc::clone(&g.on_models_changed))
    };

    thread::spawn(move || {
        let total = packs.len();
        for (idx, spec) in packs.into_iter().enumerate() {
            let pid = spec.id.clone();
            if let Ok(mut g) = shared.lock() {
                g.starter_status = Some(format!("Downloading {}/{total}...", idx + 1));
                g.pack_states
                    .insert(pid.clone(), PackStatus::Downloading("Starting...".to_string()));
                let hwnd = g.hwnd;
                if hwnd != 0 {
                    unsafe {
                        PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
                    }
                }
            }

            let prog_shared = Arc::clone(&shared);
            let prog_id = pid.clone();
            let res = download_model_pack(&dir, &spec, false, |step| {
                if let Ok(mut g) = prog_shared.lock() {
                    g.pack_states
                        .insert(prog_id.clone(), PackStatus::Downloading(step.to_string()));
                    let hwnd = g.hwnd;
                    if hwnd != 0 {
                        unsafe {
                            PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
                        }
                    }
                }
            });

            let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
            if let Ok(mut g) = shared.lock() {
                match res {
                    Ok(()) => {
                        g.pack_states.remove(&pid);
                        g.upstream_updates.remove(&pid);
                    }
                    Err(err) => {
                        g.pack_states.insert(pid.clone(), PackStatus::Failed(err));
                    }
                }
                let cat = g.catalog.clone();
                let cat_upd = refresh_pack_states(&dir, &cat, &cfg, &mut g.pack_states);
                g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                let hwnd = g.hwnd;
                if hwnd != 0 {
                    unsafe {
                        PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
                    }
                }
            }
        }

        let hwnd = {
            let Ok(mut g) = shared.lock() else {
                return;
            };
            g.starter_status = None;
            g.hwnd
        };
        let _ = reload_cb();
        if hwnd != 0 {
            unsafe {
                PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
            }
        }
    });
}

fn spawn_pack_install(shared: Arc<Mutex<SharedManager>>, pack_id: String, force_redownload: bool) {
    let (dir, spec) = {
        let Ok(mut g) = shared.lock() else {
            return;
        };
        let Some(spec) = g.catalog.find_pack(&pack_id).cloned() else {
            return;
        };
        if matches!(g.pack_states.get(&pack_id), Some(PackStatus::Downloading(_))) {
            return;
        }
        g.pack_states.insert(
            pack_id.clone(),
            PackStatus::Downloading("Starting...".to_string()),
        );
        let hwnd = g.hwnd;
        if hwnd != 0 {
            unsafe {
                PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
            }
        }
        (g.models_dir.clone(), spec)
    };

    thread::spawn(move || {
        let progress_shared = Arc::clone(&shared);
        let prog_id = pack_id.clone();
        let res = download_model_pack(&dir, &spec, force_redownload, |label| {
            if let Ok(mut g) = progress_shared.lock() {
                g.pack_states
                    .insert(prog_id.clone(), PackStatus::Downloading(label.to_string()));
                let hwnd = g.hwnd;
                if hwnd != 0 {
                    unsafe {
                        PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
                    }
                }
            }
        });

        let reload_cb = {
            let Ok(mut g) = shared.lock() else {
                return;
            };
            match res {
                Ok(()) => {
                    if pack_id == "cyr_v6" {
                        let _ = fs::remove_file(dir.join("rec/cyrillic-medium/model.onnx"));
                    }
                    let cfg_path = AppSettings::default_config_path();
                    let mut cfg = AppSettings::load_or_default(&cfg_path);
                    if spec.kind == PackKind::VlGguf {
                        if let Some(id) = HdModelId::from_key(&spec.id) {
                            cfg.hd_model = id;
                        }
                        cfg.vl_pack_id = Some(spec.id.clone());
                        cfg.custom_vl_model = None;
                        let _ = cfg.save(&cfg_path);
                    }
                    g.pack_states.remove(&pack_id);
                    g.upstream_updates.remove(&pack_id);
                    let cat = g.catalog.clone();
                    let cat_upd = refresh_pack_states(&dir, &cat, &cfg, &mut g.pack_states);
                    g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                    Some((g.hwnd, Arc::clone(&g.on_models_changed)))
                }
                Err(err) => {
                    g.pack_states
                        .insert(pack_id.clone(), PackStatus::Failed(err));
                    let hwnd = g.hwnd;
                    if hwnd != 0 {
                        unsafe {
                            PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
                        }
                    }
                    None
                }
            }
        };

        if let Some((hwnd, cb)) = reload_cb {
            let _ = cb();
            if hwnd != 0 {
                unsafe {
                    PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
                }
            }
        }
    });
}

fn remove_pack(shared: Arc<Mutex<SharedManager>>, pack_id: &str) {
    let (dir, cat, spec, reload_cb) = {
        let Ok(g) = shared.lock() else {
            return;
        };
        let Some(spec) = g.catalog.find_pack(pack_id).cloned() else {
            return;
        };
        if !can_remove_pack(&spec, &g.models_dir) {
            return;
        }
        (
            g.models_dir.clone(),
            g.catalog.clone(),
            spec,
            Arc::clone(&g.on_models_changed),
        )
    };

    let is_vl = spec.kind == PackKind::VlGguf;
    if is_vl {
        let _ = reload_cb();
    }

    let cfg_path = AppSettings::default_config_path();
    let mut cfg = AppSettings::load_or_default(&cfg_path);
    if remove_pack_files(&dir, &cat, &spec, &mut cfg) {
        let _ = cfg.save(&cfg_path);
    }

    let hwnd = {
        let Ok(mut g) = shared.lock() else {
            return;
        };
        g.upstream_updates.remove(pack_id);
        let c = g.catalog.clone();
        let cat_upd = refresh_pack_states(&dir, &c, &cfg, &mut g.pack_states);
        g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
        g.hwnd
    };
    if !is_vl {
        let _ = reload_cb();
    }
    if hwnd != 0 {
        unsafe {
            PostMessageW(hwnd as HWND, WM_USER_REFRESH, 0, 0);
        }
    }
}

unsafe fn current_key_modifiers() -> u32 {
    const VK_SHIFT_I32: i32 = 0x10;
    const VK_CTRL_I32: i32 = 0x11;
    const VK_ALT_I32: i32 = 0x12;
    const VK_LWIN_I32: i32 = 0x5B;
    const VK_RWIN_I32: i32 = 0x5C;

    unsafe {
        let mut mods = 0u32;
        if GetKeyState(VK_LWIN_I32) < 0 || GetKeyState(VK_RWIN_I32) < 0 {
            mods |= HOTKEY_MOD_WIN;
        }
        if GetKeyState(VK_CTRL_I32) < 0 {
            mods |= HOTKEY_MOD_CTRL;
        }
        if GetKeyState(VK_SHIFT_I32) < 0 {
            mods |= HOTKEY_MOD_SHIFT;
        }
        if GetKeyState(VK_ALT_I32) < 0 {
            mods |= HOTKEY_MOD_ALT;
        }
        mods
    }
}

unsafe fn paint_manager(hwnd: HWND, state: &ManagerState) {
    let (
        mods,
        vk,
        recording,
        shortcut_status,
        link_status,
        starter_status,
        pack_states,
        updates,
        llama_update_tag,
        checking_updates,
        updating_all,
        update_status,
        catalog,
        expanded_folders,
        loading_folders,
        folder_errors,
        models_dir,
        active_vl_label,
    ) = {
        let Ok(g) = state.shared.lock() else {
            return;
        };
        let active_vl = state
            .settings
            .resolve_vl_paths_with_catalog(&g.models_dir, &g.catalog)
            .map(|p| p.display_label());
        (
            g.hotkey_mods,
            g.hotkey_vk,
            g.recording_hotkey,
            g.shortcut_status.clone(),
            g.link_status.clone(),
            g.starter_status.clone(),
            g.pack_states.clone(),
            g.updates.clone(),
            g.llama_update_tag.clone(),
            g.checking_updates,
            g.updating_all,
            g.update_status.clone(),
            g.catalog.clone(),
            g.expanded_folders.clone(),
            g.loading_folders.clone(),
            g.folder_errors.clone(),
            g.models_dir.clone(),
            active_vl,
        )
    };
    let accent = state.settings.accent_color;
    let accent_tint = state.settings.accent_tint();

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

        let bg_brush = CreateSolidBrush(BG_WINDOW);
        let full = RECT {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        };
        FillRect(mem_dc, &full, bg_brush);
        DeleteObject(bg_brush);

        let pad = state.px(16);
        let card_w = (w - pad * 2).max(260);
        let top_off = state.header_h();
        let rows_top = state.rows_top();
        let row_h = state.px(44);
        let buttons = state.compute_buttons();
        let hover_ok = state.picker.is_none();
        let (hx, hy) = (state.hover_x, state.hover_y);
        let icon_font = font_or_default(state.font_icon);

        SetBkMode(mem_dc, TRANSPARENT as i32);

        if state.active_tab == ModelTab::Vl {
            let vl_rows = build_vl_rows(
                &catalog,
                &models_dir,
                &pack_states,
                &expanded_folders,
                &loading_folders,
                &folder_errors,
            );
            for (idx, row) in vl_rows.iter().enumerate() {
                let ry = rows_top + (idx as i32) * row_h - state.scroll_y;
                if ry + row_h < rows_top || ry > h {
                    continue;
                }
                match row {
                    VlListRow::Folder {
                        folder,
                        expanded,
                        loading,
                        pack_count,
                        installed_count,
                        has_active,
                    } => {
                        let row_rect = RECT {
                            left: pad,
                            top: ry,
                            right: pad + card_w,
                            bottom: ry + row_h - state.px(6),
                        };
                        let folder_hot = hover_ok && pt_in_rect(row_rect, hx, hy);
                        draw_rounded(
                            mem_dc,
                            row_rect,
                            if folder_hot { BTN_IDLE } else { BG_CARD },
                            if *has_active || *expanded {
                                BORDER_LIGHT
                            } else {
                                BORDER_SUBTLE
                            },
                            state.px(8),
                        );
                        let bar_c = if *has_active {
                            Some(accent)
                        } else if *installed_count > 0 {
                            Some(READY_DIM)
                        } else {
                            None
                        };
                        if let Some(c) = bar_c {
                            let bar = RECT {
                                left: row_rect.left + state.px(3),
                                top: row_rect.top + state.px(9),
                                right: row_rect.left + state.px(5),
                                bottom: row_rect.bottom - state.px(9),
                            };
                            let gb = CreateSolidBrush(c);
                            FillRect(mem_dc, &bar, gb);
                            DeleteObject(gb);
                        }
                        let chev_rect = RECT {
                            left: row_rect.left + state.px(10),
                            top: row_rect.top,
                            right: row_rect.left + state.px(28),
                            bottom: row_rect.bottom,
                        };
                        draw_text_in_rect(
                            mem_dc,
                            chev_rect,
                            if *expanded {
                                GLYPH_CHEVRON_DOWN
                            } else {
                                GLYPH_CHEVRON_RIGHT
                            },
                            icon_font,
                            if *expanded || *has_active {
                                accent
                            } else {
                                TEXT_MUTED
                            },
                            DT_CENTER,
                        );
                        let right_pad = if folder.user_added {
                            state.px(184)
                        } else {
                            state.px(136)
                        };
                        let name_rect = RECT {
                            left: row_rect.left + state.px(32),
                            top: row_rect.top,
                            right: row_rect.right - right_pad,
                            bottom: row_rect.bottom,
                        };
                        draw_text(
                            mem_dc,
                            name_rect,
                            &folder.name,
                            font_or_default(state.font_header),
                            TEXT_WHITE,
                            DT_LEFT,
                        );

                        let meta = if *loading {
                            "Loading...".to_string()
                        } else if *has_active {
                            format!("Active · {pack_count}")
                        } else if *installed_count > 0 {
                            format!("{installed_count}/{pack_count} ready")
                        } else if *pack_count > 0 {
                            format!("{pack_count} models")
                        } else {
                            "Expand".to_string()
                        };
                        let meta_right = if folder.user_added {
                            row_rect.right - state.px(66)
                        } else {
                            row_rect.right - state.px(12)
                        };
                        let pill_w = state.px(((meta.len() as i32) * 7 + 16).clamp(58, 128));
                        let pill_h = state.px(22);
                        let pill_top = (row_rect.top + row_rect.bottom - pill_h) / 2;
                        let meta_rect = RECT {
                            left: meta_right - pill_w,
                            top: pill_top,
                            right: meta_right,
                            bottom: pill_top + pill_h,
                        };
                        draw_rounded_box(
                            mem_dc,
                            meta_rect,
                            if *has_active { accent_tint } else { BG_PILL },
                            if *has_active { accent } else { BORDER_SUBTLE },
                            state.px(6),
                        );
                        draw_text_in_rect(
                            mem_dc,
                            meta_rect,
                            &meta,
                            font_or_default(state.font_small),
                            if *loading || *has_active {
                                TEXT_WHITE
                            } else {
                                TEXT_MUTED
                            },
                            DT_CENTER,
                        );
                        if folder.user_added {
                            let rm = RECT {
                                left: row_rect.right - state.px(64),
                                top: row_rect.top,
                                right: row_rect.right - state.px(12),
                                bottom: row_rect.bottom,
                            };
                            let rm_hot = hover_ok && pt_in_rect(rm, hx, hy);
                            draw_text(
                                mem_dc,
                                rm,
                                "Remove",
                                font_or_default(state.font_small),
                                if rm_hot { REMOVE_TEXT_HOVER } else { REMOVE_TEXT },
                                DT_RIGHT,
                            );
                        }
                    }
                    VlListRow::Pack(pack) => {
                        paint_model_pack_row(
                            mem_dc,
                            state,
                            pack,
                            ry,
                            pad + state.px(16),
                            card_w - state.px(16),
                            BG_CHILD_ROW,
                            &models_dir,
                            &pack_states,
                            &updates,
                            hover_ok,
                            hx,
                            hy,
                            accent,
                            accent_tint,
                        );
                    }
                    VlListRow::Message { text, is_error } => {
                        let msg_rect = RECT {
                            left: pad + state.px(26),
                            top: ry,
                            right: pad + card_w - state.px(12),
                            bottom: ry + row_h - state.px(6),
                        };
                        draw_text(
                            mem_dc,
                            msg_rect,
                            text,
                            font_or_default(state.font_small),
                            if *is_error { AMBER_WARN } else { TEXT_MUTED },
                            DT_LEFT,
                        );
                    }
                    VlListRow::CustomLocal(cm) => {
                        let is_active =
                            state.settings.custom_vl_model.as_deref() == Some(cm.name.as_str());
                        let row_rect = RECT {
                            left: pad,
                            top: ry,
                            right: pad + card_w,
                            bottom: ry + row_h - state.px(6),
                        };
                        let (btn, info) = state.pack_row_rects(ry, false);
                        draw_rounded(
                            mem_dc,
                            row_rect,
                            BG_CARD,
                            if is_active { BORDER_LIGHT } else { BORDER_SUBTLE },
                            state.px(8),
                        );
                        let bar = RECT {
                            left: row_rect.left + state.px(3),
                            top: row_rect.top + state.px(9),
                            right: row_rect.left + state.px(5),
                            bottom: row_rect.bottom - state.px(9),
                        };
                        let gb = CreateSolidBrush(if is_active { accent } else { READY_DIM });
                        FillRect(mem_dc, &bar, gb);
                        DeleteObject(gb);

                        let name_rect = RECT {
                            left: row_rect.left + state.px(14),
                            top: row_rect.top,
                            right: info.left - state.px(8),
                            bottom: row_rect.bottom,
                        };
                        let label = format!("{} (Local GGUF)", cm.name);
                        draw_text(
                            mem_dc,
                            name_rect,
                            &label,
                            font_or_default(state.font_regular),
                            TEXT_WHITE,
                            DT_LEFT,
                        );

                        let rm = state.remove_rect(info);
                        let rm_hot = hover_ok && pt_in_rect(rm, hx, hy);
                        draw_text(
                            mem_dc,
                            rm,
                            "Remove",
                            font_or_default(state.font_small),
                            if rm_hot { REMOVE_TEXT_HOVER } else { REMOVE_TEXT },
                            DT_RIGHT,
                        );

                        let hot = hover_ok && pt_in_rect(btn, hx, hy);
                        if is_active {
                            draw_pack_button(
                                mem_dc,
                                state,
                                btn,
                                "Active",
                                (accent_tint, accent, TEXT_WHITE),
                            );
                        } else {
                            draw_pack_button(
                                mem_dc,
                                state,
                                btn,
                                "Use",
                                (
                                    if hot { accent_tint } else { BTN_IDLE },
                                    if hot { accent } else { BORDER_LIGHT },
                                    TEXT_WHITE,
                                ),
                            );
                        }
                    }
                }
            }
        } else {
            let mut row_offset = 0i32;
            if state.show_starter_banner() {
                let ry = rows_top - state.scroll_y;
                if ry + row_h >= rows_top && ry <= h {
                    let banner = RECT {
                        left: pad,
                        top: ry,
                        right: pad + card_w,
                        bottom: ry + row_h - state.px(6),
                    };
                    draw_rounded(mem_dc, banner, accent_tint, accent, state.px(8));
                    let row_inner = row_h - state.px(6);
                    let b_h = state.px(28);
                    let b_w = state.px(158);
                    let b_r = pad + card_w - state.px(10);
                    let b_top = ry + (row_inner - b_h) / 2;
                    let dl_btn = RECT {
                        left: b_r - b_w,
                        top: b_top,
                        right: b_r,
                        bottom: b_top + b_h,
                    };
                    let msg_rect = RECT {
                        left: banner.left + state.px(12),
                        top: banner.top,
                        right: dl_btn.left - state.px(8),
                        bottom: banner.bottom,
                    };
                    let banner_txt = if starter_status.is_some() {
                        "Installing starter bundle (Small models + Table)..."
                    } else {
                        "No core models yet — install recommended starter set?"
                    };
                    draw_text(
                        mem_dc,
                        msg_rect,
                        banner_txt,
                        font_or_default(state.font_small),
                        TEXT_WHITE,
                        DT_LEFT,
                    );
                    let btn_lbl = starter_status
                        .as_deref()
                        .unwrap_or("Download Recommended");
                    let hot = starter_status.is_none() && hover_ok && pt_in_rect(dl_btn, hx, hy);
                    draw_pack_button(
                        mem_dc,
                        state,
                        dl_btn,
                        btn_lbl,
                        (
                            if hot { BTN_HOVER } else { BTN_IDLE },
                            if hot { TEXT_WHITE } else { accent },
                            TEXT_WHITE,
                        ),
                    );
                }
                row_offset = 1;
            }

            let visible_packs = packs_for_tab(&catalog, state.active_tab);
            if visible_packs.is_empty() && !state.show_starter_banner() {
                let empty_rect = RECT {
                    left: pad,
                    top: rows_top + state.px(12),
                    right: pad + card_w,
                    bottom: rows_top + state.px(44),
                };
                let msg = if checking_updates {
                    "Discovering models from Hugging Face..."
                } else {
                    "Click Check Updates while online to load models"
                };
                draw_text(
                    mem_dc,
                    empty_rect,
                    msg,
                    font_or_default(state.font_small),
                    TEXT_MUTED,
                    DT_CENTER,
                );
            }
            for (idx, pack) in visible_packs.iter().enumerate() {
                let ry = rows_top + (idx as i32 + row_offset) * row_h - state.scroll_y;
                if ry + row_h < rows_top || ry > h {
                    continue;
                }
                paint_model_pack_row(
                    mem_dc,
                    state,
                    pack,
                    ry,
                    pad,
                    card_w,
                    BG_CARD,
                    &models_dir,
                    &pack_states,
                    &updates,
                    hover_ok,
                    hx,
                    hy,
                    accent,
                    accent_tint,
                );
            }
            if state.active_tab == ModelTab::Core {
                for (j, (kind, name)) in custom_onnx_rows(&models_dir).into_iter().enumerate() {
                    let idx = visible_packs.len() + j;
                    let ry = rows_top + (idx as i32 + row_offset) * row_h - state.scroll_y;
                    if ry + row_h < rows_top || ry > h {
                        continue;
                    }
                    let selected = if kind == "det" {
                        &state.settings.custom_det
                    } else {
                        &state.settings.custom_rec
                    };
                    let active = selected.as_deref() == Some(name.as_str());
                    let card = RECT {
                        left: pad,
                        top: ry,
                        right: pad + card_w,
                        bottom: ry + row_h - state.px(6),
                    };
                    let (btn, info) = state.pack_row_rects(ry, false);
                    let border = if active { BORDER_LIGHT } else { BORDER_SUBTLE };
                    draw_rounded(mem_dc, card, BG_CARD, border, state.px(8));
                    let label = if kind == "det" { "detector" } else { "recognizer" };
                    let name_rect = RECT {
                        left: card.left + state.px(14),
                        top: card.top,
                        right: info.left - state.px(8),
                        bottom: card.bottom,
                    };
                    draw_text(
                        mem_dc,
                        name_rect,
                        &format!("{name} (custom {label})"),
                        font_or_default(state.font_regular),
                        TEXT_WHITE,
                        DT_LEFT,
                    );
                    draw_pack_button(
                        mem_dc,
                        state,
                        btn,
                        if active { "Active" } else { "Use" },
                        (
                            if active { accent_tint } else { BTN_IDLE },
                            if active { accent } else { BORDER_LIGHT },
                            TEXT_WHITE,
                        ),
                    );
                }
            }
        }

        let max_sc = state.max_scroll();
        if max_sc > 0 {
            let track_h = (h - rows_top - state.px(12)).max(24);
            let content_h = track_h + max_sc;
            let thumb_h = ((track_h as f32 * track_h as f32) / content_h as f32)
                .round()
                .clamp(state.px(24) as f32, track_h as f32) as i32;
            let thumb_y = rows_top
                + ((state.scroll_y as f32 / max_sc as f32) * (track_h - thumb_h) as f32).round()
                    as i32;
            let thumb = RECT {
                left: pad + card_w + state.px(5),
                top: thumb_y,
                right: pad + card_w + state.px(9),
                bottom: thumb_y + thumb_h,
            };
            draw_rounded_box(mem_dc, thumb, SCROLL_THUMB, SCROLL_THUMB, state.px(2));
        }

        let top_mask = RECT {
            left: 0,
            top: 0,
            right: w,
            bottom: rows_top - state.px(2),
        };
        let mask_b = CreateSolidBrush(BG_WINDOW);
        FillRect(mem_dc, &top_mask, mask_b);
        DeleteObject(mask_b);

        if state.active_tab != ModelTab::TablesOther {
            let (input_box, add_btn, folder_btn) = state.vl_bar_rects();
            let input_border = if state.vl_url_focused {
                accent
            } else if hover_ok && pt_in_rect(input_box, hx, hy) {
                BORDER_LIGHT
            } else {
                BORDER_SUBTLE
            };
            draw_rounded_box(mem_dc, input_box, INPUT_BG, input_border, state.px(6));

            if !state.vl_url_focused && read_edit_text(state.vl_url_edit).is_empty() {
                let ph_rect = RECT {
                    left: input_box.left + state.px(10),
                    top: input_box.top,
                    right: input_box.right - state.px(10),
                    bottom: input_box.bottom,
                };
                draw_text(
                    mem_dc,
                    ph_rect,
                    if state.active_tab == ModelTab::Core {
                        "Paste Hugging Face ONNX repo (owner/repo)..."
                    } else {
                        "Paste Hugging Face repo (owner/repo) or .gguf link..."
                    },
                    font_or_default(state.font_small),
                    TEXT_MUTED,
                    DT_LEFT,
                );
            }

            let add_hot = hover_ok && pt_in_rect(add_btn, hx, hy);
            draw_pack_button(
                mem_dc,
                state,
                add_btn,
                "Add",
                (
                    if add_hot { accent_tint } else { BTN_IDLE },
                    if add_hot { accent } else { BORDER_LIGHT },
                    TEXT_WHITE,
                ),
            );
            let fld_hot = hover_ok && pt_in_rect(folder_btn, hx, hy);
            draw_pack_button(
                mem_dc,
                state,
                folder_btn,
                "Folder",
                (
                    if fld_hot { BTN_HOVER } else { BTN_IDLE },
                    BORDER_SUBTLE,
                    TEXT_WHITE,
                ),
            );

            if !link_status.is_empty() {
                let st_rect = RECT {
                    left: pad + state.px(2),
                    top: input_box.bottom + state.px(4),
                    right: pad + card_w - state.px(2),
                    bottom: input_box.bottom + state.px(22),
                };
                draw_text(
                    mem_dc,
                    st_rect,
                    &link_status,
                    font_or_default(state.font_small),
                    accent,
                    DT_LEFT,
                );
            }
        }

        let header_rect = RECT {
            left: pad,
            top: state.px(8),
            right: state.min_btn.left - state.px(8),
            bottom: state.px(34),
        };
        draw_text_in_rect(
            mem_dc,
            header_rect,
            "OCR Settings",
            font_or_default(state.font_title),
            TEXT_WHITE,
            DT_LEFT,
        );
        let h_line = RECT {
            left: 0,
            top: top_off - 1,
            right: w,
            bottom: top_off,
        };
        let hl_br = CreateSolidBrush(BORDER_SUBTLE);
        FillRect(mem_dc, &h_line, hl_br);
        DeleteObject(hl_br);

        let chrome_rad = state.px(6);
        if pt_in_rect(state.min_btn, state.hover_x, state.hover_y) {
            draw_rounded_box(mem_dc, state.min_btn, BTN_HOVER, BTN_HOVER, chrome_rad);
        }
        draw_text_in_rect(
            mem_dc,
            state.min_btn,
            GLYPH_MINIMIZE,
            icon_font,
            TEXT_MUTED,
            DT_CENTER,
        );
        let close_hot = pt_in_rect(state.close_btn, state.hover_x, state.hover_y);
        if close_hot {
            draw_rounded_box(mem_dc, state.close_btn, CLOSE_HOVER, CLOSE_HOVER, chrome_rad);
        }
        draw_text_in_rect(
            mem_dc,
            state.close_btn,
            GLYPH_CLOSE,
            icon_font,
            if close_hot { TEXT_WHITE } else { TEXT_MUTED },
            DT_CENTER,
        );

        let card_rect = RECT {
            left: pad,
            top: top_off + state.px(8),
            right: pad + card_w,
            bottom: top_off + state.px(74),
        };
        draw_rounded_box(mem_dc, card_rect, BG_CARD, BORDER_SUBTLE, state.px(8));

        let lbl_rect = RECT {
            left: card_rect.left + state.px(14),
            top: card_rect.top + state.px(9),
            right: card_rect.right - state.px(120),
            bottom: card_rect.top + state.px(25),
        };
        draw_text(
            mem_dc,
            lbl_rect,
            if !shortcut_status.is_empty() {
                shortcut_status.as_str()
            } else {
                "Global Capture Shortcut"
            },
            font_or_default(state.font_small),
            if !shortcut_status.is_empty() {
                accent
            } else {
                TEXT_MUTED
            },
            DT_LEFT,
        );

        let hk_text = if recording {
            "Press key combo...".to_string()
        } else {
            format_hotkey(mods, vk)
        };
        let kbd_w = state.px(((hk_text.len() as i32) * 8 + 20).clamp(74, 210));
        let kbd_rect = RECT {
            left: card_rect.left + state.px(14),
            top: card_rect.top + state.px(30),
            right: (card_rect.left + state.px(14) + kbd_w).min(card_rect.right - state.px(118)),
            bottom: card_rect.top + state.px(56),
        };
        draw_rounded_box(
            mem_dc,
            kbd_rect,
            INPUT_BG,
            if recording { accent } else { BORDER_LIGHT },
            state.px(6),
        );
        let hk_color = if recording {
            accent
        } else if mods == 0 || vk == 0 {
            TEXT_MUTED
        } else {
            TEXT_WHITE
        };
        draw_text_in_rect(
            mem_dc,
            kbd_rect,
            &hk_text,
            font_or_default(state.font_header),
            hk_color,
            DT_CENTER,
        );

        let toggles_card = RECT {
            left: pad,
            top: top_off + state.px(82),
            right: pad + card_w,
            bottom: top_off + state.px(216),
        };
        draw_rounded_box(mem_dc, toggles_card, BG_CARD, BORDER_SUBTLE, state.px(8));

        let color_card = RECT {
            left: pad,
            top: top_off + state.px(224),
            right: pad + card_w,
            bottom: top_off + state.px(272),
        };
        draw_rounded_box(mem_dc, color_card, BG_CARD, BORDER_SUBTLE, state.px(8));

        let app_y = top_off + state.px(238);
        let pill_w = state.px(34);
        let reset_w = state.px(48);
        let reset_left = pad + card_w - state.px(10) - reset_w;
        let colors_area_w = (reset_left - state.px(10) - pad).max(state.px(160));
        let mid_x = pad + colors_area_w / 2;

        let div_br = CreateSolidBrush(BORDER_SUBTLE);
        for dx in [mid_x, reset_left - state.px(6)] {
            let div_r = RECT {
                left: dx,
                top: color_card.top + state.px(11),
                right: dx + 1,
                bottom: color_card.bottom - state.px(11),
            };
            FillRect(mem_dc, &div_r, div_br);
        }
        DeleteObject(div_br);

        let left_pill = mid_x - state.px(10) - pill_w;
        let right_pill = reset_left - state.px(12) - pill_w;
        for (label, val, col_left, swatch_x) in [
            ("Accent", state.settings.accent_color, color_card.left + state.px(12), left_pill),
            ("Selection", state.settings.selection_color, mid_x + state.px(10), right_pill),
        ] {
            let l_rect = RECT {
                left: col_left,
                top: app_y,
                right: swatch_x - state.px(60),
                bottom: app_y + state.px(22),
            };
            draw_text_in_rect(
                mem_dc,
                l_rect,
                label,
                font_or_default(state.font_regular),
                TEXT_WHITE,
                DT_LEFT,
            );
            let hex_rect = RECT {
                left: swatch_x - state.px(62),
                top: app_y,
                right: swatch_x - state.px(6),
                bottom: app_y + state.px(22),
            };
            draw_text_in_rect(
                mem_dc,
                hex_rect,
                &format_bgr_hex(val),
                font_or_default(state.font_small),
                TEXT_MUTED,
                DT_RIGHT,
            );
        }

        let sec_rect = RECT {
            left: pad,
            top: top_off + state.px(287),
            right: pad + state.px(62),
            bottom: top_off + state.px(315),
        };
        draw_text_in_rect(
            mem_dc,
            sec_rect,
            "Models",
            font_or_default(state.font_header),
            TEXT_WHITE,
            DT_LEFT,
        );

        // Unified segmented pill track behind the 3 model tabs.
        let track_w = state.px(56 + 108 + 44 + 4 + 6);
        let track_rect = RECT {
            left: (pad + card_w - track_w).max(pad + state.px(76)),
            top: top_off + state.px(286),
            right: pad + card_w,
            bottom: top_off + state.px(316),
        };
        draw_rounded_box(mem_dc, track_rect, INPUT_BG, BORDER_SUBTLE, state.px(7));

        let upd_w = state.px(104);
        let upd_right = track_rect.left - state.px(10);
        if upd_right - upd_w >= pad + state.px(62) {
            let upd_rect = RECT {
                left: upd_right - upd_w,
                top: top_off + state.px(288),
                right: upd_right,
                bottom: top_off + state.px(314),
            };
            if !update_status.is_empty() && !checking_updates && !updating_all {
                let st_rect = RECT {
                    left: pad + state.px(58),
                    top: top_off + state.px(287),
                    right: upd_rect.left - state.px(6),
                    bottom: top_off + state.px(315),
                };
                if st_rect.right > st_rect.left + state.px(32) {
                    draw_text(
                        mem_dc,
                        st_rect,
                        &update_status,
                        font_or_default(state.font_small),
                        TEXT_MUTED,
                        DT_RIGHT,
                    );
                }
            }
            let total_upd = updates.len() + usize::from(llama_update_tag.is_some());
            let upd_hot = hover_ok
                && !checking_updates
                && !updating_all
                && pt_in_rect(upd_rect, hx, hy);
            let (lbl, colors) = if updating_all {
                (
                    if update_status.is_empty() {
                        "Updating...".to_string()
                    } else {
                        update_status.clone()
                    },
                    (accent_tint, accent, TEXT_WHITE),
                )
            } else if checking_updates {
                (
                    "Checking...".to_string(),
                    (BTN_IDLE, BORDER_SUBTLE, TEXT_MUTED),
                )
            } else if total_upd > 0 {
                (
                    format!("Update All ({total_upd})"),
                    (
                        if upd_hot { BTN_HOVER } else { accent_tint },
                        accent,
                        TEXT_WHITE,
                    ),
                )
            } else {
                (
                    "Check Updates".to_string(),
                    (
                        if upd_hot { BTN_HOVER } else { BTN_IDLE },
                        if upd_hot { BORDER_LIGHT } else { BORDER_SUBTLE },
                        if upd_hot { TEXT_WHITE } else { TEXT_MUTED },
                    ),
                )
            };
            draw_pack_button(mem_dc, state, upd_rect, &lbl, colors);
        }

        for hit in buttons {
            let hovered =
                state.picker.is_none() && pt_in_rect(hit.rect, state.hover_x, state.hover_y);
            match hit.action {
                HitAction::ToggleParsing
                | HitAction::ToggleMarkdownTables
                | HitAction::ToggleToastPreview
                | HitAction::ToggleOpenEditor
                | HitAction::ToggleDarkFix
                | HitAction::ToggleUpscale
                | HitAction::ToggleHdMode
                | HitAction::ToggleStartup => {
                    let vl_lbl = match &active_vl_label {
                        Some(lbl) => format!("VL Mode ({lbl})"),
                        None => "VL Mode (Install below)".to_string(),
                    };
                    let (checked, lbl): (bool, &str) = match hit.action {
                        HitAction::ToggleParsing => {
                            (state.settings.parsing_enabled, "Enable parsing")
                        }
                        HitAction::ToggleMarkdownTables => {
                            (state.settings.markdown_tables, "Markdown tables")
                        }
                        HitAction::ToggleToastPreview => {
                            (state.settings.toast_preview, "Toast preview")
                        }
                        HitAction::ToggleOpenEditor => {
                            (state.settings.open_editor_after_grab, "Open text window")
                        }
                        HitAction::ToggleDarkFix => {
                            (state.settings.dark_mode_fix, "Dark-mode fix")
                        }
                        HitAction::ToggleHdMode => {
                            (state.settings.hd_mode && active_vl_label.is_some(), &vl_lbl)
                        }
                        HitAction::ToggleStartup => (is_run_at_startup(), "Run at startup"),
                        _ => (state.settings.upscale_small, "2x Small-text upscale"),
                    };
                    if hovered {
                        draw_rounded_box(mem_dc, hit.rect, BTN_HOVER, BTN_HOVER, state.px(5));
                    }
                    let box_sz = state.px(15);
                    let bx = hit.rect.left + state.px(6);
                    let by = (hit.rect.top + hit.rect.bottom - box_sz) / 2;
                    let cb = RECT {
                        left: bx,
                        top: by,
                        right: bx + box_sz,
                        bottom: by + box_sz,
                    };
                    let fill = if checked { accent } else { BTN_IDLE };
                    let border = if checked { accent } else { BORDER_LIGHT };
                    draw_rounded_box(mem_dc, cb, fill, border, state.px(4));
                    if checked {
                        let luma = (accent & 0xFF) * 299
                            + ((accent >> 8) & 0xFF) * 587
                            + ((accent >> 16) & 0xFF) * 114;
                        let fg = if luma >= 128_000 { BG_WINDOW } else { TEXT_WHITE };
                        draw_text_in_rect(mem_dc, cb, GLYPH_CHECK, icon_font, fg, DT_CENTER);
                    }
                    let t_rect = RECT {
                        left: bx + box_sz + state.px(8),
                        top: hit.rect.top,
                        right: hit.rect.right - state.px(4),
                        bottom: hit.rect.bottom,
                    };
                    let txt_color =
                        if matches!(hit.action, HitAction::ToggleHdMode) && active_vl_label.is_none() {
                            TEXT_MUTED
                        } else {
                            TEXT_WHITE
                        };
                    draw_text_in_rect(
                        mem_dc,
                        t_rect,
                        lbl,
                        font_or_default(state.font_regular),
                        txt_color,
                        DT_LEFT,
                    );
                    continue;
                }
                HitAction::EditAccentColor | HitAction::EditSelectionColor => {
                    let (col, active_target) = if matches!(hit.action, HitAction::EditAccentColor) {
                        (
                            state.settings.accent_color,
                            state
                                .picker
                                .as_ref()
                                .is_some_and(|p| p.target == ColorTarget::Accent),
                        )
                    } else {
                        (
                            state.settings.selection_color,
                            state
                                .picker
                                .as_ref()
                                .is_some_and(|p| p.target == ColorTarget::Selection),
                        )
                    };
                    let border = if active_target || hovered {
                        TEXT_WHITE
                    } else {
                        BORDER_LIGHT
                    };
                    draw_rounded_box(mem_dc, hit.rect, col, border, state.px(5));
                    continue;
                }
                HitAction::ResetColors => {
                    let is_default = state.settings.accent_color == DEFAULT_ACCENT_BGR
                        && state.settings.selection_color == DEFAULT_SELECTION_BGR;
                    let fill = if hovered { BTN_HOVER } else { BTN_IDLE };
                    let border = if hovered { BORDER_LIGHT } else { BORDER_SUBTLE };
                    let fg = if hovered {
                        TEXT_WHITE
                    } else if is_default {
                        READY_DIM
                    } else {
                        TEXT_MUTED
                    };
                    draw_rounded_box(mem_dc, hit.rect, fill, border, state.px(5));
                    draw_text_in_rect(
                        mem_dc,
                        hit.rect,
                        "Reset",
                        font_or_default(state.font_small),
                        fg,
                        DT_CENTER,
                    );
                    continue;
                }
                HitAction::SelectTab(tab) => {
                    let active = state.active_tab == tab;
                    if active {
                        draw_rounded_box(mem_dc, hit.rect, accent_tint, accent, state.px(5));
                    } else if hovered {
                        draw_rounded_box(mem_dc, hit.rect, BG_PILL, BG_PILL, state.px(5));
                    }
                    draw_text_in_rect(
                        mem_dc,
                        hit.rect,
                        tab.label(),
                        font_or_default(state.font_small),
                        if active || hovered { TEXT_WHITE } else { TEXT_MUTED },
                        DT_CENTER,
                    );
                    continue;
                }
                HitAction::ToggleRecordHotkey => {
                    let (label, fill, border) = (
                        if recording {
                            "Cancel"
                        } else if mods == 0 || vk == 0 {
                            "Set"
                        } else {
                            "Change"
                        },
                        if recording {
                            accent_tint
                        } else if hovered {
                            BTN_HOVER
                        } else {
                            BTN_IDLE
                        },
                        if recording { accent } else { BORDER_SUBTLE },
                    );
                    draw_rounded(mem_dc, hit.rect, fill, border, state.px(6));
                    draw_text(
                        mem_dc,
                        hit.rect,
                        label,
                        font_or_default(state.font_small),
                        TEXT_WHITE,
                        DT_CENTER,
                    );
                    continue;
                }
                HitAction::CheckUpdates | HitAction::UpdateAll => continue,
                _ => continue,
            }
        }

        paint_color_picker(mem_dc, state);

        BitBlt(hdc, 0, 0, w, h, mem_dc, 0, 0, SRCCOPY);
        SelectObject(mem_dc, old_bmp);
        DeleteObject(bmp);
        DeleteDC(mem_dc);
        EndPaint(hwnd, &ps);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn paint_model_pack_row(
    mem_dc: HDC,
    state: &ManagerState,
    pack: &ModelPackSpec,
    ry: i32,
    left: i32,
    width: i32,
    bg_color: u32,
    models_dir: &std::path::Path,
    pack_states: &HashMap<String, PackStatus>,
    updates: &HashSet<String>,
    hover_ok: bool,
    hx: i32,
    hy: i32,
    accent: u32,
    accent_tint: u32,
) {
    let row_h = state.px(44);
    let status = pack_states
        .get(&pack.id)
        .cloned()
        .unwrap_or(PackStatus::Available);
    let row_rect = RECT {
        left,
        top: ry,
        right: left + width,
        bottom: ry + row_h - state.px(6),
    };
    let removable = can_remove_pack(pack, models_dir);
    let optional = pack.kind == PackKind::OptionalAddon;
    let installed = matches!(status, PackStatus::Installed | PackStatus::InUse);
    let wide_info = matches!(status, PackStatus::Downloading(_) | PackStatus::Failed(_));
    let (btn, info) = state.pack_row_rects(ry, wide_info);

    let row_border = if status == PackStatus::InUse {
        BORDER_LIGHT
    } else {
        BORDER_SUBTLE
    };
    unsafe {
        draw_rounded(mem_dc, row_rect, bg_color, row_border, state.px(8));

        let bar_color = match status {
            PackStatus::InUse => Some(accent),
            PackStatus::Installed => Some(READY_DIM),
            _ => None,
        };
        if let Some(color) = bar_color {
            let bar = RECT {
                left: row_rect.left + state.px(3),
                top: row_rect.top + state.px(9),
                right: row_rect.left + state.px(5),
                bottom: row_rect.bottom - state.px(9),
            };
            let gb = CreateSolidBrush(color);
            FillRect(mem_dc, &bar, gb);
            DeleteObject(gb);
        }

        let name_rect = RECT {
            left: row_rect.left + state.px(14),
            top: row_rect.top,
            right: info.left - state.px(8),
            bottom: row_rect.bottom,
        };
        draw_text(
            mem_dc,
            name_rect,
            &pack.name,
            font_or_default(state.font_regular),
            if installed { TEXT_WHITE } else { TEXT_DIM },
            DT_LEFT,
        );

        let has_update = installed && updates.contains(&pack.id);
        let show_remove = removable && installed;
        match &status {
            PackStatus::Downloading(step) => {
                draw_text(
                    mem_dc,
                    info,
                    step,
                    font_or_default(state.font_small),
                    accent,
                    DT_RIGHT,
                );
            }
            PackStatus::Failed(msg) => {
                draw_text(
                    mem_dc,
                    info,
                    msg,
                    font_or_default(state.font_small),
                    AMBER_WARN,
                    DT_RIGHT,
                );
            }
            _ if has_update => {
                let up = state.remove_rect(info);
                let hot = hover_ok && pt_in_rect(up, hx, hy);
                draw_text(
                    mem_dc,
                    up,
                    "Update",
                    font_or_default(state.font_small),
                    if hot { TEXT_WHITE } else { accent },
                    DT_RIGHT,
                );
            }
            _ if show_remove => {
                let rm = state.remove_rect(info);
                let hot = hover_ok && pt_in_rect(rm, hx, hy);
                draw_text(
                    mem_dc,
                    rm,
                    "Remove",
                    font_or_default(state.font_small),
                    if hot { REMOVE_TEXT_HOVER } else { REMOVE_TEXT },
                    DT_RIGHT,
                );
            }
            _ => {
                draw_text(
                    mem_dc,
                    info,
                    &pack.approx_mb,
                    font_or_default(state.font_small),
                    TEXT_MUTED,
                    DT_RIGHT,
                );
            }
        }

        let hot = hover_ok && pt_in_rect(btn, hx, hy);
        match &status {
            PackStatus::Available | PackStatus::Failed(_) => draw_pack_button(
                mem_dc,
                state,
                btn,
                "Install",
                (
                    if hot { BTN_HOVER } else { BTN_IDLE },
                    if hot { accent } else { BORDER_LIGHT },
                    TEXT_WHITE,
                ),
            ),
            PackStatus::Downloading(_) => draw_pack_button(
                mem_dc,
                state,
                btn,
                "Installing",
                (BTN_IDLE, BORDER_SUBTLE, TEXT_MUTED),
            ),
            PackStatus::Installed if optional => draw_pack_button(
                mem_dc,
                state,
                btn,
                if pack.id.starts_with("cyr") { "Use" } else { "Off" },
                (
                    if hot { BTN_HOVER } else { BTN_IDLE },
                    BORDER_LIGHT,
                    TEXT_MUTED,
                ),
            ),
            PackStatus::Installed => draw_pack_button(
                mem_dc,
                state,
                btn,
                "Use",
                (
                    if hot { accent_tint } else { BTN_IDLE },
                    if hot { accent } else { BORDER_LIGHT },
                    TEXT_WHITE,
                ),
            ),
            PackStatus::InUse if optional => draw_pack_button(
                mem_dc,
                state,
                btn,
                "Active",
                (
                    if hot { BTN_HOVER } else { accent_tint },
                    accent,
                    TEXT_WHITE,
                ),
            ),
            PackStatus::InUse => draw_pack_button(
                mem_dc,
                state,
                btn,
                "Active",
                (accent_tint, accent, TEXT_WHITE),
            ),
        }
    }
}

/// Draws the fixed-size state button of a model row. `colors` is `(fill, border, text)`.
unsafe fn draw_pack_button(
    dc: HDC,
    state: &ManagerState,
    r: RECT,
    label: &str,
    colors: (u32, u32, u32),
) {
    let (fill, border, text) = colors;
    unsafe {
        draw_rounded(dc, r, fill, border, state.px(6));


        draw_text(
            dc,
            r,
            label,
            font_or_default(state.font_small),
            text,
            DT_CENTER,
        );
    }
}

fn font_or_default(f: HFONT) -> HGDIOBJ {
    if f.is_null() {
        unsafe { GetStockObject(DEFAULT_GUI_FONT) }
    } else {
        f
    }
}

unsafe fn draw_rounded(
    dc: windows_sys::Win32::Graphics::Gdi::HDC,
    r: RECT,
    fill: u32,
    border: u32,
    rad: i32,
) {
    unsafe {
        crate::gfx::draw_rounded_box(dc, r, fill, border, rad / 2);
    }
}

unsafe fn draw_text(
    dc: windows_sys::Win32::Graphics::Gdi::HDC,
    mut r: RECT,
    text: &str,
    font: HGDIOBJ,
    color: u32,
    align: u32,
) {
    unsafe {
        let old = SelectObject(dc, font);
        SetTextColor(dc, color);
        let wide = to_wide(text);
        DrawTextW(
            dc,
            wide.as_ptr(),
            (wide.len() - 1) as i32,
            &mut r,
            align | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS,
        );
        SelectObject(dc, old);
    }
}

unsafe fn create_font(height_px: i32, weight: i32) -> HFONT {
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

unsafe fn paint_color_picker(dc: HDC, state: &ManagerState) {
    let Some((card, sv, hue_r, done)) = state.picker_geometry() else {
        return;
    };
    let Some(p) = &state.picker else {
        return;
    };
    let current = hsv_to_bgr(p.hue, p.sat, p.val);

    unsafe {
        draw_rounded_box(dc, card, PICKER_BG, BORDER_LIGHT, state.px(10));
        draw_hsv_quad(dc, sv, p.hue);
        draw_hue_bar(dc, hue_r);

        let rx = sv.left + (p.sat * (sv.right - sv.left - 1) as f32).round() as i32;
        let ry = sv.top + ((1.0 - p.val) * (sv.bottom - sv.top - 1) as f32).round() as i32;
        let ret = RECT {
            left: rx - state.px(4),
            top: ry - state.px(4),
            right: rx + state.px(4),
            bottom: ry + state.px(4),
        };
        let ret_border = if p.val > 0.65 && p.sat < 0.45 {
            BG_WINDOW
        } else {
            TEXT_WHITE
        };
        draw_rounded_box(dc, ret, current, ret_border, state.px(4));

        let hy =
            hue_r.top + ((p.hue / 360.0) * (hue_r.bottom - hue_r.top - 1) as f32).round() as i32;
        let h_ind = RECT {
            left: hue_r.left - state.px(2),
            top: hy - state.px(2),
            right: hue_r.right + state.px(2),
            bottom: hy + state.px(2),
        };
        draw_rounded_box(dc, h_ind, hsv_to_bgr(p.hue, 1.0, 1.0), TEXT_WHITE, state.px(2));

        let preview = RECT {
            left: card.left + state.px(12),
            top: done.top + state.px(2),
            right: card.left + state.px(36),
            bottom: done.bottom - state.px(2),
        };
        draw_rounded_box(dc, preview, current, BORDER_LIGHT, state.px(5));

        let hex_box = RECT {
            left: preview.right + state.px(8),
            top: done.top,
            right: done.left - state.px(8),
            bottom: done.bottom,
        };
        draw_rounded_box(dc, hex_box, INPUT_BG, BORDER_LIGHT, state.px(5));

        let done_hover = pt_in_rect(done, state.hover_x, state.hover_y);
        draw_rounded_box(
            dc,
            done,
            if done_hover { BTN_HOVER } else { BTN_IDLE },
            if done_hover { TEXT_WHITE } else { BORDER_LIGHT },
            state.px(5),
        );
        draw_text_in_rect(
            dc,
            done,
            "Done",
            font_or_default(state.font_small),
            TEXT_WHITE,
            DT_CENTER,
        );
    }
}

unsafe fn draw_hsv_quad(dc: HDC, r: RECT, hue: f32) {
    let w = (r.right - r.left).max(1);
    let h = (r.bottom - r.top).max(1);
    unsafe {
        let mem = CreateCompatibleDC(dc);
        if mem.is_null() {
            return;
        }
        let bmi = top_down_bmi(w, h);
        let mut bits: *mut c_void = null_mut();
        let bmp = CreateDIBSection(mem, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
        if bmp.is_null() || bits.is_null() {
            DeleteDC(mem);
            return;
        }
        let old = SelectObject(mem, bmp);
        let px = std::slice::from_raw_parts_mut(bits.cast::<u32>(), (w * h) as usize);
        let fw = (w - 1).max(1) as f32;
        let fh = (h - 1).max(1) as f32;
        for y in 0..h {
            let v = 1.0 - (y as f32 / fh);
            for x in 0..w {
                let s = x as f32 / fw;
                let bgr = hsv_to_bgr(hue, s, v);
                let red = bgr & 0xFF;
                let green = (bgr >> 8) & 0xFF;
                let blue = (bgr >> 16) & 0xFF;
                px[(y * w + x) as usize] = 0xFF00_0000 | (red << 16) | (green << 8) | blue;
            }
        }
        BitBlt(dc, r.left, r.top, w, h, mem, 0, 0, SRCCOPY);
        SelectObject(mem, old);
        DeleteObject(bmp);
        DeleteDC(mem);
    }
}

unsafe fn draw_hue_bar(dc: HDC, r: RECT) {
    let w = (r.right - r.left).max(1);
    let h = (r.bottom - r.top).max(1);
    unsafe {
        let mem = CreateCompatibleDC(dc);
        if mem.is_null() {
            return;
        }
        let bmi = top_down_bmi(w, h);
        let mut bits: *mut c_void = null_mut();
        let bmp = CreateDIBSection(mem, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
        if bmp.is_null() || bits.is_null() {
            DeleteDC(mem);
            return;
        }
        let old = SelectObject(mem, bmp);
        let px = std::slice::from_raw_parts_mut(bits.cast::<u32>(), (w * h) as usize);
        let fh = (h - 1).max(1) as f32;
        for y in 0..h {
            let hue = (y as f32 / fh) * 360.0;
            let bgr = hsv_to_bgr(hue, 1.0, 1.0);
            let red = bgr & 0xFF;
            let green = (bgr >> 8) & 0xFF;
            let blue = (bgr >> 16) & 0xFF;
            let argb = 0xFF00_0000 | (red << 16) | (green << 8) | blue;
            for x in 0..w {
                px[(y * w + x) as usize] = argb;
            }
        }
        BitBlt(dc, r.left, r.top, w, h, mem, 0, 0, SRCCOPY);
        SelectObject(mem, old);
        DeleteObject(bmp);
        DeleteDC(mem);
    }
}

fn hsv_to_bgr(h: f32, s: f32, v: f32) -> u32 {
    let h = h.rem_euclid(360.0);
    let s = s.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0);
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;
    let (r1, g1, b1) = if h < 60.0 {
        (c, x, 0.0)
    } else if h < 120.0 {
        (x, c, 0.0)
    } else if h < 180.0 {
        (0.0, c, x)
    } else if h < 240.0 {
        (0.0, x, c)
    } else if h < 300.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    let r = ((r1 + m) * 255.0).round().clamp(0.0, 255.0) as u32;
    let g = ((g1 + m) * 255.0).round().clamp(0.0, 255.0) as u32;
    let b = ((b1 + m) * 255.0).round().clamp(0.0, 255.0) as u32;
    (b << 16) | (g << 8) | r
}

fn bgr_to_hsv(bgr: u32) -> (f32, f32, f32) {
    let r = (bgr & 0xFF) as f32 / 255.0;
    let g = ((bgr >> 8) & 0xFF) as f32 / 255.0;
    let b = ((bgr >> 16) & 0xFF) as f32 / 255.0;
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let h = if d <= 1e-6 {
        0.0
    } else if (max - r).abs() <= 1e-6 {
        60.0 * (((g - b) / d).rem_euclid(6.0))
    } else if (max - g).abs() <= 1e-6 {
        60.0 * ((b - r) / d + 2.0)
    } else {
        60.0 * ((r - g) / d + 4.0)
    };
    let s = if max <= 1e-6 { 0.0 } else { d / max };
    (h, s, max)
}

fn format_bgr_hex(bgr: u32) -> String {
    let r = bgr & 0xFF;
    let g = (bgr >> 8) & 0xFF;
    let b = (bgr >> 16) & 0xFF;
    format!("#{r:02X}{g:02X}{b:02X}")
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
        String::from_utf16_lossy(&buf[..copied as usize])
    }
}

fn pt_in_rect(r: RECT, x: i32, y: i32) -> bool {
    x >= r.left && x < r.right && y >= r.top && y < r.bottom
}