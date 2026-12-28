//! Windows background polish: single-instance mutex, system tray icon & menu,
//! dynamic shortcut tooltips, and HKCU Run-at-Startup registration.

use std::env;
use std::mem::size_of;
use std::ptr::{null, null_mut};
use std::sync::OnceLock;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_ALREADY_EXISTS, GetLastError, HANDLE, HWND, POINT, SetLastError,
};
use windows_sys::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateBitmap, CreateCompatibleDC, CreateDIBSection,
    DIB_RGB_COLORS, DeleteDC, DeleteObject, HBITMAP, SelectObject,
};
use windows_sys::Win32::System::Registry::{
    HKEY, HKEY_CURRENT_USER, KEY_READ, KEY_WRITE, REG_DWORD, REG_SZ, RegCloseKey, RegDeleteValueW,
    RegOpenKeyExW, RegQueryValueExW, RegSetValueExW,
};
use windows_sys::Win32::System::Threading::CreateMutexW;
use windows_sys::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW,
    Shell_NotifyIconW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconIndirect, CreatePopupMenu, DestroyIcon, DestroyMenu, GetCursorPos,
    HICON, ICONINFO, IDI_APPLICATION, LoadIconW, MF_CHECKED, MF_SEPARATOR, MF_STRING,
    MF_UNCHECKED, PostMessageW, SetForegroundWindow, TPM_BOTTOMALIGN, TPM_LEFTALIGN,
    TPM_RIGHTBUTTON, TrackPopupMenu, WM_NULL, WM_USER,
};

pub const WM_TRAY_CALLBACK: u32 = WM_USER + 1;
pub const CMD_GRAB: usize = 1001;
pub const CMD_EDIT: usize = 1002;
pub const CMD_STARTUP: usize = 1003;
pub const CMD_EXIT: usize = 1004;
pub const CMD_MANAGER: usize = 1005;

const RUN_SUBKEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Run";
const RUN_VALUE_NAME: &str = "OCR";
const LEGACY_RUN_VALUE_NAME: &str = "SnapOCR";

/// Ensures only one OCR daemon runs per Windows user session.
pub struct SingleInstanceGuard {
    handle: HANDLE,
}

impl SingleInstanceGuard {
    pub fn acquire() -> Result<Self, String> {
        let name = to_wide("Local\\OcrSingleInstanceMutex");
        unsafe {
            SetLastError(0);
            let handle = CreateMutexW(null(), 0, name.as_ptr());
            if handle.is_null() {
                return Err("CreateMutexW failed".to_string());
            }
            if GetLastError() == ERROR_ALREADY_EXISTS {
                CloseHandle(handle);
                return Err("OCR is already running in the system tray.".to_string());
            }
            Ok(Self { handle })
        }
    }
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                CloseHandle(self.handle);
            }
        }
    }
}

/// Owns the Windows system tray icon registration and removes it cleanly on exit.
pub struct TrayIcon {
    hwnd: HWND,
    hicon: HICON,
    owns_icon: bool,
}

impl TrayIcon {
    pub fn register(hwnd: HWND, hotkey_label: &str) -> Result<Self, String> {
        // Prefer the icon embedded by build.rs (DPI-correct); keep the pixel icon as a fallback.
        let res_icon = unsafe { crate::gfx::load_app_icon(GetModuleHandleW(null()), true) };
        let (hicon, owns_icon) = if !res_icon.is_null() {
            (res_icon, true)
        } else {
            create_ocr_tray_icon()
                .unwrap_or_else(|| unsafe { (LoadIconW(null_mut(), IDI_APPLICATION), false) })
        };

        let mut nid: NOTIFYICONDATAW = unsafe { std::mem::zeroed() };
        nid.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.uCallbackMessage = WM_TRAY_CALLBACK;
        nid.hIcon = hicon;

        write_tip(&mut nid.szTip, &format_tray_tip(hotkey_label));

        let ok = unsafe { Shell_NotifyIconW(NIM_ADD, &nid) };
        if ok == 0 {
            if owns_icon && !hicon.is_null() {
                unsafe {
                    DestroyIcon(hicon);
                }
            }
            return Err("Shell_NotifyIconW(NIM_ADD) failed".to_string());
        }

        Ok(Self {
            hwnd,
            hicon,
            owns_icon,
        })
    }

    pub fn update_tooltip(&self, hotkey_label: &str) {
        let mut nid: NOTIFYICONDATAW = unsafe { std::mem::zeroed() };
        nid.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = self.hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_TIP;
        write_tip(&mut nid.szTip, &format_tray_tip(hotkey_label));
        unsafe {
            Shell_NotifyIconW(NIM_MODIFY, &nid);
        }
    }

    pub fn show_context_menu(&self, hotkey_label: &str) {
        sync_menu_theme();
        unsafe {
            let menu = CreatePopupMenu();
            if menu.is_null() {
                return;
            }

            let grab_lbl = to_wide(&format_grab_label(hotkey_label));
            let edit_lbl = to_wide("Text Window");
            let mgr_lbl = to_wide("Settings...");
            let startup_lbl = to_wide("Run at Windows Startup");
            let exit_lbl = to_wide("Exit");

            let startup_flags = if is_run_at_startup() {
                MF_STRING | MF_CHECKED
            } else {
                MF_STRING | MF_UNCHECKED
            };

            AppendMenuW(menu, MF_STRING, CMD_GRAB, grab_lbl.as_ptr());
            AppendMenuW(menu, MF_STRING, CMD_EDIT, edit_lbl.as_ptr());
            AppendMenuW(menu, MF_SEPARATOR, 0, null());
            AppendMenuW(menu, MF_STRING, CMD_MANAGER, mgr_lbl.as_ptr());
            AppendMenuW(menu, startup_flags, CMD_STARTUP, startup_lbl.as_ptr());
            AppendMenuW(menu, MF_SEPARATOR, 0, null());
            AppendMenuW(menu, MF_STRING, CMD_EXIT, exit_lbl.as_ptr());

            let mut pt = POINT { x: 0, y: 0 };
            GetCursorPos(&mut pt);
            SetForegroundWindow(self.hwnd);
            TrackPopupMenu(
                menu,
                TPM_BOTTOMALIGN | TPM_LEFTALIGN | TPM_RIGHTBUTTON,
                pt.x,
                pt.y,
                0,
                self.hwnd,
                null(),
            );
            PostMessageW(self.hwnd, WM_NULL, 0, 0);
            DestroyMenu(menu);
        }
    }
}

impl Drop for TrayIcon {
    fn drop(&mut self) {
        unsafe {
            let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
            nid.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
            nid.hWnd = self.hwnd;
            nid.uID = 1;
            Shell_NotifyIconW(NIM_DELETE, &nid);
            if self.owns_icon && !self.hicon.is_null() {
                DestroyIcon(self.hicon);
            }
        }
    }
}

fn format_tray_tip(hotkey_label: &str) -> String {
    if hotkey_label.is_empty() || hotkey_label == "Not set" {
        "OCR".to_string()
    } else {
        format!("OCR ({hotkey_label})")
    }
}

fn format_grab_label(hotkey_label: &str) -> String {
    if hotkey_label.is_empty() || hotkey_label == "Not set" {
        "Grab Text".to_string()
    } else {
        format!("Grab Text  ({hotkey_label})")
    }
}

fn write_tip(dst: &mut [u16; 128], text: &str) {
    dst.fill(0);
    for (slot, ch) in dst.iter_mut().take(127).zip(text.encode_utf16()) {
        *slot = ch;
    }
}

#[must_use]
pub fn is_run_at_startup() -> bool {
    let subkey = to_wide(RUN_SUBKEY);
    let val_name = to_wide(RUN_VALUE_NAME);
    unsafe {
        let mut hkey: HKEY = null_mut();
        if RegOpenKeyExW(HKEY_CURRENT_USER, subkey.as_ptr(), 0, KEY_READ, &mut hkey) != 0 {
            return false;
        }
        let exists = RegQueryValueExW(
            hkey,
            val_name.as_ptr(),
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
        ) == 0;
        RegCloseKey(hkey);
        exists
    }
}

pub fn set_run_at_startup(enable: bool) -> Result<(), String> {
    let subkey = to_wide(RUN_SUBKEY);
    let val_name = to_wide(RUN_VALUE_NAME);
    let legacy_name = to_wide(LEGACY_RUN_VALUE_NAME);

    unsafe {
        let mut hkey: HKEY = null_mut();
        let rc = RegOpenKeyExW(HKEY_CURRENT_USER, subkey.as_ptr(), 0, KEY_WRITE, &mut hkey);
        if rc != 0 {
            return Err(format!("RegOpenKeyExW failed ({rc})"));
        }

        // Remove any legacy startup entry so toggling never leaves duplicates behind.
        RegDeleteValueW(hkey, legacy_name.as_ptr());

        let res = if enable {
            let exe = env::current_exe().map_err(|e| {
                RegCloseKey(hkey);
                format!("current_exe failed: {e}")
            })?;
            let cmd = format!("\"{}\"", exe.display());
            let wide = to_wide(&cmd);
            let byte_len = (wide.len() * size_of::<u16>()) as u32;
            RegSetValueExW(
                hkey,
                val_name.as_ptr(),
                0,
                REG_SZ,
                wide.as_ptr().cast::<u8>(),
                byte_len,
            )
        } else {
            RegDeleteValueW(hkey, val_name.as_ptr())
        };

        RegCloseKey(hkey);
        if res != 0 && enable {
            return Err(format!("RegSetValueExW failed ({res})"));
        }
    }
    Ok(())
}

fn create_ocr_tray_icon() -> Option<(HICON, bool)> {
    const SZ: i32 = 16;
    unsafe {
        let mut bmi: BITMAPINFO = std::mem::zeroed();
        bmi.bmiHeader = BITMAPINFOHEADER {
            biSize: size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: SZ,
            biHeight: -SZ,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB,
            biSizeImage: 0,
            biXPelsPerMeter: 0,
            biYPelsPerMeter: 0,
            biClrUsed: 0,
            biClrImportant: 0,
        };

        let dc = CreateCompatibleDC(null_mut());
        if dc.is_null() {
            return None;
        }
        let mut bits: *mut std::ffi::c_void = null_mut();
        let color_bmp: HBITMAP =
            CreateDIBSection(dc, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
        if color_bmp.is_null() || bits.is_null() {
            DeleteDC(dc);
            return None;
        }

        let pixels = std::slice::from_raw_parts_mut(bits.cast::<u32>(), (SZ * SZ) as usize);
        for y in 0..SZ {
            for x in 0..SZ {
                let on_outer = (x == 1 || x == 14) && (1..=14).contains(&y)
                    || (y == 1 || y == 14) && (1..=14).contains(&x);
                let in_inner = (5..=10).contains(&x) && (5..=10).contains(&y);
                let in_bg = (2..=13).contains(&x) && (2..=13).contains(&y);
                pixels[(y * SZ + x) as usize] = if on_outer {
                    0xFFE0_E0E0
                } else if in_inner {
                    0xFFF5_F5F5
                } else if in_bg {
                    0xFF20_2020
                } else {
                    0x0000_0000
                };
            }
        }

        let mask_bmp = CreateBitmap(SZ, SZ, 1, 1, null());
        let old = SelectObject(dc, color_bmp);
        let ii = ICONINFO {
            fIcon: 1,
            xHotspot: 0,
            yHotspot: 0,
            hbmMask: mask_bmp,
            hbmColor: color_bmp,
        };
        let hicon = CreateIconIndirect(&ii);

        SelectObject(dc, old);
        DeleteObject(mask_bmp);
        DeleteObject(color_bmp);
        DeleteDC(dc);

        if hicon.is_null() {
            None
        } else {
            Some((hicon, true))
        }
    }
}

type SetPreferredAppModeFn = unsafe extern "system" fn(i32) -> i32;
type FlushMenuThemesFn = unsafe extern "system" fn();

static UXTHEME_MENU_FNS: OnceLock<(Option<SetPreferredAppModeFn>, Option<FlushMenuThemesFn>)> =
    OnceLock::new();

/// Sync Win32 tray popup menu theming with the current Windows taskbar Light/Dark setting.
fn sync_menu_theme() {
    const PERSONALIZE: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize";
    let light = read_hkcu_dword(PERSONALIZE, "SystemUsesLightTheme")
        .or_else(|| read_hkcu_dword(PERSONALIZE, "AppsUseLightTheme"));
    // uxtheme.dll ordinal 135 PreferredAppMode: 1 = AllowDark, 2 = ForceDark, 3 = ForceLight.
    let mode: i32 = match light {
        Some(0) => 2,
        Some(_) => 3,
        None => 1,
    };

    let (set_mode, flush_themes) = UXTHEME_MENU_FNS.get_or_init(|| {
        let dll = to_wide("uxtheme.dll");
        unsafe {
            let hmod = LoadLibraryW(dll.as_ptr());
            if hmod.is_null() {
                return (None, None);
            }
            let set_fn = GetProcAddress(hmod, 135usize as *const u8)
                .map(|f| std::mem::transmute::<_, SetPreferredAppModeFn>(f));
            let flush_fn = GetProcAddress(hmod, 136usize as *const u8)
                .map(|f| std::mem::transmute::<_, FlushMenuThemesFn>(f));
            (set_fn, flush_fn)
        }
    });

    unsafe {
        if let Some(f) = set_mode {
            f(mode);
        }
        if let Some(f) = flush_themes {
            f();
        }
    }
}

fn read_hkcu_dword(subkey: &str, value_name: &str) -> Option<u32> {
    let sub = to_wide(subkey);
    let val = to_wide(value_name);
    unsafe {
        let mut hkey: HKEY = null_mut();
        if RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, KEY_READ, &mut hkey) != 0 {
            return None;
        }
        let mut data: u32 = 0;
        let mut data_len = size_of::<u32>() as u32;
        let mut kind: u32 = 0;
        let rc = RegQueryValueExW(
            hkey,
            val.as_ptr(),
            null_mut(),
            &mut kind,
            (&mut data as *mut u32).cast::<u8>(),
            &mut data_len,
        );
        RegCloseKey(hkey);
        if rc == 0 && kind == REG_DWORD && data_len == size_of::<u32>() as u32 {
            Some(data)
        } else {
            None
        }
    }
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}