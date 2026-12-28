//! Multi-monitor Windows screen capture, physical-pixel cropper, and UTF-16 clipboard writer.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{copy_nonoverlapping, null_mut};
use std::thread;
use std::time::Duration;

use image::{Rgb, RgbImage};
use windows_sys::Win32::Foundation::GlobalFree;
use windows_sys::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CreateCompatibleDC, CreateDIBSection,
    DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, ReleaseDC, SRCCOPY, SelectObject,
};
use windows_sys::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, OpenClipboard, RegisterClipboardFormatW, SetClipboardData,
};
use windows_sys::Win32::System::Memory::{
    GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock,
};
use windows_sys::Win32::System::Ole::CF_UNICODETEXT;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
};

/// Selected rectangle in overlay-local physical pixel coordinates (`0..capture.width`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Frozen snapshot of the entire Windows virtual desktop (all monitors, physical pixels).
pub struct ScreenCapture {
    pub origin_x: i32,
    pub origin_y: i32,
    pub width: i32,
    pub height: i32,
    /// Top-down 32-bit BGRA pixels of the captured desktop.
    pub bgra: Vec<u8>,
}

impl ScreenCapture {
    /// Capture all monitors in physical pixels via Win32 GDI `BitBlt` into a top-down DIB.
    pub fn capture_virtual_screen() -> Result<Self, String> {
        unsafe {
            let origin_x = GetSystemMetrics(SM_XVIRTUALSCREEN);
            let origin_y = GetSystemMetrics(SM_YVIRTUALSCREEN);
            let width = GetSystemMetrics(SM_CXVIRTUALSCREEN);
            let height = GetSystemMetrics(SM_CYVIRTUALSCREEN);

            if width <= 0 || height <= 0 {
                return Err("virtual screen reported non-positive dimensions".to_string());
            }

            let screen_dc = GetDC(null_mut());
            if screen_dc.is_null() {
                return Err("GetDC(desktop) failed".to_string());
            }

            let mem_dc = CreateCompatibleDC(screen_dc);
            if mem_dc.is_null() {
                ReleaseDC(null_mut(), screen_dc);
                return Err("CreateCompatibleDC failed".to_string());
            }

            let bmi = top_down_bmi(width, height);
            let mut bits_ptr: *mut c_void = null_mut();
            let hbmp = CreateDIBSection(
                mem_dc,
                &bmi,
                DIB_RGB_COLORS,
                &mut bits_ptr,
                null_mut(),
                0,
            );

            if hbmp.is_null() || bits_ptr.is_null() {
                DeleteDC(mem_dc);
                ReleaseDC(null_mut(), screen_dc);
                return Err("CreateDIBSection failed".to_string());
            }

            let old_obj = SelectObject(mem_dc, hbmp);
            let blit_ok = BitBlt(
                mem_dc,
                0,
                0,
                width,
                height,
                screen_dc,
                origin_x,
                origin_y,
                SRCCOPY,
            );

            let byte_len = (width as usize) * (height as usize) * 4;
            let mut bgra = vec![0u8; byte_len];
            if blit_ok != 0 {
                copy_nonoverlapping(bits_ptr.cast::<u8>(), bgra.as_mut_ptr(), byte_len);
            }

            SelectObject(mem_dc, old_obj);
            DeleteObject(hbmp);
            DeleteDC(mem_dc);
            ReleaseDC(null_mut(), screen_dc);

            if blit_ok == 0 {
                return Err("BitBlt desktop capture failed".to_string());
            }

            Ok(Self {
                origin_x,
                origin_y,
                width,
                height,
                bgra,
            })
        }
    }

    /// Crop `rect` from the frozen BGRA desktop buffer into an `RgbImage` for `ocr-core`.
    #[must_use]
    pub fn crop_to_rgb(&self, rect: CropRect) -> Option<RgbImage> {
        let x0 = rect.x.clamp(0, self.width);
        let y0 = rect.y.clamp(0, self.height);
        let x1 = (rect.x + rect.width).clamp(0, self.width);
        let y1 = (rect.y + rect.height).clamp(0, self.height);

        let w = (x1 - x0) as u32;
        let h = (y1 - y0) as u32;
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
                // DIB is BGRA -> convert to RGB.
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

/// Construct a top-down 32-bit BGRA `BITMAPINFO` header (`biHeight = -height`).
#[must_use]
pub fn top_down_bmi(width: i32, height: i32) -> BITMAPINFO {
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
    bmi
}

/// Write UTF-8 text to the Windows clipboard as UTF-16 (`CF_UNICODETEXT`),
/// normalizing line endings to `\r\n` and retrying briefly if another app holds the clipboard.
pub fn set_clipboard_text(text: &str) -> Result<(), String> {
    set_clipboard_text_and_html(text, None)
}

/// Write plain UTF-16 text (`CF_UNICODETEXT`) AND an optional HTML fragment (`CF_HTML`) in one
/// clipboard transaction so Google Docs, Google Sheets, Word, and Excel paste native tables while
/// plain-text editors receive clean TSV or Markdown.
pub fn set_clipboard_text_and_html(text: &str, html_fragment: Option<&str>) -> Result<(), String> {
    let normalized = normalize_crlf(text);
    let mut utf16: Vec<u16> = normalized.encode_utf16().collect();
    utf16.push(0);
    let byte_len = utf16.len() * size_of::<u16>();

    unsafe {
        let mut opened = false;
        for _ in 0..6 {
            if OpenClipboard(null_mut()) != 0 {
                opened = true;
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        if !opened {
            return Err("OpenClipboard failed (clipboard busy)".to_string());
        }

        if EmptyClipboard() == 0 {
            CloseClipboard();
            return Err("EmptyClipboard failed".to_string());
        }

        let hmem = GlobalAlloc(GMEM_MOVEABLE, byte_len);
        if hmem.is_null() {
            CloseClipboard();
            return Err("GlobalAlloc for clipboard failed".to_string());
        }

        let locked = GlobalLock(hmem);
        if locked.is_null() {
            GlobalFree(hmem);
            CloseClipboard();
            return Err("GlobalLock for clipboard failed".to_string());
        }

        copy_nonoverlapping(utf16.as_ptr(), locked.cast::<u16>(), utf16.len());
        GlobalUnlock(hmem);

        if SetClipboardData(u32::from(CF_UNICODETEXT), hmem).is_null() {
            GlobalFree(hmem);
            CloseClipboard();
            return Err("SetClipboardData failed".to_string());
        }

        if let Some(fragment) = html_fragment {
            let fmt_name: Vec<u16> = "HTML Format"
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            let cf_html = RegisterClipboardFormatW(fmt_name.as_ptr());
            if cf_html != 0 {
                let payload = build_cf_html(fragment);
                let hhtml = GlobalAlloc(GMEM_MOVEABLE, payload.len());
                if !hhtml.is_null() {
                    let hlock = GlobalLock(hhtml);
                    if !hlock.is_null() {
                        copy_nonoverlapping(payload.as_ptr(), hlock.cast::<u8>(), payload.len());
                        GlobalUnlock(hhtml);
                        if SetClipboardData(cf_html, hhtml).is_null() {
                            GlobalFree(hhtml);
                        }
                    } else {
                        GlobalFree(hhtml);
                    }
                }
            }
        }

        // Ownership of successfully set handles now belongs to Windows; do not call GlobalFree.
        CloseClipboard();
    }

    Ok(())
}

/// Build a Microsoft `CF_HTML` UTF-8 payload with exact 10-digit byte offsets (NUL-terminated).
fn build_cf_html(fragment: &str) -> Vec<u8> {
    const PREFIX: &str = "<html><body>\r\n<!--StartFragment-->";
    const SUFFIX: &str = "<!--EndFragment-->\r\n</body></html>\r\n";
    const HEADER_LEN: usize = concat!(
        "Version:0.9\r\n",
        "StartHTML:0000000000\r\n",
        "EndHTML:0000000000\r\n",
        "StartFragment:0000000000\r\n",
        "EndFragment:0000000000\r\n",
    )
    .len();

    let start_html = HEADER_LEN;
    let start_fragment = start_html + PREFIX.len();
    let end_fragment = start_fragment + fragment.len();
    let end_html = end_fragment + SUFFIX.len();

    let payload = format!(
        "Version:0.9\r\n\
         StartHTML:{start_html:010}\r\n\
         EndHTML:{end_html:010}\r\n\
         StartFragment:{start_fragment:010}\r\n\
         EndFragment:{end_fragment:010}\r\n\
         {PREFIX}{fragment}{SUFFIX}"
    );
    let mut bytes = payload.into_bytes();
    bytes.push(0);
    bytes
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn builds_valid_utf8_cf_html_byte_offsets() {
        let frag = "<table><tr><td>Привет</td><td>19</td></tr></table>";
        let bytes = build_cf_html(frag);
        assert_eq!(bytes.last(), Some(&0));
        let text = std::str::from_utf8(&bytes[..bytes.len() - 1]).unwrap();
        let parse_off = |key: &str| -> usize {
            text.lines()
                .find_map(|l| l.strip_prefix(key))
                .unwrap()
                .parse()
                .unwrap()
        };
        let sh = parse_off("StartHTML:");
        let eh = parse_off("EndHTML:");
        let sf = parse_off("StartFragment:");
        let ef = parse_off("EndFragment:");
        assert_eq!(&text[sf..ef], frag);
        assert!(text[sh..eh].starts_with("<html><body>"));
        assert!(text[sh..eh].ends_with("</body></html>\r\n"));
    }
}