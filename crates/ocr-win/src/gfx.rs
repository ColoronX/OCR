//! Shared GDI helpers for every OCR window:
//! - neutral accent palette
//! - anti-aliased rounded rectangles (GDI `RoundRect` has no anti-aliasing)
//! - crisp dashed selection frame
//! - Segoe Fluent Icons font loader (falls back to Segoe MDL2 Assets)
//! - embedded app-icon loader

use std::ffi::c_void;
use std::ptr::null_mut;

use windows_sys::Win32::Foundation::RECT;
use windows_sys::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, AlphaBlend, BLENDFUNCTION, CreateCompatibleDC, CreateDIBSection,
    CreateFontW, CreateSolidBrush, DIB_RGB_COLORS, DT_NOPREFIX, DT_SINGLELINE, DT_VCENTER,
    DeleteDC, DeleteObject, DrawTextW, FillRect, GetTextFaceW, HDC, HFONT, HGDIOBJ, SelectObject,
    SetBkMode, SetTextColor, TRANSPARENT,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GetSystemMetrics, HICON, IMAGE_ICON, LR_DEFAULTCOLOR, LoadImageW, SM_CXICON, SM_CXSMICON,
    SM_CYICON, SM_CYSMICON,
};

use crate::capture::top_down_bmi;

/// Anti-aliased rounded rectangle with a 1px border.
/// `radius` is the true corner radius in pixels (not the GDI ellipse diameter).
/// Colors are `0x00BBGGRR`.
pub unsafe fn draw_rounded_box(dc: HDC, rect: RECT, fill: u32, border: u32, radius: i32) {
    let w = rect.right - rect.left;
    let h = rect.bottom - rect.top;
    if w <= 0 || h <= 0 {
        return;
    }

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
        let (fr, fg, fb) = split_rgb(fill);
        let (br, bg, bb) = split_rgb(border);

        let hw = w as f32 * 0.5;
        let hh = h as f32 * 0.5;
        let rad = (radius as f32).clamp(0.0, hw.min(hh));
        let border_w = 1.0_f32;

        for y in 0..h {
            let qy = ((y as f32 + 0.5) - hh).abs() - (hh - rad);
            for x in 0..w {
                let qx = ((x as f32 + 0.5) - hw).abs() - (hw - rad);
                let outside = qx.max(0.0).hypot(qy.max(0.0));
                let inside = qx.max(qy).min(0.0);
                let dist = outside + inside - rad;

                let outer = (0.5 - dist).clamp(0.0, 1.0);
                if outer <= 0.0 {
                    px[(y * w + x) as usize] = 0;
                    continue;
                }
                let inner = (0.5 - (dist + border_w)).clamp(0.0, 1.0);
                let ring = (outer - inner).max(0.0);

                // Premultiplied BGRA.
                let r = (fr * inner + br * ring).round() as u32;
                let g = (fg * inner + bg * ring).round() as u32;
                let b = (fb * inner + bb * ring).round() as u32;
                let a = (outer * 255.0).round() as u32;
                px[(y * w + x) as usize] = (a << 24) | (r << 16) | (g << 8) | b;
            }
        }

        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        AlphaBlend(dc, rect.left, rect.top, w, h, mem, 0, 0, w, h, blend);

        SelectObject(mem, old);
        DeleteObject(bmp);
        DeleteDC(mem);
    }
}

fn split_rgb(c: u32) -> (f32, f32, f32) {
    (
        (c & 0xFF) as f32,
        ((c >> 8) & 0xFF) as f32,
        ((c >> 16) & 0xFF) as f32,
    )
}

/// ShareX-style alternating two-color dashed rectangular frame (pixel-exact, high contrast
/// on both bright and dark backgrounds). Draws *inside* `(x, y, w, h)` when `inset` is `true`
/// (screen-edge capture indicator), or *outside* when `false` (selection frame).
#[allow(clippy::too_many_arguments)]
pub unsafe fn draw_alternating_dashed_frame(
    dc: HDC,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    t: i32,
    dash: i32,
    color_a: u32,
    color_b: u32,
    inset: bool,
) {
    let t = t.max(1);
    let dash = dash.max(2);
    let (l, tp, r, b) = if inset {
        (x, y, x + w, y + h)
    } else {
        (x - t, y - t, x + w + t, y + h + t)
    };
    if r <= l || b <= tp {
        return;
    }

    unsafe {
        let br_a = CreateSolidBrush(color_a);
        let br_b = CreateSolidBrush(color_b);

        let mut cx = l;
        let mut alt = false;
        while cx < r {
            let end = (cx + dash).min(r);
            let br = if alt { br_b } else { br_a };
            fill(dc, br, cx, tp, end, (tp + t).min(b));
            fill(dc, br, cx, (b - t).max(tp), end, b);
            cx += dash;
            alt = !alt;
        }

        let mut cy = tp;
        let mut alt_y = false;
        while cy < b {
            let end = (cy + dash).min(b);
            let br = if alt_y { br_b } else { br_a };
            fill(dc, br, l, cy, (l + t).min(r), end);
            fill(dc, br, (r - t).max(l), cy, r, end);
            cy += dash;
            alt_y = !alt_y;
        }

        DeleteObject(br_a);
        DeleteObject(br_b);
    }
}

unsafe fn fill(dc: HDC, brush: HGDIOBJ, l: i32, t: i32, r: i32, b: i32) {
    let rc = RECT {
        left: l,
        top: t,
        right: r,
        bottom: b,
    };
    unsafe {
        FillRect(dc, &rc, brush);
    }
}



/// "Segoe Fluent Icons" (Win11) or "Segoe MDL2 Assets" (Win10) at `height_px`.
/// Returns null if neither exists. GDI silently substitutes missing fonts, so verify the face.
pub unsafe fn create_icon_font(ref_dc: HDC, height_px: i32) -> HFONT {
    for name in ["Segoe Fluent Icons", "Segoe MDL2 Assets"] {
        let face = to_wide(name);
        unsafe {
            let hfont = CreateFontW(
                -height_px,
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
                5,
                0,
                face.as_ptr(),
            );
            if hfont.is_null() {
                continue;
            }
            let old = SelectObject(ref_dc, hfont);
            let mut buf = [0u16; 64];
            let n = GetTextFaceW(ref_dc, buf.len() as i32, buf.as_mut_ptr());
            SelectObject(ref_dc, old);
            let got = String::from_utf16_lossy(&buf[..(n.max(1) as usize - 1)]);
            if got.eq_ignore_ascii_case(name) {
                return hfont;
            }
            DeleteObject(hfont);
        }
    }
    null_mut()
}

/// Single-line text (or one icon glyph) in `rect`, vertically centered.
pub unsafe fn draw_text_in_rect(
    dc: HDC,
    mut rect: RECT,
    text: &str,
    font: HGDIOBJ,
    color: u32,
    align: u32,
) {
    unsafe {
        let old_font = SelectObject(dc, font);
        SetBkMode(dc, TRANSPARENT as i32);
        SetTextColor(dc, color);
        let wide = to_wide(text);
        DrawTextW(
            dc,
            wide.as_ptr(),
            (wide.len() - 1) as i32,
            &mut rect,
            align | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
        );
        SelectObject(dc, old_font);
    }
}

/// Load the icon embedded by `build.rs` (resource id 1) at the system's big or small size.
/// Returns null if no resource is embedded (Windows then uses the default icon).
pub unsafe fn load_app_icon(hinstance: *mut c_void, small: bool) -> HICON {
    unsafe {
        let (cx, cy) = if small {
            (GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON))
        } else {
            (GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON))
        };
        LoadImageW(hinstance, 1usize as *const u16, IMAGE_ICON, cx, cy, LR_DEFAULTCOLOR) as HICON
    }
}

pub fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}
