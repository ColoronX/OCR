//! Cursor-anchored scroll-wheel zoom viewport math for the Windows selection overlay.

use crate::capture::CropRect;

pub const MIN_ZOOM: f32 = 1.0;
pub const MAX_ZOOM: f32 = 4.0;

/// Maps between overlay screen pixels and physical desktop capture pixels under zoom (`1.0x..=4.0x`).
#[derive(Debug, Clone, Copy)]
pub struct ZoomViewport {
    pub origin_x: i32,
    pub origin_y: i32,
    pub width: i32,
    pub height: i32,
    pub zoom: f32,
    /// Top-left visible desktop physical coordinate inside `0..width`.
    pub view_x: f32,
    /// Top-left visible desktop physical coordinate inside `0..height`.
    pub view_y: f32,
}

impl ZoomViewport {
    #[must_use]
    pub fn new(origin_x: i32, origin_y: i32, width: i32, height: i32) -> Self {
        Self {
            origin_x,
            origin_y,
            width: width.max(1),
            height: height.max(1),
            zoom: MIN_ZOOM,
            view_x: 0.0,
            view_y: 0.0,
        }
    }

    #[must_use]
    pub fn is_zoomed(&self) -> bool {
        self.zoom > 1.01
    }

    /// Convert overlay-local screen coordinates to physical desktop capture coordinates.
    #[must_use]
    pub fn screen_to_desktop(&self, sx: i32, sy: i32) -> (f32, f32) {
        let dx = (self.view_x + sx as f32 / self.zoom).clamp(0.0, self.width as f32);
        let dy = (self.view_y + sy as f32 / self.zoom).clamp(0.0, self.height as f32);
        (dx, dy)
    }

    /// Convert physical desktop capture coordinates to overlay-local screen coordinates.
    #[must_use]
    pub fn desktop_to_screen(&self, dx: f32, dy: f32) -> (i32, i32) {
        let sx = ((dx - self.view_x) * self.zoom).round() as i32;
        let sy = ((dy - self.view_y) * self.zoom).round() as i32;
        (sx, sy)
    }

    /// Apply a Win32 mouse-wheel delta (`+120` = one notch up / zoom in) anchored at overlay pixel `(sx, sy)`.
    /// Returns `true` if zoom changed.
    pub fn zoom_at_screen(&mut self, sx: i32, sy: i32, wheel_delta: i16) -> bool {
        if wheel_delta == 0 {
            return false;
        }
        let steps = f32::from(wheel_delta) / 120.0;
        let factor = 1.25_f32.powf(steps);
        let mut next = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        if next < 1.05 {
            next = MIN_ZOOM;
        }
        if (next - self.zoom).abs() < 1e-4 {
            return false;
        }

        let (anchor_x, anchor_y) = self.screen_to_desktop(sx, sy);
        self.zoom = next;

        let vis_w = self.width as f32 / self.zoom;
        let vis_h = self.height as f32 / self.zoom;
        let max_vx = (self.width as f32 - vis_w).max(0.0);
        let max_vy = (self.height as f32 - vis_h).max(0.0);

        self.view_x = (anchor_x - sx as f32 / self.zoom).clamp(0.0, max_vx);
        self.view_y = (anchor_y - sy as f32 / self.zoom).clamp(0.0, max_vy);
        true
    }

    /// Reset zoom back to `1.0x`. Returns `true` if previously zoomed.
    pub fn reset(&mut self) -> bool {
        if !self.is_zoomed() {
            return false;
        }
        self.zoom = MIN_ZOOM;
        self.view_x = 0.0;
        self.view_y = 0.0;
        true
    }

    /// Integer desktop source rectangle `(vx, vy, vw, vh)` currently visible on the overlay.
    #[must_use]
    pub fn visible_source_rect(&self) -> (i32, i32, i32, i32) {
        let vx = (self.view_x.floor() as i32).clamp(0, self.width - 1);
        let vy = (self.view_y.floor() as i32).clamp(0, self.height - 1);
        let vw = ((self.width as f32 / self.zoom).ceil() as i32).clamp(1, self.width - vx);
        let vh = ((self.height as f32 / self.zoom).ceil() as i32).clamp(1, self.height - vy);
        (vx, vy, vw, vh)
    }

    /// Project a physical desktop `CropRect` into overlay screen `(x, y, w, h)`.
    #[must_use]
    pub fn project_crop_to_screen(&self, sel: CropRect) -> (i32, i32, i32, i32) {
        let (x0, y0) = self.desktop_to_screen(sel.x as f32, sel.y as f32);
        let (x1, y1) = self.desktop_to_screen((sel.x + sel.width) as f32, (sel.y + sel.height) as f32);
        (x0, y0, (x1 - x0).max(1), (y1 - y0).max(1))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn scroll_zoom_keeps_desktop_pixel_under_cursor_pinned() {
        let mut vp = ZoomViewport::new(0, 0, 1920, 1080);
        let (sx, sy) = (640, 420);
        let before = vp.screen_to_desktop(sx, sy);

        assert!(vp.zoom_at_screen(sx, sy, 120)); // 1.25x
        assert!(vp.zoom_at_screen(sx, sy, 120)); // ~1.5625x
        assert!(vp.is_zoomed());

        let after = vp.screen_to_desktop(sx, sy);
        assert!((before.0 - after.0).abs() < 0.05);
        assert!((before.1 - after.1).abs() < 0.05);

        // Scrolling back down snaps cleanly to 1.0x at origin (0, 0).
        assert!(vp.zoom_at_screen(sx, sy, -240));
        assert!(!vp.is_zoomed());
        assert_eq!(vp.view_x, 0.0);
        assert_eq!(vp.view_y, 0.0);
    }

    #[test]
    fn desktop_selection_projects_accurately_under_zoom() {
        let mut vp = ZoomViewport::new(0, 0, 1000, 600);
        vp.zoom = 2.0;
        vp.view_x = 100.0;
        vp.view_y = 50.0;

        let crop = CropRect {
            x: 200,
            y: 150,
            width: 100,
            height: 40,
        };
        let (sx, sy, sw, sh) = vp.project_crop_to_screen(crop);
        assert_eq!((sx, sy, sw, sh), (200, 200, 200, 80));
    }
}