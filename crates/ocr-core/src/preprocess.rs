//! Screenshot preprocessing, SIMD resizing, BGR CHW tensor packing (det, rec, doc_ori, textline_ori),
//! word-gap splitting, bounded 640px phrase chunking, and bilinear quad cropping.

use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::{Rgb, RgbImage};

use crate::{OcrConfig, OcrError, Point, Quad};

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const INV_255_STD: [f32; 3] = [
    1.0 / (255.0 * IMAGENET_STD[0]),
    1.0 / (255.0 * IMAGENET_STD[1]),
    1.0 / (255.0 * IMAGENET_STD[2]),
];
const MEAN_OVER_STD: [f32; 3] = [
    IMAGENET_MEAN[0] / IMAGENET_STD[0],
    IMAGENET_MEAN[1] / IMAGENET_STD[1],
    IMAGENET_MEAN[2] / IMAGENET_STD[2],
];
const REC_SCALE: f32 = 2.0 / 255.0;
const TINY_CROP_2X_THRESHOLD: u32 = 140;
const SMALL_CROP_1_5X_THRESHOLD: u32 = 220;
const MAX_REC_WIDTH: u32 = 3072;

#[derive(Debug, Clone)]
pub struct PreparedImage {
    pub rgb: RgbImage,
    pub orig_width: u32,
    pub orig_height: u32,
    pub scale: f32,
    pub pad_px: u32,
    pub inverted: bool,
}

impl PreparedImage {
    #[must_use]
    pub fn map_point_to_original(&self, x: f32, y: f32) -> Point {
        let pad = self.pad_px as f32;
        Point {
            x: ((x - pad) / self.scale).clamp(0.0, self.orig_width as f32),
            y: ((y - pad) / self.scale).clamp(0.0, self.orig_height as f32),
        }
    }

    #[must_use]
    pub fn map_quad_to_original(&self, quad: Quad) -> Quad {
        Quad {
            corners: quad
                .corners
                .map(|p| self.map_point_to_original(p.x, p.y)),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DetTensor {
    pub data: Vec<f32>,
    pub width: u32,
    pub height: u32,
    /// Unpadded active image region inside `(width, height)` before right/bottom bucket padding.
    pub resized_w: u32,
    pub resized_h: u32,
    pub scale_x: f32,
    pub scale_y: f32,
}

#[derive(Debug, Clone)]
pub struct RecBatchTensor {
    pub data: Vec<f32>,
    pub batch_size: usize,
    pub height: u32,
    pub width: u32,
}

pub fn prepare_image(src: &RgbImage, config: &OcrConfig) -> Result<PreparedImage, OcrError> {
    let orig_width = src.width();
    let orig_height = src.height();
    if orig_width == 0 || orig_height == 0 {
        return Err(OcrError::Image("input image has zero dimensions".into()));
    }

    let inverted = config.normalize_dark_mode && is_dark_background(src);
    let inverted_owned;
    let working: &RgbImage = if inverted {
        inverted_owned = invert_rgb(src);
        &inverted_owned
    } else {
        src
    };

    let short_side = orig_width.min(orig_height);
    let long_side = orig_width.max(orig_height);
    // Upscale 2x on tiny/thin strips (<140px tall) including wide single-line grabs up to 2560px
    // after scaling, and 1.5x on small crops (<220px), avoiding pixel blowup on large screenshots.
    let thin_strip = short_side < 100 && long_side * 2 <= 2560;
    let auto_scale = if !config.upscale_small_crops {
        1.0_f32
    } else if (short_side < TINY_CROP_2X_THRESHOLD && long_side * 2 <= config.det_max_side)
        || thin_strip
    {
        2.0_f32
    } else if short_side >= SMALL_CROP_1_5X_THRESHOLD && long_side <= 1280 {
        (1920.0 / long_side as f32).min(2.5)
    } else if short_side < SMALL_CROP_1_5X_THRESHOLD
        && (long_side * 3) / 2 <= config.det_max_side.max(1920)
    {
        1.5_f32
    } else {
        1.0_f32
    };

    let max_dim = long_side as f32;
    let max_safe_scale = (3840.0 / max_dim).clamp(1.0, 3.0);
    let desired_scale = auto_scale
        .max(config.user_zoom_scale.clamp(1.0, 3.0))
        .min(max_safe_scale);

    let scaled_owned;
    let (scaled_ref, scale): (&RgbImage, f32) = if desired_scale > 1.05 {
        let up_w = ((orig_width as f32) * desired_scale).round().max(1.0) as u32;
        let up_h = ((orig_height as f32) * desired_scale).round().max(1.0) as u32;
        let actual_scale = up_w as f32 / orig_width as f32;
        scaled_owned = resize_rgb(working, up_w, up_h, FilterType::Mitchell)?;
        (&scaled_owned, actual_scale)
    } else {
        (working, 1.0)
    };

    let pad_px = config.crop_padding_px;
    let rgb = if pad_px > 0 {
        let border = estimate_border_color(scaled_ref);
        pad_rgb(scaled_ref, pad_px, border)
    } else {
        scaled_ref.clone()
    };

    Ok(PreparedImage {
        rgb,
        orig_width,
        orig_height,
        scale,
        pad_px,
        inverted,
    })
}

pub fn build_det_tensor(prep: &PreparedImage, config: &OcrConfig) -> Result<DetTensor, OcrError> {
    let src_w = prep.rgb.width();
    let src_h = prep.rgb.height();
    let max_dim = src_w.max(src_h);

    let effective_det_max = if config.user_zoom_scale > 1.05 {
        ((config.det_max_side as f32) * config.user_zoom_scale.min(2.0))
            .round()
            .min(2560.0) as u32
    } else if prep.scale > 1.05 {
        config.det_max_side.max(1920)
    } else {
        config.det_max_side
    };

    let ratio = if max_dim > effective_det_max {
        effective_det_max as f32 / max_dim as f32
    } else {
        1.0
    };

    // Preserve exact aspect ratio and pad right/bottom with the seamless border color instead
    // of stretching small crops to multiples of 32 or creating harsh mid-gray walls.
    let resized_w = (src_w as f32 * ratio).round().max(1.0) as u32;
    let resized_h = (src_h as f32 * ratio).round().max(1.0) as u32;
    let (det_w, det_h) = if config.use_gpu {
        (round_up_64(resized_w), round_up_64(resized_h))
    } else {
        (round_up_32(resized_w), round_up_32(resized_h))
    };

    let owned_resized;
    let active_img: &RgbImage = if resized_w == src_w && resized_h == src_h {
        &prep.rgb
    } else {
        owned_resized = resize_rgb(&prep.rgb, resized_w, resized_h, FilterType::Bilinear)?;
        &owned_resized
    };

    let data = if det_w == resized_w && det_h == resized_h {
        pack_imagenet_bgr_chw(active_img)
    } else {
        let pad_bgr = estimate_border_color(active_img);
        pack_imagenet_bgr_chw_padded(active_img, det_w, det_h, pad_bgr)
    };

    Ok(DetTensor {
        data,
        width: det_w,
        height: det_h,
        resized_w,
        resized_h,
        scale_x: resized_w as f32 / src_w as f32,
        scale_y: resized_h as f32 / src_h as f32,
    })
}

pub fn build_doc_ori_tensor(src: &RgbImage) -> Result<Vec<f32>, OcrError> {
    let w = src.width();
    let h = src.height();
    if w == 0 || h == 0 {
        return Err(OcrError::Image("doc_ori input has zero dimensions".into()));
    }
    let short = w.min(h) as f32;
    let scale = 256.0 / short;
    let rw = ((w as f32 * scale).round() as u32).max(224);
    let rh = ((h as f32 * scale).round() as u32).max(224);
    let resized = resize_rgb(src, rw, rh, FilterType::Bilinear)?;

    let x0 = (rw - 224) / 2;
    let y0 = (rh - 224) / 2;
    let cropped = image::imageops::crop_imm(&resized, x0, y0, 224, 224).to_image();
    Ok(pack_imagenet_bgr_chw(&cropped))
}

pub fn build_textline_ori_batch(crops: &[&RgbImage]) -> Result<Vec<f32>, OcrError> {
    if crops.is_empty() {
        return Err(OcrError::Image("empty textline_ori batch".into()));
    }
    let sample_len = 3 * 80 * 160;
    let mut data = Vec::with_capacity(crops.len() * sample_len);
    let mut resizer = Resizer::new();
    for crop in crops {
        // On wide lines (e.g. 45:1 code/terminal strips), squashing the full width into 160x80
        // crushes letters into vertical noise and causes false 180-deg flips. Sample a centered
        // ~3:1 window so glyph geometry stays recognizable.
        let w = crop.width();
        let h = crop.height().max(1);
        let sampled;
        let src: &RgbImage = if w > h * 4 {
            let win_w = (h * 3).min(w).max(1);
            let x0 = (w - win_w) / 2;
            sampled = image::imageops::crop_imm(*crop, x0, 0, win_w, h).to_image();
            &sampled
        } else {
            crop
        };
        let resized = resize_rgb_with(&mut resizer, src, 160, 80, FilterType::Bilinear)?;
        data.extend_from_slice(&pack_imagenet_bgr_chw(&resized));
    }
    Ok(data)
}

fn pack_imagenet_bgr_chw(img: &RgbImage) -> Vec<f32> {
    let plane = (img.width() as usize) * (img.height() as usize);
    let mut data = vec![0.0_f32; 3 * plane];
    let raw = img.as_raw();

    for idx in 0..plane {
        let base = idx * 3;
        data[idx] = f32::from(raw[base + 2]) * INV_255_STD[0] - MEAN_OVER_STD[0];
        data[plane + idx] = f32::from(raw[base + 1]) * INV_255_STD[1] - MEAN_OVER_STD[1];
        data[2 * plane + idx] = f32::from(raw[base]) * INV_255_STD[2] - MEAN_OVER_STD[2];
    }
    data
}

fn pack_imagenet_bgr_chw_padded(
    img: &RgbImage,
    dst_w: u32,
    dst_h: u32,
    pad_rgb_px: Rgb<u8>,
) -> Vec<f32> {
    let sw = img.width() as usize;
    let sh = img.height() as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let plane = dw * dh;
    let mut data = vec![0.0_f32; 3 * plane];

    let fill_b = f32::from(pad_rgb_px[2]) * INV_255_STD[0] - MEAN_OVER_STD[0];
    let fill_g = f32::from(pad_rgb_px[1]) * INV_255_STD[1] - MEAN_OVER_STD[1];
    let fill_r = f32::from(pad_rgb_px[0]) * INV_255_STD[2] - MEAN_OVER_STD[2];
    data[..plane].fill(fill_b);
    data[plane..2 * plane].fill(fill_g);
    data[2 * plane..3 * plane].fill(fill_r);

    let raw = img.as_raw();
    let copy_w = sw.min(dw);
    let copy_h = sh.min(dh);

    for y in 0..copy_h {
        let src_row = y * sw;
        let dst_row = y * dw;
        for x in 0..copy_w {
            let base = (src_row + x) * 3;
            let idx = dst_row + x;
            data[idx] = f32::from(raw[base + 2]) * INV_255_STD[0] - MEAN_OVER_STD[0];
            data[plane + idx] = f32::from(raw[base + 1]) * INV_255_STD[1] - MEAN_OVER_STD[1];
            data[2 * plane + idx] = f32::from(raw[base]) * INV_255_STD[2] - MEAN_OVER_STD[2];
        }
    }
    data
}

#[must_use]
pub fn crop_quad(src: &RgbImage, quad: &Quad) -> Option<RgbImage> {
    let dst_w = quad.width().round().max(1.0) as u32;
    let dst_h = quad.height().round().max(1.0) as u32;
    if dst_w == 0 || dst_h == 0 || src.width() == 0 || src.height() == 0 {
        return None;
    }

    let [tl, tr, br, bl] = quad.corners;

    // Fast slice-copy path for axis-aligned desktop text boxes (avoids per-pixel bilinear math).
    let axis_aligned = (tl.y - tr.y).abs() < 0.5
        && (bl.y - br.y).abs() < 0.5
        && (tl.x - bl.x).abs() < 0.5
        && (tr.x - br.x).abs() < 0.5
        && tr.x > tl.x
        && bl.y > tl.y;
    if axis_aligned {
        let x0 = (tl.x.round().max(0.0) as u32).min(src.width() - 1);
        let y0 = (tl.y.round().max(0.0) as u32).min(src.height() - 1);
        let x1 = (tr.x.round().max(0.0) as u32).clamp(x0 + 1, src.width());
        let y1 = (bl.y.round().max(0.0) as u32).clamp(y0 + 1, src.height());
        let w = x1 - x0;
        let h = y1 - y0;
        let mut out = RgbImage::new(w, h);
        let src_raw = src.as_raw();
        let dst_raw = out.as_mut();
        let src_stride = (src.width() as usize) * 3;
        let dst_stride = (w as usize) * 3;
        let x0_off = (x0 as usize) * 3;
        for row in 0..(h as usize) {
            let s = (y0 as usize + row) * src_stride + x0_off;
            let d = row * dst_stride;
            dst_raw[d..d + dst_stride].copy_from_slice(&src_raw[s..s + dst_stride]);
        }
        return Some(out);
    }

    let mut out = RgbImage::new(dst_w, dst_h);
    let max_x = (src.width() - 1) as f32;
    let max_y = (src.height() - 1) as f32;
    let raw = src.as_raw();
    let src_w = src.width() as usize;

    let inv_w = if dst_w > 1 {
        1.0 / (dst_w - 1) as f32
    } else {
        0.0
    };
    let inv_h = if dst_h > 1 {
        1.0 / (dst_h - 1) as f32
    } else {
        0.0
    };

    for y in 0..dst_h {
        let v = y as f32 * inv_h;
        for x in 0..dst_w {
            let u = x as f32 * inv_w;
            let top_x = tl.x + (tr.x - tl.x) * u;
            let top_y = tl.y + (tr.y - tl.y) * u;
            let bot_x = bl.x + (br.x - bl.x) * u;
            let bot_y = bl.y + (br.y - bl.y) * u;

            let sx = (top_x + (bot_x - top_x) * v).clamp(0.0, max_x);
            let sy = (top_y + (bot_y - top_y) * v).clamp(0.0, max_y);

            let px = sample_bilinear(raw, src_w, src.height() as usize, sx, sy);
            out.put_pixel(x, y, px);
        }
    }

    Some(out)
}

/// Unroll a curved text line into a straight strip by sampling along the normals of its spine.
#[must_use]
pub fn crop_spine(src: &RgbImage, spine: &crate::postprocess::Spine) -> Option<RgbImage> {
    let pts = &spine.points;
    let lengths: Vec<f32> = pts
        .windows(2)
        .map(|s| (s[1].x - s[0].x).hypot(s[1].y - s[0].y))
        .collect();
    let total: f32 = lengths.iter().sum();
    let out_w = total.round() as u32;
    let out_h = (spine.half_height * 2.0).round() as u32;
    if out_w < 2 || out_h < 2 || src.width() == 0 || src.height() == 0 {
        return None;
    }
    let (w, h) = (src.width() as usize, src.height() as usize);
    let raw = src.as_raw();
    let mut out = RgbImage::new(out_w, out_h);
    let (mut seg, mut start) = (0_usize, 0.0_f32);
    for x in 0..out_w {
        let s = x as f32;
        while seg + 1 < lengths.len() && s > start + lengths[seg] {
            start += lengths[seg];
            seg += 1;
        }
        let (p, q) = (pts[seg], pts[seg + 1]);
        let len = lengths[seg].max(1e-3);
        let (tx, ty) = ((q.x - p.x) / len, (q.y - p.y) / len);
        let (cx, cy) = (p.x + tx * (s - start), p.y + ty * (s - start));
        for y in 0..out_h {
            let off = y as f32 - spine.half_height;
            let sx = (cx - ty * off).clamp(0.0, (w - 1) as f32);
            let sy = (cy + tx * off).clamp(0.0, (h - 1) as f32);
            out.put_pixel(x, y, sample_bilinear(raw, w, h, sx, sy));
        }
    }
    Some(out)
}

struct InkAnalysis {
    segments: Vec<(usize, usize)>,
    col_ink_counts: Vec<usize>,
    bg_color: Rgb<u8>,
    pad_x: u32,
}

fn analyze_line_word_gaps(line_crop: &RgbImage) -> Option<InkAnalysis> {
    let w = line_crop.width() as usize;
    let h = line_crop.height() as usize;
    if w < 12 || h < 6 {
        return None;
    }

    let raw = line_crop.as_raw();
    let mut lumas = Vec::with_capacity(w * h);
    for px in raw.chunks_exact(3) {
        let luma = ((77 * u32::from(px[0]) + 150 * u32::from(px[1]) + 29 * u32::from(px[2]))
            >> 8) as u8;
        lumas.push(luma);
    }

    let mut sorted = lumas.clone();
    sorted.sort_unstable();
    let p05 = sorted[(sorted.len() * 5) / 100];
    let p95 = sorted[(sorted.len() * 95) / 100];
    let contrast = p95.saturating_sub(p05);
    if contrast < 35 {
        return None;
    }

    let mut border_lumas = Vec::with_capacity(66);
    for x in (0..w).step_by((w / 32).max(1)) {
        border_lumas.push(lumas[x]);
        border_lumas.push(lumas[(h - 1) * w + x]);
    }
    border_lumas.sort_unstable();
    let border_med = border_lumas.get(border_lumas.len() / 2).copied().unwrap_or(255);
    let dark_bg = border_med.abs_diff(p05) < border_med.abs_diff(p95);

    let delta = ((u16::from(contrast) * 32) / 100).max(22) as u8;
    let ink_thresh = if dark_bg {
        p05.saturating_add(delta)
    } else {
        p95.saturating_sub(delta)
    };
    let is_ink = |luma: u8| if dark_bg { luma > ink_thresh } else { luma < ink_thresh };

    let mut bg_rs = Vec::new();
    let mut bg_gs = Vec::new();
    let mut bg_bs = Vec::new();
    for y in [0, h - 1] {
        let row = y * w;
        for x in (0..w).step_by((w / 64).max(1)) {
            if !is_ink(lumas[row + x]) {
                let p = (row + x) * 3;
                bg_rs.push(raw[p]);
                bg_gs.push(raw[p + 1]);
                bg_bs.push(raw[p + 2]);
            }
        }
    }
    bg_rs.sort_unstable();
    bg_gs.sort_unstable();
    bg_bs.sort_unstable();
    let bg_color = Rgb([
        bg_rs.get(bg_rs.len() / 2).copied().unwrap_or(255),
        bg_gs.get(bg_gs.len() / 2).copied().unwrap_or(255),
        bg_bs.get(bg_bs.len() / 2).copied().unwrap_or(255),
    ]);

    let mut col_ink_counts = vec![0usize; w];
    let mut col_has_ink = vec![false; w];
    let mut y_min = h;
    let mut y_max = 0usize;
    let mut blank_cols = 0usize;

    for x in 0..w {
        let mut cnt = 0usize;
        for y in 0..h {
            if is_ink(lumas[y * w + x]) {
                cnt += 1;
                y_min = y_min.min(y);
                y_max = y_max.max(y);
            }
        }
        col_ink_counts[x] = cnt;
        col_has_ink[x] = cnt > 0;
        if cnt == 0 {
            blank_cols += 1;
        }
    }

    if y_max <= y_min || blank_cols == 0 {
        return None;
    }

    let ink_h = (y_max - y_min + 1) as f32;
    let min_space_gap = (ink_h * 0.28).round().max(4.0) as usize;
    let sliver_w = (ink_h * 0.55).round().max(4.0) as usize;
    let sliver_space_gap = (ink_h * 0.44).round().max(6.0) as usize;
    let pad_x = (ink_h * 0.28).round().clamp(4.0, 12.0) as u32;

    let mut raw_segments: Vec<(usize, usize)> = Vec::new();
    let mut x = 0usize;
    while x < w {
        while x < w && !col_has_ink[x] {
            x += 1;
        }
        if x >= w {
            break;
        }
        let seg_start = x;
        let mut seg_end = x;
        let mut gap = 0usize;
        while x < w {
            if col_has_ink[x] {
                seg_end = x;
                gap = 0;
            } else {
                gap += 1;
                if gap >= min_space_gap {
                    break;
                }
            }
            x += 1;
        }
        raw_segments.push((seg_start, seg_end + 1));
    }

    let mut segments: Vec<(usize, usize)> = Vec::with_capacity(raw_segments.len());
    for (s, e) in raw_segments {
        if let Some(prev) = segments.last_mut() {
            let gap = s.saturating_sub(prev.1);
            let prev_w = prev.1 - prev.0;
            let cur_w = e - s;
            if (prev_w <= sliver_w || cur_w <= sliver_w) && gap < sliver_space_gap {
                prev.1 = e;
                continue;
            }
        }
        segments.push((s, e));
    }

    Some(InkAnalysis {
        segments,
        col_ink_counts,
        bg_color,
        pad_x,
    })
}

fn slice_padded_crop(src: &RgbImage, x0: usize, x1: usize, pad_x: u32, bg: Rgb<u8>) -> RgbImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    let seg_w = x1.saturating_sub(x0).max(1);
    let dst_w = seg_w as u32 + pad_x * 2;
    let mut sub = RgbImage::from_pixel(dst_w, src.height(), bg);
    let src_raw = src.as_raw();
    let sub_raw = sub.as_mut();

    for y in 0..h {
        let src_start = (y * w + x0) * 3;
        let dst_start = (y * (dst_w as usize) + (pad_x as usize)) * 3;
        sub_raw[dst_start..dst_start + seg_w * 3]
            .copy_from_slice(&src_raw[src_start..src_start + seg_w * 3]);
    }
    sub
}

#[must_use]
pub fn split_line_into_word_crops(line_crop: &RgbImage) -> Vec<RgbImage> {
    let Some(info) = analyze_line_word_gaps(line_crop) else {
        return vec![line_crop.clone()];
    };
    if info.segments.len() <= 1 {
        return vec![line_crop.clone()];
    }

    let crops: Vec<RgbImage> = info
        .segments
        .into_iter()
        .filter(|(x0, x1)| x1 > x0)
        .map(|(x0, x1)| slice_padded_crop(line_crop, x0, x1, info.pad_x, info.bg_color))
        .collect();

    if crops.is_empty() {
        vec![line_crop.clone()]
    } else {
        crops
    }
}

/// One horizontal row slice carved from a tall vertically stacked text crop,
/// paired with its `[y0, y1)` pixel bounds inside the source crop.
#[derive(Debug, Clone)]
pub struct VerticalRowSlice {
    pub image: RgbImage,
    pub y0: u32,
    pub y1: u32,
}

/// Split a tall vertical crop (`h > w * 1.6`) into upright horizontal row/character slices
/// using horizontal ink projection (supports both light-mode and dark-mode backgrounds while
/// keeping dots/diacritics attached to their base glyph).
#[must_use]
pub fn split_vertical_crop_into_rows(crop: &RgbImage) -> Vec<VerticalRowSlice> {
    let w = crop.width() as usize;
    let h = crop.height() as usize;
    if w < 6 || h < 20 {
        return Vec::new();
    }

    let raw = crop.as_raw();
    let mut lumas = Vec::with_capacity(w * h);
    for px in raw.chunks_exact(3) {
        let luma = ((77 * u32::from(px[0]) + 150 * u32::from(px[1]) + 29 * u32::from(px[2]))
            >> 8) as u8;
        lumas.push(luma);
    }

    let mut sorted = lumas.clone();
    sorted.sort_unstable();
    let p05 = sorted[(sorted.len() * 5) / 100];
    let p95 = sorted[(sorted.len() * 95) / 100];
    let contrast = p95.saturating_sub(p05);
    if contrast < 30 {
        return Vec::new();
    }

    let mut border_lumas = Vec::with_capacity(66);
    for y in (0..h).step_by((h / 32).max(1)) {
        border_lumas.push(lumas[y * w]);
        border_lumas.push(lumas[y * w + (w - 1)]);
    }
    border_lumas.sort_unstable();
    let border_med = border_lumas.get(border_lumas.len() / 2).copied().unwrap_or(255);
    let dark_bg = border_med.abs_diff(p05) < border_med.abs_diff(p95);

    let delta = ((u16::from(contrast) * 30) / 100).max(20) as u8;
    let ink_thresh = if dark_bg {
        p05.saturating_add(delta)
    } else {
        p95.saturating_sub(delta)
    };
    let is_ink = |luma: u8| if dark_bg { luma > ink_thresh } else { luma < ink_thresh };

    let mut bg_rs = Vec::new();
    let mut bg_gs = Vec::new();
    let mut bg_bs = Vec::new();
    for x in [0, w - 1] {
        for y in (0..h).step_by((h / 64).max(1)) {
            let idx = y * w + x;
            if !is_ink(lumas[idx]) {
                let p = idx * 3;
                bg_rs.push(raw[p]);
                bg_gs.push(raw[p + 1]);
                bg_bs.push(raw[p + 2]);
            }
        }
    }
    bg_rs.sort_unstable();
    bg_gs.sort_unstable();
    bg_bs.sort_unstable();
    let bg_color = Rgb([
        bg_rs.get(bg_rs.len() / 2).copied().unwrap_or(if dark_bg { 20 } else { 255 }),
        bg_gs.get(bg_gs.len() / 2).copied().unwrap_or(if dark_bg { 20 } else { 255 }),
        bg_bs.get(bg_bs.len() / 2).copied().unwrap_or(if dark_bg { 20 } else { 255 }),
    ]);

    let mut row_has_ink = vec![false; h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if is_ink(lumas[row + x]) {
                row_has_ink[y] = true;
                break;
            }
        }
    }

    // Collect contiguous vertical ink bands (bridging 1px internal scanline gaps).
    let mut raw_bands: Vec<(usize, usize)> = Vec::new();
    let mut y = 0usize;
    while y < h {
        while y < h && !row_has_ink[y] {
            y += 1;
        }
        if y >= h {
            break;
        }
        let start = y;
        let mut end = y;
        let mut gap = 0usize;
        while y < h {
            if row_has_ink[y] {
                end = y;
                gap = 0;
            } else {
                gap += 1;
                if gap >= 2 {
                    break;
                }
            }
            y += 1;
        }
        raw_bands.push((start, end + 1));
    }

    if raw_bands.len() < 2 {
        return Vec::new();
    }

    // Merge tiny accent/dot slivers (e.g. dot over `i`/`j`, umlaut over `ä`/`ö`/`ё`/`ї`)
    // into their adjacent base character so diacritics are never sliced into separate rows.
    let mut heights: Vec<usize> = raw_bands.iter().map(|(a, b)| b - a).collect();
    heights.sort_unstable();
    let med_h = heights[heights.len() / 2].max(6);
    let sliver_h = (med_h * 38 / 100).max(4);
    let max_diacritic_gap = (med_h * 45 / 100).max(5);

    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(raw_bands.len());
    let mut idx = 0usize;
    while idx < raw_bands.len() {
        let (s, e) = raw_bands[idx];
        let bh = e - s;
        if bh <= sliver_h && idx + 1 < raw_bands.len() {
            let (ns, ne) = raw_bands[idx + 1];
            if ns.saturating_sub(e) <= max_diacritic_gap && (ne - ns) > sliver_h {
                merged.push((s, ne));
                idx += 2;
                continue;
            }
        }
        if let Some(prev) = merged.last_mut() {
            if bh <= sliver_h && s.saturating_sub(prev.1) <= max_diacritic_gap {
                prev.1 = e;
                idx += 1;
                continue;
            }
        }
        merged.push((s, e));
        idx += 1;
    }

    if merged.len() < 2 || merged.len() > 64 {
        return Vec::new();
    }

    let mut slices = Vec::with_capacity(merged.len());
    for (y0, y1) in merged {
        let seg_h = y1.saturating_sub(y0);
        if seg_h < 3 {
            continue;
        }
        // Trim horizontal background around each row and add generous uniform breathing room
        // so single narrow glyphs (`I`, `1`, `A`) aren't clipped at tensor edges.
        let mut x_min = w;
        let mut x_max = 0usize;
        for row_y in y0..y1 {
            let off = row_y * w;
            for x in 0..w {
                if is_ink(lumas[off + x]) {
                    x_min = x_min.min(x);
                    x_max = x_max.max(x + 1);
                }
            }
        }
        if x_max <= x_min {
            continue;
        }
        let seg_w = x_max - x_min;
        let pad_y = ((seg_h as f32) * 0.22).round().clamp(3.0, 10.0) as usize;
        let pad_x = ((seg_h as f32) * 0.30).round().clamp(5.0, 14.0) as usize;
        let dst_w = (seg_w + pad_x * 2) as u32;
        let dst_h = (seg_h + pad_y * 2) as u32;
        let mut sub = RgbImage::from_pixel(dst_w, dst_h, bg_color);
        let sub_raw = sub.as_mut();
        for dy in 0..seg_h {
            let src_start = ((y0 + dy) * w + x_min) * 3;
            let dst_start = ((dy + pad_y) * (dst_w as usize) + pad_x) * 3;
            sub_raw[dst_start..dst_start + seg_w * 3]
                .copy_from_slice(&raw[src_start..src_start + seg_w * 3]);
        }
        slices.push(VerticalRowSlice {
            image: sub,
            y0: y0 as u32,
            y1: y1 as u32,
        });
    }

    slices
}

/// One horizontal chunk carved from a long text line for fixed-width ONNX recognizers.
#[derive(Debug, Clone)]
pub struct BoundedChunk {
    pub image: RgbImage,
    /// True when this chunk starts after a detected whitespace gap (word boundary),
    /// false when it is the first chunk or a hard mid-token cut inside a continuous word/URL.
    pub preceded_by_space: bool,
}

/// Group consecutive words along a long horizontal line into clean multi-word phrase chunks,
/// each strictly fitting inside `max_chunk_w` pixels when scaled to `rec_height` (`48px`).
/// Prevents positional wrap-around inside `640px`-exported ONNX models (`PP-OCRv6_medium_rec_cyrillic`).
#[must_use]
pub fn split_line_into_bounded_chunks(
    line_crop: &RgbImage,
    rec_height: u32,
    max_chunk_w: u32,
) -> Vec<RgbImage> {
    split_line_into_bounded_chunks_with_meta(line_crop, rec_height, max_chunk_w)
        .into_iter()
        .map(|c| c.image)
        .collect()
}

/// Same as `split_line_into_bounded_chunks`, retaining whether each chunk boundary
/// came from a real whitespace gap vs a hard mid-token split.
#[must_use]
pub fn split_line_into_bounded_chunks_with_meta(
    line_crop: &RgbImage,
    rec_height: u32,
    max_chunk_w: u32,
) -> Vec<BoundedChunk> {
    let w = line_crop.width();
    let h = line_crop.height().max(1);
    let scaled_w = (rec_height as f32 * (w as f32 / h as f32)).ceil() as u32;
    if scaled_w <= max_chunk_w {
        return vec![BoundedChunk {
            image: line_crop.clone(),
            preceded_by_space: false,
        }];
    }

    let scale = rec_height as f32 / h as f32;
    // Reserve space for left/right padding (`2 * pad_x`) so resized chunk never exceeds `max_chunk_w`.
    let max_src_span = ((max_chunk_w as f32 * 0.88) / scale).floor().max(24.0) as usize;

    let Some(info) = analyze_line_word_gaps(line_crop) else {
        return slice_at_low_ink_bounds(
            line_crop,
            max_src_span,
            8,
            estimate_border_color(line_crop),
            None,
        );
    };

    if info.segments.is_empty() {
        return slice_at_low_ink_bounds(
            line_crop,
            max_src_span,
            info.pad_x,
            info.bg_color,
            Some(&info.col_ink_counts),
        );
    }

    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut g_start = info.segments[0].0;
    let mut g_end = info.segments[0].1;

    for &(s, e) in info.segments.iter().skip(1) {
        if e - g_start <= max_src_span {
            g_end = e;
        } else {
            groups.push((g_start, g_end));
            g_start = s;
            g_end = e;
        }
    }
    groups.push((g_start, g_end));

    let hard_src_span = ((max_chunk_w as f32 * 0.94) / scale)
        .floor()
        .max(max_src_span as f32) as usize;
    let mut chunks = Vec::with_capacity(groups.len());
    for (group_idx, (x0, x1)) in groups.into_iter().enumerate() {
        if x1 - x0 <= hard_src_span {
            chunks.push(BoundedChunk {
                image: slice_padded_crop(line_crop, x0, x1, info.pad_x, info.bg_color),
                preceded_by_space: group_idx > 0,
            });
        } else {
            // Single oversized segment with no space gaps: split at lowest-ink columns
            // without introducing synthetic word spaces between its sub-slices.
            let mut pos = x0;
            while pos < x1 {
                let target = (pos + hard_src_span).min(x1);
                let cut = if target >= x1 {
                    x1
                } else {
                    let search_lo = (pos + (hard_src_span * 2) / 3).max(pos + 8);
                    (search_lo..=target)
                        .min_by_key(|&c| info.col_ink_counts.get(c).copied().unwrap_or(0))
                        .unwrap_or(target)
                };
                chunks.push(BoundedChunk {
                    image: slice_padded_crop(line_crop, pos, cut, info.pad_x, info.bg_color),
                    preceded_by_space: group_idx > 0 && pos == x0,
                });
                pos = cut;
            }
        }
    }

    if chunks.is_empty() {
        vec![BoundedChunk {
            image: line_crop.clone(),
            preceded_by_space: false,
        }]
    } else {
        chunks
    }
}

fn slice_at_low_ink_bounds(
    src: &RgbImage,
    max_span: usize,
    pad_x: u32,
    bg: Rgb<u8>,
    ink_counts: Option<&[usize]>,
) -> Vec<BoundedChunk> {
    let w = src.width() as usize;
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < w {
        let target = (pos + max_span).min(w);
        let cut = if target >= w {
            w
        } else if let Some(counts) = ink_counts {
            let search_lo = (pos + (max_span * 2) / 3).max(pos + 8);
            (search_lo..=target)
                .min_by_key(|&c| counts.get(c).copied().unwrap_or(0))
                .unwrap_or(target)
        } else {
            target
        };
        out.push(BoundedChunk {
            image: slice_padded_crop(src, pos, cut, pad_x, bg),
            preceded_by_space: false,
        });
        pos = cut;
    }
    out
}

pub fn build_rec_batch(crops: &[RgbImage], rec_height: u32) -> Result<RecBatchTensor, OcrError> {
    build_rec_batch_bounded(crops, rec_height, 320, MAX_REC_WIDTH)
}

pub fn build_rec_batch_with_min_width(
    crops: &[RgbImage],
    rec_height: u32,
    min_width: u32,
) -> Result<RecBatchTensor, OcrError> {
    build_rec_batch_bounded(crops, rec_height, min_width, MAX_REC_WIDTH)
}

/// Resize a batch of text-line crops to `rec_height` (`48px`), bounded within `[min_width, max_width]`
/// (aligned to 8), and normalize BGR to `[-1.0, 1.0]`.
pub fn build_rec_batch_bounded(
    crops: &[RgbImage],
    rec_height: u32,
    min_width: u32,
    max_width: u32,
) -> Result<RecBatchTensor, OcrError> {
    build_rec_batch_scaled(crops, rec_height, min_width, max_width, 1.0)
}

/// Resize a batch of text-line crops to `rec_height` (`48px`), scaled horizontally by `aspect_scale`,
/// bounded within `[min_width, max_width]` (aligned to 64), and normalized BGR to `[-1.0, 1.0]`.
pub fn build_rec_batch_scaled(
    crops: &[RgbImage],
    rec_height: u32,
    min_width: u32,
    max_width: u32,
    aspect_scale: f32,
) -> Result<RecBatchTensor, OcrError> {
    let refs: Vec<&RgbImage> = crops.iter().collect();
    build_rec_batch_refs(&refs, rec_height, min_width, max_width, aspect_scale)
}

/// Bucket recognition tensor width: 64px steps on CPU, coarse fixed buckets on DirectML
/// so DX12 hits cached shaders across captures.
#[must_use]
pub fn bucket_rec_width(w: u32, cap_w: u32, use_gpu: bool) -> u32 {
    let max_aligned = ((cap_w / 64) * 64).max(64);
    if !use_gpu {
        return (w.div_ceil(64) * 64).min(max_aligned).max(64);
    }
    const GPU_BUCKETS: [u32; 10] = [128, 256, 384, 512, 640, 768, 1024, 1536, 2048, 3072];
    for &b in &GPU_BUCKETS {
        if b >= w {
            return b.min(max_aligned).max(64);
        }
    }
    max_aligned
}

fn bucket_rec_batch_size(actual: usize, _use_gpu: bool) -> usize {
    // Never over-pad recognition batch counts: exact batch sizes avoid wasting RAM/VRAM
    // on empty `[B, T, 18708]` output rows.
    actual
}

/// Zero-clone reference variant of `build_rec_batch_scaled` reusing one SIMD `Resizer`
/// across all crops in the batch.
pub fn build_rec_batch_refs(
    crops: &[&RgbImage],
    rec_height: u32,
    min_width: u32,
    max_width: u32,
    aspect_scale: f32,
) -> Result<RecBatchTensor, OcrError> {
    build_rec_batch_refs_for_device(crops, rec_height, min_width, max_width, aspect_scale, false)
}

/// Device-aware recognition batch builder: single-pass resize-and-pack with multiply-add
/// normalization, plus power-of-2 batch & coarse width bucketing when `use_gpu` is `true`.
pub fn build_rec_batch_refs_for_device(
    crops: &[&RgbImage],
    rec_height: u32,
    min_width: u32,
    max_width: u32,
    aspect_scale: f32,
    use_gpu: bool,
) -> Result<RecBatchTensor, OcrError> {
    if crops.is_empty() {
        return Err(OcrError::Image("cannot build empty recognition batch".into()));
    }

    let cap_w = max_width.max(min_width).max(32);
    let mut valid: Vec<(&RgbImage, u32)> = Vec::with_capacity(crops.len());
    let mut max_w: u32 = min_width.max(32);

    for &crop in crops {
        if crop.width() == 0 || crop.height() == 0 {
            continue;
        }
        let ratio = (crop.width() as f32 / crop.height() as f32) * aspect_scale;
        let target_w = ((rec_height as f32 * ratio).ceil() as u32).clamp(1, cap_w);
        max_w = max_w.max(target_w);
        valid.push((crop, target_w));
    }

    if valid.is_empty() {
        return Err(OcrError::Image("all crops had zero dimensions".into()));
    }

    let batch_w = bucket_rec_width(max_w, cap_w, use_gpu);
    let batch_size = bucket_rec_batch_size(valid.len(), use_gpu);
    let plane = (rec_height as usize) * (batch_w as usize);
    let sample_stride = 3 * plane;
    let mut data = vec![0.0_f32; batch_size * sample_stride];
    let mut resizer = Resizer::new();

    for (b_idx, (crop, target_w)) in valid.into_iter().enumerate() {
        let filter = if target_w > crop.width() || rec_height > crop.height() {
            FilterType::Mitchell
        } else {
            FilterType::Bilinear
        };
        let src_ref = ImageRef::new(crop.width(), crop.height(), crop.as_raw(), PixelType::U8x3)
            .map_err(|e| OcrError::Image(format!("fast_image_resize src: {e}")))?;
        let mut dst = Image::new(target_w, rec_height, PixelType::U8x3);
        let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(filter));
        resizer
            .resize(&src_ref, &mut dst, &options)
            .map_err(|e| OcrError::Image(format!("fast_image_resize resize: {e}")))?;

        let raw = dst.into_vec();
        let src_w = target_w as usize;
        let w = src_w.min(batch_w as usize);
        let h = rec_height as usize;
        let base_sample = b_idx * sample_stride;

        for y in 0..h {
            let dst_row = y * (batch_w as usize);
            let src_row = y * src_w;
            for x in 0..w {
                let s = (src_row + x) * 3;
                let d = dst_row + x;
                data[base_sample + d] = f32::from(raw[s + 2]) * REC_SCALE - 1.0;
                data[base_sample + plane + d] = f32::from(raw[s + 1]) * REC_SCALE - 1.0;
                data[base_sample + 2 * plane + d] = f32::from(raw[s]) * REC_SCALE - 1.0;
            }
        }
    }

    Ok(RecBatchTensor {
        data,
        batch_size,
        height: rec_height,
        width: batch_w,
    })
}

pub fn resize_rgb(
    src: &RgbImage,
    dst_w: u32,
    dst_h: u32,
    filter: FilterType,
) -> Result<RgbImage, OcrError> {
    let mut resizer = Resizer::new();
    resize_rgb_with(&mut resizer, src, dst_w, dst_h, filter)
}

pub fn resize_rgb_with(
    resizer: &mut Resizer,
    src: &RgbImage,
    dst_w: u32,
    dst_h: u32,
    filter: FilterType,
) -> Result<RgbImage, OcrError> {
    let src_ref = ImageRef::new(src.width(), src.height(), src.as_raw(), PixelType::U8x3)
        .map_err(|e| OcrError::Image(format!("fast_image_resize src: {e}")))?;
    let mut dst = Image::new(dst_w, dst_h, PixelType::U8x3);
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(filter));

    resizer
        .resize(&src_ref, &mut dst, &options)
        .map_err(|e| OcrError::Image(format!("fast_image_resize resize: {e}")))?;

    RgbImage::from_raw(dst_w, dst_h, dst.into_vec())
        .ok_or_else(|| OcrError::Image("failed to construct resized RgbImage".into()))
}

fn round_up_32(v: u32) -> u32 {
    v.div_ceil(32) * 32
}

fn round_up_64(v: u32) -> u32 {
    v.div_ceil(64) * 64
}

pub(crate) fn is_dark_background(img: &RgbImage) -> bool {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let total = w * h;
    if total == 0 {
        return false;
    }

    let step = (total / 2048).max(1);
    let raw = img.as_raw();
    let mut lumas = Vec::with_capacity((total / step).min(4096) + 1);

    let mut i = 0;
    while i < total {
        let p = i * 3;
        let luma = (77 * u32::from(raw[p]) + 150 * u32::from(raw[p + 1]) + 29 * u32::from(raw[p + 2]))
            >> 8;
        lumas.push(luma as u8);
        i += step;
    }

    if lumas.is_empty() {
        return false;
    }
    lumas.sort_unstable();
    let median = lumas[lumas.len() / 2];
    let p95 = lumas[(lumas.len() * 95) / 100];
    median < 96 && p95 > 120
}

fn invert_rgb(img: &RgbImage) -> RgbImage {
    let inverted: Vec<u8> = img.as_raw().iter().map(|&v| 255 - v).collect();
    RgbImage::from_raw(img.width(), img.height(), inverted).unwrap_or_else(|| img.clone())
}

fn estimate_border_color(img: &RgbImage) -> Rgb<u8> {
    let w = img.width();
    let h = img.height();
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();

    let step_x = (w / 64).max(1);
    let step_y = (h / 64).max(1);

    for x in (0..w).step_by(step_x as usize) {
        for y in [0, h - 1] {
            let p = img.get_pixel(x, y);
            rs.push(p[0]);
            gs.push(p[1]);
            bs.push(p[2]);
        }
    }
    for y in (0..h).step_by(step_y as usize) {
        for x in [0, w - 1] {
            let p = img.get_pixel(x, y);
            rs.push(p[0]);
            gs.push(p[1]);
            bs.push(p[2]);
        }
    }

    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    Rgb([
        rs.get(mid).copied().unwrap_or(255),
        gs.get(mid).copied().unwrap_or(255),
        bs.get(mid).copied().unwrap_or(255),
    ])
}

fn pad_rgb(src: &RgbImage, pad: u32, color: Rgb<u8>) -> RgbImage {
    let new_w = src.width() + pad * 2;
    let new_h = src.height() + pad * 2;
    let mut dst = RgbImage::from_pixel(new_w, new_h, color);
    let src_w = src.width() as usize;
    let dst_w = new_w as usize;
    let src_raw = src.as_raw();
    let dst_raw = dst.as_mut();

    for y in 0..src.height() as usize {
        let src_start = y * src_w * 3;
        let dst_start = ((y + pad as usize) * dst_w + pad as usize) * 3;
        dst_raw[dst_start..dst_start + src_w * 3]
            .copy_from_slice(&src_raw[src_start..src_start + src_w * 3]);
    }
    dst
}

fn sample_bilinear(raw: &[u8], w: usize, h: usize, x: f32, y: f32) -> Rgb<u8> {
    let x0 = (x.floor() as usize).min(w - 1);
    let y0 = (y.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);

    let dx = x - x0 as f32;
    let dy = y - y0 as f32;

    let i00 = (y0 * w + x0) * 3;
    let i10 = (y0 * w + x1) * 3;
    let i01 = (y1 * w + x0) * 3;
    let i11 = (y1 * w + x1) * 3;

    let mut out = [0u8; 3];
    for c in 0..3 {
        let top = f32::from(raw[i00 + c]) * (1.0 - dx) + f32::from(raw[i10 + c]) * dx;
        let bot = f32::from(raw[i01 + c]) * (1.0 - dx) + f32::from(raw[i11 + c]) * dx;
        out[c] = (top * (1.0 - dy) + bot * dy).round().clamp(0.0, 255.0) as u8;
    }
    Rgb(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn splits_long_sentence_into_bounded_640px_phrase_chunks() {
        // 500x24 line -> at rec_height=48, scaled width is 1000px (> 640px) -> splits at word gaps!
        let mut img = RgbImage::from_pixel(500, 24, Rgb([250, 250, 250]));
        for &(x0, x1) in &[
            (10u32, 80u32),
            (92, 170),
            (182, 260),
            (272, 360),
            (372, 480),
        ] {
            for y in 4..20 {
                for x in x0..x1 {
                    img.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
        }

        let chunks = split_line_into_bounded_chunks(&img, 48, 640);
        assert!(chunks.len() >= 2);
        let batch = build_rec_batch_bounded(&chunks, 48, 640, 640).unwrap();
        assert_eq!(batch.width, 640);
    }

    #[test]
    fn splits_dark_mode_long_sentence_into_bounded_chunks() {
        let mut img = RgbImage::from_pixel(500, 24, Rgb([24, 24, 24]));
        for &(x0, x1) in &[
            (10u32, 80u32),
            (92, 170),
            (182, 260),
            (272, 360),
            (372, 480),
        ] {
            for y in 4..20 {
                for x in x0..x1 {
                    img.put_pixel(x, y, Rgb([235, 235, 235]));
                }
            }
        }

        let info = analyze_line_word_gaps(&img).expect("dark-mode gap analysis should succeed");
        assert_eq!(info.segments.len(), 5);
        let chunks = split_line_into_bounded_chunks(&img, 48, 640);
        assert!(chunks.len() >= 2);
    }

    #[test]
    fn marks_word_gap_vs_hard_mid_token_chunk_boundaries() {
        let mut continuous = RgbImage::from_pixel(500, 24, Rgb([250, 250, 250]));
        for y in 4..20 {
            for x in 10..490 {
                continuous.put_pixel(x, y, Rgb([20, 20, 20]));
            }
        }
        let hard_chunks = split_line_into_bounded_chunks_with_meta(&continuous, 48, 340);
        assert!(hard_chunks.len() >= 2);
        assert!(hard_chunks.iter().all(|c| !c.preceded_by_space));

        let mut spaced = RgbImage::from_pixel(500, 24, Rgb([250, 250, 250]));
        for &(x0, x1) in &[(10u32, 120u32), (140, 260), (280, 480)] {
            for y in 4..20 {
                for x in x0..x1 {
                    spaced.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
        }
        let word_chunks = split_line_into_bounded_chunks_with_meta(&spaced, 48, 340);
        assert!(word_chunks.len() >= 2);
        assert!(!word_chunks[0].preceded_by_space);
        assert!(word_chunks[1].preceded_by_space);
    }

    #[test]
    fn splits_stacked_vertical_characters_and_keeps_diacritic_attached() {
        // 32x130 dark-mode vertical strip with 3 stacked glyphs where the middle glyph has a dot/diacritic above it.
        let mut img = RgbImage::from_pixel(32, 130, Rgb([20, 20, 20]));
        let draw_box = |im: &mut RgbImage, y0: u32, y1: u32| {
            for y in y0..y1 {
                for x in 8..24 {
                    im.put_pixel(x, y, Rgb([240, 240, 240]));
                }
            }
        };
        draw_box(&mut img, 8, 28); // Glyph 1 (20px)
        draw_box(&mut img, 42, 45); // Diacritic/dot (3px, 3px gap above Glyph 2)
        draw_box(&mut img, 48, 68); // Glyph 2 (20px)
        draw_box(&mut img, 86, 106); // Glyph 3 (20px)

        let slices = split_vertical_crop_into_rows(&img);
        assert_eq!(slices.len(), 3);
        assert_eq!(slices[0].y0, 8);
        assert_eq!(slices[1].y0, 42);
        assert_eq!(slices[1].y1, 68);
        assert_eq!(slices[2].y0, 86);
    }
}