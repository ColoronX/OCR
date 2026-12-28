//! Pure-Rust DBNet probability-map post-processing:
//! connected components -> convex hull -> rotating-calipers min-area rect -> DBNet unclipping.

use std::collections::VecDeque;

use crate::preprocess::{DetTensor, PreparedImage};
use crate::{OcrConfig, Point, Quad, Rect};

const MIN_COMPONENT_PIXELS: usize = 3;
const MIN_BOX_SIDE_PX: f32 = 3.0;
const MAX_CANDIDATES: usize = 3000;

/// One text box extracted from a DBNet probability map.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectedBox {
    /// Oriented quad in `PreparedImage` pixel space (used for cropping before recognition).
    pub prep_quad: Quad,
    /// Oriented quad mapped back to original unpadded/unscaled image pixels.
    pub orig_quad: Quad,
    /// Mean DBNet pixel probability over the detected text kernel.
    pub score: f32,
    /// Centre line of a curved or tilted text line; when set, the crop follows it.
    pub spine: Option<Spine>,
}

/// Centre line in `PreparedImage` pixel space plus half of the crop height.
#[derive(Debug, Clone, PartialEq)]
pub struct Spine {
    pub points: Vec<Point>,
    pub half_height: f32,
}

/// Extract text quadrilaterals from an unpadded DBNet `[1, 1, map_h, map_w]` probability map.
#[must_use]
pub fn extract_boxes(
    prob_map: &[f32],
    map_w: u32,
    map_h: u32,
    prep: &PreparedImage,
    config: &OcrConfig,
) -> Vec<DetectedBox> {
    extract_boxes_inner(
        prob_map,
        map_w,
        map_h,
        map_w as f32,
        map_h as f32,
        prep,
        config.det_thresh,
        config.det_box_thresh,
        config.det_unclip_ratio,
    )
}

/// Extract text quadrilaterals from a padded DBNet probability map using `det` active bounds.
#[must_use]
pub fn extract_boxes_from_det(
    prob_map: &[f32],
    map_w: u32,
    map_h: u32,
    det: &DetTensor,
    prep: &PreparedImage,
    config: &OcrConfig,
) -> Vec<DetectedBox> {
    extract_boxes_from_det_with_thresholds(
        prob_map,
        map_w,
        map_h,
        det,
        prep,
        config.det_thresh,
        config.det_box_thresh,
        config.det_unclip_ratio,
    )
}

/// Extract text quadrilaterals from a padded DBNet probability map with explicit thresholds
/// (used for zero-cost relaxed rescue re-scans on the already-computed probability map).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn extract_boxes_from_det_with_thresholds(
    prob_map: &[f32],
    map_w: u32,
    map_h: u32,
    det: &DetTensor,
    prep: &PreparedImage,
    det_thresh: f32,
    det_box_thresh: f32,
    det_unclip_ratio: f32,
) -> Vec<DetectedBox> {
    let active_map_w = (det.resized_w as f32) * (map_w as f32) / det.width.max(1) as f32;
    let active_map_h = (det.resized_h as f32) * (map_h as f32) / det.height.max(1) as f32;
    extract_boxes_inner(
        prob_map,
        map_w,
        map_h,
        active_map_w,
        active_map_h,
        prep,
        det_thresh,
        det_box_thresh,
        det_unclip_ratio,
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_boxes_inner(
    prob_map: &[f32],
    map_w: u32,
    map_h: u32,
    active_map_w: f32,
    active_map_h: f32,
    prep: &PreparedImage,
    det_thresh: f32,
    det_box_thresh: f32,
    det_unclip_ratio: f32,
) -> Vec<DetectedBox> {
    let w = map_w as usize;
    let h = map_h as usize;
    if w == 0 || h == 0 || prob_map.len() < w * h {
        return Vec::new();
    }

    let valid_w = (active_map_w.ceil() as usize).clamp(1, w);
    let valid_h = (active_map_h.ceil() as usize).clamp(1, h);
    let prep_w = prep.rgb.width() as f32;
    let prep_h = prep.rgb.height() as f32;
    let inv_scale_x = prep_w / active_map_w.max(1.0);
    let inv_scale_y = prep_h / active_map_h.max(1.0);

    let mut visited = vec![0u8; valid_w * valid_h];
    let mut queue = VecDeque::new();
    let mut boundary = Vec::new();
    let mut boxes = Vec::new();

    for y in 0..valid_h {
        let row_off = y * w;
        let vis_row = y * valid_w;
        for x in 0..valid_w {
            let start = row_off + x;
            if !(prob_map[start] > det_thresh) {
                continue;
            }
            let vstart = vis_row + x;
            if visited[vstart] != 0 {
                continue;
            }

            visited[vstart] = 1;
            queue.clear();
            boundary.clear();
            queue.push_back((x, y));

            let mut pixels: Vec<(f32, f32)> = Vec::new();
            let mut pixel_count: usize = 0;
            let mut prob_sum: f32 = 0.0;
            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;

            while let Some((cx, cy)) = queue.pop_front() {
                let idx = cy * w + cx;
                pixel_count += 1;
                pixels.push((cx as f32 + 0.5, cy as f32 + 0.5));
                prob_sum += prob_map[idx];
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                let mut is_boundary = cx == 0 || cy == 0 || cx + 1 == valid_w || cy + 1 == valid_h;

                // 4-connected neighborhood inside the unpadded active region.
                let neighbors = [
                    (cx.wrapping_sub(1), cy, cx > 0),
                    (cx + 1, cy, cx + 1 < valid_w),
                    (cx, cy.wrapping_sub(1), cy > 0),
                    (cx, cy + 1, cy + 1 < valid_h),
                ];

                for (nx, ny, in_bounds) in neighbors {
                    if !in_bounds {
                        continue;
                    }
                    let nidx = ny * w + nx;
                    if prob_map[nidx] > det_thresh {
                        let nvidx = ny * valid_w + nx;
                        if visited[nvidx] == 0 {
                            visited[nvidx] = 1;
                            queue.push_back((nx, ny));
                        }
                    } else {
                        is_boundary = true;
                    }
                }

                if is_boundary {
                    boundary.push(Point {
                        x: cx as f32 + 0.5,
                        y: cy as f32 + 0.5,
                    });
                }
            }

            if pixel_count < MIN_COMPONENT_PIXELS {
                continue;
            }

            let score = prob_sum / pixel_count as f32;
            if !(score >= det_box_thresh) {
                continue;
            }

            // Fast AABB bypass for horizontal desktop text (skips convex hull & rotating calipers).
            let aabb_w = (max_x - min_x + 1) as f32;
            let aabb_h = (max_y - min_y + 1) as f32;
            let fill_ratio = pixel_count as f32 / (aabb_w * aabb_h).max(1.0);
            let raw_box = if fill_ratio >= 0.68 {
                OrientedBox {
                    center: Point {
                        x: min_x as f32 + aabb_w * 0.5,
                        y: min_y as f32 + aabb_h * 0.5,
                    },
                    axis_u: Point { x: 1.0, y: 0.0 },
                    axis_v: Point { x: 0.0, y: 1.0 },
                    width: aabb_w,
                    height: aabb_h,
                }
            } else {
                fit_min_area_box(&boundary, min_x, max_x, min_y, max_y)
            };
            // DBNet outputs a shrunken text kernel (~0.4x of line height), so crisp 9-13px UI
            // fonts often have 1-2px tall kernels; only enforce `MIN_BOX_SIDE_PX` after unclipping.
            if raw_box.width < 1.0 || raw_box.height < 1.0 {
                continue;
            }

            // A rectangle around a curved or tapered line is much thicker than the ink band
            // itself; size the unclip margin from the mean thickness (area / length).
            let long_side = raw_box.width.max(raw_box.height);
            let short_side = raw_box.width.min(raw_box.height);
            let thickness = (pixel_count as f32 / long_side).min(short_side);
            let expanded = if fill_ratio < 0.68 && long_side > short_side * 4.0 {
                let d = long_side * thickness * det_unclip_ratio / (2.0 * (long_side + thickness));
                let mut grown = raw_box;
                grown.width += 2.0 * d;
                grown.height += 2.0 * d;
                unclip_oriented_box(&grown, 0.0)
            } else {
                unclip_oriented_box(&raw_box, det_unclip_ratio)
            };
            let ordered = order_quad_clockwise(expanded);

            let mut corners = ordered.corners.map(|p| Point {
                x: (p.x * inv_scale_x).clamp(0.0, prep_w),
                y: (p.y * inv_scale_y).clamp(0.0, prep_h),
            });
            // Add 2px horizontal breathing margin on left/right edges so start/end letters
            // (e.g., `N` in `Nästa` or trailing quotes) are never clipped by tight DBNet kernels.
            // Vertical margins are applied after sorting/merging so tightly stacked lines never
            // bleed into the ink of adjacent rows above or below.
            const HORIZ_MARGIN_PX: f32 = 2.0;
            corners[0].x = (corners[0].x - HORIZ_MARGIN_PX).clamp(0.0, prep_w);
            corners[3].x = (corners[3].x - HORIZ_MARGIN_PX).clamp(0.0, prep_w);
            corners[1].x = (corners[1].x + HORIZ_MARGIN_PX).clamp(0.0, prep_w);
            corners[2].x = (corners[2].x + HORIZ_MARGIN_PX).clamp(0.0, prep_w);
            let prep_quad = Quad { corners };

            if prep_quad.width() < MIN_BOX_SIDE_PX || prep_quad.height() < MIN_BOX_SIDE_PX {
                continue;
            }

            let spine = fit_spine(&pixels, aabb_w, fill_ratio, det_unclip_ratio).map(|mut s| {
                for p in &mut s.points {
                    p.x = (p.x * inv_scale_x).clamp(0.0, prep_w);
                    p.y = (p.y * inv_scale_y).clamp(0.0, prep_h);
                }
                s.half_height *= inv_scale_y;
                s
            });

            let orig_quad = prep.map_quad_to_original(prep_quad);
            boxes.push(DetectedBox {
                prep_quad,
                orig_quad,
                score,
                spine,
            });

            if boxes.len() >= MAX_CANDIDATES {
                break;
            }
        }
        if boxes.len() >= MAX_CANDIDATES {
            break;
        }
    }

    sort_reading_order(&mut boxes);
    merge_overlapping_same_line_boxes(&mut boxes, prep);
    apply_neighbor_clamped_vertical_margins(&mut boxes, prep);
    boxes
}

/// Apply vertical diacritic/descender breathing room (`+10%` top, `+8%` bottom) while clamping
/// excess padding against strictly above/below stacked neighbors — keeping a `2.0px`/`1.5px`
/// floor so Swedish/Cyrillic diacritics (`å`, `ä`, `ö`, `й`, `ё`, `ї`) are never clipped.
fn apply_neighbor_clamped_vertical_margins(boxes: &mut [DetectedBox], prep: &PreparedImage) {
    if boxes.is_empty() {
        return;
    }
    let prep_h = prep.rgb.height() as f32;
    let rects: Vec<Rect> = boxes.iter().map(|b| b.prep_quad.bounding_rect()).collect();

    for i in 0..boxes.len() {
        let ri = rects[i];
        let mut top_margin = (ri.height * 0.10).clamp(2.0, 8.0);
        let mut bot_margin = (ri.height * 0.08).clamp(1.5, 6.0);

        for (j, &rj) in rects.iter().enumerate() {
            if i == j {
                continue;
            }
            let x_ov = (ri.right().min(rj.right()) - ri.x.max(rj.x)).max(0.0);
            let min_w = ri.width.min(rj.width).max(1.0);
            if x_ov < min_w * 0.25 {
                continue;
            }
            // Only clamp against genuine above/below rows (never same-line boxes),
            // and never shrink below the minimum diacritic/descender safety floor.
            if rj.bottom() <= ri.y + 4.0 {
                let gap = (ri.y - rj.bottom()).max(0.0);
                top_margin = top_margin.min((gap * 0.45).max(2.0));
            } else if rj.y >= ri.bottom() - 4.0 {
                let gap = (rj.y - ri.bottom()).max(0.0);
                bot_margin = bot_margin.min((gap * 0.45).max(1.5));
            }
        }

        let mut c = boxes[i].prep_quad.corners;
        c[0].y = (c[0].y - top_margin).clamp(0.0, prep_h);
        c[1].y = (c[1].y - top_margin).clamp(0.0, prep_h);
        c[2].y = (c[2].y + bot_margin).clamp(0.0, prep_h);
        c[3].y = (c[3].y + bot_margin).clamp(0.0, prep_h);
        let updated = Quad { corners: c };
        boxes[i].prep_quad = updated;
        boxes[i].orig_quad = prep.map_quad_to_original(updated);
    }
}

#[derive(Debug, Clone, Copy)]
struct OrientedBox {
    center: Point,
    /// Unit vector along the box's first axis.
    axis_u: Point,
    /// Unit vector perpendicular to `axis_u`.
    axis_v: Point,
    width: f32,
    height: f32,
}

/// Least-squares parabola `y = a + b*x + c*x^2` through the pixels of a long text kernel.
/// Returns `None` for straight horizontal lines, short blobs and vertical text.
fn fit_spine(pixels: &[(f32, f32)], width: f32, fill_ratio: f32, unclip_ratio: f32) -> Option<Spine> {
    let n = pixels.len() as f64;
    let thickness = pixels.len() as f32 / width.max(1.0);
    if fill_ratio >= 0.68 || width < thickness * 8.0 {
        return None;
    }
    let mx = pixels.iter().map(|p| f64::from(p.0)).sum::<f64>() / n;
    let half_w = f64::from(width) * 0.5;
    // Normalised abscissa keeps the 3x3 normal equations well conditioned.
    let mut m = [[0.0_f64; 4]; 3];
    for &(x, y) in pixels {
        let u = (f64::from(x) - mx) / half_w;
        let row = [1.0, u, u * u];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += row[i] * row[j];
            }
            m[i][3] += row[i] * f64::from(y);
        }
    }
    for i in 0..3 {
        if m[i][i].abs() < 1e-9 {
            return None;
        }
        for k in 0..3 {
            if k != i {
                let f = m[k][i] / m[i][i];
                for j in i..4 {
                    m[k][j] -= f * m[i][j];
                }
            }
        }
    }
    let [a, b, c] = [m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]];

    let margin = thickness * unclip_ratio * 0.5 + 2.0;
    let min_x = pixels.iter().map(|p| p.0).fold(f32::INFINITY, f32::min) - margin;
    let max_x = pixels.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max) + margin;
    let steps = ((max_x - min_x) / 8.0).ceil().max(8.0) as usize;
    let points = (0..=steps)
        .map(|i| {
            let x = min_x + (max_x - min_x) * i as f32 / steps as f32;
            let u = (f64::from(x) - mx) / half_w;
            Point { x, y: (a + b * u + c * u * u) as f32 }
        })
        .collect();
    Some(Spine {
        points,
        // 10% extra keeps diacritics (å, ä, ö, й, ї).
        half_height: thickness * (1.0 + unclip_ratio) * 0.55,
    })
}

fn fit_min_area_box(
    boundary: &[Point],
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
) -> OrientedBox {
    let aabb_fallback = || {
        let w = (max_x - min_x + 1) as f32;
        let h = (max_y - min_y + 1) as f32;
        OrientedBox {
            center: Point {
                x: min_x as f32 + w * 0.5,
                y: min_y as f32 + h * 0.5,
            },
            axis_u: Point { x: 1.0, y: 0.0 },
            axis_v: Point { x: 0.0, y: 1.0 },
            width: w,
            height: h,
        }
    };

    let hull = convex_hull(boundary);
    if hull.len() < 3 {
        return aabb_fallback();
    }

    let mut best: Option<(f32, OrientedBox)> = None;
    let n = hull.len();

    for i in 0..n {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % n];
        let ex = p1.x - p0.x;
        let ey = p1.y - p0.y;
        let len = ex.hypot(ey);
        if len <= 1e-5 {
            continue;
        }

        let ux = ex / len;
        let uy = ey / len;
        let vx = -uy;
        let vy = ux;

        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;

        for &p in &hull {
            let pu = p.x * ux + p.y * uy;
            let pv = p.x * vx + p.y * vy;
            min_u = min_u.min(pu);
            max_u = max_u.max(pu);
            min_v = min_v.min(pv);
            max_v = max_v.max(pv);
        }

        let w = (max_u - min_u) + 1.0;
        let h = (max_v - min_v) + 1.0;
        let area = w * h;

        let is_better = match best {
            None => true,
            Some((best_area, _)) => area < best_area,
        };
        if is_better {
            let cu = (min_u + max_u) * 0.5;
            let cv = (min_v + max_v) * 0.5;
            best = Some((
                area,
                OrientedBox {
                    center: Point {
                        x: cu * ux + cv * vx,
                        y: cu * uy + cv * vy,
                    },
                    axis_u: Point { x: ux, y: uy },
                    axis_v: Point { x: vx, y: vy },
                    width: w,
                    height: h,
                },
            ));
        }
    }

    best.map_or_else(aabb_fallback, |(_, b)| b)
}

/// Andrew's monotone chain 2D convex hull.
fn convex_hull(points: &[Point]) -> Vec<Point> {
    if points.len() <= 2 {
        return points.to_vec();
    }

    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));

    let mut lower: Vec<Point> = Vec::new();
    for p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], *p) <= 0.0 {
            lower.pop();
        }
        lower.push(*p);
    }

    let mut upper: Vec<Point> = Vec::new();
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], *p) <= 0.0 {
            upper.pop();
        }
        upper.push(*p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn cross(o: Point, a: Point, b: Point) -> f32 {
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

/// Expand the shrunken DBNet kernel outward by `distance = area * unclip_ratio / perimeter`.
fn unclip_oriented_box(b: &OrientedBox, unclip_ratio: f32) -> [Point; 4] {
    let area = b.width * b.height;
    let perimeter = 2.0 * (b.width + b.height);
    let dist = if perimeter > 1e-5 {
        (area * unclip_ratio) / perimeter
    } else {
        0.0
    };

    let hw = b.width * 0.5 + dist;
    let hh = b.height * 0.5 + dist;

    let offset = |su: f32, sv: f32| Point {
        x: b.center.x + b.axis_u.x * (su * hw) + b.axis_v.x * (sv * hh),
        y: b.center.y + b.axis_u.y * (su * hw) + b.axis_v.y * (sv * hh),
    };

    [
        offset(-1.0, -1.0),
        offset(1.0, -1.0),
        offset(1.0, 1.0),
        offset(-1.0, 1.0),
    ]
}

/// Order 4 rectangle corners clockwise as `[top-left, top-right, bottom-right, bottom-left]`.
fn order_quad_clockwise(mut pts: [Point; 4]) -> Quad {
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));

    let (tl, bl) = if pts[0].y <= pts[1].y {
        (pts[0], pts[1])
    } else {
        (pts[1], pts[0])
    };
    let (tr, br) = if pts[2].y <= pts[3].y {
        (pts[2], pts[3])
    } else {
        (pts[3], pts[2])
    };

    Quad {
        corners: [tl, tr, br, bl],
    }
}

/// Strict, transitive top-to-bottom, left-to-right ordering before `ocr-parser` layout analysis.
fn sort_reading_order(boxes: &mut Vec<DetectedBox>) {
    if boxes.len() <= 1 {
        return;
    }

    let mut indexed: Vec<(usize, Rect)> = boxes
        .iter()
        .enumerate()
        .map(|(i, b)| (i, b.orig_quad.bounding_rect()))
        .collect();
    indexed.sort_by(|(_, a), (_, b)| {
        a.center_y()
            .total_cmp(&b.center_y())
            .then_with(|| a.x.total_cmp(&b.x))
    });

    let mut rows: Vec<(f32, f32, Vec<(usize, f32)>)> = Vec::new();
    for (idx, r) in indexed {
        let mut placed = false;
        for row in &mut rows {
            let row_rect = Rect {
                x: 0.0,
                y: row.0,
                width: 1.0,
                height: (row.1 - row.0).max(1.0),
            };
            if r.y_overlap_ratio(&row_rect) >= 0.45 {
                row.0 = row.0.min(r.y);
                row.1 = row.1.max(r.bottom());
                row.2.push((idx, r.x));
                placed = true;
                break;
            }
        }
        if !placed {
            rows.push((r.y, r.bottom(), vec![(idx, r.x)]));
        }
    }

    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut ordered_indices = Vec::with_capacity(boxes.len());
    for (_, _, mut items) in rows {
        items.sort_by(|a, b| a.1.total_cmp(&b.1));
        ordered_indices.extend(items.into_iter().map(|(idx, _)| idx));
    }

    let mut slots: Vec<Option<DetectedBox>> = boxes.drain(..).map(Some).collect();
    for idx in ordered_indices {
        if let Some(b) = slots[idx].take() {
            boxes.push(b);
        }
    }
}

/// Merge boxes on the same visual line that horizontally overlap or touch (`dx <= 2px` in original pixels),
/// preventing duplicate edge characters (e.g., `"and s"` + `"so SO"` -> `"and s so SO"`).
/// Assumes `boxes` is already sorted in reading order; scans backwards only within the active row.
/// True when the centre of the shorter box lies within half a text height of the
/// midline of the longer box, measured perpendicular to that (possibly tilted) midline.
fn on_same_baseline(a: &Quad, b: &Quad) -> bool {
    let (long, short) = if a.width() >= b.width() { (a, b) } else { (b, a) };
    let [tl, tr, br, bl] = long.corners;
    let (dx, dy) = ((tr.x - tl.x) + (br.x - bl.x), (tr.y - tl.y) + (br.y - bl.y));
    let len = dx.hypot(dy).max(1e-3);
    let cx = long.corners.iter().map(|p| p.x).sum::<f32>() * 0.25;
    let cy = long.corners.iter().map(|p| p.y).sum::<f32>() * 0.25;
    let sx = short.corners.iter().map(|p| p.x).sum::<f32>() * 0.25;
    let sy = short.corners.iter().map(|p| p.y).sum::<f32>() * 0.25;
    let distance = ((sx - cx) * dy - (sy - cy) * dx).abs() / len;
    distance <= 0.5 * a.height().min(b.height())
}

fn merge_overlapping_same_line_boxes(boxes: &mut Vec<DetectedBox>, prep: &PreparedImage) {
    if boxes.len() < 2 {
        return;
    }
    let mut merged: Vec<DetectedBox> = Vec::with_capacity(boxes.len());
    for mut cand in boxes.drain(..) {
        let mut merged_any = true;
        while merged_any {
            merged_any = false;
            let rb = cand.orig_quad.bounding_rect();
            for idx in (0..merged.len()).rev() {
                let ra = merged[idx].orig_quad.bounding_rect();
                if ra.bottom() + rb.height < rb.y {
                    break;
                }
                let min_h = ra.height.min(rb.height);
                let max_h = ra.height.max(rb.height).max(1.0);
                let same_line = ra.y_overlap_ratio(&rb) >= 0.55 && (min_h / max_h) >= 0.55;
                let horiz_overlap = rb.x <= ra.right() + 2.0 && ra.x <= rb.right() + 2.0;

                if same_line
                    && horiz_overlap
                    && on_same_baseline(&merged[idx].orig_quad, &cand.orig_quad)
                {
                    let prev = merged.remove(idx);
                    let pa = prev.prep_quad.bounding_rect();
                    let pb = cand.prep_quad.bounding_rect();
                    let x0 = pa.x.min(pb.x);
                    let y0 = pa.y.min(pb.y);
                    let x1 = pa.right().max(pb.right());
                    let y1 = pa.bottom().max(pb.bottom());
                    let prep_quad = Quad::from_rect(Rect {
                        x: x0,
                        y: y0,
                        width: x1 - x0,
                        height: y1 - y0,
                    });
                    cand = DetectedBox {
                        prep_quad,
                        orig_quad: prep.map_quad_to_original(prep_quad),
                        score: prev.score.max(cand.score),
                        spine: None,
                    };
                    merged_any = true;
                    break;
                }
            }
        }
        merged.push(cand);
    }
    *boxes = merged;
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use image::{Rgb, RgbImage};

    use super::*;
    use crate::preprocess::prepare_image;

    #[test]
    fn extracts_and_unclips_synthetic_text_band() {
        let cfg = OcrConfig {
            crop_padding_px: 0,
            upscale_small_crops: false,
            normalize_dark_mode: false,
            ..Default::default()
        };

        let src = RgbImage::from_pixel(200, 100, Rgb([255, 255, 255]));
        let prep = prepare_image(&src, &cfg).unwrap();

        let (w, h) = (200usize, 100usize);
        let mut prob = vec![0.0_f32; w * h];
        // Synthetic DBNet kernel: x in [40..140), y in [44..56) -> 100x12 px.
        for y in 44..56 {
            for x in 40..140 {
                prob[y * w + x] = 0.92;
            }
        }

        let boxes = extract_boxes(&prob, w as u32, h as u32, &prep, &cfg);
        assert_eq!(boxes.len(), 1);
        let rect = boxes[0].orig_quad.bounding_rect();
        // Unclipped box should expand beyond the 100x12 kernel.
        assert!(rect.width > 110.0);
        assert!(rect.height > 20.0);
        assert!((boxes[0].score - 0.92).abs() < 1e-4);
    }

    #[test]
    fn filters_low_confidence_and_tiny_noise() {
        let cfg = OcrConfig {
            crop_padding_px: 0,
            upscale_small_crops: false,
            normalize_dark_mode: false,
            ..Default::default()
        };

        let src = RgbImage::from_pixel(128, 128, Rgb([255, 255, 255]));
        let prep = prepare_image(&src, &cfg).unwrap();

        let mut prob = vec![0.0_f32; 128 * 128];
        // Tiny 2x2 dot (high prob, below MIN_COMPONENT_PIXELS).
        for y in 10..12 {
            for x in 10..12 {
                prob[y * 128 + x] = 0.95;
            }
        }
        // Large low-confidence smudge (below det_box_thresh = 0.45).
        for y in 40..60 {
            for x in 40..90 {
                prob[y * 128 + x] = 0.35;
            }
        }

        let boxes = extract_boxes(&prob, 128, 128, &prep, &cfg);
        assert!(boxes.is_empty());
    }

    #[test]
    fn merges_overlapping_same_line_boxes_without_merging_columns() {
        let cfg = OcrConfig {
            crop_padding_px: 0,
            upscale_small_crops: false,
            normalize_dark_mode: false,
            ..Default::default()
        };
        let src = RgbImage::from_pixel(300, 40, Rgb([255, 255, 255]));
        let prep = prepare_image(&src, &cfg).unwrap();

        let mk_box = |x: f32, y: f32, w: f32, h: f32| {
            let q = Quad::from_rect(Rect { x, y, width: w, height: h });
            DetectedBox {
                prep_quad: q,
                orig_quad: q,
                score: 0.9,
                spine: None,
            }
        };

        let mut boxes = vec![
            mk_box(0.0, 0.0, 79.0, 25.0),
            mk_box(65.0, 2.0, 91.0, 22.0),  // overlaps first box on x=65..79 -> merge
            mk_box(210.0, 1.0, 70.0, 24.0), // separate column -> keep separate
        ];
        merge_overlapping_same_line_boxes(&mut boxes, &prep);
        assert_eq!(boxes.len(), 2);
        let r0 = boxes[0].orig_quad.bounding_rect();
        assert!((r0.x - 0.0).abs() < 1e-3);
        assert!((r0.width - 156.0).abs() < 1e-3);
    }

    #[test]
    fn preserves_crisp_small_ui_text_with_two_pixel_shrunken_dbnet_kernel() {
        let cfg = OcrConfig {
            crop_padding_px: 0,
            upscale_small_crops: false,
            normalize_dark_mode: false,
            ..Default::default()
        };
        let src = RgbImage::from_pixel(200, 60, Rgb([255, 255, 255]));
        let prep = prepare_image(&src, &cfg).unwrap();

        let (w, h) = (200usize, 60usize);
        let mut prob = vec![0.0_f32; w * h];
        // Crisp 10-11px UI font produces a 2px-tall shrunken DBNet kernel (x=20..120, y=28..30).
        for y in 28..30 {
            for x in 20..120 {
                prob[y * w + x] = 0.88;
            }
        }

        let boxes = extract_boxes(&prob, w as u32, h as u32, &prep, &cfg);
        assert_eq!(boxes.len(), 1);
        let rect = boxes[0].orig_quad.bounding_rect();
        assert!(rect.width >= 100.0);
        assert!(rect.height >= 8.0);
    }

    #[test]
    fn clamps_vertical_margins_between_tightly_stacked_lines() {
        let cfg = OcrConfig {
            crop_padding_px: 0,
            upscale_small_crops: false,
            normalize_dark_mode: false,
            ..Default::default()
        };
        let src = RgbImage::from_pixel(200, 80, Rgb([255, 255, 255]));
        let prep = prepare_image(&src, &cfg).unwrap();

        let mk = |y: f32, h: f32| {
            let q = Quad::from_rect(Rect {
                x: 20.0,
                y,
                width: 120.0,
                height: h,
            });
            DetectedBox {
                prep_quad: q,
                orig_quad: q,
                score: 0.9,
                spine: None,
            }
        };
        // Two tall boxes stacked 8px apart (y=10..50 and y=58..98 -> desired 4px/3.2px, clamped to 3.6px).
        let src_tall = RgbImage::from_pixel(200, 120, Rgb([255, 255, 255]));
        let prep_tall = prepare_image(&src_tall, &cfg).unwrap();
        let mut boxes = vec![mk(10.0, 40.0), mk(58.0, 40.0)];
        apply_neighbor_clamped_vertical_margins(&mut boxes, &prep_tall);
        let r0 = boxes[0].prep_quad.bounding_rect();
        let r1 = boxes[1].prep_quad.bounding_rect();
        assert!(r0.y <= 6.5);
        assert!(r1.bottom() >= 101.0);
        assert!(r0.bottom() <= r1.y + 0.5);
    }
}