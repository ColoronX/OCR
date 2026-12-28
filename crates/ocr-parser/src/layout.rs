//! Geometric layout reconstruction: X-band tabular alignment detection, recursive XY-Cut
//! multi-column splitting, and Y-IoU visual line clustering.

use ocr_core::{Rect, TextLine};

use crate::{ContentMode, ParserConfig};

/// One reconstructed horizontal visual line within a column block.
#[derive(Debug, Clone)]
pub struct VisualLine {
    pub text: String,
    pub x: f32,
    pub y: f32,
    pub right: f32,
    pub height: f32,
    /// Vertical whitespace gap above this line relative to the previous line in its column.
    pub gap_before: f32,
    /// Individual `(x_left, x_right, text)` cell fragments on this visual row.
    pub cells: Vec<(f32, f32, String)>,
}

/// Output of geometric layout analysis passed to `cleanup`.
#[derive(Debug, Clone)]
pub enum LayoutResult {
    /// One or more column blocks in reading order (left column before right column).
    Blocks {
        blocks: Vec<Vec<VisualLine>>,
        median_height: f32,
    },
    /// Aligned tabular grid already formatted as TSV or Markdown.
    Table { formatted: String },
}

/// Reconstruct reading order, columns, visual lines, or aligned tables.
#[must_use]
pub fn reconstruct(
    lines: &[TextLine],
    mode: ContentMode,
    config: &ParserConfig,
) -> LayoutResult {
    let rects: Vec<Rect> = lines.iter().map(|l| l.quad.bounding_rect()).collect();
    let median_height = median_box_height(&rects).max(8.0);

    // Check tabular alignment before XY-Cut so table rows stay intact across columns.
    let min_table_lines = if mode == ContentMode::Table { 2 } else { 4 };
    if (mode == ContentMode::Table || (config.detect_tables && mode != ContentMode::Raw))
        && lines.len() >= min_table_lines
    {
        let all_indices: Vec<usize> = (0..lines.len()).collect();
        let rows = cluster_visual_lines(lines, &rects, &all_indices, mode);
        let force_table = mode == ContentMode::Table;
        if force_table || looks_like_table(&rows) {
            if let Some(formatted) = format_table(&rows, median_height, config.markdown_tables) {
                return LayoutResult::Table { formatted };
            }
        }
    }

    let all_indices: Vec<usize> = (0..lines.len()).collect();
    let column_groups = if config.enable_xy_cut && mode != ContentMode::Raw {
        xy_cut_columns(&rects, all_indices, median_height, 0)
    } else {
        vec![all_indices]
    };

    let blocks = column_groups
        .into_iter()
        .filter(|g| !g.is_empty())
        .map(|g| cluster_visual_lines(lines, &rects, &g, mode))
        .collect();

    LayoutResult::Blocks {
        blocks,
        median_height,
    }
}

fn xy_cut_columns(
    rects: &[Rect],
    mut indices: Vec<usize>,
    median_h: f32,
    depth: usize,
) -> Vec<Vec<usize>> {
    if indices.len() < 4 || depth >= 4 {
        return vec![indices];
    }

    indices.sort_by(|&a, &b| rects[a].x.total_cmp(&rects[b].x));

    let min_gutter = (median_h * 2.2).max(24.0);
    let mut best_split: Option<(usize, f32)> = None;
    let mut running_max_right = rects[indices[0]].right();

    for split_pos in 1..indices.len() {
        let next_x = rects[indices[split_pos]].x;
        let gap = next_x - running_max_right;
        if gap >= min_gutter && split_pos >= 2 && indices.len() - split_pos >= 2 {
            let left_slice = &indices[..split_pos];
            let right_slice = &indices[split_pos..];
            if is_genuine_column_split(rects, left_slice, right_slice, median_h) {
                let is_wider = best_split.is_none_or(|(_, prev_gap)| gap > prev_gap);
                if is_wider {
                    best_split = Some((split_pos, gap));
                }
            }
        }
        running_max_right = running_max_right.max(rects[indices[split_pos]].right());
    }

    if let Some((pos, _)) = best_split {
        let right = indices.split_off(pos);
        let left = indices;
        let mut out = xy_cut_columns(rects, left, median_h, depth + 1);
        out.extend(xy_cut_columns(rects, right, median_h, depth + 1));
        out
    } else {
        vec![indices]
    }
}

/// Only split into side-by-side columns when both sides have real column width, overlap over
/// at least half their combined vertical height (IoU), and the right side does not start above
/// the left side (prevents moving an indented/centered top heading to the end of copied text).
fn is_genuine_column_split(rects: &[Rect], left: &[usize], right: &[usize], median_h: f32) -> bool {
    let (l_top, l_bot) = y_span(rects, left);
    let (r_top, r_bot) = y_span(rects, right);
    if r_top + median_h * 1.5 < l_top {
        return false;
    }

    let overlap = (l_bot.min(r_bot) - l_top.max(r_top)).max(0.0);
    let union_span = (l_bot.max(r_bot) - l_top.min(r_top)).max(0.0);
    if union_span <= f32::EPSILON || (overlap / union_span) < 0.50 {
        return false;
    }

    let (l_x0, l_x1) = x_span(rects, left);
    let (r_x0, r_x1) = x_span(rects, right);
    let min_col_w = median_h * 3.5;
    (l_x1 - l_x0) >= min_col_w && (r_x1 - r_x0) >= min_col_w
}

fn x_span(rects: &[Rect], indices: &[usize]) -> (f32, f32) {
    let mut left = f32::INFINITY;
    let mut right = f32::NEG_INFINITY;
    for &i in indices {
        left = left.min(rects[i].x);
        right = right.max(rects[i].right());
    }
    (left, right)
}

fn y_span(rects: &[Rect], indices: &[usize]) -> (f32, f32) {
    let mut top = f32::INFINITY;
    let mut bot = f32::NEG_INFINITY;
    for &i in indices {
        top = top.min(rects[i].y);
        bot = bot.max(rects[i].bottom());
    }
    (top, bot)
}

fn cluster_visual_lines(
    lines: &[TextLine],
    rects: &[Rect],
    indices: &[usize],
    mode: ContentMode,
) -> Vec<VisualLine> {
    let mut sorted = indices.to_vec();
    sorted.sort_by(|&a, &b| {
        rects[a]
            .center_y()
            .total_cmp(&rects[b].center_y())
            .then_with(|| rects[a].x.total_cmp(&rects[b].x))
    });

    struct RowAcc {
        y_top: f32,
        y_bot: f32,
        y_core_top: f32,
        y_core_bot: f32,
        core_h: f32,
        items: Vec<usize>,
    }

    let mut rows: Vec<RowAcc> = Vec::new();
    for idx in sorted {
        let r = rects[idx];
        let mut best_row: Option<(usize, f32)> = None;

        for (r_idx, row) in rows.iter().enumerate() {
            let row_rect = Rect {
                x: 0.0,
                y: row.y_core_top,
                width: 1.0,
                height: (row.y_core_bot - row.y_core_top).max(1.0),
            };
            let ov = r.y_overlap_ratio(&row_rect);
            let row_cy = (row.y_core_top + row.y_core_bot) * 0.5;
            let min_h = r.height.min(row.core_h).max(1.0);
            let cy_close = (r.center_y() - row_cy).abs() <= min_h * 0.65;
            // Boxes of one visual line sit side by side. Tilted neighbours overlap vertically
            // but are stacked, i.e. they cover the same horizontal span.
            let stacked = row.items.iter().any(|&j| {
                let o = rects[j];
                let x_ov = r.right().min(o.right()) - r.x.max(o.x);
                x_ov > r.width.min(o.width) * 0.5
            });
            if !stacked && ov >= 0.45 && cy_close && best_row.is_none_or(|(_, prev)| ov > prev) {
                best_row = Some((r_idx, ov));
            }
        }

        if let Some((r_idx, _)) = best_row {
            let row = &mut rows[r_idx];
            row.y_top = row.y_top.min(r.y);
            row.y_bot = row.y_bot.max(r.bottom());
            if r.height <= row.core_h * 1.6 {
                row.y_core_top = row.y_core_top.min(r.y);
                row.y_core_bot = row.y_core_bot.max(r.bottom());
                row.core_h = row.core_h.min(r.height).max(1.0);
            }
            row.items.push(idx);
        } else {
            rows.push(RowAcc {
                y_top: r.y,
                y_bot: r.bottom(),
                y_core_top: r.y,
                y_core_bot: r.bottom(),
                core_h: r.height.max(1.0),
                items: vec![idx],
            });
        }
    }

    rows.sort_by(|a, b| a.y_top.total_cmp(&b.y_top));

    let mut out = Vec::with_capacity(rows.len());
    let mut prev_bottom: Option<f32> = None;

    for mut row in rows {
        row.items.sort_by(|&a, &b| rects[a].x.total_cmp(&rects[b].x));

        let mut merged = String::new();
        let mut cells = Vec::with_capacity(row.items.len());
        let mut min_x = f32::INFINITY;
        let mut max_right = f32::NEG_INFINITY;
        let mut prev_right: Option<f32> = None;
        let mut prev_char_w: f32 = 8.0;

        for idx in row.items {
            let rect = rects[idx];
            let frag = lines[idx].text.trim();
            if frag.is_empty() {
                continue;
            }

            min_x = min_x.min(rect.x);
            max_right = max_right.max(rect.right());
            cells.push((rect.x, rect.right(), frag.to_string()));

            let char_cnt = frag.chars().count().max(1) as f32;
            let char_w = (rect.width / char_cnt).clamp(4.0, rect.height.max(8.0) * 0.9);

            if let Some(pr) = prev_right {
                let dx = rect.x - pr;
                let ref_w = (prev_char_w + char_w) * 0.5;
                if mode == ContentMode::Code && dx > ref_w * 1.8 {
                    let spaces = ((dx / ref_w).round() as usize).clamp(1, 8);
                    for _ in 0..spaces {
                        merged.push(' ');
                    }
                } else if dx <= ref_w * 1.15 && crate::url::is_horizontal_url_seam(&merged, frag) {
                    // Keep horizontally split URL fragments joined with no space.
                } else if dx > ref_w * 0.20 || needs_word_space(&merged, frag) {
                    merged.push(' ');
                }
            }

            merged.push_str(frag);
            prev_right = Some(rect.right());
            prev_char_w = char_w;
        }

        if merged.is_empty() {
            continue;
        }

        let gap_before = prev_bottom.map_or(0.0, |pb| (row.y_top - pb).max(0.0));
        prev_bottom = Some(row.y_bot);

        out.push(VisualLine {
            text: merged,
            x: min_x,
            y: row.y_top,
            right: max_right,
            height: (row.y_bot - row.y_top).max(1.0),
            gap_before,
            cells,
        });
    }

    out
}

fn needs_word_space(prev: &str, next: &str) -> bool {
    let Some(last) = prev.chars().last() else {
        return false;
    };
    let Some(first) = next.chars().next() else {
        return false;
    };
    last.is_alphanumeric() && first.is_alphanumeric()
}

fn looks_like_table(rows: &[VisualLine]) -> bool {
    if rows.len() < 2 {
        return false;
    }

    let multi_cell_rows = rows.iter().filter(|r| r.cells.len() >= 2).count();
    let max_cols = rows.iter().map(|r| r.cells.len()).max().unwrap_or(0);
    if max_cols < 2 || multi_cell_rows * 10 < rows.len() * 6 {
        return false;
    }

    let mut cell_lens: Vec<usize> = rows
        .iter()
        .flat_map(|r| r.cells.iter().map(|(_, _, s)| s.chars().count()))
        .collect();
    if cell_lens.is_empty() {
        return false;
    }
    cell_lens.sort_unstable();
    let median_len = cell_lens[cell_lens.len() / 2];

    (max_cols >= 3 && median_len <= 32) || (rows.len() >= 3 && median_len <= 24)
}

/// Merge cells into horizontal column bands using X-interval overlap (handles left-aligned,
/// centered, and right-aligned numeric columns cleanly while preventing wide title/spanned cells
/// from fusing adjacent columns), then format as TSV or Markdown.
fn format_table(rows: &[VisualLine], median_h: f32, markdown: bool) -> Option<String> {
    let all_intervals: Vec<(f32, f32)> = rows
        .iter()
        .flat_map(|r| r.cells.iter().map(|(x0, x1, _)| (*x0, *x1)))
        .collect();
    if all_intervals.is_empty() {
        return None;
    }

    // Build column bands primarily from multi-cell rows and non-spanning cells so a single
    // full-width title or merged header cannot collapse distinct columns into one band.
    let multi_row_intervals: Vec<(f32, f32)> = rows
        .iter()
        .filter(|r| r.cells.len() >= 2)
        .flat_map(|r| r.cells.iter().map(|(x0, x1, _)| (*x0, *x1)))
        .collect();
    let seed = if multi_row_intervals.len() >= 2 {
        &multi_row_intervals
    } else {
        &all_intervals
    };

    let tight_tol = (median_h * 0.30).clamp(3.0, 7.0);
    let mut bands = cluster_x_bands(seed, tight_tol);

    // If a wide spanning cell inside a multi-cell row still merged columns, re-cluster
    // excluding outlier widths (> 2.2x median cell width).
    let max_row_cells = rows.iter().map(|r| r.cells.len()).max().unwrap_or(0);
    if bands.len() < max_row_cells && seed.len() >= 4 {
        let mut widths: Vec<f32> = seed.iter().map(|(a, b)| (b - a).max(1.0)).collect();
        widths.sort_by(f32::total_cmp);
        let med_w = widths[widths.len() / 2];
        let narrow: Vec<(f32, f32)> = seed
            .iter()
            .copied()
            .filter(|(a, b)| (b - a) <= med_w * 2.2)
            .collect();
        if narrow.len() >= 2 {
            let narrow_bands = cluster_x_bands(&narrow, tight_tol);
            if narrow_bands.len() > bands.len() {
                bands = narrow_bands;
            }
        }
    }

    // Merge adjacent complementary column bands where a left-aligned header (`Size`) sits
    // slightly left of right-aligned values (`62 KB`, `2 KB`) with zero rows occupying both.
    bands = merge_complementary_header_bands(bands, rows, median_h);

    if bands.len() < 2 && max_row_cells >= 2 {
        let zero_tol_bands = cluster_x_bands(seed, 0.0);
        if zero_tol_bands.len() >= 2 {
            bands = merge_complementary_header_bands(zero_tol_bands, rows, median_h);
        }
    }

    if bands.len() < 2 {
        return None;
    }

    let num_cols = bands.len();
    let mut grid: Vec<Vec<String>> = Vec::with_capacity(rows.len());

    for row in rows {
        let mut cols = vec![String::new(); num_cols];
        for (cx0, cx1, text) in &row.cells {
            let cell_mid = (*cx0 + *cx1) * 0.5;
            let col_idx = bands
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    let ova = (a.1.min(*cx1) - a.0.max(*cx0)).max(0.0);
                    let ovb = (b.1.min(*cx1) - b.0.max(*cx0)).max(0.0);
                    ova.total_cmp(&ovb).then_with(|| {
                        let da = ((a.0 + a.1) * 0.5 - cell_mid).abs();
                        let db = ((b.0 + b.1) * 0.5 - cell_mid).abs();
                        db.total_cmp(&da)
                    })
                })
                .map_or(0, |(idx, _)| idx);

            if !cols[col_idx].is_empty() {
                cols[col_idx].push(' ');
            }
            cols[col_idx].push_str(text);
        }
        grid.push(cols);
    }

    if markdown {
        let mut out = String::new();
        for (r_idx, row) in grid.iter().enumerate() {
            let escaped: Vec<String> = row.iter().map(|c| c.replace('|', "\\|")).collect();
            out.push_str("| ");
            out.push_str(&escaped.join(" | "));
            out.push_str(" |");
            if r_idx + 1 < grid.len() {
                out.push('\n');
            }
            if r_idx == 0 && grid.len() > 1 {
                out.push_str("| ");
                out.push_str(&vec!["---"; num_cols].join(" | "));
                out.push_str(" |\n");
            }
        }
        Some(out)
    } else {
        let out = grid
            .iter()
            .map(|r| r.join("\t"))
            .collect::<Vec<_>>()
            .join("\n");
        Some(out)
    }
}

fn merge_complementary_header_bands(
    mut bands: Vec<(f32, f32)>,
    rows: &[VisualLine],
    median_h: f32,
) -> Vec<(f32, f32)> {
    if bands.len() < 3 || rows.len() < 2 {
        return bands;
    }
    let max_gap = (median_h * 4.5).max(40.0);
    let mut i = 0usize;
    while i + 1 < bands.len() {
        let gap = bands[i + 1].0 - bands[i].1;
        if gap <= max_gap {
            let mut left_rows = 0usize;
            let mut right_rows = 0usize;
            let mut both_rows = 0usize;
            let mut left_only_first = true;
            for (r_idx, row) in rows.iter().enumerate() {
                let mut has_l = false;
                let mut has_r = false;
                for &(cx0, cx1, _) in &row.cells {
                    let best = bands
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| {
                            let ova = (a.1.min(cx1) - a.0.max(cx0)).max(0.0);
                            let ovb = (b.1.min(cx1) - b.0.max(cx0)).max(0.0);
                            ova.total_cmp(&ovb)
                        })
                        .map(|(idx, _)| idx);
                    if best == Some(i) {
                        has_l = true;
                    } else if best == Some(i + 1) {
                        has_r = true;
                    }
                }
                if has_l {
                    left_rows += 1;
                    if r_idx > 0 {
                        left_only_first = false;
                    }
                }
                if has_r {
                    right_rows += 1;
                }
                if has_l && has_r {
                    both_rows += 1;
                }
            }
            if both_rows == 0 && left_rows == 1 && left_only_first && right_rows >= 1 {
                bands[i].1 = bands[i + 1].1;
                bands.remove(i + 1);
                continue;
            }
        }
        i += 1;
    }
    bands
}

fn cluster_x_bands(intervals: &[(f32, f32)], pad_tol: f32) -> Vec<(f32, f32)> {
    let mut sorted = intervals.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut bands: Vec<(f32, f32)> = Vec::new();
    for (x0, x1) in sorted {
        if let Some(last) = bands.last_mut() {
            if x0 <= last.1 + pad_tol {
                last.1 = last.1.max(x1);
                continue;
            }
        }
        bands.push((x0, x1));
    }
    bands
}

fn median_box_height(rects: &[Rect]) -> f32 {
    let mut hs: Vec<f32> = rects.iter().map(|r| r.height).filter(|&h| h > 1.0).collect();
    if hs.is_empty() {
        return 16.0;
    }
    hs.sort_by(f32::total_cmp);
    hs[hs.len() / 2]
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use ocr_core::Quad;

    use super::*;

    fn mk(text: &str, x: f32, y: f32, w: f32, h: f32) -> TextLine {
        TextLine {
            quad: Quad::from_rect(Rect {
                x,
                y,
                width: w,
                height: h,
            }),
            text: text.to_string(),
            confidence: 0.96,
            chars: Vec::new(),
        }
    }

    #[test]
    fn xy_cut_splits_two_side_by_side_prose_columns() {
        let lines = vec![
            mk("Left column sentence one is wide enough here.", 10.0, 10.0, 260.0, 18.0),
            mk("Left column sentence two continues down below.", 10.0, 36.0, 260.0, 18.0),
            mk("Right column sentence one starts beside left.", 340.0, 10.0, 260.0, 18.0),
            mk("Right column sentence two finishes the right.", 340.0, 36.0, 260.0, 18.0),
        ];

        let cfg = ParserConfig::default();
        match reconstruct(&lines, ContentMode::Prose, &cfg) {
            LayoutResult::Blocks { blocks, .. } => {
                assert_eq!(blocks.len(), 2);
                assert!(blocks[0][0].text.starts_with("Left column sentence one"));
                assert!(blocks[1][0].text.starts_with("Right column sentence one"));
            }
            LayoutResult::Table { .. } => panic!("expected two prose columns, not a table"),
        }
    }

    #[test]
    fn does_not_flip_indented_top_start_to_end_via_false_column_split() {
        let lines = vec![
            mk("Start of text heading", 260.0, 10.0, 180.0, 18.0),
            mk("Second top indented line", 260.0, 34.0, 190.0, 18.0),
            mk("Body paragraph one", 10.0, 62.0, 180.0, 18.0),
            mk("Body paragraph two", 10.0, 88.0, 180.0, 18.0),
        ];

        let cfg = ParserConfig::default();
        match reconstruct(&lines, ContentMode::Prose, &cfg) {
            LayoutResult::Blocks { blocks, .. } => {
                assert_eq!(blocks.len(), 1);
                assert_eq!(blocks[0][0].text, "Start of text heading");
                assert_eq!(blocks[0][3].text, "Body paragraph two");
            }
            LayoutResult::Table { .. } => panic!("expected single reading-order block"),
        }
    }

    #[test]
    fn formats_4x4_table_with_right_aligned_numbers_into_tsv_and_markdown() {
        let lines = vec![
            mk("Name", 10.0, 10.0, 50.0, 16.0),
            mk("Count", 120.0, 10.0, 60.0, 16.0),
            mk("Price", 240.0, 10.0, 60.0, 16.0),
            mk("Stock", 360.0, 10.0, 50.0, 16.0),
            mk("Alpha", 10.0, 34.0, 50.0, 16.0),
            mk("5", 168.0, 34.0, 12.0, 16.0), // right-aligned under Count (120..180)!
            mk("$12", 268.0, 34.0, 32.0, 16.0),
            mk("Yes", 360.0, 34.0, 30.0, 16.0),
        ];

        let tsv_cfg = ParserConfig::default();
        match reconstruct(&lines, ContentMode::Table, &tsv_cfg) {
            LayoutResult::Table { formatted } => {
                assert_eq!(formatted, "Name\tCount\tPrice\tStock\nAlpha\t5\t$12\tYes");
            }
            LayoutResult::Blocks { .. } => panic!("expected TSV table"),
        }

        let md_cfg = ParserConfig {
            markdown_tables: true,
            ..Default::default()
        };
        match reconstruct(&lines, ContentMode::Table, &md_cfg) {
            LayoutResult::Table { formatted } => {
                assert!(formatted.contains("| Name | Count | Price | Stock |"));
                assert!(formatted.contains("| Alpha | 5 | $12 | Yes |"));
            }
            LayoutResult::Blocks { .. } => panic!("expected Markdown table"),
        }
    }

    #[test]
    fn table_columns_survive_full_width_title_row_and_tight_gutters() {
        let lines = vec![
            mk("Quarterly Revenue Summary 2026", 10.0, 0.0, 260.0, 18.0),
            mk("Item", 10.0, 28.0, 72.0, 18.0),
            mk("Q1", 90.0, 28.0, 50.0, 18.0),
            mk("Q2", 148.0, 28.0, 50.0, 18.0),
            mk("Widget", 10.0, 54.0, 72.0, 18.0),
            mk("120", 92.0, 54.0, 40.0, 18.0),
            mk("145", 150.0, 54.0, 40.0, 18.0),
        ];
        match reconstruct(&lines, ContentMode::Table, &ParserConfig::default()) {
            LayoutResult::Table { formatted } => {
                assert!(formatted.contains("Item\tQ1\tQ2"));
                assert!(formatted.contains("Widget\t120\t145"));
            }
            LayoutResult::Blocks { .. } => panic!("expected geometric table"),
        }
    }

    #[test]
    fn explorer_style_table_aligns_left_header_with_right_aligned_sizes_and_empty_cells() {
        let lines = vec![
            mk("Name", 14.0, 4.0, 38.0, 16.0),
            mk("Date modified", 290.0, 4.0, 90.0, 16.0),
            mk("Type", 442.0, 4.0, 32.0, 16.0),
            mk("Size", 572.0, 4.0, 26.0, 16.0),
            mk("crates", 36.0, 32.0, 40.0, 16.0),
            mk("11/29/2026 6:17 PM", 290.0, 32.0, 112.0, 16.0),
            mk("File folder", 442.0, 32.0, 62.0, 16.0),
            mk("Cargo.lock", 36.0, 56.0, 66.0, 16.0),
            mk("11/30/2026 12:51 PM", 290.0, 56.0, 115.0, 16.0),
            mk("LOCK File", 442.0, 56.0, 60.0, 16.0),
            mk("62 KB", 614.0, 56.0, 34.0, 16.0),
            mk("Cargo.toml", 36.0, 80.0, 68.0, 16.0),
            mk("11/30/2026 12:50 PM", 290.0, 80.0, 115.0, 16.0),
            mk("TOML File", 442.0, 80.0, 62.0, 16.0),
            mk("2 KB", 620.0, 80.0, 28.0, 16.0),
        ];
        match reconstruct(&lines, ContentMode::Table, &ParserConfig::default()) {
            LayoutResult::Table { formatted } => {
                assert_eq!(
                    formatted,
                    "Name\tDate modified\tType\tSize\n\
                     crates\t11/29/2026 6:17 PM\tFile folder\t\n\
                     Cargo.lock\t11/30/2026 12:51 PM\tLOCK File\t62 KB\n\
                     Cargo.toml\t11/30/2026 12:50 PM\tTOML File\t2 KB"
                );
            }
            LayoutResult::Blocks { .. } => panic!("expected 4-column Explorer table"),
        }
    }

    #[test]
    fn tall_spanning_cell_and_tight_column_gap_do_not_collapse_table_to_one_line() {
        let lines = vec![
            mk("Summary", 10.0, 10.0, 50.0, 44.0),
            mk("Name", 63.0, 10.0, 45.0, 16.0),
            mk("Val", 111.0, 10.0, 35.0, 16.0),
            mk("CPU", 63.0, 34.0, 45.0, 16.0),
            mk("42%", 111.0, 34.0, 35.0, 16.0),
        ];
        match reconstruct(&lines, ContentMode::Table, &ParserConfig::default()) {
            LayoutResult::Table { formatted } => {
                assert_eq!(formatted.lines().count(), 2);
                assert!(formatted.contains("Name\tVal"));
                assert!(formatted.contains("CPU\t42%"));
            }
            LayoutResult::Blocks { .. } => panic!("expected multi-row table"),
        }
    }
}