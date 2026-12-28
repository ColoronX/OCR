//! Deterministic layout reconstruction and confidence-gated OCR artifact parser.
//!
//! Runs synchronously in `< 5ms` after `ocr-core` inference and emits `LowConfSpan`
//! hints for an optional Stage-B background refiner.

pub mod cleanup;
pub mod layout;
pub mod url;

use ocr_core::{OcrOutput, TextLine};

/// Content classification controlling which cleanup rules are safe to apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContentMode {
    /// Automatically classify as `Code`, `Table`, or `Prose`.
    #[default]
    Auto,
    /// Natural-language paragraphs: de-hyphenate, unwrap soft wraps, normalize ligatures.
    Prose,
    /// Flatten all lines and blocks into a single clean space-separated line.
    SingleLine,
    /// Extract and reconstruct URLs only (joins wrapped links, strips surrounding prose).
    Url,
    /// Source code / terminal logs: preserve exact line breaks and indentation; never spell-fix.
    Code,
    /// Aligned tabular grid: format columns as TSV or Markdown table.
    Table,
    /// Minimal cleanup: reading order only, no text rewriting.
    Raw,
}

/// Tuning knobs for deterministic layout and artifact repair.
#[derive(Debug, Clone)]
pub struct ParserConfig {
    pub mode: ContentMode,
    /// Drop detected lines whose mean CTC confidence falls below this floor.
    pub min_line_confidence: f32,
    /// Tokens below this confidence are eligible for OCR-confusion repair and flagged in `low_conf_spans`.
    pub low_confidence_threshold: f32,
    /// Join soft-wrapped lines inside the same paragraph in `Prose` mode.
    pub unwrap_prose_lines: bool,
    /// Join words split across a line wrap with a trailing hyphen (`implemen-\ntation`).
    pub dehyphenate: bool,
    /// Split multi-column layouts recursively before clustering lines.
    pub enable_xy_cut: bool,
    /// Emit tabular output when lines align into consistent vertical column bands.
    pub detect_tables: bool,
    /// Format detected tables as Markdown instead of tab-separated values (TSV).
    pub markdown_tables: bool,
}

impl Default for ParserConfig {
    fn default() -> Self {
        Self {
            mode: ContentMode::Auto,
            min_line_confidence: 0.35,
            low_confidence_threshold: 0.82,
            unwrap_prose_lines: true,
            dehyphenate: true,
            enable_xy_cut: true,
            detect_tables: true,
            markdown_tables: false,
        }
    }
}

/// A low-confidence token flagged for optional Stage-B background refinement or UI highlighting.
#[derive(Debug, Clone, PartialEq)]
pub struct LowConfSpan {
    pub text: String,
    pub confidence: f32,
    pub line_index: usize,
}

/// Final structured result produced by `ocr-parser`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedDocument {
    /// Clean, reconstructed output ready for clipboard copy.
    pub text: String,
    /// Unedited layout-ordered text before cleanup rewrites (for audit/regression diffing).
    pub raw_text: String,
    pub mode: ContentMode,
    pub mean_confidence: f32,
    pub dropped_artifacts: usize,
    pub fixes_applied: usize,
    pub low_conf_spans: Vec<LowConfSpan>,
}

/// Parse raw `ocr-core` output into clean clipboard-ready text.
#[must_use]
pub fn parse(output: &OcrOutput, config: &ParserConfig) -> ParsedDocument {
    let (filtered, dropped_artifacts) = filter_artifacts(&output.lines, config);
    if filtered.is_empty() {
        return ParsedDocument {
            text: String::new(),
            raw_text: String::new(),
            mode: resolve_fallback_mode(config.mode),
            mean_confidence: 0.0,
            dropped_artifacts,
            fixes_applied: 0,
            low_conf_spans: Vec::new(),
        };
    }

    let initial_mode = match config.mode {
        ContentMode::Auto => classify_mode(&filtered),
        explicit => explicit,
    };

    let mean_confidence =
        filtered.iter().map(|l| l.confidence).sum::<f32>() / filtered.len() as f32;
    let low_conf_spans = collect_low_conf_spans(&filtered, config.low_confidence_threshold);

    let layout_cfg = if matches!(initial_mode, ContentMode::SingleLine | ContentMode::Url) {
        let mut c = config.clone();
        c.detect_tables = false;
        c.enable_xy_cut = false;
        c
    } else {
        config.clone()
    };
    let layout_result = layout::reconstruct(&filtered, initial_mode, &layout_cfg);
    let resolved_mode = match layout_result {
        layout::LayoutResult::Table { .. } => ContentMode::Table,
        layout::LayoutResult::Blocks { .. } => initial_mode,
    };

    let raw_text = cleanup::render_raw_layout(&layout_result);
    let (text, fixes_applied) = cleanup::render_and_clean(&layout_result, resolved_mode, config);

    ParsedDocument {
        text,
        raw_text,
        mode: resolved_mode,
        mean_confidence,
        dropped_artifacts,
        fixes_applied,
        low_conf_spans,
    }
}

/// Filter out stray UI noise (cursor bars, border specks, low-confidence garbage).
#[must_use]
pub fn filter_artifacts(lines: &[TextLine], config: &ParserConfig) -> (Vec<TextLine>, usize) {
    let median_h = estimate_median_height(lines);
    let mut kept = Vec::with_capacity(lines.len());
    let mut dropped = 0usize;

    for line in lines {
        if is_stray_artifact(line, median_h, config.min_line_confidence) {
            dropped += 1;
        } else {
            kept.push(line.clone());
        }
    }

    (kept, dropped)
}

/// Fast heuristic classifier distinguishing `Code` / terminal snippets from `Prose`.
#[must_use]
pub fn classify_mode(lines: &[TextLine]) -> ContentMode {
    if lines.is_empty() {
        return ContentMode::Prose;
    }

    let trimmed_lines: Vec<&str> = lines.iter().map(|l| l.text.trim()).collect();
    if url::is_url_only_lines(&trimmed_lines) {
        return ContentMode::Prose;
    }

    let mut code_lines = 0usize;
    let mut code_symbols = 0usize;
    let mut total_chars = 0usize;

    for line in lines {
        let trimmed = line.text.trim();
        total_chars += trimmed.chars().count();

        if looks_like_code_line(trimmed) {
            code_lines += 1;
        }

        for ch in trimmed.chars() {
            if matches!(
                ch,
                '{' | '}' | '[' | ']' | ';' | '<' | '>' | '=' | '\\' | '|' | '`' | '_'
            ) {
                code_symbols += 1;
            }
        }
    }

    let line_ratio = code_lines as f32 / lines.len() as f32;
    let symbol_density = if total_chars == 0 {
        0.0
    } else {
        code_symbols as f32 / total_chars as f32
    };

    if line_ratio >= 0.30 || symbol_density >= 0.06 {
        ContentMode::Code
    } else {
        ContentMode::Prose
    }
}

/// Extract whitespace-delimited tokens whose mean character confidence is below `threshold`.
#[must_use]
pub fn collect_low_conf_spans(lines: &[TextLine], threshold: f32) -> Vec<LowConfSpan> {
    let mut spans = Vec::new();

    for (line_index, line) in lines.iter().enumerate() {
        if line.chars.is_empty() {
            if line.confidence < threshold && !line.text.trim().is_empty() {
                spans.push(LowConfSpan {
                    text: line.text.trim().to_string(),
                    confidence: line.confidence,
                    line_index,
                });
            }
            continue;
        }

        let mut token = String::new();
        let mut conf_sum = 0.0_f32;
        let mut count = 0usize;

        let flush = |tok: &mut String,
                     sum: &mut f32,
                     cnt: &mut usize,
                     out: &mut Vec<LowConfSpan>| {
            if *cnt > 0 {
                let mean = *sum / *cnt as f32;
                if mean < threshold && !tok.is_empty() {
                    out.push(LowConfSpan {
                        text: std::mem::take(tok),
                        confidence: mean,
                        line_index,
                    });
                } else {
                    tok.clear();
                }
                *sum = 0.0;
                *cnt = 0;
            }
        };

        for cs in &line.chars {
            if cs.ch.chars().all(char::is_whitespace) {
                flush(&mut token, &mut conf_sum, &mut count, &mut spans);
            } else {
                token.push_str(&cs.ch);
                conf_sum += cs.confidence;
                count += 1;
            }
        }
        flush(&mut token, &mut conf_sum, &mut count, &mut spans);
    }

    spans
}

fn resolve_fallback_mode(mode: ContentMode) -> ContentMode {
    match mode {
        ContentMode::Auto => ContentMode::Prose,
        other => other,
    }
}

fn estimate_median_height(lines: &[TextLine]) -> f32 {
    let mut heights: Vec<f32> = lines
        .iter()
        .map(|l| l.quad.bounding_rect().height)
        .filter(|&h| h > 1.0)
        .collect();
    if heights.is_empty() {
        return 0.0;
    }
    heights.sort_by(f32::total_cmp);
    heights[heights.len() / 2]
}

fn is_stray_artifact(line: &TextLine, median_h: f32, min_conf: f32) -> bool {
    let trimmed = line.text.trim();
    if trimmed.is_empty() || line.confidence < min_conf {
        return true;
    }

    let rect = line.quad.bounding_rect();
    let char_count = trimmed.chars().count();

    // Vertical sliver misread as a caret, scrollbar, or window border.
    // Keep stricter filtering on non-alphanumeric border glyphs (`|`, `!`, `[`, `]`) while
    // preserving confident single letters/digits (`I`, `l`, `1`) in vertically stacked text.
    if char_count == 1 && rect.height > rect.width * 2.6 {
        if let Some(ch) = trimmed.chars().next() {
            if matches!(ch, '|' | '!' | '[' | ']') && line.confidence < 0.88 {
                return true;
            }
            if matches!(ch, 'l' | 'I' | '1') && line.confidence < 0.65 {
                return true;
            }
        }
    }

    // Isolated punctuation noise with modest confidence.
    if char_count == 1 && line.confidence < 0.78 {
        if let Some(ch) = trimmed.chars().next() {
            if matches!(
                ch,
                '|' | '_' | '-' | '.' | ',' | ':' | ';' | '\'' | '"' | '`' | '~' | '·' | '•'
            ) {
                return true;
            }
        }
    }

    // Tiny micro-speck far smaller than surrounding line height.
    if median_h > 8.0 && rect.height < median_h * 0.30 && line.confidence < 0.75 {
        return true;
    }

    false
}

fn looks_like_code_line(s: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "fn ", "pub ", "let ", "const ", "struct ", "enum ", "impl ", "use ", "mod ", "def ",
        "class ", "import ", "from ", "return ", "async ", "await ", "function ", "export ",
        "#include", "//", "/*", "PS ", "$ ", ">>> ", "cargo ", "git ",
    ];
    if PREFIXES.iter().any(|p| s.starts_with(p)) {
        return true;
    }

    const PATTERNS: &[&str] = &["::", "->", "=>", "==", "!=", "<=", ">=", "&&", "||", "();"];
    if PATTERNS.iter().any(|p| s.contains(p)) {
        return true;
    }

    // Trailing semicolon or opening/closing brace is a strong code marker.
    matches!(s.chars().last(), Some(';' | '{' | '}'))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use ocr_core::{CharScore, OcrTimings, Quad, Rect};

    use super::*;

    fn mk_line(text: &str, conf: f32, x: f32, y: f32, w: f32, h: f32) -> TextLine {
        let chars = text
            .chars()
            .map(|c| CharScore {
                ch: c.to_string(),
                confidence: conf,
            })
            .collect();
        TextLine {
            quad: Quad::from_rect(Rect {
                x,
                y,
                width: w,
                height: h,
            }),
            text: text.to_string(),
            confidence: conf,
            chars,
        }
    }

    #[test]
    fn filters_cursor_sliver_and_low_conf_noise_but_keeps_real_text() {
        let lines = vec![
            mk_line("Hello world", 0.96, 10.0, 10.0, 120.0, 20.0),
            mk_line("|", 0.72, 134.0, 8.0, 3.0, 22.0), // blinking text caret
            mk_line("..", 0.25, 0.0, 0.0, 8.0, 4.0),   // below min_line_confidence
            mk_line("x", 0.95, 10.0, 40.0, 12.0, 20.0), // legitimate single variable
        ];

        let (kept, dropped) = filter_artifacts(&lines, &ParserConfig::default());
        assert_eq!(dropped, 2);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].text, "Hello world");
        assert_eq!(kept[1].text, "x");
    }

    #[test]
    fn classifies_code_vs_prose_reliably() {
        let code = vec![
            mk_line("pub fn run(x: usize) -> Result<(), Error> {", 0.95, 0.0, 0.0, 300.0, 18.0),
            mk_line("    let val = compute(x)?;", 0.94, 24.0, 22.0, 200.0, 18.0),
            mk_line("}", 0.98, 0.0, 44.0, 12.0, 18.0),
        ];
        assert_eq!(classify_mode(&code), ContentMode::Code);

        let prose = vec![
            mk_line("Fast offline OCR requires a warm background daemon.", 0.97, 0.0, 0.0, 400.0, 20.0),
            mk_line("Cold launching Python takes several seconds each time.", 0.96, 0.0, 26.0, 410.0, 20.0),
        ];
        assert_eq!(classify_mode(&prose), ContentMode::Prose);
    }

    #[test]
    fn collects_low_confidence_word_spans() {
        let line = TextLine {
            quad: Quad::from_rect(Rect {
                x: 0.0,
                y: 0.0,
                width: 150.0,
                height: 20.0,
            }),
            text: "clean garbled".to_string(),
            confidence: 0.80,
            chars: vec![
                CharScore { ch: "c".into(), confidence: 0.98 },
                CharScore { ch: "l".into(), confidence: 0.97 },
                CharScore { ch: "e".into(), confidence: 0.99 },
                CharScore { ch: "a".into(), confidence: 0.98 },
                CharScore { ch: "n".into(), confidence: 0.97 },
                CharScore { ch: " ".into(), confidence: 0.99 },
                CharScore { ch: "g".into(), confidence: 0.60 },
                CharScore { ch: "a".into(), confidence: 0.65 },
                CharScore { ch: "r".into(), confidence: 0.55 },
            ],
        };
        let out = OcrOutput {
            lines: vec![line],
            image_width: 200,
            image_height: 40,
            timings: OcrTimings::default(),
        };

        let doc = parse(&out, &ParserConfig::default());
        assert_eq!(doc.low_conf_spans.len(), 1);
        assert_eq!(doc.low_conf_spans[0].text, "gar");
        assert_eq!(doc.low_conf_spans[0].line_index, 0);
    }
}