//! Mode-aware deterministic OCR artifact cleanup (zero hallucinations).

use crate::layout::{LayoutResult, VisualLine};
use crate::{ContentMode, ParserConfig};

/// Hyphenated English prefixes that should NOT be stripped across line wraps.
const KEEP_HYPHEN_PREFIXES: &[&str] = &[
    "self", "well", "non", "ex", "anti", "co", "re", "pre", "post", "multi", "cross", "sub",
    "half", "all", "high", "low", "open", "real", "full",
];

/// Render a `LayoutResult` in visual reading order with zero text rewriting,
/// retained on `ParsedDocument::raw_text` for audit and regression comparison.
#[must_use]
pub fn render_raw_layout(layout: &LayoutResult) -> String {
    match layout {
        LayoutResult::Table { formatted } => formatted.clone(),
        LayoutResult::Blocks { blocks, .. } => blocks
            .iter()
            .map(|b| render_raw(b))
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n"),
    }
}

/// Render a `LayoutResult` into clean clipboard-ready text, returning `(text, fixes_applied)`.
#[must_use]
pub fn render_and_clean(
    layout: &LayoutResult,
    mode: ContentMode,
    config: &ParserConfig,
) -> (String, usize) {
    match layout {
        LayoutResult::Table { formatted } => {
            let (step1, f1) = clean_common(formatted);
            let (step2, f2) = repair_prose_hex_tokens(&step1);
            let (step3, f3) = repair_intraword_homoglyphs(&step2);
            (step3, f1 + f2 + f3)
        }
        LayoutResult::Blocks {
            blocks,
            median_height,
        } => {
            let mut rendered_blocks = Vec::with_capacity(blocks.len());
            let mut total_fixes = 0usize;

            for block in blocks {
                let (txt, fixes) = match mode {
                    ContentMode::Raw => (render_raw(block), 0),
                    ContentMode::SingleLine => {
                        let (s, f1) = render_single_line_block(block, config);
                        let (s_url, f_u) = crate::url::repair_url_spacing(&s);
                        let (s2, f2) =
                            crate::url::map_non_url_segments(&s_url, repair_prose_hex_tokens);
                        let (s3, f3) = repair_intraword_homoglyphs(&s2);
                        let (s4, f4) = repair_sentence_homoglyph_words(&s3);
                        (s4, f1 + f_u + f2 + f3 + f4)
                    }
                    ContentMode::Url => {
                        let mut clean_fixes = 0usize;
                        let lines: Vec<(String, bool)> = block
                            .iter()
                            .map(|l| {
                                let (c, f) = clean_common(&l.text);
                                clean_fixes += f;
                                (c, l.gap_before <= *median_height * 0.78)
                            })
                            .collect();
                        let (s, f_u) = crate::url::extract_and_clean_urls(&lines);
                        (s, clean_fixes + f_u)
                    }
                    ContentMode::Code => render_code_block(block, *median_height),
                    ContentMode::Table => {
                        let (s, f1) = render_table_fallback_block(block, config.markdown_tables);
                        let (s2, f2) = repair_prose_hex_tokens(&s);
                        let (s3, f3) = repair_intraword_homoglyphs(&s2);
                        (s3, f1 + f2 + f3)
                    }
                    ContentMode::Prose | ContentMode::Auto => {
                        let (s, f1) = render_prose_block(block, *median_height, config);
                        let (s_url, f_u) = crate::url::repair_url_spacing(&s);
                        let (s2, f2) =
                            crate::url::map_non_url_segments(&s_url, repair_prose_hex_tokens);
                        let (s3, f3) = repair_intraword_homoglyphs(&s2);
                        let (s4, f4) = repair_sentence_homoglyph_words(&s3);
                        (s4, f1 + f_u + f2 + f3 + f4)
                    }
                };
                total_fixes += fixes;
                if !txt.is_empty() {
                    rendered_blocks.push(txt);
                }
            }

            let joiner = if mode == ContentMode::SingleLine {
                " "
            } else {
                "\n\n"
            };
            (rendered_blocks.join(joiner), total_fixes)
        }
    }
}

fn render_raw(block: &[VisualLine]) -> String {
    block
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

fn render_single_line_block(block: &[VisualLine], config: &ParserConfig) -> (String, usize) {
    if block.is_empty() {
        return (String::new(), 0);
    }

    let mut out = String::new();
    let mut fixes = 0usize;

    for (idx, line) in block.iter().enumerate() {
        let (step1, f1) = clean_common(&line.text);
        let flat: String = step1
            .chars()
            .map(|c| if matches!(c, '\r' | '\n' | '\t') { ' ' } else { c })
            .collect();
        let (step2, f2) = fix_prose_spacing(&flat);
        let (clean_line, f3) = crate::url::repair_url_spacing(&step2);
        fixes += f1 + f2 + f3;
        if clean_line.is_empty() {
            continue;
        }

        let same_para = line.gap_before <= line.height.max(8.0) * 0.78;
        if idx == 0 || out.is_empty() {
            out.push_str(&clean_line);
        } else if crate::url::should_join_url_without_space(&out, &clean_line, same_para) {
            out.push_str(&clean_line);
            fixes += 1;
        } else if config.dehyphenate && should_dehyphenate(&out, &clean_line) {
            out.pop();
            out.push_str(&clean_line);
            fixes += 1;
        } else {
            out.push(' ');
            out.push_str(&clean_line);
        }
    }

    (out, fixes)
}

fn render_table_fallback_block(block: &[VisualLine], markdown: bool) -> (String, usize) {
    if block.is_empty() {
        return (String::new(), 0);
    }
    let mut fixes = 0usize;
    let mut rows: Vec<Vec<String>> = Vec::with_capacity(block.len());
    let mut max_cols = 0usize;

    for line in block {
        if line.cells.is_empty() {
            let (clean, f) = clean_common(&line.text);
            fixes += f;
            let trimmed = clean.trim();
            if !trimmed.is_empty() {
                max_cols = max_cols.max(1);
                rows.push(vec![trimmed.to_string()]);
            }
        } else {
            let mut row = Vec::with_capacity(line.cells.len());
            for (_, _, cell) in &line.cells {
                let (clean, f) = clean_common(cell);
                fixes += f;
                row.push(clean.trim().to_string());
            }
            max_cols = max_cols.max(row.len());
            rows.push(row);
        }
    }

    if rows.is_empty() {
        return (String::new(), fixes);
    }

    if markdown && max_cols >= 2 {
        for r in &mut rows {
            r.resize(max_cols, String::new());
        }
        let mut out = String::new();
        for (i, r) in rows.iter().enumerate() {
            let escaped: Vec<String> = r.iter().map(|c| c.replace('|', "\\|")).collect();
            out.push_str("| ");
            out.push_str(&escaped.join(" | "));
            out.push_str(" |");
            if i + 1 < rows.len() {
                out.push('\n');
            }
            if i == 0 && rows.len() > 1 {
                out.push_str("| ");
                out.push_str(&vec!["---"; max_cols].join(" | "));
                out.push_str(" |\n");
            }
        }
        return (out, fixes);
    }

    let out = rows
        .into_iter()
        .map(|r| r.join("\t"))
        .collect::<Vec<_>>()
        .join("\n");
    (out, fixes)
}

fn render_prose_block(
    block: &[VisualLine],
    median_h: f32,
    config: &ParserConfig,
) -> (String, usize) {
    if block.is_empty() {
        return (String::new(), 0);
    }

    let col_left = block.iter().map(|l| l.x).fold(f32::INFINITY, f32::min);
    let col_right = block.iter().map(|l| l.right).fold(0.0_f32, f32::max);
    let is_vertical_char_stack = block.len() >= 3
        && (col_right - col_left) <= median_h * 2.8
        && block.iter().all(|l| l.text.trim().chars().count() <= 2);
    let mut out = String::new();
    let mut fixes = 0usize;

    for (idx, line) in block.iter().enumerate() {
        let (clean_line, f1) = clean_common(&line.text);
        let (clean_line, f2) = fix_prose_spacing(&clean_line);
        fixes += f1 + f2;

        if idx == 0 {
            out.push_str(&clean_line);
            continue;
        }

        let prev = &block[idx - 1];
        let is_label_line = looks_like_field_label(&clean_line);
        let prev_is_label_line = looks_like_field_label(prev.text.trim());
        // DBNet unclip + vertical margins inflate `median_h` and shrink box-to-box gaps;
        // tall diacritics/descenders can compress blank-line gaps down to ~0.18..0.30 * median_h.
        let is_paragraph_gap = line.gap_before > median_h * 0.48
            || (line.gap_before > median_h * 0.30 && ends_with_sentence_break(&out))
            || (is_label_line && line.gap_before > median_h * 0.16);
        let is_list_item = starts_with_list_marker(&clean_line)
            || (is_label_line && (prev_is_label_line || ends_with_sentence_break(&out)));
        let url_continues =
            !is_paragraph_gap && crate::url::should_join_url_without_space(&out, &clean_line, true);
        let prev_short_sentence = prev.right < col_right - median_h * 3.5
            && ends_with_sentence_break(&out)
            && !crate::url::ends_with_url_token(&out);

        if is_paragraph_gap {
            out.push_str("\n\n");
            out.push_str(&clean_line);
        } else if url_continues {
            out.push_str(&clean_line);
            fixes += 1;
        } else if !config.unwrap_prose_lines
            || is_vertical_char_stack
            || is_list_item
            || prev_short_sentence
        {
            out.push('\n');
            out.push_str(&clean_line);
        } else if config.dehyphenate && should_dehyphenate(&out, &clean_line) {
            out.pop();
            out.push_str(&clean_line);
            fixes += 1;
        } else {
            out.push(' ');
            out.push_str(&clean_line);
        }
    }

    (out, fixes)
}

fn render_code_block(block: &[VisualLine], median_h: f32) -> (String, usize) {
    if block.is_empty() {
        return (String::new(), 0);
    }

    let min_x = block.iter().map(|l| l.x).fold(f32::INFINITY, f32::min);
    let char_w = estimate_monospace_char_width(block, median_h);

    let mut rendered = Vec::with_capacity(block.len());
    let mut fixes = 0usize;

    for (idx, line) in block.iter().enumerate() {
        if idx > 0 && line.gap_before > median_h * 0.95 {
            rendered.push(String::new());
        }

        let indent_px = (line.x - min_x).max(0.0);
        let indent_spaces = if indent_px > char_w * 0.75 {
            let raw = (indent_px / char_w).round() as usize;
            (raw.div_ceil(2) * 2).min(32)
        } else {
            0
        };

        let (step1, f1) = clean_common(&line.text);
        let (step2, f2) = fix_code_artifacts(&step1);
        fixes += f1 + f2;

        let mut full = String::with_capacity(indent_spaces + step2.len());
        for _ in 0..indent_spaces {
            full.push(' ');
        }
        full.push_str(&step2);
        rendered.push(full);
    }

    (rendered.join("\n"), fixes)
}

/// Strip invisible Unicode noise and expand typographic ligatures.
fn clean_common(input: &str) -> (String, usize) {
    let mut out = String::with_capacity(input.len());
    let mut fixes = 0usize;

    for ch in input.chars() {
        match ch {
            '\u{feff}' | '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{00ad}' => {
                fixes += 1;
            }
            '\u{00a0}' => {
                out.push(' ');
                fixes += 1;
            }
            'ﬁ' => {
                out.push_str("fi");
                fixes += 1;
            }
            'ﬂ' => {
                out.push_str("fl");
                fixes += 1;
            }
            'ﬀ' => {
                out.push_str("ff");
                fixes += 1;
            }
            'ﬃ' => {
                out.push_str("ffi");
                fixes += 1;
            }
            'ﬄ' => {
                out.push_str("ffl");
                fixes += 1;
            }
            other => out.push(other),
        }
    }

    (out, fixes)
}

/// Fix stray spaces around punctuation and duplicate internal whitespace in prose.
fn fix_prose_spacing(input: &str) -> (String, usize) {
    let mut collapsed = String::with_capacity(input.len());
    let mut fixes = 0usize;
    let mut prev_space = false;

    for ch in input.trim().chars() {
        if ch == ' ' {
            if prev_space {
                fixes += 1;
                continue;
            }
            prev_space = true;
            collapsed.push(' ');
        } else {
            if prev_space
                && matches!(ch, ',' | '.' | ';' | ':' | '?' | '!' | ')' | ']')
                && collapsed.ends_with(' ')
            {
                collapsed.pop();
                fixes += 1;
            }
            prev_space = false;
            collapsed.push(ch);
        }
    }

    let mut out = String::with_capacity(collapsed.len());
    let mut chars = collapsed.chars().peekable();
    while let Some(ch) = chars.next() {
        out.push(ch);
        if matches!(ch, '(' | '[') && chars.peek() == Some(&' ') {
            chars.next();
            fixes += 1;
        }
    }

    (out, fixes)
}

/// Repair OCR artifacts that break compilation/copy-paste in source code and terminals.
fn fix_code_artifacts(input: &str) -> (String, usize) {
    let mut normalized = String::with_capacity(input.len());
    let mut fixes = 0usize;

    for ch in input.chars() {
        match ch {
            '“' | '”' => {
                normalized.push('"');
                fixes += 1;
            }
            '‘' | '’' => {
                normalized.push('\'');
                fixes += 1;
            }
            '—' => {
                normalized.push_str("--");
                fixes += 1;
            }
            '–' => {
                normalized.push('-');
                fixes += 1;
            }
            '：' => {
                normalized.push(':');
                fixes += 1;
            }
            '；' => {
                normalized.push(';');
                fixes += 1;
            }
            '（' => {
                normalized.push('(');
                fixes += 1;
            }
            '）' => {
                normalized.push(')');
                fixes += 1;
            }
            '，' => {
                normalized.push(',');
                fixes += 1;
            }
            other => normalized.push(other),
        }
    }

    let (repaired, tok_fixes) = repair_code_numeric_tokens(&normalized);
    (repaired, fixes + tok_fixes)
}

/// Repair unambiguous hex literals (`0xFF`, `OxFF` -> `0xFF`, `0xO1` -> `0x01`) in Prose/Table too.
fn repair_prose_hex_tokens(input: &str) -> (String, usize) {
    let mut out = String::with_capacity(input.len());
    let mut fixes = 0usize;
    let mut token = String::new();

    let flush = |tok: &mut String, dst: &mut String, count: &mut usize| {
        if tok.is_empty() {
            return;
        }
        if let Some((fixed, f)) = fix_hex_token_only(tok) {
            dst.push_str(&fixed);
            *count += f;
        } else {
            dst.push_str(tok);
        }
        tok.clear();
    };

    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            token.push(ch);
        } else {
            flush(&mut token, &mut out, &mut fixes);
            out.push(ch);
        }
    }
    flush(&mut token, &mut out, &mut fixes);

    (out, fixes)
}

fn repair_code_numeric_tokens(input: &str) -> (String, usize) {
    let mut out = String::with_capacity(input.len());
    let mut fixes = 0usize;
    let mut token = String::new();

    let flush = |tok: &mut String, dst: &mut String, count: &mut usize| {
        if tok.is_empty() {
            return;
        }
        if let Some((fixed, f)) = fix_single_code_token(tok) {
            dst.push_str(&fixed);
            *count += f;
        } else {
            dst.push_str(tok);
        }
        tok.clear();
    };

    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            token.push(ch);
        } else {
            flush(&mut token, &mut out, &mut fixes);
            out.push(ch);
        }
    }
    flush(&mut token, &mut out, &mut fixes);

    (out, fixes)
}

fn fix_hex_token_only(tok: &str) -> Option<(String, usize)> {
    // Standard `0x...` / `0X...` with O/o/l/I inside hex digits.
    if let Some(rest) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        if rest.is_empty() {
            return None;
        }
        let all_hex_or_homoglyph = rest
            .chars()
            .all(|c| c.is_ascii_hexdigit() || matches!(c, '_' | 'O' | 'o' | 'l' | 'I'));
        if !all_hex_or_homoglyph {
            return None;
        }
        let mut fixed = String::with_capacity(tok.len());
        fixed.push_str(&tok[..2]);
        let mut fixes = 0usize;
        for c in rest.chars() {
            match c {
                'O' | 'o' => {
                    fixed.push('0');
                    fixes += 1;
                }
                'l' | 'I' => {
                    fixed.push('1');
                    fixes += 1;
                }
                other => fixed.push(other),
            }
        }
        return (fixes > 0).then_some((fixed, fixes));
    }

    // `Ox...` -> `0x...` strictly when followed by 2+ uppercase hex digits or digits (`OxFF`, `Ox1A`).
    if let Some(rest) = tok.strip_prefix("Ox").or_else(|| tok.strip_prefix("OX")) {
        let digit_count = rest.chars().filter(|&c| c != '_').count();
        let all_upper_hex = digit_count >= 2
            && rest
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, 'A'..='F' | 'O' | '_'));
        if all_upper_hex {
            let mut fixed = String::with_capacity(tok.len());
            fixed.push('0');
            fixed.push(tok.as_bytes()[1] as char);
            let mut fixes = 1usize;
            for c in rest.chars() {
                if c == 'O' {
                    fixed.push('0');
                    fixes += 1;
                } else {
                    fixed.push(c);
                }
            }
            return Some((fixed, fixes));
        }
    }

    None
}

fn fix_single_code_token(tok: &str) -> Option<(String, usize)> {
    if let Some(hex_fixed) = fix_hex_token_only(tok) {
        return Some(hex_fixed);
    }

    // Decimal literal with stray capital `O` (e.g., `1O24`, `3O_000`), avoiding `0x`/`1e5`/`10u32`.
    if tok.starts_with(|c: char| c.is_ascii_digit())
        && tok.contains('O')
        && tok
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '_' | 'O'))
    {
        let fixes = tok.chars().filter(|&c| c == 'O').count();
        return Some((tok.replace('O', "0"), fixes));
    }

    None
}

/// Conservatively repair stray Latin<->Cyrillic visual twin homoglyphs INSIDE a single
/// alphabetic word whose remaining letters belong unambiguously to one script
/// (e.g., `требуeт` -> `требует`, `ocoбой` -> `особой`, `varjе` -> `varje`).
#[must_use]
pub fn repair_intraword_homoglyphs(input: &str) -> (String, usize) {
    let mut out = String::with_capacity(input.len());
    let mut fixes = 0usize;
    let mut token = String::new();

    let flush = |tok: &mut String, dst: &mut String, count: &mut usize| {
        if tok.is_empty() {
            return;
        }
        let (repaired, f) = repair_single_word_homoglyphs(tok);
        dst.push_str(&repaired);
        *count += f;
        tok.clear();
    };

    for ch in input.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            token.push(ch);
        } else {
            flush(&mut token, &mut out, &mut fixes);
            out.push(ch);
        }
    }
    flush(&mut token, &mut out, &mut fixes);

    (out, fixes)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokScript {
    UnambigLatin,
    UnambigCyrillic,
    PureHomoglyph,
    Other,
}

/// Conservatively fix 2+ letter pure-homoglyph words (e.g., `. He видаляй` -> `. Не видаляй`)
/// ONLY when anchored by the same unambiguous script in the same sentence without conflict
/// (so `"Cyrillic А, Е, О, Р."` and `"Latin A, E, O, P"` remain untouched).
#[must_use]
pub fn repair_sentence_homoglyph_words(input: &str) -> (String, usize) {
    // Split into alternating `(is_word, text)` slices.
    let mut parts: Vec<(bool, String)> = Vec::new();
    let mut cur = String::new();
    let mut cur_is_word = false;

    for ch in input.chars() {
        let is_w = ch.is_alphanumeric() || ch == '_';
        if cur.is_empty() {
            cur_is_word = is_w;
            cur.push(ch);
        } else if is_w == cur_is_word {
            cur.push(ch);
        } else {
            parts.push((cur_is_word, std::mem::take(&mut cur)));
            cur_is_word = is_w;
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        parts.push((cur_is_word, cur));
    }

    let scripts: Vec<TokScript> = parts
        .iter()
        .map(|(is_w, txt)| {
            if *is_w {
                classify_word_script(txt)
            } else {
                TokScript::Other
            }
        })
        .collect();

    let mut fixes = 0usize;
    for i in 0..parts.len() {
        if !parts[i].0 || scripts[i] != TokScript::PureHomoglyph {
            continue;
        }
        // Only multi-character words (2+ letters) without digits/underscores.
        if parts[i].1.chars().count() < 2 {
            continue;
        }

        let left = nearest_sentence_anchor(&parts, &scripts, i, true);
        let right = nearest_sentence_anchor(&parts, &scripts, i, false);

        // Require non-conflicting unambiguous script agreement within the same sentence:
        // e.g. `(None, Some(Cyr))` at sentence start `. He видаляй` OR `(Some(Cyr), Some(Cyr))`.
        let target_cyr = matches!(
            (left, right),
            (Some(TokScript::UnambigCyrillic), Some(TokScript::UnambigCyrillic))
                | (None, Some(TokScript::UnambigCyrillic))
                | (Some(TokScript::UnambigCyrillic), None)
        );
        let target_lat = matches!(
            (left, right),
            (Some(TokScript::UnambigLatin), Some(TokScript::UnambigLatin))
                | (None, Some(TokScript::UnambigLatin))
                | (Some(TokScript::UnambigLatin), None)
        );

        if target_cyr {
            let converted: String = parts[i]
                .1
                .chars()
                .map(|c| latin_to_cyrillic_twin(c).unwrap_or(c))
                .collect();
            if converted != parts[i].1 {
                fixes += converted
                    .chars()
                    .zip(parts[i].1.chars())
                    .filter(|(a, b)| a != b)
                    .count();
                parts[i].1 = converted;
            }
        } else if target_lat {
            let converted: String = parts[i]
                .1
                .chars()
                .map(|c| cyrillic_to_latin_twin(c).unwrap_or(c))
                .collect();
            if converted != parts[i].1 {
                fixes += converted
                    .chars()
                    .zip(parts[i].1.chars())
                    .filter(|(a, b)| a != b)
                    .count();
                parts[i].1 = converted;
            }
        }
    }

    let mut out = String::with_capacity(input.len());
    for (_, s) in parts {
        out.push_str(&s);
    }
    (out, fixes)
}

fn nearest_sentence_anchor(
    parts: &[(bool, String)],
    scripts: &[TokScript],
    start: usize,
    go_left: bool,
) -> Option<TokScript> {
    let mut idx = start;
    loop {
        idx = if go_left {
            idx.checked_sub(1)?
        } else {
            let next = idx + 1;
            if next >= parts.len() {
                return None;
            }
            next
        };

        let (is_w, ref txt) = parts[idx];
        if !is_w {
            if txt
                .chars()
                .any(|c| matches!(c, '.' | '!' | '?' | ';' | ':' | '—' | '\n' | '«' | '»' | '"'))
            {
                return None;
            }
            continue;
        }
        match scripts[idx] {
            TokScript::UnambigCyrillic => return Some(TokScript::UnambigCyrillic),
            TokScript::UnambigLatin => return Some(TokScript::UnambigLatin),
            TokScript::PureHomoglyph | TokScript::Other => continue,
        }
    }
}

fn classify_word_script(word: &str) -> TokScript {
    if word.chars().any(|c| c.is_ascii_digit() || c == '_') {
        return TokScript::Other;
    }
    let mut has_unambig_cyr = false;
    let mut has_unambig_lat = false;
    let mut has_alpha = false;

    for ch in word.chars() {
        if !ch.is_alphabetic() {
            continue;
        }
        has_alpha = true;
        if is_latin_homoglyph(ch) || is_cyrillic_homoglyph(ch) {
            continue;
        }
        if ('\u{0400}'..='\u{04FF}').contains(&ch) {
            has_unambig_cyr = true;
        } else if ch.is_ascii_alphabetic() || matches!(ch, '\u{00C0}'..='\u{024F}') {
            has_unambig_lat = true;
        }
    }

    if !has_alpha {
        TokScript::Other
    } else if has_unambig_cyr && !has_unambig_lat {
        TokScript::UnambigCyrillic
    } else if has_unambig_lat && !has_unambig_cyr {
        TokScript::UnambigLatin
    } else if !has_unambig_cyr && !has_unambig_lat {
        TokScript::PureHomoglyph
    } else {
        TokScript::Other
    }
}

fn repair_single_word_homoglyphs(word: &str) -> (String, usize) {
    if word.chars().count() < 2 || word.chars().any(|c| c.is_ascii_digit() || c == '_') {
        return (word.to_string(), 0);
    }

    let mut unambig_cyr = 0usize;
    let mut unambig_lat = 0usize;
    let mut lat_homoglyphs = 0usize;
    let mut cyr_homoglyphs = 0usize;

    for ch in word.chars() {
        if is_latin_homoglyph(ch) {
            lat_homoglyphs += 1;
        } else if is_cyrillic_homoglyph(ch) {
            cyr_homoglyphs += 1;
        } else if ('\u{0400}'..='\u{04FF}').contains(&ch) {
            unambig_cyr += 1;
        } else if ch.is_ascii_alphabetic() || matches!(ch, '\u{00C0}'..='\u{024F}') {
            unambig_lat += 1;
        }
    }

    if unambig_cyr >= 1 && unambig_lat == 0 && lat_homoglyphs > 0 {
        let mut out = String::with_capacity(word.len());
        let mut fixes = 0usize;
        for ch in word.chars() {
            if let Some(cyr) = latin_to_cyrillic_twin(ch) {
                out.push(cyr);
                fixes += 1;
            } else {
                out.push(ch);
            }
        }
        return (out, fixes);
    }

    if unambig_lat >= 1 && unambig_cyr == 0 && cyr_homoglyphs > 0 {
        let mut out = String::with_capacity(word.len());
        let mut fixes = 0usize;
        for ch in word.chars() {
            if let Some(lat) = cyrillic_to_latin_twin(ch) {
                out.push(lat);
                fixes += 1;
            } else {
                out.push(ch);
            }
        }
        return (out, fixes);
    }

    (word.to_string(), 0)
}

fn is_latin_homoglyph(c: char) -> bool {
    latin_to_cyrillic_twin(c).is_some()
}

fn is_cyrillic_homoglyph(c: char) -> bool {
    cyrillic_to_latin_twin(c).is_some()
}

fn latin_to_cyrillic_twin(c: char) -> Option<char> {
    match c {
        'A' => Some('А'),
        'B' => Some('В'),
        'C' => Some('С'),
        'E' => Some('Е'),
        'H' => Some('Н'),
        'I' => Some('І'),
        'K' => Some('К'),
        'M' => Some('М'),
        'O' => Some('О'),
        'P' => Some('Р'),
        'T' => Some('Т'),
        'X' => Some('Х'),
        'a' => Some('а'),
        'c' => Some('с'),
        'e' => Some('е'),
        'i' => Some('і'),
        'o' => Some('о'),
        'p' => Some('р'),
        'x' => Some('х'),
        'y' => Some('у'),
        _ => None,
    }
}

fn cyrillic_to_latin_twin(c: char) -> Option<char> {
    match c {
        'А' => Some('A'),
        'В' => Some('B'),
        'С' => Some('C'),
        'Е' => Some('E'),
        'Н' => Some('H'),
        'І' => Some('I'),
        'К' => Some('K'),
        'М' => Some('M'),
        'О' => Some('O'),
        'Р' => Some('P'),
        'Т' => Some('T'),
        'Х' => Some('X'),
        'а' => Some('a'),
        'с' => Some('c'),
        'е' => Some('e'),
        'і' => Some('i'),
        'о' => Some('o'),
        'р' => Some('p'),
        'х' => Some('x'),
        'у' => Some('y'),
        _ => None,
    }
}

fn should_dehyphenate(prev: &str, next: &str) -> bool {
    let Some(without_hyphen) = prev.strip_suffix('-') else {
        return false;
    };
    let Some(next_first) = next.chars().next() else {
        return false;
    };
    if !next_first.is_lowercase() {
        return false;
    }

    let prefix_word = without_hyphen
        .rsplit(|c: char| !c.is_alphabetic())
        .next()
        .unwrap_or("");
    if prefix_word.chars().count() < 2 {
        return false;
    }
    let lower = prefix_word.to_ascii_lowercase();
    !KEEP_HYPHEN_PREFIXES.contains(&lower.as_str())
}

fn starts_with_list_marker(s: &str) -> bool {
    if s.starts_with("- ") || s.starts_with("* ") || s.starts_with("• ") {
        return true;
    }
    let mut chars = s.chars();
    let mut digits = 0usize;
    while let Some(c) = chars.next() {
        if c.is_ascii_digit() {
            digits += 1;
            if digits > 3 {
                return false;
            }
        } else {
            return digits > 0 && matches!(c, '.' | ')') && chars.next() == Some(' ');
        }
    }
    false
}

fn ends_with_sentence_break(s: &str) -> bool {
    matches!(s.chars().last(), Some('.' | '?' | '!' | ':'))
}

/// True when a line opens with a short label like `Svenska: `, `TOTAL: `, or `NOTA: `
/// (excluding URL schemes such as `https://` or `mailto:`).
fn looks_like_field_label(s: &str) -> bool {
    let Some((head, rest)) = s.split_once(": ") else {
        return false;
    };
    if rest.is_empty() || head.is_empty() || head.chars().count() > 24 {
        return false;
    }
    if head.chars().any(char::is_whitespace) || head.contains('/') {
        return false;
    }
    let Some(first) = head.chars().next() else {
        return false;
    };
    let lower = head.to_ascii_lowercase();
    first.is_uppercase()
        && !matches!(lower.as_str(), "http" | "https" | "ftp" | "ftps" | "file" | "mailto")
}

fn estimate_monospace_char_width(block: &[VisualLine], median_h: f32) -> f32 {
    let mut widths: Vec<f32> = block
        .iter()
        .filter_map(|l| {
            let n = l.text.chars().count();
            if n >= 6 {
                Some(((l.right - l.x) / n as f32).clamp(4.0, median_h * 0.85))
            } else {
                None
            }
        })
        .collect();
    if widths.is_empty() {
        return (median_h * 0.55).max(6.0);
    }
    widths.sort_by(f32::total_cmp);
    widths[widths.len() / 2]
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn vline(text: &str, x: f32, right: f32, gap_before: f32) -> VisualLine {
        VisualLine {
            text: text.to_string(),
            x,
            y: 0.0,
            right,
            height: 18.0,
            gap_before,
            cells: vec![(x, right, text.to_string())],
        }
    }

    #[test]
    fn prose_unwraps_soft_lines_dehyphenates_and_fixes_ligatures_and_spacing() {
        let block = vec![
            vline("Fast ofﬂine implemen-", 0.0, 300.0, 0.0),
            vline("tation needs clean ( parsing ) , always .", 0.0, 300.0, 4.0),
            vline("Second paragraph starts here.", 0.0, 220.0, 22.0),
        ];
        let layout = LayoutResult::Blocks {
            blocks: vec![block],
            median_height: 18.0,
        };

        let (text, fixes) = render_and_clean(&layout, ContentMode::Prose, &ParserConfig::default());
        assert_eq!(
            text,
            "Fast offline implementation needs clean (parsing), always.\n\nSecond paragraph starts here."
        );
        assert!(fixes >= 5);
    }

    #[test]
    fn preserves_blank_line_paragraphs_with_inflated_dbnet_boxes() {
        let block = vec![
            vline("Svenska: Sjuksköterskans överenskommelse är ännu inte färdig.", 0.0, 440.0, 0.0),
            vline("Deutsch: Äußerst ungewöhnliche Flüssigkeitsrückstände.", 0.0, 430.0, 10.0),
            vline("Français: Où est passé le deuxième échantillon ?", 0.0, 435.0, 5.0),
            vline("NOTA: ÀÉÈÊËÇÑÜÖ", 0.0, 240.0, 4.5),
        ];
        let layout = LayoutResult::Blocks {
            blocks: vec![block],
            median_height: 25.0,
        };
        let (text, _) = render_and_clean(&layout, ContentMode::Prose, &ParserConfig::default());
        assert_eq!(
            text,
            "Svenska: Sjuksköterskans överenskommelse är ännu inte färdig.\n\nDeutsch: Äußerst ungewöhnliche Flüssigkeitsrückstände.\n\nFrançais: Où est passé le deuxième échantillon?\n\nNOTA: ÀÉÈÊËÇÑÜÖ"
        );
    }

    #[test]
    fn code_mode_preserves_indentation_and_fixes_quotes_dashes_and_hex() {
        let block = vec![
            vline("let mask = 0xFFO1l;", 10.0, 181.0, 0.0),
            vline("let msg = “hello” — 1O24;", 46.0, 271.0, 4.0),
        ];
        let layout = LayoutResult::Blocks {
            blocks: vec![block],
            median_height: 18.0,
        };

        let (text, fixes) = render_and_clean(&layout, ContentMode::Code, &ParserConfig::default());
        assert_eq!(text, "let mask = 0xFF011;\n    let msg = \"hello\" -- 1024;");
        assert!(fixes >= 5);
    }

    #[test]
    fn prose_fixes_oxff_and_sentence_start_cyrillic_he_without_corrupting_citations() {
        let input = "IDs: ABC123, OxFF, Oxford. Latin A, E, O, P. Cyrillic А, Е, О, Р. He видаляй символи.";
        let (step1, f1) = repair_prose_hex_tokens(input);
        let (step2, f2) = repair_sentence_homoglyph_words(&step1);
        assert_eq!(
            step2,
            "IDs: ABC123, 0xFF, Oxford. Latin A, E, O, P. Cyrillic А, Е, О, Р. Не видаляй символи."
        );
        assert_eq!(f1, 1);
        assert_eq!(f2, 2);
    }

    #[test]
    fn table_block_fallback_preserves_rows_instead_of_unwrapping_into_one_line() {
        let block = vec![
            VisualLine {
                text: "Key Value".to_string(),
                x: 10.0,
                y: 10.0,
                right: 120.0,
                height: 16.0,
                gap_before: 0.0,
                cells: vec![
                    (10.0, 50.0, "Key".to_string()),
                    (60.0, 120.0, "Value".to_string()),
                ],
            },
            VisualLine {
                text: "CPU 42%".to_string(),
                x: 10.0,
                y: 34.0,
                right: 120.0,
                height: 16.0,
                gap_before: 8.0,
                cells: vec![
                    (10.0, 50.0, "CPU".to_string()),
                    (60.0, 120.0, "42%".to_string()),
                ],
            },
        ];
        let layout = LayoutResult::Blocks {
            blocks: vec![block],
            median_height: 16.0,
        };
        let (text, _) = render_and_clean(&layout, ContentMode::Table, &ParserConfig::default());
        assert_eq!(text, "Key\tValue\nCPU\t42%");
    }
}