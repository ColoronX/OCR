//! Character dictionary loaders (`inference.yml` and plain `dict.txt`),
//! CTC decoding, and whole-word-crop multi-script arbitration.

use std::fs;
use std::path::Path;

use yaml_rust2::{Yaml, YamlLoader};

use crate::{CharScore, ExplicitLang, OcrError};

const OUT_OF_LANG_PRIOR_WEIGHT: f32 = 0.001;

#[derive(Debug, Clone, PartialEq)]
pub struct DecodedToken {
    pub ch: String,
    pub confidence: f32,
}

#[derive(Debug, Clone)]
pub struct CharDict {
    tokens: Vec<String>,
}

impl CharDict {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, OcrError> {
        let path_ref = path.as_ref();
        let is_yaml = path_ref
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("yml") || ext.eq_ignore_ascii_case("yaml"));
        if is_yaml {
            Self::from_inference_yml(path_ref)
        } else {
            Self::from_txt_file(path_ref)
        }
    }

    pub fn from_inference_yml(path: impl AsRef<Path>) -> Result<Self, OcrError> {
        let path_ref = path.as_ref();
        let raw = fs::read_to_string(path_ref).map_err(|source| OcrError::Io {
            path: path_ref.to_path_buf(),
            source,
        })?;
        Self::from_yaml_str(&raw)
    }

    pub fn from_txt_file(path: impl AsRef<Path>) -> Result<Self, OcrError> {
        let path_ref = path.as_ref();
        let raw = fs::read_to_string(path_ref).map_err(|source| OcrError::Io {
            path: path_ref.to_path_buf(),
            source,
        })?;
        Self::from_txt_str(&raw)
    }

    pub fn from_txt_str(txt: &str) -> Result<Self, OcrError> {
        let stripped = txt.strip_prefix('\u{feff}').unwrap_or(txt);
        let mut tokens = Vec::new();
        tokens.push(String::new());

        for line in stripped.split('\n') {
            let entry = line.trim_end_matches('\r');
            if !entry.is_empty() {
                tokens.push(entry.to_string());
            }
        }

        if tokens.len() <= 1 {
            return Err(OcrError::ConfigParse("character dict.txt is empty".into()));
        }

        if tokens.last().map(String::as_str) != Some(" ") {
            tokens.push(" ".to_string());
        }

        Ok(Self { tokens })
    }

    pub fn from_yaml_str(yaml_text: &str) -> Result<Self, OcrError> {
        let stripped = yaml_text.strip_prefix('\u{feff}').unwrap_or(yaml_text);
        let docs = YamlLoader::load_from_str(stripped)
            .map_err(|e| OcrError::ConfigParse(e.to_string()))?;
        let doc = docs
            .first()
            .ok_or_else(|| OcrError::ConfigParse("empty inference.yml".into()))?;

        let post = &doc["PostProcess"];
        let list_node = if let Some(arr) = post["character_dict"].as_vec() {
            arr
        } else if let Some(arr) = doc["character_dict"].as_vec() {
            arr
        } else {
            return Err(OcrError::ConfigParse(
                "missing `PostProcess.character_dict` sequence in inference.yml".into(),
            ));
        };

        let use_space = post["use_space_char"]
            .as_bool()
            .or_else(|| doc["use_space_char"].as_bool())
            .unwrap_or(true);

        let mut tokens = Vec::with_capacity(list_node.len() + 2);
        tokens.push(String::new());

        for item in list_node {
            if let Some(tok) = yaml_token_to_string(item) {
                tokens.push(tok);
            }
        }

        if tokens.len() <= 1 {
            return Err(OcrError::ConfigParse(
                "character_dict in inference.yml is empty".into(),
            ));
        }

        if use_space && tokens.last().map(String::as_str) != Some(" ") {
            tokens.push(" ".to_string());
        }

        Ok(Self { tokens })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.len() <= 1
    }

    #[must_use]
    pub fn token(&self, class_id: usize) -> Option<&str> {
        self.tokens.get(class_id).map(String::as_str)
    }

    #[must_use]
    pub fn decode_ctc_tokens(
        &self,
        row: &[f32],
        time_steps: usize,
        num_classes: usize,
    ) -> Vec<DecodedToken> {
        self.decode_ctc_tokens_with_prior(row, time_steps, num_classes, None)
    }

    #[must_use]
    pub fn decode_ctc_tokens_with_prior(
        &self,
        row: &[f32],
        time_steps: usize,
        num_classes: usize,
        prior: Option<ExplicitLang>,
    ) -> Vec<DecodedToken> {
        if time_steps == 0 || num_classes == 0 || row.len() < time_steps * num_classes {
            return Vec::new();
        }

        // Detect once per line whether the ONNX model already emits Softmax probabilities
        // (avoids scanning 18,708 classes per character in `step_probability` and enables
        // exact O(1) skipping of blank/repeat frames).
        let is_probs = detect_step_is_probs(&row[..num_classes]);
        let mut out: Vec<DecodedToken> = Vec::new();
        let mut prev_idx: usize = 0;

        for t in 0..time_steps {
            let step = &row[t * num_classes..(t + 1) * num_classes];

            // Exact CTC blank fast-skip: if probabilities sum to ~1 and blank > 0.55,
            // no other class in 1..num_classes can beat class 0.
            if is_probs && step[0] > 0.55 {
                prev_idx = 0;
                continue;
            }
            // Exact CTC repeat fast-skip when no explicit language prior is active.
            if is_probs && prior.is_none() && prev_idx != 0 && step[prev_idx] > 0.55 {
                continue;
            }

            let (mut best_idx, mut best_val) = argmax(step);

            if let Some(lang) = prior {
                if best_idx != 0 {
                    if let Some(tok) = self.token(best_idx) {
                        if !token_preferred_for_lang(tok, lang) {
                            let (reranked_idx, reranked_val) =
                                self.rerank_step_with_prior(step, lang);
                            best_idx = reranked_idx;
                            best_val = reranked_val;
                        }
                    }
                }
            }

            if best_idx != 0 && best_idx != prev_idx {
                if let Some(ch) = self.token(best_idx) {
                    let confidence = if is_probs {
                        best_val.clamp(0.0, 1.0)
                    } else {
                        step_probability(step, best_val)
                    };
                    out.push(DecodedToken {
                        ch: ch.to_string(),
                        confidence,
                    });
                }
            }
            prev_idx = best_idx;
        }

        out
    }

    fn rerank_step_with_prior(&self, step: &[f32], lang: ExplicitLang) -> (usize, f32) {
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        let mut sum = 0.0_f32;
        for &v in step {
            min_val = min_val.min(v);
            max_val = max_val.max(v);
            sum += v;
        }
        let is_probs = min_val >= -1e-4 && max_val <= 1.0001 && (0.95..=1.05).contains(&sum);

        let mut best_idx = 0usize;
        let mut best_weighted = f32::NEG_INFINITY;
        let mut best_raw = 0.0_f32;

        for (idx, &val) in step.iter().enumerate() {
            if idx == 0 {
                continue;
            }
            let prob = if is_probs {
                val.max(0.0)
            } else {
                (val - max_val).exp()
            };
            let weight = match self.token(idx) {
                Some(tok) if token_preferred_for_lang(tok, lang) => 1.0,
                _ => OUT_OF_LANG_PRIOR_WEIGHT,
            };
            let score = prob * weight;
            if score > best_weighted {
                best_weighted = score;
                best_idx = idx;
                best_raw = val;
            }
        }
        (best_idx, best_raw)
    }

    /// Decode one line from GPU-side `ArgMax` (`[T]` `i64`) + `ReduceMax` (`[T]` `f32`) outputs.
    #[must_use]
    pub fn decode_ctc_argmax_row(
        &self,
        indices: &[i64],
        scores: &[f32],
        time_steps: usize,
    ) -> Vec<DecodedToken> {
        if time_steps == 0 || indices.len() < time_steps || scores.len() < time_steps {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut prev_idx: usize = 0;

        for t in 0..time_steps {
            let best_idx = usize::try_from(indices[t]).unwrap_or(0);
            if best_idx != 0 && best_idx != prev_idx {
                if let Some(ch) = self.token(best_idx) {
                    out.push(DecodedToken {
                        ch: ch.to_string(),
                        confidence: scores[t].clamp(0.0, 1.0),
                    });
                }
            }
            prev_idx = best_idx;
        }
        out
    }

    /// Decode one line from GPU-side `TopK` (`[T, K]` `i64` indices + `[T, K]` `f32` probabilities),
    /// supporting soft `ExplicitLang` reranking across the top-K candidates.
    #[must_use]
    pub fn decode_ctc_topk_row(
        &self,
        indices: &[i64],
        scores: &[f32],
        time_steps: usize,
        k: usize,
        prior: Option<ExplicitLang>,
    ) -> Vec<DecodedToken> {
        if time_steps == 0 || k == 0 || indices.len() < time_steps * k || scores.len() < time_steps * k
        {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut prev_idx: usize = 0;

        for t in 0..time_steps {
            let base = t * k;
            let mut best_idx = usize::try_from(indices[base]).unwrap_or(0);
            let mut best_score = scores[base];

            if let Some(lang) = prior {
                if best_idx != 0
                    && self
                        .token(best_idx)
                        .is_some_and(|tok| !token_preferred_for_lang(tok, lang))
                {
                    let mut best_weighted = f32::NEG_INFINITY;
                    for j in 0..k {
                        let cand_idx = usize::try_from(indices[base + j]).unwrap_or(0);
                        if cand_idx == 0 {
                            continue;
                        }
                        let prob = scores[base + j].max(0.0);
                        let weight = match self.token(cand_idx) {
                            Some(tok) if token_preferred_for_lang(tok, lang) => 1.0,
                            _ => OUT_OF_LANG_PRIOR_WEIGHT,
                        };
                        let wscore = prob * weight;
                        if wscore > best_weighted {
                            best_weighted = wscore;
                            best_idx = cand_idx;
                            best_score = scores[base + j];
                        }
                    }
                }
            }

            if best_idx != 0 && best_idx != prev_idx {
                if let Some(ch) = self.token(best_idx) {
                    out.push(DecodedToken {
                        ch: ch.to_string(),
                        confidence: best_score.clamp(0.0, 1.0),
                    });
                }
            }
            prev_idx = best_idx;
        }
        out
    }

    #[must_use]
    pub fn decode_ctc_row(
        &self,
        row: &[f32],
        time_steps: usize,
        num_classes: usize,
    ) -> (String, f32, Vec<CharScore>) {
        let tokens = self.decode_ctc_tokens(row, time_steps, num_classes);
        tokens_to_line(&tokens)
    }
}

#[must_use]
pub fn tokens_to_line(tokens: &[DecodedToken]) -> (String, f32, Vec<CharScore>) {
    if tokens.is_empty() {
        return (String::new(), 0.0, Vec::new());
    }

    let mut text = String::new();
    let mut chars = Vec::with_capacity(tokens.len());
    let mut conf_sum = 0.0_f32;

    for tok in tokens {
        text.push_str(&tok.ch);
        conf_sum += tok.confidence;
        chars.push(CharScore {
            ch: tok.ch.clone(),
            confidence: tok.confidence,
        });
    }

    (text, conf_sum / chars.len() as f32, chars)
}

#[must_use]
pub fn should_try_cyrillic_word(multi_tokens: &[DecodedToken]) -> bool {
    if multi_tokens.is_empty() {
        return true;
    }

    let mean_conf = mean_token_conf(multi_tokens);
    let has_glitch = has_primary_glitch(multi_tokens);
    if !has_glitch {
        if count_exclusive_script_chars(multi_tokens) > 0 && mean_conf >= 0.85 {
            return false;
        }
        let has_alpha = multi_tokens
            .iter()
            .any(|t| t.ch.chars().any(char::is_alphabetic));
        if !has_alpha && mean_conf >= 0.70 {
            return false;
        }
    }
    if mean_conf < 0.96 {
        return true;
    }
    if multi_tokens.iter().any(|t| t.confidence < 0.86) {
        return true;
    }
    if has_primary_glitch(multi_tokens) {
        return true;
    }

    is_pure_homoglyph_tokens(multi_tokens)
}

/// True when a full-line primary recognition (`PP-OCRv6_medium`) is cleanly high-confidence
/// and shows no homoglyph, proxy-character, or camelCase Cyrillic-lookalike signals.
#[must_use]
pub fn full_line_primary_is_clean(tokens: &[DecodedToken]) -> bool {
    if tokens.is_empty() {
        return false;
    }
    let mean = mean_token_conf(tokens);
    let min_all_c = tokens
        .iter()
        .map(|t| t.confidence)
        .fold(f32::INFINITY, f32::min);
    let mut saw_alpha = false;
    let mut min_alpha_c = f32::INFINITY;
    for t in tokens {
        if t.ch.chars().any(char::is_alphabetic) {
            saw_alpha = true;
            min_alpha_c = min_alpha_c.min(t.confidence);
        }
    }
    if has_primary_glitch(tokens) || is_pure_homoglyph_tokens(tokens) {
        return false;
    }

    let text: String = tokens.iter().map(|t| t.ch.as_str()).collect();
    if !text.chars().any(char::is_alphanumeric) || text.contains("  ") {
        return false;
    }
    // Pure numeric/date/currency lines with no alphabetic chars or glitches cannot be Cyrillic.
    if !saw_alpha {
        return mean >= 0.80 && min_all_c >= 0.50;
    }

    let mut homoglyph_words = 0usize;
    let mut unambig_latin_words = 0usize;
    for w in text.split_whitespace() {
        if alpha_count(w) < 2 {
            continue;
        }
        if is_pure_homoglyph_str(w) {
            homoglyph_words += 1;
        } else if w.chars().any(is_unambiguous_latin) {
            unambig_latin_words += 1;
        }
    }
    // Only reject for homoglyph words (`He`, `My`, `OK`, `API`, `copy`) when the line lacks
    // a clear majority of unambiguous Latin words—keeps `"He cyTb"` / `"Download He"` guarded
    // while letting normal English sentences stop at Stage 1.
    if homoglyph_words > 0 && (unambig_latin_words < 2 || homoglyph_words >= unambig_latin_words) {
        return false;
    }

    // Clean European-diacritic or CJK lines with no Cyrillic glitch signals skip Stage 2/3.
    let excl = count_exclusive_script_chars(tokens);
    if (excl >= 4 && mean >= 0.72) || (excl >= 2 && mean >= 0.86 && min_alpha_c >= 0.55) {
        return true;
    }

    // Apply the 0.78 floor to alphabetic chars so slightly fuzzy punctuation (`,` / `.` / `:`)
    // does not force clean English sentences through the 63 MB Cyrillic model.
    mean >= 0.93 && min_alpha_c >= 0.78 && min_all_c >= 0.45
}

#[must_use]
pub fn has_primary_glitch(tokens: &[DecodedToken]) -> bool {
    if tokens.iter().any(|t| {
        t.ch.chars()
            .any(|c| matches!(c, 'ï' | 'î' | 'Ï' | 'Î' | 'º' | '°' | '№'))
    }) {
        return true;
    }

    let text: String = tokens.iter().map(|t| t.ch.as_str()).collect();
    text.split_whitespace()
        .any(has_lowercase_to_uppercase_glitch)
}

fn alpha_count(s: &str) -> usize {
    s.chars().filter(|c| c.is_alphabetic()).count()
}

fn is_pure_homoglyph_str(s: &str) -> bool {
    let mut saw_alpha = false;
    for c in s.chars() {
        if c.is_alphabetic() {
            saw_alpha = true;
            if !is_homoglyph_letter(c) {
                return false;
            }
        }
    }
    saw_alpha
}

fn is_url_shaped_word(w: &str) -> bool {
    if !w.is_ascii() {
        return false;
    }
    let lower = w.to_ascii_lowercase();
    if lower.contains("://") || lower.starts_with("www.") {
        return true;
    }
    if let Some(slash) = w.find('/') {
        let host = &w[..slash];
        if host.contains('.') && host.len() >= 4 {
            return true;
        }
    }
    w.contains('?') && w.contains('=')
}

fn has_lowercase_to_uppercase_glitch(w: &str) -> bool {
    if is_url_shaped_word(w) {
        return false;
    }
    let mut prev_lower = false;
    for c in w.chars() {
        if !c.is_alphabetic() {
            prev_lower = false;
            continue;
        }
        // Only flag mid-word capitals that PP-OCRv6 uses as Cyrillic lookalike proxies
        // (avoids triggering Stage 2 Cyrillic on clean camelCase like `JavaScript` or `useState`).
        if prev_lower
            && c.is_uppercase()
            && !matches!(c, 'D' | 'F' | 'G' | 'J' | 'Q' | 'S' | 'U' | 'V' | 'W' | 'Z')
        {
            return true;
        }
        prev_lower = c.is_lowercase();
    }
    false
}

#[must_use]
pub fn count_exclusive_script_chars(tokens: &[DecodedToken]) -> usize {
    tokens
        .iter()
        .filter(|t| t.confidence >= 0.75)
        .flat_map(|t| t.ch.chars())
        .filter(|&c| {
            is_han(c)
                || (matches!(c, '\u{00C0}'..='\u{024F}')
                    && !is_homoglyph_letter(c)
                    && !matches!(c, 'ï' | 'î' | 'Ï' | 'Î'))
        })
        .count()
}

#[must_use]
pub fn count_unambig_cyrillic(tokens: &[DecodedToken]) -> usize {
    tokens
        .iter()
        .flat_map(|t| t.ch.chars())
        .filter(|&c| is_unambiguous_cyrillic(c))
        .count()
}

#[must_use]
pub fn primary_has_exclusive_script(tokens: &[DecodedToken]) -> bool {
    count_exclusive_script_chars(tokens) > 0
}

#[must_use]
pub fn full_line_cyrillic_is_clean(
    primary_tokens: &[DecodedToken],
    cyr_tokens: &[DecodedToken],
) -> bool {
    if cyr_tokens.is_empty() || !has_any_cyrillic(cyr_tokens) {
        return false;
    }
    if tokens_have_franken_word(cyr_tokens) {
        return false;
    }

    let unambig_cyr = count_unambig_cyrillic(cyr_tokens);
    let pri_excl = count_exclusive_script_chars(primary_tokens);

    if pri_excl > 0 && unambig_cyr == 0 {
        return false;
    }
    if pri_excl >= 2 && unambig_cyr >= 2 {
        return false;
    }

    let cyr_mean = mean_token_conf(cyr_tokens);
    let cyr_min = cyr_tokens
        .iter()
        .map(|t| t.confidence)
        .fold(f32::INFINITY, f32::min);
    let primary_mean = mean_token_conf(primary_tokens);

    if pri_excl == 0 {
        cyr_mean >= 0.80
            && cyr_min >= 0.50
            && (unambig_cyr >= 1 || cyr_mean >= primary_mean - 0.04)
    } else {
        unambig_cyr >= 2 && cyr_mean >= 0.85 && cyr_min >= 0.60
    }
}

/// Word-crop arbitration is only worthwhile when a line has a mixed-script intra-word glitch
/// or combines CJK / European diacritics with Cyrillic on the same line.
/// True when a Cyrillic-first recognition is cleanly Cyrillic on its own and does not need
/// a secondary pass through the 90 MB Latin model.
#[must_use]
pub fn standalone_cyrillic_line_is_clean(cyr_tokens: &[DecodedToken]) -> bool {
    if cyr_tokens.is_empty()
        || tokens_have_franken_word(cyr_tokens)
        || has_rare_extended_cyrillic(cyr_tokens)
    {
        return false;
    }
    if count_unambig_cyrillic(cyr_tokens) < 2 {
        return false;
    }
    let mean = mean_token_conf(cyr_tokens);
    let min_c = cyr_tokens
        .iter()
        .map(|t| t.confidence)
        .fold(f32::INFINITY, f32::min);
    mean >= 0.88 && min_c >= 0.68
}

#[must_use]
pub fn should_run_word_arbitration(
    primary_tokens: &[DecodedToken],
    cyr_tokens: &[DecodedToken],
) -> bool {
    let cyr_unambig = count_unambig_cyrillic(cyr_tokens);
    if cyr_unambig == 0 {
        return false;
    }
    let pri_excl = count_exclusive_script_chars(primary_tokens);
    if pri_excl >= 3
        && !has_primary_glitch(primary_tokens)
        && (cyr_unambig <= 2 || has_rare_extended_cyrillic(cyr_tokens))
        && mean_token_conf(cyr_tokens) <= mean_token_conf(primary_tokens) + 0.03
    {
        return false;
    }
    tokens_have_franken_word(cyr_tokens) || pri_excl > 0
}

#[must_use]
pub fn has_franken_word(tokens: &[DecodedToken]) -> bool {
    tokens_have_franken_word(tokens)
}

#[must_use]
pub fn has_any_cyrillic(tokens: &[DecodedToken]) -> bool {
    tokens
        .iter()
        .any(|t| t.ch.chars().any(is_cyrillic_letter))
}

#[derive(Debug, Clone)]
pub struct WordCandidate {
    pub multi: Vec<DecodedToken>,
    pub cyr: Option<Vec<DecodedToken>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScriptHint {
    Neutral,
    Cyrillic,
    LatinOrCjk,
}

#[must_use]
pub fn resolve_line_word_candidates(words: &[WordCandidate]) -> Vec<DecodedToken> {
    if words.is_empty() {
        return Vec::new();
    }

    struct Choice {
        multi_score: f32,
        cyr_score: f32,
        use_cyr: bool,
        strong_anchor: ScriptHint,
        pure_homoglyph: bool,
    }

    let mut choices: Vec<Choice> = Vec::with_capacity(words.len());
    for w in words {
        let Some(cyr) = &w.cyr else {
            let anchor = if tokens_have_unambig_latin_or_han(&w.multi)
                && mean_token_conf(&w.multi) >= 0.82
            {
                ScriptHint::LatinOrCjk
            } else {
                ScriptHint::Neutral
            };
            choices.push(Choice {
                multi_score: 1.0,
                cyr_score: 0.0,
                use_cyr: false,
                strong_anchor: anchor,
                pure_homoglyph: false,
            });
            continue;
        };

        if w.multi.is_empty() {
            let anchor = if tokens_have_unambig_cyrillic(cyr) {
                ScriptHint::Cyrillic
            } else {
                ScriptHint::Neutral
            };
            choices.push(Choice {
                multi_score: 0.0,
                cyr_score: 1.0,
                use_cyr: true,
                strong_anchor: anchor,
                pure_homoglyph: false,
            });
            continue;
        }
        if cyr.is_empty() {
            let anchor = if tokens_have_unambig_latin_or_han(&w.multi) {
                ScriptHint::LatinOrCjk
            } else {
                ScriptHint::Neutral
            };
            choices.push(Choice {
                multi_score: 1.0,
                cyr_score: 0.0,
                use_cyr: false,
                strong_anchor: anchor,
                pure_homoglyph: false,
            });
            continue;
        }

        let multi_score = score_multi_word(&w.multi);
        let cyr_score = score_cyr_word(cyr);
        let use_cyr = cyr_score > multi_score + 0.02;

        let strong_anchor = if use_cyr
            && tokens_have_unambig_cyrillic(cyr)
            && !tokens_have_franken_word(cyr)
            && mean_token_conf(cyr) >= 0.80
        {
            ScriptHint::Cyrillic
        } else if !use_cyr
            && tokens_have_unambig_latin_or_han(&w.multi)
            && mean_token_conf(&w.multi) >= 0.80
        {
            ScriptHint::LatinOrCjk
        } else {
            ScriptHint::Neutral
        };

        let pure_homoglyph =
            is_pure_homoglyph_tokens(&w.multi) && is_pure_homoglyph_tokens(cyr);

        choices.push(Choice {
            multi_score,
            cyr_score,
            use_cyr,
            strong_anchor,
            pure_homoglyph,
        });
    }

    let anchors: Vec<ScriptHint> = choices.iter().map(|c| c.strong_anchor).collect();
    for (i, choice) in choices.iter_mut().enumerate() {
        if !choice.pure_homoglyph {
            continue;
        }
        let left = find_nearest_anchor(&anchors, i, true);
        let right = find_nearest_anchor(&anchors, i, false);
        let near_cyr = left == ScriptHint::Cyrillic || right == ScriptHint::Cyrillic;
        let near_other = left == ScriptHint::LatinOrCjk || right == ScriptHint::LatinOrCjk;

        if near_cyr && !near_other && choice.cyr_score >= 0.72 {
            choice.use_cyr = true;
        } else if near_other && !near_cyr && choice.multi_score >= 0.72 {
            choice.use_cyr = false;
        }
    }

    // Veto isolated short/low-margin Cyrillic word hallucinations inside strongly Latin lines
    // (e.g., French `Où` -> `Ой`, Czech `úpěl` -> `прӗ1`), while keeping `№` and real Cyrillic words.
    let total_cyr_words = choices.iter().filter(|c| c.use_cyr).count();
    let total_lat_anchors = anchors
        .iter()
        .filter(|&&a| a == ScriptHint::LatinOrCjk)
        .count();
    if total_cyr_words == 1 && total_lat_anchors >= 2 {
        for (i, (word, choice)) in words.iter().zip(choices.iter_mut()).enumerate() {
            if !choice.use_cyr {
                continue;
            }
            let Some(cyr) = &word.cyr else {
                continue;
            };
            if cyr.iter().any(|t| t.ch.contains('№')) {
                continue;
            }
            let left = find_nearest_anchor(&anchors, i, true);
            let right = find_nearest_anchor(&anchors, i, false);
            let near_other = left == ScriptHint::LatinOrCjk || right == ScriptHint::LatinOrCjk;
            let near_cyr = left == ScriptHint::Cyrillic || right == ScriptHint::Cyrillic;
            if !near_other || near_cyr {
                continue;
            }
            let cyr_alpha = tokens_alpha_count(cyr);
            let cyr_mean = mean_token_conf(cyr);
            let multi_mean = mean_token_conf(&word.multi);
            if !has_primary_glitch(&word.multi)
                && multi_mean >= 0.65
                && (cyr_alpha <= 3 || cyr_mean < 0.92 || has_rare_extended_cyrillic(cyr))
            {
                choice.use_cyr = false;
            }
        }
    }

    let mut line_tokens: Vec<DecodedToken> = Vec::new();
    for (word, choice) in words.iter().zip(choices) {
        let chosen: &[DecodedToken] = if choice.use_cyr {
            word.cyr.as_deref().unwrap_or(&word.multi)
        } else {
            &word.multi
        };
        let trimmed = trim_whitespace_tokens(chosen);
        if trimmed.is_empty() {
            continue;
        }
        if !line_tokens.is_empty() {
            line_tokens.push(DecodedToken {
                ch: " ".to_string(),
                confidence: 1.0,
            });
        }
        line_tokens.extend(trimmed.iter().cloned());
    }

    line_tokens
}

fn trim_whitespace_tokens(tokens: &[DecodedToken]) -> &[DecodedToken] {
    let start = tokens
        .iter()
        .position(|t| !t.ch.chars().all(char::is_whitespace))
        .unwrap_or(tokens.len());
    let end = tokens
        .iter()
        .rposition(|t| !t.ch.chars().all(char::is_whitespace))
        .map_or(start, |p| p + 1);
    &tokens[start..end]
}

fn find_nearest_anchor(anchors: &[ScriptHint], idx: usize, go_left: bool) -> ScriptHint {
    for step in 1..=3 {
        let pos = if go_left {
            idx.checked_sub(step)
        } else {
            idx.checked_add(step).filter(|&p| p < anchors.len())
        };
        if let Some(p) = pos {
            if anchors[p] != ScriptHint::Neutral {
                return anchors[p];
            }
        }
    }
    ScriptHint::Neutral
}

fn mean_token_conf(tokens: &[DecodedToken]) -> f32 {
    if tokens.is_empty() {
        return 0.0;
    }
    tokens.iter().map(|t| t.confidence).sum::<f32>() / tokens.len() as f32
}

fn score_multi_word(tokens: &[DecodedToken]) -> f32 {
    let base = mean_token_conf(tokens);
    let mut adj = 0.0_f32;
    if has_primary_glitch(tokens) {
        adj -= 0.14;
    } else {
        if tokens.iter().any(|t| t.ch.chars().any(is_han)) && base >= 0.80 {
            adj += 0.12;
        }
        if tokens_have_latin_diacritic(tokens) && base >= 0.80 {
            adj += 0.10;
        }
    }
    base + adj
}

fn score_cyr_word(tokens: &[DecodedToken]) -> f32 {
    let base = mean_token_conf(tokens);
    let mut adj = 0.0_f32;
    if tokens_have_franken_word(tokens) {
        adj -= 0.35;
    } else if tokens_have_unambig_cyrillic(tokens) && base >= 0.72 {
        adj += 0.14;
    }
    if tokens.iter().any(|t| t.ch.contains('№')) && base >= 0.70 {
        adj += 0.14;
    }
    base + adj
}

fn tokens_have_franken_word(tokens: &[DecodedToken]) -> bool {
    let mut has_lat = false;
    let mut has_cyr = false;
    for t in tokens {
        for c in t.ch.chars() {
            if !c.is_alphabetic() {
                if has_lat && has_cyr {
                    return true;
                }
                has_lat = false;
                has_cyr = false;
            } else if is_latin_letter(c) {
                has_lat = true;
            } else if is_cyrillic_letter(c) {
                has_cyr = true;
            }
        }
    }
    has_lat && has_cyr
}

fn tokens_alpha_count(tokens: &[DecodedToken]) -> usize {
    tokens
        .iter()
        .flat_map(|t| t.ch.chars())
        .filter(|c| c.is_alphabetic())
        .count()
}

/// Extended Cyrillic (`U+0460..=U+04FF`, excluding Ukrainian `Ґ`/`ґ`) outside standard
/// Russian/Ukrainian/Belarusian/Serbian/Bulgarian alphabets.
fn has_rare_extended_cyrillic(tokens: &[DecodedToken]) -> bool {
    tokens
        .iter()
        .flat_map(|t| t.ch.chars())
        .any(|c| ('\u{0460}'..='\u{04FF}').contains(&c) && !matches!(c, 'Ґ' | 'ґ'))
}

fn tokens_have_unambig_cyrillic(tokens: &[DecodedToken]) -> bool {
    tokens
        .iter()
        .any(|t| t.ch.chars().any(is_unambiguous_cyrillic))
}

fn tokens_have_unambig_latin_or_han(tokens: &[DecodedToken]) -> bool {
    tokens
        .iter()
        .any(|t| t.ch.chars().any(|c| is_han(c) || is_unambiguous_latin(c)))
}

fn tokens_have_latin_diacritic(tokens: &[DecodedToken]) -> bool {
    tokens.iter().any(|t| {
        t.ch.chars().any(|c| {
            matches!(c, '\u{00C0}'..='\u{024F}')
                && !is_homoglyph_letter(c)
                && !matches!(c, 'ï' | 'î' | 'Ï' | 'Î')
        })
    })
}

fn is_pure_homoglyph_tokens(tokens: &[DecodedToken]) -> bool {
    let mut saw_alpha = false;
    for t in tokens {
        for c in t.ch.chars() {
            if c.is_alphabetic() {
                saw_alpha = true;
                if !is_homoglyph_letter(c) {
                    return false;
                }
            }
        }
    }
    saw_alpha
}

fn is_han(c: char) -> bool {
    matches!(c, '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}')
}

fn is_cyrillic_letter(c: char) -> bool {
    ('\u{0400}'..='\u{04FF}').contains(&c)
}

fn is_latin_letter(c: char) -> bool {
    c.is_ascii_alphabetic() || matches!(c, '\u{00C0}'..='\u{024F}')
}

fn is_homoglyph_letter(c: char) -> bool {
    matches!(
        c,
        'A' | 'B' | 'C' | 'E' | 'H' | 'I' | 'K' | 'M' | 'O' | 'P' | 'T' | 'X'
            | 'a' | 'c' | 'e' | 'i' | 'o' | 'p' | 'x' | 'y'
            | 'А' | 'В' | 'С' | 'Е' | 'Н' | 'І' | 'К' | 'М' | 'О' | 'Р' | 'Т' | 'Х'
            | 'а' | 'с' | 'е' | 'і' | 'о' | 'р' | 'х' | 'у'
    )
}

fn is_unambiguous_cyrillic(c: char) -> bool {
    is_cyrillic_letter(c) && !is_homoglyph_letter(c)
}

fn is_unambiguous_latin(c: char) -> bool {
    is_latin_letter(c) && !is_homoglyph_letter(c)
}

fn yaml_token_to_string(v: &Yaml) -> Option<String> {
    match v {
        Yaml::String(s) => Some(s.clone()),
        Yaml::Integer(i) => Some(i.to_string()),
        Yaml::Real(r) => Some(r.clone()),
        Yaml::Boolean(b) => Some(b.to_string()),
        Yaml::Null => Some(" ".to_string()),
        _ => None,
    }
}

fn detect_step_is_probs(step: &[f32]) -> bool {
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    let mut sum = 0.0_f32;
    for &v in step {
        if v < min_val {
            min_val = v;
        }
        if v > max_val {
            max_val = v;
        }
        sum += v;
    }
    min_val >= -1e-4 && max_val <= 1.0001 && (0.95..=1.05).contains(&sum)
}

fn argmax(slice: &[f32]) -> (usize, f32) {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let mut offset = 0usize;
    for chunk in slice.chunks_exact(8) {
        let mut c_max = chunk[0];
        for &v in &chunk[1..] {
            if v > c_max {
                c_max = v;
            }
        }
        if c_max > best_val {
            for (k, &v) in chunk.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = offset + k;
                }
            }
        }
        offset += 8;
    }
    for (k, &v) in slice[offset..].iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = offset + k;
        }
    }
    (best_idx, best_val)
}

fn step_probability(step: &[f32], best_val: f32) -> f32 {
    if !best_val.is_finite() {
        return 0.0;
    }

    let mut min_val = f32::INFINITY;
    let mut sum = 0.0_f32;
    for &v in step {
        if v < min_val {
            min_val = v;
        }
        sum += v;
    }

    let looks_like_probs =
        min_val >= -1e-4 && best_val <= 1.0001 && (0.95..=1.05).contains(&sum);
    if looks_like_probs {
        return best_val.clamp(0.0, 1.0);
    }

    let denom: f32 = step.iter().map(|&v| (v - best_val).exp()).sum();
    if denom > 0.0 && denom.is_finite() {
        (1.0 / denom).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn token_preferred_for_lang(tok: &str, lang: ExplicitLang) -> bool {
    tok.chars().all(|c| lang.is_preferred_char(c))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn toks(s: &str, conf: f32) -> Vec<DecodedToken> {
        s.chars()
            .map(|c| DecodedToken {
                ch: c.to_string(),
                confidence: conf,
            })
            .collect()
    }

    #[test]
    fn flags_cyrillic_lookalike_he_cytb_and_long_lines_for_verification() {
        assert!(!full_line_primary_is_clean(&toks("He cyTb", 0.99)));
        assert!(!full_line_primary_is_clean(&toks(
            "He cyTb BpeMeHHoro npuBem mup",
            0.99
        )));
        assert!(full_line_primary_is_clean(&toks("Hello world today", 0.98)));
    }

    #[test]
    fn exempts_camelcase_urls_and_identifiers_from_cyrillic_glitch_flag() {
        assert!(full_line_primary_is_clean(&toks(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            0.98
        )));
        assert!(full_line_primary_is_clean(&toks(
            "github.com/PaddlePaddle/PaddleOCR",
            0.98
        )));
        assert!(full_line_primary_is_clean(&toks(
            "JavaScript useState getValue",
            0.97
        )));

        let mut with_fuzzy_punct = toks("Hello world, today.", 0.97);
        for t in &mut with_fuzzy_punct {
            if matches!(t.ch.as_str(), "," | ".") {
                t.confidence = 0.62;
            }
        }
        assert!(full_line_primary_is_clean(&with_fuzzy_punct));
        assert!(full_line_primary_is_clean(&toks("27.11.2026", 0.88)));
    }

    #[test]
    fn allows_hyphenated_mixed_tokens_and_single_stray_diacritic() {
        let cyr = toks("API-ключ не найден", 0.92);
        assert!(!has_franken_word(&cyr));

        let pri_with_stray = toks("API-kljüч He HaugeH", 0.85);
        assert!(full_line_cyrillic_is_clean(&pri_with_stray, &cyr));

        let pri_mixed_eu = toks("LLlBeцuR Sverige åäö", 0.90);
        let cyr_mixed_eu = toks("Швеция Sverige aao", 0.90);
        assert!(!full_line_cyrillic_is_clean(&pri_mixed_eu, &cyr_mixed_eu));
        assert!(should_run_word_arbitration(&pri_mixed_eu, &cyr_mixed_eu));
    }

    #[test]
    fn skips_stage2_for_clean_european_lines_and_vetoes_isolated_cyrillic_islands() {
        assert!(full_line_primary_is_clean(&toks(
            "Svenska: Sjuksköterskans överenskommelse är ännu inte färdig.",
            0.91
        )));
        assert!(full_line_primary_is_clean(&toks(
            "NOTA: ÀÉÈÊËÇÑÜÖAØAŽŠĆŁD",
            0.78
        )));
        assert!(full_line_primary_is_clean(&toks(
            "He went to the store to copy my API key today.",
            0.96
        )));
        assert!(!full_line_primary_is_clean(&toks("Download He", 0.98)));
        assert!(standalone_cyrillic_line_is_clean(&toks(
            "Русский: подъём, объём, съёмка.",
            0.94
        )));
        assert!(!standalone_cyrillic_line_is_clean(&toks("Hello world", 0.98)));
        assert!(!should_try_cyrillic_word(&toks("27.11.2026", 0.85)));

        let pri_cz = toks("Čeština: Příliš žluťoučký kůň úpěl ďábelské ódy.", 0.92);
        let cyr_cz = toks("Cestina: Prilis zlutoucky kun прӗ1 dabelske ody.", 0.88);
        assert!(!should_run_word_arbitration(&pri_cz, &cyr_cz));

        let words = vec![
            WordCandidate { multi: toks("Français:", 0.96), cyr: None },
            WordCandidate { multi: toks("Où", 0.80), cyr: Some(toks("Ой", 0.88)) },
            WordCandidate { multi: toks("est", 0.97), cyr: None },
            WordCandidate { multi: toks("passé", 0.95), cyr: None },
        ];
        let resolved: String = resolve_line_word_candidates(&words)
            .into_iter()
            .map(|t| t.ch)
            .collect();
        assert_eq!(resolved, "Français: Où est passé");
    }

    #[test]
    fn explicit_swedish_prior_resolves_ring_a_over_acute_a() {
        let dict = CharDict::from_txt_str("á\nå\n").unwrap();
        let row = [0.05_f32, 0.52, 0.38, 0.05];
        let sv_toks = dict.decode_ctc_tokens_with_prior(&row, 1, 4, Some(ExplicitLang::Swedish));
        assert_eq!(sv_toks[0].ch, "å");

        let topk_idx = [1_i64, 2, 0, 3];
        let topk_val = [0.52_f32, 0.38, 0.05, 0.05];
        let sv_topk = dict.decode_ctc_topk_row(&topk_idx, &topk_val, 1, 4, Some(ExplicitLang::Swedish));
        assert_eq!(sv_topk[0].ch, "å");
    }

    #[test]
    fn decodes_gpu_argmax_ctc_indices_and_scores_with_blank_collapse() {
        let dict = CharDict::from_txt_str("H\ni\n").unwrap();
        let indices = [0_i64, 1, 1, 0, 2, 2, 0];
        let scores = [0.99_f32, 0.96, 0.95, 0.98, 0.94, 0.93, 0.99];
        let toks = dict.decode_ctc_argmax_row(&indices, &scores, indices.len());
        let text: String = toks.iter().map(|t| t.ch.as_str()).collect();
        assert_eq!(text, "Hi");
        assert!((toks[0].confidence - 0.96).abs() < 1e-4);
        assert!((toks[1].confidence - 0.94).abs() < 1e-4);
    }
}