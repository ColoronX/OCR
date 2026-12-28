//! Deterministic URL detection, wrapped-link joining, intra-URL OCR spacing repair,
//! and URL-only extraction (zero hallucinations).

const SCHEMES: &[&str] = &[
    "https://", "http://", "ftps://", "ftp://", "file://", "wss://", "ws://", "mailto:",
    "ssh://", "s3://",
];

const SLASH_SCHEMES: &[&str] = &["https", "http", "ftps", "ftp", "file", "wss", "ws", "ssh", "s3"];

/// Common TLDs accepted for pathless bare domains (e.g., `example.com`, `github.io`),
/// intentionally excluding ambiguous code extensions like `rs`, `py`, `js`, `sh`, `so`, `pl`.
const BARE_DOMAIN_TLDS: &[&str] = &[
    "com", "org", "net", "io", "dev", "app", "ai", "co", "gov", "edu", "me", "tv", "gg", "uk",
    "de", "fr", "se", "ua", "ru", "jp", "cn", "eu", "info", "biz", "xyz", "site", "online",
    "store", "cloud", "tech", "page", "link", "ly", "be", "to", "fm", "it", "nl", "es", "ca",
    "au", "ch", "no", "dk", "fi", "cz", "tr",
];

/// Extensions/TLDs accepted when repairing a space after `.` inside an already-active URL
/// (e.g. `https://example. com`, `https://example.com/index. html`).
const URL_DOT_SUFFIXES: &[&str] = &[
    "com", "org", "net", "io", "dev", "app", "ai", "co", "gov", "edu", "rs", "me", "tv", "gg",
    "uk", "de", "fr", "se", "ua", "ru", "jp", "cn", "eu", "info", "xyz", "html", "htm", "php",
    "asp", "aspx", "jsp", "pdf", "png", "jpg", "jpeg", "gif", "svg", "webp", "json", "xml",
    "txt", "md", "py", "js", "ts", "css", "zip", "gz", "tar", "mp4", "mp3", "csv", "yaml",
    "yml", "toml",
];

/// Strip surrounding prose brackets/quotes and unbalanced trailing punctuation from a URL token,
/// preserving balanced parentheses (e.g. Wikipedia `Rust_(programming_language)`).
#[must_use]
pub fn trim_url_wrappers(raw: &str) -> &str {
    let mut s = raw.trim_start_matches(|c: char| {
        matches!(c, '(' | '[' | '{' | '<' | '"' | '\'' | '«' | '“' | '‘')
    });
    loop {
        let Some(last) = s.chars().last() else {
            break;
        };
        let trim_last = match last {
            '.' | ',' | ';' | ':' | '!' | '"' | '\'' | '»' | '”' | '’' | '>' => true,
            ')' => s.matches(')').count() > s.matches('(').count(),
            ']' => s.matches(']').count() > s.matches('[').count(),
            '}' => s.matches('}').count() > s.matches('{').count(),
            _ => false,
        };
        if trim_last {
            s = &s[..s.len() - last.len_utf8()];
        } else {
            break;
        }
    }
    s
}

/// True when `tok` looks like an explicit, `www.`, `localhost:`, or bare `<host>.<tld>/...` URL.
#[must_use]
pub fn looks_like_url_token(tok: &str) -> bool {
    let s = trim_url_wrappers(tok.trim());
    if s.len() < 4 || s.chars().any(char::is_whitespace) {
        return false;
    }
    if starts_explicit_url(s) || starts_www_url(s) || starts_localhost_url(s) {
        return true;
    }
    starts_bare_domain_url(s) || is_bare_known_domain(s)
}

/// True when the last whitespace-delimited token of `text` looks like a URL (after tolerating
/// spaced schemes like `https: //example.com/`).
#[must_use]
pub fn ends_with_url_token(text: &str) -> bool {
    let (repaired, _) = repair_url_spacing(text);
    let Some(last) = repaired.split_whitespace().last() else {
        return false;
    };
    looks_like_url_token(last) || is_partial_scheme(last)
}

/// True when all non-empty lines appear to be a URL (single or wrapped) rather than source code,
/// preventing `classify_mode` from routing query-parameter URLs (`?a=1&b_c=2`) to `ContentMode::Code`.
#[must_use]
pub fn is_url_only_lines(lines: &[&str]) -> bool {
    let non_empty: Vec<&str> = lines
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if non_empty.is_empty() {
        return false;
    }

    const CODE_PREFIXES: &[&str] = &[
        "fn ", "pub ", "let ", "const ", "struct ", "enum ", "impl ", "use ", "mod ", "def ",
        "class ", "import ", "from ", "return ", "function ", "export ", "#include", "//", "/*",
        "cargo ", "git ",
    ];
    for line in &non_empty {
        if CODE_PREFIXES.iter().any(|p| line.starts_with(p))
            || matches!(line.chars().last(), Some(';' | '{' | '}'))
        {
            return false;
        }
    }

    let (first_repaired, _) = repair_url_spacing(non_empty[0]);
    let first_words: Vec<&str> = first_repaired.split_whitespace().collect();
    if first_words.is_empty() || !looks_like_url_token(first_words[0]) {
        return false;
    }
    if first_words.len() > 2 {
        return false;
    }

    for line in non_empty.iter().skip(1) {
        let (rep, _) = repair_url_spacing(line);
        let words: Vec<&str> = rep.split_whitespace().collect();
        if words.len() > 2 {
            return false;
        }
        if !words.iter().all(|w| is_url_chars_only(w)) {
            return false;
        }
    }

    true
}

/// True when two horizontally adjacent boxes on the same visual line sit across a URL seam
/// and should be joined with `""` instead of `' '`.
#[must_use]
pub fn is_horizontal_url_seam(prev: &str, next: &str) -> bool {
    let prev_trim = prev.trim_end();
    let next_trim = next.trim_start();
    if prev_trim.is_empty() || next_trim.is_empty() {
        return false;
    }
    let Some(prev_tok) = prev_trim.split_whitespace().last() else {
        return false;
    };
    let Some(next_tok) = next_trim.split_whitespace().next() else {
        return false;
    };

    if is_partial_scheme(prev_tok) && (next_tok.starts_with("//") || next_tok.starts_with("://")) {
        return true;
    }

    if is_bare_domain_prefix(prev_tok)
        && (next_tok.starts_with('/')
            || next_tok.starts_with('?')
            || next_tok.starts_with('#')
            || (prev_tok.ends_with('.') && starts_tld_or_path(next_tok)))
    {
        return true;
    }

    if !looks_like_url_token(prev_tok) {
        return false;
    }

    should_merge_url_tokens(prev_tok, next_tok, None, false)
}

/// True when a wrapped line `next` continues an active URL at the end of `prev`
/// and should be joined with `""` (never `' '`, never `\n`, and preserving trailing hyphens).
#[must_use]
pub fn should_join_url_without_space(prev: &str, next: &str, same_paragraph: bool) -> bool {
    let (prev_rep, _) = repair_url_spacing(prev);
    let (next_rep, _) = repair_url_spacing(next);
    let prev_trim = prev_rep.trim_end();
    let next_trim = next_rep.trim_start();
    if prev_trim.is_empty() || next_trim.is_empty() {
        return false;
    }

    if is_horizontal_url_seam(prev_trim, next_trim) {
        return true;
    }

    if !same_paragraph {
        return false;
    }

    let Some(prev_tok) = prev_trim.split_whitespace().last() else {
        return false;
    };
    let Some(next_tok) = next_trim.split_whitespace().next() else {
        return false;
    };

    if !looks_like_url_token(prev_tok)
        || starts_explicit_url(next_tok)
        || starts_www_url(next_tok)
        || starts_bare_domain_url(next_tok)
    {
        return false;
    }

    if matches!(
        next_tok.chars().next(),
        Some('(' | '[' | '{' | '"' | '\'' | '«' | '“' | '‘')
    ) || matches!(next_tok, "-" | "–" | "—" | "|")
    {
        return false;
    }

    // Continuation token explicitly contains URL path/query syntax (e.g. `XcQ&list=PL123`, `src/lib.rs`).
    if is_url_chars_only(next_tok) && has_url_structural_char(next_tok) {
        return true;
    }

    // Long URL wrapping mid-token onto a single gapless continuation fragment
    // (e.g. `https://docs.google.com/document/d/1aBcDeFgHiJk` + `LmNoPqRsTuVw`).
    let single_next_token = !next_trim.chars().any(char::is_whitespace);
    let single_prev_token = !prev_trim.chars().any(char::is_whitespace);
    if single_next_token
        && prev_tok.chars().count() >= 24
        && is_url_chars_only(next_tok)
        && !looks_like_sentence_word(next_tok)
        && (single_prev_token
            || next_tok.chars().any(|c| c.is_ascii_digit())
            || has_internal_case_switch(next_tok))
    {
        return true;
    }

    false
}

/// Conservatively collapse OCR-injected spaces inside active URLs without touching prose
/// or `"URL - Title"` separators.
#[must_use]
pub fn repair_url_spacing(input: &str) -> (String, usize) {
    repair_url_spacing_inner(input, false)
}

/// Apply `f` only to non-URL whitespace-delimited tokens, leaving URL tokens verbatim.
#[must_use]
pub fn map_non_url_segments<F>(input: &str, f: F) -> (String, usize)
where
    F: Fn(&str) -> (String, usize),
{
    let mut out = String::with_capacity(input.len());
    let mut total_fixes = 0usize;
    let mut seg = String::new();
    let mut in_ws = false;

    let flush = |s: &mut String, was_ws: bool, dst: &mut String, count: &mut usize| {
        if s.is_empty() {
            return;
        }
        if was_ws || looks_like_url_token(s) {
            dst.push_str(s);
        } else {
            let (fixed, f_cnt) = f(s);
            dst.push_str(&fixed);
            *count += f_cnt;
        }
        s.clear();
    };

    for ch in input.chars() {
        let is_ws = ch.is_whitespace();
        if seg.is_empty() {
            in_ws = is_ws;
            seg.push(ch);
        } else if is_ws == in_ws {
            seg.push(ch);
        } else {
            flush(&mut seg, in_ws, &mut out, &mut total_fixes);
            in_ws = is_ws;
            seg.push(ch);
        }
    }
    flush(&mut seg, in_ws, &mut out, &mut total_fixes);

    (out, total_fixes)
}

/// Reconstruct and extract only clean URLs from `lines` (each paired with `same_paragraph`).
/// Joins wrapped links without spaces/newlines, repairs common OCR scheme/spacing glitches,
/// and emits one URL per line (falling back to single-line cleaned text if no full URL matched).
#[must_use]
pub fn extract_and_clean_urls(lines: &[(String, bool)]) -> (String, usize) {
    if lines.is_empty() {
        return (String::new(), 0);
    }

    let mut total_fixes = 0usize;
    let mut joined = String::new();

    for (raw_line, same_para) in lines {
        let flat: String = raw_line
            .chars()
            .map(|c| if matches!(c, '\r' | '\n' | '\t') { ' ' } else { c })
            .collect();
        let (typo_fixed, f1) = repair_url_scheme_typos(&flat);
        let (line_clean, f2) = repair_url_spacing_inner(&typo_fixed, true);
        total_fixes += f1 + f2;

        let trimmed = line_clean.trim();
        if trimmed.is_empty() {
            continue;
        }

        if joined.is_empty() {
            joined.push_str(trimmed);
        } else if should_join_url_without_space(&joined, trimmed, *same_para)
            || should_join_url_mode_continuation(&joined, trimmed)
        {
            joined.push_str(trimmed);
            total_fixes += 1;
        } else {
            joined.push(' ');
            joined.push_str(trimmed);
        }
    }

    let (normalized, f3) = repair_url_spacing_inner(&joined, true);
    total_fixes += f3;

    let mut urls: Vec<String> = Vec::new();
    for raw_tok in normalized.split_whitespace() {
        if looks_like_url_token(raw_tok) {
            let trimmed = trim_url_wrappers(raw_tok);
            if trimmed.len() >= 4 {
                let (host_fixed, f_h) = repair_url_host_homoglyphs(trimmed);
                total_fixes += f_h;
                if urls.last().map(String::as_str) != Some(host_fixed.as_str()) {
                    urls.push(host_fixed);
                }
            }
        }
    }

    if !urls.is_empty() {
        return (urls.join("\n"), total_fixes);
    }

    // Fallback when user cropped a partial path/query (e.g. `/api/v2/users?id=1`):
    // keep a single unbroken line with spaces around URL structural delimiters collapsed.
    let (fallback, f_fb) = collapse_delimiter_spaces_fallback(&normalized);
    (fallback, total_fixes + f_fb)
}

fn should_join_url_mode_continuation(joined: &str, next_line: &str) -> bool {
    let Some(prev_tok) = joined.split_whitespace().last() else {
        return false;
    };
    if !looks_like_url_token(prev_tok) {
        return false;
    }
    if next_line.chars().any(char::is_whitespace) {
        return false;
    }
    if starts_explicit_url(next_line)
        || starts_www_url(next_line)
        || starts_bare_domain_url(next_line)
        || is_bare_known_domain(next_line)
    {
        return false;
    }
    is_url_chars_only(next_line)
        && !looks_like_sentence_word(next_line)
        && !matches!(next_line, "-" | "–" | "—" | "|")
}

fn repair_url_spacing_inner(input: &str, aggressive: bool) -> (String, usize) {
    let mut out_lines = Vec::new();
    let mut total_fixes = 0usize;

    for line in input.split('\n') {
        let (step1, f1) = normalize_spaced_schemes(line);
        total_fixes += f1;

        let tokens: Vec<&str> = step1.split_whitespace().collect();
        if tokens.is_empty() {
            out_lines.push(String::new());
            continue;
        }

        let mut merged: Vec<String> = Vec::with_capacity(tokens.len());
        let mut i = 0usize;
        while i < tokens.len() {
            let mut cur = tokens[i].to_string();
            let starts_url = looks_like_url_token(&cur)
                || (is_partial_scheme(&cur)
                    && tokens
                        .get(i + 1)
                        .is_some_and(|n| n.starts_with("//") || n.starts_with("://")))
                || (is_bare_domain_prefix(&cur)
                    && tokens.get(i + 1).is_some_and(|n| {
                        n.starts_with('/')
                            || n.starts_with('?')
                            || (cur.ends_with('.') && starts_tld_or_path(n))
                    }));

            if starts_url {
                while i + 1 < tokens.len() {
                    let next = tokens[i + 1];
                    let after_next = tokens.get(i + 2).copied();
                    if should_merge_url_tokens(&cur, next, after_next, aggressive) {
                        cur.push_str(next);
                        total_fixes += 1;
                        i += 1;
                    } else {
                        break;
                    }
                }
            }

            merged.push(cur);
            i += 1;
        }

        out_lines.push(merged.join(" "));
    }

    (out_lines.join("\n"), total_fixes)
}

fn normalize_spaced_schemes(line: &str) -> (String, usize) {
    let mut s = line.to_string();
    let mut fixes = 0usize;

    for scheme in SLASH_SCHEMES {
        for pat in [
            format!("{scheme} : // "),
            format!("{scheme} : //"),
            format!("{scheme}: // "),
            format!("{scheme}: //"),
            format!("{scheme} :// "),
            format!("{scheme} ://"),
            format!("{scheme}:// "),
        ] {
            let target = format!("{scheme}://");
            while let Some(pos) = find_ascii_case_insensitive(&s, &pat) {
                let end = pos + pat.len();
                // Require the next char to look like a host/path start (not end-of-line).
                if s[end..]
                    .chars()
                    .next()
                    .is_some_and(|c| !c.is_whitespace())
                {
                    let orig_scheme = &s[pos..pos + scheme.len()];
                    let replacement = format!("{orig_scheme}://");
                    s.replace_range(pos..end, &replacement);
                    fixes += 1;
                } else {
                    break;
                }
            }
            let _ = target;
        }
    }

    // `www. example.com` -> `www.example.com` when `www.` is followed by space + host char.
    let mut search_from = 0usize;
    while let Some(rel) = find_ascii_case_insensitive(&s[search_from..], "www. ") {
        let pos = search_from + rel;
        let at_boundary = pos == 0
            || s[..pos]
                .chars()
                .last()
                .is_some_and(|c| !c.is_alphanumeric());
        let after = pos + 5;
        let next_ok = s[after..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric());
        if at_boundary && next_ok {
            let orig = s[pos..pos + 4].to_string();
            s.replace_range(pos..after, &orig);
            fixes += 1;
            search_from = pos + 4;
        } else {
            search_from = after;
        }
    }

    (s, fixes)
}

fn repair_url_scheme_typos(input: &str) -> (String, usize) {
    let mut s = input.to_string();
    let mut fixes = 0usize;

    // Normalize fullwidth colons/slashes adjacent to URL schemes.
    for (from, to) in [("：", ":"), ("／", "/")] {
        if s.contains(from) {
            let lower = s.to_ascii_lowercase();
            if SLASH_SCHEMES.iter().any(|sc| lower.contains(sc)) || lower.contains("mailto") {
                let count = s.matches(from).count();
                s = s.replace(from, to);
                fixes += count;
            }
        }
    }

    // Unambiguous `;` misread for `:` in `http(s);//` and `ftp;//`.
    for scheme in SLASH_SCHEMES {
        let bad = format!("{scheme};//");
        while let Some(pos) = find_ascii_case_insensitive(&s, &bad) {
            let orig_scheme = s[pos..pos + scheme.len()].to_string();
            s.replace_range(pos..pos + bad.len(), &format!("{orig_scheme}://"));
            fixes += 1;
        }
    }

    // Missing second slash: `https:/example.com` -> `https://example.com` (never `file:///`).
    for scheme in ["https", "http", "ftp", "ftps", "ws", "wss"] {
        let pat = format!("{scheme}:/");
        let mut from = 0usize;
        while let Some(rel) = find_ascii_case_insensitive(&s[from..], &pat) {
            let pos = from + rel;
            let after = pos + pat.len();
            let next_ch = s[after..].chars().next();
            if next_ch.is_some_and(|c| c.is_ascii_alphanumeric()) {
                let orig_scheme = s[pos..pos + scheme.len()].to_string();
                s.replace_range(pos..after, &format!("{orig_scheme}://"));
                fixes += 1;
                from = pos + scheme.len() + 3;
            } else {
                from = after;
            }
        }
    }

    (s, fixes)
}

fn should_merge_url_tokens(
    cur: &str,
    next: &str,
    after_next: Option<&str>,
    aggressive: bool,
) -> bool {
    if next.is_empty() {
        return false;
    }
    if matches!(next, "-" | "–" | "—" | "|") {
        return false;
    }
    if matches!(
        next.chars().next(),
        Some('(' | '[' | '{' | '"' | '\'' | '«' | '“' | '‘')
    ) {
        return false;
    }
    // Keep `"https://a.com / https://b.com"` separate when `/` separates two distinct URLs.
    if next == "/" && after_next.is_some_and(|a| starts_explicit_url(a) || starts_www_url(a)) {
        return false;
    }
    // Never merge a brand-new URL onto the previous URL unless it is a query parameter value.
    if (starts_explicit_url(next) || starts_www_url(next))
        && !cur.ends_with(['=', '?', '&'])
    {
        return false;
    }

    if is_partial_scheme(cur) && (next.starts_with("//") || next.starts_with("://")) {
        return true;
    }

    let Some(last) = cur.chars().last() else {
        return false;
    };
    let Some(first) = next.chars().next() else {
        return false;
    };

    if matches!(last, '/' | '?' | '&' | '=' | '#' | '%' | '_' | '~' | '+' | '@')
        && !matches!(first, ')' | ']' | '}' | ',' | ';')
    {
        return true;
    }

    if last == ':'
        && (next.starts_with("//")
            || first.is_ascii_digit()
            || cur.to_ascii_lowercase().starts_with("mailto:"))
    {
        return true;
    }

    if last == '.' && first.is_ascii_alphanumeric() {
        let trimmed_next = trim_url_wrappers(next);
        if has_url_structural_char(next)
            || (is_known_dot_suffix(trimmed_next) && !already_has_complete_host_dot(cur))
        {
            return true;
        }
    }

    if last == '-' && (first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return true;
    }

    if matches!(first, '/' | '?' | '&' | '=' | '#' | '%' | '_') {
        return true;
    }

    if first == ':' && next.chars().nth(1).is_some_and(|c| c.is_ascii_digit()) {
        return true;
    }

    if first == '.' && next.len() >= 3 {
        let rest = trim_url_wrappers(&next[1..]);
        if is_known_dot_suffix(rest) || has_url_structural_char(&next[1..]) {
            return true;
        }
    }

    if first == '-'
        && next.len() > 1
        && next.chars().nth(1).is_some_and(|c| c.is_ascii_alphanumeric())
        && cur.contains('/')
    {
        return true;
    }

    if aggressive
        && is_url_chars_only(next)
        && has_url_structural_char(next)
        && !starts_bare_domain_url(next)
    {
        return true;
    }

    false
}

fn repair_url_host_homoglyphs(url: &str) -> (String, usize) {
    let lower = url.to_ascii_lowercase();
    let host_start = if let Some(pos) = lower.find("://") {
        pos + 3
    } else if lower.starts_with("www.") {
        0
    } else {
        return (url.to_string(), 0);
    };

    let host_end = url[host_start..]
        .find(['/', '?', '#'])
        .map_or(url.len(), |rel| host_start + rel);
    let authority = &url[host_start..host_end];

    let has_cyr_twin = authority.chars().any(|c| cyrillic_to_latin_twin(c).is_some());
    let has_unambig_cyr = authority
        .chars()
        .any(|c| ('\u{0400}'..='\u{04FF}').contains(&c) && cyrillic_to_latin_twin(c).is_none());
    if !has_cyr_twin || has_unambig_cyr {
        return (url.to_string(), 0);
    }

    let mut out = String::with_capacity(url.len());
    out.push_str(&url[..host_start]);
    let mut fixes = 0usize;
    for ch in authority.chars() {
        if let Some(lat) = cyrillic_to_latin_twin(ch) {
            out.push(lat);
            fixes += 1;
        } else {
            out.push(ch);
        }
    }
    out.push_str(&url[host_end..]);
    (out, fixes)
}

fn collapse_delimiter_spaces_fallback(s: &str) -> (String, usize) {
    let tokens: Vec<&str> = s.split_whitespace().collect();
    if tokens.is_empty() {
        return (String::new(), 0);
    }
    let mut out = tokens[0].to_string();
    let mut fixes = 0usize;
    for tok in tokens.iter().skip(1) {
        let prev_delim = out
            .chars()
            .last()
            .is_some_and(|c| matches!(c, '/' | '?' | '&' | '=' | '#' | '%' | '_' | ':'));
        let next_delim = tok
            .chars()
            .next()
            .is_some_and(|c| matches!(c, '/' | '?' | '&' | '=' | '#' | '%' | '_'));
        if prev_delim || next_delim {
            out.push_str(tok);
            fixes += 1;
        } else {
            out.push(' ');
            out.push_str(tok);
        }
    }
    (out, fixes)
}

fn starts_explicit_url(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    SCHEMES.iter().any(|sc| lower.starts_with(sc))
}

fn starts_www_url(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.starts_with("www.")
        && s.get(4..)
            .and_then(|r| r.chars().next())
            .is_some_and(|c| c.is_ascii_alphanumeric())
}

fn starts_localhost_url(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("localhost:") {
        return rest.chars().next().is_some_and(|c| c.is_ascii_digit());
    }
    lower.starts_with("localhost/")
}

fn is_partial_scheme(s: &str) -> bool {
    let lower = s.trim_end_matches(':').to_ascii_lowercase();
    SLASH_SCHEMES.contains(&lower.as_str()) && s.ends_with(':')
}

fn is_bare_domain_prefix(s: &str) -> bool {
    let core = s.trim_end_matches('.');
    if core.len() < 2 || !core.is_ascii() {
        return false;
    }
    let has_dot_or_trailing = s.contains('.');
    has_dot_or_trailing
        && core
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.')
        && core.chars().any(|c| c.is_ascii_alphabetic())
}

fn starts_tld_or_path(s: &str) -> bool {
    if has_url_structural_char(s) {
        let first_seg = s.split(['/', '?', '#']).next().unwrap_or("");
        return is_valid_tld(first_seg);
    }
    is_known_dot_suffix(trim_url_wrappers(s))
}

fn starts_bare_domain_url(s: &str) -> bool {
    let Some(delim_pos) = s.find(['/', '?', '#', ':']) else {
        return false;
    };
    let host = &s[..delim_pos];
    if s.as_bytes()[delim_pos] == b':' {
        // Require port digits after `:` (e.g. `example.com:8080`).
        if !s[delim_pos + 1..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
        {
            return false;
        }
    }
    is_valid_host_with_tld(host, false)
}

fn is_bare_known_domain(s: &str) -> bool {
    is_valid_host_with_tld(s, true)
}

fn is_valid_host_with_tld(host: &str, require_known_tld: bool) -> bool {
    if host.len() < 4 || !host.is_ascii() || !host.contains('.') {
        return false;
    }
    let labels: Vec<&str> = host.split('.').collect();
    if labels.len() < 2 {
        return false;
    }
    for label in &labels {
        if label.is_empty()
            || label.starts_with('-')
            || label.ends_with('-')
            || !label
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-')
        {
            return false;
        }
    }
    let tld = labels[labels.len() - 1];
    if require_known_tld {
        BARE_DOMAIN_TLDS.contains(&tld.to_ascii_lowercase().as_str())
    } else {
        is_valid_tld(tld)
    }
}

fn is_valid_tld(tld: &str) -> bool {
    (2..=12).contains(&tld.len()) && tld.chars().all(|c| c.is_ascii_alphabetic())
}

fn is_known_dot_suffix(s: &str) -> bool {
    URL_DOT_SUFFIXES.contains(&s.to_ascii_lowercase().as_str())
}

fn already_has_complete_host_dot(cur: &str) -> bool {
    let without_dot = cur.trim_end_matches('.');
    let after_scheme = without_dot
        .find("://")
        .map_or(without_dot, |p| &without_dot[p + 3..]);
    if after_scheme.contains('/') {
        return false;
    }
    is_valid_host_with_tld(after_scheme, true)
}

fn has_url_structural_char(s: &str) -> bool {
    s.chars()
        .any(|c| matches!(c, '/' | '?' | '&' | '=' | '#' | '%' | '_' | '~'))
}

fn is_url_chars_only(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            !c.is_whitespace()
                && (c.is_alphanumeric()
                    || matches!(
                        c,
                        '-' | '.' | '_' | '~' | ':' | '/' | '?' | '#' | '[' | ']' | '@' | '!'
                            | '$' | '&' | '\'' | '(' | ')' | '*' | '+' | ',' | ';' | '=' | '%'
                    ))
        })
}

fn looks_like_sentence_word(s: &str) -> bool {
    let trimmed = s.trim_end_matches(['.', '!', '?', ',', ';', ':']);
    let mut chars = trimmed.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_uppercase() && trimmed.chars().count() >= 3 && chars.all(|c| c.is_lowercase())
}

fn has_internal_case_switch(s: &str) -> bool {
    let mut prev_lower = false;
    for c in s.chars() {
        if prev_lower && c.is_uppercase() {
            return true;
        }
        prev_lower = c.is_lowercase();
    }
    false
}

fn find_ascii_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() || nb.len() > hb.len() {
        return None;
    }
    for i in 0..=(hb.len() - nb.len()) {
        if hb[i..i + nb.len()].eq_ignore_ascii_case(nb) {
            return Some(i);
        }
    }
    None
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use ocr_core::{CharScore, OcrOutput, OcrTimings, Quad, Rect, TextLine};

    use super::*;
    use crate::{ContentMode, ParserConfig, parse};

    fn mk_line(text: &str, x: f32, y: f32, w: f32, h: f32) -> TextLine {
        let chars = text
            .chars()
            .map(|c| CharScore {
                ch: c.to_string(),
                confidence: 0.96,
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
            confidence: 0.96,
            chars,
        }
    }

    #[test]
    fn repairs_ocr_spaces_inside_url_without_corrupting_prose_or_title_dash() {
        let (fixed, _) = repair_url_spacing(
            "https: //github. com /PaddlePaddle/ PaddleOCR ?tab = readme-ov-file #L42",
        );
        assert_eq!(
            fixed,
            "https://github.com/PaddlePaddle/PaddleOCR?tab=readme-ov-file#L42"
        );

        let (kept, _) = repair_url_spacing("Visit https://example.com - My Homepage. Next line.");
        assert_eq!(kept, "Visit https://example.com - My Homepage. Next line.");
    }

    #[test]
    fn single_line_mode_joins_wrapped_url_and_preserves_hyphens() {
        let out = OcrOutput {
            lines: vec![
                mk_line("https://example.com/blog/my-cool-", 10.0, 10.0, 320.0, 18.0),
                mk_line("article-2026?a=1&b=2", 10.0, 32.0, 200.0, 18.0),
            ],
            image_width: 400,
            image_height: 80,
            timings: OcrTimings::default(),
        };
        let cfg = ParserConfig {
            mode: ContentMode::SingleLine,
            ..Default::default()
        };
        let doc = parse(&out, &cfg);
        assert_eq!(
            doc.text,
            "https://example.com/blog/my-cool-article-2026?a=1&b=2"
        );
        assert!(!doc.text.contains('\n'));
    }

    #[test]
    fn auto_mode_does_not_classify_query_url_as_code_with_newlines() {
        let out = OcrOutput {
            lines: vec![
                mk_line("https://www.youtube.com/watch?v=dQw4w9Wg", 10.0, 10.0, 360.0, 18.0),
                mk_line("XcQ&list=PL_123&index=4&t=90s", 10.0, 32.0, 260.0, 18.0),
            ],
            image_width: 400,
            image_height: 80,
            timings: OcrTimings::default(),
        };
        let doc = parse(&out, &ParserConfig::default());
        assert_eq!(doc.mode, ContentMode::Prose);
        assert_eq!(
            doc.text,
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL_123&index=4&t=90s"
        );
    }

    #[test]
    fn url_only_mode_extracts_wrapped_links_strips_prose_and_preserves_wiki_parens() {
        let out = OcrOutput {
            lines: vec![
                mk_line("Check docs at", 10.0, 10.0, 120.0, 18.0),
                mk_line("https;//en.wikipedia.org/wiki/Rust_(programming_", 10.0, 32.0, 380.0, 18.0),
                mk_line("language)). Also see", 10.0, 54.0, 180.0, 18.0),
                mk_line("github.com /PaddlePaddle /PaddleOCR/issues/42!", 10.0, 76.0, 360.0, 18.0),
                mk_line("Thanks!", 10.0, 98.0, 70.0, 18.0),
            ],
            image_width: 420,
            image_height: 140,
            timings: OcrTimings::default(),
        };
        let cfg = ParserConfig {
            mode: ContentMode::Url,
            ..Default::default()
        };
        let doc = parse(&out, &cfg);
        assert_eq!(doc.mode, ContentMode::Url);
        assert_eq!(
            doc.text,
            "https://en.wikipedia.org/wiki/Rust_(programming_language)\ngithub.com/PaddlePaddle/PaddleOCR/issues/42"
        );
    }

    #[test]
    fn horizontal_boxes_split_across_url_seam_join_without_space() {
        let out = OcrOutput {
            lines: vec![
                mk_line("https://example.com/", 10.0, 10.0, 150.0, 18.0),
                mk_line("api/v2?foo=bar", 165.0, 10.0, 110.0, 18.0),
            ],
            image_width: 300,
            image_height: 40,
            timings: OcrTimings::default(),
        };
        let cfg = ParserConfig {
            mode: ContentMode::SingleLine,
            ..Default::default()
        };
        let doc = parse(&out, &cfg);
        assert_eq!(doc.text, "https://example.com/api/v2?foo=bar");
    }

    #[test]
    fn repairs_cyrillic_homoglyphs_in_host_without_touching_cyrillic_path() {
        let (res, _) = extract_and_clean_urls(&[(
            "https://ru.wikipеdiа.org/wiki/Москва".to_string(),
            true,
        )]);
        assert_eq!(res, "https://ru.wikipedia.org/wiki/Москва");
    }

    #[test]
    fn does_not_glue_unrelated_title_line_onto_short_url() {
        assert!(!should_join_url_without_space(
            "https://example.com",
            "Welcome",
            true
        ));
    }
}