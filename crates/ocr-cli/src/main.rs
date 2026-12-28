//! CLI test harness, warm latency benchmark, and automated CER/WER/cross-script evaluator.

/// Hint NVIDIA Optimus laptops to expose the discrete GPU for DirectML instead of the iGPU.
#[cfg(windows)]
#[allow(non_upper_case_globals)]
#[unsafe(no_mangle)]
pub static NvOptimusEnablement: u32 = 1;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use ocr_core::{
    ExplicitLang, HdEngine, HdModelId, HdModelPaths, HdTask, LanguageMode, ModelPaths, OcrConfig,
    OcrEngine, OcrOutput,
};
use ocr_parser::{ContentMode, ParsedDocument, ParserConfig};

struct CliArgs {
    image: PathBuf,
    hd: bool,
    hd_model: Option<HdModelId>,
    custom_vl: Option<String>,
    models_dir: PathBuf,
    mode: ContentMode,
    language: LanguageMode,
    explicit_lang: Option<ExplicitLang>,
    markdown_tables: bool,
    no_dark_invert: bool,
    no_upscale: bool,
    no_barcode: bool,
    threads: Option<usize>,
    bench_runs: usize,
    stats: bool,
    raw_boxes: bool,
    eval_truth: Option<PathBuf>,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let Some(args) = parse_args()? else {
        print_usage();
        return Ok(());
    };

    if !args.no_barcode
        && !args.raw_boxes
        && args.eval_truth.is_none()
        && !matches!(args.mode, ContentMode::Table | ContentMode::Raw)
    {
        let rgb = image::open(&args.image)
            .map_err(|e| format!("failed to open {}: {e}", args.image.display()))?
            .to_rgb8();
        let t_bc = Instant::now();
        let codes = ocr_app::barcode::decode_barcodes(&rgb);
        if !codes.is_empty() {
            let joiner = if args.mode == ContentMode::SingleLine {
                " "
            } else {
                "\n"
            };
            let text = codes
                .iter()
                .map(|c| c.text.as_str())
                .collect::<Vec<_>>()
                .join(joiner);
            println!("{text}");
            if args.stats {
                let fmts: Vec<String> = codes
                    .iter()
                    .map(|c| ocr_app::barcode::format_label(c.format))
                    .collect();
                eprintln!(
                    "--- stats ---\nengine: rxing ({}) | image: {}x{} | total={:.1} ms",
                    fmts.join(", "),
                    rgb.width(),
                    rgb.height(),
                    t_bc.elapsed().as_secs_f32() * 1000.0
                );
            }
            return Ok(());
        }
    }

    if args.hd {
        return run_hd(&args);
    }

    let mut ocr_cfg = OcrConfig {
        language: args.language,
        explicit_lang: args.explicit_lang,
        normalize_dark_mode: !args.no_dark_invert,
        upscale_small_crops: !args.no_upscale,
        ..OcrConfig::default()
    };
    if let Some(t) = args.threads {
        ocr_cfg.intra_threads = t;
    }

    let parser_cfg = ParserConfig {
        mode: args.mode,
        markdown_tables: args.markdown_tables,
        ..ParserConfig::default()
    };

    let paths = ModelPaths::from_dir(&args.models_dir);
    let t_load = Instant::now();
    let mut engine = OcrEngine::new(&paths, ocr_cfg).map_err(|e| e.to_string())?;
    let load_ms = t_load.elapsed().as_secs_f32() * 1000.0;

    let rgb = image::open(&args.image)
        .map_err(|e| format!("failed to open {}: {e}", args.image.display()))?
        .to_rgb8();

    let iterations = args.bench_runs.max(1);
    let mut totals_ms = Vec::with_capacity(iterations);
    let mut last_out: Option<OcrOutput> = None;
    let mut last_doc: Option<ParsedDocument> = None;
    let mut last_parse_ms = 0.0_f32;

    for _ in 0..iterations {
        let out = engine.recognize_rgb(&rgb).map_err(|e| e.to_string())?;
        let t_parse = Instant::now();
        let mut doc = ocr_parser::parse(&out, &parser_cfg);
        if args.mode == ContentMode::Table && engine.has_table_model() {
            let (clean_lines, _) = ocr_parser::filter_artifacts(&out.lines, &parser_cfg);
            let filtered_out = OcrOutput {
                lines: clean_lines,
                image_width: out.image_width,
                image_height: out.image_height,
                timings: out.timings,
            };
            if let Ok(Some(tbl)) =
                engine.recognize_table_from_output(&rgb, &filtered_out, args.markdown_tables)
            {
                if ocr_app::pipeline::neural_table_is_usable(
                    &tbl,
                    &doc.text,
                    doc.mode == ContentMode::Table,
                ) {
                    doc.text = tbl;
                    doc.mode = ContentMode::Table;
                }
            }
        }
        let parse_ms = t_parse.elapsed().as_secs_f32() * 1000.0;

        totals_ms.push(out.timings.total_ms + parse_ms);
        last_parse_ms = parse_ms;
        last_out = Some(out);
        last_doc = Some(doc);
    }

    if let (Some(out), Some(doc)) = (last_out, last_doc) {
        println!("{}", doc.text);

        if args.raw_boxes {
            eprintln!("--- raw lines ({}) ---", out.lines.len());
            for (i, line) in out.lines.iter().enumerate() {
                let r = line.quad.bounding_rect();
                let non_ascii: Vec<String> = line
                    .text
                    .chars()
                    .filter(|c| !c.is_ascii())
                    .take(12)
                    .map(|c| format!("{c}(U+{:04X})", c as u32))
                    .collect();
                let cp_suffix = if non_ascii.is_empty() {
                    String::new()
                } else {
                    format!(" | non-ascii: {}", non_ascii.join(" "))
                };
                eprintln!(
                    "[{i:02}] ({:.0},{:.0} {:.0}x{:.0}) conf={:.2} {:?}{cp_suffix}",
                    r.x, r.y, r.width, r.height, line.confidence, line.text
                );
            }
        }

        if args.stats || args.bench_runs > 1 || args.eval_truth.is_some() {
            let t = out.timings;
            let lang_desc = args
                .explicit_lang
                .map_or_else(|| format!("{:?}", args.language), |e| e.name().to_string());
            eprintln!(
                "--- stats ---\nmodel_load: {load_ms:.1} ms | image: {}x{} | lang: {lang_desc} (gpu={} cyr={} table={} ppv3={} doc_ori={} line_ori={}) | mode: {:?} | conf: {:.1}% | lines: {} | dropped: {} | fixes: {}",
                out.image_width,
                out.image_height,
                engine.gpu_backend(),
                engine.has_cyrillic_model(),
                engine.has_table_model(),
                engine.has_pp_structure_v3(),
                engine.has_doc_ori(),
                engine.has_textline_ori(),
                doc.mode,
                doc.mean_confidence * 100.0,
                out.lines.len(),
                doc.dropped_artifacts,
                doc.fixes_applied,
            );
            eprintln!(
                "stage_ms: preprocess={:.1} det={:.1} rec={:.1} parse={:.2} total={:.1}",
                t.preprocess_ms,
                t.detect_ms,
                t.recognize_ms,
                last_parse_ms,
                t.total_ms + last_parse_ms,
            );

            if !doc.low_conf_spans.is_empty() {
                let preview: Vec<String> = doc
                    .low_conf_spans
                    .iter()
                    .take(8)
                    .map(|s| format!("{}({:.0}%)", s.text, s.confidence * 100.0))
                    .collect();
                eprintln!("low_conf_spans: {}", preview.join(", "));
            }

            if args.bench_runs > 1 {
                totals_ms.sort_by(f32::total_cmp);
                let min = totals_ms[0];
                let med = totals_ms[totals_ms.len() / 2];
                let mean = totals_ms.iter().sum::<f32>() / totals_ms.len() as f32;
                eprintln!(
                    "bench ({iterations} warm runs): min={min:.1} ms | median={med:.1} ms | mean={mean:.1} ms"
                );
            }
        }

        if let Some(truth_path) = &args.eval_truth {
            let truth = fs::read_to_string(truth_path)
                .map_err(|e| format!("failed to read ground truth {}: {e}", truth_path.display()))?;
            let raw_m = evaluate_metrics(&truth, &doc.raw_text);
            let final_m = evaluate_metrics(&truth, &doc.text);
            eprintln!("--- regression eval vs {} ---", truth_path.display());
            eprintln!(
                "RAW   : CER={:.2}% | WER={:.2}% | cross_script={} ({:.2}%) | ins={} del={} sub={} | punct={:.1}% | space={:.1}%",
                raw_m.cer * 100.0,
                raw_m.wer * 100.0,
                raw_m.cross_script_subs,
                raw_m.cross_script_rate * 100.0,
                raw_m.insertions,
                raw_m.deletions,
                raw_m.other_subs,
                raw_m.punct_acc * 100.0,
                raw_m.space_acc * 100.0,
            );
            eprintln!(
                "FINAL : CER={:.2}% | WER={:.2}% | cross_script={} ({:.2}%) | ins={} del={} sub={} | punct={:.1}% | space={:.1}%",
                final_m.cer * 100.0,
                final_m.wer * 100.0,
                final_m.cross_script_subs,
                final_m.cross_script_rate * 100.0,
                final_m.insertions,
                final_m.deletions,
                final_m.other_subs,
                final_m.punct_acc * 100.0,
                final_m.space_acc * 100.0,
            );
        }
    }

    Ok(())
}

fn run_hd(args: &CliArgs) -> Result<(), String> {
    let hd_paths = if let Some(ref name) = args.custom_vl {
        HdModelPaths::from_custom(&args.models_dir, name)
            .ok_or_else(|| format!("custom VL model `{name}` not found in models/vlm/custom/{name}/"))?
    } else {
        match args.hd_model {
            Some(id) => HdModelPaths::from_dir_for(&args.models_dir, id),
            None => HdModelPaths::from_dir(&args.models_dir),
        }
    };
    let threads = args.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .clamp(1, 8)
    });
    let mut engine = HdEngine::new(hd_paths, threads).map_err(|e| e.to_string())?;
    let rgb = image::open(&args.image)
        .map_err(|e| format!("failed to open {}: {e}", args.image.display()))?
        .to_rgb8();

    let task = match args.mode {
        ContentMode::Table => HdTask::Table,
        _ => HdTask::Ocr,
    };

    let iterations = args.bench_runs.max(1);
    let mut totals_ms = Vec::with_capacity(iterations);
    let mut last_raw = String::new();
    let mut last_text = String::new();

    for _ in 0..iterations {
        let out = engine.recognize_rgb(&rgb, task).map_err(|e| e.to_string())?;
        totals_ms.push(out.elapsed_ms);
        last_raw = out.text.clone();
        last_text = format_hd_output(&out.text, args.mode, args.markdown_tables);
    }

    println!("{last_text}");

    if args.stats || args.bench_runs > 1 || args.eval_truth.is_some() {
        let last_ms = totals_ms.last().copied().unwrap_or(0.0);
        eprintln!(
            "--- stats ---\nengine: VL {} ({}) | image: {}x{} | mode: {:?} | total={last_ms:.1} ms",
            engine.paths().display_label(),
            engine.selection_key(),
            rgb.width(),
            rgb.height(),
            args.mode
        );
        if args.bench_runs > 1 {
            totals_ms.sort_by(f32::total_cmp);
            let min = totals_ms[0];
            let med = totals_ms[totals_ms.len() / 2];
            let mean = totals_ms.iter().sum::<f32>() / totals_ms.len() as f32;
            eprintln!(
                "bench ({iterations} runs): min={min:.1} ms | median={med:.1} ms | mean={mean:.1} ms"
            );
        }
    }

    if let Some(truth_path) = &args.eval_truth {
        let truth = fs::read_to_string(truth_path)
            .map_err(|e| format!("failed to read ground truth {}: {e}", truth_path.display()))?;
        let raw_m = evaluate_metrics(&truth, &last_raw);
        let final_m = evaluate_metrics(&truth, &last_text);
        eprintln!("--- regression eval vs {} ---", truth_path.display());
        eprintln!(
            "RAW   : CER={:.2}% | WER={:.2}% | cross_script={} ({:.2}%)",
            raw_m.cer * 100.0,
            raw_m.wer * 100.0,
            raw_m.cross_script_subs,
            raw_m.cross_script_rate * 100.0,
        );
        eprintln!(
            "FINAL : CER={:.2}% | WER={:.2}% | cross_script={} ({:.2}%)",
            final_m.cer * 100.0,
            final_m.wer * 100.0,
            final_m.cross_script_subs,
            final_m.cross_script_rate * 100.0,
        );
    }

    Ok(())
}

fn format_hd_output(raw: &str, mode: ContentMode, markdown_tables: bool) -> String {
    match mode {
        ContentMode::Table => ocr_core::hd::format_hd_table(raw, markdown_tables),
        ContentMode::Url => {
            let lines: Vec<(String, bool)> = raw
                .lines()
                .map(|l| (l.trim().to_string(), true))
                .filter(|(l, _)| !l.is_empty())
                .collect();
            ocr_parser::url::extract_and_clean_urls(&lines).0
        }
        ContentMode::SingleLine => {
            let mut out = String::new();
            for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
                let (clean, _) = ocr_parser::url::repair_url_spacing(line);
                if out.is_empty() {
                    out.push_str(&clean);
                } else if ocr_parser::url::should_join_url_without_space(&out, &clean, true) {
                    out.push_str(&clean);
                } else {
                    out.push(' ');
                    out.push_str(&clean);
                }
            }
            ocr_parser::url::repair_url_spacing(&out).0
        }
        _ => raw.trim().to_string(),
    }
}

#[derive(Debug, Clone)]
struct EvalMetrics {
    cer: f32,
    wer: f32,
    cross_script_subs: usize,
    cross_script_rate: f32,
    other_subs: usize,
    insertions: usize,
    deletions: usize,
    punct_acc: f32,
    space_acc: f32,
}

fn evaluate_metrics(truth_raw: &str, pred_raw: &str) -> EvalMetrics {
    let truth_norm = normalize_newlines(truth_raw);
    let pred_norm = normalize_newlines(pred_raw);
    let t_chars: Vec<char> = truth_norm.chars().collect();
    let p_chars: Vec<char> = pred_norm.chars().collect();

    let (ins, del, cross_sub, other_sub) = char_edit_breakdown(&t_chars, &p_chars);
    let total_edits = ins + del + cross_sub + other_sub;
    let denom = t_chars.len().max(1) as f32;

    let t_words: Vec<&str> = truth_norm.split_whitespace().collect();
    let p_words: Vec<&str> = pred_norm.split_whitespace().collect();
    let word_edits = slice_levenshtein(&t_words, &p_words);
    let wer = word_edits as f32 / t_words.len().max(1) as f32;

    let t_punct: Vec<char> = t_chars.iter().copied().filter(|c| is_punct(*c)).collect();
    let p_punct: Vec<char> = p_chars.iter().copied().filter(|c| is_punct(*c)).collect();
    let punct_edits = slice_levenshtein(&t_punct, &p_punct);
    let punct_acc = if t_punct.is_empty() {
        1.0
    } else {
        (1.0 - punct_edits as f32 / t_punct.len() as f32).clamp(0.0, 1.0)
    };

    let t_spaces = t_chars.iter().filter(|c| c.is_whitespace()).count();
    let p_spaces = p_chars.iter().filter(|c| c.is_whitespace()).count();
    let space_acc = if t_spaces == 0 {
        1.0
    } else {
        (1.0 - (t_spaces as isize - p_spaces as isize).unsigned_abs() as f32 / t_spaces as f32)
            .clamp(0.0, 1.0)
    };

    EvalMetrics {
        cer: total_edits as f32 / denom,
        wer,
        cross_script_subs: cross_sub,
        cross_script_rate: cross_sub as f32 / denom,
        other_subs: other_sub,
        insertions: ins,
        deletions: del,
        punct_acc,
        space_acc,
    }
}

fn normalize_newlines(s: &str) -> String {
    s.replace("\r\n", "\n").trim().to_string()
}

fn is_punct(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(
            c,
            '«' | '»' | '—' | '–' | '−' | '“' | '”' | '‘' | '’' | '…' | '№' | '°' | '，' | '。' | '！' | '？' | '；' | '：'
        )
}

fn is_cross_script_pair(a: char, b: char) -> bool {
    let a_lat = a.is_ascii_alphabetic() || matches!(a, '\u{00C0}'..='\u{024F}');
    let b_lat = b.is_ascii_alphabetic() || matches!(b, '\u{00C0}'..='\u{024F}');
    let a_cyr = ('\u{0400}'..='\u{04FF}').contains(&a);
    let b_cyr = ('\u{0400}'..='\u{04FF}').contains(&b);
    (a_lat && b_cyr) || (a_cyr && b_lat)
}

fn char_edit_breakdown(truth: &[char], pred: &[char]) -> (usize, usize, usize, usize) {
    let n = truth.len();
    let m = pred.len();
    let cols = m + 1;
    let mut dp = vec![0usize; (n + 1) * cols];

    for i in 0..=n {
        dp[i * cols] = i;
    }
    for (j, cell) in dp.iter_mut().enumerate().take(m + 1) {
        *cell = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let cost = usize::from(truth[i - 1] != pred[j - 1]);
            let sub = dp[(i - 1) * cols + (j - 1)] + cost;
            let del = dp[(i - 1) * cols + j] + 1;
            let ins = dp[i * cols + (j - 1)] + 1;
            dp[i * cols + j] = sub.min(del).min(ins);
        }
    }

    let (mut i, mut j) = (n, m);
    let (mut ins, mut del, mut cross_sub, mut other_sub) = (0usize, 0usize, 0usize, 0usize);

    while i > 0 || j > 0 {
        let cur = dp[i * cols + j];
        if i > 0 && j > 0 && truth[i - 1] == pred[j - 1] && dp[(i - 1) * cols + (j - 1)] == cur {
            i -= 1;
            j -= 1;
        } else if i > 0 && j > 0 && dp[(i - 1) * cols + (j - 1)] + 1 == cur {
            if is_cross_script_pair(truth[i - 1], pred[j - 1]) {
                cross_sub += 1;
            } else {
                other_sub += 1;
            }
            i -= 1;
            j -= 1;
        } else if i > 0 && dp[(i - 1) * cols + j] + 1 == cur {
            del += 1;
            i -= 1;
        } else {
            ins += 1;
            j -= 1;
        }
    }

    (ins, del, cross_sub, other_sub)
}

fn slice_levenshtein<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];

    for (i, item_a) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, item_b) in b.iter().enumerate() {
            let cost = usize::from(item_a != item_b);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let mut raw = env::args().skip(1);
    let mut image: Option<PathBuf> = None;
    let mut models_dir = PathBuf::from("models");
    let mut mode = ContentMode::Auto;
    let mut language = LanguageMode::LatinCyrillic;
    let mut explicit_lang: Option<ExplicitLang> = None;
    let mut markdown_tables = false;
    let mut no_dark_invert = false;
    let mut no_upscale = false;
    let mut no_barcode = false;
    let mut threads: Option<usize> = None;
    let mut bench_runs: usize = 1;
    let mut hd = false;
    let mut hd_model: Option<HdModelId> = None;
    let mut custom_vl: Option<String> = None;
    let mut stats = false;
    let mut raw_boxes = false;
    let mut eval_truth: Option<PathBuf> = None;

    while let Some(arg) = raw.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "--models" => {
                let val = raw
                    .next()
                    .ok_or_else(|| "--models requires a directory path".to_string())?;
                models_dir = PathBuf::from(val);
            }
            "--mode" => {
                let val = raw
                    .next()
                    .ok_or_else(|| {
                        "--mode requires auto|prose|single-line|url|code|table|raw".to_string()
                    })?;
                mode = parse_mode(&val)?;
            }
            "--lang" => {
                let val = raw
                    .next()
                    .ok_or_else(|| {
                        "--lang requires latin-cyrillic|latin|cyrillic|cjk|<lang>".to_string()
                    })?;
                let (m, exp) = parse_lang(&val)?;
                language = m;
                explicit_lang = exp;
            }
            "--eval" => {
                let val = raw
                    .next()
                    .ok_or_else(|| "--eval requires a ground-truth text file path".to_string())?;
                eval_truth = Some(PathBuf::from(val));
            }
            "--threads" => {
                let val = raw
                    .next()
                    .ok_or_else(|| "--threads requires a positive integer".to_string())?;
                threads = Some(
                    val.parse::<usize>()
                        .map_err(|_| format!("invalid --threads value: {val}"))?,
                );
            }
            "--bench" => {
                let val = raw
                    .next()
                    .ok_or_else(|| "--bench requires a positive integer".to_string())?;
                bench_runs = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --bench value: {val}"))?;
                if bench_runs == 0 {
                    return Err("--bench must be >= 1".to_string());
                }
            }
            "--markdown-tables" => markdown_tables = true,
            "--no-dark-invert" => no_dark_invert = true,
            "--no-upscale" => no_upscale = true,
            "--no-barcode" => no_barcode = true,
            "--hd" | "--vl" => hd = true,
            "--hd-model" | "--vl-model" => {
                let val = raw.next().ok_or_else(|| {
                    "--vl-model requires paddle-vl-1.6-bf16|paddle-vl-1.6-q8|paddle-vl-1.6-q4|glm-ocr-q8|qwen3-vl-2b-q4|qwen3-vl-2b-q8|custom:<name>"
                        .to_string()
                })?;
                hd = true;
                if let Some(name) = val.strip_prefix("custom:") {
                    if name.is_empty() {
                        return Err("--vl-model custom:<name> requires a folder name".to_string());
                    }
                    custom_vl = Some(name.to_string());
                    hd_model = None;
                } else {
                    let parsed = HdModelId::from_key(&val).ok_or_else(|| {
                        format!(
                            "invalid --vl-model `{val}` (expected paddle-vl-1.6-bf16|paddle-vl-1.6-q8|paddle-vl-1.6-q4|glm-ocr-q8|qwen3-vl-2b-q4|qwen3-vl-2b-q8|custom:<name>)"
                        )
                    })?;
                    hd_model = Some(parsed);
                    custom_vl = None;
                }
            }
            "--stats" => stats = true,
            "--raw-boxes" => raw_boxes = true,
            other if other.starts_with('-') => {
                return Err(format!("unknown flag: {other} (run with --help)"));
            }
            path => {
                if image.is_some() {
                    return Err(format!("unexpected extra positional argument: {path}"));
                }
                image = Some(PathBuf::from(path));
            }
        }
    }

    let Some(image) = image else {
        return Ok(None);
    };

    Ok(Some(CliArgs {
        image,
        models_dir,
        mode,
        language,
        explicit_lang,
        markdown_tables,
        no_dark_invert,
        no_upscale,
        no_barcode,
        threads,
        bench_runs,
        hd,
        hd_model,
        custom_vl,
        stats,
        raw_boxes,
        eval_truth,
    }))
}

fn parse_mode(s: &str) -> Result<ContentMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(ContentMode::Auto),
        "prose" => Ok(ContentMode::Prose),
        "single-line" | "singleline" | "1-line" => Ok(ContentMode::SingleLine),
        "url" | "urls" | "link" | "links" => Ok(ContentMode::Url),
        "code" => Ok(ContentMode::Code),
        "table" => Ok(ContentMode::Table),
        "raw" => Ok(ContentMode::Raw),
        other => Err(format!(
            "invalid --mode `{other}` (expected auto|prose|single-line|url|code|table|raw)"
        )),
    }
}

fn parse_lang(s: &str) -> Result<(LanguageMode, Option<ExplicitLang>), String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" | "latin-cyrillic" | "latin/cyrillic" => Ok((LanguageMode::LatinCyrillic, None)),
        "latin" => Ok((LanguageMode::LatinCjk, None)),
        "cyrillic" => Ok((LanguageMode::Cyrillic, None)),
        "cjk" => Ok((LanguageMode::Cjk, None)),
        other => ExplicitLang::from_key(other)
            .map(|e| (e.script_mode(), Some(e)))
            .ok_or_else(|| {
                format!(
                    "invalid --lang `{s}` (expected latin-cyrillic|latin|cyrillic|cjk or language like sv/uk/ru)"
                )
            }),
    }
}

fn print_usage() {
    eprintln!(
        "Usage: ocr-cli <image.(png|jpg|webp)> [options]\n\
         \n\
         Options:\n\
         \x20 --models <dir>         Model bundle dir (default: models)\n\
         \x20 --mode <mode>          auto | prose | single-line | url | code | table | raw\n\
         \x20 --lang <lang>          latin-cyrillic | latin | cyrillic | cjk | sv | uk | ...\n\
         \x20 --eval <truth.txt>     Compute CER, WER, cross-script subs, punct/space accuracy\n\
         \x20 --markdown-tables      Format detected tables as Markdown instead of TSV\n\
         \x20 --threads <N>          ONNX Runtime CPU intra-op threads (default: 1..=4)\n\
         \x20 --bench <N>            Run N warm iterations and print min/median/mean latency\n\
         \x20 --stats                Print stage timings, confidence, and artifact counts\n\
         \x20 --raw-boxes            Print raw detected boxes & non-ASCII Unicode codepoints\n\
         \x20 --vl                   Use installed VL GGUF via models/vlm/ (alias: --hd)\n\
         \x20 --vl-model <id>        Select VL model: paddle-vl-1.6-bf16 | paddle-vl-1.6-q8 | paddle-vl-1.6-q4 | glm-ocr-q8 | qwen3-vl-2b-q4 | qwen3-vl-2b-q8 | custom:<name>\n\
         \x20 --no-dark-invert       Disable dark-background inversion\n\
         \x20 --no-upscale           Disable 2x small-crop SIMD upscaling\n\
         \x20 --no-barcode           Skip automatic QR/DataMatrix/PDF417/1D barcode pre-pass"
    );
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn eval_counts_cross_script_substitutions_and_deletions_accurately() {
        let truth = "At 07:45 中文.";
        let pred = "Аt 07:45 .";
        let m = evaluate_metrics(truth, pred);
        assert_eq!(m.cross_script_subs, 1);
        assert_eq!(m.deletions, 2);
        assert_eq!(m.insertions, 0);
        assert_eq!(m.other_subs, 0);
        assert!((m.punct_acc - 1.0).abs() < 1e-4);
    }
}