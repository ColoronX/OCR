//! Managed `llama-server` sidecar backend for `PaddlePaddle/PaddleOCR-VL-1.6-GGUF` (0.9B VLM).
//!
//! Security & reliability invariants:
//! - Binds strictly to `127.0.0.1:<ephemeral-port>` (loopback only, never `0.0.0.0`).
//! - Attached to a Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) so the sidecar
//!   never orphans if the host exits or crashes.
//! - Continuously drains child `stderr` in a bounded ring thread to prevent pipe deadlocks.

use std::fs;
use std::io::{Cursor, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use fast_image_resize::FilterType;
use image::{ImageFormat, RgbImage};
use tracing::debug;

use crate::preprocess;
use crate::OcrError;

pub const HD_MODEL_FILENAME: &str = "PaddleOCR-VL-1.6-GGUF.gguf";
pub const HD_MMPROJ_FILENAME: &str = "PaddleOCR-VL-1.6-GGUF-mmproj.gguf";

const MAX_HD_IMAGE_SIDE: u32 = 2048;
const STARTUP_TIMEOUT: Duration = Duration::from_secs(60);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
const STDERR_CAP_BYTES: usize = 2048;

/// Selectable local GGUF Vision-Language Models served via `models/vlm/bin/llama-server`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HdModelId {
    #[default]
    PaddleVl16Bf16,
    PaddleVl16Q8,
    PaddleVl16Q4,
    Qwen3Vl2bQ4,
    Qwen3Vl2bQ8,
    GlmOcrQ8,
}

impl HdModelId {
    pub const ALL: [Self; 6] = [
        Self::Qwen3Vl2bQ4,
        Self::Qwen3Vl2bQ8,
        Self::PaddleVl16Bf16,
        Self::PaddleVl16Q8,
        Self::PaddleVl16Q4,
        Self::GlmOcrQ8,
    ];

    #[must_use]
    pub fn key(self) -> &'static str {
        match self {
            Self::PaddleVl16Bf16 => "paddle-vl-1.6-bf16",
            Self::PaddleVl16Q8 => "paddle-vl-1.6-q8",
            Self::PaddleVl16Q4 => "paddle-vl-1.6-q4",
            Self::Qwen3Vl2bQ4 => "qwen3-vl-2b-q4",
            Self::Qwen3Vl2bQ8 => "qwen3-vl-2b-q8",
            Self::GlmOcrQ8 => "glm-ocr-q8",
        }
    }

    #[must_use]
    pub fn from_key(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "paddle-vl-1.6-bf16" | "paddle-bf16" | "paddle" | "vl16" | "hd_vl16" => {
                Some(Self::PaddleVl16Bf16)
            }
            "paddle-vl-1.6-q8" | "paddle-q8" | "hd_vl16_q8" => Some(Self::PaddleVl16Q8),
            "paddle-vl-1.6-q4" | "paddle-q4" | "hd_vl16_q4" => Some(Self::PaddleVl16Q4),
            "qwen3-vl-2b-q4" | "qwen3-q4" | "qwen3" | "hd_qwen3_q4" => Some(Self::Qwen3Vl2bQ4),
            "qwen3-vl-2b-q8" | "qwen3-q8" | "hd_qwen3_q8" => Some(Self::Qwen3Vl2bQ8),
            "glm-ocr-q8" | "glm-ocr" | "glm" | "hd_glm_q8" => Some(Self::GlmOcrQ8),
            _ => None,
        }
    }

    #[must_use]
    pub fn short_label(self) -> &'static str {
        match self {
            Self::PaddleVl16Bf16 => "VL-1.6 BF16",
            Self::PaddleVl16Q8 => "VL-1.6 Q8",
            Self::PaddleVl16Q4 => "VL-1.6 Q4",
            Self::Qwen3Vl2bQ4 => "Qwen3-VL Q4",
            Self::Qwen3Vl2bQ8 => "Qwen3-VL Q8",
            Self::GlmOcrQ8 => "GLM-OCR Q8",
        }
    }

    #[must_use]
    pub fn model_filename(self) -> &'static str {
        match self {
            Self::PaddleVl16Bf16 => HD_MODEL_FILENAME,
            Self::PaddleVl16Q8 => "PaddleOCR-VL-1.6-Q8_0.gguf",
            Self::PaddleVl16Q4 => "PaddleOCR-VL-1.6-Q4_K_M.gguf",
            Self::Qwen3Vl2bQ4 => "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
            Self::Qwen3Vl2bQ8 => "Qwen3VL-2B-Instruct-Q8_0.gguf",
            Self::GlmOcrQ8 => "GLM-OCR-Q8_0.gguf",
        }
    }

    #[must_use]
    pub fn mmproj_filename(self) -> &'static str {
        match self {
            Self::PaddleVl16Bf16 | Self::PaddleVl16Q8 | Self::PaddleVl16Q4 => HD_MMPROJ_FILENAME,
            Self::Qwen3Vl2bQ4 | Self::Qwen3Vl2bQ8 => "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
            Self::GlmOcrQ8 => "mmproj-GLM-OCR-Q8_0.gguf",
        }
    }

    #[must_use]
    pub fn chat_template_filename(self) -> Option<&'static str> {
        match self {
            Self::GlmOcrQ8 => Some("glm-ocr-chat-template.jinja"),
            _ => None,
        }
    }

    #[must_use]
    pub fn use_flash_attn(self) -> bool {
        !matches!(self, Self::GlmOcrQ8)
    }

    #[must_use]
    pub fn prompt(self, task: HdTask) -> &'static str {
        match self {
            Self::PaddleVl16Bf16 | Self::PaddleVl16Q8 | Self::PaddleVl16Q4 => task.prompt(),
            Self::GlmOcrQ8 => match task {
                HdTask::Ocr => "Text Recognition:",
                HdTask::Table => "Table Recognition:",
                HdTask::Formula => "Formula Recognition:",
            },
            Self::Qwen3Vl2bQ4 | Self::Qwen3Vl2bQ8 => match task {
                HdTask::Ocr => {
                    "Transcribe all text in this image verbatim, preserving original line breaks, diacritics, scripts, and punctuation. Output only the transcribed text with no commentary or markdown code fences."
                }
                HdTask::Table => {
                    "Extract the table from this image as a clean Markdown table. Output only the table with no commentary."
                }
                HdTask::Formula => {
                    "Transcribe the mathematical formula in this image as clean LaTeX. Output only the formula with no commentary."
                }
            },
        }
    }

    #[must_use]
    pub fn strip_model_wrappers(self, raw: &str) -> String {
        let mut s = raw.trim();
        if matches!(self, Self::GlmOcrQ8) {
            s = s
                .trim_end_matches("<|im_end|>")
                .trim_end_matches("<|endoftext|>")
                .trim();
        }
        if matches!(self, Self::Qwen3Vl2bQ4 | Self::Qwen3Vl2bQ8) && s.starts_with("```") {
            if let Some(first_nl) = s.find('\n') {
                let body = &s[first_nl + 1..];
                if let Some(stripped) = body.strip_suffix("```") {
                    return stripped.trim().to_string();
                }
            }
        }
        s.to_string()
    }
}

/// Prompt & output-stripping family for data-driven VL models defined in `models.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VlPromptPreset {
    Paddle,
    Glm,
    #[default]
    Verbatim,
}

impl VlPromptPreset {
    #[must_use]
    pub fn from_key(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "paddle" => Self::Paddle,
            "glm" => Self::Glm,
            _ => Self::Verbatim,
        }
    }

    #[must_use]
    pub fn prompt(self, task: HdTask) -> &'static str {
        match self {
            Self::Paddle => task.prompt(),
            Self::Glm => match task {
                HdTask::Ocr => "Text Recognition:",
                HdTask::Table => "Table Recognition:",
                HdTask::Formula => "Formula Recognition:",
            },
            Self::Verbatim => match task {
                HdTask::Ocr => {
                    "Transcribe all text in this image verbatim, preserving original line breaks, diacritics, scripts, and punctuation. Output only the transcribed text with no commentary or markdown code fences."
                }
                HdTask::Table => {
                    "Extract the table from this image as a clean Markdown table. Output only the table with no commentary."
                }
                HdTask::Formula => {
                    "Transcribe the mathematical formula in this image as clean LaTeX. Output only the formula with no commentary."
                }
            },
        }
    }

    #[must_use]
    pub fn strip_wrappers(self, raw: &str) -> String {
        let mut s = raw.trim();
        if matches!(self, Self::Glm) {
            s = s
                .trim_end_matches("<|im_end|>")
                .trim_end_matches("<|endoftext|>")
                .trim();
        }
        if matches!(self, Self::Verbatim) && s.starts_with("```") {
            if let Some(first_nl) = s.find('\n') {
                let body = &s[first_nl + 1..];
                if let Some(stripped) = body.strip_suffix("```") {
                    return stripped.trim().to_string();
                }
            }
        }
        s.to_string()
    }
}

/// Task prompt routed to an HD VLM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HdTask {
    #[default]
    Ocr,
    Table,
    Formula,
}

impl HdTask {
    #[must_use]
    pub fn prompt(self) -> &'static str {
        match self {
            Self::Ocr => "OCR:",
            Self::Table => "Table Recognition:",
            Self::Formula => "Formula Recognition:",
        }
    }
}

/// User-supplied GGUF vision model discovered under `models/vlm/custom/<Name>/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomVlModel {
    pub name: String,
    pub model_gguf: PathBuf,
    pub mmproj_gguf: PathBuf,
    pub chat_template: Option<PathBuf>,
    pub custom_prompt: Option<String>,
}

/// Discover all valid custom GGUF VL models inside `models_dir/hd/custom/<Name>/`.
/// Each subfolder needs one model `.gguf` and one `*mmproj*.gguf` (plus optional `.jinja` and `prompt.txt`).
#[must_use]
pub fn discover_custom_vl_models(models_dir: impl AsRef<Path>) -> Vec<CustomVlModel> {
    let custom_root = models_dir.as_ref().join("vlm").join("custom");
    let Ok(entries) = fs::read_dir(&custom_root) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !is_safe_custom_name(name) {
            continue;
        }
        if let Some(spec) = inspect_custom_vl_dir(name, &dir) {
            found.push(spec);
        }
    }
    found.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    found
}

fn is_safe_custom_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains("..")
        && !name.contains('/')
        && !name.contains('\\')
        && !name.starts_with('.')
}

fn inspect_custom_vl_dir(name: &str, dir: &Path) -> Option<CustomVlModel> {
    let entries = fs::read_dir(dir).ok()?;
    let mut model_gguf: Option<PathBuf> = None;
    let mut mmproj_gguf: Option<PathBuf> = None;
    let mut chat_template: Option<PathBuf> = None;

    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let fname = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if fname.ends_with(".gguf") {
            if fname.contains("mmproj") {
                mmproj_gguf = Some(p);
            } else {
                model_gguf = Some(p);
            }
        } else if fname.ends_with(".jinja") {
            chat_template = Some(p);
        }
    }

    let custom_prompt = fs::read_to_string(dir.join("prompt.txt"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    Some(CustomVlModel {
        name: name.to_string(),
        model_gguf: model_gguf?,
        mmproj_gguf: mmproj_gguf?,
        chat_template,
        custom_prompt,
    })
}

/// Filesystem paths and runtime metadata for a `models/vlm/` VLM bundle (`llama-server` + GGUF + mmproj).
#[derive(Debug, Clone)]
pub struct HdModelPaths {
    pub model_id: HdModelId,
    pub key_id: String,
    pub label: String,
    pub custom_name: Option<String>,
    pub custom_prompt: Option<String>,
    pub prompt_preset: VlPromptPreset,
    pub flash_attn: bool,
    pub server_exe: PathBuf,
    pub model_gguf: PathBuf,
    pub mmproj_gguf: PathBuf,
    pub chat_template: Option<PathBuf>,
}

impl HdModelPaths {
    /// Resolve the default VL model, or fall back to any other installed built-in or custom VL model.
    #[must_use]
    pub fn from_dir(models_dir: impl AsRef<Path>) -> Self {
        let root = models_dir.as_ref();
        Self::find_preferred_ready(root, HdModelId::default(), None)
            .unwrap_or_else(|| Self::from_dir_for(root, HdModelId::default()))
    }

    /// Construct data-driven VL paths directly from a `models.json` catalog entry.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_spec(
        models_dir: impl AsRef<Path>,
        key_id: impl Into<String>,
        label: impl Into<String>,
        model_rel: impl AsRef<Path>,
        mmproj_rel: impl AsRef<Path>,
        chat_template_rel: Option<&str>,
        prompt_preset: VlPromptPreset,
        custom_prompt: Option<String>,
        flash_attn: bool,
    ) -> Self {
        let root = models_dir.as_ref();
        let hd_dir = root.join("vlm");
        let server_exe = find_llama_server(&hd_dir);
        let key_str = key_id.into();
        let model_id = HdModelId::from_key(&key_str).unwrap_or_default();
        let chat_template = chat_template_rel
            .map(|rel| root.join(rel))
            .filter(|p| p.is_file());
        Self {
            model_id,
            key_id: key_str,
            label: label.into(),
            custom_name: None,
            custom_prompt,
            prompt_preset,
            flash_attn,
            server_exe,
            model_gguf: root.join(model_rel),
            mmproj_gguf: root.join(mmproj_rel),
            chat_template,
        }
    }

    /// Resolve paths for a specific built-in `HdModelId` inside `models_dir/hd/`.
    #[must_use]
    pub fn from_dir_for(models_dir: impl AsRef<Path>, model_id: HdModelId) -> Self {
        let hd_dir = models_dir.as_ref().join("vlm");
        let server_exe = find_llama_server(&hd_dir);
        let chat_template = model_id
            .chat_template_filename()
            .map(|name| hd_dir.join(name))
            .filter(|p| p.is_file());
        let prompt_preset = match model_id {
            HdModelId::PaddleVl16Bf16 | HdModelId::PaddleVl16Q8 | HdModelId::PaddleVl16Q4 => {
                VlPromptPreset::Paddle
            }
            HdModelId::GlmOcrQ8 => VlPromptPreset::Glm,
            HdModelId::Qwen3Vl2bQ4 | HdModelId::Qwen3Vl2bQ8 => VlPromptPreset::Verbatim,
        };
        Self {
            model_id,
            key_id: model_id.key().to_string(),
            label: model_id.short_label().to_string(),
            custom_name: None,
            custom_prompt: None,
            prompt_preset,
            flash_attn: model_id.use_flash_attn(),
            server_exe,
            model_gguf: hd_dir.join(model_id.model_filename()),
            mmproj_gguf: hd_dir.join(model_id.mmproj_filename()),
            chat_template,
        }
    }

    /// Resolve paths for a custom GGUF VL model in `models_dir/hd/custom/<name>/`.
    #[must_use]
    pub fn from_custom(models_dir: impl AsRef<Path>, name: &str) -> Option<Self> {
        if !is_safe_custom_name(name) {
            return None;
        }
        let hd_dir = models_dir.as_ref().join("vlm");
        let spec = inspect_custom_vl_dir(name, &hd_dir.join("custom").join(name))?;
        let server_exe = find_llama_server(&hd_dir);
        Some(Self {
            model_id: HdModelId::Qwen3Vl2bQ4,
            key_id: format!("custom:{}", spec.name),
            label: spec.name.clone(),
            custom_name: Some(spec.name),
            custom_prompt: spec.custom_prompt,
            prompt_preset: VlPromptPreset::Verbatim,
            flash_attn: true,
            server_exe,
            model_gguf: spec.model_gguf,
            mmproj_gguf: spec.mmproj_gguf,
            chat_template: spec.chat_template,
        })
    }

    /// Return `preferred` if installed, otherwise the first installed built-in or custom VL model.
    #[must_use]
    pub fn find_any_ready(models_dir: impl AsRef<Path>, preferred: HdModelId) -> Option<Self> {
        Self::find_preferred_ready(models_dir, preferred, None)
    }

    /// Prefer `custom_name` (if set & ready), then `preferred`, then any installed built-in or custom VL.
    #[must_use]
    pub fn find_preferred_ready(
        models_dir: impl AsRef<Path>,
        preferred: HdModelId,
        custom_name: Option<&str>,
    ) -> Option<Self> {
        let root = models_dir.as_ref();
        if let Some(name) = custom_name {
            if let Some(c) = Self::from_custom(root, name) {
                if c.is_ready() {
                    return Some(c);
                }
            }
        }
        let pref = Self::from_dir_for(root, preferred);
        if pref.is_ready() {
            return Some(pref);
        }
        for id in HdModelId::ALL {
            if id == preferred {
                continue;
            }
            let cand = Self::from_dir_for(root, id);
            if cand.is_ready() {
                return Some(cand);
            }
        }
        for spec in discover_custom_vl_models(root) {
            if let Some(c) = Self::from_custom(root, &spec.name) {
                if c.is_ready() {
                    return Some(c);
                }
            }
        }
        None
    }

    #[must_use]
    pub fn display_label(&self) -> String {
        if !self.label.is_empty() {
            self.label.clone()
        } else {
            self.custom_name
                .clone()
                .unwrap_or_else(|| self.model_id.short_label().to_string())
        }
    }

    #[must_use]
    pub fn selection_key(&self) -> String {
        if !self.key_id.is_empty() {
            self.key_id.clone()
        } else {
            match &self.custom_name {
                Some(name) => format!("custom:{name}"),
                None => self.model_id.key().to_string(),
            }
        }
    }

    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.server_exe.is_file() && self.model_gguf.is_file() && self.mmproj_gguf.is_file()
    }

    pub fn validate(&self) -> Result<(), OcrError> {
        for path in [&self.server_exe, &self.model_gguf, &self.mmproj_gguf] {
            if !path.is_file() {
                return Err(OcrError::MissingFile(path.clone()));
            }
        }
        Ok(())
    }
}

/// Output from a single HD VLM recognition call.
#[derive(Debug, Clone, PartialEq)]
pub struct HdOutput {
    pub text: String,
    pub elapsed_ms: f32,
}

struct RunningServer {
    child: Child,
    port: u16,
    #[cfg(windows)]
    _job: Option<win_job::JobGuard>,
}

/// Lazy-started, loopback-only `llama-server` manager for `PaddleOCR-VL-1.6-GGUF`.
pub struct HdEngine {
    paths: HdModelPaths,
    threads: usize,
    server: Option<RunningServer>,
    last_used: Instant,
}

impl HdEngine {
    pub fn new(paths: HdModelPaths, threads: usize) -> Result<Self, OcrError> {
        paths.validate()?;
        Ok(Self {
            paths,
            threads: threads.clamp(1, 16),
            server: None,
            last_used: Instant::now(),
        })
    }

    #[must_use]
    pub fn paths(&self) -> &HdModelPaths {
        &self.paths
    }

    #[must_use]
    pub fn model_id(&self) -> HdModelId {
        self.paths.model_id
    }

    #[must_use]
    pub fn selection_key(&self) -> String {
        self.paths.selection_key()
    }

    #[must_use]
    pub fn is_running(&self) -> bool {
        self.server.is_some()
    }

    /// Shut down the sidecar if it has been idle longer than `max_idle`.
    pub fn shutdown_if_idle(&mut self, max_idle: Duration) {
        if self.server.is_some() && self.last_used.elapsed() >= max_idle {
            self.shutdown();
        }
    }

    /// Immediately terminate the `llama-server` child process and release VRAM/RAM.
    pub fn shutdown(&mut self) {
        if let Some(mut srv) = self.server.take() {
            let _ = srv.child.kill();
            let _ = srv.child.wait();
        }
    }

    pub fn recognize_rgb(&mut self, image: &RgbImage, task: HdTask) -> Result<HdOutput, OcrError> {
        let t0 = Instant::now();
        self.ensure_started()?;

        let port = self
            .server
            .as_ref()
            .map(|s| s.port)
            .ok_or_else(|| OcrError::HdBackend("HD server not running".into()))?;

        let png_bytes = encode_resized_png(image)?;
        let b64 = base64_encode(&png_bytes);
        let prompt_preset = self.paths.prompt_preset;
        let prompt_str: &str = match (&self.paths.custom_prompt, task) {
            (Some(p), HdTask::Ocr) => p.as_str(),
            _ => prompt_preset.prompt(task),
        };
        let model_key = json_escape(&self.paths.selection_key());
        let prompt_escaped = json_escape(prompt_str);
        let body = format!(
            concat!(
                r#"{{"model":"{}","temperature":0.0,"repeat_penalty":1.05,"repeat_last_n":64,"max_tokens":2048,"#,
                r#""messages":[{{"role":"user","content":["#,
                r#"{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{}"}}}},"#,
                r#"{{"type":"text","text":"{}"}}"#,
                r#"]}}]}}"#
            ),
            model_key,
            b64,
            prompt_escaped
        );

        let (status, resp_body) = http_post_json(port, "/v1/chat/completions", &body)?;
        self.last_used = Instant::now();

        if status != 200 {
            let snippet: String = resp_body.chars().take(240).collect();
            return Err(OcrError::HdBackend(format!(
                "llama-server returned HTTP {status}: {snippet}"
            )));
        }

        let content = extract_chat_content(&resp_body).ok_or_else(|| {
            let snippet: String = resp_body.chars().take(240).collect();
            OcrError::HdBackend(format!("missing choices[0].message.content: {snippet}"))
        })?;
        let trimmed = prompt_preset.strip_wrappers(&content);
        if has_repetition_loop(&trimmed) {
            return Err(OcrError::HdBackend(
                "degenerate token repetition loop detected".into(),
            ));
        }

        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        debug!(task = ?task, elapsed_ms, chars = trimmed.len(), "HD OCR complete");

        Ok(HdOutput {
            text: trimmed,
            elapsed_ms,
        })
    }

    fn ensure_started(&mut self) -> Result<(), OcrError> {
        if let Some(srv) = &mut self.server {
            match srv.child.try_wait() {
                Ok(None) => return Ok(()),
                Ok(Some(_)) | Err(_) => {
                    self.server = None;
                }
            }
        }

        self.paths.validate()?;
        let port = pick_ephemeral_loopback_port()?;
        let mut cmd = Command::new(&self.paths.server_exe);
        if let Some(dir) = self.paths.server_exe.parent() {
            cmd.current_dir(dir);
        }
        cmd.args([
            "-m",
            &self.paths.model_gguf.to_string_lossy(),
            "--mmproj",
            &self.paths.mmproj_gguf.to_string_lossy(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--temp",
            "0",
            "--ctx-size",
            "8192",
            "--flash-attn",
            if self.paths.flash_attn { "on" } else { "off" },
            "--parallel",
            "1",
            "--no-webui",
            "--threads",
            &self.threads.to_string(),
        ]);
        if let Some(tmpl) = &self.paths.chat_template {
            if tmpl.is_file() {
                cmd.args(["--jinja", "--chat-template-file"])
                    .arg(tmpl);
            }
        }
        cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            if let Some(dir) = self.paths.server_exe.parent() {
                let ld_path = match std::env::var_os("LD_LIBRARY_PATH") {
                    Some(existing) if !existing.is_empty() => {
                        let mut v = dir.as_os_str().to_os_string();
                        v.push(":");
                        v.push(existing);
                        v
                    }
                    _ => dir.as_os_str().to_os_string(),
                };
                cmd.env("LD_LIBRARY_PATH", ld_path);
            }
            // Terminate `llama-server` automatically if the host process crashes (Linux parity with Windows Job Object).
            unsafe {
                cmd.pre_exec(|| {
                    const PR_SET_PDEATHSIG: i32 = 1;
                    const SIGKILL: usize = 9;
                    unsafe extern "C" {
                        fn prctl(
                            option: i32,
                            arg2: usize,
                            arg3: usize,
                            arg4: usize,
                            arg5: usize,
                        ) -> i32;
                    }
                    let _ = prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0);
                    Ok(())
                });
            }
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| OcrError::HdBackend(format!("failed to spawn llama-server: {e}")))?;

        #[cfg(windows)]
        let job = win_job::attach_kill_on_close(&child);

        let stderr_tail = Arc::new(Mutex::new(String::new()));
        if let Some(mut stderr) = child.stderr.take() {
            let sink = Arc::clone(&stderr_tail);
            let _ = thread::Builder::new()
                .name("ocr-hd-stderr".to_string())
                .spawn(move || {
                    let mut buf = [0u8; 1024];
                    while let Ok(n) = stderr.read(&mut buf) {
                        if n == 0 {
                            break;
                        }
                        let chunk = String::from_utf8_lossy(&buf[..n]);
                        if let Ok(mut guard) = sink.lock() {
                            guard.push_str(&chunk);
                            if guard.len() > STDERR_CAP_BYTES {
                                let mut aligned = guard.len() - STDERR_CAP_BYTES;
                                while aligned < guard.len() && !guard.is_char_boundary(aligned) {
                                    aligned += 1;
                                }
                                guard.drain(..aligned);
                            }
                        }
                    }
                });
        }

        let deadline = Instant::now() + STARTUP_TIMEOUT;
        while Instant::now() < deadline {
            if let Ok(Some(status)) = child.try_wait() {
                let tail = stderr_tail
                    .lock()
                    .map(|g| g.trim().to_string())
                    .unwrap_or_default();
                return Err(OcrError::HdBackend(format!(
                    "llama-server exited early ({status}): {tail}"
                )));
            }
            if http_health_ok(port) {
                self.server = Some(RunningServer {
                    child,
                    port,
                    #[cfg(windows)]
                    _job: job,
                });
                self.last_used = Instant::now();
                return Ok(());
            }
            thread::sleep(Duration::from_millis(150));
        }

        let _ = child.kill();
        let _ = child.wait();
        let tail = stderr_tail
            .lock()
            .map(|g| g.trim().to_string())
            .unwrap_or_default();
        Err(OcrError::HdBackend(format!(
            "timed out waiting for llama-server on 127.0.0.1:{port}: {tail}"
        )))
    }
}

impl Drop for HdEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Convert HTML `<table>`, OTSL (`<fcel>`/`<ecel>`/`<nl>`), or Markdown pipe table output from
/// an HD VLM into `(plain_tsv_or_markdown, optional_html_table)` for rich Google Docs/Sheets paste.
#[must_use]
pub fn format_hd_table_with_html(raw: &str, markdown: bool) -> (String, Option<String>) {
    if raw.contains("<fcel>") || raw.contains("<ecel>") {
        let rows = parse_otsl_rows(raw);
        if !rows.is_empty() {
            let html = rows_to_html_table(&rows);
            return (render_table_grid(rows, markdown), Some(html));
        }
    }

    let lower = raw.to_ascii_lowercase();
    if lower.contains("<tr") {
        let plain = crate::table::render_html_table(raw, markdown);
        let html = if lower.contains("<table") {
            raw.trim().to_string()
        } else {
            format!("<table>{}</table>", raw.trim())
        };
        return (plain, Some(html));
    }

    if let Some(rows) = parse_markdown_table_rows(raw) {
        let html = rows_to_html_table(&rows);
        return (render_table_grid(rows, markdown), Some(html));
    }

    (raw.trim().to_string(), None)
}

/// Convert HTML `<table>`, OTSL, or Markdown pipe table output from an HD VLM into clean TSV or Markdown.
#[must_use]
pub fn format_hd_table(raw: &str, markdown: bool) -> String {
    format_hd_table_with_html(raw, markdown).0
}

#[allow(dead_code)]
fn _legacy_html_table_unused(raw: &str, markdown: bool) -> String {
    let lower = raw.to_ascii_lowercase();
    if !lower.contains("<tr") {
        return raw.trim().to_string();
    }

    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut pos = 0usize;

    while let Some(rel_tr) = lower[pos..].find("<tr") {
        let tr_open = pos + rel_tr;
        let Some(rel_gt) = lower[tr_open..].find('>') else {
            break;
        };
        let row_body_start = tr_open + rel_gt + 1;
        let row_body_end = lower[row_body_start..]
            .find("</tr>")
            .map_or(raw.len(), |r| row_body_start + r);

        let mut cells = Vec::new();
        let mut cpos = row_body_start;
        while cpos < row_body_end {
            let next_td = lower[cpos..row_body_end].find("<td");
            let next_th = lower[cpos..row_body_end].find("<th");
            let next_cell = match (next_td, next_th) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            };
            let Some(rel_c) = next_cell else {
                break;
            };
            let tag_start = cpos + rel_c;
            let is_th = lower[tag_start..].starts_with("<th");
            let Some(rel_cgt) = lower[tag_start..row_body_end].find('>') else {
                break;
            };
            let tag_header = &lower[tag_start..tag_start + rel_cgt];
            let colspan = parse_colspan(tag_header);
            let body_start = tag_start + rel_cgt + 1;
            let close_tag = if is_th { "</th>" } else { "</td>" };
            let body_end = lower[body_start..row_body_end]
                .find(close_tag)
                .map_or(row_body_end, |r| body_start + r);

            let text = clean_html_cell(&raw[body_start..body_end]);
            cells.push(text);
            for _ in 1..colspan {
                cells.push(String::new());
            }
            cpos = (body_end + close_tag.len()).min(row_body_end);
        }

        if !cells.is_empty() {
            rows.push(cells);
        }
        pos = (row_body_end + 5).min(raw.len());
    }

    if rows.is_empty() {
        return raw.trim().to_string();
    }

    render_table_grid(rows, markdown)
}

fn parse_otsl_rows(raw: &str) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    for line in raw.split("<nl>") {
        let mut cells: Vec<String> = Vec::new();
        let mut rest = line;
        while let Some((idx, tag_len, is_empty)) = next_otsl_cell_tag(rest) {
            let after = &rest[idx + tag_len..];
            let next_pos = next_otsl_cell_tag(after).map_or(after.len(), |(p, _, _)| p);
            if is_empty {
                cells.push(String::new());
            } else {
                let text = clean_html_cell(&after[..next_pos]);
                cells.push(text);
            }
            rest = &after[next_pos..];
        }
        if !cells.is_empty() {
            rows.push(cells);
        }
    }
    rows
}

/// Parse a Markdown pipe table (`| a | b |\n| --- | --- |\n| c | d |`) into clean rows.
fn parse_markdown_table_rows(raw: &str) -> Option<Vec<Vec<String>>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if !trimmed.contains('|') {
            continue;
        }
        let inner = trimmed
            .strip_prefix('|')
            .unwrap_or(trimmed);
        let inner = inner.strip_suffix('|').unwrap_or(inner);
        let cells: Vec<String> = inner
            .split('|')
            .map(|c| c.trim().replace("\\|", "|"))
            .collect();
        if cells.len() < 2 {
            continue;
        }
        let is_separator = cells.iter().all(|c| {
            let s = c.trim();
            !s.is_empty() && s.chars().all(|ch| matches!(ch, '-' | ':' | ' '))
        });
        if is_separator {
            continue;
        }
        rows.push(cells);
    }
    (rows.len() >= 2).then_some(rows)
}

/// Convert a 2D table grid into clean HTML `<table>` markup for Google Docs/Sheets `CF_HTML` paste.
#[must_use]
pub fn rows_to_html_table(rows: &[Vec<String>]) -> String {
    let num_cols = rows.iter().map(Vec::len).max().unwrap_or(1);
    let mut html = String::from("<table><tbody>");
    for (r_idx, row) in rows.iter().enumerate() {
        html.push_str("<tr>");
        let tag = if r_idx == 0 { "th" } else { "td" };
        for c_idx in 0..num_cols {
            let val = row.get(c_idx).map_or("", String::as_str);
            let escaped = val
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;");
            html.push('<');
            html.push_str(tag);
            html.push('>');
            html.push_str(&escaped);
            html.push_str("</");
            html.push_str(tag);
            html.push('>');
        }
        html.push_str("</tr>");
    }
    html.push_str("</tbody></table>");
    html
}

/// Convert a TSV (`\t`-delimited) or Markdown table string into HTML `<table>` for `CF_HTML` paste.
#[must_use]
pub fn table_text_to_html(text: &str) -> Option<String> {
    if let Some(rows) = parse_markdown_table_rows(text) {
        return Some(rows_to_html_table(&rows));
    }
    let rows: Vec<Vec<String>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split('\t').map(|c| c.trim().to_string()).collect())
        .collect();
    if rows.len() >= 2 && rows.iter().any(|r| r.len() >= 2) {
        Some(rows_to_html_table(&rows))
    } else {
        None
    }
}

fn next_otsl_cell_tag(s: &str) -> Option<(usize, usize, bool)> {
    const TAGS: &[(&str, bool)] = &[
        ("<fcel>", false),
        ("<ecel>", true),
        ("<lcel>", true),
        ("<ucel>", true),
        ("<xcel>", true),
    ];
    TAGS.iter()
        .filter_map(|&(tag, empty)| s.find(tag).map(|pos| (pos, tag.len(), empty)))
        .min_by_key(|&(pos, _, _)| pos)
}

fn render_table_grid(mut rows: Vec<Vec<String>>, markdown: bool) -> String {
    let num_cols = rows.iter().map(Vec::len).max().unwrap_or(1);
    for row in &mut rows {
        row.resize(num_cols, String::new());
    }
    if markdown {
        let mut out = String::new();
        for (i, row) in rows.iter().enumerate() {
            let escaped: Vec<String> = row.iter().map(|c| c.replace('|', "\\|")).collect();
            out.push_str("| ");
            out.push_str(&escaped.join(" | "));
            out.push_str(" |");
            if i + 1 < rows.len() {
                out.push('\n');
            }
            if i == 0 && rows.len() > 1 {
                out.push_str("| ");
                out.push_str(&vec!["---"; num_cols].join(" | "));
                out.push_str(" |\n");
            }
        }
        out
    } else {
        rows.iter()
            .map(|r| r.join("\t"))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn parse_colspan(tag_lower: &str) -> usize {
    let Some(pos) = tag_lower.find("colspan") else {
        return 1;
    };
    let rest = &tag_lower[pos + 7..];
    let digits: String = rest
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<usize>().unwrap_or(1).clamp(1, 16)
}

fn clean_html_cell(cell: &str) -> String {
    let mut stripped = String::with_capacity(cell.len());
    let mut in_tag = false;
    let mut tag_buf = String::new();

    for ch in cell.chars() {
        if ch == '<' {
            in_tag = true;
            tag_buf.clear();
        } else if ch == '>' && in_tag {
            in_tag = false;
            if tag_buf.trim().to_ascii_lowercase().starts_with("br") {
                stripped.push(' ');
            }
        } else if in_tag {
            tag_buf.push(ch);
        } else {
            stripped.push(ch);
        }
    }

    let decoded = stripped
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'");
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn find_llama_server(hd_dir: &Path) -> PathBuf {
    let exe_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };

    let bin_dir = hd_dir.join("bin");
    let direct = bin_dir.join(exe_name);
    if direct.is_file() {
        return direct;
    }

    if let Ok(entries) = fs::read_dir(&bin_dir) {
        for entry in entries.flatten() {
            let candidate = entry.path().join(exe_name);
            if candidate.is_file() {
                return candidate;
            }
        }
    }

    let flat = hd_dir.join(exe_name);
    if flat.is_file() {
        return flat;
    }

    direct
}

fn has_repetition_loop(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 24 {
        return false;
    }

    let mut run_ch = chars[0];
    let mut run_len = 1usize;
    for &c in chars.iter().skip(1) {
        if c == run_ch {
            run_len += 1;
            let limit = if matches!(c, '-' | '=' | '_' | ' ' | '.') {
                80
            } else {
                20
            };
            if run_len >= limit {
                return true;
            }
        } else {
            run_ch = c;
            run_len = 1;
        }
    }

    // Detect repeating 2..=12-character motifs at the tail of generation.
    for period in 2..=12 {
        let needed = period * 10;
        if chars.len() < needed {
            continue;
        }
        let tail = &chars[chars.len() - needed..];
        let unit = &tail[..period];
        if unit.iter().all(|c| matches!(c, '-' | '=' | '_' | ' ' | '|')) {
            continue;
        }
        if tail.chunks_exact(period).all(|chunk| chunk == unit) {
            return true;
        }
    }

    false
}

fn encode_resized_png(image: &RgbImage) -> Result<Vec<u8>, OcrError> {
    let w = image.width();
    let h = image.height();
    let max_dim = w.max(h);
    let owned;
    let src = if max_dim > MAX_HD_IMAGE_SIDE {
        let scale = MAX_HD_IMAGE_SIDE as f32 / max_dim as f32;
        let nw = ((w as f32 * scale).round() as u32).max(1);
        let nh = ((h as f32 * scale).round() as u32).max(1);
        owned = preprocess::resize_rgb(image, nw, nh, FilterType::Bilinear)?;
        &owned
    } else {
        image
    };

    let mut png = Vec::new();
    src.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .map_err(|e| OcrError::Image(format!("PNG encode failed: {e}")))?;
    Ok(png)
}

fn pick_ephemeral_loopback_port() -> Result<u16, OcrError> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| OcrError::HdBackend(format!("failed to pick loopback port: {e}")))?;
    let port = listener
        .local_addr()
        .map_err(|e| OcrError::HdBackend(format!("local_addr failed: {e}")))?
        .port();
    Ok(port)
}

fn http_health_ok(port: u16) -> bool {
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(400)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(400)));
    let req = format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 256];
    match stream.read(&mut buf) {
        Ok(n) if n > 0 => {
            let head = String::from_utf8_lossy(&buf[..n]);
            head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
        }
        _ => false,
    }
}

fn http_post_json(port: u16, path: &str, body: &str) -> Result<(u16, String), OcrError> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| OcrError::HdBackend(format!("connect 127.0.0.1:{port} failed: {e}")))?;
    let _ = stream.set_read_timeout(Some(REQUEST_TIMEOUT));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let header = format!(
        "POST {path} HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(header.as_bytes())
        .and_then(|()| stream.write_all(body.as_bytes()))
        .map_err(|e| OcrError::HdBackend(format!("HTTP write failed: {e}")))?;

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| OcrError::HdBackend(format!("HTTP read failed: {e}")))?;

    let Some(split) = find_subslice(&raw, b"\r\n\r\n") else {
        return Err(OcrError::HdBackend("malformed HTTP response".into()));
    };
    let head_str = String::from_utf8_lossy(&raw[..split]);
    let status = head_str
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);

    let is_chunked = head_str
        .lines()
        .any(|l| l.to_ascii_lowercase().contains("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked"));
    let body_bytes = &raw[split + 4..];
    let decoded = if is_chunked {
        decode_chunked_body(body_bytes)
    } else {
        body_bytes.to_vec()
    };

    Ok((status, String::from_utf8_lossy(&decoded).into_owned()))
}

fn decode_chunked_body(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_crlf) = find_subslice(&raw[pos..], b"\r\n") else {
            break;
        };
        let size_line = String::from_utf8_lossy(&raw[pos..pos + rel_crlf]);
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(size_hex, 16) else {
            break;
        };
        pos += rel_crlf + 2;
        if chunk_len == 0 || pos + chunk_len > raw.len() {
            break;
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len;
        if raw.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 { u32::from(chunk[1]) } else { 0 };
        let b2 = if chunk.len() > 2 { u32::from(chunk[2]) } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Extract `choices[0].message.content` from an OpenAI `/v1/chat/completions` JSON payload.
fn extract_chat_content(json: &str) -> Option<String> {
    let search_start = json
        .find("\"message\"")
        .or_else(|| json.find("\"choices\""))
        .unwrap_or(0);
    let bytes = json.as_bytes();
    let mut i = search_start;

    while let Some(rel) = json[i..].find("\"content\"") {
        let mut p = i + rel + "\"content\"".len();
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        if bytes.get(p) != Some(&b':') {
            i = p;
            continue;
        }
        p += 1;
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        if bytes.get(p) == Some(&b'"') {
            return parse_json_string(&json[p..]);
        }
        i = p;
    }
    None
}

fn parse_json_string(s: &str) -> Option<String> {
    let mut chars = s.chars();
    if chars.next() != Some('"') {
        return None;
    }

    let mut out = String::new();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let code = read_hex4(&mut chars)?;
                    if (0xD800..=0xDBFF).contains(&code) {
                        // UTF-16 surrogate pair (`\uXXXX\uYYYY`).
                        if chars.next() == Some('\\') && chars.next() == Some('u') {
                            let low = read_hex4(&mut chars)?;
                            if (0xDC00..=0xDFFF).contains(&low) {
                                let cp = 0x1_0000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                if let Some(decoded) = char::from_u32(cp) {
                                    out.push(decoded);
                                }
                            }
                        }
                    } else if let Some(decoded) = char::from_u32(u32::from(code)) {
                        out.push(decoded);
                    }
                }
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

fn read_hex4(chars: &mut std::str::Chars<'_>) -> Option<u16> {
    let mut val = 0u16;
    for _ in 0..4 {
        let d = chars.next()?.to_digit(16)? as u16;
        val = (val << 4) | d;
    }
    Some(val)
}

#[cfg(windows)]
mod win_job {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;
    use std::ptr::null;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(security_attrs: *const c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            job: *mut c_void,
            info_class: u32,
            info: *const c_void,
            info_len: u32,
        ) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    pub struct JobGuard {
        handle: *mut c_void,
    }

    unsafe impl Send for JobGuard {}

    impl Drop for JobGuard {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    CloseHandle(self.handle);
                }
            }
        }
    }

    pub fn attach_kill_on_close(child: &Child) -> Option<JobGuard> {
        unsafe {
            let job = CreateJobObjectW(null(), null());
            if job.is_null() {
                return None;
            }
            let mut info: JobObjectExtendedLimitInformation = std::mem::zeroed();
            info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

            let ok_info = SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                (&raw const info).cast(),
                size_of::<JobObjectExtendedLimitInformation>() as u32,
            );
            if ok_info == 0 || AssignProcessToJobObject(job, child.as_raw_handle()) == 0 {
                CloseHandle(job);
                return None;
            }
            Some(JobGuard { handle: job })
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn encodes_base64_rfc4648() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"OpenOCR"), "T3Blbk9DUg==");
    }

    #[test]
    fn extracts_openai_json_content_with_escapes_and_surrogates() {
        let resp = r#"{"choices":[{"index":0,"message":{"role":"assistant","content":"Line 1\n\"quoted\" \u041f\u0440\u0438\u0432\u0435\u0442 \uD83D\uDE80"}}]}"#;
        assert_eq!(
            extract_chat_content(resp).as_deref(),
            Some("Line 1\n\"quoted\" Привет 🚀")
        );
    }

    #[test]
    fn converts_html_table_to_tsv_and_markdown() {
        let html = "<table><tr><th>Name</th><th>Count</th></tr><tr><td>A &amp; B</td><td>42</td></tr></table>";
        assert_eq!(format_hd_table(html, false), "Name\tCount\nA & B\t42");
        assert_eq!(
            format_hd_table(html, true),
            "| Name | Count |\n| --- | --- |\n| A & B | 42 |"
        );

        let otsl = "<fcel>Name<fcel>Count<nl><fcel>Alpha<ecel><nl>";
        assert_eq!(format_hd_table(otsl, false), "Name\tCount\nAlpha\t");
        assert_eq!(
            format_hd_table(otsl, true),
            "| Name | Count |\n| --- | --- |\n| Alpha |  |"
        );

        let md = "| First Name | Age |\n| --- | --- |\n| John | 19 |";
        let (tsv, html_out) = format_hd_table_with_html(md, false);
        assert_eq!(tsv, "First Name\tAge\nJohn\t19");
        assert_eq!(
            html_out.as_deref(),
            Some("<table><tbody><tr><th>First Name</th><th>Age</th></tr><tr><td>John</td><td>19</td></tr></tbody></table>")
        );
    }

    #[test]
    fn decodes_http_chunked_transfer_encoding() {
        let chunked = b"5\r\nHello\r\n6\r\n World\r\n0\r\n\r\n";
        assert_eq!(decode_chunked_body(chunked), b"Hello World");
    }

    #[test]
    fn detects_degenerate_repetition_loops_without_false_positives() {
        assert!(has_repetition_loop(&format!(
            "Русский: подъём.\n{}",
            "∗".repeat(40)
        )));
        assert!(has_repetition_loop(&"ab ".repeat(14)));
        assert!(!has_repetition_loop(
            "Українська: Ґудзик, віддзеркалення. --- 1 049,95 €"
        ));
    }

    #[test]
    fn parses_hd_model_ids_and_strips_qwen_code_fences() {
        assert_eq!(HdModelId::from_key("qwen3-vl-2b-q4"), Some(HdModelId::Qwen3Vl2bQ4));
        assert_eq!(HdModelId::from_key("glm-ocr"), Some(HdModelId::GlmOcrQ8));
        assert_eq!(
            HdModelId::Qwen3Vl2bQ4.strip_model_wrappers("```text\nHello world\n```"),
            "Hello world"
        );
    }
}