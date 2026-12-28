//! Live Hugging Face repository file listing, local repo cache (`repo_cache.json`),
//! dynamic ONNX/VL repo discovery, and link/repo parser for adding VL GGUF models.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::catalog::{
    CatalogFile, CatalogKind, CatalogPack, CatalogTab, CatalogVlRepo, CatalogVlSpec,
    LLAMA_VULKAN_LATEST_SENTINEL,
};
use crate::settings::AppSettings;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfFileEntry {
    pub path: String,
    pub size: u64,
    #[serde(default)]
    pub oid: String,
    #[serde(default)]
    pub is_lfs: bool,
}

#[derive(Debug, Deserialize)]
struct HfApiLfs {
    #[serde(default)]
    size: u64,
    #[serde(default)]
    oid: String,
}

#[derive(Debug, Deserialize)]
struct HfApiItem {
    #[serde(rename = "type", default)]
    kind: String,
    path: String,
    #[serde(default)]
    oid: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    lfs: Option<HfApiLfs>,
}

#[derive(Debug, Deserialize)]
struct HfRepoListingItem {
    id: String,
}

/// Local cache of Hugging Face repo file trees (`<config_dir>/repo_cache.json`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RepoTreeCache {
    #[serde(default)]
    pub repos: HashMap<String, Vec<HfFileEntry>>,
}

impl RepoTreeCache {
    #[must_use]
    pub fn path() -> PathBuf {
        let cfg = AppSettings::default_config_path();
        cfg.parent()
            .map_or_else(|| PathBuf::from("repo_cache.json"), |p| p.join("repo_cache.json"))
    }

    #[must_use]
    pub fn load() -> Self {
        fs::read_to_string(Self::path())
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let p = Self::path();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = fs::write(p, json);
        }
    }
}

/// Parsed result of a user-entered Hugging Face repo ID, repo URL, or direct `.gguf` URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedVlLink {
    HfRepo {
        owner: String,
        repo: String,
    },
    HfGgufFile {
        owner: String,
        repo: String,
        branch: String,
        file_path: String,
    },
}

/// Parse user input like:
/// - `ggml-org/LightOnOCR-2-1B-GGUF`
/// - `https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF`
/// - `https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/blob/main/Qwen3VL-2B-Instruct-Q4_K_M.gguf`
pub fn parse_user_vl_link(raw: &str) -> Result<ParsedVlLink, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Enter a Hugging Face repo (owner/repo) or .gguf URL".to_string());
    }
    if trimmed.contains("..") || trimmed.contains('\\') {
        return Err("Invalid path characters in link".to_string());
    }

    let path_part = if let Some(rest) = trimmed.strip_prefix("https://huggingface.co/") {
        rest.split(['?', '#']).next().unwrap_or("")
    } else if let Some(rest) = trimmed.strip_prefix("https://www.huggingface.co/") {
        rest.split(['?', '#']).next().unwrap_or("")
    } else if trimmed.contains("://") {
        return Err("Only https://huggingface.co/... URLs or owner/repo IDs are supported".to_string());
    } else {
        trimmed
    };

    let segs: Vec<&str> = path_part
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    if segs.len() < 2 {
        return Err("Expected owner/repo or a Hugging Face .gguf file URL".to_string());
    }

    let owner = segs[0];
    let repo = segs[1];
    if !is_safe_hf_segment(owner) || !is_safe_hf_segment(repo) {
        return Err("Invalid Hugging Face owner/repo name".to_string());
    }

    if segs.len() >= 5 && matches!(segs[2], "resolve" | "blob") {
        let branch = segs[3];
        let file_path = segs[4..].join("/");
        if !file_path.to_ascii_lowercase().ends_with(".gguf") {
            return Err("Direct file URL must point to a .gguf file".to_string());
        }
        if file_path.to_ascii_lowercase().contains("mmproj") {
            return Err("Paste the main model .gguf URL (mmproj is matched automatically)".to_string());
        }
        return Ok(ParsedVlLink::HfGgufFile {
            owner: owner.to_string(),
            repo: repo.to_string(),
            branch: branch.to_string(),
            file_path,
        });
    }

    Ok(ParsedVlLink::HfRepo {
        owner: owner.to_string(),
        repo: repo.to_string(),
    })
}

/// Parse `https://huggingface.co/<owner>/<repo>/resolve/<branch>/<file_path>` into
/// `(repo_id, branch, file_path)`.
#[must_use]
pub fn parse_hf_resolve_url(url: &str) -> Option<(String, String, String)> {
    let rest = url
        .trim()
        .strip_prefix("https://huggingface.co/")
        .or_else(|| url.trim().strip_prefix("https://www.huggingface.co/"))?;
    let clean = rest.split(['?', '#']).next().unwrap_or("");
    let segs: Vec<&str> = clean.split('/').filter(|s| !s.is_empty()).collect();
    if segs.len() < 5 || segs[2] != "resolve" {
        return None;
    }
    let (owner, repo, branch) = (segs[0], segs[1], segs[3]);
    if !is_safe_hf_segment(owner) || !is_safe_hf_segment(repo) || !is_safe_hf_segment(branch) {
        return None;
    }
    let file_path = segs[4..].join("/");
    if file_path.contains("..") || file_path.contains('\\') {
        return None;
    }
    Some((format!("{owner}/{repo}"), branch.to_string(), file_path))
}

/// Fetch the root file list of a Hugging Face model repo (`owner/repo`) on `main`.
pub fn fetch_hf_repo_tree(repo_id: &str) -> Result<Vec<HfFileEntry>, String> {
    fetch_hf_repo_tree_at(repo_id, "main")
}

/// Fetch the file list of a Hugging Face model repo (`owner/repo`) at `branch` via the tree API,
/// including `lfs.oid` (SHA-256) and git `oid` for upstream update checks.
pub fn fetch_hf_repo_tree_at(repo_id: &str, branch: &str) -> Result<Vec<HfFileEntry>, String> {
    let url = format!("https://huggingface.co/api/models/{repo_id}/tree/{branch}");
    let mut cmd = curl_cmd();
    #[cfg(windows)]
    cmd.args(["-fsSL", "--ssl-no-revoke"]);
    #[cfg(not(windows))]
    cmd.args(["-fsSL"]);
    let out = cmd
        .args(["--connect-timeout", "10", "--max-time", "20", &url])
        .output()
        .map_err(|e| format!("curl failed: {e}"))?;
    if !out.status.success() {
        return Err(format!("Hugging Face API failed for {repo_id} ({})", out.status));
    }
    let items: Vec<HfApiItem> = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("invalid HF API response for {repo_id}: {e}"))?;

    let mut files = Vec::new();
    for item in items {
        if item.kind != "file" || item.path.contains("..") || item.path.contains('\\') {
            continue;
        }
        let is_lfs = item.lfs.is_some();
        let (size, oid) = match item.lfs {
            Some(lfs) => (
                if lfs.size > 0 { lfs.size } else { item.size },
                if !lfs.oid.is_empty() { lfs.oid } else { item.oid },
            ),
            None => (item.size, item.oid),
        };
        files.push(HfFileEntry {
            path: item.path,
            size,
            oid,
            is_lfs,
        });
    }
    Ok(files)
}

/// Query Hugging Face for official `PaddlePaddle/PaddleOCR-VL-*-GGUF` repositories so all
/// published versions (1.5, 1.6, 1.8, 1.9, ...) appear dynamically without hardcoded links.
pub fn discover_official_paddle_vl_repos() -> Result<Vec<CatalogVlRepo>, String> {
    let items = fetch_hf_author_models("PaddlePaddle", "PaddleOCR-VL", 50)?;
    let mut repos = Vec::new();
    for item in items {
        if let Some(folder) = official_paddle_vl_repo_from_id(&item.id) {
            repos.push(folder);
        }
    }
    Ok(repos)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum OnnxRole {
    DetectorMedium,
    DetectorSmall,
    RecognizerMedium,
    RecognizerSmall,
    CyrillicRec,
    CyrillicRecSmall,
    DocOri,
    LineOri,
    TableBase,
    TableCls,
    TableWired,
    TableWireless,
}

/// Dynamically discover the latest compatible ONNX OCR, orientation, Cyrillic, and table models
/// from Hugging Face (`PaddlePaddle` and `metrika-labs`) with zero hardcoded file URLs.
pub fn discover_onnx_packs(
    onnx_authors: &[String],
    cache: &mut RepoTreeCache,
) -> Result<Vec<CatalogPack>, String> {
    let mut best_by_role: HashMap<OnnxRole, (u32, String)> = HashMap::new();
    let mut saw_any = false;
    let mut first_err: Option<String> = None;

    for author in onnx_authors {
        match fetch_hf_author_models(author, "_onnx", 100) {
            Ok(items) => {
                saw_any = true;
                for item in items {
                    if let Some((role, ver)) = classify_onnx_repo(&item.id) {
                        let replace = best_by_role
                            .get(&role)
                            .is_none_or(|(best_v, _)| ver > *best_v);
                        if replace {
                            best_by_role.insert(role, (ver, item.id));
                        }
                    }
                }
            }
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
    }

    if !saw_any {
        return Err(first_err.unwrap_or_else(|| "HF ONNX discovery failed".to_string()));
    }

    let mut fetch_tree = |repo_id: &str| -> Result<Vec<HfFileEntry>, String> {
        let files = fetch_hf_repo_tree(repo_id)?;
        cache.repos.insert(repo_id.to_string(), files.clone());
        Ok(files)
    };

    let mut packs = Vec::new();

    let simple_specs: &[(OnnxRole, &str, CatalogTab, CatalogKind, &str, &str)] = &[
        (
            OnnxRole::DetectorMedium,
            "det_med",
            CatalogTab::Core,
            CatalogKind::DetectorMedium,
            "det/medium",
            "Medium Detector",
        ),
        (
            OnnxRole::RecognizerMedium,
            "rec_med",
            CatalogTab::Core,
            CatalogKind::RecognizerMedium,
            "rec/medium",
            "Medium Recognizer",
        ),
        (
            OnnxRole::CyrillicRec,
            "cyr_v6",
            CatalogTab::Core,
            CatalogKind::OptionalAddon,
            "rec/cyrillic-medium",
            "Medium Cyrillic",
        ),
        (
            OnnxRole::CyrillicRecSmall,
            "cyr_small",
            CatalogTab::Core,
            CatalogKind::OptionalAddon,
            "rec/cyrillic-small",
            "Small Cyrillic",
        ),
        (
            OnnxRole::DetectorSmall,
            "det_small",
            CatalogTab::Core,
            CatalogKind::DetectorSmall,
            "det/small",
            "Small Detector",
        ),
        (
            OnnxRole::RecognizerSmall,
            "rec_small",
            CatalogTab::Core,
            CatalogKind::RecognizerSmall,
            "rec/small",
            "Small Recognizer",
        ),
        (
            OnnxRole::DocOri,
            "doc_ori",
            CatalogTab::TablesOther,
            CatalogKind::OptionalAddon,
            "ori/document",
            "Document Orientation",
        ),
        (
            OnnxRole::LineOri,
            "line_ori",
            CatalogTab::TablesOther,
            CatalogKind::OptionalAddon,
            "ori/textline",
            "Text-Line Orientation",
        ),
        (
            OnnxRole::TableBase,
            "table_slanet",
            CatalogTab::TablesOther,
            CatalogKind::BaseTable,
            "table",
            "PP-Structure SLANet+ Table",
        ),
    ];

    for &(role, id, tab, kind, rel_dir, label_suffix) in simple_specs {
        let Some((ver, repo_id)) = best_by_role.get(&role) else {
            continue;
        };
        let Ok(tree) = fetch_tree(repo_id) else {
            continue;
        };
        let files = build_onnx_repo_files(repo_id, rel_dir, &tree);
        if files.is_empty() {
            continue;
        }
        let total_bytes: u64 = tree
            .iter()
            .filter(|f| is_onnx_or_config(&f.path))
            .map(|f| f.size)
            .sum();
        let name = if matches!(
            role,
            OnnxRole::DetectorMedium
                | OnnxRole::DetectorSmall
                | OnnxRole::RecognizerMedium
                | OnnxRole::RecognizerSmall
                | OnnxRole::CyrillicRec
                | OnnxRole::CyrillicRecSmall
        ) {
            format!("PP-OCRv{ver} {label_suffix}")
        } else {
            label_suffix.to_string()
        };
        packs.push(CatalogPack {
            id: id.to_string(),
            tab,
            kind,
            folder_id: None,
            name,
            short_label: None,
            version: format!("{ver}.0"),
            approx_mb: format_bytes(total_bytes),
            vl: None,
            files,
        });
    }

    // PP-StructureV3 Wired Table combines `table_cls` + `slanext_wired`.
    if let Some((_, wired_repo)) = best_by_role.get(&OnnxRole::TableWired) {
        if let Ok(wired_tree) = fetch_tree(wired_repo) {
            let mut files = Vec::new();
            let mut total_bytes = 0u64;
            if let Some((_, cls_repo)) = best_by_role.get(&OnnxRole::TableCls) {
                if let Ok(cls_tree) = fetch_tree(cls_repo) {
                    files.extend(build_onnx_repo_files(cls_repo, "table_cls", &cls_tree));
                    total_bytes += cls_tree
                        .iter()
                        .filter(|f| is_onnx_or_config(&f.path))
                        .map(|f| f.size)
                        .sum::<u64>();
                }
            }
            files.extend(build_onnx_repo_files(wired_repo, "slanext_wired", &wired_tree));
            total_bytes += wired_tree
                .iter()
                .filter(|f| is_onnx_or_config(&f.path))
                .map(|f| f.size)
                .sum::<u64>();
            if !files.is_empty() {
                packs.push(CatalogPack {
                    id: "table_ppv3_wired".to_string(),
                    tab: CatalogTab::TablesOther,
                    kind: CatalogKind::OptionalAddon,
                    folder_id: None,
                    name: "PP-StructureV3 Wired Table (SLANeXt + Cls)".to_string(),
                    short_label: None,
                    version: "3.0".to_string(),
                    approx_mb: format_bytes(total_bytes),
                    vl: None,
                    files,
                });
            }
        }
    }

    if let Some((_, wireless_repo)) = best_by_role.get(&OnnxRole::TableWireless) {
        if let Ok(wireless_tree) = fetch_tree(wireless_repo) {
            let files = build_onnx_repo_files(wireless_repo, "slanext_wireless", &wireless_tree);
            let total_bytes: u64 = wireless_tree
                .iter()
                .filter(|f| is_onnx_or_config(&f.path))
                .map(|f| f.size)
                .sum();
            if !files.is_empty() {
                packs.push(CatalogPack {
                    id: "table_ppv3_wireless".to_string(),
                    tab: CatalogTab::TablesOther,
                    kind: CatalogKind::OptionalAddon,
                    folder_id: None,
                    name: "PP-StructureV3 Wireless Table (SLANeXt)".to_string(),
                    short_label: None,
                    version: "3.0".to_string(),
                    approx_mb: format_bytes(total_bytes),
                    vl: None,
                    files,
                });
            }
        }
    }

    cache.save();
    Ok(packs)
}

fn fetch_hf_author_models(
    author: &str,
    search: &str,
    limit: usize,
) -> Result<Vec<HfRepoListingItem>, String> {
    let url = format!(
        "https://huggingface.co/api/models?author={author}&search={search}&sort=lastModified&direction=-1&limit={limit}"
    );
    let mut cmd = curl_cmd();
    #[cfg(windows)]
    cmd.args(["-fsSL", "--ssl-no-revoke"]);
    #[cfg(not(windows))]
    cmd.args(["-fsSL"]);
    let out = cmd
        .args(["--connect-timeout", "10", "--max-time", "20", &url])
        .output()
        .map_err(|e| format!("curl failed: {e}"))?;
    if !out.status.success() {
        return Err(format!("HF models API failed for {author} ({})", out.status));
    }
    serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("invalid HF models API response for {author}: {e}"))
}

fn classify_onnx_repo(repo_id: &str) -> Option<(OnnxRole, u32)> {
    let (owner, repo) = repo_id.split_once('/')?;
    let lower = repo.to_ascii_lowercase();
    if !lower.ends_with("_onnx") {
        return None;
    }

    if owner.eq_ignore_ascii_case("metrika-labs") {
        let rest = lower.strip_prefix("pp-ocrv")?;
        let (ver_str, tail) = rest.split_once('_')?;
        let ver = ver_str.parse::<u32>().ok()?;
        if tail == "medium_rec_cyrillic_onnx" {
            return Some((OnnxRole::CyrillicRec, ver));
        }
        if tail == "small_rec_cyrillic_onnx" {
            return Some((OnnxRole::CyrillicRecSmall, ver));
        }
        return None;
    }

    if !owner.eq_ignore_ascii_case("PaddlePaddle") {
        return None;
    }

    if let Some(rest) = lower.strip_prefix("pp-ocrv") {
        let (ver_str, tail) = rest.split_once('_')?;
        let ver = ver_str.parse::<u32>().ok()?;
        return match tail {
            "medium_det_onnx" => Some((OnnxRole::DetectorMedium, ver)),
            "small_det_onnx" => Some((OnnxRole::DetectorSmall, ver)),
            "medium_rec_onnx" => Some((OnnxRole::RecognizerMedium, ver)),
            "small_rec_onnx" => Some((OnnxRole::RecognizerSmall, ver)),
            _ => None,
        };
    }

    match lower.as_str() {
        "pp-lcnet_x1_0_doc_ori_onnx" => Some((OnnxRole::DocOri, 1)),
        "pp-lcnet_x0_25_textline_ori_onnx" => Some((OnnxRole::LineOri, 1)),
        "slanet_plus_onnx" => Some((OnnxRole::TableBase, 1)),
        "pp-lcnet_x1_0_table_cls_onnx" => Some((OnnxRole::TableCls, 3)),
        "slanext_wired_onnx" => Some((OnnxRole::TableWired, 3)),
        "slanext_wireless_onnx" => Some((OnnxRole::TableWireless, 3)),
        _ => None,
    }
}

fn is_onnx_or_config(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower == "inference.onnx"
        || lower == "model.onnx"
        || lower == "inference.yml"
        || lower == "inference.yaml"
        || lower == "dict.txt"
        || lower == "rec_keys.txt"
        || lower.ends_with("dict.txt")
}

fn build_onnx_repo_files(repo_id: &str, rel_dir: &str, tree: &[HfFileEntry]) -> Vec<CatalogFile> {
    let onnx = tree
        .iter()
        .find(|f| f.path.eq_ignore_ascii_case("inference.onnx"))
        .or_else(|| tree.iter().find(|f| f.path.eq_ignore_ascii_case("model.onnx")))
        .or_else(|| tree.iter().find(|f| f.path.to_ascii_lowercase().ends_with(".onnx")));
    let Some(onnx_entry) = onnx else {
        return Vec::new();
    };

    let mut files = vec![CatalogFile {
        rel_path: format!("{rel_dir}/inference.onnx"),
        url: format!("https://huggingface.co/{repo_id}/resolve/main/{}", onnx_entry.path),
        min_bytes: if onnx_entry.size > 1000 {
            (onnx_entry.size * 7) / 10
        } else {
            100_000
        },
    }];

    let cfg = tree
        .iter()
        .find(|f| f.path.eq_ignore_ascii_case("inference.yml"))
        .or_else(|| tree.iter().find(|f| f.path.eq_ignore_ascii_case("inference.yaml")))
        .or_else(|| tree.iter().find(|f| f.path.eq_ignore_ascii_case("dict.txt")))
        .or_else(|| tree.iter().find(|f| f.path.eq_ignore_ascii_case("rec_keys.txt")))
        .or_else(|| {
            tree.iter()
                .find(|f| f.path.to_ascii_lowercase().ends_with("dict.txt"))
        });
    if let Some(cfg_entry) = cfg {
        let local_name = if cfg_entry.path.to_ascii_lowercase().ends_with(".txt") {
            "dict.txt"
        } else {
            "inference.yml"
        };
        files.push(CatalogFile {
            rel_path: format!("{rel_dir}/{local_name}"),
            url: format!("https://huggingface.co/{repo_id}/resolve/main/{}", cfg_entry.path),
            min_bytes: if cfg_entry.size > 50 {
                (cfg_entry.size * 7) / 10
            } else {
                50
            },
        });
    }

    files
}

fn official_paddle_vl_repo_from_id(repo_id: &str) -> Option<CatalogVlRepo> {
    let (owner, repo) = repo_id.split_once('/')?;
    if !owner.eq_ignore_ascii_case("PaddlePaddle") || !is_safe_hf_segment(repo) {
        return None;
    }
    let lower = repo.to_ascii_lowercase();
    if !lower.starts_with("paddleocr-vl-") || !lower.ends_with("-gguf") {
        return None;
    }
    let display_name = &repo[..repo.len() - 5]; // strip "-GGUF"
    let folder_id = display_name.to_ascii_lowercase();
    if !crate::catalog::parse_paddle_vl_version(&folder_id).is_some_and(|v| v >= (1, 8, 0)) {
        return None;
    }
    Some(CatalogVlRepo {
        id: folder_id,
        name: display_name.to_string(),
        repos: vec![repo_id.to_string()],
        mmproj_rel: None,
        mmproj_url: None,
        mmproj_min_bytes: None,
        chat_template_repo: None,
        chat_template_rel: None,
        chat_template_url: None,
        prompt_preset: "paddle".to_string(),
        flash_attn: true,
        user_added: false,
    })
}

/// Build `CatalogPack` entries for every non-mmproj GGUF quantization found across `folder.repos`,
/// using `cache` entries. Updates `cache` when `fetch_live` is `true`.
pub fn resolve_folder_packs(
    folder: &CatalogVlRepo,
    cache: &mut RepoTreeCache,
    fetch_live: bool,
) -> Result<Vec<CatalogPack>, String> {
    let mut all_repo_files: Vec<(String, Vec<HfFileEntry>)> = Vec::new();
    let mut first_err: Option<String> = None;

    for repo_id in &folder.repos {
        let files = if fetch_live {
            match fetch_hf_repo_tree(repo_id) {
                Ok(list) => {
                    cache.repos.insert(repo_id.clone(), list.clone());
                    list
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    cache.repos.get(repo_id).cloned().unwrap_or_default()
                }
            }
        } else {
            cache.repos.get(repo_id).cloned().unwrap_or_default()
        };
        if !files.is_empty() {
            all_repo_files.push((repo_id.clone(), files));
        }
    }

    if fetch_live && !all_repo_files.is_empty() {
        cache.save();
    }

    if all_repo_files.is_empty() {
        return match first_err {
            Some(e) => Err(e),
            None => Ok(Vec::new()),
        };
    }

    // Resolve the mmproj file (explicit folder override or best `*mmproj*.gguf` in the repos).
    let mmproj_info = if let (Some(rel), Some(url)) = (&folder.mmproj_rel, &folder.mmproj_url) {
        Some((
            rel.clone(),
            url.clone(),
            folder.mmproj_min_bytes.unwrap_or(50_000_000),
            folder.mmproj_min_bytes.unwrap_or(0),
        ))
    } else {
        pick_best_mmproj(&all_repo_files, folder)
    };
    let Some((mmproj_rel, mmproj_url, mmproj_min_bytes, mmproj_size)) = mmproj_info else {
        return Err(format!(
            "No vision mmproj .gguf found in {}",
            folder.repos.join(", ")
        ));
    };

    // Optional chat template from folder config, `.jinja` in repo, or `chat_template_repo`.
    let tmpl_info = if let (Some(rel), Some(url)) =
        (&folder.chat_template_rel, &folder.chat_template_url)
    {
        Some((rel.clone(), url.clone()))
    } else if let Some(found) = pick_chat_template(&all_repo_files, folder) {
        Some(found)
    } else if let Some(tmpl_repo) = &folder.chat_template_repo {
        resolve_chat_template_from_repo(tmpl_repo, folder, cache, fetch_live)
    } else {
        None
    };

    let mut seen_filenames: HashSet<String> = HashSet::new();
    let mut packs: Vec<(u64, CatalogPack)> = Vec::new();

    for (repo_id, files) in &all_repo_files {
        for f in files {
            let lower = f.path.to_ascii_lowercase();
            if !lower.ends_with(".gguf") || lower.contains("mmproj") || is_split_shard(&lower) {
                continue;
            }
            let Some(fname) = f.path.rsplit('/').next() else {
                continue;
            };
            if !seen_filenames.insert(fname.to_ascii_lowercase()) {
                continue;
            }
            let pack = build_gguf_pack(
                folder,
                repo_id,
                "main",
                &f.path,
                fname,
                f.size,
                (&mmproj_rel, &mmproj_url, mmproj_min_bytes, mmproj_size),
                tmpl_info.as_ref().map(|(r, u)| (r.as_str(), u.as_str())),
            );
            packs.push((f.size, pack));
        }
    }

    // Largest (highest precision) to smallest quantization for clean scanning.
    packs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
    Ok(packs.into_iter().map(|(_, p)| p).collect())
}

/// Build a single directly-downloadable `CatalogPack` from a direct Hugging Face `.gguf` URL,
/// automatically fetching the repo tree to pair it with its matching `mmproj`.
pub fn resolve_direct_gguf_pack(
    owner: &str,
    repo: &str,
    branch: &str,
    file_path: &str,
    cache: &mut RepoTreeCache,
) -> Result<(CatalogVlRepo, CatalogPack), String> {
    let repo_id = format!("{owner}/{repo}");
    let files = fetch_hf_repo_tree(&repo_id)?;
    cache.repos.insert(repo_id.clone(), files.clone());
    cache.save();

    let folder_id = sanitize_id(&repo_id);
    let folder = CatalogVlRepo {
        id: folder_id,
        name: repo.to_string(),
        repos: vec![repo_id.clone()],
        mmproj_rel: None,
        mmproj_url: None,
        mmproj_min_bytes: None,
        chat_template_repo: None,
        chat_template_rel: None,
        chat_template_url: None,
        prompt_preset: "verbatim".to_string(),
        flash_attn: true,
        user_added: true,
    };

    let all_repo_files = vec![(repo_id.clone(), files.clone())];
    let Some((mmproj_rel, mmproj_url, mmproj_min_bytes, mmproj_size)) =
        pick_best_mmproj(&all_repo_files, &folder)
    else {
        return Err(format!("No vision mmproj .gguf found in {repo_id}"));
    };
    let tmpl_info = pick_chat_template(&all_repo_files, &folder);

    let fname = file_path.rsplit('/').next().unwrap_or(file_path);
    let model_size = files
        .iter()
        .find(|f| f.path.eq_ignore_ascii_case(file_path))
        .map_or(0, |f| f.size);

    let pack = build_gguf_pack(
        &folder,
        &repo_id,
        branch,
        file_path,
        fname,
        model_size,
        (&mmproj_rel, &mmproj_url, mmproj_min_bytes, mmproj_size),
        tmpl_info.as_ref().map(|(r, u)| (r.as_str(), u.as_str())),
    );
    Ok((folder, pack))
}

#[allow(clippy::too_many_arguments)]
fn build_gguf_pack(
    folder: &CatalogVlRepo,
    repo_id: &str,
    branch: &str,
    file_path: &str,
    fname: &str,
    model_size: u64,
    mmproj: (&str, &str, u64, u64),
    tmpl: Option<(&str, &str)>,
) -> CatalogPack {
    let (mmproj_rel, mmproj_url, mmproj_min_bytes, mmproj_size) = mmproj;
    let model_rel = if use_scoped_repo_dir(folder) {
        format!("vlm/repos/{}/{fname}", folder.id)
    } else {
        format!("vlm/{fname}")
    };
    let model_url = format!("https://huggingface.co/{repo_id}/resolve/{branch}/{file_path}");
    let min_bytes = if model_size > 1_000_000 {
        (model_size * 8) / 10
    } else {
        50_000_000
    };
    let pack_id = canonical_or_generated_id(&folder.id, fname);
    let stem = fname.strip_suffix(".gguf").unwrap_or(fname);
    let short_label = compact_quant_label(&folder.name, stem);
    let total_size = model_size.saturating_add(mmproj_size);
    let approx_mb = if model_size > 0 {
        format_bytes(model_size)
    } else if total_size > 0 {
        format_bytes(total_size)
    } else {
        "GGUF".to_string()
    };

    let mut files = vec![
        CatalogFile {
            rel_path: model_rel.clone(),
            url: model_url,
            min_bytes,
        },
        CatalogFile {
            rel_path: mmproj_rel.to_string(),
            url: mmproj_url.to_string(),
            min_bytes: mmproj_min_bytes,
        },
    ];
    if let Some((t_rel, t_url)) = tmpl {
        files.push(CatalogFile {
            rel_path: t_rel.to_string(),
            url: t_url.to_string(),
            min_bytes: 50,
        });
    }
    files.push(CatalogFile {
        rel_path: "vlm/llama-server-vulkan.archive".to_string(),
        url: LLAMA_VULKAN_LATEST_SENTINEL.to_string(),
        min_bytes: 10_000_000,
    });

    CatalogPack {
        id: pack_id,
        tab: CatalogTab::Vl,
        kind: CatalogKind::VlGguf,
        folder_id: Some(folder.id.clone()),
        name: stem.to_string(),
        short_label: Some(short_label),
        version: "live".to_string(),
        approx_mb,
        vl: Some(CatalogVlSpec {
            model_rel,
            mmproj_rel: mmproj_rel.to_string(),
            chat_template_rel: tmpl.map(|(r, _)| r.to_string()),
            prompt_preset: folder.prompt_preset.clone(),
            custom_prompt: None,
            flash_attn: folder.flash_attn,
        }),
        files,
    }
}

fn pick_best_mmproj(
    all_repo_files: &[(String, Vec<HfFileEntry>)],
    folder: &CatalogVlRepo,
) -> Option<(String, String, u64, u64)> {
    let mut candidates: Vec<(u8, &str, &HfFileEntry)> = Vec::new();
    for (repo_id, files) in all_repo_files {
        for f in files {
            let lower = f.path.to_ascii_lowercase();
            if lower.ends_with(".gguf") && lower.contains("mmproj") {
                let rank = if lower.contains("q8_0") {
                    0
                } else if lower.contains("bf16") {
                    1
                } else if lower.contains("f16") {
                    2
                } else {
                    3
                };
                candidates.push((rank, repo_id.as_str(), f));
            }
        }
    }
    candidates.sort_by_key(|&(rank, _, _)| rank);
    let (_, repo_id, entry) = candidates.first().copied()?;
    let fname = entry.path.rsplit('/').next().unwrap_or(&entry.path);
    let rel = if use_scoped_repo_dir(folder) {
        format!("vlm/repos/{}/{fname}", folder.id)
    } else {
        format!("vlm/{fname}")
    };
    let url = format!("https://huggingface.co/{repo_id}/resolve/main/{}", entry.path);
    let min_b = if entry.size > 1_000_000 {
        (entry.size * 8) / 10
    } else {
        20_000_000
    };
    Some((rel, url, min_b, entry.size))
}

fn pick_chat_template(
    all_repo_files: &[(String, Vec<HfFileEntry>)],
    folder: &CatalogVlRepo,
) -> Option<(String, String)> {
    for (repo_id, files) in all_repo_files {
        for f in files {
            if f.path.to_ascii_lowercase().ends_with(".jinja") {
                let fname = f.path.rsplit('/').next().unwrap_or(&f.path);
                let rel = if use_scoped_repo_dir(folder) {
                    format!("vlm/repos/{}/{fname}", folder.id)
                } else if folder.id == "glm-ocr" {
                    "vlm/glm-ocr-chat-template.jinja".to_string()
                } else {
                    format!("vlm/{fname}")
                };
                let url = format!("https://huggingface.co/{repo_id}/resolve/main/{}", f.path);
                return Some((rel, url));
            }
        }
    }
    None
}

fn resolve_chat_template_from_repo(
    tmpl_repo: &str,
    folder: &CatalogVlRepo,
    cache: &mut RepoTreeCache,
    fetch_live: bool,
) -> Option<(String, String)> {
    let files = if fetch_live {
        match fetch_hf_repo_tree(tmpl_repo) {
            Ok(list) => {
                cache.repos.insert(tmpl_repo.to_string(), list.clone());
                cache.save();
                list
            }
            Err(_) => cache.repos.get(tmpl_repo).cloned().unwrap_or_default(),
        }
    } else {
        cache.repos.get(tmpl_repo).cloned().unwrap_or_default()
    };
    if files.is_empty() {
        return None;
    }
    pick_chat_template(&[(tmpl_repo.to_string(), files)], folder)
}

fn canonical_or_generated_id(folder_id: &str, fname: &str) -> String {
    match fname {
        "PaddleOCR-VL-1.6-GGUF.gguf" => "hd_vl16".to_string(),
        "PaddleOCR-VL-1.6-Q8_0.gguf" => "hd_vl16_q8".to_string(),
        "PaddleOCR-VL-1.6-Q4_K_M.gguf" => "hd_vl16_q4".to_string(),
        "GLM-OCR-Q8_0.gguf" => "hd_glm_q8".to_string(),
        "Qwen3VL-2B-Instruct-Q4_K_M.gguf" => "hd_qwen3_q4".to_string(),
        "Qwen3VL-2B-Instruct-Q8_0.gguf" => "hd_qwen3_q8".to_string(),
        _ => {
            let stem = fname.strip_suffix(".gguf").unwrap_or(fname);
            sanitize_id(&format!("vl_{folder_id}_{stem}"))
        }
    }
}

fn compact_quant_label(folder_name: &str, stem: &str) -> String {
    let quant = stem.rsplit('-').next().unwrap_or(stem);
    let base = folder_name.split('(').next().unwrap_or(folder_name).trim();
    if quant.len() <= 10 && quant != stem {
        format!("{base} {quant}")
    } else {
        stem.chars().take(18).collect()
    }
}

fn use_scoped_repo_dir(folder: &CatalogVlRepo) -> bool {
    folder.user_added
        || !matches!(
            folder.id.as_str(),
            "paddleocr-vl-1.6" | "glm-ocr" | "qwen3-vl-2b"
        )
}

fn is_split_shard(lower: &str) -> bool {
    lower.contains("-of-00") && !lower.contains("-00001-of-")
}

fn is_safe_hf_segment(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

#[must_use]
pub fn sanitize_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(60));
    for c in raw.chars() {
        if out.len() >= 60 {
            break;
        }
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    out.trim_matches('_').to_string()
}

#[must_use]
pub fn format_bytes(bytes: u64) -> String {
    const GB: f64 = 1_000_000_000.0;
    const MB: f64 = 1_000_000.0;
    if bytes as f64 >= GB {
        format!("{:.1} GB", bytes as f64 / GB)
    } else {
        format!("{:.0} MB", (bytes as f64 / MB).max(1.0))
    }
}

fn curl_cmd() -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let mut c = Command::new("curl.exe");
        c.creation_flags(CREATE_NO_WINDOW);
        c
    }
    #[cfg(not(windows))]
    {
        Command::new("curl")
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn parses_hf_repo_shorthand_urls_and_direct_gguf_links() {
        assert_eq!(
            parse_user_vl_link("ggml-org/LightOnOCR-2-1B-GGUF").unwrap(),
            ParsedVlLink::HfRepo {
                owner: "ggml-org".into(),
                repo: "LightOnOCR-2-1B-GGUF".into()
            }
        );
        assert_eq!(
            parse_user_vl_link("https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/tree/main")
                .unwrap(),
            ParsedVlLink::HfRepo {
                owner: "Qwen".into(),
                repo: "Qwen3-VL-2B-Instruct-GGUF".into()
            }
        );
        assert_eq!(
            parse_user_vl_link(
                "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/blob/main/Qwen3VL-2B-Instruct-Q6_K.gguf"
            )
            .unwrap(),
            ParsedVlLink::HfGgufFile {
                owner: "Qwen".into(),
                repo: "Qwen3-VL-2B-Instruct-GGUF".into(),
                branch: "main".into(),
                file_path: "Qwen3VL-2B-Instruct-Q6_K.gguf".into()
            }
        );
        assert!(parse_user_vl_link("http://huggingface.co/Qwen/bad").is_err());
        assert!(parse_user_vl_link("https://evil.com/model.gguf").is_err());
        assert_eq!(
            parse_hf_resolve_url(
                "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx/resolve/main/inference.onnx"
            ),
            Some((
                "PaddlePaddle/PP-OCRv6_medium_det_onnx".into(),
                "main".into(),
                "inference.onnx".into()
            ))
        );
        let vl18 = official_paddle_vl_repo_from_id("PaddlePaddle/PaddleOCR-VL-1.8-GGUF").unwrap();
        assert_eq!(vl18.id, "paddleocr-vl-1.8");
        assert_eq!(vl18.name, "PaddleOCR-VL-1.8");
        assert!(official_paddle_vl_repo_from_id("PaddlePaddle/PaddleOCR-VL-1.9-GGUF").is_some());
        assert!(official_paddle_vl_repo_from_id("PaddlePaddle/PaddleOCR-VL-1.6-GGUF").is_none());
        assert!(official_paddle_vl_repo_from_id("PaddlePaddle/PaddleOCR-VL-1.5-GGUF").is_none());
        assert!(official_paddle_vl_repo_from_id("PaddlePaddle/PaddleOCR-VL-1.8").is_none());
        assert_eq!(
            classify_onnx_repo("PaddlePaddle/PP-OCRv7_medium_det_onnx"),
            Some((OnnxRole::DetectorMedium, 7))
        );
        assert_eq!(
            classify_onnx_repo("metrika-labs/PP-OCRv6_medium_rec_cyrillic_onnx"),
            Some((OnnxRole::CyrillicRec, 6))
        );
    }

    #[test]
    fn synthesizes_all_quant_packs_from_cached_hf_tree() {
        let folder = CatalogVlRepo {
            id: "qwen3-vl-2b".into(),
            name: "Qwen3-VL-2B-Instruct".into(),
            repos: vec!["Qwen/Qwen3-VL-2B-Instruct-GGUF".into()],
            mmproj_rel: None,
            mmproj_url: None,
            mmproj_min_bytes: None,
            chat_template_repo: None,
            chat_template_rel: None,
            chat_template_url: None,
            prompt_preset: "verbatim".into(),
            flash_attn: true,
            user_added: false,
        };
        let mut cache = RepoTreeCache::default();
        cache.repos.insert(
            "Qwen/Qwen3-VL-2B-Instruct-GGUF".into(),
            vec![
                HfFileEntry {
                    path: "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf".into(),
                    size: 466_000_000,
                    oid: String::new(),
                    is_lfs: true,
                },
                HfFileEntry {
                    path: "Qwen3VL-2B-Instruct-Q4_K_M.gguf".into(),
                    size: 1_190_000_000,
                    oid: String::new(),
                    is_lfs: true,
                },
                HfFileEntry {
                    path: "Qwen3VL-2B-Instruct-Q6_K.gguf".into(),
                    size: 1_550_000_000,
                    oid: String::new(),
                    is_lfs: true,
                },
                HfFileEntry {
                    path: "README.md".into(),
                    size: 4_000,
                    oid: String::new(),
                    is_lfs: false,
                },
            ],
        );

        let packs = resolve_folder_packs(&folder, &mut cache, false).unwrap();
        assert_eq!(packs.len(), 2);
        assert_eq!(packs[0].name, "Qwen3VL-2B-Instruct-Q6_K");
        assert_eq!(packs[1].id, "hd_qwen3_q4");
        assert_eq!(packs[1].approx_mb, "1.2 GB");
    }
}