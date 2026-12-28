//! Cross-platform ONNX, PP-StructureV3, and VL GGUF downloader, shared-file-safe remover,
//! and pack state tracker driven dynamically by `ModelCatalog` (`models.json`).

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

use ocr_core::{HdModelPaths, ModelVariant};

pub use crate::catalog::{
    CatalogFile as ModelFileSpec, CatalogKind as PackKind, CatalogPack as ModelPackSpec,
    CatalogTab, DiscoveredVlRepoStore, InstalledManifest, LLAMA_VULKAN_LATEST_SENTINEL,
    ModelCatalog, newer_paddle_vl_available,
};
use crate::hf::{
    HfFileEntry, RepoTreeCache, discover_official_paddle_vl_repos, discover_onnx_packs,
    fetch_hf_repo_tree_at, parse_hf_resolve_url, resolve_folder_packs,
};
use crate::settings::AppSettings;
use crate::sha256::sha256_file;

const LLAMA_FALLBACK_TAG: &str = "b12657";
static MANIFEST_LOCK: Mutex<()> = Mutex::new(());

/// Recommended starter bundle offered on first boot when no core OCR models are installed.
/// Orientation models are downloaded ready on disk while staying `Off` by default until toggled.
pub const RECOMMENDED_STARTER_IDS: &[&str] = &["det_small", "rec_small", "cyr_small", "table_slanet"];

#[derive(Clone, PartialEq, Eq)]
pub enum PackStatus {
    Available,
    Installed,
    InUse,
    Downloading(String),
    Failed(String),
}

/// Resolve the default `models/` directory across CWD, exe dir, and XDG data dir on Linux.
#[must_use]
pub fn resolve_default_models_dir() -> PathBuf {
    let dir = find_models_dir();
    ocr_core::migrate_layout(&dir);
    dir
}

fn find_models_dir() -> PathBuf {
    let cwd_models = PathBuf::from("models");
    if cwd_models.is_dir() {
        return cwd_models;
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            for candidate in [
                dir.join("models"),
                dir.join("..").join("..").join("models"),
                dir.join("..").join("..").join("ocr").join("models"),
            ] {
                if candidate.is_dir() {
                    return candidate;
                }
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = env::var("XDG_DATA_HOME") {
            if !xdg.is_empty() {
                let p = PathBuf::from(xdg).join("ocr").join("models");
                if p.is_dir() {
                    return p;
                }
            }
        }
        if let Ok(home) = env::var("HOME") {
            let p = PathBuf::from(home).join(".local/share/ocr/models");
            if p.is_dir() {
                return p;
            }
        }
    }
    cwd_models
}

/// True when at least one Detector and at least one Recognizer ONNX model are installed on disk.
#[must_use]
pub fn has_core_onnx_models(models_dir: &Path) -> bool {
    let has_det = is_det_installed(models_dir, ModelVariant::Medium)
        || is_det_installed(models_dir, ModelVariant::Small);
    let has_rec = is_rec_installed(models_dir, ModelVariant::Medium)
        || is_rec_installed(models_dir, ModelVariant::Small);
    has_det && has_rec
}

/// Load `ModelCatalog` (cached or embedded), merge dynamically discovered ONNX packs from
/// `<config_dir>/discovered_packs.json`, and merge all cached Hugging Face VL repo trees so
/// everything works offline with zero hardcoded download links.
#[must_use]
pub fn load_catalog_with_cached_repos() -> ModelCatalog {
    let mut catalog = ModelCatalog::load_cached_or_default();
    let cached_onnx = ModelCatalog::load_discovered_packs_cache();
    if !cached_onnx.is_empty() {
        catalog.merge_dynamic_packs(cached_onnx);
    }
    let mut cache = crate::hf::RepoTreeCache::load();
    for folder in catalog.all_vl_repos() {
        if let Ok(dynamic) = crate::hf::resolve_folder_packs(&folder, &mut cache, false) {
            catalog.merge_dynamic_packs(dynamic);
        }
    }
    let models_dir = resolve_default_models_dir();
    merge_local_hd_gguf_packs(&models_dir, &mut catalog);
    catalog
}

/// Detect already-downloaded `PaddleOCR-VL-*.gguf` files directly in `models/vlm/` (for example
/// previously installed community quants like `Q8_0`/`Q4_K_M`) so they remain visible inside the
/// `PaddleOCR-VL-1.6` folder without hardcoded external repo links.
pub fn merge_local_hd_gguf_packs(models_dir: &Path, catalog: &mut ModelCatalog) {
    let hd_dir = models_dir.join("vlm");
    let mmproj_name = "PaddleOCR-VL-1.6-GGUF-mmproj.gguf";
    if !hd_dir.join(mmproj_name).is_file() {
        return;
    }
    let Ok(entries) = fs::read_dir(&hd_dir) else {
        return;
    };
    let mut local_packs = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = fname.to_ascii_lowercase();
        if !lower.starts_with("paddleocr-vl-1.6")
            || !lower.ends_with(".gguf")
            || lower.contains("mmproj")
        {
            continue;
        }
        let pack_id = match fname {
            "PaddleOCR-VL-1.6-GGUF.gguf" => "hd_vl16".to_string(),
            "PaddleOCR-VL-1.6-Q8_0.gguf" => "hd_vl16_q8".to_string(),
            "PaddleOCR-VL-1.6-Q4_K_M.gguf" => "hd_vl16_q4".to_string(),
            other => {
                let stem = other.strip_suffix(".gguf").unwrap_or(other);
                crate::hf::sanitize_id(&format!("vl_paddleocr_vl_1_6_{stem}"))
            }
        };
        if catalog.find_pack(&pack_id).is_some() {
            continue;
        }
        let size = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        let stem = fname.strip_suffix(".gguf").unwrap_or(fname);
        let short = stem
            .strip_prefix("PaddleOCR-VL-1.6-")
            .map(|q| format!("VL-1.6 {q}"))
            .unwrap_or_else(|| "VL-1.6".to_string());
        local_packs.push(ModelPackSpec {
            id: pack_id,
            tab: CatalogTab::Vl,
            kind: PackKind::VlGguf,
            folder_id: Some("paddleocr-vl-1.6".to_string()),
            name: stem.to_string(),
            short_label: Some(short),
            version: "local".to_string(),
            approx_mb: crate::hf::format_bytes(size),
            vl: Some(crate::catalog::CatalogVlSpec {
                model_rel: format!("vlm/{fname}"),
                mmproj_rel: format!("vlm/{mmproj_name}"),
                chat_template_rel: None,
                prompt_preset: "paddle".to_string(),
                custom_prompt: None,
                flash_attn: true,
            }),
            files: vec![ModelFileSpec {
                rel_path: format!("vlm/{fname}"),
                url: LLAMA_VULKAN_LATEST_SENTINEL.to_string(),
                min_bytes: 1,
            }],
        });
    }
    if !local_packs.is_empty() {
        catalog.merge_dynamic_packs(local_packs);
    }
}

/// Download and atomically install `spec` into `models_dir`, reporting step progress via `on_progress`.
/// When `force_redownload` is `true` (pack update), re-fetches primary weight files instead of skipping.
pub fn download_model_pack<F>(
    models_dir: &Path,
    spec: &ModelPackSpec,
    force_redownload: bool,
    mut on_progress: F,
) -> Result<(), String>
where
    F: FnMut(&str),
{
    let mut staged_files: Vec<(String, PathBuf, PathBuf)> = Vec::with_capacity(spec.files.len());
    let mut staged_dirs: Vec<(PathBuf, PathBuf)> = Vec::new();
    let is_vl = spec.kind == PackKind::VlGguf;
    let total_files = spec.files.len();
    let recorded_llama_tag = InstalledManifest::load(models_dir).llama_tag;
    let mut new_llama_tag: Option<String> = None;
    let mut touched_rel_paths: Vec<String> = Vec::new();

    let cleanup = |files: &[(String, PathBuf, PathBuf)], dirs: &[(PathBuf, PathBuf)]| {
        for (_, _, p) in files {
            let _ = fs::remove_file(p);
        }
        for (_, d) in dirs {
            let _ = fs::remove_dir_all(d);
        }
    };

    for (idx, file) in spec.files.iter().enumerate() {
        let final_path = models_dir.join(&file.rel_path);
        let is_runtime_archive = file.url == LLAMA_VULKAN_LATEST_SENTINEL;
        let mut resolved_tag: Option<String> = None;

        if is_vl {
            if is_runtime_archive {
                let server_ok = HdModelPaths::from_dir(models_dir).server_exe.is_file();
                if !force_redownload && server_ok {
                    continue;
                }
                if force_redownload && server_ok {
                    let tag = resolve_latest_llama_tag();
                    if tag.is_some() && tag == recorded_llama_tag {
                        continue;
                    }
                    resolved_tag = tag;
                }
            } else if !force_redownload
                && fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0) >= file.min_bytes
            {
                continue;
            }
        }

        on_progress(&format!("File {}/{total_files}...", idx + 1));
        if let Some(parent) = final_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {} failed: {e}", parent.display()))?;
        }
        let part_path = models_dir.join(format!("{}.part", file.rel_path));
        let resolved_url = if is_runtime_archive {
            let tag = resolved_tag
                .or_else(resolve_latest_llama_tag)
                .unwrap_or_else(|| LLAMA_FALLBACK_TAG.to_string());
            new_llama_tag = Some(tag.clone());
            llama_vulkan_asset_for_tag(&tag)
        } else {
            file.url.clone()
        };

        if let Err(err) = run_curl_download(&resolved_url, &part_path) {
            cleanup(&staged_files, &staged_dirs);
            let _ = fs::remove_file(&part_path);
            return Err(err);
        }

        let size = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
        if size < file.min_bytes {
            cleanup(&staged_files, &staged_dirs);
            let _ = fs::remove_file(&part_path);
            return Err("file incomplete".to_string());
        }

        if is_runtime_archive {
            let bin_dir = final_path.parent().unwrap_or(models_dir).join("bin");
            let stage_dir = final_path.parent().unwrap_or(models_dir).join("bin.part");
            let _ = fs::remove_dir_all(&stage_dir);
            fs::create_dir_all(&stage_dir)
                .map_err(|e| format!("create dir {} failed: {e}", stage_dir.display()))?;

            on_progress("Extracting...");
            let extract_res = extract_archive(&part_path, &stage_dir);
            let _ = fs::remove_file(&part_path);

            if let Err(err) = extract_res {
                cleanup(&staged_files, &staged_dirs);
                let _ = fs::remove_dir_all(&stage_dir);
                return Err(err);
            }
            if !has_llama_server_in(&stage_dir) {
                cleanup(&staged_files, &staged_dirs);
                let _ = fs::remove_dir_all(&stage_dir);
                return Err("extracted archive missing llama-server".to_string());
            }
            staged_dirs.push((bin_dir, stage_dir));
        } else if is_vl {
            if final_path.exists() {
                let _ = fs::remove_file(&final_path);
            }
            fs::rename(&part_path, &final_path)
                .map_err(|e| format!("rename {} failed: {e}", final_path.display()))?;
            touched_rel_paths.push(file.rel_path.clone());
        } else {
            staged_files.push((file.rel_path.clone(), final_path, part_path));
        }
    }

    for (rel_path, final_path, part_path) in staged_files {
        if final_path.exists() {
            let _ = fs::remove_file(&final_path);
        }
        fs::rename(&part_path, &final_path)
            .map_err(|e| format!("rename {} failed: {e}", final_path.display()))?;
        touched_rel_paths.push(rel_path);
    }
    for (final_dir, stage_dir) in staged_dirs {
        if final_dir.exists() {
            let _ = fs::remove_dir_all(&final_dir);
        }
        fs::rename(&stage_dir, &final_dir)
            .map_err(|e| format!("rename {} failed: {e}", final_dir.display()))?;
    }

    let tree_cache = RepoTreeCache::load();
    let _guard = MANIFEST_LOCK.lock();
    let mut manifest = InstalledManifest::load(models_dir);
    manifest.record(&spec.id, &spec.version);
    if let Some(tag) = new_llama_tag {
        manifest.llama_tag = Some(tag);
    }
    for file in &spec.files {
        if file.url == LLAMA_VULKAN_LATEST_SENTINEL {
            continue;
        }
        let path = models_dir.join(&file.rel_path);
        if !path.is_file() {
            continue;
        }
        if touched_rel_paths.contains(&file.rel_path)
            || !manifest.file_hashes.contains_key(&file.rel_path)
        {
            record_installed_file_fingerprint(&path, file, &tree_cache, &mut manifest);
        }
    }
    manifest.save(models_dir);
    Ok(())
}

/// Ensure the base ~8 MB `SLANet_plus` table model is installed; returns `Ok(true)` if newly fetched.
pub fn ensure_base_slanet_installed(models_dir: &Path) -> Result<bool, String> {
    let table_dir = models_dir.join("table");
    if table_dir.join("inference.onnx").is_file() && table_dir.join("inference.yml").is_file() {
        return Ok(false);
    }
    let mut catalog = load_catalog_with_cached_repos();
    if catalog.find_pack("table_slanet").is_none() {
        let authors = catalog
            .discovery
            .as_ref()
            .map(|d| d.onnx_authors.clone())
            .filter(|a| !a.is_empty())
            .unwrap_or_else(|| vec!["PaddlePaddle".to_string()]);
        let mut cache = RepoTreeCache::load();
        if let Ok(onnx_packs) = discover_onnx_packs(&authors, &mut cache) {
            ModelCatalog::save_discovered_packs_cache(&onnx_packs);
            catalog.merge_dynamic_packs(onnx_packs);
        }
    }
    let Some(spec) = catalog.find_pack("table_slanet") else {
        return Ok(false);
    };
    download_model_pack(models_dir, spec, false, |_| {})?;
    Ok(true)
}

/// Ensure the `llama-server` Vulkan runtime is installed under `models_dir/hd/bin/` for custom VL GGUFs.
pub fn ensure_llama_server_installed(models_dir: &Path) -> Result<(), String> {
    if HdModelPaths::from_dir(models_dir).server_exe.is_file() {
        return Ok(());
    }
    let runtime_pack = ModelPackSpec {
        id: "llama_runtime".to_string(),
        tab: CatalogTab::Vl,
        kind: PackKind::VlGguf,
        folder_id: None,
        name: "llama-server Vulkan".to_string(),
        short_label: None,
        version: "latest".to_string(),
        approx_mb: "35 MB".to_string(),
        vl: None,
        files: vec![ModelFileSpec {
            rel_path: "vlm/llama-server-vulkan.archive".to_string(),
            url: LLAMA_VULKAN_LATEST_SENTINEL.to_string(),
            min_bytes: 10_000_000,
        }],
    };
    download_model_pack(models_dir, &runtime_pack, false, |_| {})
}

/// Remove a user-added custom VL GGUF folder under `models_dir/hd/custom/<name>/`.
pub fn remove_custom_vl_model(
    models_dir: &Path,
    catalog: &ModelCatalog,
    name: &str,
    cfg: &mut AppSettings,
) -> bool {
    if name.is_empty() || name.contains("..") || name.contains('/') || name.contains('\\') {
        return false;
    }
    let dir = models_dir.join("vlm").join("custom").join(name);
    if !dir.is_dir() {
        return false;
    }
    let _ = fs::remove_dir_all(&dir);
    if cfg.custom_vl_model.as_deref() == Some(name) {
        cfg.custom_vl_model = None;
        if let Some(next) = catalog.resolve_vl_paths(models_dir, None, cfg.hd_model, None) {
            cfg.hd_model = next.model_id;
            cfg.vl_pack_id = (next.custom_name.is_none()).then(|| next.key_id);
            cfg.custom_vl_model = next.custom_name;
        } else {
            cfg.hd_mode = false;
        }
    }
    true
}

/// Remove a catalog pack's files safely, preserving shared VL `mmproj` / `llama-server` files while
/// any other installed VL pack still references them.
pub fn remove_pack_files(
    models_dir: &Path,
    catalog: &ModelCatalog,
    spec: &ModelPackSpec,
    cfg: &mut AppSettings,
) -> bool {
    if !can_remove_pack(spec, models_dir) {
        return false;
    }
    let is_vl = spec.kind == PackKind::VlGguf;

    for f in &spec.files {
        if f.url == LLAMA_VULKAN_LATEST_SENTINEL {
            continue;
        }
        if is_vl && file_needed_by_other_installed_vl(models_dir, catalog, &spec.id, &f.rel_path) {
            continue;
        }
        let _ = fs::remove_file(models_dir.join(&f.rel_path));
    }

    match spec.kind {
        PackKind::DetectorMedium | PackKind::DetectorSmall => {
            if let Some(v) = spec.kind.detector_variant() {
                let sub = match v {
                    ModelVariant::Medium => "det/medium",
                    ModelVariant::Small => "det/small",
                };
                let _ = fs::remove_dir_all(models_dir.join(sub));
                if legacy_det_matches(models_dir, v) {
                    let _ = fs::remove_file(models_dir.join("det/inference.onnx"));
                    let _ = fs::remove_file(models_dir.join("det/inference.yml"));
                }
                if cfg.det_variant == v {
                    cfg.det_variant = match v {
                        ModelVariant::Medium => ModelVariant::Small,
                        ModelVariant::Small => ModelVariant::Medium,
                    };
                }
            }
        }
        PackKind::RecognizerMedium | PackKind::RecognizerSmall => {
            if let Some(v) = spec.kind.recognizer_variant() {
                let sub = match v {
                    ModelVariant::Medium => "rec/medium",
                    ModelVariant::Small => "rec/small",
                };
                let _ = fs::remove_dir_all(models_dir.join(sub));
                if legacy_rec_matches(models_dir, v) {
                    let _ = fs::remove_file(models_dir.join("rec/inference.onnx"));
                    let _ = fs::remove_file(models_dir.join("rec/inference.yml"));
                }
                if cfg.rec_variant == v {
                    cfg.rec_variant = match v {
                        ModelVariant::Medium => ModelVariant::Small,
                        ModelVariant::Small => ModelVariant::Medium,
                    };
                }
            }
        }
        PackKind::BaseTable => {
            let _ = fs::remove_dir_all(models_dir.join("table"));
        }
        PackKind::OptionalAddon => {
            if spec.id == "cyr_v6" {
                let _ = fs::remove_file(models_dir.join("rec/cyrillic-medium/model.onnx"));
            } else if spec.id == "table_ppv3_wired" {
                let _ = fs::remove_dir_all(models_dir.join("slanext_wired"));
                let _ = fs::remove_dir_all(models_dir.join("table_cls"));
            } else if spec.id == "table_ppv3_wireless" {
                let _ = fs::remove_dir_all(models_dir.join("slanext_wireless"));
            }
        }
        PackKind::VlGguf => {
            let any_vl_left = catalog
                .resolve_vl_paths(models_dir, None, cfg.hd_model, cfg.custom_vl_model.as_deref())
                .is_some();
            if !any_vl_left {
                let _ = fs::remove_dir_all(models_dir.join("vlm/bin"));
                let _ = fs::remove_dir(models_dir.join("vlm"));
                cfg.hd_mode = false;
                cfg.vl_pack_id = None;
            } else if cfg.vl_pack_id.as_deref() == Some(spec.id.as_str()) {
                if let Some(next) = catalog.resolve_vl_paths(
                    models_dir,
                    None,
                    cfg.hd_model,
                    cfg.custom_vl_model.as_deref(),
                ) {
                    cfg.hd_model = next.model_id;
                    cfg.vl_pack_id = next.custom_name.is_none().then(|| next.key_id);
                    cfg.custom_vl_model = next.custom_name;
                }
            }
        }
    }

    let _guard = MANIFEST_LOCK.lock();
    let mut manifest = InstalledManifest::load(models_dir);
    manifest.remove(&spec.id);
    for f in &spec.files {
        if f.url != LLAMA_VULKAN_LATEST_SENTINEL && !models_dir.join(&f.rel_path).is_file() {
            manifest.remove_file_hash(&f.rel_path);
        }
    }
    if spec.kind == PackKind::VlGguf && !HdModelPaths::from_dir(models_dir).server_exe.is_file() {
        manifest.llama_tag = None;
    }
    manifest.save(models_dir);
    true
}

/// Every installed model pack is removable—users are never locked into keeping shipped models.
/// Folder names under `custom/<kind>` that hold every file in `needed`.
#[must_use]
pub fn discover_custom_onnx(models_dir: &Path, kind: &str, needed: &[&str]) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(models_dir.join("custom").join(kind))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| needed.iter().all(|f| e.path().join(f).is_file()))
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}

/// Download `inference.onnx` + `inference.yml` from a Hugging Face repo into `custom/`.
/// A yml with a character dictionary is a recognizer, otherwise a detector.
pub fn add_custom_onnx(models_dir: &Path, input: &str) -> Result<String, String> {
    let trimmed = input.trim().trim_end_matches('/');
    let path = trimmed.strip_prefix("https://huggingface.co/").unwrap_or(trimmed);
    let mut parts = path.split('/');
    let (Some(owner), Some(repo)) = (parts.next(), parts.next()) else {
        return Err("Enter a repo as owner/repo".to_string());
    };
    let safe = |s: &str| {
        !s.is_empty()
            && !s.starts_with('.')
            && s.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
    };
    if !safe(owner) || !safe(repo) {
        return Err("Enter a repo as owner/repo".to_string());
    }
    let custom = models_dir.join("custom");
    if ["det", "rec"].iter().any(|k| custom.join(k).join(repo).exists()) {
        return Err(format!("{repo} is already added"));
    }
    let staging = custom.join(format!(".part-{repo}"));
    fs::create_dir_all(&staging).map_err(|e| e.to_string())?;
    let base = format!("https://huggingface.co/{owner}/{repo}/resolve/main");
    let result = (|| -> Result<String, String> {
        for file in ["inference.yml", "inference.onnx"] {
            run_curl_download(&format!("{base}/{file}"), &staging.join(file))
                .map_err(|e| format!("{file}: {e}"))?;
        }
        let yml = fs::read_to_string(staging.join("inference.yml")).map_err(|e| e.to_string())?;
        let kind = if yml.contains("character_dict") { "rec" } else { "det" };
        fs::create_dir_all(custom.join(kind)).map_err(|e| e.to_string())?;
        fs::rename(&staging, custom.join(kind).join(repo)).map_err(|e| e.to_string())?;
        Ok(format!("Added {repo}. Click Use to switch to it."))
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result
}

#[must_use]
pub fn can_remove_pack(_spec: &ModelPackSpec, _models_dir: &Path) -> bool {
    true
}

/// Recompute `PackStatus` for every pack in `catalog` and return the set of installed pack IDs
/// that have a newer version available in `catalog` vs `models/installed.json`.
pub fn refresh_pack_states(
    models_dir: &Path,
    catalog: &ModelCatalog,
    cfg: &AppSettings,
    map: &mut HashMap<String, PackStatus>,
) -> HashSet<String> {
    let det_med_inst = is_det_installed(models_dir, ModelVariant::Medium);
    let det_sml_inst = is_det_installed(models_dir, ModelVariant::Small);
    let active_det = if is_det_installed(models_dir, cfg.det_variant) {
        cfg.det_variant
    } else if det_med_inst {
        ModelVariant::Medium
    } else {
        ModelVariant::Small
    };

    let rec_med_inst = is_rec_installed(models_dir, ModelVariant::Medium);
    let rec_sml_inst = is_rec_installed(models_dir, ModelVariant::Small);
    let active_rec = if is_rec_installed(models_dir, cfg.rec_variant) {
        cfg.rec_variant
    } else if rec_med_inst {
        ModelVariant::Medium
    } else {
        ModelVariant::Small
    };

    let active_vl = catalog.resolve_vl_paths(
        models_dir,
        cfg.vl_pack_id.as_deref(),
        cfg.hd_model,
        cfg.custom_vl_model.as_deref(),
    );
    let active_catalog_vl_id = active_vl
        .as_ref()
        .filter(|p| p.custom_name.is_none())
        .map(|p| p.key_id.as_str());

    let embedded = ModelCatalog::embedded();
    let manifest = InstalledManifest::load(models_dir);
    let mut updates = HashSet::new();

    for pack in &catalog.packs {
        let (inst, in_use) = match pack.kind {
            PackKind::DetectorMedium => (det_med_inst, det_med_inst && active_det == ModelVariant::Medium),
            PackKind::DetectorSmall => (det_sml_inst, det_sml_inst && active_det == ModelVariant::Small),
            PackKind::RecognizerMedium => (rec_med_inst, rec_med_inst && active_rec == ModelVariant::Medium),
            PackKind::RecognizerSmall => (rec_sml_inst, rec_sml_inst && active_rec == ModelVariant::Small),
            PackKind::BaseTable => {
                let ok = all_non_archive_files_present(models_dir, pack);
                (ok, ok)
            }
            PackKind::OptionalAddon => {
                let ok = is_addon_installed(models_dir, pack);
                let enabled = match pack.id.as_str() {
                    "cyr_v6" => {
                        cfg.use_cyrillic_model && cfg.cyrillic_variant == ModelVariant::Medium
                    }
                    "cyr_small" => {
                        cfg.use_cyrillic_model && cfg.cyrillic_variant == ModelVariant::Small
                    }
                    "doc_ori" => cfg.use_doc_ori,
                    "line_ori" => cfg.use_line_ori,
                    "table_ppv3_wired" | "table_ppv3_wireless" => cfg.use_pp_structure_table,
                    _ => true,
                };
                (ok, ok && enabled)
            }
            PackKind::VlGguf => {
                let ok = catalog
                    .vl_paths_for_pack(models_dir, pack)
                    .is_some_and(|p| p.is_ready());
                (ok, ok && active_catalog_vl_id == Some(pack.id.as_str()))
            }
        };

        if inst && manifest.is_update_available(pack, &embedded) {
            updates.insert(pack.id.clone());
        }

        if matches!(map.get(&pack.id), Some(PackStatus::Downloading(_))) {
            continue;
        }
        let replaced = match pack.kind {
            PackKind::DetectorMedium | PackKind::DetectorSmall => cfg.custom_det.as_ref().is_some_and(
                |n| models_dir.join("custom/det").join(n).join("inference.onnx").is_file(),
            ),
            PackKind::RecognizerMedium | PackKind::RecognizerSmall => cfg.custom_rec.as_ref().is_some_and(
                |n| models_dir.join("custom/rec").join(n).join("inference.onnx").is_file(),
            ),
            _ => false,
        };
        let in_use = in_use && !replaced;
        let st = if !inst {
            PackStatus::Available
        } else if in_use {
            PackStatus::InUse
        } else {
            PackStatus::Installed
        };
        map.insert(pack.id.clone(), st);
    }

    updates
}

/// Merge `catalog_updates` and upstream Hugging Face `upstream_updates` into `map`'s displayed set
/// for packs that are currently installed.
#[must_use]
pub fn merge_updates(
    catalog_updates: HashSet<String>,
    upstream_updates: &HashSet<String>,
    pack_states: &HashMap<String, PackStatus>,
) -> HashSet<String> {
    let mut combined = catalog_updates;
    for id in upstream_updates {
        if matches!(
            pack_states.get(id),
            Some(PackStatus::Installed | PackStatus::InUse)
        ) {
            combined.insert(id.clone());
        }
    }
    combined
}

/// Result of checking both `catalog_url` (`models.json`) and upstream Hugging Face / `llama.cpp` releases.
#[derive(Debug, Clone)]
pub struct UpdateCheckResult {
    pub catalog: Option<ModelCatalog>,
    pub catalog_updates: HashSet<String>,
    pub upstream_updates: HashSet<String>,
    pub llama_update_tag: Option<String>,
    pub newer_vl_release: Option<String>,
    pub error: Option<String>,
}

/// True when `pack` is currently installed on disk under `models_dir`.
#[must_use]
pub fn is_pack_installed_on_disk(
    models_dir: &Path,
    catalog: &ModelCatalog,
    pack: &ModelPackSpec,
) -> bool {
    match pack.kind {
        PackKind::DetectorMedium => is_det_installed(models_dir, ModelVariant::Medium),
        PackKind::DetectorSmall => is_det_installed(models_dir, ModelVariant::Small),
        PackKind::RecognizerMedium => is_rec_installed(models_dir, ModelVariant::Medium),
        PackKind::RecognizerSmall => is_rec_installed(models_dir, ModelVariant::Small),
        PackKind::BaseTable => all_non_archive_files_present(models_dir, pack),
        PackKind::OptionalAddon => is_addon_installed(models_dir, pack),
        PackKind::VlGguf => catalog
            .vl_paths_for_pack(models_dir, pack)
            .is_some_and(|p| p.is_ready()),
    }
}

/// Download and install the latest `llama-server` Vulkan runtime under `models_dir/hd/bin/`,
/// recording the installed tag in `models/installed.json`.
pub fn update_llama_server(models_dir: &Path) -> Result<String, String> {
    let tag = resolve_latest_llama_tag().unwrap_or_else(|| LLAMA_FALLBACK_TAG.to_string());
    let url = llama_vulkan_asset_for_tag(&tag);
    let hd_dir = models_dir.join("vlm");
    fs::create_dir_all(&hd_dir)
        .map_err(|e| format!("create dir {} failed: {e}", hd_dir.display()))?;
    let part_path = hd_dir.join("llama-server-vulkan.archive.part");
    run_curl_download(&url, &part_path)?;
    let size = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    if size < 10_000_000 {
        let _ = fs::remove_file(&part_path);
        return Err("llama-server archive incomplete".to_string());
    }

    let bin_dir = hd_dir.join("bin");
    let stage_dir = hd_dir.join("bin.part");
    let _ = fs::remove_dir_all(&stage_dir);
    fs::create_dir_all(&stage_dir)
        .map_err(|e| format!("create dir {} failed: {e}", stage_dir.display()))?;
    let extract_res = extract_archive(&part_path, &stage_dir);
    let _ = fs::remove_file(&part_path);
    if let Err(err) = extract_res {
        let _ = fs::remove_dir_all(&stage_dir);
        return Err(err);
    }
    if !has_llama_server_in(&stage_dir) {
        let _ = fs::remove_dir_all(&stage_dir);
        return Err("extracted archive missing llama-server".to_string());
    }
    if bin_dir.exists() {
        let _ = fs::remove_dir_all(&bin_dir);
    }
    fs::rename(&stage_dir, &bin_dir)
        .map_err(|e| format!("rename {} failed: {e}", bin_dir.display()))?;

    let _guard = MANIFEST_LOCK.lock();
    let mut manifest = InstalledManifest::load(models_dir);
    manifest.llama_tag = Some(tag.clone());
    manifest.save(models_dir);
    Ok(tag)
}

/// Check for updates across:
/// 1. Remote `models.json` (`cfg.catalog_url`, if non-empty)
/// 2. Upstream Hugging Face `lfs.oid` (SHA-256) / git `oid` for every installed pack
/// 3. Latest `llama.cpp` Vulkan release tag if `llama-server` is installed
pub fn check_all_updates(
    models_dir: &Path,
    current_catalog: &ModelCatalog,
    cfg: &AppSettings,
) -> UpdateCheckResult {
    let mut first_err: Option<String> = None;
    let mut refreshed_catalog: Option<ModelCatalog> = None;
    let mut active_catalog = current_catalog.clone();

    if !cfg.catalog_url.trim().is_empty() {
        match ModelCatalog::refresh_remote(&cfg.catalog_url) {
            Ok(mut new_cat) => {
                let mut cache = RepoTreeCache::load();
                for folder in new_cat.all_vl_repos() {
                    if let Ok(dyn_p) = resolve_folder_packs(&folder, &mut cache, false) {
                        new_cat.merge_dynamic_packs(dyn_p);
                    }
                }
                active_catalog = new_cat.clone();
                refreshed_catalog = Some(new_cat);
            }
            Err(err) => {
                first_err = Some(err);
            }
        }
    }

    // Discover latest ONNX models from configured Hugging Face orgs (e.g. `PaddlePaddle`, `metrika-labs`).
    let onnx_authors = active_catalog
        .discovery
        .as_ref()
        .map(|d| d.onnx_authors.clone())
        .filter(|a| !a.is_empty())
        .unwrap_or_else(|| vec!["PaddlePaddle".to_string(), "metrika-labs".to_string()]);
    let mut cache = RepoTreeCache::load();
    match discover_onnx_packs(&onnx_authors, &mut cache) {
        Ok(onnx_packs) if !onnx_packs.is_empty() => {
            ModelCatalog::save_discovered_packs_cache(&onnx_packs);
            active_catalog.merge_dynamic_packs(onnx_packs);
            refreshed_catalog = Some(active_catalog.clone());
        }
        Ok(_) => {}
        Err(err) => {
            if first_err.is_none() {
                first_err = Some(err);
            }
        }
    }

    // Auto-discover all official `PaddlePaddle/PaddleOCR-VL-*-GGUF` releases and resolve uncached VL repos.
    if let Ok(official_vl) = discover_official_paddle_vl_repos() {
        let mut store = DiscoveredVlRepoStore::load();
        if store.merge_and_save(official_vl) {
            refreshed_catalog = Some(active_catalog.clone());
        }
    }
    // Always populate VL packs from cache (and fetch any uncached VL repo) so `active_catalog`
    // never drops cached VL entries when `discovered_packs.json` refreshes.
    let mut vl_cache_updated = false;
    for folder in active_catalog.all_vl_repos() {
        let has_cached = folder.repos.iter().all(|r| cache.repos.contains_key(r))
            && folder
                .chat_template_repo
                .as_ref()
                .is_none_or(|tr| cache.repos.contains_key(tr));
        if let Ok(dyn_p) = resolve_folder_packs(&folder, &mut cache, !has_cached) {
            if !dyn_p.is_empty() {
                active_catalog.merge_dynamic_packs(dyn_p);
                vl_cache_updated = true;
            }
        }
    }
    merge_local_hd_gguf_packs(models_dir, &mut active_catalog);
    if vl_cache_updated {
        refreshed_catalog = Some(active_catalog.clone());
    }

    let embedded = ModelCatalog::embedded();
    let installed_packs: Vec<ModelPackSpec> = active_catalog
        .packs
        .iter()
        .filter(|p| is_pack_installed_on_disk(models_dir, &active_catalog, p))
        .cloned()
        .collect();

    let mut catalog_updates = HashSet::new();
    let mut upstream_updates = HashSet::new();

    // Deduplicate Hugging Face tree API queries per `(repo_id, branch)`.
    let mut repo_trees: HashMap<(String, String), Vec<HfFileEntry>> = HashMap::new();
    for pack in &installed_packs {
        for file in &pack.files {
            if let Some((repo_id, branch, _)) = parse_hf_resolve_url(&file.url) {
                let key = (repo_id, branch);
                if !repo_trees.contains_key(&key) {
                    match fetch_hf_repo_tree_at(&key.0, &key.1) {
                        Ok(tree) => {
                            repo_trees.insert(key, tree);
                        }
                        Err(err) => {
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                            repo_trees.insert(key, Vec::new());
                        }
                    }
                }
            }
        }
    }

    // Update RepoTreeCache with fresh `main` listings so offline VL views also get latest `oid`s.
    let mut cache = RepoTreeCache::load();
    let mut cache_dirty = false;
    for ((repo_id, branch), tree) in &repo_trees {
        if branch == "main" && !tree.is_empty() {
            cache.repos.insert(repo_id.clone(), tree.clone());
            cache_dirty = true;
        }
    }
    if cache_dirty {
        cache.save();
    }

    let mut manifest = InstalledManifest::load(models_dir);
    let mut manifest_dirty = false;

    for pack in &installed_packs {
        if manifest.is_update_available(pack, &embedded) {
            catalog_updates.insert(pack.id.clone());
        }

        for file in &pack.files {
            if file.url == LLAMA_VULKAN_LATEST_SENTINEL {
                continue;
            }
            let Some((repo_id, branch, file_path)) = parse_hf_resolve_url(&file.url) else {
                continue;
            };
            let Some(tree) = repo_trees.get(&(repo_id, branch)) else {
                continue;
            };
            let Some(remote_entry) = tree.iter().find(|e| e.path == file_path) else {
                continue;
            };
            if remote_entry.oid.is_empty() {
                continue;
            }
            let local_path = models_dir.join(&file.rel_path);
            if !local_path.is_file() {
                continue;
            }

            if remote_entry.is_lfs {
                let remote_fp = format!("sha256:{}", remote_entry.oid);
                if let Some(local_fp) =
                    local_sha256_fingerprint(&local_path, &file.rel_path, &mut manifest, &mut manifest_dirty)
                {
                    if local_fp != remote_fp {
                        upstream_updates.insert(pack.id.clone());
                    }
                }
            } else {
                let remote_fp = format!("git:{}", remote_entry.oid);
                if let Some(prev) = manifest.file_hashes.get(&file.rel_path) {
                    if prev.fingerprint.starts_with("git:") && prev.fingerprint != remote_fp {
                        upstream_updates.insert(pack.id.clone());
                    }
                }
            }
        }
    }

    let llama_update_tag = if HdModelPaths::from_dir(models_dir).server_exe.is_file() {
        resolve_latest_llama_tag().filter(|tag| manifest.llama_tag.as_deref() != Some(tag.as_str()))
    } else {
        None
    };

    if manifest_dirty {
        let _guard = MANIFEST_LOCK.lock();
        let mut latest = InstalledManifest::load(models_dir);
        for (k, v) in manifest.file_hashes {
            latest.file_hashes.entry(k).or_insert(v);
        }
        latest.save(models_dir);
    }

    let newer_vl_release = newer_paddle_vl_available(&active_catalog, models_dir);

    UpdateCheckResult {
        catalog: refreshed_catalog,
        catalog_updates,
        upstream_updates,
        llama_update_tag,
        newer_vl_release,
        error: first_err,
    }
}

fn file_size_and_mtime(path: &Path) -> Option<(u64, u64)> {
    let meta = fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    Some((meta.len(), mtime))
}

fn local_sha256_fingerprint(
    path: &Path,
    rel_path: &str,
    manifest: &mut InstalledManifest,
    dirty: &mut bool,
) -> Option<String> {
    let (size, mtime) = file_size_and_mtime(path)?;
    if let Some(cached) = manifest.file_hashes.get(rel_path) {
        if cached.size == size
            && cached.mtime_secs == mtime
            && cached.fingerprint.starts_with("sha256:")
        {
            return Some(cached.fingerprint.clone());
        }
    }
    let hex = sha256_file(path).ok()?;
    let fp = format!("sha256:{hex}");
    manifest.record_file_hash(rel_path, fp.clone(), size, mtime);
    *dirty = true;
    Some(fp)
}

fn record_installed_file_fingerprint(
    path: &Path,
    file: &ModelFileSpec,
    tree_cache: &RepoTreeCache,
    manifest: &mut InstalledManifest,
) {
    let Some((size, mtime)) = file_size_and_mtime(path) else {
        return;
    };
    if let Some((repo_id, branch, file_path)) = parse_hf_resolve_url(&file.url) {
        if branch == "main" {
            if let Some(entry) = tree_cache
                .repos
                .get(&repo_id)
                .and_then(|list| list.iter().find(|e| e.path == file_path))
            {
                if !entry.is_lfs && !entry.oid.is_empty() {
                    manifest.record_file_hash(
                        &file.rel_path,
                        format!("git:{}", entry.oid),
                        size,
                        mtime,
                    );
                    return;
                }
            }
        }
    }
    if let Ok(hex) = sha256_file(path) {
        manifest.record_file_hash(&file.rel_path, format!("sha256:{hex}"), size, mtime);
    }
}

fn all_non_archive_files_present(models_dir: &Path, pack: &ModelPackSpec) -> bool {
    pack.files
        .iter()
        .filter(|f| f.url != LLAMA_VULKAN_LATEST_SENTINEL)
        .all(|f| models_dir.join(&f.rel_path).is_file())
}

fn is_addon_installed(models_dir: &Path, pack: &ModelPackSpec) -> bool {
    if pack.id == "cyr_small" {
        return models_dir.join("rec/cyrillic-small/inference.onnx").is_file()
            && models_dir.join("rec/cyrillic-small/inference.yml").is_file();
    }
    if pack.id == "cyr_v6" {
        let has_onnx = models_dir.join("rec/cyrillic-medium/inference.onnx").is_file()
            || models_dir.join("rec/cyrillic-medium/model.onnx").is_file();
        return has_onnx && models_dir.join("rec/cyrillic-medium/inference.yml").is_file();
    }
    all_non_archive_files_present(models_dir, pack)
}

fn file_needed_by_other_installed_vl(
    models_dir: &Path,
    catalog: &ModelCatalog,
    removing_id: &str,
    rel_path: &str,
) -> bool {
    catalog.packs.iter().any(|p| {
        if p.id == removing_id || p.kind != PackKind::VlGguf {
            return false;
        }
        let Some(vl) = &p.vl else {
            return false;
        };
        let other_present = models_dir.join(&vl.model_rel).is_file();
        other_present && p.files.iter().any(|f| f.rel_path == rel_path)
    })
}

fn legacy_det_matches(models_dir: &Path, variant: ModelVariant) -> bool {
    let len = fs::metadata(models_dir.join("det/inference.onnx"))
        .map(|m| m.len())
        .unwrap_or(0);
    match variant {
        // Medium det is ~17 MB (FP32) or ~8.5 MB (FP16); Small det is ~6 MB (FP32).
        ModelVariant::Medium => len > 7_500_000,
        ModelVariant::Small => len > 100_000 && len <= 7_500_000,
    }
}

fn legacy_rec_matches(models_dir: &Path, variant: ModelVariant) -> bool {
    let len = fs::metadata(models_dir.join("rec/inference.onnx"))
        .map(|m| m.len())
        .unwrap_or(0);
    match variant {
        // Medium rec is ~90 MB (FP32) or ~45 MB (FP16); Small rec is ~15 MB (FP32).
        ModelVariant::Medium => len > 25_000_000,
        ModelVariant::Small => len > 100_000 && len <= 25_000_000,
    }
}

fn is_det_installed(models_dir: &Path, variant: ModelVariant) -> bool {
    let sub = match variant {
        ModelVariant::Medium => "det/medium/inference.onnx",
        ModelVariant::Small => "det/small/inference.onnx",
    };
    models_dir.join(sub).is_file() || legacy_det_matches(models_dir, variant)
}

fn is_rec_installed(models_dir: &Path, variant: ModelVariant) -> bool {
    let (onnx, yml) = match variant {
        ModelVariant::Medium => ("rec/medium/inference.onnx", "rec/medium/inference.yml"),
        ModelVariant::Small => ("rec/small/inference.onnx", "rec/small/inference.yml"),
    };
    (models_dir.join(onnx).is_file() && models_dir.join(yml).is_file())
        || legacy_rec_matches(models_dir, variant)
}

fn llama_vulkan_asset_for_tag(tag: &str) -> String {
    #[cfg(windows)]
    {
        format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{tag}/llama-{tag}-bin-win-vulkan-x64.zip"
        )
    }
    #[cfg(all(not(windows), target_arch = "aarch64"))]
    {
        format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{tag}/llama-{tag}-bin-ubuntu-vulkan-arm64.tar.gz"
        )
    }
    #[cfg(all(not(windows), not(target_arch = "aarch64")))]
    {
        format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{tag}/llama-{tag}-bin-ubuntu-vulkan-x64.tar.gz"
        )
    }
}

/// Resolve the latest `llama.cpp` release tag (e.g. `"b12657"`) from GitHub releases.
#[must_use]
pub fn resolve_latest_llama_tag() -> Option<String> {
    let mut cmd = curl_command();
    #[cfg(windows)]
    cmd.args(["-fsSLI", "--ssl-no-revoke", "--connect-timeout", "15", "-o", "NUL"]);
    #[cfg(not(windows))]
    cmd.args(["-fsSLI", "--connect-timeout", "15", "-o", "/dev/null"]);
    cmd.args([
        "-w",
        "%{url_effective}",
        "https://github.com/ggml-org/llama.cpp/releases/latest",
    ]);

    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let final_url = String::from_utf8_lossy(&output.stdout);
    let (_, tail) = final_url.trim().split_once("/releases/tag/")?;
    let tag = tail.split(['/', '?', '#']).next().unwrap_or("");
    if tag.starts_with('b')
        && tag.len() >= 4
        && tag[1..].chars().all(|c| c.is_ascii_digit())
    {
        Some(tag.to_string())
    } else {
        None
    }
}

fn run_curl_download(url: &str, dest: &Path) -> Result<(), String> {
    let mut cmd = curl_command();
    #[cfg(windows)]
    cmd.args(["-fL", "--ssl-no-revoke", "--http1.1"]);
    #[cfg(not(windows))]
    cmd.args(["-fL", "--http1.1"]);
    let status = cmd
        .args([
            "--retry",
            "3",
            "--connect-timeout",
            "15",
            "--speed-time",
            "45",
            "--speed-limit",
            "10240",
            "-o",
        ])
        .arg(dest)
        .arg(url)
        .status()
        .map_err(|e| format!("curl failed: {e}"))?;
    if !status.success() {
        return Err(format!("download failed ({status})"));
    }
    Ok(())
}

fn extract_archive(archive: &Path, dst_dir: &Path) -> Result<(), String> {
    let mut cmd = tar_command();
    let status = cmd
        .args(["-xf"])
        .arg(archive)
        .arg("-C")
        .arg(dst_dir)
        .status()
        .map_err(|e| format!("tar failed: {e}"))?;
    if !status.success() {
        return Err(format!("extract failed ({status})"));
    }
    Ok(())
}

fn curl_command() -> Command {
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

fn tar_command() -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let mut c = Command::new("tar.exe");
        c.creation_flags(CREATE_NO_WINDOW);
        c
    }
    #[cfg(not(windows))]
    {
        Command::new("tar")
    }
}

fn has_llama_server_in(dir: &Path) -> bool {
    let exe_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    if dir.join(exe_name).is_file() {
        return true;
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            if entry.path().join(exe_name).is_file() {
                return true;
            }
        }
    }
    false
}