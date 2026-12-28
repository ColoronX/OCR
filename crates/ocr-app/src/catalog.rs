//! Data-driven `models.json` catalog loader, strict remote security validator,
//! and local `models/installed.json` version tracker.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use ocr_core::hd::{HdModelPaths, VlPromptPreset, discover_custom_vl_models};
use ocr_core::{HdModelId, ModelVariant};
use serde::{Deserialize, Serialize};

use crate::settings::AppSettings;

pub const DEFAULT_MODELS_JSON: &str = include_str!("../models.json");
pub const LLAMA_VULKAN_LATEST_SENTINEL: &str = "llama-cpp-vulkan-latest";
const MAX_REMOTE_CATALOG_BYTES: usize = 512 * 1024;

const ALLOWED_DOWNLOAD_HOSTS: &[&str] = &[
    "huggingface.co",
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "raw.githubusercontent.com",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogTab {
    Core,
    TablesOther,
    Vl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogKind {
    DetectorMedium,
    DetectorSmall,
    RecognizerMedium,
    RecognizerSmall,
    BaseTable,
    OptionalAddon,
    VlGguf,
}

impl CatalogKind {
    #[must_use]
    pub fn detector_variant(self) -> Option<ModelVariant> {
        match self {
            Self::DetectorMedium => Some(ModelVariant::Medium),
            Self::DetectorSmall => Some(ModelVariant::Small),
            _ => None,
        }
    }

    #[must_use]
    pub fn recognizer_variant(self) -> Option<ModelVariant> {
        match self {
            Self::RecognizerMedium => Some(ModelVariant::Medium),
            Self::RecognizerSmall => Some(ModelVariant::Small),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogFile {
    pub rel_path: String,
    pub url: String,
    pub min_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogVlSpec {
    pub model_rel: String,
    pub mmproj_rel: String,
    #[serde(default)]
    pub chat_template_rel: Option<String>,
    #[serde(default = "default_prompt_preset")]
    pub prompt_preset: String,
    #[serde(default)]
    pub custom_prompt: Option<String>,
    #[serde(default = "default_true")]
    pub flash_attn: bool,
}

fn default_prompt_preset() -> String {
    "verbatim".to_string()
}

fn default_true() -> bool {
    true
}

/// Expandable VL model folder backed by one or more Hugging Face GGUF repositories.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogVlRepo {
    pub id: String,
    pub name: String,
    pub repos: Vec<String>,
    #[serde(default)]
    pub mmproj_rel: Option<String>,
    #[serde(default)]
    pub mmproj_url: Option<String>,
    #[serde(default)]
    pub mmproj_min_bytes: Option<u64>,
    #[serde(default)]
    pub chat_template_repo: Option<String>,
    #[serde(default)]
    pub chat_template_rel: Option<String>,
    #[serde(default)]
    pub chat_template_url: Option<String>,
    #[serde(default = "default_prompt_preset")]
    pub prompt_preset: String,
    #[serde(default = "default_true")]
    pub flash_attn: bool,
    #[serde(default)]
    pub user_added: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogDiscovery {
    #[serde(default)]
    pub onnx_authors: Vec<String>,
    #[serde(default)]
    pub vl_authors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogPack {
    pub id: String,
    pub tab: CatalogTab,
    pub kind: CatalogKind,
    #[serde(default)]
    pub folder_id: Option<String>,
    pub name: String,
    #[serde(default)]
    pub short_label: Option<String>,
    pub version: String,
    pub approx_mb: String,
    #[serde(default)]
    pub vl: Option<CatalogVlSpec>,
    #[serde(default)]
    pub files: Vec<CatalogFile>,
}

impl CatalogPack {
    #[must_use]
    pub fn display_short_label(&self) -> &str {
        self.short_label.as_deref().unwrap_or(self.name.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCatalog {
    pub schema_version: u32,
    #[serde(default)]
    pub catalog_version: String,
    #[serde(default)]
    pub discovery: Option<CatalogDiscovery>,
    #[serde(default)]
    pub vl_repos: Vec<CatalogVlRepo>,
    #[serde(default)]
    pub packs: Vec<CatalogPack>,
}

impl ModelCatalog {
    /// Parse the built-in `crates/ocr-app/models.json` embedded at compile time.
    #[must_use]
    pub fn embedded() -> Self {
        Self::parse_and_validate(DEFAULT_MODELS_JSON).unwrap_or_else(|_| Self {
            schema_version: 1,
            catalog_version: String::new(),
            discovery: None,
            vl_repos: Vec::new(),
            packs: Vec::new(),
        })
    }

    /// All VL folders: catalog folders, auto-discovered official PaddleOCR-VL (>= 1.8) repos,
    /// and any user-added Hugging Face repos.
    #[must_use]
    pub fn all_vl_repos(&self) -> Vec<CatalogVlRepo> {
        let mut out: Vec<CatalogVlRepo> = self
            .vl_repos
            .iter()
            .filter(|r| is_kept_vl_repo(r))
            .cloned()
            .collect();
        for disc in DiscoveredVlRepoStore::load().repos {
            if is_kept_vl_repo(&disc) && !out.iter().any(|r| r.id == disc.id) {
                out.push(disc);
            }
        }
        for user_repo in CustomVlRepoStore::load().repos {
            if !out.iter().any(|r| r.id == user_repo.id) {
                out.push(user_repo);
            }
        }
        sort_paddle_vl_folders_newest_first(&mut out);
        out
    }

    /// Merge dynamically discovered Hugging Face packs into `self.packs`, updating existing IDs
    /// when fresh discovery metadata arrives.
    pub fn merge_dynamic_packs(&mut self, dynamic: Vec<CatalogPack>) {
        for pack in dynamic {
            if let Some(existing) = self.packs.iter_mut().find(|p| p.id == pack.id) {
                *existing = pack;
            } else {
                self.packs.push(pack);
            }
        }
    }

    /// Path where dynamically discovered ONNX/VL packs are cached for offline use.
    #[must_use]
    pub fn discovered_packs_cache_path() -> PathBuf {
        let cfg = AppSettings::default_config_path();
        cfg.parent().map_or_else(
            || PathBuf::from("discovered_packs.json"),
            |p| p.join("discovered_packs.json"),
        )
    }

    /// Load cached discovered packs from `<config_dir>/discovered_packs.json`.
    #[must_use]
    pub fn load_discovered_packs_cache() -> Vec<CatalogPack> {
        fs::read_to_string(Self::discovered_packs_cache_path())
            .ok()
            .map(|raw| ocr_core::migrate_layout_paths(&raw))
            .and_then(|raw| serde_json::from_str::<Vec<CatalogPack>>(&raw).ok())
            .unwrap_or_default()
    }

    /// Atomically persist dynamically discovered packs to `<config_dir>/discovered_packs.json`.
    pub fn save_discovered_packs_cache(packs: &[CatalogPack]) {
        let path = Self::discovered_packs_cache_path();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let part = path.with_extension("json.part");
        if let Ok(json) = serde_json::to_string_pretty(packs) {
            if fs::write(&part, json).is_ok() {
                if path.exists() {
                    let _ = fs::remove_file(&path);
                }
                let _ = fs::rename(&part, &path);
            }
        }
    }

    /// Path where a remotely refreshed `models.json` is cached next to `config.ini`.
    #[must_use]
    pub fn cache_path() -> PathBuf {
        let cfg = AppSettings::default_config_path();
        cfg.parent()
            .map_or_else(|| PathBuf::from("models.json"), |p| p.join("models.json"))
    }

    /// Load the cached `models.json` if valid, otherwise fall back to the embedded default.
    #[must_use]
    pub fn load_cached_or_default() -> Self {
        let cache = Self::cache_path();
        if let Ok(raw) = fs::read_to_string(&cache) {
            if let Ok(cat) = Self::parse_and_validate(&raw) {
                return cat;
            }
        }
        Self::embedded()
    }

    /// Parse and strictly validate a JSON catalog (schema version, safe relative paths, HTTPS host allowlist).
    pub fn parse_and_validate(raw: &str) -> Result<Self, String> {
        if raw.len() > MAX_REMOTE_CATALOG_BYTES {
            return Err("catalog exceeds 512 KB size limit".to_string());
        }
        let cat: Self =
            serde_json::from_str(raw).map_err(|e| format!("invalid models.json: {e}"))?;
        cat.validate()?;
        Ok(cat)
    }

    /// Fetch and validate a remote `models.json` over HTTPS, caching it atomically on success.
    pub fn refresh_remote(url: &str) -> Result<Self, String> {
        let trimmed = url.trim();
        if !trimmed.starts_with("https://") {
            return Err("catalog_url must use https://".to_string());
        }
        let mut cmd = curl_cmd();
        #[cfg(windows)]
        cmd.args(["-fsSL", "--ssl-no-revoke"]);
        #[cfg(not(windows))]
        cmd.args(["-fsSL"]);
        let out = cmd
            .args(["--connect-timeout", "10", "--max-time", "20", trimmed])
            .output()
            .map_err(|e| format!("curl failed: {e}"))?;
        if !out.status.success() {
            return Err(format!("catalog fetch failed ({})", out.status));
        }
        let raw =
            String::from_utf8(out.stdout).map_err(|_| "catalog is not valid UTF-8".to_string())?;
        let catalog = Self::parse_and_validate(&raw)?;

        let cache = Self::cache_path();
        if let Some(parent) = cache.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let part = cache.with_extension("json.part");
        if fs::write(&part, &raw).is_ok() {
            if cache.exists() {
                let _ = fs::remove_file(&cache);
            }
            let _ = fs::rename(&part, &cache);
        }
        Ok(catalog)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 {
            return Err(format!(
                "unsupported models.json schema_version {} (expected 1)",
                self.schema_version
            ));
        }
        if self.packs.is_empty() && self.discovery.is_none() && self.vl_repos.is_empty() {
            return Err("models.json contains no packs or discovery rules".to_string());
        }
        for pack in &self.packs {
            if pack.id.is_empty()
                || pack.id.len() > 64
                || !pack
                    .id
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
            {
                return Err(format!("invalid pack id `{}`", pack.id));
            }
            if pack.files.is_empty() {
                return Err(format!("pack `{}` has no files", pack.id));
            }
            for f in &pack.files {
                if !is_safe_rel_path(&f.rel_path) {
                    return Err(format!("unsafe rel_path `{}` in pack `{}`", f.rel_path, pack.id));
                }
                if !is_allowed_download_url(&f.url) {
                    return Err(format!("disallowed URL `{}` in pack `{}`", f.url, pack.id));
                }
            }
            if let Some(vl) = &pack.vl {
                if !is_safe_rel_path(&vl.model_rel) || !is_safe_rel_path(&vl.mmproj_rel) {
                    return Err(format!("unsafe VL file path in pack `{}`", pack.id));
                }
                if let Some(tmpl) = &vl.chat_template_rel {
                    if !is_safe_rel_path(tmpl) {
                        return Err(format!("unsafe chat_template_rel in pack `{}`", pack.id));
                    }
                }
            } else if pack.kind == CatalogKind::VlGguf {
                return Err(format!("VL pack `{}` missing `vl` metadata", pack.id));
            }
        }
        for folder in &self.vl_repos {
            if folder.id.is_empty()
                || !folder
                    .id
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
            {
                return Err(format!("invalid vl_repo id `{}`", folder.id));
            }
            if let Some(rel) = &folder.mmproj_rel {
                if !is_safe_rel_path(rel) {
                    return Err(format!("unsafe mmproj_rel in vl_repo `{}`", folder.id));
                }
            }
            if let Some(url) = &folder.mmproj_url {
                if !is_allowed_download_url(url) {
                    return Err(format!("disallowed mmproj_url in vl_repo `{}`", folder.id));
                }
            }
            if let Some(rel) = &folder.chat_template_rel {
                if !is_safe_rel_path(rel) {
                    return Err(format!("unsafe chat_template_rel in vl_repo `{}`", folder.id));
                }
            }
            if let Some(url) = &folder.chat_template_url {
                if !is_allowed_download_url(url) {
                    return Err(format!("disallowed chat_template_url in vl_repo `{}`", folder.id));
                }
            }
            if let Some(tmpl_repo) = &folder.chat_template_repo {
                if !tmpl_repo.contains('/') || tmpl_repo.contains("..") || tmpl_repo.contains('\\') {
                    return Err(format!("invalid chat_template_repo in vl_repo `{}`", folder.id));
                }
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn find_pack(&self, id: &str) -> Option<&CatalogPack> {
        self.packs.iter().find(|p| p.id == id)
    }

    #[must_use]
    pub fn packs_for_tab(&self, tab: CatalogTab) -> Vec<&CatalogPack> {
        let mut packs: Vec<&CatalogPack> = self.packs.iter().filter(|p| p.tab == tab).collect();
        // Small models first; the sort is stable, so the rest keeps its order.
        packs.sort_by_key(|p| !p.id.ends_with("_small"));
        packs
    }

    #[must_use]
    pub fn packs_for_vl_folder(&self, folder_id: &str) -> Vec<&CatalogPack> {
        self.packs
            .iter()
            .filter(|p| p.tab == CatalogTab::Vl && p.folder_id.as_deref() == Some(folder_id))
            .collect()
    }

    /// Construct data-driven `HdModelPaths` for a catalog VL pack.
    #[must_use]
    pub fn vl_paths_for_pack(&self, models_dir: &Path, pack: &CatalogPack) -> Option<HdModelPaths> {
        let vl = pack.vl.as_ref()?;
        Some(HdModelPaths::from_spec(
            models_dir,
            pack.id.clone(),
            pack.display_short_label(),
            &vl.model_rel,
            &vl.mmproj_rel,
            vl.chat_template_rel.as_deref(),
            VlPromptPreset::from_key(&vl.prompt_preset),
            vl.custom_prompt.clone(),
            vl.flash_attn,
        ))
    }

    /// Resolve the preferred (or any installed) VL model across custom folders and all catalog VL packs.
    #[must_use]
    pub fn resolve_vl_paths(
        &self,
        models_dir: &Path,
        preferred_pack_id: Option<&str>,
        preferred_builtin: HdModelId,
        custom_name: Option<&str>,
    ) -> Option<HdModelPaths> {
        if let Some(name) = custom_name {
            if let Some(c) = HdModelPaths::from_custom(models_dir, name) {
                if c.is_ready() {
                    return Some(c);
                }
            }
        }

        if let Some(pref_id) = preferred_pack_id {
            if let Some(pack) = self.find_pack(pref_id) {
                if let Some(hp) = self.vl_paths_for_pack(models_dir, pack) {
                    if hp.is_ready() {
                        return Some(hp);
                    }
                }
            }
        }

        // Backward-compat lookup via legacy `HdModelId`.
        let legacy_pack_id = hd_model_id_to_pack_id(preferred_builtin);
        if let Some(pack) = self.find_pack(legacy_pack_id) {
            if let Some(hp) = self.vl_paths_for_pack(models_dir, pack) {
                if hp.is_ready() {
                    return Some(hp);
                }
            }
        }

        // Fall back to any ready VL pack in the catalog.
        for pack in &self.packs {
            if pack.kind == CatalogKind::VlGguf {
                if let Some(hp) = self.vl_paths_for_pack(models_dir, pack) {
                    if hp.is_ready() {
                        return Some(hp);
                    }
                }
            }
        }

        // Finally fall back to any ready custom GGUF VL model.
        for spec in discover_custom_vl_models(models_dir) {
            if let Some(c) = HdModelPaths::from_custom(models_dir, &spec.name) {
                if c.is_ready() {
                    return Some(c);
                }
            }
        }

        None
    }
}

/// Maps a legacy `HdModelId` enum variant to its canonical `models.json` pack ID.
#[must_use]
pub fn hd_model_id_to_pack_id(id: HdModelId) -> &'static str {
    match id {
        HdModelId::PaddleVl16Bf16 => "hd_vl16",
        HdModelId::PaddleVl16Q8 => "hd_vl16_q8",
        HdModelId::PaddleVl16Q4 => "hd_vl16_q4",
        HdModelId::Qwen3Vl2bQ4 => "hd_qwen3_q4",
        HdModelId::Qwen3Vl2bQ8 => "hd_qwen3_q8",
        HdModelId::GlmOcrQ8 => "hd_glm_q8",
    }
}

/// Persists auto-discovered official `PaddlePaddle/PaddleOCR-VL-*-GGUF` repos in
/// `<config_dir>/discovered_vl_repos.json` so newer minor releases appear offline too.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DiscoveredVlRepoStore {
    #[serde(default)]
    pub repos: Vec<CatalogVlRepo>,
}

impl DiscoveredVlRepoStore {
    #[must_use]
    pub fn path() -> PathBuf {
        let cfg = AppSettings::default_config_path();
        cfg.parent().map_or_else(
            || PathBuf::from("discovered_vl_repos.json"),
            |p| p.join("discovered_vl_repos.json"),
        )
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

    pub fn merge_and_save(&mut self, incoming: Vec<CatalogVlRepo>) -> bool {
        let before = self.repos.len();
        self.repos.retain(is_kept_vl_repo);
        let mut changed = self.repos.len() != before;
        for repo in incoming {
            if !is_kept_vl_repo(&repo) {
                continue;
            }
            if let Some(existing) = self.repos.iter_mut().find(|r| r.id == repo.id) {
                if *existing != repo {
                    *existing = repo;
                    changed = true;
                }
            } else {
                self.repos.push(repo);
                changed = true;
            }
        }
        if changed {
            self.save();
        }
        changed
    }
}

fn is_kept_vl_repo(repo: &CatalogVlRepo) -> bool {
    if repo.user_added {
        return true;
    }
    if matches!(repo.id.as_str(), "glm-ocr" | "qwen3-vl-2b") {
        return false;
    }
    if let Some(ver) = parse_paddle_vl_version(&repo.id) {
        return ver >= (1, 8, 0);
    }
    true
}

/// Extract `(major, minor, patch)` from a `PaddleOCR-VL-*` folder ID/name (e.g. `"paddleocr-vl-1.8"` -> `(1, 8, 0)`).
#[must_use]
pub fn parse_paddle_vl_version(id_or_name: &str) -> Option<(u32, u32, u32)> {
    let lower = id_or_name.to_ascii_lowercase();
    let tail = lower.strip_prefix("paddleocr-vl-")?;
    let ver_part = tail.split(['-', '_']).next().unwrap_or(tail);
    let mut nums = ver_part.split('.').map(|s| s.parse::<u32>().ok());
    let maj = nums.next()??;
    let min = nums.next().flatten().unwrap_or(0);
    let pat = nums.next().flatten().unwrap_or(0);
    Some((maj, min, pat))
}

/// If any older `PaddleOCR-VL-*` pack is installed and a newer official `PaddleOCR-VL-*`
/// folder exists in `catalog` (not yet installed), return its display name (e.g. `"PaddleOCR-VL-1.8"`).
#[must_use]
pub fn newer_paddle_vl_available(catalog: &ModelCatalog, models_dir: &Path) -> Option<String> {
    let mut best_available: Option<((u32, u32, u32), &CatalogVlRepo)> = None;
    let mut best_installed: Option<(u32, u32, u32)> = None;
    let mut installed_folder_ids = std::collections::HashSet::new();

    for pack in &catalog.packs {
        if pack.kind != CatalogKind::VlGguf {
            continue;
        }
        let Some(fid) = &pack.folder_id else {
            continue;
        };
        let Some(ver) = parse_paddle_vl_version(fid) else {
            continue;
        };
        if catalog
            .vl_paths_for_pack(models_dir, pack)
            .is_some_and(|p| p.is_ready())
        {
            installed_folder_ids.insert(fid.as_str());
            best_installed = Some(best_installed.map_or(ver, |cur| cur.max(ver)));
        }
    }

    let installed_ver = best_installed?;
    let repos = catalog.all_vl_repos();
    for folder in &repos {
        let Some(ver) = parse_paddle_vl_version(&folder.id) else {
            continue;
        };
        if ver > installed_ver
            && !installed_folder_ids.contains(folder.id.as_str())
            && best_available.is_none_or(|(b_ver, _)| ver > b_ver)
        {
            best_available = Some((ver, folder));
        }
    }
    best_available.map(|(_, f)| f.name.clone())
}

fn sort_paddle_vl_folders_newest_first(repos: &mut [CatalogVlRepo]) {
    let mut paddle_indices = Vec::new();
    let mut paddle_items = Vec::new();
    for (idx, r) in repos.iter().enumerate() {
        if let Some(ver) = parse_paddle_vl_version(&r.id) {
            paddle_indices.push(idx);
            paddle_items.push((ver, r.clone()));
        }
    }
    if paddle_items.len() <= 1 {
        return;
    }
    paddle_items.sort_by(|a, b| b.0.cmp(&a.0));
    for (slot_idx, (_, item)) in paddle_indices.into_iter().zip(paddle_items) {
        repos[slot_idx] = item;
    }
}

/// Persists user-added Hugging Face VL repos in `<config_dir>/custom_repos.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CustomVlRepoStore {
    #[serde(default)]
    pub repos: Vec<CatalogVlRepo>,
}

impl CustomVlRepoStore {
    #[must_use]
    pub fn path() -> PathBuf {
        let cfg = AppSettings::default_config_path();
        cfg.parent().map_or_else(
            || PathBuf::from("custom_repos.json"),
            |p| p.join("custom_repos.json"),
        )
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

    pub fn add_or_update(&mut self, repo: CatalogVlRepo) {
        if let Some(existing) = self.repos.iter_mut().find(|r| r.id == repo.id) {
            *existing = repo;
        } else {
            self.repos.push(repo);
        }
        self.save();
    }

    pub fn remove_by_id(&mut self, id: &str) -> bool {
        let before = self.repos.len();
        self.repos.retain(|r| r.id != id);
        if self.repos.len() != before {
            self.save();
            true
        } else {
            false
        }
    }
}

pub const INSTALLED_MANIFEST_SCHEMA_VERSION: u32 = 2;

/// Cached fingerprint (`sha256:<hex>` or `git:<oid>`) for an installed model file,
/// paired with its local size/mtime to avoid re-hashing large GGUFs unnecessarily.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileFingerprint {
    pub fingerprint: String,
    pub size: u64,
    pub mtime_secs: u64,
}

fn default_manifest_schema() -> u32 {
    INSTALLED_MANIFEST_SCHEMA_VERSION
}

/// Tracks installed pack versions, file fingerprints, and `llama-server` release tags in
/// `models/installed.json` so both catalog bumps and in-place HF updates surface `Update`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstalledManifest {
    #[serde(default = "default_manifest_schema")]
    pub schema_version: u32,
    #[serde(default)]
    pub packs: HashMap<String, String>,
    #[serde(default)]
    pub file_hashes: HashMap<String, FileFingerprint>,
    #[serde(default)]
    pub llama_tag: Option<String>,
}

impl Default for InstalledManifest {
    fn default() -> Self {
        Self {
            schema_version: INSTALLED_MANIFEST_SCHEMA_VERSION,
            packs: HashMap::new(),
            file_hashes: HashMap::new(),
            llama_tag: None,
        }
    }
}

impl InstalledManifest {
    #[must_use]
    pub fn path_in(models_dir: &Path) -> PathBuf {
        models_dir.join("installed.json")
    }

    #[must_use]
    pub fn load(models_dir: &Path) -> Self {
        let p = Self::path_in(models_dir);
        let mut loaded: Self = fs::read_to_string(p)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
        if loaded.schema_version < INSTALLED_MANIFEST_SCHEMA_VERSION {
            loaded.schema_version = INSTALLED_MANIFEST_SCHEMA_VERSION;
        }
        loaded
    }

    pub fn save(&self, models_dir: &Path) {
        let p = Self::path_in(models_dir);
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let part = models_dir.join("installed.json.part");
        if let Ok(json) = serde_json::to_string_pretty(self) {
            if fs::write(&part, json).is_ok() {
                if p.exists() {
                    let _ = fs::remove_file(&p);
                }
                let _ = fs::rename(&part, &p);
            }
        }
    }

    pub fn record(&mut self, pack_id: &str, version: &str) {
        self.packs.insert(pack_id.to_string(), version.to_string());
    }

    pub fn record_file_hash(
        &mut self,
        rel_path: &str,
        fingerprint: String,
        size: u64,
        mtime_secs: u64,
    ) {
        self.file_hashes.insert(
            rel_path.to_string(),
            FileFingerprint {
                fingerprint,
                size,
                mtime_secs,
            },
        );
    }

    pub fn remove(&mut self, pack_id: &str) {
        self.packs.remove(pack_id);
    }

    pub fn remove_file_hash(&mut self, rel_path: &str) {
        self.file_hashes.remove(rel_path);
    }

    /// True when a pack is installed and its recorded (or embedded-baseline) version is older
    /// than `pack.version` in the active `ModelCatalog`.
    #[must_use]
    pub fn is_update_available(&self, pack: &CatalogPack, embedded: &ModelCatalog) -> bool {
        let installed_ver = self
            .packs
            .get(&pack.id)
            .map(String::as_str)
            .or_else(|| embedded.find_pack(&pack.id).map(|e| e.version.as_str()));
        installed_ver.is_some_and(|v| v != pack.version.as_str())
    }
}

fn is_safe_rel_path(rel: &str) -> bool {
    if rel.is_empty()
        || rel.starts_with('/')
        || rel.starts_with('\\')
        || rel.contains(':')
        || rel.contains('\\')
    {
        return false;
    }
    rel.split('/').all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

fn is_allowed_download_url(url: &str) -> bool {
    if url == LLAMA_VULKAN_LATEST_SENTINEL {
        return true;
    }
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let host = rest
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    ALLOWED_DOWNLOAD_HOSTS.contains(&host.as_str()) || host.ends_with(".hf.co")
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
    fn embedded_models_json_parses_with_zero_hardcoded_urls() {
        assert!(!DEFAULT_MODELS_JSON.contains("https://"));
        assert!(!DEFAULT_MODELS_JSON.contains("http://"));
        let cat = ModelCatalog::parse_and_validate(DEFAULT_MODELS_JSON).unwrap();
        assert_eq!(cat.schema_version, 1);
        assert!(cat.discovery.is_some());
        assert!(cat.packs.is_empty());
        assert!(!cat.vl_repos.is_empty());
        assert_eq!(parse_paddle_vl_version("paddleocr-vl-1.8"), Some((1, 8, 0)));
        assert_eq!(parse_paddle_vl_version("paddleocr-vl-1.6"), Some((1, 6, 0)));
        assert_eq!(cat.vl_repos.len(), 1);
        assert_eq!(cat.vl_repos[0].id, "paddleocr-vl-1.8");
        assert!(!is_kept_vl_repo(&CatalogVlRepo {
            id: "paddleocr-vl-1.6".into(),
            name: "PaddleOCR-VL-1.6".into(),
            repos: vec![],
            mmproj_rel: None,
            mmproj_url: None,
            mmproj_min_bytes: None,
            chat_template_repo: None,
            chat_template_rel: None,
            chat_template_url: None,
            prompt_preset: "paddle".into(),
            flash_attn: true,
            user_added: false,
        }));
    }

    #[test]
    fn rejects_path_traversal_and_untrusted_urls() {
        assert!(!is_safe_rel_path("../escape.onnx"));
        assert!(!is_safe_rel_path("/abs/path.onnx"));
        assert!(!is_safe_rel_path("C:/win/path.onnx"));
        assert!(is_safe_rel_path("hd/Qwen3VL-2B-Instruct-Q4_K_M.gguf"));

        assert!(!is_allowed_download_url("http://huggingface.co/file"));
        assert!(!is_allowed_download_url("https://evil.example.com/file.onnx"));
        assert!(is_allowed_download_url(
            "https://huggingface.co/PaddlePaddle/SLANet_plus_onnx/resolve/main/inference.onnx"
        ));
        assert!(is_allowed_download_url(LLAMA_VULKAN_LATEST_SENTINEL));
    }

    #[test]
    fn detects_catalog_version_updates_and_migrates_v1_manifest() {
        let embedded = ModelCatalog::embedded();
        let det_v6 = CatalogPack {
            id: "det_med".into(),
            tab: CatalogTab::Core,
            kind: CatalogKind::DetectorMedium,
            folder_id: None,
            name: "PP-OCRv6 Medium Detector".into(),
            short_label: None,
            version: "6.0".into(),
            approx_mb: "17 MB".into(),
            vl: None,
            files: vec![CatalogFile {
                rel_path: "det_med/inference.onnx".into(),
                url: "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx/resolve/main/inference.onnx".into(),
                min_bytes: 1000,
            }],
        };
        let mut det_v7 = det_v6.clone();
        det_v7.version = "7.0".into();

        let mut manifest = InstalledManifest::default();
        manifest.record("det_med", "6.0");
        assert!(!manifest.is_update_available(&det_v6, &embedded));
        assert!(manifest.is_update_available(&det_v7, &embedded));

        let v1_json = r#"{"packs":{"det_med":"6.0"}}"#;
        let migrated: InstalledManifest = serde_json::from_str(v1_json).unwrap();
        assert_eq!(migrated.schema_version, INSTALLED_MANIFEST_SCHEMA_VERSION);
        assert_eq!(migrated.packs.get("det_med").map(String::as_str), Some("6.0"));
        assert!(migrated.file_hashes.is_empty());
        assert_eq!(migrated.llama_tag, None);
    }
}