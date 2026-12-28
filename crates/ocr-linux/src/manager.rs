//! Native GTK4 Settings & Model Manager window for Linux (adopts the user's KDE Plasma Breeze
//! theme automatically):
//! - Core toggles + Run at startup
//! - 3-tab Model Manager (`Core`, `Tables / Other`, `VL`) backed by `ocr-app` (dynamic HF
//!   discovery, collapsible VL folders, inline link installer, Check Updates / Update All, and
//!   first-run starter bundle).

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use gtk4::gdk;
use gtk4::glib;
use gtk4::prelude::*;
use ocr_app::catalog::{CatalogVlRepo, CustomVlRepoStore};
use ocr_app::hf::{
    ParsedVlLink, RepoTreeCache, parse_user_vl_link, resolve_direct_gguf_pack,
    resolve_folder_packs, sanitize_id,
};
use ocr_app::models::{
    CatalogTab, ModelCatalog, ModelPackSpec, PackKind, PackStatus, RECOMMENDED_STARTER_IDS,
    check_all_updates, download_model_pack, ensure_llama_server_installed, has_core_onnx_models,
    load_catalog_with_cached_repos, merge_updates, refresh_pack_states, remove_custom_vl_model,
    remove_pack_files, update_llama_server,
};
use ocr_app::settings::{AppSettings, DEFAULT_ACCENT_BGR, DEFAULT_SELECTION_BGR};
use ocr_core::HdModelId;
use ocr_core::hd::discover_custom_vl_models;

use crate::theme::{ThemeMode, load_theme_mode, save_theme_mode};
use crate::tray::{is_autostart_enabled, set_autostart_enabled};

type ReloadFn = Arc<dyn Fn() + Send + Sync>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ModelTab {
    Core,
    TablesOther,
    Vl,
}

impl ModelTab {
    const ALL: [Self; 3] = [Self::Core, Self::TablesOther, Self::Vl];

    fn label(self) -> &'static str {
        match self {
            Self::Core => "Core",
            Self::TablesOther => "Tables / Other",
            Self::Vl => "VL",
        }
    }

    fn catalog_tab(self) -> CatalogTab {
        match self {
            Self::Core => CatalogTab::Core,
            Self::TablesOther => CatalogTab::TablesOther,
            Self::Vl => CatalogTab::Vl,
        }
    }
}

struct SharedState {
    models_dir: PathBuf,
    catalog: ModelCatalog,
    catalog_loaded: bool,
    pack_states: HashMap<String, PackStatus>,
    updates: HashSet<String>,
    upstream_updates: HashSet<String>,
    llama_update_tag: Option<String>,
    checking_updates: bool,
    updating_all: bool,
    update_status: String,
    expanded_folders: HashSet<String>,
    loading_folders: HashSet<String>,
    fetched_folders: HashSet<String>,
    folder_errors: HashMap<String, String>,
    starter_status: Option<String>,
    link_status: String,
    clear_url_entry: bool,
    on_models_changed: ReloadFn,
}

struct UiHandle {
    window: Option<gtk4::Window>,
    active_tab: ModelTab,
    tab_btns: Vec<(ModelTab, gtk4::Button)>,
    sync_top_controls: Option<Box<dyn Fn(&AppSettings)>>,
    upd_btn: Option<gtk4::Button>,
    upd_status_lbl: Option<gtk4::Label>,
    vl_bar: Option<gtk4::Box>,
    onnx_bar: Option<gtk4::Box>,
    vl_entry: Option<gtk4::Entry>,
    status_lbl: Option<gtk4::Label>,
    list_box: Option<gtk4::Box>,
}

/// GTK main-thread handle to the reusable Settings & Model Manager window.
#[derive(Clone)]
pub struct ManagerWindow {
    shared: Arc<Mutex<SharedState>>,
    dirty: Arc<AtomicBool>,
    css_provider: gtk4::CssProvider,
    ui: Rc<RefCell<UiHandle>>,
}

impl ManagerWindow {
    pub fn new(
        models_dir: PathBuf,
        css_provider: gtk4::CssProvider,
        on_models_changed: ReloadFn,
    ) -> Self {
        // Defer JSON catalog & disk scans until Settings is actually opened for fast daemon boot.
        Self {
            shared: Arc::new(Mutex::new(SharedState {
                models_dir,
                catalog: ModelCatalog::embedded(),
                catalog_loaded: false,
                pack_states: HashMap::new(),
                updates: HashSet::new(),
                upstream_updates: HashSet::new(),
                llama_update_tag: None,
                checking_updates: false,
                updating_all: false,
                update_status: String::new(),
                expanded_folders: HashSet::new(),
                loading_folders: HashSet::new(),
                fetched_folders: HashSet::new(),
                folder_errors: HashMap::new(),
                starter_status: None,
                link_status: String::new(),
                clear_url_entry: false,
                on_models_changed,
            })),
            dirty: Arc::new(AtomicBool::new(false)),
            css_provider,
            ui: Rc::new(RefCell::new(UiHandle {
                window: None,
                active_tab: ModelTab::Core,
                tab_btns: Vec::new(),
                sync_top_controls: None,
                upd_btn: None,
                upd_status_lbl: None,
                vl_bar: None,
                onnx_bar: None,
                vl_entry: None,
                status_lbl: None,
                list_box: None,
            })),
        }
    }

    pub fn open_or_focus(&self, app: &gtk4::Application) {
        let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
        if let Ok(mut g) = self.shared.lock() {
            if !g.catalog_loaded {
                g.catalog = load_catalog_with_cached_repos();
                g.catalog_loaded = true;
            }
        }
        spawn_update_check(Arc::clone(&self.shared), Arc::clone(&self.dirty));

        let existing_win = self.ui.borrow().window.clone();
        if let Some(win) = existing_win {
            if let Some(ref sync) = self.ui.borrow().sync_top_controls {
                sync(&cfg);
            }
            self.refresh_states_from_disk();
            self.rebuild_ui();
            win.set_visible(true);
            win.present();
            return;
        }

        let win = gtk4::Window::builder()
            .application(app)
            .title("OCR — Settings")
            .default_width(620)
            .default_height(700)
            .build();
        win.add_css_class("ocr-kde-win");

        let root = gtk4::Box::new(gtk4::Orientation::Vertical, 12);
        root.set_margin_top(14);
        root.set_margin_bottom(14);
        root.set_margin_start(16);
        root.set_margin_end(16);

        // Clean KDE System Settings 2-column options grid directly on the #232629 surface.
        let toggles_card = gtk4::Grid::new();
        toggles_card.set_row_spacing(6);
        toggles_card.set_column_spacing(18);
        toggles_card.set_column_homogeneous(true);

        let syncing = Rc::new(Cell::new(false));
        let cb_parse = make_toggle("Enable parsing", cfg.parsing_enabled, &syncing, |c, v| {
            c.parsing_enabled = v;
        });
        let cb_toast = make_toggle("Desktop notifications", cfg.toast_preview, &syncing, |c, v| {
            c.toast_preview = v;
        });
        let cb_dark = make_toggle("Dark-mode fix", cfg.dark_mode_fix, &syncing, |c, v| {
            c.dark_mode_fix = v;
        });
        let cb_editor = make_toggle(
            "Open text window",
            cfg.open_editor_after_grab,
            &syncing,
            |c, v| {
                c.open_editor_after_grab = v;
            },
        );
        let cb_upscale = make_toggle(
            "2x Small-text upscale",
            cfg.upscale_small,
            &syncing,
            |c, v| {
                c.upscale_small = v;
            },
        );

        let cb_startup = gtk4::CheckButton::with_label("Run at startup");
        cb_startup.set_active(is_autostart_enabled());
        {
            let sup = Rc::clone(&syncing);
            cb_startup.connect_toggled(move |cb| {
                if sup.get() {
                    return;
                }
                if let Err(err) = set_autostart_enabled(cb.is_active()) {
                    eprintln!("[ocr] autostart toggle failed: {err}");
                }
            });
        }

        toggles_card.attach(&cb_parse, 0, 0, 1, 1);
        toggles_card.attach(&cb_toast, 0, 1, 1, 1);
        toggles_card.attach(&cb_dark, 0, 2, 1, 1);
        toggles_card.attach(&cb_editor, 1, 0, 1, 1);
        toggles_card.attach(&cb_upscale, 1, 1, 1, 1);
        toggles_card.attach(&cb_startup, 1, 2, 1, 1);
        root.append(&toggles_card);

        // Theme row: System / Dark / Light segmented control.
        let theme_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 10);
        theme_row.set_margin_start(4);
        theme_row.set_margin_end(4);
        let theme_lbl = gtk4::Label::new(Some("Theme"));
        theme_lbl.set_halign(gtk4::Align::Start);
        theme_lbl.set_hexpand(true);
        let theme_track = gtk4::Box::new(gtk4::Orientation::Horizontal, 2);
        theme_track.add_css_class("ocr-tabs");
        let cur_theme = load_theme_mode();
        let theme_btns: Rc<Vec<(ThemeMode, gtk4::Button)>> = Rc::new(
            ThemeMode::ALL
                .into_iter()
                .map(|m| {
                    let b = gtk4::Button::with_label(m.label());
                    if m == cur_theme {
                        b.add_css_class("suggested-action");
                    }
                    theme_track.append(&b);
                    (m, b)
                })
                .collect(),
        );
        for (mode, btn) in theme_btns.iter() {
            let m = *mode;
            let btns_c = Rc::clone(&theme_btns);
            let css_c = self.css_provider.clone();
            btn.connect_clicked(move |_| {
                save_theme_mode(m);
                let s = AppSettings::load_or_default(&AppSettings::default_config_path());
                for (bm, b) in btns_c.iter() {
                    if *bm == m {
                        b.add_css_class("suggested-action");
                    } else {
                        b.remove_css_class("suggested-action");
                    }
                }
                crate::theme::apply_theme(&css_c, &s);
            });
        }
        theme_row.append(&theme_lbl);
        theme_row.append(&theme_track);
        root.append(&theme_row);

        // Appearance row: Accent & Selection colors + Reset (matching ocr-win).
        let color_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 10);
        color_row.set_margin_start(4);
        color_row.set_margin_end(4);

        let accent_lbl = gtk4::Label::new(Some("Overlay accent"));
        let accent_btn = gtk4::ColorButton::with_rgba(&bgr_to_rgba(cfg.accent_color));
        accent_btn.set_use_alpha(false);
        accent_btn.set_title("Overlay Accent Color");
        let css_acc = self.css_provider.clone();
        accent_btn.connect_color_set(move |b| {
            let path = AppSettings::default_config_path();
            let mut s = AppSettings::load_or_default(&path);
            s.accent_color = rgba_to_bgr(b.rgba());
            let _ = s.save(&path);
            crate::theme::apply_theme(&css_acc, &s);
        });

        let sel_lbl = gtk4::Label::new(Some("Selection frame"));
        sel_lbl.set_margin_start(12);
        let sel_btn = gtk4::ColorButton::with_rgba(&bgr_to_rgba(cfg.selection_color));
        sel_btn.set_use_alpha(false);
        sel_btn.set_title("Selection Frame Color");
        sel_btn.connect_color_set(|b| {
            let path = AppSettings::default_config_path();
            let mut s = AppSettings::load_or_default(&path);
            s.selection_color = rgba_to_bgr(b.rgba());
            let _ = s.save(&path);
        });

        let color_spacer = gtk4::Box::new(gtk4::Orientation::Horizontal, 0);
        color_spacer.set_hexpand(true);

        let reset_colors_btn = gtk4::Button::with_label("Reset");
        let a_reset = accent_btn.clone();
        let s_reset = sel_btn.clone();
        let css_reset = self.css_provider.clone();
        reset_colors_btn.connect_clicked(move |_| {
            let path = AppSettings::default_config_path();
            let mut s = AppSettings::load_or_default(&path);
            s.accent_color = DEFAULT_ACCENT_BGR;
            s.selection_color = DEFAULT_SELECTION_BGR;
            let _ = s.save(&path);
            a_reset.set_rgba(&bgr_to_rgba(DEFAULT_ACCENT_BGR));
            s_reset.set_rgba(&bgr_to_rgba(DEFAULT_SELECTION_BGR));
            crate::theme::apply_theme(&css_reset, &s);
        });

        color_row.append(&accent_lbl);
        color_row.append(&accent_btn);
        color_row.append(&sel_lbl);
        color_row.append(&sel_btn);
        color_row.append(&color_spacer);
        color_row.append(&reset_colors_btn);
        root.append(&color_row);

        root.append(&gtk4::Separator::new(gtk4::Orientation::Horizontal));

        // Models section header + update button + native Breeze `linked` segmented tabs.
        let tab_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        let models_lbl = gtk4::Label::new(Some("Models"));
        models_lbl.set_halign(gtk4::Align::Start);
        models_lbl.add_css_class("ocr-section-title");
        tab_bar.append(&models_lbl);

        let upd_status_lbl = gtk4::Label::new(None);
        upd_status_lbl.set_halign(gtk4::Align::Start);
        upd_status_lbl.set_hexpand(true);
        upd_status_lbl.set_ellipsize(gtk4::pango::EllipsizeMode::End);
        upd_status_lbl.add_css_class("ocr-muted");
        tab_bar.append(&upd_status_lbl);

        let upd_btn = gtk4::Button::with_label("Check Updates");
        {
            let mgr = self.clone();
            upd_btn.connect_clicked(move |_| mgr.trigger_update_action());
        }
        tab_bar.append(&upd_btn);

        let tab_track = gtk4::Box::new(gtk4::Orientation::Horizontal, 2);
        tab_track.add_css_class("ocr-tabs");
        let mut tab_btns = Vec::new();
        for tab in ModelTab::ALL {
            let b = gtk4::Button::with_label(tab.label());
            let mgr = self.clone();
            b.connect_clicked(move |_| mgr.select_tab(tab));
            tab_track.append(&b);
            tab_btns.push((tab, b));
        }
        tab_bar.append(&tab_track);
        root.append(&tab_bar);

        // Inline VL add-by-link bar (visible on VL tab).
        let vl_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
        let vl_entry = gtk4::Entry::new();
        vl_entry.set_hexpand(true);
        vl_entry.set_placeholder_text(Some(
            "Paste Hugging Face repo (owner/repo) or .gguf link...",
        ));
        let add_btn = gtk4::Button::with_label("Add");
        let folder_btn = gtk4::Button::with_label("Folder");

        let mgr_add = self.clone();
        let entry_add = vl_entry.clone();
        add_btn.connect_clicked(move |_| mgr_add.submit_vl_link(entry_add.text().as_str()));
        let mgr_ent = self.clone();
        vl_entry.connect_activate(move |e| mgr_ent.submit_vl_link(e.text().as_str()));

        let shared_fld = Arc::clone(&self.shared);
        folder_btn.connect_clicked(move |_| {
            if let Ok(g) = shared_fld.lock() {
                let custom_dir = g.models_dir.join("vlm").join("custom");
                let _ = fs::create_dir_all(&custom_dir);
                let _ = Command::new("xdg-open").arg(&custom_dir).spawn();
                let dir = g.models_dir.clone();
                thread::spawn(move || {
                    let _ = ensure_llama_server_installed(&dir);
                });
            }
        });

        vl_bar.append(&vl_entry);
        vl_bar.append(&add_btn);
        vl_bar.append(&folder_btn);
        root.append(&vl_bar);

        let onnx_bar = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
        let onnx_entry = gtk4::Entry::new();
        onnx_entry.set_hexpand(true);
        onnx_entry.set_placeholder_text(Some("Paste Hugging Face ONNX repo (owner/repo)..."));
        let onnx_add = gtk4::Button::with_label("Add");
        let onnx_folder = gtk4::Button::with_label("Folder");
        let mgr_add = self.clone();
        let entry_add = onnx_entry.clone();
        onnx_add.connect_clicked(move |_| mgr_add.submit_onnx_link(entry_add.text().as_str()));
        let mgr_ent = self.clone();
        onnx_entry.connect_activate(move |e| mgr_ent.submit_onnx_link(e.text().as_str()));
        let shared_fld = Arc::clone(&self.shared);
        onnx_folder.connect_clicked(move |_| {
            if let Ok(g) = shared_fld.lock() {
                let custom = g.models_dir.join("custom");
                let _ = fs::create_dir_all(custom.join("det"));
                let _ = fs::create_dir_all(custom.join("rec"));
                let _ = Command::new("xdg-open").arg(&custom).spawn();
            }
        });
        onnx_bar.append(&onnx_entry);
        onnx_bar.append(&onnx_add);
        onnx_bar.append(&onnx_folder);
        root.append(&onnx_bar);

        let status_lbl = gtk4::Label::new(None);
        status_lbl.set_halign(gtk4::Align::Start);
        status_lbl.add_css_class("ocr-accent-text");
        status_lbl.set_visible(false);
        root.append(&status_lbl);

        let list_box = gtk4::Box::new(gtk4::Orientation::Vertical, 0);
        let scroll = gtk4::ScrolledWindow::builder()
            .vexpand(true)
            .hexpand(true)
            .child(&list_box)
            .build();
        scroll.add_css_class("ocr-kde-list");
        root.append(&scroll);
        win.set_child(Some(&root));

        win.connect_close_request(|w| {
            w.set_visible(false);
            glib::Propagation::Stop
        });

        let key_ctrl = gtk4::EventControllerKey::new();
        let win_k = win.clone();
        key_ctrl.connect_key_pressed(move |_, key, _, _| {
            if key == gdk::Key::Escape {
                win_k.set_visible(false);
                return glib::Propagation::Stop;
            }
            glib::Propagation::Proceed
        });
        win.add_controller(key_ctrl);

        let sync_top_controls: Box<dyn Fn(&AppSettings)> = {
            let sup = Rc::clone(&syncing);
            let cp = cb_parse.clone();
            let ct = cb_toast.clone();
            let cd = cb_dark.clone();
            let ce = cb_editor.clone();
            let cu = cb_upscale.clone();
            let cs = cb_startup.clone();
            let tbtns = Rc::clone(&theme_btns);
            let ab = accent_btn.clone();
            let sb = sel_btn.clone();
            Box::new(move |c: &AppSettings| {
                sup.set(true);
                cp.set_active(c.parsing_enabled);
                ct.set_active(c.toast_preview);
                cd.set_active(c.dark_mode_fix);
                ce.set_active(c.open_editor_after_grab);
                cu.set_active(c.upscale_small);
                cs.set_active(is_autostart_enabled());
                let tm = load_theme_mode();
                for (bm, b) in tbtns.iter() {
                    if *bm == tm {
                        b.add_css_class("suggested-action");
                    } else {
                        b.remove_css_class("suggested-action");
                    }
                }
                ab.set_rgba(&bgr_to_rgba(c.accent_color));
                sb.set_rgba(&bgr_to_rgba(c.selection_color));
                sup.set(false);
            })
        };

        {
            let mut ui = self.ui.borrow_mut();
            ui.window = Some(win.clone());
            ui.tab_btns = tab_btns;
            ui.sync_top_controls = Some(sync_top_controls);
            ui.upd_btn = Some(upd_btn);
            ui.upd_status_lbl = Some(upd_status_lbl);
            ui.vl_bar = Some(vl_bar);
            ui.onnx_bar = Some(onnx_bar);
            ui.vl_entry = Some(vl_entry);
            ui.status_lbl = Some(status_lbl);
            ui.list_box = Some(list_box);
        }

        // Poll dirty flag from background download/HF-fetch threads on the GTK main loop.
        let mgr_poll = self.clone();
        let win_poll = win.clone();
        glib::timeout_add_local(Duration::from_millis(180), move || {
            if mgr_poll.dirty.swap(false, Ordering::AcqRel) && win_poll.is_visible() {
                mgr_poll.rebuild_ui();
            }
            glib::ControlFlow::Continue
        });

        self.refresh_states_from_disk();
        self.rebuild_ui();
        win.present();
    }

    fn select_tab(&self, tab: ModelTab) {
        self.ui.borrow_mut().active_tab = tab;
        self.rebuild_ui();
    }

    fn refresh_states_from_disk(&self) {
        let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
        if let Ok(mut g) = self.shared.lock() {
            let dir = g.models_dir.clone();
            let cat = g.catalog.clone();
            let cat_upd = refresh_pack_states(&dir, &cat, &cfg, &mut g.pack_states);
            g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
        }
    }

    fn trigger_update_action(&self) {
        let has_updates = self
            .shared
            .lock()
            .map(|g| !g.updates.is_empty() || g.llama_update_tag.is_some())
            .unwrap_or(false);
        if has_updates {
            spawn_update_all(Arc::clone(&self.shared), Arc::clone(&self.dirty));
        } else {
            spawn_update_check(Arc::clone(&self.shared), Arc::clone(&self.dirty));
        }
    }

    fn submit_vl_link(&self, raw: &str) {
        match parse_user_vl_link(raw) {
            Ok(parsed) => {
                if let Ok(mut g) = self.shared.lock() {
                    g.link_status = "Fetching Hugging Face repo...".to_string();
                }
                self.rebuild_ui();
                spawn_add_vl_link(Arc::clone(&self.shared), Arc::clone(&self.dirty), parsed);
            }
            Err(err) => {
                if let Ok(mut g) = self.shared.lock() {
                    g.link_status = err;
                }
                self.rebuild_ui();
            }
        }
    }

    fn submit_onnx_link(&self, raw: &str) {
        let input = raw.to_string();
        let shared = Arc::clone(&self.shared);
        let dirty = Arc::clone(&self.dirty);
        let Ok(dir) = shared.lock().map(|mut g| {
            g.link_status = "Downloading ONNX model...".to_string();
            g.models_dir.clone()
        }) else {
            return;
        };
        self.rebuild_ui();
        thread::spawn(move || {
            let result = ocr_app::models::add_custom_onnx(&dir, &input);
            if let Ok(mut g) = shared.lock() {
                g.link_status = match result {
                    Ok(done) => done,
                    Err(err) => err,
                };
            }
            dirty.store(true, std::sync::atomic::Ordering::SeqCst);
        });
    }

    fn rebuild_ui(&self) {
        let ui = self.ui.borrow();
        let Some(list_box) = ui.list_box.clone() else {
            return;
        };
        let active_tab = ui.active_tab;

        for (tab, btn) in &ui.tab_btns {
            if *tab == active_tab {
                btn.add_css_class("suggested-action");
            } else {
                btn.remove_css_class("suggested-action");
            }
        }
        if let Some(bar) = &ui.vl_bar {
            bar.set_visible(active_tab == ModelTab::Vl);
        }
        if let Some(bar) = &ui.onnx_bar {
            bar.set_visible(active_tab == ModelTab::Core);
        }

        let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
        let snapshot = self.shared.lock().ok().map(|mut g| {
            let clear_url = std::mem::take(&mut g.clear_url_entry);
            (
                g.models_dir.clone(),
                g.catalog.clone(),
                g.pack_states.clone(),
                g.updates.clone(),
                g.llama_update_tag.clone(),
                g.checking_updates,
                g.updating_all,
                g.update_status.clone(),
                g.expanded_folders.clone(),
                g.loading_folders.clone(),
                g.folder_errors.clone(),
                g.starter_status.clone(),
                g.link_status.clone(),
                clear_url,
            )
        });
        let Some((
            models_dir,
            catalog,
            pack_states,
            updates,
            llama_update_tag,
            checking_updates,
            updating_all,
            update_status,
            expanded_folders,
            loading_folders,
            folder_errors,
            starter_status,
            link_status,
            clear_url,
        )) = snapshot
        else {
            return;
        };

        if let Some(btn) = &ui.upd_btn {
            let total_upd = updates.len() + usize::from(llama_update_tag.is_some());
            btn.set_sensitive(!checking_updates && !updating_all);
            btn.remove_css_class("suggested-action");
            if updating_all {
                btn.set_label("Updating...");
                btn.add_css_class("suggested-action");
            } else if checking_updates {
                btn.set_label("Checking...");
            } else if total_upd > 0 {
                btn.set_label(&format!("Update All ({total_upd})"));
                btn.add_css_class("suggested-action");
            } else {
                btn.set_label("Check Updates");
            }
        }
        if let Some(lbl) = &ui.upd_status_lbl {
            lbl.set_text(&update_status);
        }
        if clear_url {
            if let Some(entry) = &ui.vl_entry {
                entry.set_text("");
            }
        }
        if let Some(lbl) = &ui.status_lbl {
            let show = active_tab == ModelTab::Vl && !link_status.is_empty();
            lbl.set_text(&link_status);
            lbl.set_visible(show);
        }
        drop(ui);

        while let Some(child) = list_box.first_child() {
            list_box.remove(&child);
        }

        let mut need_sep = false;
        let append_row_sep = |lb: &gtk4::Box, flag: &mut bool| {
            if *flag {
                lb.append(&gtk4::Separator::new(gtk4::Orientation::Horizontal));
            }
            *flag = true;
        };

        if active_tab == ModelTab::Core
            && ((!has_core_onnx_models(&models_dir) && catalog.find_pack("det_med").is_some())
                || starter_status.is_some())
        {
            append_row_sep(&list_box, &mut need_sep);
            let banner = gtk4::Box::new(gtk4::Orientation::Horizontal, 10);
            banner.add_css_class("ocr-banner");
            let msg = gtk4::Label::new(Some(if starter_status.is_some() {
                "Installing starter bundle (Small models + Table)..."
            } else {
                "No core models yet — install recommended starter set?"
            }));
            msg.set_halign(gtk4::Align::Start);
            msg.set_hexpand(true);
            let btn_lbl = starter_status
                .as_deref()
                .unwrap_or("Download Recommended");
            let btn = gtk4::Button::with_label(btn_lbl);
            btn.add_css_class("suggested-action");
            btn.set_sensitive(starter_status.is_none());
            let sh = Arc::clone(&self.shared);
            let dt = Arc::clone(&self.dirty);
            btn.connect_clicked(move |_| spawn_starter_install(Arc::clone(&sh), Arc::clone(&dt)));
            banner.append(&msg);
            banner.append(&btn);
            list_box.append(&banner);
        }

        if active_tab == ModelTab::Vl {
            for folder in catalog.all_vl_repos() {
                append_row_sep(&list_box, &mut need_sep);
                let folder_packs: Vec<ModelPackSpec> = catalog
                    .packs_for_vl_folder(&folder.id)
                    .into_iter()
                    .cloned()
                    .collect();
                if folder_packs.len() == 1 && !folder.user_added {
                    let row = self.build_pack_row(&folder_packs[0], &pack_states, &updates, false);
                    list_box.append(&row);
                    continue;
                }
                let expanded = expanded_folders.contains(&folder.id);
                let loading = loading_folders.contains(&folder.id);
                let installed_cnt = folder_packs
                    .iter()
                    .filter(|p| {
                        matches!(
                            pack_states.get(&p.id),
                            Some(PackStatus::InUse | PackStatus::Installed)
                        )
                    })
                    .count();
                let has_active = folder_packs
                    .iter()
                    .any(|p| pack_states.get(&p.id) == Some(&PackStatus::InUse));

                let frow = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
                frow.add_css_class("ocr-list-row");

                let f_bar = gtk4::Box::new(gtk4::Orientation::Vertical, 0);
                f_bar.set_width_request(3);
                f_bar.set_height_request(16);
                f_bar.set_valign(gtk4::Align::Center);
                if has_active {
                    f_bar.add_css_class("ocr-active-bar");
                }
                frow.append(&f_bar);

                let chev = if expanded { "▾" } else { "▸" };
                let toggle_btn = gtk4::Button::new();
                let toggle_lbl = gtk4::Label::new(Some(&format!("{chev}  {}", folder.name)));
                toggle_lbl.set_halign(gtk4::Align::Start);
                toggle_lbl.set_xalign(0.0);
                toggle_btn.set_child(Some(&toggle_lbl));
                toggle_btn.set_hexpand(true);
                toggle_btn.set_halign(gtk4::Align::Fill);
                toggle_btn.add_css_class("flat");
                toggle_btn.add_css_class("ocr-folder-btn");
                {
                    let mgr = self.clone();
                    let fclone = folder.clone();
                    toggle_btn.connect_clicked(move |_| mgr.toggle_vl_folder(fclone.clone()));
                }
                frow.append(&toggle_btn);

                let meta = if loading {
                    "Loading...".to_string()
                } else if has_active {
                    format!("Active · {} models", folder_packs.len())
                } else if installed_cnt > 0 {
                    format!("{installed_cnt} ready · {} models", folder_packs.len())
                } else if !folder_packs.is_empty() {
                    format!("{} models", folder_packs.len())
                } else {
                    "Expand to load".to_string()
                };
                let meta_lbl = gtk4::Label::new(Some(&meta));
                meta_lbl.add_css_class(if has_active {
                    "ocr-green-text"
                } else {
                    "ocr-muted"
                });
                frow.append(&meta_lbl);

                if folder.user_added {
                    let rm = gtk4::Button::with_label("Remove");
                    rm.add_css_class("flat");
                    rm.add_css_class("ocr-link-remove");
                    let mgr = self.clone();
                    let fid = folder.id.clone();
                    rm.connect_clicked(move |_| {
                        let mut store = CustomVlRepoStore::load();
                        if store.remove_by_id(&fid) {
                            if let Ok(mut g) = mgr.shared.lock() {
                                g.expanded_folders.remove(&fid);
                                g.fetched_folders.remove(&fid);
                                g.folder_errors.remove(&fid);
                                g.catalog
                                    .packs
                                    .retain(|p| p.folder_id.as_deref() != Some(fid.as_str()));
                            }
                            mgr.refresh_states_from_disk();
                            mgr.rebuild_ui();
                        }
                    });
                    frow.append(&rm);
                }
                list_box.append(&frow);

                if expanded {
                    if folder_packs.is_empty() {
                        append_row_sep(&list_box, &mut need_sep);
                        let (msg, is_err) = if loading {
                            ("Loading models from Hugging Face...".to_string(), false)
                        } else if let Some(err) = folder_errors.get(&folder.id) {
                            (err.clone(), true)
                        } else {
                            ("No compatible GGUF models found".to_string(), false)
                        };
                        let lbl = gtk4::Label::new(Some(&msg));
                        lbl.set_halign(gtk4::Align::Start);
                        lbl.set_margin_start(28);
                        lbl.set_margin_top(6);
                        lbl.set_margin_bottom(6);
                        lbl.add_css_class(if is_err {
                            "ocr-warn-text"
                        } else {
                            "ocr-muted"
                        });
                        list_box.append(&lbl);
                    } else {
                        for pack in &folder_packs {
                            append_row_sep(&list_box, &mut need_sep);
                            let row = self.build_pack_row(pack, &pack_states, &updates, true);
                            list_box.append(&row);
                        }
                    }
                }
            }

            for cm in discover_custom_vl_models(&models_dir) {
                append_row_sep(&list_box, &mut need_sep);
                let is_active =
                    cfg.hd_mode && cfg.custom_vl_model.as_deref() == Some(cm.name.as_str());
                let row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
                row.add_css_class("ocr-list-row");
                let c_bar = gtk4::Box::new(gtk4::Orientation::Vertical, 0);
                c_bar.set_width_request(3);
                c_bar.set_height_request(16);
                c_bar.set_valign(gtk4::Align::Center);
                if is_active {
                    c_bar.add_css_class("ocr-active-bar");
                }
                row.append(&c_bar);
                let lbl = gtk4::Label::new(Some(&format!("{} (Local GGUF)", cm.name)));
                lbl.set_halign(gtk4::Align::Start);
                lbl.set_hexpand(true);
                row.append(&lbl);

                let rm = gtk4::Button::with_label("Remove");
                rm.add_css_class("flat");
                rm.add_css_class("ocr-link-remove");
                let mgr_rm = self.clone();
                let name_rm = cm.name.clone();
                rm.connect_clicked(move |_| {
                    let (dir, cat, cb) = {
                        let Ok(g) = mgr_rm.shared.lock() else {
                            return;
                        };
                        (
                            g.models_dir.clone(),
                            g.catalog.clone(),
                            Arc::clone(&g.on_models_changed),
                        )
                    };
                    cb();
                    let cfg_p = AppSettings::default_config_path();
                    let mut s = AppSettings::load_or_default(&cfg_p);
                    if remove_custom_vl_model(&dir, &cat, &name_rm, &mut s) {
                        let _ = s.save(&cfg_p);
                    }
                    mgr_rm.refresh_states_from_disk();
                    mgr_rm.rebuild_ui();
                });
                row.append(&rm);

                let state_btn = gtk4::Button::with_label(if is_active { "Active" } else { "Use" });
                state_btn.set_width_request(88);
                if is_active {
                    state_btn.add_css_class("suggested-action");
                    let mgr_off = self.clone();
                    state_btn.connect_clicked(move |_| {
                        let cfg_p = AppSettings::default_config_path();
                        let mut s = AppSettings::load_or_default(&cfg_p);
                        s.hd_mode = false;
                        let _ = s.save(&cfg_p);
                        let cb = mgr_off
                            .shared
                            .lock()
                            .ok()
                            .map(|g| Arc::clone(&g.on_models_changed));
                        if let Some(cb) = cb {
                            cb();
                        }
                        mgr_off.refresh_states_from_disk();
                        mgr_off.rebuild_ui();
                    });
                } else {
                    let mgr_u = self.clone();
                    let name_u = cm.name.clone();
                    state_btn.connect_clicked(move |_| {
                        let cfg_p = AppSettings::default_config_path();
                        let mut s = AppSettings::load_or_default(&cfg_p);
                        s.custom_vl_model = Some(name_u.clone());
                        s.vl_pack_id = None;
                        s.hd_mode = true;
                        let _ = s.save(&cfg_p);
                        if let Ok(g) = mgr_u.shared.lock() {
                            let dir = g.models_dir.clone();
                            let cb = Arc::clone(&g.on_models_changed);
                            thread::spawn(move || {
                                let _ = ensure_llama_server_installed(&dir);
                            });
                            cb();
                        }
                        mgr_u.refresh_states_from_disk();
                        mgr_u.rebuild_ui();
                    });
                }
                row.append(&state_btn);
                list_box.append(&row);
            }
            return;
        }

        let tab_packs = catalog.packs_for_tab(active_tab.catalog_tab());
        if tab_packs.is_empty() {
            let msg = if checking_updates {
                "Discovering models from Hugging Face..."
            } else {
                "Click Check Updates while online to load models"
            };
            let empty = gtk4::Label::new(Some(msg));
            empty.add_css_class("ocr-muted");
            empty.set_margin_top(16);
            list_box.append(&empty);
        }
        for pack in tab_packs {
            append_row_sep(&list_box, &mut need_sep);
            let row = self.build_pack_row(pack, &pack_states, &updates, false);
            list_box.append(&row);
        }

        if active_tab == ModelTab::Core {
            let Ok(dir) = self.shared.lock().map(|g| g.models_dir.clone()) else {
                return;
            };
            let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
            let kinds: [(&str, &str, &[&str], Option<String>); 2] = [
                ("det", "custom detector", &["inference.onnx"], cfg.custom_det.clone()),
                ("rec", "custom recognizer", &["inference.onnx", "inference.yml"], cfg.custom_rec.clone()),
            ];
            for (kind, label, needed, selected) in kinds {
                for name in ocr_app::models::discover_custom_onnx(&dir, kind, needed) {
                    let active = selected.as_deref() == Some(name.as_str());
                    let row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
                    row.add_css_class("ocr-list-row");
                    let lbl = gtk4::Label::new(Some(&format!("{name} ({label})")));
                    lbl.set_halign(gtk4::Align::Start);
                    lbl.set_hexpand(true);
                    lbl.set_margin_start(11);
                    row.append(&lbl);
                    let button = gtk4::Button::with_label(if active { "Active" } else { "Use" });
                    button.set_width_request(88);
                    if active {
                        button.add_css_class("suggested-action");
                    }
                    let mgr = self.clone();
                    button.connect_clicked(move |_| {
                        let path = AppSettings::default_config_path();
                        let mut s = AppSettings::load_or_default(&path);
                        let value = (!active).then(|| name.clone());
                        if kind == "det" {
                            s.custom_det = value;
                        } else {
                            s.custom_rec = value;
                        }
                        let _ = s.save(&path);
                        let cb = mgr.shared.lock().ok().map(|g| Arc::clone(&g.on_models_changed));
                        if let Some(cb) = cb {
                            cb();
                        }
                        mgr.refresh_states_from_disk();
                        mgr.rebuild_ui();
                    });
                    row.append(&button);
                    list_box.append(&row);
                }
            }
        }
    }

    fn build_pack_row(
        &self,
        pack: &ModelPackSpec,
        pack_states: &HashMap<String, PackStatus>,
        updates: &HashSet<String>,
        indented: bool,
    ) -> gtk4::Box {
        let status = pack_states
            .get(&pack.id)
            .cloned()
            .unwrap_or(PackStatus::Available);
        let installed = matches!(status, PackStatus::Installed | PackStatus::InUse);
        let optional = pack.kind == PackKind::OptionalAddon;
        let has_update = installed && updates.contains(&pack.id);

        let row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        row.add_css_class("ocr-list-row");
        if indented {
            row.set_margin_start(18);
        }
        let p_bar = gtk4::Box::new(gtk4::Orientation::Vertical, 0);
        p_bar.set_width_request(3);
        p_bar.set_height_request(16);
        p_bar.set_valign(gtk4::Align::Center);
        if status == PackStatus::InUse {
            p_bar.add_css_class("ocr-active-bar");
        }
        row.append(&p_bar);

        let name = gtk4::Label::new(Some(&pack.name));
        name.set_halign(gtk4::Align::Start);
        name.set_hexpand(true);
        name.set_ellipsize(gtk4::pango::EllipsizeMode::End);
        row.append(&name);

        // Info slot: progress / error / Update / Remove / size.
        match &status {
            PackStatus::Downloading(step) => {
                let l = gtk4::Label::new(Some(step));
                l.add_css_class("ocr-accent-text");
                row.append(&l);
            }
            PackStatus::Failed(err) => {
                let l = gtk4::Label::new(Some(err));
                l.add_css_class("ocr-warn-text");
                row.append(&l);
            }
            _ if has_update => {
                let b = gtk4::Button::with_label("Update");
                b.add_css_class("flat");
                b.add_css_class("ocr-link-update");
                let sh = Arc::clone(&self.shared);
                let dt = Arc::clone(&self.dirty);
                let pid = pack.id.clone();
                b.connect_clicked(move |_| {
                    spawn_pack_install(Arc::clone(&sh), Arc::clone(&dt), pid.clone(), true);
                });
                row.append(&b);
            }
            _ if installed => {
                let b = gtk4::Button::with_label("Remove");
                b.add_css_class("flat");
                b.add_css_class("ocr-link-remove");
                let mgr = self.clone();
                let pid = pack.id.clone();
                b.connect_clicked(move |_| mgr.remove_pack(&pid));
                row.append(&b);
            }
            _ => {
                let l = gtk4::Label::new(Some(&pack.approx_mb));
                l.add_css_class("ocr-muted");
                row.append(&l);
            }
        }

        // Fixed-width state/action button.
        let btn = gtk4::Button::new();
        btn.set_width_request(88);
        match &status {
            PackStatus::Available | PackStatus::Failed(_) => {
                btn.set_label("Install");
                let sh = Arc::clone(&self.shared);
                let dt = Arc::clone(&self.dirty);
                let pid = pack.id.clone();
                btn.connect_clicked(move |_| {
                    spawn_pack_install(Arc::clone(&sh), Arc::clone(&dt), pid.clone(), false);
                });
            }
            PackStatus::Downloading(_) => {
                btn.set_label("Installing");
                btn.set_sensitive(false);
            }
            PackStatus::Installed if optional => {
                btn.set_label(if pack.id.starts_with("cyr") { "Use" } else { "Off" });
                let mgr = self.clone();
                let pid = pack.id.clone();
                btn.connect_clicked(move |_| mgr.apply_pack_selection(&pid, true));
            }
            PackStatus::Installed => {
                btn.set_label("Use");
                let mgr = self.clone();
                let pid = pack.id.clone();
                btn.connect_clicked(move |_| mgr.apply_pack_selection(&pid, true));
            }
            PackStatus::InUse if optional || pack.kind == PackKind::VlGguf => {
                btn.set_label("Active");
                btn.add_css_class("suggested-action");
                let mgr = self.clone();
                let pid = pack.id.clone();
                btn.connect_clicked(move |_| mgr.apply_pack_selection(&pid, false));
            }
            PackStatus::InUse => {
                btn.set_label("Active");
                btn.add_css_class("suggested-action");
            }
        }
        row.append(&btn);
        row
    }

    fn toggle_vl_folder(&self, folder: CatalogVlRepo) {
        let should_fetch = {
            let Ok(mut g) = self.shared.lock() else {
                return;
            };
            if g.expanded_folders.contains(&folder.id) {
                g.expanded_folders.remove(&folder.id);
                false
            } else {
                g.expanded_folders.insert(folder.id.clone());
                let has_packs = !g.catalog.packs_for_vl_folder(&folder.id).is_empty();
                if !(g.fetched_folders.contains(&folder.id) && has_packs)
                    && !g.loading_folders.contains(&folder.id)
                {
                    g.loading_folders.insert(folder.id.clone());
                    true
                } else {
                    false
                }
            }
        };
        if should_fetch {
            spawn_vl_folder_fetch(Arc::clone(&self.shared), Arc::clone(&self.dirty), folder);
        }
        self.rebuild_ui();
    }

    fn apply_pack_selection(&self, pack_id: &str, enable: bool) {
        let spec = self
            .shared
            .lock()
            .ok()
            .and_then(|g| g.catalog.find_pack(pack_id).cloned());
        let Some(spec) = spec else {
            return;
        };

        let cfg_p = AppSettings::default_config_path();
        let mut s = AppSettings::load_or_default(&cfg_p);
        match spec.kind {
            PackKind::DetectorMedium | PackKind::DetectorSmall => {
                s.custom_det = None;
                if let Some(v) = spec.kind.detector_variant() {
                    s.det_variant = v;
                }
            }
            PackKind::RecognizerMedium | PackKind::RecognizerSmall => {
                s.custom_rec = None;
                if let Some(v) = spec.kind.recognizer_variant() {
                    s.rec_variant = v;
                }
            }
            PackKind::BaseTable => {}
            PackKind::OptionalAddon => match pack_id {
                "cyr_v6" | "cyr_small" => {
                    s.use_cyrillic_model = enable;
                    if enable {
                        s.cyrillic_variant = if pack_id == "cyr_small" {
                            ocr_core::ModelVariant::Small
                        } else {
                            ocr_core::ModelVariant::Medium
                        };
                    }
                }
                "doc_ori" => s.use_doc_ori = enable,
                "line_ori" => s.use_line_ori = enable,
                "table_ppv3_wired" | "table_ppv3_wireless" => s.use_pp_structure_table = enable,
                _ => return,
            },
            PackKind::VlGguf => {
                if enable {
                    if let Some(id) = HdModelId::from_key(&spec.id) {
                        s.hd_model = id;
                    }
                    s.vl_pack_id = Some(spec.id.clone());
                    s.custom_vl_model = None;
                    s.hd_mode = true;
                } else {
                    s.hd_mode = false;
                }
            }
        }
        let _ = s.save(&cfg_p);

        let cb = if let Ok(mut g) = self.shared.lock() {
            let dir = g.models_dir.clone();
            let cat = g.catalog.clone();
            let cat_upd = refresh_pack_states(&dir, &cat, &s, &mut g.pack_states);
            g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
            Some(Arc::clone(&g.on_models_changed))
        } else {
            None
        };
        if let Some(cb) = cb {
            cb();
        }
        self.rebuild_ui();
    }

    fn remove_pack(&self, pack_id: &str) {
        let (dir, cat, spec, cb) = {
            let Ok(g) = self.shared.lock() else {
                return;
            };
            let Some(spec) = g.catalog.find_pack(pack_id).cloned() else {
                return;
            };
            (
                g.models_dir.clone(),
                g.catalog.clone(),
                spec,
                Arc::clone(&g.on_models_changed),
            )
        };
        let is_vl = spec.kind == PackKind::VlGguf;
        if is_vl {
            cb();
        }
        let cfg_p = AppSettings::default_config_path();
        let mut s = AppSettings::load_or_default(&cfg_p);
        if remove_pack_files(&dir, &cat, &spec, &mut s) {
            let _ = s.save(&cfg_p);
            if let Ok(mut g) = self.shared.lock() {
                g.upstream_updates.remove(pack_id);
            }
        }
        if !is_vl {
            cb();
        }
        self.refresh_states_from_disk();
        self.rebuild_ui();
    }
}

fn bgr_to_rgba(bgr: u32) -> gdk::RGBA {
    let r = (bgr & 0xFF) as f32 / 255.0;
    let g = ((bgr >> 8) & 0xFF) as f32 / 255.0;
    let b = ((bgr >> 16) & 0xFF) as f32 / 255.0;
    gdk::RGBA::new(r, g, b, 1.0)
}

fn rgba_to_bgr(c: gdk::RGBA) -> u32 {
    let r = (c.red().clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (c.green().clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (c.blue().clamp(0.0, 1.0) * 255.0).round() as u32;
    (b << 16) | (g << 8) | r
}

fn make_toggle<F>(
    label: &str,
    active: bool,
    suppress: &Rc<Cell<bool>>,
    on_change: F,
) -> gtk4::CheckButton
where
    F: Fn(&mut AppSettings, bool) + 'static,
{
    let cb = gtk4::CheckButton::with_label(label);
    cb.set_active(active);
    let sup = Rc::clone(suppress);
    cb.connect_toggled(move |c| {
        if sup.get() {
            return;
        }
        let path = AppSettings::default_config_path();
        let mut cfg = AppSettings::load_or_default(&path);
        on_change(&mut cfg, c.is_active());
        let _ = cfg.save(&path);
    });
    cb
}

fn spawn_update_check(shared: Arc<Mutex<SharedState>>, dirty: Arc<AtomicBool>) {
    let (dir, cat) = {
        let Ok(mut g) = shared.lock() else {
            return;
        };
        if g.checking_updates || g.updating_all {
            return;
        }
        g.checking_updates = true;
        g.update_status = "Checking...".to_string();
        dirty.store(true, Ordering::Release);
        (g.models_dir.clone(), g.catalog.clone())
    };

    thread::spawn(move || {
        let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
        let res = check_all_updates(&dir, &cat, &cfg);
        if let Ok(mut g) = shared.lock() {
            g.checking_updates = false;
            if let Some(new_cat) = res.catalog {
                g.catalog = new_cat;
            }
            g.upstream_updates = res.upstream_updates;
            g.llama_update_tag = res.llama_update_tag;
            let c = g.catalog.clone();
            let cat_upd = refresh_pack_states(&dir, &c, &cfg, &mut g.pack_states);
            g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
            let total = g.updates.len() + usize::from(g.llama_update_tag.is_some());
            g.update_status = if total > 0 {
                String::new()
            } else if let Some(newer) = res.newer_vl_release {
                format!("{newer} in VL")
            } else if res.error.is_some() {
                "Check failed".to_string()
            } else {
                "Up to date".to_string()
            };
            dirty.store(true, Ordering::Release);
        }
    });
}

fn spawn_update_all(shared: Arc<Mutex<SharedState>>, dirty: Arc<AtomicBool>) {
    let (dir, packs, update_llama, has_vl, cb) = {
        let Ok(mut g) = shared.lock() else {
            return;
        };
        if g.updating_all || g.checking_updates {
            return;
        }
        let packs: Vec<ModelPackSpec> = g
            .catalog
            .packs
            .iter()
            .filter(|p| g.updates.contains(&p.id))
            .cloned()
            .collect();
        let update_llama = g.llama_update_tag.is_some();
        if packs.is_empty() && !update_llama {
            return;
        }
        let has_vl = update_llama || packs.iter().any(|p| p.kind == PackKind::VlGguf);
        g.updating_all = true;
        let total = packs.len() + usize::from(update_llama);
        g.update_status = format!("Updating 1/{total}...");
        dirty.store(true, Ordering::Release);
        (
            g.models_dir.clone(),
            packs,
            update_llama,
            has_vl,
            Arc::clone(&g.on_models_changed),
        )
    };

    thread::spawn(move || {
        if has_vl {
            cb();
        }
        let total = packs.len() + usize::from(update_llama);
        let mut any_ok = false;
        let mut failures = 0usize;

        for (idx, spec) in packs.into_iter().enumerate() {
            let pid = spec.id.clone();
            if let Ok(mut g) = shared.lock() {
                g.update_status = format!("Updating {}/{total}...", idx + 1);
                g.pack_states
                    .insert(pid.clone(), PackStatus::Downloading("Starting...".to_string()));
                dirty.store(true, Ordering::Release);
            }
            let ps = Arc::clone(&shared);
            let pd = Arc::clone(&dirty);
            let prog_id = pid.clone();
            let res = download_model_pack(&dir, &spec, true, |step| {
                if let Ok(mut g) = ps.lock() {
                    g.pack_states
                        .insert(prog_id.clone(), PackStatus::Downloading(step.to_string()));
                    pd.store(true, Ordering::Release);
                }
            });
            let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
            if let Ok(mut g) = shared.lock() {
                match res {
                    Ok(()) => {
                        any_ok = true;
                        g.pack_states.remove(&pid);
                        g.upstream_updates.remove(&pid);
                    }
                    Err(err) => {
                        failures += 1;
                        g.pack_states.insert(pid.clone(), PackStatus::Failed(err));
                    }
                }
                let cat = g.catalog.clone();
                let cat_upd = refresh_pack_states(&dir, &cat, &cfg, &mut g.pack_states);
                g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                dirty.store(true, Ordering::Release);
            }
        }

        if update_llama {
            if let Ok(mut g) = shared.lock() {
                g.update_status = format!("Updating {total}/{total}...");
                dirty.store(true, Ordering::Release);
            }
            match update_llama_server(&dir) {
                Ok(_) => {
                    any_ok = true;
                    if let Ok(mut g) = shared.lock() {
                        g.llama_update_tag = None;
                    }
                }
                Err(_) => {
                    failures += 1;
                }
            }
        }

        if let Ok(mut g) = shared.lock() {
            g.updating_all = false;
            g.update_status = if failures > 0 {
                format!("{failures} failed")
            } else {
                "Updated".to_string()
            };
            dirty.store(true, Ordering::Release);
        }
        if any_ok {
            cb();
        }
    });
}

fn spawn_vl_folder_fetch(
    shared: Arc<Mutex<SharedState>>,
    dirty: Arc<AtomicBool>,
    folder: CatalogVlRepo,
) {
    thread::spawn(move || {
        let mut cache = RepoTreeCache::load();
        let res = resolve_folder_packs(&folder, &mut cache, true);
        let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
        if let Ok(mut g) = shared.lock() {
            g.loading_folders.remove(&folder.id);
            match res {
                Ok(packs) => {
                    g.fetched_folders.insert(folder.id.clone());
                    g.folder_errors.remove(&folder.id);
                    g.catalog.merge_dynamic_packs(packs);
                    let dir = g.models_dir.clone();
                    let cat = g.catalog.clone();
                    let cat_upd = refresh_pack_states(&dir, &cat, &cfg, &mut g.pack_states);
                    g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                }
                Err(err) => {
                    g.folder_errors.insert(folder.id.clone(), err);
                }
            }
            dirty.store(true, Ordering::Release);
        }
    });
}

fn spawn_add_vl_link(
    shared: Arc<Mutex<SharedState>>,
    dirty: Arc<AtomicBool>,
    parsed: ParsedVlLink,
) {
    thread::spawn(move || {
        let mut cache = RepoTreeCache::load();
        match parsed {
            ParsedVlLink::HfRepo { owner, repo } => {
                let repo_id = format!("{owner}/{repo}");
                let folder = CatalogVlRepo {
                    id: sanitize_id(&repo_id),
                    name: repo,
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
                match resolve_folder_packs(&folder, &mut cache, true) {
                    Ok(packs) if !packs.is_empty() => {
                        let count = packs.len();
                        let mut store = CustomVlRepoStore::load();
                        store.add_or_update(folder.clone());
                        let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
                        if let Ok(mut g) = shared.lock() {
                            g.catalog.merge_dynamic_packs(packs);
                            g.expanded_folders.insert(folder.id.clone());
                            g.fetched_folders.insert(folder.id.clone());
                            g.folder_errors.remove(&folder.id);
                            g.link_status = format!("Added {repo_id} ({count} quants)");
                            g.clear_url_entry = true;
                            let dir = g.models_dir.clone();
                            let cat = g.catalog.clone();
                            let cat_upd =
                                refresh_pack_states(&dir, &cat, &cfg, &mut g.pack_states);
                            g.updates =
                                merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                        }
                    }
                    Ok(_) => {
                        if let Ok(mut g) = shared.lock() {
                            g.link_status = format!("No GGUF models found in {repo_id}");
                        }
                    }
                    Err(err) => {
                        if let Ok(mut g) = shared.lock() {
                            g.link_status = err;
                        }
                    }
                }
                dirty.store(true, Ordering::Release);
            }
            ParsedVlLink::HfGgufFile {
                owner,
                repo,
                branch,
                file_path,
            } => match resolve_direct_gguf_pack(&owner, &repo, &branch, &file_path, &mut cache) {
                Ok((folder, pack)) => {
                    let pid = pack.id.clone();
                    let pname = pack.name.clone();
                    let mut store = CustomVlRepoStore::load();
                    store.add_or_update(folder.clone());
                    let all_p =
                        resolve_folder_packs(&folder, &mut cache, false).unwrap_or_default();
                    let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
                    if let Ok(mut g) = shared.lock() {
                        g.catalog.merge_dynamic_packs(vec![pack]);
                        g.catalog.merge_dynamic_packs(all_p);
                        g.expanded_folders.insert(folder.id.clone());
                        g.fetched_folders.insert(folder.id.clone());
                        g.folder_errors.remove(&folder.id);
                        g.link_status = format!("Installing {pname}...");
                        g.clear_url_entry = true;
                        let dir = g.models_dir.clone();
                        let cat = g.catalog.clone();
                        let cat_upd = refresh_pack_states(&dir, &cat, &cfg, &mut g.pack_states);
                        g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                    }
                    dirty.store(true, Ordering::Release);
                    spawn_pack_install(shared, dirty, pid, false);
                }
                Err(err) => {
                    if let Ok(mut g) = shared.lock() {
                        g.link_status = err;
                    }
                    dirty.store(true, Ordering::Release);
                }
            },
        }
    });
}

fn spawn_starter_install(shared: Arc<Mutex<SharedState>>, dirty: Arc<AtomicBool>) {
    let (dir, packs, cb) = {
        let Ok(mut g) = shared.lock() else {
            return;
        };
        if g.starter_status.is_some() {
            return;
        }
        let missing: Vec<ModelPackSpec> = RECOMMENDED_STARTER_IDS
            .iter()
            .filter_map(|&id| {
                let st = g.pack_states.get(id);
                if matches!(st, Some(PackStatus::InUse | PackStatus::Installed)) {
                    return None;
                }
                g.catalog.find_pack(id).cloned()
            })
            .collect();
        if missing.is_empty() {
            return;
        }
        g.starter_status = Some(format!("Downloading 1/{}...", missing.len()));
        dirty.store(true, Ordering::Release);
        (g.models_dir.clone(), missing, Arc::clone(&g.on_models_changed))
    };

    thread::spawn(move || {
        let total = packs.len();
        for (idx, spec) in packs.into_iter().enumerate() {
            let pid = spec.id.clone();
            if let Ok(mut g) = shared.lock() {
                g.starter_status = Some(format!("Downloading {}/{total}...", idx + 1));
                g.pack_states
                    .insert(pid.clone(), PackStatus::Downloading("Starting...".to_string()));
                dirty.store(true, Ordering::Release);
            }
            let ps = Arc::clone(&shared);
            let pd = Arc::clone(&dirty);
            let prog_id = pid.clone();
            let res = download_model_pack(&dir, &spec, false, |step| {
                if let Ok(mut g) = ps.lock() {
                    g.pack_states
                        .insert(prog_id.clone(), PackStatus::Downloading(step.to_string()));
                    pd.store(true, Ordering::Release);
                }
            });
            let cfg = AppSettings::load_or_default(&AppSettings::default_config_path());
            if let Ok(mut g) = shared.lock() {
                match res {
                    Ok(()) => {
                        g.pack_states.remove(&pid);
                        g.upstream_updates.remove(&pid);
                    }
                    Err(err) => {
                        g.pack_states.insert(pid.clone(), PackStatus::Failed(err));
                    }
                }
                let cat = g.catalog.clone();
                let cat_upd = refresh_pack_states(&dir, &cat, &cfg, &mut g.pack_states);
                g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                dirty.store(true, Ordering::Release);
            }
        }
        if let Ok(mut g) = shared.lock() {
            g.starter_status = None;
            dirty.store(true, Ordering::Release);
        }
        cb();
    });
}

fn spawn_pack_install(
    shared: Arc<Mutex<SharedState>>,
    dirty: Arc<AtomicBool>,
    pack_id: String,
    force_redownload: bool,
) {
    let (dir, spec, pre_reload, cb) = {
        let Ok(mut g) = shared.lock() else {
            return;
        };
        let Some(spec) = g.catalog.find_pack(&pack_id).cloned() else {
            return;
        };
        if matches!(g.pack_states.get(&pack_id), Some(PackStatus::Downloading(_))) {
            return;
        }
        let pre_reload = (force_redownload && spec.kind == PackKind::VlGguf)
            .then(|| Arc::clone(&g.on_models_changed));
        g.pack_states.insert(
            pack_id.clone(),
            PackStatus::Downloading("Starting...".to_string()),
        );
        dirty.store(true, Ordering::Release);
        (
            g.models_dir.clone(),
            spec,
            pre_reload,
            Arc::clone(&g.on_models_changed),
        )
    };

    thread::spawn(move || {
        if let Some(pre_cb) = pre_reload {
            pre_cb();
        }
        let ps = Arc::clone(&shared);
        let pd = Arc::clone(&dirty);
        let prog_id = pack_id.clone();
        let res = download_model_pack(&dir, &spec, force_redownload, |step| {
            if let Ok(mut g) = ps.lock() {
                g.pack_states
                    .insert(prog_id.clone(), PackStatus::Downloading(step.to_string()));
                pd.store(true, Ordering::Release);
            }
        });

        let ok = {
            let Ok(mut g) = shared.lock() else {
                return;
            };
            match res {
                Ok(()) => {
                    if pack_id == "cyr_v6" {
                        let _ = fs::remove_file(dir.join("rec/cyrillic-medium/model.onnx"));
                    }
                    let cfg_p = AppSettings::default_config_path();
                    let mut cfg = AppSettings::load_or_default(&cfg_p);
                    if spec.kind == PackKind::VlGguf {
                        if let Some(id) = HdModelId::from_key(&spec.id) {
                            cfg.hd_model = id;
                        }
                        cfg.vl_pack_id = Some(spec.id.clone());
                        cfg.custom_vl_model = None;
                        let _ = cfg.save(&cfg_p);
                    }
                    g.pack_states.remove(&pack_id);
                    g.upstream_updates.remove(&pack_id);
                    let cat = g.catalog.clone();
                    let cat_upd = refresh_pack_states(&dir, &cat, &cfg, &mut g.pack_states);
                    g.updates = merge_updates(cat_upd, &g.upstream_updates, &g.pack_states);
                    dirty.store(true, Ordering::Release);
                    true
                }
                Err(err) => {
                    g.pack_states.insert(pack_id.clone(), PackStatus::Failed(err));
                    dirty.store(true, Ordering::Release);
                    false
                }
            }
        };
        if ok {
            cb();
        }
    });
}