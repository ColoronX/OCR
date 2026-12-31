//! Resident Linux OCR daemon (KDE Plasma Wayland + X11):
//! Unix-socket single-instance host + KDE StatusNotifierItem tray + GTK4 overlay/Settings/Text Window
//! + low-RAM on-demand ONNX (`PP-OCRv6` + `SLANet+`/`PP-StructureV3`) + lazy VL (`llama-server`) + `rxing` QR/barcodes.

#[cfg(target_os = "linux")]
mod capture;
#[cfg(target_os = "linux")]
mod clipboard;
#[cfg(target_os = "linux")]
mod editor;
#[cfg(target_os = "linux")]
mod manager;
#[cfg(target_os = "linux")]
mod overlay;
#[cfg(target_os = "linux")]
mod theme;
#[cfg(target_os = "linux")]
mod tray;

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("ocr-linux is a Linux-only binary.");
}

#[cfg(target_os = "linux")]
fn main() -> std::process::ExitCode {
    match linux_app::run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(target_os = "linux")]
mod linux_app {
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::env;
    use std::fs;
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::rc::Rc;
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    use gtk4::gdk;
    use gtk4::gio;
    use gtk4::glib;
    use gtk4::prelude::*;
    use ocr_app::models::{has_core_onnx_models, resolve_default_models_dir};
    use ocr_app::pipeline::{
        CaptureOutcome, SharedHdEngine, build_ocr_config, run_hd_capture,
        run_onnx_with_barcode_fallback, try_barcode_capture,
    };
    use ocr_app::settings::{AppSettings, FormatMode, LangChoice};
    use ocr_core::{ExplicitLang, LanguageMode, ModelPaths, OcrConfig, OcrEngine};

    use crate::capture::ScreenCapture;
    use crate::clipboard::{set_clipboard_text_and_html, show_notification};
    use crate::editor::EditorWindow;
    use crate::manager::ManagerWindow;
    use crate::overlay;
    use crate::tray::{
        TrayCommand, TrayGuard, ensure_desktop_integration, is_autostart_enabled,
        open_system_shortcuts, set_autostart_enabled,
    };

    const OCR_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
    const HD_IDLE_TIMEOUT: Duration = Duration::from_secs(180);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ClientCommand {
        Grab,
        Settings,
        Editor,
        Quit,
    }

    struct CliArgs {
        client_cmd: Option<ClientCommand>,
        models_dir: PathBuf,
        format: Option<FormatMode>,
        lang_choice: Option<LangChoice>,
        threads: Option<usize>,
    }

    enum EngineState {
        NotInstalled,
        Idle,
        Loading,
        Ready(Box<OcrEngine>),
        Failed(String),
    }

    type SharedEngine = Arc<(Mutex<EngineState>, Condvar)>;

    enum UiEvent {
        Grab,
        OpenEditor,
        OpenShortcuts,
        OpenSettings,
        ToggleAutostart,
        ReloadEngines,
        CaptureFinished {
            result: Result<Option<CaptureOutcome>, String>,
            settings: AppSettings,
            capture_ms: f32,
            width: i32,
            height: i32,
            zoom: f32,
        },
        Quit,
    }

    thread_local! {
        static MAIN_EVENT_DISPATCHER: RefCell<Option<Box<dyn Fn()>>> = const { RefCell::new(None) };
    }

    /// Event-driven cross-thread notifier that wakes the GLib main loop immediately (`0ms` lag,
    /// `0` idle polling wakeups).
    #[derive(Clone)]
    struct EventSender {
        queue: Arc<Mutex<VecDeque<UiEvent>>>,
    }

    impl EventSender {
        fn new() -> Self {
            Self {
                queue: Arc::new(Mutex::new(VecDeque::new())),
            }
        }

        fn send(&self, ev: UiEvent) {
            if let Ok(mut q) = self.queue.lock() {
                q.push_back(ev);
            }
            glib::MainContext::default().invoke(|| {
                MAIN_EVENT_DISPATCHER.with(|slot| {
                    if let Some(dispatch) = slot.borrow().as_ref() {
                        dispatch();
                    }
                });
            });
        }
    }

    pub fn run() -> Result<(), String> {
        let Some(cli) = parse_args()? else {
            print_usage();
            return Ok(());
        };

        let sock_path = socket_path();
        if let Some(cmd) = cli.client_cmd {
            return send_client_command(&sock_path, cmd);
        }

        // Single-instance check via Unix socket.
        if UnixStream::connect(&sock_path).is_ok() {
            return Err("OCR is already running in the system tray.".to_string());
        }
        let _ = fs::remove_file(&sock_path);

        let listener = UnixListener::bind(&sock_path)
            .map_err(|e| format!("failed to bind {}: {e}", sock_path.display()))?;
        let _ = fs::set_permissions(&sock_path, fs::Permissions::from_mode(0o600));

        let config_path = AppSettings::default_config_path();
        let mut settings = AppSettings::load_or_default(&config_path);
        if let Some(f) = cli.format {
            settings.format = f;
        }
        if let Some(choice) = cli.lang_choice {
            settings.apply_choice(choice);
        }

        let paths = settings.resolve_model_paths(&cli.models_dir);
        let core_installed = paths.validate().is_ok();
        let _ = build_ocr_config(&settings, cli.threads)?;

        // Keep idle startup RAM minimal: load ONNX on first grab (pre-warmed while dragging
        // the selection rectangle) and unload after 60s of inactivity.
        let initial_state = if core_installed {
            EngineState::Idle
        } else {
            EngineState::NotInstalled
        };
        let shared_engine: SharedEngine = Arc::new((Mutex::new(initial_state), Condvar::new()));

        let hd_engine: SharedHdEngine = Arc::new(Mutex::new(None));
        let open_setup_on_boot = !has_core_onnx_models(&cli.models_dir)
            && settings.resolve_vl_paths(&cli.models_dir).is_none();

        let tx = EventSender::new();

        // Unix socket listener thread for `ocr-linux --grab` / `--settings` / `--editor` / `--quit`.
        let tx_sock = tx.clone();
        thread::Builder::new()
            .name("ocr-ipc".to_string())
            .spawn(move || {
                for conn in listener.incoming().flatten() {
                    let mut reader = BufReader::new(conn);
                    let mut line = String::new();
                    if reader.read_line(&mut line).is_ok() {
                        let ev = match line.trim() {
                            "grab" => Some(UiEvent::Grab),
                            "settings" => Some(UiEvent::OpenSettings),
                            "editor" => Some(UiEvent::OpenEditor),
                            "quit" => Some(UiEvent::Quit),
                            _ => None,
                        };
                        if let Some(event) = ev {
                            tx_sock.send(event);
                        }
                    }
                }
            })
            .map_err(|e| format!("failed to spawn IPC thread: {e}"))?;

        thread::spawn(ensure_desktop_integration);

        let tx_tray = tx.clone();
        let tray = TrayGuard::spawn(Arc::new(move |cmd| {
            let ev = match cmd {
                TrayCommand::Grab => UiEvent::Grab,
                TrayCommand::OpenEditor => UiEvent::OpenEditor,
                TrayCommand::OpenShortcuts => UiEvent::OpenShortcuts,
                TrayCommand::OpenSettings => UiEvent::OpenSettings,
                TrayCommand::ToggleAutostart => UiEvent::ToggleAutostart,
                TrayCommand::Exit => UiEvent::Quit,
            };
            tx_tray.send(ev);
        }))
        .ok();
        let tray_cell = Rc::new(RefCell::new(tray));

        let app = gtk4::Application::builder()
            .application_id("org.openocr.linux")
            .flags(gio::ApplicationFlags::NON_UNIQUE)
            .build();

        let models_dir = cli.models_dir;
        let threads = cli.threads;
        let sock_cleanup = sock_path.clone();

        let hd_exit = Arc::clone(&hd_engine);
        app.connect_activate(move |app| {
            gtk4::Window::set_default_icon_name("org.openocr.linux");
            let css_provider = install_app_css(&settings);

            let hold_guard: Rc<RefCell<Option<gio::ApplicationHoldGuard>>> =
                Rc::new(RefCell::new(Some(app.hold())));
            let editor = EditorWindow::new();

            let hd_reload = Arc::clone(&hd_engine);
            let tx_reload = tx.clone();
            let manager = ManagerWindow::new(
                models_dir.clone(),
                css_provider.clone(),
                Arc::new(move || {
                    if let Ok(mut guard) = hd_reload.lock() {
                        if let Some(mut eng) = guard.take() {
                            eng.shutdown();
                        }
                    }
                    tx_reload.send(UiEvent::ReloadEngines);
                }),
            );

            let busy = Rc::new(RefCell::new(false));
            let last_finish = Rc::new(RefCell::new(Instant::now()));
            let active_settings = Rc::new(RefCell::new(settings.clone()));

            // 15s idle sweep: unload ONNX sessions after 60s and VL `llama-server` after 180s.
            let hd_idle = Arc::clone(&hd_engine);
            let shared_idle = Arc::clone(&shared_engine);
            let busy_idle = Rc::clone(&busy);
            let finish_idle = Rc::clone(&last_finish);
            let app_idle = app.clone();
            glib::timeout_add_local(Duration::from_secs(15), move || {
                let mut freed_any = false;
                if let Ok(mut guard) = hd_idle.try_lock() {
                    if let Some(eng) = guard.as_mut() {
                        let was_running = eng.is_running();
                        eng.shutdown_if_idle(HD_IDLE_TIMEOUT);
                        if was_running && !eng.is_running() {
                            freed_any = true;
                        }
                    }
                }
                if !*busy_idle.borrow() && finish_idle.borrow().elapsed() >= OCR_IDLE_TIMEOUT {
                    let (lock, cvar) = &*shared_idle;
                    if let Ok(mut guard) = lock.try_lock() {
                        if matches!(*guard, EngineState::Ready(_)) {
                            *guard = EngineState::Idle;
                            cvar.notify_all();
                            freed_any = true;
                        }
                    }
                }
                if freed_any {
                    ocr_core::trim_process_memory();
                }

                // GPU drivers and allocators keep memory after the models are dropped;
                // only a fresh process gives it back.
                let engine_idle = shared_idle
                    .0
                    .try_lock()
                    .is_ok_and(|g| matches!(*g, EngineState::Idle));
                let vl_stopped = hd_idle
                    .try_lock()
                    .is_ok_and(|g| g.as_ref().is_none_or(|e| !e.is_running()));
                if engine_idle
                    && vl_stopped
                    && !*busy_idle.borrow()
                    && finish_idle.borrow().elapsed() >= OCR_IDLE_TIMEOUT
                    && app_idle.windows().iter().all(|w| !w.is_visible())
                {
                    restart_to_free_memory();
                }
                glib::ControlFlow::Continue
            });

            if open_setup_on_boot {
                manager.open_or_focus(app);
            }

            let app_c = app.clone();
            let editor_c = editor.clone();
            let manager_c = manager.clone();
            let tray_c = Rc::clone(&tray_cell);
            let shared_c = Arc::clone(&shared_engine);
            let hd_c = Arc::clone(&hd_engine);
            let models_c = models_dir.clone();
            let cfg_path_c = config_path.clone();
            let tx_c = tx.clone();
            let queue_c = Arc::clone(&tx.queue);
            let sock_c = sock_cleanup.clone();
            let css_c = css_provider.clone();

            let dispatch = move || {
                loop {
                    let next = queue_c.lock().ok().and_then(|mut q| q.pop_front());
                    let Some(ev) = next else {
                        break;
                    };
                    match ev {
                        UiEvent::Grab => {
                            if *busy.borrow() {
                                continue;
                            }
                            *busy.borrow_mut() = true;
                            start_grab(
                                &app_c,
                                &shared_c,
                                &hd_c,
                                &models_c,
                                threads,
                                &cfg_path_c,
                                &active_settings,
                                &busy,
                                &manager_c,
                                &tx_c,
                                &css_c,
                            );
                        }
                        UiEvent::OpenEditor => {
                            let disk = AppSettings::load_or_default(&cfg_path_c);
                            crate::theme::apply_theme(&css_c, &disk);
                            editor_c.open_or_focus(&app_c);
                        }
                        UiEvent::OpenShortcuts => open_system_shortcuts(),
                        UiEvent::OpenSettings => {
                            let disk = AppSettings::load_or_default(&cfg_path_c);
                            crate::theme::apply_theme(&css_c, &disk);
                            manager_c.open_or_focus(&app_c);
                        }
                        UiEvent::ToggleAutostart => {
                            let cur = is_autostart_enabled();
                            if let Err(err) = set_autostart_enabled(!cur) {
                                eprintln!("[ocr] autostart toggle failed: {err}");
                            }
                            if let Some(ref t) = *tray_c.borrow() {
                                t.refresh();
                            }
                        }
                        UiEvent::ReloadEngines => {
                            let disk = AppSettings::load_or_default(&cfg_path_c);
                            {
                                let mut s = active_settings.borrow_mut();
                                s.hd_mode = disk.hd_mode;
                                s.vl_pack_id = disk.vl_pack_id;
                                s.custom_vl_model = disk.custom_vl_model;
                                s.custom_det = disk.custom_det.clone();
                                s.custom_rec = disk.custom_rec.clone();
                                s.det_variant = disk.det_variant;
                                s.rec_variant = disk.rec_variant;
                                s.use_cyrillic_model = disk.use_cyrillic_model;
                                s.cyrillic_variant = disk.cyrillic_variant;
                                s.use_doc_ori = disk.use_doc_ori;
                                s.use_line_ori = disk.use_line_ori;
                                s.use_pp_structure_table = disk.use_pp_structure_table;
                            }
                            let s_snap = active_settings.borrow().clone();
                            let p = s_snap.resolve_model_paths(&models_c);
                            let next_state = if p.validate().is_ok() {
                                EngineState::Idle
                            } else {
                                EngineState::NotInstalled
                            };
                            let (lock, cvar) = &*shared_c;
                            if let Ok(mut guard) = lock.lock() {
                                *guard = next_state;
                                cvar.notify_all();
                            }
                            ocr_core::trim_process_memory();
                        }
                        UiEvent::CaptureFinished {
                            result,
                            settings: s,
                            capture_ms,
                            width,
                            height,
                            zoom,
                        } => {
                            *busy.borrow_mut() = false;
                            *last_finish.borrow_mut() = Instant::now();
                            ocr_core::trim_process_memory();
                            match result {
                                Ok(Some(outcome)) => {
                                    if outcome.text.is_empty() {
                                        eprintln!(
                                            "[ocr] no text in {width}x{height} (cap={capture_ms:.1}ms)"
                                        );
                                        continue;
                                    }
                                    if let Err(err) = set_clipboard_text_and_html(
                                        &outcome.text,
                                        outcome.html_table.as_deref(),
                                    ) {
                                        show_notification(
                                            "OCR - Error".to_string(),
                                            err,
                                            None::<fn()>,
                                        );
                                        continue;
                                    }
                                    editor_c.push_grab(
                                        &app_c,
                                        &outcome.text,
                                        s.open_editor_after_grab,
                                    );
                                    if s.toast_preview && !s.open_editor_after_grab {
                                        let tx_ed = tx_c.clone();
                                        show_notification(
                                            outcome.toast_title,
                                            outcome.text.clone(),
                                            Some(move || {
                                                tx_ed.send(UiEvent::OpenEditor);
                                            }),
                                        );
                                    }
                                    eprintln!(
                                        "\n--- copied (zoom={zoom:.1}x, cap={capture_ms:.1}ms, total={:.1}ms) ---\n{}",
                                        outcome.total_ms, outcome.text
                                    );
                                }
                                Ok(None) => {
                                    let tx_set = tx_c.clone();
                                    show_notification(
                                        "OCR - Models Needed".to_string(),
                                        "No core OCR models installed. Click to open Settings."
                                            .to_string(),
                                        Some(move || {
                                            tx_set.send(UiEvent::OpenSettings);
                                        }),
                                    );
                                }
                                Err(err) => {
                                    eprintln!("[ocr] error: {err}");
                                    show_notification(
                                        "OCR - Error".to_string(),
                                        err,
                                        None::<fn()>,
                                    );
                                }
                            }
                        }
                        UiEvent::Quit => {
                            if let Ok(mut guard) = hd_c.lock() {
                                if let Some(mut eng) = guard.take() {
                                    eng.shutdown();
                                }
                            }
                            *tray_c.borrow_mut() = None;
                            let _ = fs::remove_file(&sock_c);
                            *hold_guard.borrow_mut() = None;
                            app_c.quit();
                            break;
                        }
                    }
                }
            };

            MAIN_EVENT_DISPATCHER.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(dispatch));
            });
            // Drain any IPC events that arrived while GTK was initializing.
            glib::MainContext::default().invoke(|| {
                MAIN_EVENT_DISPATCHER.with(|slot| {
                    if let Some(d) = slot.borrow().as_ref() {
                        d();
                    }
                });
            });

            eprintln!("OCR ready in tray! Right-click the tray icon -> Shortcuts... to set a global shortcut.");
        });

        // Pass empty args to GTK4 so our own CLI flags don't trigger GApplication unknown-option errors.
        let empty_args: [&str; 0] = [];
        let _ = app.run_with_args(&empty_args);

        if let Ok(mut guard) = hd_exit.lock() {
            if let Some(mut eng) = guard.take() {
                eng.shutdown();
            }
        }
        let _ = fs::remove_file(&sock_path);
        Ok(())
    }

    /// Replace this process with a fresh copy if it holds more than `LIMIT_MB`.
    fn restart_to_free_memory() {
        use std::os::unix::process::CommandExt;
        const LIMIT_MB: u64 = 400;

        let resident_mb = fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|status| {
                let line = status.lines().find(|l| l.starts_with("VmRSS:"))?;
                line.split_whitespace().nth(1)?.parse::<u64>().ok()
            })
            .map_or(0, |kb| kb / 1024);
        if resident_mb < LIMIT_MB {
            return;
        }
        // Copied text disappears with its owner unless a clipboard manager keeps it.
        // KDE has one; elsewhere wait until something else has been copied.
        let kde = std::env::var("XDG_CURRENT_DESKTOP").is_ok_and(|d| d.contains("KDE"));
        if !kde && gtk4::gdk::Display::default().is_some_and(|d| d.clipboard().is_local()) {
            return;
        }
        let Some(exe) = std::env::current_exe().ok().filter(|path| path.is_file()) else {
            return;
        };
        eprintln!("[ocr] idle with {resident_mb} MB: restarting to free memory");
        let args = std::env::args_os()
            .skip(1)
            .filter(|a| a != "--settings" && a != "--grab");
        // Only returns on failure.
        let err = std::process::Command::new(exe).args(args).exec();
        eprintln!("[ocr] restart failed: {err}");
    }

    #[allow(clippy::too_many_arguments)]
    fn start_grab(
        app: &gtk4::Application,
        shared_engine: &SharedEngine,
        hd_engine: &SharedHdEngine,
        models_dir: &PathBuf,
        threads: Option<usize>,
        config_path: &PathBuf,
        active_settings: &Rc<RefCell<AppSettings>>,
        busy: &Rc<RefCell<bool>>,
        manager: &ManagerWindow,
        tx: &EventSender,
        css_provider: &gtk4::CssProvider,
    ) {
        let t_cap = Instant::now();
        let capture = match ScreenCapture::capture_active_screen() {
            Ok(c) => Rc::new(c),
            Err(err) => {
                *busy.borrow_mut() = false;
                eprintln!("[ocr] capture error: {err}");
                show_notification("OCR - Error".to_string(), err, None::<fn()>);
                return;
            }
        };
        let capture_ms = t_cap.elapsed().as_secs_f32() * 1000.0;

        let disk = AppSettings::load_or_default(config_path);
        let mut s = active_settings.borrow().clone();
        s.parsing_enabled = disk.parsing_enabled;
        s.toast_preview = disk.toast_preview;
        s.open_editor_after_grab = disk.open_editor_after_grab;
        s.dark_mode_fix = disk.dark_mode_fix;
        s.upscale_small = disk.upscale_small;
        s.hd_mode = disk.hd_mode;
        s.vl_pack_id = disk.vl_pack_id;
        s.custom_vl_model = disk.custom_vl_model;
        s.custom_det = disk.custom_det.clone();
        s.custom_rec = disk.custom_rec.clone();
        s.accent_color = disk.accent_color;
        s.selection_color = disk.selection_color;
        crate::theme::apply_theme(css_provider, &s);

        let resolved_vl = s.resolve_vl_paths(models_dir);
        let vl_available = resolved_vl.is_some();
        let vl_label = resolved_vl.as_ref().map(|hp| hp.display_label());
        if let Some(ref hp) = resolved_vl {
            s.vl_pack_id = hp.custom_name.is_none().then(|| hp.key_id.clone());
            s.custom_vl_model = hp.custom_name.clone();
        }
        *active_settings.borrow_mut() = s.clone();
        if !(s.hd_mode && vl_available) {
            maybe_prewarm_engine(shared_engine, models_dir, threads, &s);
        }

        let cap_cb = Rc::clone(&capture);
        let shared_cb = Arc::clone(shared_engine);
        let hd_cb = Arc::clone(hd_engine);
        let models_cb = models_dir.clone();
        let cfg_p_cb = config_path.clone();
        let st_cb = Rc::clone(active_settings);
        let busy_cb = Rc::clone(busy);
        let mgr_cb = manager.clone();
        let app_cb = app.clone();
        let tx_cb = tx.clone();

        overlay::open_overlay(app, capture, s, vl_available, vl_label, move |res| {
            let mut updated_settings = st_cb.borrow().clone();
            if res.settings_changed {
                updated_settings = res.settings;
                *st_cb.borrow_mut() = updated_settings.clone();
                let _ = updated_settings.save(&cfg_p_cb);
            }

            if res.open_manager_requested {
                *busy_cb.borrow_mut() = false;
                mgr_cb.open_or_focus(&app_cb);
                return;
            }

            let Some(rect) = res.selection else {
                *busy_cb.borrow_mut() = false;
                return;
            };
            let Some(crop_rgb) = cap_cb.crop_to_rgb(rect) else {
                *busy_cb.borrow_mut() = false;
                return;
            };

            let zoom = res.zoom;
            let w = rect.width;
            let h = rect.height;
            let models_w = models_cb.clone();
            thread::Builder::new()
                .name("ocr-worker".to_string())
                .spawn(move || {
                    let result = execute_ocr_job(
                        &shared_cb,
                        &hd_cb,
                        &models_w,
                        resolved_vl,
                        threads,
                        &crop_rgb,
                        zoom,
                        &updated_settings,
                    );
                    tx_cb.send(UiEvent::CaptureFinished {
                        result,
                        settings: updated_settings,
                        capture_ms,
                        width: w,
                        height: h,
                        zoom,
                    });
                })
                .ok();
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_ocr_job(
        shared_engine: &SharedEngine,
        hd_engine: &SharedHdEngine,
        models_dir: &Path,
        resolved_vl: Option<ocr_core::HdModelPaths>,
        threads: Option<usize>,
        crop_rgb: &image::RgbImage,
        zoom: f32,
        settings: &AppSettings,
    ) -> Result<Option<CaptureOutcome>, String> {
        if let Some(vl_paths) = resolved_vl.filter(|_| settings.hd_mode) {
            // In VL mode, a fast QR/barcode check avoids a multi-second VLM round-trip.
            if let Some(outcome) = try_barcode_capture(crop_rgb, settings) {
                return Ok(Some(outcome));
            }
            match run_hd_capture(hd_engine, &vl_paths, threads, crop_rgb, settings) {
                Ok(outcome) => return Ok(Some(outcome)),
                Err(err) => {
                    eprintln!("[ocr] VL error ({err}); falling back to PP-OCRv6");
                    if let Ok(mut guard) = hd_engine.lock() {
                        if let Some(mut eng) = guard.take() {
                            eng.shutdown();
                        }
                    }
                }
            }
        }

        maybe_prewarm_engine(shared_engine, models_dir, threads, settings);

        let (lock, cvar) = &**shared_engine;
        let mut guard = lock
            .lock()
            .map_err(|_| "engine state lock poisoned".to_string())?;
        while matches!(*guard, EngineState::Loading) {
            guard = cvar
                .wait(guard)
                .map_err(|_| "engine condvar wait poisoned".to_string())?;
        }
        let engine = match &mut *guard {
            EngineState::Ready(eng) => eng,
            EngineState::NotInstalled | EngineState::Idle => return Ok(None),
            EngineState::Failed(msg) => return Err(msg.clone()),
            EngineState::Loading => unreachable!(),
        };
        let outcome = run_onnx_with_barcode_fallback(engine, crop_rgb, zoom, settings)?;
        Ok(Some(outcome))
    }

    fn maybe_prewarm_engine(
        shared: &SharedEngine,
        models_dir: &Path,
        threads: Option<usize>,
        settings: &AppSettings,
    ) {
        let paths = settings.resolve_model_paths(models_dir);
        if paths.validate().is_err() {
            return;
        }
        let Ok(cfg) = build_ocr_config(settings, threads) else {
            return;
        };
        let (lock, cvar) = &**shared;
        let should_spawn = if let Ok(mut guard) = lock.lock() {
            if matches!(*guard, EngineState::Idle | EngineState::Failed(_)) {
                *guard = EngineState::Loading;
                cvar.notify_all();
                true
            } else {
                false
            }
        } else {
            false
        };
        if should_spawn {
            spawn_engine_loader(Arc::clone(shared), paths, cfg);
        }
    }

    fn spawn_engine_loader(shared: SharedEngine, paths: ModelPaths, cfg: OcrConfig) {
        thread::spawn(move || {
            let t0 = Instant::now();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                OcrEngine::new(&paths, cfg)
            }));
            let load_ms = t0.elapsed().as_secs_f32() * 1000.0;

            let (lock, cvar) = &*shared;
            if let Ok(mut guard) = lock.lock() {
                match result {
                    Ok(Ok(engine)) => {
                        eprintln!(
                            "[ocr] PP-OCRv6 loaded ({load_ms:.1} ms) | cyrillic={} | table={}",
                            engine.has_cyrillic_model(),
                            engine.has_table_model()
                        );
                        *guard = EngineState::Ready(Box::new(engine));
                    }
                    Ok(Err(err)) => {
                        let msg = err.to_string();
                        eprintln!("[ocr] model load failed: {msg}");
                        *guard = EngineState::Failed(msg);
                    }
                    Err(_) => {
                        let msg = "OCR engine initialization panicked".to_string();
                        eprintln!("[ocr] {msg}");
                        *guard = EngineState::Failed(msg);
                    }
                }
                cvar.notify_all();
            }
        });
    }

    fn socket_path() -> PathBuf {
        if let Some(runtime_dir) = env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
            return PathBuf::from(runtime_dir).join("ocr.sock");
        }
        env::temp_dir().join("ocr.sock")
    }

    fn send_client_command(sock_path: &PathBuf, cmd: ClientCommand) -> Result<(), String> {
        let mut stream = UnixStream::connect(sock_path).map_err(|_| {
            "OCR daemon is not running. Start `ocr-linux` first (or enable the user systemd service)."
                .to_string()
        })?;
        let wire = match cmd {
            ClientCommand::Grab => "grab\n",
            ClientCommand::Settings => "settings\n",
            ClientCommand::Editor => "editor\n",
            ClientCommand::Quit => "quit\n",
        };
        stream
            .write_all(wire.as_bytes())
            .map_err(|e| format!("failed to send IPC command: {e}"))
    }

    fn install_app_css(settings: &AppSettings) -> gtk4::CssProvider {
        let provider = gtk4::CssProvider::new();
        crate::theme::apply_theme(&provider, settings);
        if let Some(display) = gdk::Display::default() {
            // Priority above STYLE_PROVIDER_PRIORITY_USER (800) so KDE's ~/.config/gtk-4.0/gtk.css
            // `:backdrop` rules cannot override our active/unfocused colors.
            gtk4::style_context_add_provider_for_display(
                &display,
                &provider,
                gtk4::STYLE_PROVIDER_PRIORITY_USER + 1,
            );
        }
        provider
    }

    fn parse_args() -> Result<Option<CliArgs>, String> {
        let mut raw = env::args().skip(1);
        let mut client_cmd = None;
        let mut models_dir: Option<PathBuf> = None;
        let mut format: Option<FormatMode> = None;
        let mut lang_choice: Option<LangChoice> = None;
        let mut threads: Option<usize> = None;

        while let Some(arg) = raw.next() {
            match arg.as_str() {
                "-h" | "--help" => return Ok(None),
                "--grab" => client_cmd = Some(ClientCommand::Grab),
                "--settings" => client_cmd = Some(ClientCommand::Settings),
                "--editor" => client_cmd = Some(ClientCommand::Editor),
                "--quit" => client_cmd = Some(ClientCommand::Quit),
                "--models" => {
                    let val = raw
                        .next()
                        .ok_or_else(|| "--models requires a directory path".to_string())?;
                    models_dir = Some(PathBuf::from(val));
                }
                "--mode" => {
                    let val = raw.next().ok_or_else(|| {
                        "--mode requires auto|single-line|url|table|markdown|code|raw".to_string()
                    })?;
                    format = Some(
                        FormatMode::from_key(&val)
                            .ok_or_else(|| format!("invalid --mode `{val}`"))?,
                    );
                }
                "--lang" => {
                    let val = raw.next().ok_or_else(|| {
                        "--lang requires mixed|main|cyrillic|<lang>".to_string()
                    })?;
                    lang_choice = Some(parse_lang_choice(&val)?);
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
                other => return Err(format!("unknown argument: {other} (run with --help)")),
            }
        }

        Ok(Some(CliArgs {
            client_cmd,
            models_dir: models_dir.unwrap_or_else(resolve_default_models_dir),
            format,
            lang_choice,
            threads,
        }))
    }

    fn parse_lang_choice(s: &str) -> Result<LangChoice, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mixed" | "auto" | "latin-cyrillic" | "latin/cyrillic" => {
                Ok(LangChoice::Mode(LanguageMode::Mixed))
            }
            "main" | "latin" | "latin-cjk" | "cjk" => Ok(LangChoice::Mode(LanguageMode::Main)),
            "cyrillic" => Ok(LangChoice::Mode(LanguageMode::Cyrillic)),
            other => ExplicitLang::from_key(other)
                .map(LangChoice::Explicit)
                .ok_or_else(|| {
                    format!("invalid --lang `{s}` (expected mixed|main|cyrillic or language like sv/uk)")
                }),
        }
    }

    fn print_usage() {
        eprintln!(
            "Usage: ocr-linux [options]\n\n\
             Resident Linux OCR daemon (KDE Plasma Wayland + X11).\n\n\
             Trigger commands (talk to the warm daemon in <1ms):\n\
             \x20 --grab           Start region selection and copy text\n\
             \x20 --settings       Open Settings & Model Manager\n\
             \x20 --editor         Open Text Window\n\
             \x20 --quit           Stop the running daemon\n\n\
             Daemon options:\n\
             \x20 --models <dir>   Model directory (default: ~/.local/share/ocr/models)\n\
             \x20 --mode <mode>    auto | single-line | url | table | markdown | code | raw\n\
             \x20 --lang <lang>    mixed | main | cyrillic | sv | uk | ...\n\
             \x20 --threads <N>    ONNX Runtime CPU intra-op threads (default: 1..=4)"
        );
    }
}