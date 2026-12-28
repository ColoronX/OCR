//! Silent Windows OCR background daemon:
//! System Tray + Single-Instance Mutex + Customizable Hotkey -> Fluent overlay ->
//! Pure ONNX (`PP-OCRv6` + `SLANet+` / `PP-StructureV3` + orientation) or HD VLM -> Toast -> Text Window.

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

/// Hint NVIDIA Optimus laptops to expose the discrete GPU for DirectML instead of the iGPU.
#[cfg(windows)]
#[allow(non_upper_case_globals)]
#[unsafe(no_mangle)]
pub static NvOptimusEnablement: u32 = 1;

#[cfg(windows)]
mod capture;
#[cfg(windows)]
mod editor;
#[cfg(windows)]
mod gfx;
#[cfg(windows)]
mod indicator;
#[cfg(windows)]
mod manager;
#[cfg(windows)]
mod overlay;
#[cfg(windows)]
mod settings;
#[cfg(windows)]
mod toast;
#[cfg(windows)]
mod tray;
#[cfg(windows)]
mod zoom;

#[cfg(not(windows))]
fn main() {
    eprintln!("ocr-win is a Windows-only binary.");
}

#[cfg(windows)]
fn main() -> std::process::ExitCode {
    match win_app::run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(msg) => {
            win_app::report_fatal_error(&msg);
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(windows)]
mod win_app {
    use std::env;
    use std::mem::size_of;
    use std::path::{Path, PathBuf};
    use std::ptr::{null, null_mut};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    use ocr_app::models::{has_core_onnx_models, resolve_default_models_dir};
    use ocr_app::pipeline::{
        CaptureOutcome, SharedHdEngine, build_ocr_config, run_hd_capture,
        run_onnx_with_barcode_fallback, try_barcode_capture,
    };
    use ocr_core::{ExplicitLang, LanguageMode, ModelPaths, OcrConfig, OcrEngine};
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
    };
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        MOD_NOREPEAT, RegisterHotKey, UnregisterHotKey,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, EndMenu, GWLP_USERDATA,
        GetMessageW, KillTimer, MB_ICONERROR, MB_OK, MSG, MessageBoxW, PostMessageW,
        PostQuitMessage, RegisterClassExW, SendMessageW, SetTimer, SetWindowLongPtrW,
        TranslateMessage, WM_COMMAND, WM_DESTROY, WM_HOTKEY, WM_LBUTTONDBLCLK, WM_RBUTTONUP,
        WM_TIMER, WM_USER, WNDCLASSEXW,
    };

    use crate::capture::{ScreenCapture, set_clipboard_text_and_html};
    use crate::editor::EditorHandle;
    use crate::indicator::LoadingIndicator;
    use crate::manager::ManagerHandle;
    use crate::overlay;
    use crate::settings::{AppSettings, FormatMode, HOTKEY_MOD_SHIFT, HOTKEY_MOD_WIN, LangChoice};
    use crate::toast;
    use crate::tray::{
        CMD_EDIT, CMD_EXIT, CMD_GRAB, CMD_MANAGER, CMD_STARTUP, SingleInstanceGuard, TrayIcon,
        WM_TRAY_CALLBACK, is_run_at_startup, set_run_at_startup,
    };

    const HOTKEY_ID: i32 = 1;
    const IDLE_TIMER_ID: usize = 2;
    const IDLE_CHECK_MS: u32 = 15_000;
    const OCR_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
    const HD_IDLE_TIMEOUT: Duration = Duration::from_secs(180);
    const WM_USER_TRIGGER_SNIP: u32 = WM_USER + 2;
    const WM_USER_REBIND_HOTKEY: u32 = WM_USER + 3;
    const WM_USER_RELOAD_ENGINE: u32 = WM_USER + 4;
    const WM_USER_CAPTURE_DONE: u32 = WM_USER + 5;

    struct CliOverrides {
        models_dir: PathBuf,
        hotkey_letter: Option<char>,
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

    struct FinishedCapture {
        result: Result<Option<CaptureOutcome>, String>,
        settings: AppSettings,
        indicator: LoadingIndicator,
        capture_ms: f32,
        width: i32,
        height: i32,
        zoom: f32,
    }

    struct DaemonContext {
        shared: SharedEngine,
        hd_engine: SharedHdEngine,
        models_dir: PathBuf,
        threads: Option<usize>,
        settings: AppSettings,
        config_path: PathBuf,
        editor: EditorHandle,
        manager: ManagerHandle,
        tray: Option<TrayIcon>,
        last_finish: Instant,
        busy: bool,
        menu_open: bool,
        pending_capture: Option<(ScreenCapture, f32)>,
    }

    pub fn report_fatal_error(msg: &str) {
        eprintln!("error: {msg}");
        let title = to_wide("OCR");
        let body = to_wide(msg);
        unsafe {
            MessageBoxW(null_mut(), body.as_ptr(), title.as_ptr(), MB_OK | MB_ICONERROR);
        }
    }

    pub fn run() -> Result<(), String> {
        unsafe {
            AttachConsole(ATTACH_PARENT_PROCESS);
            SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }

        let _instance_guard = SingleInstanceGuard::acquire()?;

        let Some(cli) = parse_args()? else {
            print_usage();
            return Ok(());
        };

        let config_path = AppSettings::default_config_path();
        let mut settings = AppSettings::load_or_default(&config_path);
        if let Some(f) = cli.format {
            settings.format = f;
        }
        if let Some(choice) = cli.lang_choice {
            settings.apply_choice(choice);
        }
        if let Some(ch) = cli.hotkey_letter {
            settings.hotkey_mods = HOTKEY_MOD_WIN | HOTKEY_MOD_SHIFT;
            settings.hotkey_vk = u32::from(ch as u8);
        }

        let paths = settings.resolve_model_paths(&cli.models_dir);
        let core_installed = paths.validate().is_ok();
        let _ = build_ocr_config(&settings, cli.threads)?;

        let daemon_hwnd = create_daemon_window()?;
        let mut hotkey_conflict: Option<String> = None;
        if settings.has_hotkey() {
            let registered = unsafe {
                RegisterHotKey(
                    daemon_hwnd,
                    HOTKEY_ID,
                    settings.hotkey_mods | MOD_NOREPEAT,
                    settings.hotkey_vk,
                )
            };
            if registered == 0 {
                hotkey_conflict = Some(settings.hotkey_display());
                settings.hotkey_mods = 0;
                settings.hotkey_vk = 0;
            }
        }

        let hotkey_label = settings.hotkey_display();
        let tray = TrayIcon::register(daemon_hwnd, &hotkey_label).ok();

        let hd_engine: SharedHdEngine = Arc::new(Mutex::new(None));
        let hd_for_reload = Arc::clone(&hd_engine);
        let daemon_hwnd_isize = daemon_hwnd as isize;
        let manager = ManagerHandle::new(
            cli.models_dir.clone(),
            settings.hotkey_mods,
            settings.hotkey_vk,
            Arc::new(move |mods, vk| {
                let ok = unsafe {
                    SendMessageW(
                        daemon_hwnd_isize as HWND,
                        WM_USER_REBIND_HOTKEY,
                        mods as usize,
                        vk as isize,
                    )
                };
                if ok != 0 {
                    Ok(())
                } else {
                    Err("Shortcut already in use by another app".to_string())
                }
            }),
            Arc::new(move || {
                // Stop any running `llama-server.exe` synchronously so pack removal never hits file locks.
                if let Ok(mut guard) = hd_for_reload.lock() {
                    if let Some(mut eng) = guard.take() {
                        eng.shutdown();
                    }
                }
                unsafe {
                    PostMessageW(daemon_hwnd_isize as HWND, WM_USER_RELOAD_ENGINE, 0, 0);
                }
                Ok(())
            }),
        );

        // Keep idle startup RAM minimal (~10 MB): models stay unloaded until the first grab
        // (pre-warmed in parallel while the user drags the selection overlay) and unload after 60s idle.
        let initial_state = if core_installed {
            EngineState::Idle
        } else {
            EngineState::NotInstalled
        };
        let shared: SharedEngine = Arc::new((Mutex::new(initial_state), Condvar::new()));

        let open_setup_on_boot =
            !has_core_onnx_models(&cli.models_dir) && settings.resolve_vl_paths(&cli.models_dir).is_none();

        let mut ctx = Box::new(DaemonContext {
            shared,
            hd_engine: Arc::clone(&hd_engine),
            models_dir: cli.models_dir,
            threads: cli.threads,
            settings,
            config_path,
            editor: EditorHandle::new(),
            manager,
            tray,
            last_finish: Instant::now() - Duration::from_secs(1),
            busy: false,
            menu_open: false,
            pending_capture: None,
        });
        let ctx_ptr: *mut DaemonContext = &mut *ctx;
        unsafe {
            SetWindowLongPtrW(daemon_hwnd, GWLP_USERDATA, ctx_ptr as isize);
            SetTimer(daemon_hwnd, IDLE_TIMER_ID, IDLE_CHECK_MS, None);
        }

        if ctx.settings.has_hotkey() {
            eprintln!("OCR ready in tray! Press {hotkey_label} to grab text.");
        } else {
            eprintln!("OCR ready in tray! Set a global shortcut in Settings or double-click the tray icon.");
        }
        if let Some(conflict) = hotkey_conflict {
            let mgr = ctx.manager.clone();
            toast::show_toast(
                "OCR - Shortcut Unavailable".to_string(),
                format!("`{conflict}` is in use by another app. Click to choose a new shortcut in Settings."),
                move || mgr.open_or_focus(),
            );
        }
        if open_setup_on_boot {
            ctx.manager.open_or_focus();
        }

        let mut msg: MSG = unsafe { std::mem::zeroed() };
        while unsafe { GetMessageW(&mut msg, null_mut(), 0, 0) } > 0 {
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        if let Ok(mut guard) = hd_engine.lock() {
            if let Some(mut eng) = guard.take() {
                eng.shutdown();
            }
        }
        unsafe {
            KillTimer(daemon_hwnd, IDLE_TIMER_ID);
            UnregisterHotKey(daemon_hwnd, HOTKEY_ID);
            SetWindowLongPtrW(daemon_hwnd, GWLP_USERDATA, 0);
            DestroyWindow(daemon_hwnd);
        }
        Ok(())
    }

    fn create_daemon_window() -> Result<HWND, String> {
        let class_name = to_wide("OcrDaemonHostClass");
        unsafe {
            let hinstance = GetModuleHandleW(null());
            let wc = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                style: 0,
                lpfnWndProc: Some(daemon_wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinstance,
                hIcon: null_mut(),
                hCursor: null_mut(),
                hbrBackground: null_mut(),
                lpszMenuName: null(),
                lpszClassName: class_name.as_ptr(),
                hIconSm: null_mut(),
            };
            RegisterClassExW(&wc);

            let title = to_wide("OCR Host");
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                title.as_ptr(),
                0,
                0,
                0,
                0,
                0,
                null_mut(),
                null_mut(),
                hinstance,
                null(),
            );
            if hwnd.is_null() {
                return Err("CreateWindowExW failed for daemon host".to_string());
            }
            Ok(hwnd)
        }
    }

    unsafe extern "system" fn daemon_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        let ptr = unsafe {
            windows_sys::Win32::UI::WindowsAndMessaging::GetWindowLongPtrW(hwnd, GWLP_USERDATA)
                as *mut DaemonContext
        };
        if ptr.is_null() {
            return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
        }
        let ctx = unsafe { &mut *ptr };

        match msg {
            WM_HOTKEY => {
                if wparam == HOTKEY_ID as usize
                    && !ctx.busy
                    && ctx.last_finish.elapsed() >= Duration::from_millis(180)
                {
                    if ctx.menu_open {
                        // Snapshot while the tray menu is still visible, then exit Win32's
                        // modal TrackPopupMenu loop before opening the overlay so mouse input
                        // never deadlocks inside the menu hook.
                        let t_cap = Instant::now();
                        if let Ok(cap) = ScreenCapture::capture_virtual_screen() {
                            let cap_ms = t_cap.elapsed().as_secs_f32() * 1000.0;
                            ctx.pending_capture = Some((cap, cap_ms));
                        }
                        unsafe {
                            EndMenu();
                            PostMessageW(hwnd, WM_USER_TRIGGER_SNIP, 0, 0);
                        }
                        return 0;
                    }
                    trigger_snip(hwnd, ctx);
                }
                0
            }
            WM_USER_TRIGGER_SNIP => {
                if !ctx.busy && !ctx.menu_open {
                    trigger_snip(hwnd, ctx);
                }
                0
            }
            WM_USER_CAPTURE_DONE => {
                if lparam != 0 {
                    let done = unsafe { Box::from_raw(lparam as *mut FinishedCapture) };
                    ctx.busy = false;
                    ctx.last_finish = Instant::now();
                    match done.result {
                        Ok(Some(outcome)) => {
                            if let Err(err) = deliver_outcome(
                                outcome,
                                done.indicator,
                                &ctx.editor,
                                &done.settings,
                                done.capture_ms,
                                done.width,
                                done.height,
                                done.zoom,
                            ) {
                                eprintln!("[ocr] error: {err}");
                                toast::show_toast("OCR - Error".to_string(), err, || {});
                            }
                        }
                        Ok(None) => {
                            done.indicator.finish_empty();
                            let mgr = ctx.manager.clone();
                            toast::show_toast(
                                "OCR - Models Needed".to_string(),
                                "No core OCR models installed. Click to open Settings and download."
                                    .to_string(),
                                move || mgr.open_or_focus(),
                            );
                        }
                        Err(err) => {
                            done.indicator.finish_error();
                            eprintln!("[ocr] error: {err}");
                            toast::show_toast("OCR - Error".to_string(), err, || {});
                        }
                    }
                    ocr_core::trim_process_memory();
                }
                0
            }
            WM_TIMER => {
                if wparam == IDLE_TIMER_ID {
                    let mut freed_any = false;
                    if let Ok(mut guard) = ctx.hd_engine.try_lock() {
                        if let Some(eng) = guard.as_mut() {
                            let was_running = eng.is_running();
                            eng.shutdown_if_idle(HD_IDLE_TIMEOUT);
                            if was_running && !eng.is_running() {
                                freed_any = true;
                            }
                        }
                    }
                    if !ctx.busy && ctx.last_finish.elapsed() >= OCR_IDLE_TIMEOUT {
                        let (lock, cvar) = &*ctx.shared;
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
                }
                0
            }
            WM_USER_REBIND_HOTKEY => {
                let new_mods = wparam as u32;
                let new_vk = lparam as u32;
                unsafe {
                    UnregisterHotKey(hwnd, HOTKEY_ID);
                }
                if new_mods == 0 && new_vk == 0 {
                    ctx.settings.hotkey_mods = 0;
                    ctx.settings.hotkey_vk = 0;
                    let _ = ctx.settings.save(&ctx.config_path);
                    if let Some(tray) = &ctx.tray {
                        tray.update_tooltip(&ctx.settings.hotkey_display());
                    }
                    return 1;
                }
                let ok =
                    unsafe { RegisterHotKey(hwnd, HOTKEY_ID, new_mods | MOD_NOREPEAT, new_vk) };
                if ok != 0 {
                    ctx.settings.hotkey_mods = new_mods;
                    ctx.settings.hotkey_vk = new_vk;
                    let _ = ctx.settings.save(&ctx.config_path);
                    if let Some(tray) = &ctx.tray {
                        tray.update_tooltip(&ctx.settings.hotkey_display());
                    }
                    1
                } else {
                    if ctx.settings.has_hotkey() {
                        unsafe {
                            RegisterHotKey(
                                hwnd,
                                HOTKEY_ID,
                                ctx.settings.hotkey_mods | MOD_NOREPEAT,
                                ctx.settings.hotkey_vk,
                            );
                        }
                    }
                    0
                }
            }
            WM_USER_RELOAD_ENGINE => {
                let disk = AppSettings::load_or_default(&ctx.config_path);
                ctx.settings.hd_mode = disk.hd_mode;
                ctx.settings.hd_model = disk.hd_model;
                ctx.settings.vl_pack_id = disk.vl_pack_id;
                ctx.settings.custom_vl_model = disk.custom_vl_model;
                ctx.settings.custom_det = disk.custom_det.clone();
                ctx.settings.custom_rec = disk.custom_rec.clone();
                ctx.settings.det_variant = disk.det_variant;
                ctx.settings.rec_variant = disk.rec_variant;
                ctx.settings.use_cyrillic_model = disk.use_cyrillic_model;
                ctx.settings.cyrillic_variant = disk.cyrillic_variant;
                ctx.settings.use_doc_ori = disk.use_doc_ori;
                ctx.settings.use_line_ori = disk.use_line_ori;
                ctx.settings.use_pp_structure_table = disk.use_pp_structure_table;
                // Drop any currently loaded engine cleanly without eagerly reloading until next grab.
                let paths = ctx.settings.resolve_model_paths(&ctx.models_dir);
                let next_state = if paths.validate().is_ok() {
                    EngineState::Idle
                } else {
                    EngineState::NotInstalled
                };
                let (lock, cvar) = &*ctx.shared;
                if let Ok(mut guard) = lock.lock() {
                    *guard = next_state;
                    cvar.notify_all();
                }
                ocr_core::trim_process_memory();
                0
            }
            WM_TRAY_CALLBACK => {
                let event = (lparam as u32) & 0xFFFF;
                if event == WM_RBUTTONUP {
                    if let Some(tray) = &ctx.tray {
                        ctx.menu_open = true;
                        tray.show_context_menu(&ctx.settings.hotkey_display());
                        ctx.menu_open = false;
                    }
                } else if event == WM_LBUTTONDBLCLK {
                    unsafe {
                        PostMessageW(hwnd, WM_USER_TRIGGER_SNIP, 0, 0);
                    }
                }
                0
            }
            WM_COMMAND => {
                let cmd = wparam & 0xFFFF;
                match cmd {
                    CMD_GRAB => unsafe {
                        PostMessageW(hwnd, WM_USER_TRIGGER_SNIP, 0, 0);
                    },
                    CMD_EDIT => ctx.editor.open_or_focus(),
                    CMD_MANAGER => ctx.manager.open_or_focus(),
                    CMD_STARTUP => {
                        let currently = is_run_at_startup();
                        if let Err(err) = set_run_at_startup(!currently) {
                            eprintln!("[ocr] startup toggle failed: {err}");
                        }
                    }
                    CMD_EXIT => unsafe {
                        ctx.tray = None;
                        PostQuitMessage(0);
                    },
                    _ => {}
                }
                0
            }
            WM_DESTROY => unsafe {
                if let Ok(mut guard) = ctx.hd_engine.lock() {
                    if let Some(mut eng) = guard.take() {
                        eng.shutdown();
                    }
                }
                ctx.tray = None;
                PostQuitMessage(0);
                0
            },
            _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
        }
    }

    fn trigger_snip(daemon_hwnd: HWND, ctx: &mut DaemonContext) {
        ctx.busy = true;
        let pre_captured = ctx.pending_capture.take();
        match start_snip(
            daemon_hwnd,
            &ctx.shared,
            &ctx.hd_engine,
            &ctx.models_dir,
            ctx.threads,
            &mut ctx.settings,
            &ctx.config_path,
            &ctx.manager,
            pre_captured,
        ) {
            Ok(true) => {
                // Worker thread owns `ctx.busy` until `WM_USER_CAPTURE_DONE`.
            }
            Ok(false) => {
                ctx.last_finish = Instant::now();
                ctx.busy = false;
            }
            Err(err) => {
                eprintln!("[ocr] error: {err}");
                toast::show_toast("OCR - Error".to_string(), err, || {});
                ctx.last_finish = Instant::now();
                ctx.busy = false;
            }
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
                            "[ocr] PP-OCRv6 loaded ({load_ms:.1} ms) | gpu={} | cyrillic={} | table={} | doc_ori={} | line_ori={}",
                            engine.gpu_backend(),
                            engine.has_cyrillic_model(),
                            engine.has_table_model(),
                            engine.has_doc_ori(),
                            engine.has_textline_ori()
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

    /// Pre-warm ONNX models on a background thread while the user draws the selection box.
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

    /// Capture virtual screen and show overlay; spawns an off-thread OCR worker and returns
    /// `Ok(true)` if inference is running asynchronously (so `daemon_wnd_proc` never blocks).
    #[allow(clippy::too_many_arguments)]
    fn start_snip(
        daemon_hwnd: HWND,
        shared: &SharedEngine,
        hd_engine: &SharedHdEngine,
        models_dir: &Path,
        threads: Option<usize>,
        settings: &mut AppSettings,
        config_path: &Path,
        manager: &ManagerHandle,
        pre_captured: Option<(ScreenCapture, f32)>,
    ) -> Result<bool, String> {
        let (capture, capture_ms) = match pre_captured {
            Some(pair) => pair,
            None => {
                let t_cap = Instant::now();
                let cap = ScreenCapture::capture_virtual_screen()?;
                (cap, t_cap.elapsed().as_secs_f32() * 1000.0)
            }
        };

        let disk_settings = AppSettings::load_or_default(config_path);
        settings.parsing_enabled = disk_settings.parsing_enabled;
        settings.markdown_tables = disk_settings.markdown_tables;
        if matches!(settings.format, FormatMode::Table | FormatMode::Markdown) {
            settings.format = if settings.markdown_tables {
                FormatMode::Markdown
            } else {
                FormatMode::Table
            };
        }
        settings.toast_preview = disk_settings.toast_preview;
        settings.open_editor_after_grab = disk_settings.open_editor_after_grab;
        settings.dark_mode_fix = disk_settings.dark_mode_fix;
        settings.upscale_small = disk_settings.upscale_small;
        settings.hd_mode = disk_settings.hd_mode;
        settings.hd_model = disk_settings.hd_model;
        settings.vl_pack_id = disk_settings.vl_pack_id;
        settings.custom_vl_model = disk_settings.custom_vl_model;
        settings.custom_det = disk_settings.custom_det.clone();
        settings.custom_rec = disk_settings.custom_rec.clone();
        settings.accent_color = disk_settings.accent_color;
        settings.selection_color = disk_settings.selection_color;

        let resolved_hd = settings.resolve_vl_paths(models_dir);
        let hd_available = resolved_hd.is_some();
        if let Some(ref hp) = resolved_hd {
            settings.hd_model = hp.model_id;
            settings.vl_pack_id = hp.custom_name.is_none().then(|| hp.key_id.clone());
            settings.custom_vl_model = hp.custom_name.clone();
        }
        if !(settings.hd_mode && hd_available) {
            maybe_prewarm_engine(shared, models_dir, threads, settings);
        }
        let overlay_res = overlay::select_region(&capture, settings.clone(), hd_available)?;
        if overlay_res.settings_changed {
            *settings = overlay_res.settings;
            if let Err(err) = settings.save(config_path) {
                eprintln!("[ocr] warning: {err}");
            }
        }

        if overlay_res.open_manager_requested {
            manager.open_or_focus();
            return Ok(false);
        }

        let Some(rect) = overlay_res.selection else {
            return Ok(false);
        };
        let Some(crop_rgb) = capture.crop_to_rgb(rect) else {
            return Ok(false);
        };

        let indicator = LoadingIndicator::start();
        let shared_w = Arc::clone(shared);
        let hd_w = Arc::clone(hd_engine);
        let models_w = models_dir.to_path_buf();
        let settings_w = settings.clone();
        let zoom = overlay_res.zoom;
        let width = rect.width;
        let height = rect.height;
        let hwnd_isize = daemon_hwnd as isize;

        thread::Builder::new()
            .name("ocr-worker".to_string())
            .spawn(move || {
                let result = execute_ocr_job(
                    &shared_w,
                    &hd_w,
                    &models_w,
                    resolved_hd,
                    threads,
                    &crop_rgb,
                    zoom,
                    &settings_w,
                );
                let payload = Box::into_raw(Box::new(FinishedCapture {
                    result,
                    settings: settings_w,
                    indicator,
                    capture_ms,
                    width,
                    height,
                    zoom,
                }));
                let posted = unsafe {
                    PostMessageW(
                        hwnd_isize as HWND,
                        WM_USER_CAPTURE_DONE,
                        0,
                        payload as isize,
                    )
                };
                if posted == 0 {
                    // Daemon window already closed; reclaim boxed payload cleanly.
                    unsafe {
                        drop(Box::from_raw(payload));
                    }
                }
            })
            .map_err(|e| format!("failed to spawn ocr-worker: {e}"))?;

        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_ocr_job(
        shared: &SharedEngine,
        hd_engine: &SharedHdEngine,
        models_dir: &Path,
        resolved_hd: Option<ocr_core::HdModelPaths>,
        threads: Option<usize>,
        crop_rgb: &image::RgbImage,
        zoom: f32,
        settings: &AppSettings,
    ) -> Result<Option<CaptureOutcome>, String> {
        if let Some(hd_paths) = resolved_hd.filter(|_| settings.hd_mode) {
            // In VL mode, a fast QR/barcode check avoids a multi-second VLM round-trip.
            if let Some(outcome) = try_barcode_capture(crop_rgb, settings) {
                return Ok(Some(outcome));
            }
            match run_hd_capture(hd_engine, &hd_paths, threads, crop_rgb, settings) {
                Ok(outcome) => return Ok(Some(outcome)),
                Err(err) => {
                    eprintln!("[ocr] HD error ({err}); falling back to PP-OCRv6");
                    if let Ok(mut guard) = hd_engine.lock() {
                        if let Some(mut eng) = guard.take() {
                            eng.shutdown();
                        }
                    }
                }
            }
        }

        // If user toggled VL mode off inside the overlay or engine unloaded while idle, load now.
        maybe_prewarm_engine(shared, models_dir, threads, settings);

        let (lock, cvar) = &**shared;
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

    #[allow(clippy::too_many_arguments)]
    fn deliver_outcome(
        outcome: CaptureOutcome,
        indicator: LoadingIndicator,
        editor: &EditorHandle,
        settings: &AppSettings,
        capture_ms: f32,
        width: i32,
        height: i32,
        zoom: f32,
    ) -> Result<(), String> {
        if outcome.text.is_empty() {
            indicator.finish_empty();
            eprintln!(
                "[ocr] no text detected in {width}x{height} region (capture={capture_ms:.1}ms, total={:.1}ms).",
                outcome.total_ms
            );
            return Ok(());
        }

        if let Err(err) = set_clipboard_text_and_html(&outcome.text, outcome.html_table.as_deref())
        {
            indicator.finish_error();
            return Err(err);
        }
        indicator.finish_copied();
        editor.push_grab(&outcome.text, settings.open_editor_after_grab);

        if settings.toast_preview && !settings.open_editor_after_grab {
            let editor_clone = editor.clone();
            toast::show_toast(outcome.toast_title, outcome.text.clone(), move || {
                editor_clone.open_or_focus();
            });
        }

        if outcome.used_hd {
            eprintln!(
                "\n--- copied HD (format={}, cap={capture_ms:.1}ms, hd={:.1}ms) ---\n{}",
                settings.format.label(),
                outcome.total_ms,
                outcome.text
            );
        } else {
            eprintln!(
                "\n--- copied (parse={} -> {:?}, {}, zoom={zoom:.1}x, {:.1}% conf, cap={capture_ms:.1}ms, det={:.1}ms, rec={:.1}ms, parse={:.2}ms, fixes={}) ---\n{}",
                settings.parsing_enabled,
                outcome.mode,
                settings.active_language_label(),
                outcome.mean_confidence * 100.0,
                outcome.detect_ms,
                outcome.recognize_ms,
                outcome.parse_ms,
                outcome.fixes_applied,
                outcome.text
            );
        }

        Ok(())
    }

    fn parse_args() -> Result<Option<CliOverrides>, String> {
        let mut raw = env::args().skip(1);
        let mut models_dir: Option<PathBuf> = None;
        let mut hotkey_letter: Option<char> = None;
        let mut format: Option<FormatMode> = None;
        let mut lang_choice: Option<LangChoice> = None;
        let mut threads: Option<usize> = None;

        while let Some(arg) = raw.next() {
            match arg.as_str() {
                "-h" | "--help" => return Ok(None),
                "--models" => {
                    let val = raw
                        .next()
                        .ok_or_else(|| "--models requires a directory path".to_string())?;
                    models_dir = Some(PathBuf::from(val));
                }
                "--key" => {
                    let val = raw
                        .next()
                        .ok_or_else(|| "--key requires a single A-Z letter".to_string())?;
                    let mut chars = val.chars();
                    match (chars.next(), chars.next()) {
                        (Some(c), None) if c.is_ascii_alphabetic() => {
                            hotkey_letter = Some(c.to_ascii_uppercase());
                        }
                        _ => return Err(format!("invalid --key `{val}` (expected single letter A-Z)")),
                    }
                }
                "--mode" => {
                    let val = raw
                        .next()
                        .ok_or_else(|| {
                            "--mode requires auto|single-line|url|table|markdown|code|raw"
                                .to_string()
                        })?;
                    format = Some(
                        FormatMode::from_key(&val)
                            .ok_or_else(|| format!("invalid --mode `{val}`"))?,
                    );
                }
                "--lang" => {
                    let val = raw
                        .next()
                        .ok_or_else(|| {
                            "--lang requires latin-cyrillic|latin|cyrillic|cjk|<lang>".to_string()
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

        Ok(Some(CliOverrides {
            models_dir: models_dir.unwrap_or_else(resolve_default_models_dir),
            hotkey_letter,
            format,
            lang_choice,
            threads,
        }))
    }

    fn parse_lang_choice(s: &str) -> Result<LangChoice, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "latin-cyrillic" | "latin/cyrillic" => {
                Ok(LangChoice::Mode(LanguageMode::LatinCyrillic))
            }
            "latin" => Ok(LangChoice::Mode(LanguageMode::LatinCjk)),
            "cyrillic" => Ok(LangChoice::Mode(LanguageMode::Cyrillic)),
            "cjk" => Ok(LangChoice::Mode(LanguageMode::Cjk)),
            other => ExplicitLang::from_key(other)
                .map(LangChoice::Explicit)
                .ok_or_else(|| {
                    format!("invalid --lang `{s}` (expected latin-cyrillic|latin|cyrillic|cjk or language like sv/uk)")
                }),
        }
    }

    fn print_usage() {
        let msg = "Usage: ocr-win [options]\n\n\
             Resident Windows OCR daemon (tray icon + customizable global shortcut).\n\n\
             Options:\n\
             \x20 --models <dir>   Model bundle dir (default: auto-detect ./models)\n\
             \x20 --key <A-Z>      Shortcut override for Win + Shift + <key>\n\
             \x20 --mode <mode>    auto | single-line | url | table | markdown | code | raw\n\
             \x20 --lang <lang>    latin-cyrillic | latin | cyrillic | cjk | sv | uk | ...\n\
             \x20 --threads <N>    ONNX Runtime CPU intra-op threads (default: 1..=4)";
        eprintln!("{msg}");
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }
}