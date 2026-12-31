//! Fullscreen GTK4 + Cairo selection overlay with dimmed frozen desktop backdrop, bright cutout,
//! dashed selection frame, cursor-anchored scroll-wheel zoom (`1.0x–4.0x`), searchable language
//! popover, and mode toolbar (`1-Line`, `URL`, `Code`, `Table`, `VL`, `Settings`, `Close`).

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Mutex;
use std::time::Instant;

use gtk4::cairo;
use gtk4::gdk;
use gtk4::glib;
use gtk4::prelude::*;
use ocr_app::settings::{AppSettings, FormatMode};

use crate::capture::{CropRect, ScreenCapture, ZoomViewport};

const MIN_SELECTION_PX: i32 = 6;

static SAVED_BAR_POS: Mutex<Option<(i32, i32)>> = Mutex::new(None);

#[derive(Debug, Clone)]
pub struct OverlayResult {
    pub selection: Option<CropRect>,
    pub zoom: f32,
    pub settings: AppSettings,
    pub settings_changed: bool,
    pub open_manager_requested: bool,
}

struct OverlayState {
    vp: ZoomViewport,
    settings: AppSettings,
    vl_label: String,
    vl_available: bool,
    settings_changed: bool,
    dragging: bool,
    bar_dragging: bool,
    last_grip_click: Option<Instant>,
    grip_hovered: bool,
    start_cx: f32,
    start_cy: f32,
    curr_cx: f32,
    curr_cy: f32,
    hover_wx: f64,
    hover_wy: f64,
    completed: bool,
}

impl OverlayState {
    fn current_crop(&self) -> Option<CropRect> {
        if !self.dragging {
            return None;
        }
        let x0 = (self.start_cx.min(self.curr_cx).floor() as i32).clamp(0, self.vp.cap_w as i32);
        let y0 = (self.start_cy.min(self.curr_cy).floor() as i32).clamp(0, self.vp.cap_h as i32);
        let x1 = (self.start_cx.max(self.curr_cx).ceil() as i32).clamp(0, self.vp.cap_w as i32);
        let y1 = (self.start_cy.max(self.curr_cy).ceil() as i32).clamp(0, self.vp.cap_h as i32);
        let w = x1 - x0;
        let h = y1 - y0;
        (w >= 2 && h >= 2).then_some(CropRect {
            x: x0,
            y: y0,
            width: w,
            height: h,
        })
    }
}

/// Present the fullscreen selection overlay and invoke `on_done` once the user selects a region
/// or cancels (`Esc` / right-click / Close / Settings).
pub fn open_overlay<F>(
    app: &gtk4::Application,
    capture: Rc<ScreenCapture>,
    initial_settings: AppSettings,
    vl_available: bool,
    resolved_vl_label: Option<String>,
    on_done: F,
) where
    F: FnOnce(OverlayResult) + 'static,
{
    let on_done_cell: Rc<RefCell<Option<F>>> = Rc::new(RefCell::new(Some(on_done)));

    let win = gtk4::Window::builder()
        .application(app)
        .title("OCR")
        .decorated(false)
        .build();
    win.add_css_class("ocr-overlay-win");

    let is_dark = crate::theme::resolve_is_dark(crate::theme::load_theme_mode());
    let vl_label = resolved_vl_label.unwrap_or_else(|| initial_settings.active_vl_label());
    let state = Rc::new(RefCell::new(OverlayState {
        vp: ZoomViewport::new(capture.width, capture.height),
        settings: initial_settings,
        vl_label,
        vl_available,
        settings_changed: false,
        dragging: false,
        bar_dragging: false,
        last_grip_click: None,
        grip_hovered: false,
        start_cx: 0.0,
        start_cy: 0.0,
        curr_cx: 0.0,
        curr_cy: 0.0,
        hover_wx: 0.0,
        hover_wy: 0.0,
        completed: false,
    }));

    // The screenshot lives in a slot that `finish` empties, whoever still holds a widget.
    let frozen: Rc<RefCell<Option<cairo::ImageSurface>>> = Rc::default();

    let finish = {
        // Weak: the window's own callbacks hold `finish`, a strong ref would never be freed.
        let win_f = win.downgrade();
        let frozen_f = Rc::clone(&frozen);
        let state_f = Rc::clone(&state);
        let cb_f = Rc::clone(&on_done_cell);
        Rc::new(
            move |selection: Option<CropRect>, open_manager_requested: bool| {
                let mut st = state_f.borrow_mut();
                if st.completed {
                    return;
                }
                st.completed = true;
                let res = OverlayResult {
                    selection,
                    zoom: st.vp.zoom,
                    settings: st.settings.clone(),
                    settings_changed: st.settings_changed,
                    open_manager_requested,
                };
                drop(st);
                if let Some(window) = win_f.upgrade() {
                    window.close();
                }
                frozen_f.borrow_mut().take();
                if let Some(cb) = cb_f.borrow_mut().take() {
                    cb(res);
                }
            },
        )
    };

    // Build full-brightness Cairo surface from the already-BGRA capture buffer.
    let stride = capture.width * 4;
    *frozen.borrow_mut() = cairo::ImageSurface::create_for_data(
        capture.bgra.clone(),
        cairo::Format::ARgb32,
        capture.width,
        capture.height,
        stride,
    )
    .ok();
    let bright_surf = Rc::clone(&frozen);

    let area = gtk4::DrawingArea::new();
    area.set_hexpand(true);
    area.set_vexpand(true);
    area.set_cursor_from_name(Some("crosshair"));

    let state_draw = Rc::clone(&state);
    area.set_draw_func(move |_da, cr, w, h| {
        let fw = f64::from(w.max(1));
        let fh = f64::from(h.max(1));
        let st = state_draw.borrow();
        let vis_w = f64::from(st.vp.cap_w / st.vp.zoom);
        let vis_h = f64::from(st.vp.cap_h / st.vp.zoom);
        let sx = fw / vis_w.max(1.0);
        let sy = fh / vis_h.max(1.0);

        if let Some(ref bright) = *bright_surf.borrow() {
            let _ = cr.save();
            cr.scale(sx, sy);
            cr.translate(-f64::from(st.vp.view_x), -f64::from(st.vp.view_y));
            let _ = cr.set_source_surface(bright, 0.0, 0.0);
            let _ = cr.paint();
            let _ = cr.restore();
        }

        let (sr, sg, sb) = bgr_to_rgb_f64(st.settings.selection_color);

        if let Some(sel) = st.current_crop() {
            let (x0, y0) = st
                .vp
                .capture_to_widget(sel.x as f32, sel.y as f32, fw, fh);
            let (x1, y1) = st.vp.capture_to_widget(
                (sel.x + sel.width) as f32,
                (sel.y + sel.height) as f32,
                fw,
                fh,
            );
            let rx = x0.min(x1);
            let ry = y0.min(y1);
            let rw = (x1 - x0).abs().max(1.0);
            let rh = (y1 - y0).abs().max(1.0);

            cr.set_dash(&[], 0.0);
            cr.set_line_width(1.0);
            cr.set_source_rgb(sr, sg, sb);
            cr.rectangle(
                rx.floor() - 0.5,
                ry.floor() - 0.5,
                rw.round() + 1.0,
                rh.round() + 1.0,
            );
            let _ = cr.stroke();

            let label = if st.vp.is_zoomed() {
                format!("{} × {} · {:.1}x", sel.width, sel.height, st.vp.zoom)
            } else {
                format!("{} × {}", sel.width, sel.height)
            };
            cr.select_font_face("Sans", cairo::FontSlant::Normal, cairo::FontWeight::Normal);
            cr.set_font_size(12.0);
            let pill_w = ((label.len() as f64) * 7.2 + 16.0).clamp(68.0, 170.0);
            let pill_h = 22.0;
            let px = rx.clamp(8.0, (fw - pill_w - 8.0).max(8.0));
            let py = if ry + rh + pill_h + 6.0 < fh - 8.0 {
                ry + rh + 6.0
            } else {
                (ry - pill_h - 6.0).max(8.0)
            };
            if is_dark {
                cr.set_source_rgba(0.09, 0.09, 0.11, 0.92);
            } else {
                cr.set_source_rgba(0.96, 0.96, 0.97, 0.95);
            }
            cr.rectangle(px, py, pill_w, pill_h);
            let _ = cr.fill();
            if is_dark {
                cr.set_source_rgb(0.96, 0.96, 0.96);
            } else {
                cr.set_source_rgb(0.14, 0.15, 0.16);
            }
            cr.move_to(px + 8.0, py + 15.0);
            let _ = cr.show_text(&label);
        } else if !st.dragging {
            // Thin 1px solid screen-edge capture border when idle; hides while selecting an area.
            cr.set_dash(&[], 0.0);
            cr.set_line_width(1.0);
            cr.set_source_rgb(sr, sg, sb);
            cr.rectangle(0.5, 0.5, (fw - 1.0).max(1.0), (fh - 1.0).max(1.0));
            let _ = cr.stroke();
        }
    });

    // Pointer motion + drag selection + right-click cancel + scroll zoom.
    let motion = gtk4::EventControllerMotion::new();
    let st_m = Rc::clone(&state);
    motion.connect_motion(move |_, x, y| {
        let mut st = st_m.borrow_mut();
        st.hover_wx = x;
        st.hover_wy = y;
    });
    area.add_controller(motion);

    let drag = gtk4::GestureDrag::new();
    drag.set_button(gdk::BUTTON_PRIMARY);
    let st_db = Rc::clone(&state);
    let area_db = area.clone();
    drag.connect_drag_begin(move |_, sx, sy| {
        let fw = f64::from(area_db.width().max(1));
        let fh = f64::from(area_db.height().max(1));
        let mut st = st_db.borrow_mut();
        if st.bar_dragging {
            return;
        }
        let (cx, cy) = st.vp.widget_to_capture(sx, sy, fw, fh);
        st.dragging = true;
        st.start_cx = cx;
        st.start_cy = cy;
        st.curr_cx = cx;
        st.curr_cy = cy;
        area_db.queue_draw();
    });

    let st_du = Rc::clone(&state);
    let area_du = area.clone();
    drag.connect_drag_update(move |g, ox, oy| {
        let Some((sx, sy)) = g.start_point() else {
            return;
        };
        let fw = f64::from(area_du.width().max(1));
        let fh = f64::from(area_du.height().max(1));
        let mut st = st_du.borrow_mut();
        let (cx, cy) = st.vp.widget_to_capture(sx + ox, sy + oy, fw, fh);
        st.curr_cx = cx;
        st.curr_cy = cy;
        area_du.queue_draw();
    });

    let st_de = Rc::clone(&state);
    let area_de = area.clone();
    let finish_de = Rc::clone(&finish);
    drag.connect_drag_end(move |g, ox, oy| {
        let Some((sx, sy)) = g.start_point() else {
            return;
        };
        let fw = f64::from(area_de.width().max(1));
        let fh = f64::from(area_de.height().max(1));
        let sel = {
            let mut st = st_de.borrow_mut();
            let (cx, cy) = st.vp.widget_to_capture(sx + ox, sy + oy, fw, fh);
            st.curr_cx = cx;
            st.curr_cy = cy;
            let rect = st.current_crop();
            st.dragging = false;
            rect.filter(|r| r.width >= MIN_SELECTION_PX && r.height >= MIN_SELECTION_PX)
        };
        finish_de(sel, false);
    });
    area.add_controller(drag);

    let rclick = gtk4::GestureClick::new();
    rclick.set_button(gdk::BUTTON_SECONDARY);
    let finish_rc = Rc::clone(&finish);
    rclick.connect_pressed(move |_, _, _, _| {
        finish_rc(None, false);
    });
    area.add_controller(rclick);

    // Floating ShareX-style movable toolbar.
    let toolbar = gtk4::Box::new(gtk4::Orientation::Horizontal, 4);
    toolbar.set_valign(gtk4::Align::Start);
    if let Some((sx, sy)) = SAVED_BAR_POS.lock().ok().and_then(|g| *g) {
        toolbar.set_halign(gtk4::Align::Start);
        toolbar.set_margin_start(sx.max(8));
        toolbar.set_margin_top(sy.max(8));
    } else {
        toolbar.set_halign(gtk4::Align::Center);
        toolbar.set_margin_top(14);
    }
    toolbar.add_css_class("ocr-toolbar");

    // 2x3 (6-pip) dotted ShareX drag grip handle.
    let grip = gtk4::DrawingArea::new();
    grip.set_content_width(18);
    grip.set_content_height(30);
    grip.set_cursor_from_name(Some("grab"));
    grip.set_tooltip_text(Some("Drag to move toolbar (double-click to reset)"));
    let st_grip_draw = Rc::clone(&state);
    grip.set_draw_func(move |_, cr, w, h| {
        let st = st_grip_draw.borrow();
        if st.bar_dragging || st.grip_hovered {
            if is_dark {
                cr.set_source_rgb(0.96, 0.96, 0.96);
            } else {
                cr.set_source_rgb(0.14, 0.15, 0.16);
            }
        } else if is_dark {
            cr.set_source_rgb(0.66, 0.64, 0.64);
        } else {
            cr.set_source_rgb(0.48, 0.50, 0.52);
        }
        let cx = f64::from(w) * 0.5;
        let cy = f64::from(h) * 0.5;
        let dot = 2.0;
        let step_y = 5.0;
        let y0 = cy - step_y - dot * 0.5;
        for row in 0..3 {
            let dy = y0 + f64::from(row) * step_y;
            cr.rectangle(cx - 3.5, dy, dot, dot);
            cr.rectangle(cx + 1.5, dy, dot, dot);
        }
        let _ = cr.fill();
    });
    let grip_motion = gtk4::EventControllerMotion::new();
    let st_ge = Rc::clone(&state);
    let grip_ge = grip.clone();
    grip_motion.connect_enter(move |_, _, _| {
        st_ge.borrow_mut().grip_hovered = true;
        grip_ge.queue_draw();
    });
    let st_gl = Rc::clone(&state);
    let grip_gl = grip.clone();
    grip_motion.connect_leave(move |_| {
        st_gl.borrow_mut().grip_hovered = false;
        grip_gl.queue_draw();
    });
    grip.add_controller(grip_motion);

    // Searchable language dropdown with Button + Popover (compatible with GTK 4.0 baseline).
    let lang_btn = gtk4::Button::new();
    let lang_box = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
    let lang_lbl = gtk4::Label::new(Some(state.borrow().settings.active_language_label()));
    lang_lbl.set_width_chars(12);
    lang_lbl.set_xalign(0.0);
    let lang_chev = make_chevron_area(is_dark);
    lang_box.append(&lang_lbl);
    lang_box.append(&lang_chev);
    lang_btn.set_child(Some(&lang_box));
    lang_btn.add_css_class("ocr-lang-btn");

    let lang_pop = gtk4::Popover::new();
    lang_pop.set_has_arrow(false);
    lang_pop.add_css_class("ocr-popover");
    let pop_box = gtk4::Box::new(gtk4::Orientation::Vertical, 6);
    pop_box.set_margin_top(8);
    pop_box.set_margin_bottom(8);
    pop_box.set_margin_start(8);
    pop_box.set_margin_end(8);
    let search_entry = gtk4::SearchEntry::new();
    search_entry.set_placeholder_text(Some("Search language..."));
    let lang_list = gtk4::ListBox::new();
    lang_list.set_selection_mode(gtk4::SelectionMode::None);
    pop_box.append(&search_entry);
    pop_box.append(&lang_list);
    lang_pop.set_child(Some(&pop_box));
    lang_pop.set_parent(&lang_btn);
    {
        let pop_c = lang_pop.clone();
        lang_btn.connect_clicked(move |_| pop_c.popup());
        let pop_u = lang_pop.clone();
        lang_btn.connect_destroy(move |_| pop_u.unparent());
    }

    let populate_langs = {
        let st_p = Rc::clone(&state);
        let list_p = lang_list.clone();
        let lbl_p = lang_lbl.clone();
        let pop_p = lang_pop.clone();
        Rc::new(move |query: &str| {
            while let Some(child) = list_p.first_child() {
                list_p.remove(&child);
            }
            let (choices, active) = {
                let st = st_p.borrow();
                (
                    st.settings.filter_language_choices(query),
                    st.settings.active_choice(),
                )
            };
            for choice in choices {
                let b = gtk4::Button::new();
                let bl = gtk4::Label::new(Some(choice.label()));
                bl.set_halign(gtk4::Align::Start);
                bl.set_xalign(0.0);
                b.set_child(Some(&bl));
                b.set_halign(gtk4::Align::Fill);
                b.add_css_class("ocr-pop-item");
                if choice == active {
                    b.add_css_class("ocr-active");
                }
                let st_c = Rc::clone(&st_p);
                let lbl_c = lbl_p.clone();
                let pop_c = pop_p.clone();
                b.connect_clicked(move |_| {
                    let mut st = st_c.borrow_mut();
                    if st.settings.apply_choice(choice) {
                        st.settings_changed = true;
                    }
                    lbl_c.set_text(st.settings.active_language_label());
                    pop_c.popdown();
                });
                list_p.append(&b);
            }
        })
    };
    populate_langs("");

    let pop_search = Rc::clone(&populate_langs);
    search_entry.connect_search_changed(move |e| {
        pop_search(e.text().as_str());
    });
    let pop_open = Rc::clone(&populate_langs);
    let entry_open = search_entry.clone();
    lang_pop.connect_show(move |_| {
        if !entry_open.text().is_empty() {
            entry_open.set_text("");
        }
        pop_open("");
        entry_open.grab_focus();
    });
    let pop_enter = Rc::clone(&state);
    let lbl_enter = lang_lbl.clone();
    let lpop_enter = lang_pop.clone();
    search_entry.connect_activate(move |e| {
        let first = {
            let st = pop_enter.borrow();
            st.settings
                .filter_language_choices(e.text().as_str())
                .into_iter()
                .next()
        };
        if let Some(choice) = first {
            let mut st = pop_enter.borrow_mut();
            if st.settings.apply_choice(choice) {
                st.settings_changed = true;
            }
            lbl_enter.set_text(st.settings.active_language_label());
            lpop_enter.popdown();
        }
    });

    let eff_accent =
        crate::theme::effective_accent(state.borrow().settings.accent_color, is_dark);
    let active_dark_fg = accent_is_light(eff_accent);
    let btn_1line =
        make_cairo_icon_btn(ToolbarIcon::SingleLine, "Single Line (1)", is_dark, active_dark_fg);
    let btn_url =
        make_cairo_icon_btn(ToolbarIcon::Url, "URL Only (2 / U)", is_dark, active_dark_fg);
    let btn_code =
        make_cairo_icon_btn(ToolbarIcon::Code, "Code Mode (3)", is_dark, active_dark_fg);
    let btn_table =
        make_cairo_icon_btn(ToolbarIcon::Table, "Table Mode (4)", is_dark, active_dark_fg);
    let btn_vl = make_mode_btn("VL", "VL Mode (5 / V)");
    let btn_settings =
        make_cairo_icon_btn(ToolbarIcon::Settings, "Settings (S)", is_dark, active_dark_fg);
    let btn_close =
        make_cairo_icon_btn(ToolbarIcon::Close, "Cancel (Esc)", is_dark, active_dark_fg);
    btn_close.add_css_class("ocr-close-btn");

    let zoom_badge = gtk4::Label::new(None);
    zoom_badge.add_css_class("ocr-badge");
    zoom_badge.set_visible(false);

    let raw_badge = gtk4::Label::new(Some("RAW"));
    raw_badge.add_css_class("ocr-raw-badge");

    toolbar.append(&grip);
    toolbar.append(&make_separator());
    toolbar.append(&lang_btn);
    toolbar.append(&make_separator());
    toolbar.append(&btn_1line);
    toolbar.append(&btn_url);
    toolbar.append(&btn_code);
    toolbar.append(&btn_table);
    toolbar.append(&make_separator());
    toolbar.append(&btn_vl);
    toolbar.append(&make_separator());
    toolbar.append(&btn_settings);
    toolbar.append(&btn_close);
    toolbar.append(&raw_badge);
    toolbar.append(&zoom_badge);

    let sync_toolbar = {
        let st_s = Rc::clone(&state);
        let b1 = btn_1line.clone();
        let b2 = btn_url.clone();
        let b3 = btn_code.clone();
        let b4 = btn_table.clone();
        let b5 = btn_vl.clone();
        let rb = raw_badge.clone();
        let zb = zoom_badge.clone();
        Rc::new(move || {
            let st = st_s.borrow();
            let p = st.settings.parsing_enabled;
            set_active_class(&b1, p && st.settings.format == FormatMode::SingleLine);
            set_active_class(&b2, p && st.settings.format == FormatMode::Url);
            set_active_class(&b3, p && st.settings.format == FormatMode::Code);
            set_active_class(
                &b4,
                p && matches!(st.settings.format, FormatMode::Table | FormatMode::Markdown),
            );
            set_active_class(&b5, st.vl_available && st.settings.hd_mode);
            let vl_tip = if !st.vl_available {
                "VL Mode (Install in Settings)".to_string()
            } else if st.settings.hd_mode {
                format!("VL ({}): ON", st.vl_label)
            } else {
                format!("VL ({})", st.vl_label)
            };
            b5.set_tooltip_text(Some(&vl_tip));
            rb.set_visible(!p);
            if st.vp.is_zoomed() {
                zb.set_text(&format!("{:.1}x", st.vp.zoom));
                zb.set_visible(true);
            } else {
                zb.set_visible(false);
            }
        })
    };
    sync_toolbar();

    let toggle_format = {
        let st_t = Rc::clone(&state);
        let sync_t = Rc::clone(&sync_toolbar);
        Rc::new(move |target: FormatMode| {
            let mut st = st_t.borrow_mut();
            st.settings.parsing_enabled = true;
            let same = st.settings.format == target
                || (target == FormatMode::Table && st.settings.format == FormatMode::Markdown);
            st.settings.format = if same { FormatMode::Auto } else { target };
            st.settings_changed = true;
            drop(st);
            sync_t();
        })
    };

    let tf1 = Rc::clone(&toggle_format);
    btn_1line.connect_clicked(move |_| tf1(FormatMode::SingleLine));
    let tf2 = Rc::clone(&toggle_format);
    btn_url.connect_clicked(move |_| tf2(FormatMode::Url));
    let tf3 = Rc::clone(&toggle_format);
    btn_code.connect_clicked(move |_| tf3(FormatMode::Code));
    let tf4 = Rc::clone(&toggle_format);
    btn_table.connect_clicked(move |_| tf4(FormatMode::Table));

    let toggle_vl = {
        let st_v = Rc::clone(&state);
        let sync_v = Rc::clone(&sync_toolbar);
        let fin_v = Rc::clone(&finish);
        Rc::new(move || {
            let avail = st_v.borrow().vl_available;
            if avail {
                {
                    let mut st = st_v.borrow_mut();
                    st.settings.hd_mode = !st.settings.hd_mode;
                    st.settings_changed = true;
                }
                sync_v();
            } else {
                fin_v(None, true);
            }
        })
    };
    let tv_btn = Rc::clone(&toggle_vl);
    btn_vl.connect_clicked(move |_| tv_btn());

    let fin_set = Rc::clone(&finish);
    btn_settings.connect_clicked(move |_| fin_set(None, true));
    let fin_cls = Rc::clone(&finish);
    btn_close.connect_clicked(move |_| fin_cls(None, false));

    // Scroll-wheel zoom anchored at cursor.
    let scroll = gtk4::EventControllerScroll::new(gtk4::EventControllerScrollFlags::VERTICAL);
    let st_sc = Rc::clone(&state);
    let area_sc = area.clone();
    let sync_sc = Rc::clone(&sync_toolbar);
    scroll.connect_scroll(move |_, _, dy| {
        let fw = f64::from(area_sc.width().max(1));
        let fh = f64::from(area_sc.height().max(1));
        let changed = {
            let mut st = st_sc.borrow_mut();
            let (wx, wy) = (st.hover_wx, st.hover_wy);
            let ok = st.vp.zoom_at(wx, wy, fw, fh, dy);
            if ok && st.dragging {
                let (cx, cy) = st.vp.widget_to_capture(wx, wy, fw, fh);
                st.curr_cx = cx;
                st.curr_cy = cy;
            }
            ok
        };
        if changed {
            sync_sc();
            area_sc.queue_draw();
        }
        glib::Propagation::Stop
    });
    area.add_controller(scroll);

    // Keyboard shortcuts matching `ocr-win`.
    let key_ctrl = gtk4::EventControllerKey::new();
    let st_k = Rc::clone(&state);
    let area_k = area.clone();
    let sync_k = Rc::clone(&sync_toolbar);
    let tf_k = Rc::clone(&toggle_format);
    let tv_k = Rc::clone(&toggle_vl);
    let fin_k = Rc::clone(&finish);
    let lpop_k = lang_pop.clone();
    key_ctrl.connect_key_pressed(move |_, key, _, _| {
        if lpop_k.is_visible() {
            if key == gdk::Key::Escape {
                lpop_k.popdown();
                return glib::Propagation::Stop;
            }
            return glib::Propagation::Proceed;
        }
        match key {
            gdk::Key::Escape => {
                fin_k(None, false);
                glib::Propagation::Stop
            }
            gdk::Key::_0 => {
                let changed = st_k.borrow_mut().vp.reset();
                if changed {
                    sync_k();
                    area_k.queue_draw();
                }
                glib::Propagation::Stop
            }
            gdk::Key::_1 => {
                tf_k(FormatMode::SingleLine);
                glib::Propagation::Stop
            }
            gdk::Key::_2 | gdk::Key::u | gdk::Key::U => {
                tf_k(FormatMode::Url);
                glib::Propagation::Stop
            }
            gdk::Key::_3 => {
                tf_k(FormatMode::Code);
                glib::Propagation::Stop
            }
            gdk::Key::_4 => {
                tf_k(FormatMode::Table);
                glib::Propagation::Stop
            }
            gdk::Key::_5 | gdk::Key::v | gdk::Key::V | gdk::Key::h | gdk::Key::H => {
                tv_k();
                glib::Propagation::Stop
            }
            gdk::Key::p | gdk::Key::P => {
                {
                    let mut st = st_k.borrow_mut();
                    st.settings.parsing_enabled = !st.settings.parsing_enabled;
                    st.settings_changed = true;
                }
                sync_k();
                glib::Propagation::Stop
            }
            gdk::Key::l | gdk::Key::L => {
                lpop_k.popup();
                glib::Propagation::Stop
            }
            gdk::Key::s | gdk::Key::S | gdk::Key::m | gdk::Key::M => {
                fin_k(None, true);
                glib::Propagation::Stop
            }
            _ => glib::Propagation::Proceed,
        }
    });
    win.add_controller(key_ctrl);

    let fin_close = Rc::clone(&finish);
    win.connect_close_request(move |_| {
        fin_close(None, false);
        glib::Propagation::Proceed
    });

    let overlay = gtk4::Overlay::new();
    overlay.set_child(Some(&area));
    overlay.add_overlay(&toolbar);

    // Drag toolbar cleanly with a single GestureDrag on the grip handle:
    // adding `(ox, oy)` to `toolbar`'s live `compute_bounds(&overlay)` position cancels out
    // child-frame shift automatically so the bar never oscillates or snaps back.
    let grip_drag = gtk4::GestureDrag::new();
    grip_drag.set_button(gdk::BUTTON_PRIMARY);

    let st_gdb = Rc::clone(&state);
    let tb_gdb = toolbar.clone();
    let ov_gdb = overlay.clone();
    let grip_gdb = grip.clone();
    let pop_gdb = lang_pop.clone();
    grip_drag.connect_drag_begin(move |gesture, _, _| {
        gesture.set_state(gtk4::EventSequenceState::Claimed);
        pop_gdb.popdown();
        let now = Instant::now();
        let is_double = st_gdb
            .borrow()
            .last_grip_click
            .is_some_and(|prev| now.duration_since(prev).as_millis() <= 350);
        if is_double {
            let mut st = st_gdb.borrow_mut();
            st.last_grip_click = None;
            st.bar_dragging = false;
            drop(st);
            tb_gdb.set_halign(gtk4::Align::Center);
            tb_gdb.set_margin_start(0);
            tb_gdb.set_margin_top(14);
            grip_gdb.set_cursor_from_name(Some("grab"));
            grip_gdb.queue_draw();
            if let Ok(mut g) = SAVED_BAR_POS.lock() {
                *g = None;
            }
            return;
        }
        let (cur_x, cur_y) = tb_gdb.compute_bounds(&ov_gdb).map_or_else(
            || {
                let cx = ((f64::from(ov_gdb.width()) - f64::from(tb_gdb.width())) * 0.5).max(8.0);
                (cx, 14.0)
            },
            |r| (f64::from(r.x()), f64::from(r.y())),
        );
        tb_gdb.set_halign(gtk4::Align::Start);
        tb_gdb.set_margin_start(cur_x.round() as i32);
        tb_gdb.set_margin_top(cur_y.round() as i32);
        {
            let mut st = st_gdb.borrow_mut();
            st.last_grip_click = Some(now);
            st.bar_dragging = true;
        }
        grip_gdb.set_cursor_from_name(Some("grabbing"));
        grip_gdb.queue_draw();
    });

    let st_gdu = Rc::clone(&state);
    let tb_gdu = toolbar.clone();
    let ov_gdu = overlay.clone();
    grip_drag.connect_drag_update(move |_, ox, oy| {
        if !st_gdu.borrow().bar_dragging {
            return;
        }
        if ox.abs() > 3.0 || oy.abs() > 3.0 {
            st_gdu.borrow_mut().last_grip_click = None;
        }
        let (cur_x, cur_y) = tb_gdu.compute_bounds(&ov_gdu).map_or_else(
            || (f64::from(tb_gdu.margin_start()), f64::from(tb_gdu.margin_top())),
            |r| (f64::from(r.x()), f64::from(r.y())),
        );
        let max_x = (f64::from(ov_gdu.width()) - f64::from(tb_gdu.width()) - 8.0).max(8.0);
        let max_y = (f64::from(ov_gdu.height()) - f64::from(tb_gdu.height()) - 8.0).max(8.0);
        let nx = (cur_x + ox).clamp(8.0, max_x);
        let ny = (cur_y + oy).clamp(8.0, max_y);
        tb_gdu.set_margin_start(nx.round() as i32);
        tb_gdu.set_margin_top(ny.round() as i32);
    });

    let st_gde = Rc::clone(&state);
    let tb_gde = toolbar.clone();
    let grip_gde = grip.clone();
    grip_drag.connect_drag_end(move |_, _, _| {
        let mut st = st_gde.borrow_mut();
        if st.bar_dragging {
            st.bar_dragging = false;
            drop(st);
            grip_gde.set_cursor_from_name(Some("grab"));
            grip_gde.queue_draw();
            if tb_gde.halign() == gtk4::Align::Start {
                if let Ok(mut g) = SAVED_BAR_POS.lock() {
                    *g = Some((tb_gde.margin_start(), tb_gde.margin_top()));
                }
            }
        }
    });

    let st_gdc = Rc::clone(&state);
    let grip_gdc = grip.clone();
    grip_drag.connect_cancel(move |_, _| {
        let mut st = st_gdc.borrow_mut();
        if st.bar_dragging {
            st.bar_dragging = false;
            drop(st);
            grip_gdc.set_cursor_from_name(Some("grab"));
            grip_gdc.queue_draw();
        }
    });
    grip.add_controller(grip_drag);

    // Keep any restored toolbar position inside the display after fullscreen resize.
    let tb_rs = toolbar.clone();
    area.connect_resize(move |_, w, h| {
        if tb_rs.halign() == gtk4::Align::Start {
            let max_x = (w - tb_rs.width() - 8).max(8);
            let max_y = (h - tb_rs.height() - 8).max(8);
            tb_rs.set_margin_start(tb_rs.margin_start().clamp(8, max_x));
            tb_rs.set_margin_top(tb_rs.margin_top().clamp(8, max_y));
        }
    });

    win.set_child(Some(&overlay));

    win.fullscreen();
    win.present();
}

fn make_separator() -> gtk4::Separator {
    let sep = gtk4::Separator::new(gtk4::Orientation::Vertical);
    sep.add_css_class("ocr-sep");
    sep
}

fn make_mode_btn(label: &str, tooltip: &str) -> gtk4::Button {
    let b = gtk4::Button::with_label(label);
    b.set_tooltip_text(Some(tooltip));
    b.add_css_class("ocr-mode-btn");
    b
}

#[derive(Clone, Copy)]
enum ToolbarIcon {
    SingleLine,
    Url,
    Code,
    Table,
    Settings,
    Close,
}

fn accent_is_light(bgr: u32) -> bool {
    let r = bgr & 0xFF;
    let g = (bgr >> 8) & 0xFF;
    let b = (bgr >> 16) & 0xFF;
    r * 299 + g * 587 + b * 114 >= 128_000
}

fn make_chevron_area(is_dark: bool) -> gtk4::DrawingArea {
    let da = gtk4::DrawingArea::new();
    da.set_content_width(10);
    da.set_content_height(10);
    da.set_draw_func(move |_, cr, w, h| {
        let cx = f64::from(w) * 0.5;
        let cy = f64::from(h) * 0.5;
        if is_dark {
            cr.set_source_rgb(0.90, 0.90, 0.91);
        } else {
            cr.set_source_rgb(0.16, 0.17, 0.19);
        }
        cr.set_line_width(1.5);
        cr.set_line_cap(cairo::LineCap::Round);
        cr.set_line_join(cairo::LineJoin::Round);
        cr.move_to(cx - 3.2, cy - 1.5);
        cr.line_to(cx, cy + 1.8);
        cr.line_to(cx + 3.2, cy - 1.5);
        let _ = cr.stroke();
    });
    da
}

fn make_cairo_icon_btn(
    icon: ToolbarIcon,
    tooltip: &str,
    is_dark: bool,
    active_dark_fg: bool,
) -> gtk4::Button {
    let b = gtk4::Button::new();
    b.set_tooltip_text(Some(tooltip));
    b.add_css_class("ocr-mode-btn");

    let da = gtk4::DrawingArea::new();
    da.set_content_width(16);
    da.set_content_height(16);
    let btn_weak = b.downgrade();
    da.set_draw_func(move |_, cr, w, h| {
        let cx = f64::from(w) * 0.5;
        let cy = f64::from(h) * 0.5;
        let btn_opt = btn_weak.upgrade();
        let is_active = btn_opt
            .as_ref()
            .is_some_and(|btn| btn.has_css_class("ocr-active"));
        let is_hover_close = matches!(icon, ToolbarIcon::Close)
            && btn_opt
                .as_ref()
                .is_some_and(|btn| btn.state_flags().contains(gtk4::StateFlags::PRELIGHT));
        if is_hover_close {
            cr.set_source_rgb(1.0, 1.0, 1.0);
        } else if is_active && active_dark_fg {
            cr.set_source_rgb(0.08, 0.08, 0.08);
        } else if is_active {
            cr.set_source_rgb(1.0, 1.0, 1.0);
        } else if is_dark {
            cr.set_source_rgb(0.90, 0.90, 0.91);
        } else {
            cr.set_source_rgb(0.16, 0.17, 0.19);
        }
        cr.set_line_cap(cairo::LineCap::Round);
        cr.set_line_join(cairo::LineJoin::Round);

        match icon {
            ToolbarIcon::SingleLine => {
                cr.set_line_width(1.6);
                for &(y_off, x_end) in &[(-3.6, 5.4), (0.0, 3.2), (3.6, 5.4)] {
                    cr.move_to(cx - 5.4, cy + y_off);
                    cr.line_to(cx + x_end, cy + y_off);
                    let _ = cr.stroke();
                }
            }
            ToolbarIcon::Url => {
                cr.set_line_width(1.5);
                let _ = cr.save();
                cr.translate(cx, cy);
                cr.rotate(-std::f64::consts::FRAC_PI_4);
                cr.rectangle(-6.0, -2.0, 5.2, 4.0);
                let _ = cr.stroke();
                cr.rectangle(0.8, -2.0, 5.2, 4.0);
                let _ = cr.stroke();
                cr.move_to(-2.2, 0.0);
                cr.line_to(2.2, 0.0);
                let _ = cr.stroke();
                let _ = cr.restore();
            }
            ToolbarIcon::Code => {
                cr.set_line_width(1.5);
                cr.move_to(cx - 3.6, cy - 2.8);
                cr.line_to(cx - 6.2, cy);
                cr.line_to(cx - 3.6, cy + 2.8);
                let _ = cr.stroke();
                cr.move_to(cx + 3.6, cy - 2.8);
                cr.line_to(cx + 6.2, cy);
                cr.line_to(cx + 3.6, cy + 2.8);
                let _ = cr.stroke();
                cr.move_to(cx + 1.4, cy - 4.0);
                cr.line_to(cx - 1.4, cy + 4.0);
                let _ = cr.stroke();
            }
            ToolbarIcon::Table => {
                cr.set_line_width(1.4);
                cr.rectangle(cx - 5.5, cy - 4.5, 11.0, 9.0);
                let _ = cr.stroke();
                cr.move_to(cx - 5.5, cy - 1.0);
                cr.line_to(cx + 5.5, cy - 1.0);
                let _ = cr.stroke();
                cr.move_to(cx - 0.5, cy - 4.5);
                cr.line_to(cx - 0.5, cy + 4.5);
                let _ = cr.stroke();
            }
            ToolbarIcon::Settings => {
                cr.set_line_width(2.2);
                cr.arc(cx, cy, 4.2, 0.0, std::f64::consts::TAU);
                let _ = cr.stroke();
                cr.set_line_width(2.1);
                for i in 0..8 {
                    let a = (f64::from(i) * std::f64::consts::TAU) / 8.0;
                    let (s, c) = a.sin_cos();
                    cr.move_to(cx + c * 5.0, cy + s * 5.0);
                    cr.line_to(cx + c * 6.3, cy + s * 6.3);
                    let _ = cr.stroke();
                }
            }
            ToolbarIcon::Close => {
                let d = 4.2;
                cr.set_line_width(1.8);
                cr.move_to(cx - d, cy - d);
                cr.line_to(cx + d, cy + d);
                cr.move_to(cx + d, cy - d);
                cr.line_to(cx - d, cy + d);
                let _ = cr.stroke();
            }
        }
    });
    b.set_child(Some(&da));
    if matches!(icon, ToolbarIcon::Close) {
        b.connect_state_flags_changed(|btn, _| {
            if let Some(child) = btn.child() {
                child.queue_draw();
            }
        });
    }
    b
}

fn set_active_class(btn: &gtk4::Button, active: bool) {
    if active {
        btn.add_css_class("ocr-active");
    } else {
        btn.remove_css_class("ocr-active");
    }
    if let Some(child) = btn.child() {
        child.queue_draw();
    }
}

fn bgr_to_rgb_f64(bgr: u32) -> (f64, f64, f64) {
    let r = f64::from(bgr & 0xFF) / 255.0;
    let g = f64::from((bgr >> 8) & 0xFF) / 255.0;
    let b = f64::from((bgr >> 16) & 0xFF) / 255.0;
    (r, g, b)
}