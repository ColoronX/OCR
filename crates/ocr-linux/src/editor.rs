//! Native GTK4 Text & History Window matching KDE Plasma Breeze Dark:
//! - Segmented `Text` and `History` tabs (`linked` button bar).
//! - Auto-copies modified text back to clipboard on `Esc` or window close.
//! - Scrollable session History list with click-to-load+copy and Clear.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

use gtk4::gdk;
use gtk4::glib;
use gtk4::prelude::*;

use crate::clipboard::set_clipboard_text_and_html;

const MAX_HISTORY_ITEMS: usize = 50;

#[derive(Clone)]
struct HistoryEntry {
    text: String,
    captured_at: Instant,
}

struct EditorInner {
    window: Option<gtk4::Window>,
    view: Option<gtk4::TextView>,
    buffer: Option<gtk4::TextBuffer>,
    stack: Option<gtk4::Stack>,
    history_box: Option<gtk4::Box>,
    tab_text_btn: Option<gtk4::Button>,
    tab_history_btn: Option<gtk4::Button>,
    copy_btn: Option<gtk4::Button>,
    clear_btn: Option<gtk4::Button>,
    status_label: Option<gtk4::Label>,
    _header_sg: Option<gtk4::SizeGroup>,
    latest_text: String,
    original_text: String,
    history: Vec<HistoryEntry>,
    active_history_idx: Option<usize>,
}

/// GTK main-thread handle to the reusable Text & History Window.
#[derive(Clone)]
pub struct EditorWindow {
    inner: Rc<RefCell<EditorInner>>,
}

impl Default for EditorWindow {
    fn default() -> Self {
        Self::new()
    }
}

impl EditorWindow {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Rc::new(RefCell::new(EditorInner {
                window: None,
                view: None,
                buffer: None,
                stack: None,
                history_box: None,
                tab_text_btn: None,
                tab_history_btn: None,
                copy_btn: None,
                clear_btn: None,
                status_label: None,
                _header_sg: None,
                latest_text: String::new(),
                original_text: String::new(),
                history: Vec::new(),
                active_history_idx: None,
            })),
        }
    }

    pub fn push_grab(&self, app: &gtk4::Application, text: &str, open_now: bool) {
        {
            let mut inner = self.inner.borrow_mut();
            inner.latest_text = text.to_string();
            inner.original_text = text.to_string();
            if !text.trim().is_empty() {
                if inner.history.first().map(|e| e.text.as_str()) == Some(text) {
                    if let Some(first) = inner.history.first_mut() {
                        first.captured_at = Instant::now();
                    }
                } else {
                    inner.history.insert(
                        0,
                        HistoryEntry {
                            text: text.to_string(),
                            captured_at: Instant::now(),
                        },
                    );
                    inner.history.truncate(MAX_HISTORY_ITEMS);
                }
                inner.active_history_idx = Some(0);
            }
            if let Some(buf) = &inner.buffer {
                buf.set_text(text);
            }
            if let Some(lbl) = &inner.status_label {
                lbl.set_text("");
            }
        }
        self.sync_tabs_and_history("text");
        if open_now {
            self.open_or_focus(app);
        }
    }

    pub fn open_or_focus(&self, app: &gtk4::Application) {
        let (existing_win, existing_view, on_text) = {
            let g = self.inner.borrow();
            (
                g.window.clone(),
                g.view.clone(),
                g.stack
                    .as_ref()
                    .and_then(|s| s.visible_child_name())
                    .is_none_or(|n| n == "text"),
            )
        };
        if let Some(win) = existing_win {
            self.rebuild_history_list();
            win.set_visible(true);
            win.present();
            if on_text {
                if let Some(view) = existing_view {
                    view.grab_focus();
                }
            }
            return;
        }

        let win = gtk4::Window::builder()
            .application(app)
            .title("OCR")
            .default_width(540)
            .default_height(320)
            .build();
        win.add_css_class("ocr-kde-win");

        let root = gtk4::Box::new(gtk4::Orientation::Vertical, 10);
        root.set_margin_top(12);
        root.set_margin_bottom(12);
        root.set_margin_start(14);
        root.set_margin_end(14);

        let header = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
        let tab_track = gtk4::Box::new(gtk4::Orientation::Horizontal, 2);
        tab_track.add_css_class("ocr-tabs");

        let tab_text_btn = gtk4::Button::with_label("Text");
        tab_text_btn.add_css_class("suggested-action");

        let tab_history_btn = gtk4::Button::with_label("History");

        tab_track.append(&tab_text_btn);
        tab_track.append(&tab_history_btn);

        let status_label = gtk4::Label::new(None);
        status_label.set_halign(gtk4::Align::Start);
        status_label.set_hexpand(true);
        status_label.add_css_class("ocr-accent-text");

        let copy_btn = gtk4::Button::with_label("Copy");

        let clear_btn = gtk4::Button::with_label("Clear");
        clear_btn.set_visible(false);

        tab_track.set_valign(gtk4::Align::Fill);
        copy_btn.set_valign(gtk4::Align::Fill);
        clear_btn.set_valign(gtk4::Align::Fill);

        let header_sg = gtk4::SizeGroup::new(gtk4::SizeGroupMode::Vertical);
        header_sg.add_widget(&tab_track);
        header_sg.add_widget(&copy_btn);
        header_sg.add_widget(&clear_btn);

        header.append(&tab_track);
        header.append(&status_label);
        header.append(&copy_btn);
        header.append(&clear_btn);

        let view = gtk4::TextView::new();
        view.set_wrap_mode(gtk4::WrapMode::WordChar);
        view.set_vexpand(true);
        view.set_hexpand(true);
        view.set_left_margin(12);
        view.set_right_margin(12);
        view.set_top_margin(10);
        view.set_bottom_margin(10);
        view.add_css_class("ocr-editor-view");

        let buffer = view.buffer();
        {
            let inner = self.inner.borrow();
            buffer.set_text(&inner.latest_text);
        }

        let text_scroll = gtk4::ScrolledWindow::builder()
            .vexpand(true)
            .hexpand(true)
            .child(&view)
            .build();
        text_scroll.add_css_class("ocr-kde-list");

        let history_box = gtk4::Box::new(gtk4::Orientation::Vertical, 0);
        let history_scroll = gtk4::ScrolledWindow::builder()
            .vexpand(true)
            .hexpand(true)
            .child(&history_box)
            .build();
        history_scroll.add_css_class("ocr-kde-list");

        let stack = gtk4::Stack::new();
        stack.set_vexpand(true);
        stack.set_hexpand(true);
        stack.add_named(&text_scroll, Some("text"));
        stack.add_named(&history_scroll, Some("history"));
        stack.set_visible_child_name("text");

        root.append(&header);
        root.append(&stack);
        win.set_child(Some(&root));

        let ed_t = self.clone();
        tab_text_btn.connect_clicked(move |_| ed_t.sync_tabs_and_history("text"));

        let ed_h = self.clone();
        let buf_h = buffer.clone();
        tab_history_btn.connect_clicked(move |_| {
            commit_if_modified(&ed_h.inner, &buf_h);
            ed_h.sync_tabs_and_history("history");
        });

        let inner_copy = Rc::clone(&self.inner);
        let buf_copy = buffer.clone();
        let lbl_copy = status_label.clone();
        copy_btn.connect_clicked(move |_| {
            let text = read_buffer(&buf_copy);
            if !text.is_empty() && set_clipboard_text_and_html(&text, None).is_ok() {
                let mut g = inner_copy.borrow_mut();
                g.latest_text = text.clone();
                g.original_text = text;
                flash_status(&lbl_copy);
            }
        });

        let ed_clr = self.clone();
        clear_btn.connect_clicked(move |_| {
            {
                let mut g = ed_clr.inner.borrow_mut();
                g.history.clear();
                g.active_history_idx = None;
            }
            ed_clr.sync_tabs_and_history("history");
        });

        let inner_close = Rc::clone(&self.inner);
        let buf_close = buffer.clone();
        win.connect_close_request(move |w| {
            commit_if_modified(&inner_close, &buf_close);
            w.set_visible(false);
            glib::Propagation::Stop
        });

        let key_ctrl = gtk4::EventControllerKey::new();
        let inner_key = Rc::clone(&self.inner);
        let buf_key = buffer.clone();
        let win_key = win.clone();
        key_ctrl.connect_key_pressed(move |_, key, _, _| {
            if key == gdk::Key::Escape {
                commit_if_modified(&inner_key, &buf_key);
                win_key.set_visible(false);
                return glib::Propagation::Stop;
            }
            glib::Propagation::Proceed
        });
        win.add_controller(key_ctrl);

        {
            let mut inner = self.inner.borrow_mut();
            inner.window = Some(win.clone());
            inner.view = Some(view.clone());
            inner.buffer = Some(buffer);
            inner.stack = Some(stack);
            inner.history_box = Some(history_box);
            inner.tab_text_btn = Some(tab_text_btn);
            inner.tab_history_btn = Some(tab_history_btn);
            inner.copy_btn = Some(copy_btn);
            inner.clear_btn = Some(clear_btn);
            inner.status_label = Some(status_label);
            inner._header_sg = Some(header_sg);
        }

        self.sync_tabs_and_history("text");
        win.present();
        view.grab_focus();
    }

    fn sync_tabs_and_history(&self, tab_name: &str) {
        let (stack, t_btn, h_btn, c_btn, clr_btn, count) = {
            let g = self.inner.borrow();
            (
                g.stack.clone(),
                g.tab_text_btn.clone(),
                g.tab_history_btn.clone(),
                g.copy_btn.clone(),
                g.clear_btn.clone(),
                g.history.len(),
            )
        };
        if let Some(st) = stack {
            st.set_visible_child_name(tab_name);
        }
        let on_text = tab_name == "text";
        if let Some(b) = t_btn {
            if on_text {
                b.add_css_class("suggested-action");
            } else {
                b.remove_css_class("suggested-action");
            }
        }
        if let Some(b) = h_btn {
            b.set_label("History");
            if on_text {
                b.remove_css_class("suggested-action");
            } else {
                b.add_css_class("suggested-action");
            }
        }
        if let Some(b) = c_btn {
            b.set_visible(on_text);
        }
        if let Some(b) = clr_btn {
            b.set_visible(!on_text && count > 0);
        }
        if !on_text {
            self.rebuild_history_list();
        }
    }

    fn rebuild_history_list(&self) {
        let (hbox, items, active_idx, status_lbl) = {
            let g = self.inner.borrow();
            (
                g.history_box.clone(),
                g.history.clone(),
                g.active_history_idx,
                g.status_label.clone(),
            )
        };
        let Some(hbox) = hbox else {
            return;
        };
        while let Some(child) = hbox.first_child() {
            hbox.remove(&child);
        }
        if items.is_empty() {
            let empty = gtk4::Label::new(Some(
                "No OCR history yet — capture text to populate history",
            ));
            empty.add_css_class("ocr-muted");
            empty.set_margin_top(24);
            hbox.append(&empty);
            return;
        }

        for (idx, entry) in items.iter().enumerate() {
            if idx > 0 {
                hbox.append(&gtk4::Separator::new(gtk4::Orientation::Horizontal));
            }
            let row = gtk4::Box::new(gtk4::Orientation::Horizontal, 8);
            row.add_css_class("ocr-list-row");

            let bar = gtk4::Box::new(gtk4::Orientation::Vertical, 0);
            bar.set_width_request(3);
            bar.set_height_request(18);
            bar.set_valign(gtk4::Align::Center);
            if active_idx == Some(idx) {
                bar.add_css_class("ocr-active-bar");
            }
            row.append(&bar);

            let open_btn = gtk4::Button::new();
            open_btn.add_css_class("flat");
            open_btn.add_css_class("ocr-history-item");
            open_btn.set_hexpand(true);
            let col = gtk4::Box::new(gtk4::Orientation::Vertical, 2);
            let prev_lbl = gtk4::Label::new(Some(&format_history_preview(&entry.text)));
            prev_lbl.set_halign(gtk4::Align::Start);
            prev_lbl.set_ellipsize(gtk4::pango::EllipsizeMode::End);
            let meta_lbl = gtk4::Label::new(Some(&format_entry_meta(entry)));
            meta_lbl.set_halign(gtk4::Align::Start);
            meta_lbl.add_css_class("ocr-muted");
            col.append(&prev_lbl);
            col.append(&meta_lbl);
            open_btn.set_child(Some(&col));

            let ed_open = self.clone();
            let txt_open = entry.text.clone();
            let lbl_open = status_lbl.clone();
            open_btn.connect_clicked(move |_| {
                let _ = set_clipboard_text_and_html(&txt_open, None);
                {
                    let mut g = ed_open.inner.borrow_mut();
                    g.latest_text = txt_open.clone();
                    g.original_text = txt_open.clone();
                    g.active_history_idx = Some(idx);
                    if let Some(buf) = &g.buffer {
                        buf.set_text(&txt_open);
                    }
                }
                if let Some(l) = &lbl_open {
                    flash_status(l);
                }
                ed_open.sync_tabs_and_history("text");
            });

            row.append(&open_btn);
            hbox.append(&row);
        }
    }
}

fn flash_status(lbl: &gtk4::Label) {
    lbl.set_text("Copied");
    let lbl_reset = lbl.clone();
    glib::timeout_add_local_once(std::time::Duration::from_millis(1200), move || {
        lbl_reset.set_text("");
    });
}

fn format_history_preview(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if !out.is_empty() {
            out.push_str(" - ");
        }
        out.push_str(line);
        if out.chars().count() >= 140 {
            break;
        }
    }
    if out.is_empty() {
        "(empty)".to_string()
    } else {
        out
    }
}

fn format_entry_meta(entry: &HistoryEntry) -> String {
    let secs = entry.captured_at.elapsed().as_secs();
    if secs < 60 {
        "Just now".to_string()
    } else if secs < 3600 {
        format!("{}m ago", secs / 60)
    } else if secs < 86_400 {
        format!("{}h ago", secs / 3600)
    } else {
        format!("{}d ago", secs / 86_400)
    }
}

fn read_buffer(buf: &gtk4::TextBuffer) -> String {
    let (start, end) = buf.bounds();
    buf.text(&start, &end, false).to_string()
}

fn commit_if_modified(inner: &Rc<RefCell<EditorInner>>, buf: &gtk4::TextBuffer) {
    let current = read_buffer(buf);
    let mut g = inner.borrow_mut();
    if current != g.original_text && !current.trim().is_empty() {
        let _ = set_clipboard_text_and_html(&current, None);
        g.original_text = current.clone();
        g.latest_text = current.clone();
        if let Some(idx) = g.active_history_idx {
            if let Some(entry) = g.history.get_mut(idx) {
                entry.text = current;
            }
        }
    }
}