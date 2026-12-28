//! Dual-MIME GTK4 clipboard (`text/plain;charset=utf-8` + `text/html` for Google Docs / Sheets /
//! LibreOffice native tables) and KDE Breeze desktop notifications (`notify-rust`).

use std::thread;

use gtk4::gdk;
use gtk4::gdk::prelude::DisplayExt;
use gtk4::glib;

/// Write plain UTF-8 text and an optional HTML table fragment (`<table>...</table>`) to the
/// GTK4 Wayland/X11 clipboard simultaneously.
pub fn set_clipboard_text_and_html(text: &str, html_fragment: Option<&str>) -> Result<(), String> {
    let display = gdk::Display::default().ok_or_else(|| "no active GDK display".to_string())?;
    let clipboard = display.clipboard();

    let text_provider = gdk::ContentProvider::for_bytes(
        "text/plain;charset=utf-8",
        &glib::Bytes::from_owned(text.as_bytes().to_vec()),
    );

    let provider = if let Some(html) = html_fragment {
        let full_html = format!("<html><body>{html}</body></html>");
        let html_provider = gdk::ContentProvider::for_bytes(
            "text/html",
            &glib::Bytes::from_owned(full_html.into_bytes()),
        );
        gdk::ContentProvider::new_union(&[text_provider, html_provider])
    } else {
        text_provider
    };

    clipboard
        .set_content(Some(&provider))
        .map_err(|e| format!("failed to write clipboard: {e}"))
}

/// Show a non-blocking KDE/Freedesktop notification; invokes `on_open_editor` if the user clicks
/// the notification body.
pub fn show_notification<F>(title: String, body: String, on_open_editor: Option<F>)
where
    F: FnOnce() + Send + 'static,
{
    let clean_body = body.replace('•', "-");
    let preview: String = if clean_body.chars().count() > 220 {
        let mut s: String = clean_body.chars().take(219).collect();
        s.push('…');
        s
    } else {
        clean_body
    };

    let _ = thread::Builder::new()
        .name("ocr-notify".to_string())
        .spawn(move || {
            let mut n = notify_rust::Notification::new();
            n.appname("OCR")
                .summary(&title)
                .body(&preview)
                .timeout(notify_rust::Timeout::Milliseconds(4500));

            if on_open_editor.is_some() {
                n.action("default", "Open Text Window");
            }

            if let Ok(handle) = n.show() {
                if let Some(cb) = on_open_editor {
                    let mut triggered = false;
                    handle.wait_for_action(|action| {
                        if action == "default" {
                            triggered = true;
                        }
                    });
                    if triggered {
                        cb();
                    }
                }
            }
        });
}