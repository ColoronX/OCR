fn main() {
    println!("cargo:rerun-if-changed=assets/ocr.ico");

    #[cfg(windows)]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/ocr.ico");
        if let Err(e) = res.compile() {
            // Non-fatal: the app still builds, it just falls back to the default icon.
            println!("cargo:warning=could not embed icon: {e}");
        }
    }
}