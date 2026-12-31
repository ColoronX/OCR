# OCR

Offline screen OCR for Linux and Windows, written in Rust.

## Features

- Fast OCR with PP-OCRv6 ONNX models
- GPU acceleration: WebGPU (Vulkan) on Linux, DirectML on Windows
- Languages: Latin and Cyrillic scripts, CJK and other languages supported by PP-OCRv6
- Tables to TSV or Markdown
- Barcodes: QR, DataMatrix, Aztec, PDF417 and common 1D codes (EAN-13, EAN-8, UPC-A, UPC-E, Code 128, Code 93, Code 39, ITF, Codabar)
- Output modes: `auto`, `prose`, `single-line`, `url`, `code`, `table`, `raw`
- Optional vision-language mode (local GGUF models such as PaddleOCR-VL, run through `llama-server`) for difficult pages
- Tray app, settings and model manager, text editor window

## Supported desktops

Linux support depends mostly on the desktop rather than the distribution. The app is developed on KDE Plasma.

| Desktop | Screenshot tool needed |
|---|---|
| KDE Plasma (tested) | Built in, with `spectacle` as fallback |
| GNOME on Wayland (untested) | Built in, through the desktop portal |
| Sway, Hyprland and other wlroots desktops (untested) | `grim` |
| X11: XFCE, Cinnamon, MATE, i3 (untested) | `maim` or ImageMagick |

Outside KDE, bind a shortcut to `ocr-linux --grab` in your desktop or window manager settings. GNOME needs an AppIndicator extension to show the tray icon. Without a tray icon, open settings with `ocr-linux --settings`.

GPU acceleration needs working Vulkan drivers. The install commands below use Ubuntu package names, so adjust them for other distributions.

## Build and install

You need Git and a recent stable Rust toolchain.

```bash
git clone https://github.com/ColoronX/OCR.git
cd OCR
```

Run all commands below from this folder.

### Linux

On Ubuntu / Kubuntu, install the dependencies first:

```bash
sudo apt install build-essential pkg-config libgtk-4-dev mesa-vulkan-drivers
```

Screen capture on KDE Plasma can also use `spectacle`.

Build and install the app into `~/.cargo/bin`, then start it:

```bash
cargo install --locked --path crates/ocr-linux
cp -L target/release/libwebgpu_dawn.so ~/.cargo/bin/
ocr-linux
```

The `cp` step is required: `cargo install` copies only the program, and it will not start without this GPU library.

On first start the app adds itself to the application menu. Right-click the tray icon and choose **Shortcuts...** to set a global shortcut. Autostart can be enabled from the tray or settings.

To update:

```bash
git pull
ocr-linux --quit
cargo install --locked --path crates/ocr-linux
cp -L target/release/libwebgpu_dawn.so ~/.cargo/bin/
ocr-linux
```

#### GPU

The Linux app uses the GPU by default. Start it with `OCR_CPU=1 ocr-linux` to use the CPU instead. NVIDIA drivers include their own Vulkan support; `mesa-vulkan-drivers` covers AMD and Intel.

#### Memory use

Models are unloaded after 60 seconds without a capture (180 seconds for a vision-language model). Memory can grow during a series of captures, mostly with larger selections. If the Linux app is then idle and still holds more than 400 MB, it restarts itself to give the memory back.

### Windows

```powershell
cargo build --release -p ocr-win
.\target\release\ocr-win.exe
```

## Models

**Download Recommended** in the model manager installs:

- [PP-OCRv6 small detector](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx)
- [PP-OCRv6 small recognizer](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx)
- [PP-OCRv6 small Cyrillic recognizer](https://huggingface.co/metrika-labs/PP-OCRv6_small_rec_cyrillic_onnx)
- [PP-Structure SLANet+ table model](https://huggingface.co/PaddlePaddle/SLANet_plus_onnx)

Everything else is optional and can be installed from the model manager:

| Optional model | Needed for | Source |
|---|---|---|
| Medium detector and recognizer | Somewhat better text, slower | [Medium detector](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx), [PaddlePaddle](https://huggingface.co/PaddlePaddle) |
| Medium Cyrillic recognizer | Somewhat better Cyrillic text | [Metrika Labs medium Cyrillic](https://huggingface.co/metrika-labs/PP-OCRv6_medium_rec_cyrillic_onnx) |
| Document orientation | Sideways or upside-down pages | [PP-LCNet doc orientation](https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx) |
| Text-line orientation | Upside-down lines | [PaddlePaddle](https://huggingface.co/PaddlePaddle) |
| Vision-language model | Difficult pages, such as photos of books | [PaddleOCR-VL-1.8 GGUF](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF) |

Small and medium models are a pick-one choice per type. Click **Use** to switch; for Cyrillic, click **Active** to turn it off.

A downloaded vision-language model consists of two GGUF files, the model and its `mmproj`, plus the `llama-server` runtime.

Models are stored in `~/.local/share/ocr/models` on Linux.

```text
models/
├── det/        small, medium
├── rec/        small, medium, cyrillic-small, cyrillic-medium
├── ori/        document, textline
├── table/
├── vlm/
└── custom/     det, rec (your own ONNX models)
```

For small or photographed text, enable **2x Small-text upscale**. For upside-down or sideways text, enable both **orientation** add-ons. Restart the app after changing models.

### Your own ONNX models

You can use your own PP-OCR style detectors and recognizers. Paste a Hugging Face ONNX repo (`owner/repo`) into the bar on the **Core** tab and click **Add**, or click **Folder** and copy the files in yourself:

```text
models/custom/det/MyDetector/
└── inference.onnx

models/custom/rec/MyRecognizer/
├── inference.onnx
└── inference.yml    (contains the character dictionary)
```

Then open the model manager and click **Use** in the Core list. Choosing a built-in model switches back.

Detectors must output a DBNet-style probability map, and recognizers must be CTC models with a PP-OCR dictionary. Other architectures will not work.

### Your own VL model

Put each model in its own folder, with the model and its `mmproj` file:

```text
models/vlm/custom/MyModel/
├── model.gguf
├── mmproj.gguf
└── prompt.txt      (optional)
```

The `llama-server` runtime goes in `models/vlm/bin/`.

### Language modes

- **Mixed:** Latin and Cyrillic text together, using both recognizers.
- **Main:** the main recognizer only (Latin and CJK).
- **Cyrillic:** the Cyrillic recognizer.

## Command line

```bash
cargo run --release -p ocr-cli -- image.png --models ~/.local/share/ocr/models --lang sv --stats
```

By default the CLI looks for models in `./models`.

| Option | Description |
|---|---|
| `--mode <mode>` | `auto`, `prose`, `single-line`, `url`, `code`, `table`, `raw` |
| `--lang <lang>` | `mixed`, `main`, `cyrillic`|
| `--vl`, `--vl-model <id>` | Use a vision-language model |
| `--markdown-tables` | Tables as Markdown instead of TSV |
| `--eval <truth.txt>` | Report character and word error rates |
| `--bench <N>` | Time N warm runs |
| `--stats`, `--raw-boxes` | Timings, confidence and detected boxes |
| `--threads <N>` | CPU threads |
| `--no-upscale`, `--no-dark-invert`, `--no-barcode` | Turn off preprocessing steps |

Set `OCR_DUMP_CROPS=<folder>` to save the line images that the recognizer receives.

## Project layout

| Crate | Contents |
|---|---|
| `ocr-core` | Detection, recognition, preprocessing, VL runtime |
| `ocr-parser` | Reading order, layout and text cleanup |
| `ocr-app` | Shared settings, model catalog and pipeline |
| `ocr-cli` | Command-line tool |
| `ocr-linux` | Linux app |
| `ocr-win` | Windows app |

## Tests

```bash
cargo test -p ocr-core -p ocr-parser -p ocr-app -p ocr-cli
```
