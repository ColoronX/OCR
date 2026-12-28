//! Pure-Rust QR, DataMatrix, PDF417, Aztec, and 1D barcode detector (`rxing`)
//! with quiet-zone padding and automatic dark-mode inversion retry.

use image::RgbImage;
use rxing::common::HybridBinarizer;
use rxing::multi::{GenericMultipleBarcodeReader, MultipleBarcodeReader};
use rxing::{
    BarcodeFormat, BinaryBitmap, Luma8LuminanceSource, MultiUseMultiFormatReader, RXingResult,
    Reader,
};

const QUIET_ZONE_PX: u32 = 16;

/// One decoded 2D or 1D barcode payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedCode {
    pub text: String,
    pub format: BarcodeFormat,
}

/// Detect and decode all QR codes, DataMatrix, PDF417, Aztec, and 1D barcodes in `rgb`.
///
/// Automatically pads a white quiet zone around tight crops and retries on inverted grayscale
/// if the first pass finds nothing (catching dark-mode screen QR/barcodes).
#[must_use]
pub fn decode_barcodes(rgb: &RgbImage) -> Vec<DecodedCode> {
    if rgb.width() < 16 || rgb.height() < 16 {
        return Vec::new();
    }

    let (luma, w, h) = rgb_to_padded_luma(rgb, QUIET_ZONE_PX, false);
    let mut found = run_rxing_on_luma(luma, w, h);

    if found.is_empty() {
        let (inv_luma, iw, ih) = rgb_to_padded_luma(rgb, QUIET_ZONE_PX, true);
        found = run_rxing_on_luma(inv_luma, iw, ih);
    }

    dedup_and_filter(found)
}

/// Format a concise user-facing toast title for the decoded barcode(s).
#[must_use]
pub fn toast_title_for_codes(codes: &[DecodedCode]) -> String {
    match codes {
        [] => "OCR".to_string(),
        [only] => format!("OCR - {}", format_label(only.format)),
        many => {
            let all_qr = many.iter().all(|c| c.format == BarcodeFormat::QR_CODE);
            if all_qr {
                format!("OCR - {} QR Codes", many.len())
            } else {
                format!("OCR - {} Codes", many.len())
            }
        }
    }
}

/// Human-readable short symbology label.
#[must_use]
pub fn format_label(fmt: BarcodeFormat) -> String {
    match fmt {
        BarcodeFormat::QR_CODE => "QR".to_string(),
        BarcodeFormat::DATA_MATRIX => "DataMatrix".to_string(),
        BarcodeFormat::PDF_417 => "PDF417".to_string(),
        BarcodeFormat::AZTEC => "Aztec".to_string(),
        BarcodeFormat::EAN_13 => "EAN-13".to_string(),
        BarcodeFormat::EAN_8 => "EAN-8".to_string(),
        BarcodeFormat::UPC_A => "UPC-A".to_string(),
        BarcodeFormat::UPC_E => "UPC-E".to_string(),
        BarcodeFormat::CODE_128 => "Code 128".to_string(),
        BarcodeFormat::CODE_39 => "Code 39".to_string(),
        BarcodeFormat::CODE_93 => "Code 93".to_string(),
        BarcodeFormat::ITF => "ITF".to_string(),
        BarcodeFormat::CODABAR => "Codabar".to_string(),
        other => format!("{other}"),
    }
}

fn run_rxing_on_luma(luma: Vec<u8>, w: u32, h: u32) -> Vec<RXingResult> {
    if let Ok(source) = Luma8LuminanceSource::new(luma.clone(), w, h) {
        let mut bitmap = BinaryBitmap::new(HybridBinarizer::new(source));
        let mut multi = GenericMultipleBarcodeReader::new(MultiUseMultiFormatReader::default());
        if let Ok(results) = multi.decode_multiple(&mut bitmap) {
            if !results.is_empty() {
                return results;
            }
        }
    }

    // Fallback single-symbol pass for narrow 1D or PDF417 codes that quadrant subdivision misses.
    let Ok(single_source) = Luma8LuminanceSource::new(luma, w, h) else {
        return Vec::new();
    };
    let mut single_bitmap = BinaryBitmap::new(HybridBinarizer::new(single_source));
    let mut single = MultiUseMultiFormatReader::default();
    match single.decode(&mut single_bitmap) {
        Ok(res) => vec![res],
        Err(_) => Vec::new(),
    }
}

fn dedup_and_filter(results: Vec<RXingResult>) -> Vec<DecodedCode> {
    let mut out: Vec<DecodedCode> = Vec::new();
    for res in results {
        let text = res.getText().trim().to_string();
        if text.is_empty() {
            continue;
        }
        let format = *res.getBarcodeFormat();
        // Guard against stray 1-3 char false triggers from unchecksummed 1D symbologies on UI stripes.
        if matches!(
            format,
            BarcodeFormat::ITF | BarcodeFormat::CODABAR | BarcodeFormat::CODE_39
        ) && text.chars().count() < 4
        {
            continue;
        }
        if !out.iter().any(|c| c.text == text) {
            out.push(DecodedCode { text, format });
        }
    }
    out
}

fn rgb_to_padded_luma(rgb: &RgbImage, pad: u32, invert: bool) -> (Vec<u8>, u32, u32) {
    let src_w = rgb.width() as usize;
    let src_h = rgb.height() as usize;
    let dst_w = src_w + (pad as usize) * 2;
    let dst_h = src_h + (pad as usize) * 2;
    // White quiet zone (255) ensures tightly cropped codes always have clean module margins.
    let mut luma = vec![255u8; dst_w * dst_h];
    let raw = rgb.as_raw();

    for y in 0..src_h {
        let src_row = y * src_w;
        let dst_row = (y + pad as usize) * dst_w + (pad as usize);
        for x in 0..src_w {
            let p = (src_row + x) * 3;
            let gray = ((77 * u32::from(raw[p])
                + 150 * u32::from(raw[p + 1])
                + 29 * u32::from(raw[p + 2]))
                >> 8) as u8;
            luma[dst_row + x] = if invert { 255 - gray } else { gray };
        }
    }

    (luma, dst_w as u32, dst_h as u32)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use image::Rgb;

    use super::*;

    /// Render a minimal synthetic Code 39 barcode (`*OCR1*`) and verify end-to-end decoding
    /// on both light-mode and inverted dark-mode inputs.
    #[test]
    fn decodes_synthetic_code39_on_light_and_dark_backgrounds() {
        // Code 39 9-element patterns (alternating bar/space, 'w'=3px, 'n'=1px).
        let pattern = |c: char| -> &'static str {
            match c {
                '*' => "nwnnwnwnn",
                'O' => "wnnnwnnwn",
                'C' => "wnwnnwnnn",
                'R' => "wnnnnnwwn",
                '1' => "wnnwnnnnw",
                _ => unreachable!(),
            }
        };

        let mut modules: Vec<bool> = Vec::new();
        for (i, ch) in "*OCR1*".chars().enumerate() {
            if i > 0 {
                modules.push(false); // inter-char narrow gap
            }
            for (el_idx, el) in pattern(ch).chars().enumerate() {
                let is_bar = el_idx % 2 == 0;
                let width = if el == 'w' { 3 } else { 1 };
                for _ in 0..width {
                    modules.push(is_bar);
                }
            }
        }

        let scale = 3u32;
        let w = (modules.len() as u32) * scale;
        let h = 60u32;

        let mut light = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
        let mut dark = RgbImage::from_pixel(w, h, Rgb([20, 20, 20]));
        for (idx, &is_bar) in modules.iter().enumerate() {
            if is_bar {
                for dx in 0..scale {
                    let x = (idx as u32) * scale + dx;
                    for y in 4..(h - 4) {
                        light.put_pixel(x, y, Rgb([0, 0, 0]));
                        dark.put_pixel(x, y, Rgb([240, 240, 240]));
                    }
                }
            }
        }

        let light_res = decode_barcodes(&light);
        assert_eq!(light_res.len(), 1);
        assert_eq!(light_res[0].text, "OCR1");
        assert_eq!(light_res[0].format, BarcodeFormat::CODE_39);

        let dark_res = decode_barcodes(&dark);
        assert_eq!(dark_res.len(), 1);
        assert_eq!(dark_res[0].text, "OCR1");
    }

    #[test]
    fn formats_concise_toast_titles() {
        assert_eq!(
            toast_title_for_codes(&[DecodedCode {
                text: "https://example.com".into(),
                format: BarcodeFormat::QR_CODE
            }]),
            "OCR - QR"
        );
        assert_eq!(
            toast_title_for_codes(&[DecodedCode {
                text: "1234567890128".into(),
                format: BarcodeFormat::EAN_13
            }]),
            "OCR - EAN-13"
        );
    }
}