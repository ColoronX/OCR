//! Platform-agnostic application state, settings persistence, dynamic `models.json` catalog,
//! Hugging Face repo listing, barcode/QR decoding, and unified OCR/table/VL capture orchestration.

pub mod barcode;
pub mod catalog;
pub mod hf;
pub mod models;
pub mod pipeline;
pub mod settings;
mod sha256;