use std::cell::RefCell;

use serde::Serialize;
use vector_core::config::VectorizeConfig;
use vector_core::detect::ImageCategory;
use vector_core::{suggest_palette_candidates_bytes, vectorize_bytes, PipelineTimings};

thread_local! {
    static RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[derive(Serialize)]
struct VectorizeOutput {
    svg: String,
    width: u32,
    height: u32,
    colors: usize,
    palette: Vec<String>,
    layers: usize,
    detected_category: Option<ImageCategory>,
    timings: PipelineTimings,
}

fn write_result(res: Result<Vec<u8>, String>) -> i32 {
    let (code, bytes) = match res {
        Ok(bytes) => (0, bytes),
        Err(msg) => (1, msg.into_bytes()),
    };
    RESULT.with(|slot| *slot.borrow_mut() = bytes);
    code
}

/// Allocate `len` bytes inside linear WASM memory so the host can pass input buffers.
#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    if len > isize::MAX as usize {
        return std::ptr::null_mut();
    }
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// Release a buffer previously allocated by [`alloc`].
///
/// # Safety
/// `ptr` and `len` must match the exact pointer and capacity from [`alloc`].
#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len <= isize::MAX as usize {
        drop(Vec::from_raw_parts(ptr, 0, len));
    }
}

/// Return pointer to the JSON output or error string produced by the last WASM call.
#[no_mangle]
pub extern "C" fn result_ptr() -> *const u8 {
    RESULT.with(|slot| slot.borrow().as_ptr())
}

/// Return byte length of the JSON output or error string produced by the last WASM call.
#[no_mangle]
pub extern "C" fn result_len() -> usize {
    RESULT.with(|slot| slot.borrow().len())
}

fn parse_config(config: &[u8]) -> Result<VectorizeConfig, String> {
    if config.is_empty() {
        Ok(VectorizeConfig::default())
    } else {
        serde_json::from_slice(config).map_err(|e| format!("invalid config JSON: {e}"))
    }
}

fn run_vectorize(image: &[u8], config: &[u8]) -> Result<Vec<u8>, String> {
    let cfg = parse_config(config)?;
    let res = vectorize_bytes(image, &cfg).map_err(|e| e.to_string())?;
    let palette = res.colors.iter().map(|c| c.fill.to_hex()).collect();
    let out = VectorizeOutput {
        svg: res.document.svg,
        width: res.document.width,
        height: res.document.height,
        colors: res.colors.len(),
        palette,
        layers: res.document.layers.len(),
        detected_category: res.detected_category,
        timings: res.timings,
    };
    serde_json::to_vec(&out).map_err(|e| format!("serialize failed: {e}"))
}

fn run_vectorize_json(image: &[u8], config: &[u8]) -> Result<Vec<u8>, String> {
    let cfg = parse_config(config)?;
    let res = vectorize_bytes(image, &cfg).map_err(|e| e.to_string())?;
    serde_json::to_vec(&res).map_err(|e| format!("serialize failed: {e}"))
}

fn run_suggest_palettes(image: &[u8], counts_json: &[u8]) -> Result<Vec<u8>, String> {
    let counts: Vec<usize> = if counts_json.is_empty() {
        vec![4, 8, 12]
    } else {
        serde_json::from_slice(counts_json).map_err(|e| format!("invalid counts JSON: {e}"))?
    };
    let candidates =
        suggest_palette_candidates_bytes(image, &counts).map_err(|e| e.to_string())?;
    serde_json::to_vec(&candidates).map_err(|e| format!("serialize failed: {e}"))
}

/// Vectorize encoded image bytes using an optional JSON-serialized `VectorizeConfig`.
/// Returns `0` on success (`result_ptr`/`result_len` holds JSON) or `1` on error.
///
/// # Safety
/// `img`/`img_len` and `cfg`/`cfg_len` (when non-zero) must reference readable guest memory.
fn slice_from_ffi<'a>(ptr: *const u8, len: usize, label: &str) -> Result<&'a [u8], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(format!("null {label} pointer with non-zero length {len}"));
    }
    if len > isize::MAX as usize {
        return Err(format!("{label} length {len} exceeds address limit"));
    }
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

fn call_guarded(f: impl FnOnce() -> Result<Vec<u8>, String>) -> i32 {
    let res = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(_) => Err("internal panic during vectorization".to_string()),
    };
    write_result(res)
}

#[no_mangle]
pub unsafe extern "C" fn vectorize(
    img: *const u8,
    img_len: usize,
    cfg: *const u8,
    cfg_len: usize,
) -> i32 {
    call_guarded(|| {
        let image = slice_from_ffi(img, img_len, "image")?;
        let config = slice_from_ffi(cfg, cfg_len, "config")?;
        run_vectorize(image, config)
    })
}

/// Vectorize encoded image bytes and return the full `VectorizeResult` JSON matching `/v1/vectorize`.
/// Returns `0` on success (`result_ptr`/`result_len` holds JSON) or `1` on error.
///
/// # Safety
/// `img`/`img_len` and `cfg`/`cfg_len` (when non-zero) must reference readable guest memory.
#[no_mangle]
pub unsafe extern "C" fn vectorize_json(
    img: *const u8,
    img_len: usize,
    cfg: *const u8,
    cfg_len: usize,
) -> i32 {
    call_guarded(|| {
        let image = slice_from_ffi(img, img_len, "image")?;
        let config = slice_from_ffi(cfg, cfg_len, "config")?;
        run_vectorize_json(image, config)
    })
}

/// Suggest quantized color palettes for encoded image bytes.
/// Returns `0` on success (`result_ptr`/`result_len` holds JSON) or `1` on error.
///
/// # Safety
/// `img`/`img_len` and `counts`/`counts_len` (when non-zero) must reference readable guest memory.
#[no_mangle]
pub unsafe extern "C" fn suggest_palettes(
    img: *const u8,
    img_len: usize,
    counts: *const u8,
    counts_len: usize,
) -> i32 {
    call_guarded(|| {
        let image = slice_from_ffi(img, img_len, "image")?;
        let counts_json = slice_from_ffi(counts, counts_len, "counts")?;
        run_suggest_palettes(image, counts_json)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgba, RgbaImage};
    use std::io::Cursor;

    fn sample_circle_png() -> Vec<u8> {
        let mut img = RgbaImage::from_pixel(64, 64, Rgba([255, 255, 255, 255]));
        for y in 12..52 {
            for x in 12..52 {
                let dx = x as f32 + 0.5 - 32.0;
                let dy = y as f32 + 0.5 - 32.0;
                if dx * dx + dy * dy <= 16.0 * 16.0 {
                    img.put_pixel(x, y, Rgba([220, 40, 40, 255]));
                }
            }
        }
        let mut bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png).unwrap();
        bytes
    }

    #[test]
    fn wasm_ffi_vectorizes_circle_and_suggests_palettes() {
        let png = sample_circle_png();
        let cfg_json = br#"{"algorithm":"no_overlap","roundness":5}"#;
        let code = unsafe {
            vectorize(png.as_ptr(), png.len(), cfg_json.as_ptr(), cfg_json.len())
        };
        assert_eq!(code, 0);
        let out_bytes = unsafe { std::slice::from_raw_parts(result_ptr(), result_len()) };
        let parsed: serde_json::Value = serde_json::from_slice(out_bytes).unwrap();
        assert_eq!(parsed["width"], 64);
        assert_eq!(parsed["height"], 64);
        assert!(parsed["svg"].as_str().unwrap().contains("<circle"));

        let pal_code = unsafe { suggest_palettes(png.as_ptr(), png.len(), std::ptr::null(), 0) };
        assert_eq!(pal_code, 0);
        let pal_bytes = unsafe { std::slice::from_raw_parts(result_ptr(), result_len()) };
        let pal: serde_json::Value = serde_json::from_slice(pal_bytes).unwrap();
        assert_eq!(pal.as_array().unwrap().len(), 3);

        let full_code = unsafe {
            vectorize_json(png.as_ptr(), png.len(), cfg_json.as_ptr(), cfg_json.len())
        };
        assert_eq!(full_code, 0);
        let full_bytes = unsafe { std::slice::from_raw_parts(result_ptr(), result_len()) };
        let full: serde_json::Value = serde_json::from_slice(full_bytes).unwrap();
        assert_eq!(full["document"]["width"], 64);
        assert!(full["colors"].as_array().unwrap().len() >= 2);
    }

    #[test]
    fn wasm_ffi_reports_invalid_image_gracefully() {
        let bad = b"not an image";
        let code = unsafe { vectorize(bad.as_ptr(), bad.len(), std::ptr::null(), 0) };
        assert_eq!(code, 1);
        assert!(result_len() > 0);

        let png = sample_circle_png();
        let null_cfg_code = unsafe { vectorize(png.as_ptr(), png.len(), std::ptr::null(), 123) };
        assert_eq!(null_cfg_code, 1);

        let empty_pal = br#"{"custom_palette":[]}"#;
        let pal_code = unsafe {
            vectorize_json(png.as_ptr(), png.len(), empty_pal.as_ptr(), empty_pal.len())
        };
        assert_eq!(pal_code, 0);
        assert!(alloc(isize::MAX as usize + 1).is_null());
    }
}
