//! Create a placeholder front-end output when Vite has not run yet (Pass 1,
//! `cargo test` on a fresh clone). Pass 2's `npm run build` replaces it.

use std::path::PathBuf;

const PLACEHOLDER: &str = "<!doctype html><html><head><meta charset=\"utf-8\"><title>SIIXSEEEVEN v1.0</title></head><body><p>SIIXSEEEVEN v1.0 front-end (Pass 1 placeholder).</p></body></html>\n";

fn main() {
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        let dist: PathBuf = PathBuf::from(manifest)
            .parent()
            .map(|root| root.join("dist"))
            .unwrap_or_default();
        let index = dist.join("index.html");
        if !index.exists() {
            let _ = std::fs::create_dir_all(&dist);
            let _ = std::fs::write(&index, PLACEHOLDER);
        }
    }
    tauri_build::build();
}
