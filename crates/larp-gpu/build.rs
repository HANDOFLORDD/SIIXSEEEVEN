//! Compiles D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for
//! `src/texheap.rs`, and NVSharpen's SM 6.2 half-precision variants (`src/nis/`) with
//! `dxc.exe`, for `src/sharpen.rs`. Only a Windows target has D3D12.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(nis_fp16_dxil)");
    println!("cargo:rerun-if-changed=d3d12ma");
    // The directory line covers files added or removed; these name the files
    // compiled below and the header both of them include, so an edit of one
    // reruns the build even where a directory timestamp would not.
    println!("cargo:rerun-if-changed=d3d12ma/D3D12MemAlloc.cpp");
    println!("cargo:rerun-if-changed=d3d12ma/D3D12MemAlloc.h");
    println!("cargo:rerun-if-changed=d3d12ma/shim.cpp");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include("d3d12ma")
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp")
        .warnings(false)
        .compile("larp_d3d12ma");
    sharpen_fp16();
}

/// Compiles NVSharpen twice with `dxc.exe` (SDR and linear HDR), as SM 6.2
/// shaders that use 16-bit types, into `OUT_DIR`; `src/sharpen.rs` includes
/// them when `cfg(nis_fp16_dxil)` is set. A host without `dxc.exe` (or a
/// compile that fails) only draws a warning: NVSharpen is then built by
/// `D3DCompile` for `cs_5_1` at run time, as it was before.
fn sharpen_fp16() {
    println!("cargo:rerun-if-changed=src/nis");
    println!("cargo:rerun-if-env-changed=DXC");
    let Some(dxc) = find_dxc() else {
        println!(
            "cargo:warning=dxc.exe was not found (DXC, PATH, or the Windows Kits); \
             NVSharpen will be compiled for cs_5_1 at run time"
        );
        return;
    };
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    // (file, NIS_HDR_MODE, NIS_CLAMP_OUTPUT)
    let shaders = [("nis_sharpen_sdr_fp16.dxil", "0", "1"), ("nis_sharpen_hdr_fp16.dxil", "1", "0")];
    for (name, hdr_mode, clamp) in shaders {
        let target = out.join(name);
        let _ = std::fs::remove_file(&target);
        let result = Command::new(&dxc)
            .args(["-nologo", "-T", "cs_6_2", "-E", "main", "-enable-16bit-types", "-O3"])
            .args([
                "-DNIS_SCALER=0",
                "-DNIS_BLOCK_WIDTH=32",
                "-DNIS_BLOCK_HEIGHT=32",
                "-DNIS_THREAD_GROUP_SIZE=128",
                "-DNIS_HLSL_6_2=1",
                "-DNIS_USE_HALF_PRECISION=1",
            ])
            .arg(format!("-DNIS_HDR_MODE={hdr_mode}"))
            .arg(format!("-DNIS_CLAMP_OUTPUT={clamp}"))
            .args(["-I", "src/nis", "src/nis/NIS_Main.hlsl", "-Fo"])
            .arg(&target)
            .output();
        let made = match &result {
            Ok(result) if result.status.success() => target.metadata().is_ok_and(|m| m.len() > 0),
            _ => false,
        };
        if !made {
            let why = match result {
                Ok(result) => format!(
                    "{}: {}",
                    result.status,
                    String::from_utf8_lossy(&result.stderr).replace(['\r', '\n'], " ")
                ),
                Err(e) => format!("could not run it ({e})"),
            };
            println!(
                "cargo:warning=dxc.exe could not compile {name} ({why}); \
                 NVSharpen will be compiled for cs_5_1 at run time"
            );
            return;
        }
    }
    println!("cargo:rustc-cfg=nis_fp16_dxil");
}

/// `dxc.exe` from `DXC`, then `PATH`, then the newest Windows 10 SDK's x64
/// folder (10.0.26100.0 is on this host).
fn find_dxc() -> Option<PathBuf> {
    if let Some(given) = std::env::var_os("DXC") {
        let given = PathBuf::from(given);
        if given.is_file() {
            return Some(given);
        }
    }
    if let Some(found) = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|path| std::env::split_paths(&path).collect::<Vec<_>>())
        .map(|dir| dir.join("dxc.exe"))
        .find(|candidate| candidate.is_file())
    {
        return Some(found);
    }
    let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(kits)
        .ok()?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    versions.sort_by_key(|path| version(path));
    versions
        .into_iter()
        .rev()
        .map(|dir| dir.join("x64").join("dxc.exe"))
        .find(|candidate| candidate.is_file())
}

/// A Windows SDK folder's version (`10.0.26100.0`), by its numbers, so that
/// the newest sorts last.
fn version(path: &Path) -> [u32; 4] {
    let mut numbers = [0u32; 4];
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return numbers;
    };
    for (number, part) in numbers.iter_mut().zip(name.split('.')) {
        *number = part.parse().unwrap_or(0);
    }
    numbers
}
