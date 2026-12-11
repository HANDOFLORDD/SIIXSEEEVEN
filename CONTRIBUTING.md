# Contributing to SIIXSEEEVEN

Thank you for helping improve **SIIXSEEEVEN**! Whether you contribute Rust/D3D12 optimizations, launcher UX, or benchmark numbers on 6 GB / 8 GB / 12 GB+ GPUs and 6-core–16-core CPUs, please follow these rules so every change stays fast, stable, and safe for everyone.

## Core Principles

1. **Optimize for all PCs, not one rig.** Avoid tuning solely for high-core CPUs or 8 GB+ GPUs. Keep adaptive auto-tiers clean (`6 GB VRAM Shield`, `8 GB Champion`, `12 GB+ Ultra`, RAM-scaled arena retention, and `<=12T` CPU thread safety).
2. **State shader cache impact clearly (`cache:none` vs `cache:shader`).**
   - **`cache:none`:** Runtime, pacing, VRAM, D3D12, HLE, and launcher changes. Must leave `crates/larp-shader/`, `crates/larp-gpu/src/intersect.rs`, and `crates/larp-gpu/src/shader_cache.rs` completely untouched so users never rebuild shader caches.
   - **`cache:shader`:** Compiler or replacement-shader changes must be isolated behind an env/feature flag, verified with before/after numbers, and batched intentionally.
3. **NVIDIA first, honest elsewhere.** Test and verify on NVIDIA RTX (`6 GB / 8 GB / 12 GB+`) without breaking AMD/Intel fallback safety (`LARP_HOST_FLOAT=0`, `fsr` upscaler).
4. **Zero privacy leaks & zero copyrighted assets.** Never commit `.exe`, `.dll`, `.pdb`, game files, dumps, keys, logs, saves, local usernames, or personal paths. All contributions are licensed under **GPL-3.0-or-later**.

## Required Verification Before Opening a PR

Run only the suites matching what you touched (or both for full changes):

```powershell
# Engine workspace (crates/ and apps/)
cargo test --workspace
cargo check --workspace --features diagnostics
cargo build --release -p larp

# Standalone Launcher (launcher/)
cd launcher
npm ci
npm run build
cd src-tauri
cargo test

# Privacy & clean-room source check (must report 0 hits)
.\scripts\privacy-audit.ps1
```

In your PR description, honestly report:
- Exact GPU, VRAM size, CPU/RAM, OS build, and driver version tested (or explicitly state `"unit-tested only"`).
- Before/after frame time, 1% / 0.1% lows, p95 jitter, and VRAM deltas for performance PRs.

## Community Benchmarks Welcome

Have a 6 GB RTX 2060 / 3060 Laptop, 8 GB RTX 3070 / 4060, 12 GB+ RTX 4070/4080, or a 6-core CPU? Open a **Community Hardware / Benchmark Report** issue with your **Export Anonymized Log** results — real hardware telemetry across more configurations directly shapes v1.1 tuning.
