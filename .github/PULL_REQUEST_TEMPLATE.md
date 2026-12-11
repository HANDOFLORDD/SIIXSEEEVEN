## Summary
<!-- Briefly explain what this PR fixes or improves and link any related issue(s), e.g. Fixes #123 -->

## Shader / Pipeline Cache Impact (`cache:none` vs `cache:shader`)
<!-- Check ONE — required so we keep zero-recompile releases separate from shader rebuilds -->
- [ ] **`cache:none` (Preferred)** — 0 bytes changed in `crates/larp-shader/`, `crates/larp-gpu/src/intersect.rs`, `crates/larp-gpu/src/shader_cache.rs`, or `shaders/`
- [ ] **`cache:shader` (Partial / Full)** — modifies shader translation or replacement shaders (state whether behind an opt-in env flag)

## Cross-Hardware Compatibility (Every PC, Not Just One Rig)
- [ ] Does not degrade **6 GB**, **8 GB**, or **12 GB+** VRAM tiers
- [ ] Safe on both **<= 12-thread (6C)** and **> 12-thread** CPUs (`LARP_MMCSS_RELAY`, `LARP_ARENA_KEEP`)
- [ ] Preserves AMD/Intel untested safe-mode guardrails (`LARP_HOST_FLOAT=0` when non-NVIDIA)

## Before / After Evidence
- **Measured impact:** *(Native FPS, Heavy-Driving ms/1k, 1% / 0.1% lows, p95 jitter, VRAM MB — or state `"unit-tested / docs / UI only"`)*
- **Hardware tested on:** *(GPU, VRAM, CPU, RAM, NVIDIA driver, OS)*

## Verification Checklist
- [ ] Focused on **one** clear change (no unrelated rewrites)
- [ ] Relevant tests pass (`cargo test --workspace` and/or `launcher` `npm run build` + `cargo test`)
- [ ] `.\scripts\privacy-audit.ps1` passes (`0` private paths / `0` forbidden files)
- [ ] No binaries (`.exe`, `.dll`, `.pdb`), game files, keys, saves, or personal logs committed
