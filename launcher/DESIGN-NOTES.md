# SIIXSEEEVEN v1.0 launcher — design notes (Pass 1)

Read-only research behind the backend. The engine is frozen at tag
`siixseeeven-v1.0` (`46c16d97`); the launcher is a standalone Cargo/npm project
under `launcher/` and is not a member of the engine workspace.

## Sources inspected

| Source | Snapshot | What it contributes |
| --- | --- | --- |
| `skuza-oss/vodka` (`launcher/src-tauri/src/{hardware,runtimes,pcsetup,process,settings,config}.rs`) | `901ec6ca` | Portable-first paths, DXGI adapter probe, SHA-256 pinned runtime downloads with atomic installs, log streaming, line-preserving `settings.ini` edits |
| `larpcity/larp` upstream (`apps/larp/src/main.rs`, `crates/larp-core/src/config.rs`, `crates/larp-game/src/settings.rs`, `docs/`) | `948acdd9` | The exact engine contract: `run <exe> --execute --console <profile> --stream-budget <mb> -- -skipToIIS`, `LARP_*`/`MIMALLOC_*` knobs, `settings.ini` spellings, `LARP_CACHE_DIR` / `LARP_DATA_DIR` / `LARP_DLSS_PATH` / `LARP_FSR_PATH` / `LARP_SDL_PATH`, username-scrubbed log export |
| `Androtim/MiniXS` (`MiniXS-Launcher`, setup docs) | `8a58d63b` | Low-VRAM ergonomics: VRAM-aware presets, runtime layout (`D3D12\`, `dlss\`, `fsr\`), sanitized `play-*.log` bundles, one-click runtime management |
| `iceboerg00/larp-amd` | `6b5c936a` | AMD-specific hazards and safe defaults, “one button back to the defaults”, frame-generation pacing guidance, honest per-vendor advice instead of a single blanket preset |
| `DelusionalWizard/Delusion` (community launcher, ~354★) | `main` | Split 8 GB vs 10 GB+ packages, first-run runtime downloader, GPU/launch repair tool for wrong-adapter (`0x887A0004`) and device-lost crashes, shader-cache transfer |
| `VGLALALA/ReVictory-RDNA3` (community launcher, ~349★) | `main` | Single-package first-start bootstrap, vendor-specific tuning published with measured evidence, launcher-owned cache/save layout |
| `dexifried/cnf-launcher` | `main` | Depth-capped first-run game search, hash-verified updates, plain-English crash explanations with one-click fixes |

## Patterns adopted in SIIXSEEEVEN v1.0

1. **Portable-first, read-only fallback.** State lives beside the executable
   (`data\`, `cache\`, `logs\`, `runtime\`, `siixseeeven.json`); when that folder
   is not writable, mutable state moves to `%LOCALAPPDATA%\SIIXSEEEVEN` while
   `bin\larp.exe` and `bin\shader-replace\` keep being read from the app folder.
   The writability probe is a create/delete of one tiny file, never an ACL query.
2. **One pure tuner, heavily tested.** `compute_launch_plan` derives the tier
   (6 GB / 8 GB / 12 GB+), stream budget, mip budgets, RT kept limit, RAM arena
   and MMCSS relay, then the vendor-specific compiler flags. No I/O, no clock,
   no environment reads: the whole matrix is unit-tested with synthetic PCs.
3. **NVIDIA-first, honest elsewhere.** The v1.0 tuning is verified on RTX cards.
   Non-NVIDIA GPUs get FSR 3.1, Reflex off and the NVIDIA-only shader flags off,
   plus a non-blocking “untested safe mode” banner. Nothing is marketed as
   “AMD-optimised”, matching the rule learned from `larp-amd`.
4. **Pinned runtimes, offline-first.** Agility SDK 1.620.2 (NuGet), FidelityFX
   signed binaries (FSR 3.1.6), DLSS and SDL3 are fetched only when a required
   DLL is absent, checked against pinned SHA-256 values and renamed into place.
   Existing PE files skip the network entirely. URLs and hashes were verified
   live while writing this pass.
5. **Engine contract, not guesses.** The launcher invokes `larp.exe` with the
   documented CLI and environment; `settings.ini` is edited line-by-line so
   comments, unknown keys and CRLF survive. Inherited `LARP_*`/`MIMALLOC_*`
   variables are removed before the plan's values are applied.
6. **Boring, explainable diagnostics.** `play.log` rotates to `play.prev.log`,
   warm-up/pipeline progress becomes structured UI events, and the Crash Doctor
   maps the exit code and the last log lines to a plain cause and a one-click
   action (install VC++, re-verify runtimes, update driver, free memory/disk).
7. **Privacy as a code path, not a promise.** Exported logs run through a
   single-pass redactor for profile, username, computer name, game folder and
   game executable. The Rust sources, tests and design notes contain no local
   paths; the headless `--self-check` reports hardware, plan and readiness
   without printing paths.

## Deliberate non-goals (Pass 1)

- No UI beyond the Tauri window shell; Pass 2 builds the two-click frontend.
- No packaging, no release ZIP, no bundled proprietary binaries; Pass 2 stages
  the release and the automated privacy audit.
- No engine changes of any kind: `git diff --stat siixseeeven-v1.0..HEAD -- crates/ apps/` stays empty.
