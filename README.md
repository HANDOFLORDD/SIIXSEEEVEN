# SIIXSEEEVEN v1.0

**A low-VRAM NVIDIA RTX optimization fork of [larpcity/larp](https://github.com/larpcity/larp), wrapped in a minimal two-click Tauri v2 launcher.**

SIIXSEEEVEN runs an Xbox Series title natively on Windows from files you already own. It is a GPL-3.0 fork of the `larp` compatibility layer with a leaner GPU residency path, a tuned default profile set, a tiny pink in-game HUD, and a launcher that attaches your game, verifies its runtime DLLs and starts it in two clicks.

> **NVIDIA first, honest elsewhere.** v1.0 is built, tuned and verified on NVIDIA RTX cards — **6 GB, 8 GB and 12 GB+**. On AMD and Intel it runs in a clearly labelled untested safe mode (FSR 3.1 upscaling, NVIDIA-only shader paths disabled). Nothing is blocked, but those numbers below are RTX numbers.

**This repository contains no game files, no game assets, no saves and no proprietary vendor DLLs.** You supply your own copy of the title. SIIXSEEEVEN is not affiliated with or endorsed by the title's developer or publisher.

---

## Headline numbers — RTX 3070 8 GB, 1080p DLSS Quality

Measured on a Ryzen 7 7800X3D / RTX 3070 8 GB / 32 GB DDR5 machine over 45 gameplay windows (~229 s, 6,714 frames), 1920×1080 output from a 1280×720 render, DLSS Quality, sharpening 0.4, FSR 2× frame generation, Reflex boost, 2700 MB stream budget.

| Metric | Result |
| --- | ---: |
| Native median FPS | **29.4 fps** |
| Displayed FPS with FSR 2× FG | **~58.8 fps** |
| 1% / 0.1% low | **25.2 / 20.7 fps** |
| FPS coefficient of variation | **6.0%** |
| FPS interquartile range | **1.4 fps** |
| Median frame-to-frame jitter | **0.7 ms** |
| Host / mip / FG pipeline stalls | **0.0 ms** (0 ms/min) |
| Frame time p99 | 39.7 ms |
| Hitches over 250 ms | 0 |
| GPU busy | 100% |
| Peak VRAM | **5.3 GB** (5,335 MB peak / 5,319 MB median) |

Peak residency of **5.3 GB** is roughly **1.6 GB leaner than the VODKA v0.5.4 baseline** this build was tuned against on the same card and route. That headroom is what lets the launcher fit **6 GB RTX cards** through the automatic **6 GB VRAM Shield** profile instead of falling back to system memory.

---

## Highlights

- **Two-click launch.** Attach `game_scarlett_master.exe` (or its folder), press **Setup & Play**. The launcher does the rest.
- **Auto-tuned VRAM profiles.** The card is probed once and the stream budget follows the tier:

  | Detected VRAM | Profile | Stream budget |
  | --- | --- | --- |
  | 6 GB | VRAM Shield | 2100 MB |
  | 8 GB | 8 GB Champion | 2700 MB |
  | 12 GB+ | 12 GB+ Ultra | 3600 MB |

- **SHA-256 pinned runtimes, downloaded once.** Missing DLLs come from official signed upstream releases and are verified before install: **Direct3D 12 Agility SDK 1.620.2**, **AMD FidelityFX SDK 2.4.0 (FSR 3.1.6)**, **NVIDIA DLSS 310.9.16**, **SDL3 3.4.20** (DualSense / DualShock 4 triggers and rumble; XInput needs nothing). After the first setup the launcher makes no network call at all.
- **Clean gameplay by default.** Zero X-Ray telemetry, zero `LARP_CARD_TIMES` overhead, no debug spam — the smoothness numbers above are the shipping configuration.
- **`F9` minimal pink HUD.** A single pill with FPS, frame generation, frame time, 1% low and VRAM in use. Press again for the larger panel, once more to hide it. Costs nothing on the frame thread while hidden.
- **`F10` in-game menu.** Resolution, upscaler, quality, frame generation (including **MVFG 3×/4×** and up to 6× for anyone who wants higher multipliers), sharpening, display mode, no-tearing, prompts, controller settings, and settings import/export as one `.ini`.
- **Save backups and shareable logs.** **Backup Saves** copies the profile's storage tree to `data\backups\saves-YYYYMMDD-HHMMSS` without leaving the launcher. **Export Anonymized Log** strips your account path, user name, computer name and game folder before writing a copy.
- **Quiet, portable by default.** Portable mode keeps `data\`, `cache\`, `logs\` and the config beside the executable. Close the window while playing and the launcher gets out of the way; it returns when the game exits.
- **No telemetry.** Nothing is uploaded, ever. The only network access is the one-time, hash-verified runtime download.

---

## Quickstart

1. **Download and extract** `SIIXSEEEVEN-v1.0-win64.zip` from the [latest release](../../releases/latest). Keep the whole folder together — `SIIXSEEEVEN.exe` reads `bin\larp.exe` and `bin\shader-replace\` beside itself.
2. **Run `SIIXSEEEVEN.exe`**, attach `game_scarlett_master.exe` or the folder that contains it, then press **Setup & Play**.

On the first run the launcher checks its runtimes, downloads anything missing (Agility SDK, FSR, DLSS on GeForce, SDL3), verifies each file against a pinned SHA-256, and starts the game. The first two steps never need repeating.

**In game:** `F9` for the HUD, `F10` for the settings menu. Everything the launcher sets is also editable there, and the launcher picks the changes back up.

### If something goes wrong

| Symptom | Fix |
| --- | --- |
| `bin\larp.exe is missing` | Extract the whole archive, not just the `.exe`. |
| `The runtimes are not ready yet` | Press **Setup Runtimes & Play** and stay online for the one-time download. |
| Game exits immediately | Install the Microsoft Visual C++ 2015–2022 x64 runtime, then **Re-verify Runtimes**. |
| Crash banner | It names the likely cause. **Export Anonymized Log** produces a file that is safe to share. |

---

## Requirements

- Windows 10 22H2 or Windows 11, x64.
- An NVIDIA RTX GPU with 6 GB or more VRAM for the intended experience. AMD and Intel run in untested safe mode (FSR 3.1 path, NVIDIA-only shader flags off).
- Your own legally obtained copy of the game files.
- ~22 MB for the launcher, plus the runtime DLLs on first setup.
- WebView2 (already present on current Windows 10/11).

---

## Building from source

The engine is a plain Rust workspace; the launcher is a separate Cargo + npm project under `launcher/`.

```powershell
# Engine (bin/larp.exe)
cargo build --release -p larp

# Launcher UI + Tauri shell
cd launcher
npm install
npm run tauri -- build --no-bundle
```

The launcher expects `bin\larp.exe` and `bin\shader-replace\` next to its executable, so a release build is always a folder, never a lone `.exe`.

---

## License and credits

SIIXSEEEVEN v1.0 is free software under the **GNU General Public License v3.0 or later**. See [LICENSE](LICENSE) for the full text. Because it is a fork, the same GPL-3.0 obligations apply to redistributed builds — source included, no additional restrictions.

Built on the work of:

- **[larpcity/larp](https://github.com/larpcity/larp)** — the compatibility layer this fork is based on, and its upstream contributors.
- **[skuza-oss/vodka](https://github.com/skuza-oss/vodka)** — portable-first launcher patterns and the performance baseline this fork was tuned against.
- **[Marvisak/VIctory](https://github.com/Marvisak/VIctory)** — the lineage the upstream layer descends from.
- **Microsoft** — Direct3D 12 Agility SDK and Windows.
- **AMD** — FidelityFX SDK and FSR.
- **NVIDIA** — DLSS and Reflex.
- **SDL3** — controller support.

No game files, game assets, saves, or proprietary vendor DLLs are included in this repository or in the release archive. Runtime DLLs are downloaded from their official upstream publishers and verified by SHA-256 before use.

---

## Verification

Every release is gated on more than a successful compile:

- `cargo test --workspace` — green across the engine workspace.
- `cargo test` in `launcher/src-tauri` — 93 tests, 0 failures, 0 warnings.
- `npm run build` — clean `tsc --noEmit` + Vite production build.
- Automated privacy audit — 22 checks, 0 privacy hits, 0 forbidden files in the package, plus a clean-room extraction that runs `SIIXSEEEVEN.exe --self-check` and `bin\larp.exe --help` from a fresh temp folder.
- Packaged GUI smoke test — all three launcher tabs, live window, WebView2 child process.

Release assets ship with `SHA256SUMS.txt`; verify the archive before running it.

---

*The original upstream `larp` documentation is preserved at [docs/upstream-larp-readme.md](docs/upstream-larp-readme.md).*
