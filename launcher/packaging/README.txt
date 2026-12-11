SIIXSEEEVEN v1.0
================

A minimal, two-click launcher for the larp runtime. Keep every file in this
folder together: SIIXSEEEVEN.exe reads bin\larp.exe and bin\shader-replace\
beside itself.

Quick start
-----------

1. Double-click SIIXSEEEVEN.exe.
2. Attach game_scarlett_master.exe, or the folder that contains it.
3. Press PLAY. Missing runtime DLLs are downloaded once, checked against
   pinned SHA-256 values, and then the game starts.

The launcher works fully offline after the first setup. If every required DLL
is already present it makes no network call at all.

Auto-tuned profiles
-------------------

The VRAM tier is chosen from the card it finds:

  6 GB    VRAM Shield      stream budget 2100 MB
  8 GB    8 GB Champion    stream budget 2700 MB
  12 GB+  12 GB+ Ultra     stream budget 3600 MB

SIIXSEEEVEN v1.0 is built, tuned and verified on NVIDIA RTX GPUs. Other GPUs
run in an honest untested safe mode (FSR 3.1, NVIDIA-only shader flags off)
and the window says so.

In-game HUD
-----------

Press F9 while playing for a minimal pill: frame rate, frame generation,
frame time, 1% low and the card's memory in use. Press F9 again for the larger
panel, once more to hide it. The HUD costs nothing on the frame thread while
it is hidden.

Troubleshooting
---------------

- "bin\larp.exe is missing": extract the whole archive, not only the .exe.
- "The runtimes are not ready yet": press Setup Runtimes & Play and keep the
  connection up for the one-time download.
- A crash banner names the likely cause. Export Anonymized Log writes a copy
  with your profile path, user name, computer name and game folder removed --
  safe to share.
- If the game exits immediately, install the Microsoft Visual C++ 2015-2022
  x64 runtime, then press Re-verify Runtimes.

No game files, saves, shader caches or proprietary vendor DLLs are included in
this archive. SIIXSEEEVEN is free software under the GPL-3.0-or-later; see
LICENSE and THIRD-PARTY-NOTICES.txt.
