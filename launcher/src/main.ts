// SIIXSEEEVEN v1.0 — the cockpit around the Rust backend.
//
// Every value the window shows comes from a Tauri command; tiers, downloads,
// settings and redaction stay in Rust. This file renders state, forwards the
// user's choices, and keeps the shell feeling like one instrument.

import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open } from "@tauri-apps/plugin-dialog";

import {
  api,
  baseName,
  vramGb,
  type ConsoleProfile,
  type CrashDiagnosis,
  type DownloadProgress,
  type FrameGen,
  type GameEvent,
  type HardwareInfo,
  type LaunchPlan,
  type Prompts,
  type Resolution,
  type RuntimeStatus,
  type Tier,
  type Upscaler,
  type UpscalerMode,
  type UserConfig,
} from "./api";

// ---------------------------------------------------------------------------
// Small helpers

function el<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`the window is missing #${id}`);
  return found as T;
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function show(node: HTMLElement, visible: boolean): void {
  node.classList.toggle("hidden", !visible);
}

function text(node: HTMLElement, value: string): void {
  node.textContent = value;
}

type Tab = "play" | "tuning" | "system";

const TAB_PANELS: Record<Tab, string> = {
  play: "tab-play",
  tuning: "tab-tuning",
  system: "tab-system",
};

const TIER_LABELS: Record<Tier, string> = {
  "compact-6gb": "6 GB SHIELD",
  "champion-8gb": "8 GB CHAMPION",
  "ultra-12gb-plus": "12 GB+ ULTRA",
};

function resolutionLabel(value: Resolution): string {
  return value === "native" ? "Native" : value;
}

function upscalerLabel(value: Upscaler): string {
  if (value === "dlss") return "DLSS";
  if (value === "fsr") return "FSR 3.1";
  return "Off";
}

function modeLabel(value: UpscalerMode): string {
  switch (value) {
    case "performance":
      return "Perf";
    case "balanced":
      return "Balanced";
    case "quality":
      return "Quality";
    case "dlaa":
      return "DLAA";
  }
  return "";
}

function frameGenLabel(value: FrameGen): string {
  return value === "fsr" ? "2x FSR" : "Off";
}

// ---------------------------------------------------------------------------
// State

let hardware: HardwareInfo | null = null;
let config: UserConfig | null = null;
let plan: LaunchPlan | null = null;
let runtime: RuntimeStatus | null = null;
let runningPid: number | null = null;
let detected: string | null = null;
let gameWarnings: string[] = [];
let crash: CrashDiagnosis | null = null;
let busy = false;

let clock: number | undefined;
let runningSince: number | null = null;
let toastTimer: number | undefined;

// ---------------------------------------------------------------------------
// Elements

const $hwGpu = el("hw-gpu");
const $hwVram = el("hw-vram");
const $hwCpu = el("hw-cpu");
const $hwRam = el("hw-ram");
const $tierChip = el("tier-chip");

const $gameAttached = el("game-attached");
const $gameEmpty = el("game-empty");
const $gameName = el("game-name");
const $detectedBtn = el<HTMLButtonElement>("detected-btn");
const $detectedName = el("detected-name");
const $attachExe = el<HTMLButtonElement>("attach-exe");
const $attachFolder = el<HTMLButtonElement>("attach-folder");
const $changeGame = el<HTMLButtonElement>("change-game");

const $banners = el("banners");
const $tileDisplay = el("tile-display");
const $tileDisplayNote = el("tile-display-note");
const $tileFramegen = el("tile-framegen");
const $tileFramegenNote = el("tile-framegen-note");
const $tileVram = el("tile-vram");
const $tileVramNote = el("tile-vram-note");
const $tileRuntimes = el("tile-runtimes");
const $tileRuntimesNote = el("tile-runtimes-note");

const $status = el("status");
const $play = el<HTMLButtonElement>("play");
const $stop = el<HTMLButtonElement>("stop");
const $elapsed = el("elapsed");
const $progress = el("progress");
const $bar = el("bar");

const $segList = el("seg-list");
const $sharpen = el<HTMLInputElement>("sharpen");
const $sharpenValue = el<HTMLOutputElement>("sharpen-value");
const $reset = el<HTMLButtonElement>("reset");
const $profileNote = el("profile-note");

const $runtimeList = el("runtime-list");
const $verifyRuntimes = el<HTMLButtonElement>("verify-runtimes");
const $openSaves = el<HTMLButtonElement>("open-saves");
const $backupSaves = el<HTMLButtonElement>("backup-saves");
const $openLogs = el<HTMLButtonElement>("open-logs");
const $exportLog = el<HTMLButtonElement>("export-log");
const $clearCache = el<HTMLButtonElement>("clear-cache");
const $clearConfirm = el("clear-confirm");
const $clearYes = el<HTMLButtonElement>("clear-yes");
const $clearNo = el<HTMLButtonElement>("clear-no");
const $preview = el<HTMLDetailsElement>("preview");
const $previewCount = el("preview-count");
const $previewCommand = el("preview-command");
const $previewEnv = el("preview-env");

const $toast = el("toast");

const $navItems = Array.from(document.querySelectorAll<HTMLButtonElement>(".nav-item"));
const $tabPanels = Array.from(document.querySelectorAll<HTMLElement>(".tab-panel"));
const $gotoButtons = Array.from(document.querySelectorAll<HTMLElement>("[data-goto]"));

// ---------------------------------------------------------------------------
// Navigation

function setTab(tab: Tab): void {
  for (const item of $navItems) {
    const active = item.dataset.tab === tab;
    item.classList.toggle("active", active);
    item.setAttribute("aria-current", active ? "page" : "false");
  }
  for (const panel of $tabPanels) {
    panel.classList.toggle("hidden", panel.id !== TAB_PANELS[tab]);
  }
  if (tab === "system") void loadPreview();
}

// ---------------------------------------------------------------------------
// Rendering

function renderHardware(): void {
  if (!hardware) return;
  text($hwGpu, hardware.gpuName || "Unknown GPU");
  text($hwVram, hardware.vramMb > 0 ? vramGb(hardware) : "unknown");
  text($hwCpu, `${hardware.cpuThreads} threads`);
  text($hwRam, hardware.systemRamGb > 0 ? `${hardware.systemRamGb} GB` : "unknown");
  text($tierChip, plan ? TIER_LABELS[plan.tier] : "AUTO PROFILE");
}

function renderGame(): void {
  const attached = config?.game_exe ?? null;
  if (attached) {
    text($gameName, baseName(attached));
    show($gameAttached, true);
    show($gameEmpty, false);
  } else {
    show($gameAttached, false);
    show($gameEmpty, true);
  }
  if (detected && !attached) {
    text($detectedName, baseName(detected));
    show($detectedBtn, true);
  } else {
    show($detectedBtn, false);
  }
}

function banner(value: string): HTMLElement {
  const node = document.createElement("div");
  node.className = "banner";
  const mark = document.createElement("span");
  mark.className = "banner-mark";
  mark.textContent = "!";
  const line = document.createElement("p");
  line.textContent = value;
  node.append(mark, line);
  return node;
}

function crashActionLabel(action: CrashDiagnosis["action"]): string {
  switch (action) {
    case "openLogs":
      return "Open Logs";
    case "verifyGame":
      return "Change Game File";
    case "provisionRuntimes":
    case "installVcRuntime":
    case "updateDriver":
    case "freeMemory":
    case "freeDisk":
      return "Re-verify Runtimes";
  }
  return "Re-verify Runtimes";
}

function crashBanner(diagnosis: CrashDiagnosis): HTMLElement {
  const node = document.createElement("div");
  node.className = "banner crash";

  const head = document.createElement("div");
  head.className = "banner-head";
  const mark = document.createElement("span");
  mark.className = "banner-mark";
  mark.textContent = "!";
  const title = document.createElement("strong");
  title.textContent = diagnosis.title;
  const dismiss = document.createElement("button");
  dismiss.type = "button";
  dismiss.className = "ghost-btn";
  dismiss.textContent = "Dismiss";
  dismiss.addEventListener("click", hideCrash);
  head.append(mark, title, dismiss);

  const cause = document.createElement("p");
  cause.textContent = diagnosis.cause;
  const fix = document.createElement("p");
  fix.className = "banner-fix";
  fix.textContent = diagnosis.fix;

  const actions = document.createElement("div");
  actions.className = "banner-actions";
  const primary = document.createElement("button");
  primary.type = "button";
  primary.className = "ghost-btn";
  primary.textContent = crashActionLabel(diagnosis.action);
  primary.addEventListener("click", () => void runCrashAction());
  const exportButton = document.createElement("button");
  exportButton.type = "button";
  exportButton.className = "ghost-btn";
  exportButton.textContent = "Export Anonymized Log";
  exportButton.addEventListener("click", () => void exportLog());
  actions.append(primary, exportButton);

  node.append(head, cause, fix, actions);
  return node;
}

function renderBanners(): void {
  const nodes: HTMLElement[] = [];
  if (crash) nodes.push(crashBanner(crash));
  if (gameWarnings.length > 0) nodes.push(banner(gameWarnings.join(" ")));
  if (plan?.experimentalGpuWarning) nodes.push(banner(plan.experimentalGpuWarning));
  for (const note of plan?.notes ?? []) nodes.push(banner(note));
  if (runtime?.shaderReplace.warning) nodes.push(banner(runtime.shaderReplace.warning));
  $banners.replaceChildren(...nodes);
}

function runtimeCounts(): { ready: number; total: number } {
  if (!runtime) return { ready: 0, total: 0 };
  const shaderReady = runtime.shaderReplace.present && runtime.shaderReplace.dxilCount > 0;
  const total = runtime.packages.length + 1;
  const ready = runtime.packages.filter((pkg) => pkg.ready).length + (shaderReady ? 1 : 0);
  return { ready, total };
}

function renderTiles(): void {
  if (!plan) return;
  const upscaler = upscalerLabel(plan.upscaler);
  const mode = modeLabel(plan.upscalerMode);
  text($tileDisplay, `${resolutionLabel(plan.resolution)} · ${upscaler}`);
  text(
    $tileDisplayNote,
    plan.upscaler === "off" ? "Upscaling off" : `${mode} · ${plan.upscaler === "dlss" ? "NVIDIA" : "AMD"} path`,
  );

  text($tileFramegen, frameGenLabel(plan.frameGen));
  text($tileFramegenNote, plan.frameGen === "fsr" ? "Generated frames on" : "Native frames only");

  text($tileVram, TIER_LABELS[plan.tier]);
  text($tileVramNote, `Stream ${plan.streamBudgetMb} MB`);

  const counts = runtimeCounts();
  text($tileRuntimes, `${counts.ready}/${counts.total} Ready`);
  text(
    $tileRuntimesNote,
    runtime === null
      ? "Checking packages…"
      : runtime.ready
        ? "All required packages verified"
        : "Setup required",
  );
  const runtimeTile = $tileRuntimes.closest<HTMLElement>(".tile");
  runtimeTile?.classList.toggle("tone-ok", runtime !== null && counts.ready === counts.total);
  runtimeTile?.classList.toggle("tone-warn", runtime !== null && counts.ready !== counts.total);
}

function renderPlayActions(): void {
  const attached = config?.game_exe != null;
  const running = runningPid !== null;
  const needsSetup = runtime !== null && !runtime.ready;

  if (running) {
    show($play, false);
    show($stop, true);
    $stop.disabled = busy;
  } else {
    show($stop, false);
    show($play, true);
    text($play, busy ? "Working…" : needsSetup ? "Setup & Play" : "PLAY");
    $play.disabled = !attached || busy;
  }
}

function setStatus(value: string): void {
  text($status, value);
}

function setProgress(percent: number | null): void {
  if (percent === null) {
    show($progress, false);
    $bar.style.width = "0%";
    $progress.removeAttribute("aria-valuenow");
    return;
  }
  const clamped = Math.max(0, Math.min(100, Math.round(percent)));
  show($progress, true);
  $bar.style.width = `${clamped}%`;
  $progress.setAttribute("aria-valuenow", String(clamped));
}

function toast(value: string, isError = false): void {
  text($toast, value);
  $toast.classList.toggle("error", isError);
  show($toast, true);
  if (toastTimer !== undefined) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => show($toast, false), 6000);
}

function updateElapsed(): void {
  if (runningSince === null) {
    text($elapsed, "0:00");
    return;
  }
  const seconds = Math.max(0, Math.floor((Date.now() - runningSince) / 1000));
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const rest = seconds % 60;
  text(
    $elapsed,
    hours > 0
      ? `${hours}:${String(minutes).padStart(2, "0")}:${String(rest).padStart(2, "0")}`
      : `${minutes}:${String(rest).padStart(2, "0")}`,
  );
}

function beginClock(): void {
  if (runningSince === null) runningSince = Date.now();
  updateElapsed();
  if (clock !== undefined) window.clearInterval(clock);
  clock = window.setInterval(updateElapsed, 1000);
}

function endClock(): void {
  if (clock !== undefined) {
    window.clearInterval(clock);
    clock = undefined;
  }
  runningSince = null;
  text($elapsed, "0:00");
}

// ---------------------------------------------------------------------------
// Tuning segments

type SettingField =
  | "resolution"
  | "upscaler"
  | "upscaler_mode"
  | "frame_gen"
  | "console_profile"
  | "prompts"
  | "borderless"
  | "no_tearing"
  | "minimize_on_launch";

interface SettingSpec {
  field: SettingField;
  label: string;
  options: [value: string, label: string][];
}

const SETTINGS: SettingSpec[] = [
  {
    field: "resolution",
    label: "Resolution",
    options: [
      ["1080p", "1080p"],
      ["1440p", "1440p"],
      ["native", "Native"],
    ],
  },
  {
    field: "upscaler",
    label: "Upscaler",
    options: [
      ["dlss", "DLSS"],
      ["fsr", "FSR"],
      ["off", "Off"],
    ],
  },
  {
    field: "upscaler_mode",
    label: "Quality",
    options: [
      ["performance", "Perf"],
      ["balanced", "Balanced"],
      ["quality", "Quality"],
      ["dlaa", "DLAA"],
    ],
  },
  {
    field: "frame_gen",
    label: "Frame Gen",
    options: [
      ["fsr", "2x FSR"],
      ["off", "Off"],
    ],
  },
  {
    field: "console_profile",
    label: "Console",
    options: [
      ["series-s", "Series S"],
      ["series-x", "Series X"],
    ],
  },
  {
    field: "prompts",
    label: "Prompts",
    options: [
      ["auto", "Auto"],
      ["xbox", "Xbox"],
      ["playstation", "PS"],
    ],
  },
  {
    field: "borderless",
    label: "Display",
    options: [
      ["borderless", "Borderless"],
      ["windowed", "Windowed"],
    ],
  },
  {
    field: "no_tearing",
    label: "No-Tearing",
    options: [
      ["on", "On"],
      ["off", "Off"],
    ],
  },
  {
    field: "minimize_on_launch",
    label: "Auto-Minimize",
    options: [
      ["on", "On"],
      ["off", "Off"],
    ],
  },
];

let settingsBuilt = false;

function buildSettings(): void {
  const nodes = SETTINGS.map((spec) => {
    const group = document.createElement("div");
    group.className = "seg-group";

    const label = document.createElement("span");
    label.className = "seg-label";
    label.textContent = spec.label;

    const seg = document.createElement("div");
    seg.className = "seg";
    seg.dataset.field = spec.field;
    seg.setAttribute("role", "group");
    seg.setAttribute("aria-label", spec.label);

    for (const [value, caption] of spec.options) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "seg-btn";
      button.dataset.value = value;
      button.textContent = caption;
      seg.append(button);
    }

    group.append(label, seg);
    return group;
  });
  $segList.replaceChildren(...nodes);
  settingsBuilt = true;
}

function currentSetting(field: SettingField): string {
  if (!config) return "";
  switch (field) {
    case "resolution":
      return plan?.resolution ?? config.resolution ?? "";
    case "upscaler":
      return plan?.upscaler ?? config.upscaler ?? "";
    case "upscaler_mode":
      return plan?.upscalerMode ?? config.upscaler_mode ?? "";
    case "frame_gen":
      return plan?.frameGen ?? config.frame_gen ?? "";
    case "console_profile":
      return plan?.consoleProfile ?? config.console_profile ?? "";
    case "prompts":
      return config.prompts ?? "auto";
    case "borderless":
      return (config.borderless ?? true) ? "borderless" : "windowed";
    case "no_tearing":
      return (config.no_tearing ?? true) ? "on" : "off";
    case "minimize_on_launch":
      return config.minimize_on_launch ? "on" : "off";
  }
  return "";
}

function renderSettings(): void {
  if (!settingsBuilt) buildSettings();
  for (const spec of SETTINGS) {
    const active = currentSetting(spec.field);
    const seg = $segList.querySelector<HTMLElement>(`.seg[data-field="${spec.field}"]`);
    for (const button of seg?.querySelectorAll<HTMLButtonElement>(".seg-btn") ?? []) {
      const on = button.dataset.value === active;
      button.classList.toggle("active", on);
      button.setAttribute("aria-pressed", String(on));
    }
  }
}

function renderSharpening(): void {
  const value = plan?.sharpening ?? config?.sharpening ?? 0.4;
  $sharpen.value = String(value);
  text($sharpenValue, Number(value).toFixed(2));
}

function renderProfileNote(): void {
  if (!plan) {
    text($profileNote, "Reading the launch profile…");
    return;
  }
  text(
    $profileNote,
    `${plan.tierBadge} target · stream budget ${plan.streamBudgetMb} MB · ${resolutionLabel(plan.resolution)} · ${upscalerLabel(plan.upscaler)} ${modeLabel(plan.upscalerMode)} · ${frameGenLabel(plan.frameGen)}`,
  );
}

function assign(field: SettingField, value: string): void {
  if (!config) return;
  config.profile_mode = "custom";
  switch (field) {
    case "resolution":
      config.resolution = value as Resolution;
      break;
    case "upscaler":
      config.upscaler = value as Upscaler;
      break;
    case "upscaler_mode":
      config.upscaler_mode = value as UpscalerMode;
      break;
    case "frame_gen":
      config.frame_gen = value as FrameGen;
      break;
    case "console_profile":
      config.console_profile = value as ConsoleProfile;
      break;
    case "prompts":
      config.prompts = value as Prompts;
      break;
    case "borderless":
      config.borderless = value === "borderless";
      break;
    case "no_tearing":
      config.no_tearing = value === "on";
      break;
    case "minimize_on_launch":
      config.minimize_on_launch = value === "on";
      break;
  }
}

async function choose(field: SettingField, value: string): Promise<void> {
  assign(field, value);
  await persist();
}

async function persist(): Promise<void> {
  if (!config) return;
  try {
    config = await api.saveConfig(config);
    plan = await api.launchPlan();
    renderAll();
  } catch (error) {
    toast(message(error), true);
  }
}

async function resetAuto(): Promise<void> {
  if (!config) return;
  config.profile_mode = "auto";
  config.resolution = null;
  config.upscaler = null;
  config.upscaler_mode = null;
  config.frame_gen = null;
  config.console_profile = null;
  config.prompts = null;
  config.no_tearing = null;
  config.borderless = null;
  config.minimize_on_launch = true;
  config.sharpening = null;
  config.frame_rate = null;
  await persist();
  toast("Auto-tuned settings restored.");
}

// ---------------------------------------------------------------------------
// Runtime list

function runtimeRow(name: string, state: "ok" | "bad" | "muted", pill: string, detail: string): HTMLElement {
  const row = document.createElement("div");
  row.className = "runtime-row";

  const label = document.createElement("span");
  label.className = "runtime-name";
  label.textContent = name;
  if (detail) label.title = detail;

  const status = document.createElement("span");
  status.className = `pill ${state}`;
  status.textContent = pill;

  row.append(label, status);
  return row;
}

function renderRuntime(): void {
  if (!runtime) {
    $runtimeList.replaceChildren();
    return;
  }
  const nodes: HTMLElement[] = [];
  for (const pkg of runtime.packages) {
    const state = pkg.ready ? "ok" : pkg.required ? "bad" : "muted";
    const pill = pkg.ready ? "Ready" : pkg.required ? "Missing" : "Optional";
    const detail = pkg.missing.length > 0 ? `Missing: ${pkg.missing.join(", ")}` : pkg.detail;
    nodes.push(runtimeRow(pkg.title, state, pill, detail));
  }
  const shader = runtime.shaderReplace;
  const shaderReady = shader.present && shader.dxilCount > 0;
  nodes.push(
    runtimeRow(
      "Shader Pack",
      shaderReady ? "ok" : "bad",
      shaderReady ? "Ready" : "Missing",
      shader.warning ?? `${shader.dxilCount} pre-translated shaders`,
    ),
  );
  $runtimeList.replaceChildren(...nodes);
}

// ---------------------------------------------------------------------------
// Game attachment

async function attach(path: string): Promise<void> {
  try {
    const attachment = await api.attachGame(path);
    gameWarnings = attachment.warnings;
    config = await api.loadConfig();
    plan = await api.launchPlan();
    detected = null;
    crash = null;
    renderAll();
    toast(`Attached ${baseName(attachment.exe)}.`);
  } catch (error) {
    toast(message(error), true);
  }
}

async function pickExe(): Promise<void> {
  const picked = await open({
    title: "Select game_scarlett_master.exe",
    multiple: false,
    directory: false,
    filters: [{ name: "Game executable", extensions: ["exe"] }],
  });
  if (typeof picked === "string") await attach(picked);
}

async function pickFolder(): Promise<void> {
  const picked = await open({
    title: "Select the game folder",
    multiple: false,
    directory: true,
  });
  if (typeof picked === "string") await attach(picked);
}

async function watchDrops(): Promise<void> {
  await getCurrentWebview().onDragDropEvent((event) => {
    const payload = event.payload;
    if (payload.type === "enter" || payload.type === "over") {
      document.body.classList.add("dragging");
    } else if (payload.type === "leave") {
      document.body.classList.remove("dragging");
    } else if (payload.type === "drop") {
      document.body.classList.remove("dragging");
      const first = payload.paths[0];
      if (first) void attach(first);
    }
  });
}

// ---------------------------------------------------------------------------
// Playing

async function play(): Promise<void> {
  if (!config?.game_exe) {
    toast("Attach the game first.", true);
    return;
  }
  busy = true;
  renderPlayActions();
  try {
    if (!runtime?.ready) {
      setStatus("Setting up runtimes…");
      setProgress(0);
      runtime = await api.provisionRuntimes();
      renderRuntime();
      renderTiles();
      renderBanners();
    }
    setProgress(null);
    setStatus("Starting the game…");
    runningPid = await api.launchGame();
    beginClock();
    setStatus("Launching…");
  } catch (error) {
    setProgress(null);
    setStatus("The game did not start.");
    toast(message(error), true);
  } finally {
    busy = false;
    renderPlayActions();
  }
}

async function stop(): Promise<void> {
  try {
    await api.stopGame();
    runningPid = null;
    endClock();
    setStatus("Stopped.");
    renderPlayActions();
  } catch (error) {
    toast(message(error), true);
  }
}

function hideCrash(): void {
  crash = null;
  renderBanners();
}

async function runCrashAction(): Promise<void> {
  const action = crash?.action;
  hideCrash();
  if (!action) return;
  if (action === "openLogs") {
    await openFolder("logs");
  } else if (action === "verifyGame") {
    await pickExe();
  } else {
    await verifyRuntimes();
  }
}

async function watchEvents(): Promise<void> {
  await listen<DownloadProgress>("runtime-progress", (event) => {
    const progress = event.payload;
    setStatus(`Setting up ${progress.title}… ${progress.percent}%`);
    setProgress(progress.percent);
  });

  await listen<GameEvent>("game-event", (event) => {
    const game = event.payload;
    if (game.kind === "warmingShaders") {
      const percent = game.total > 0 ? (game.done / game.total) * 100 : 0;
      setStatus(`Warming shaders… ${game.done} / ${game.total}`);
      setProgress(percent);
    } else if (game.kind === "running") {
      if (runningPid === null) runningPid = -1;
      setProgress(null);
      beginClock();
      setStatus("Running · press F9 in-game for the HUD");
      renderPlayActions();
    } else if (game.kind === "exited") {
      runningPid = null;
      endClock();
      setProgress(null);
      if (game.diagnosis) {
        crash = game.diagnosis;
        setStatus("The game stopped early.");
      } else {
        crash = null;
        setStatus("Game closed.");
      }
      renderBanners();
      renderPlayActions();
    }
  });
}

// ---------------------------------------------------------------------------
// System and maintenance

async function openFolder(which: "logs" | "data" | "cache" | "game"): Promise<void> {
  try {
    await api.openFolder(which);
  } catch (error) {
    toast(message(error), true);
  }
}

async function exportLog(): Promise<void> {
  try {
    const path = await api.exportAnonymizedLog();
    toast(`Saved ${baseName(path)} in the logs folder (privacy-scrubbed).`);
  } catch (error) {
    toast(message(error), true);
  }
}

async function backupSaves(): Promise<void> {
  try {
    const result = await api.backupSaves();
    const count = result.files === 1 ? "1 file" : `${result.files} files`;
    toast(`Backed up ${count} to ${result.folder}.`);
  } catch (error) {
    toast(message(error), true);
  }
}

async function verifyRuntimes(): Promise<void> {
  try {
    setStatus("Re-verifying runtimes…");
    setProgress(0);
    runtime = await api.provisionRuntimes();
    setProgress(null);
    renderRuntime();
    renderTiles();
    renderBanners();
    renderPlayActions();
    toast(runtime.ready ? "Runtimes are ready." : "Some runtimes are still missing; see the log.");
  } catch (error) {
    setProgress(null);
    toast(message(error), true);
  }
}

async function clearCache(): Promise<void> {
  try {
    await api.clearCache();
    show($clearConfirm, false);
    toast("Shader cache cleared.");
  } catch (error) {
    toast(message(error), true);
  }
}

async function loadPreview(): Promise<void> {
  try {
    const preview = await api.launchPreview();
    text($previewCommand, preview.command ?? "");
    const entries = Object.entries(preview).filter(([key]) => key !== "command");
    text($previewCount, `${entries.length} env`);
    text($previewEnv, entries.map(([key, value]) => `${key}=${value}`).join("\n"));
  } catch (error) {
    text($previewCommand, message(error));
  }
}

// ---------------------------------------------------------------------------
// Boot and wiring

function renderAll(): void {
  renderHardware();
  renderGame();
  renderBanners();
  renderTiles();
  renderPlayActions();
  renderSettings();
  renderSharpening();
  renderProfileNote();
  renderRuntime();
}

async function boot(): Promise<void> {
  setTab("play");
  try {
    await watchEvents();
  } catch (error) {
    toast(message(error), true);
  }
  try {
    hardware = await api.hardware();
    config = await api.loadConfig();
    plan = await api.launchPlan();
    runtime = await api.runtimeStatus();
    runningPid = await api.runningPid();
    if (!config.game_exe) detected = await api.detectGame();
    renderAll();
    if (runningPid !== null) {
      beginClock();
      setStatus("Running · press F9 in-game for the HUD.");
    } else {
      setStatus(
        config.game_exe
          ? runtime.ready
            ? "Ready. Press PLAY."
            : "Press Setup & Play: missing runtimes are fetched and verified first."
          : "Attach the game to begin.",
      );
    }
  } catch (error) {
    toast(message(error), true);
    setStatus("The launcher could not read this PC's hardware.");
  }
  try {
    await watchDrops();
  } catch {
    // Dropping files is an extra; the buttons always work.
  }
}

$navItems.forEach((item) => {
  item.addEventListener("click", () => {
    const tab = item.dataset.tab as Tab | undefined;
    if (tab) setTab(tab);
  });
});

$gotoButtons.forEach((node) => {
  node.addEventListener("click", () => {
    const tab = node.dataset.goto as Tab | undefined;
    if (tab) setTab(tab);
  });
});

$segList.addEventListener("click", (event) => {
  const target = event.target;
  if (!(target instanceof HTMLElement)) return;
  const button = target.closest<HTMLButtonElement>(".seg-btn");
  const seg = button?.closest<HTMLElement>(".seg");
  const field = seg?.dataset.field as SettingField | undefined;
  const value = button?.dataset.value;
  if (field && value) void choose(field, value);
});

$sharpen.addEventListener("input", () => {
  text($sharpenValue, Number($sharpen.value).toFixed(2));
});

$sharpen.addEventListener("change", () => {
  if (!config) return;
  config.sharpening = Number($sharpen.value);
  config.profile_mode = "custom";
  void persist();
});

$attachExe.addEventListener("click", () => void pickExe());
$attachFolder.addEventListener("click", () => void pickFolder());
$changeGame.addEventListener("click", () => void pickExe());
$detectedBtn.addEventListener("click", () => {
  if (detected) void attach(detected);
});
$play.addEventListener("click", () => void play());
$stop.addEventListener("click", () => void stop());
$reset.addEventListener("click", () => void resetAuto());
$verifyRuntimes.addEventListener("click", () => void verifyRuntimes());
$openSaves.addEventListener("click", () => void openFolder("data"));
$backupSaves.addEventListener("click", () => void backupSaves());
$openLogs.addEventListener("click", () => void openFolder("logs"));
$exportLog.addEventListener("click", () => void exportLog());
$clearCache.addEventListener("click", () => show($clearConfirm, true));
$clearNo.addEventListener("click", () => show($clearConfirm, false));
$clearYes.addEventListener("click", () => void clearCache());
$preview.addEventListener("toggle", () => {
  if ($preview.open) void loadPreview();
});

void boot();
