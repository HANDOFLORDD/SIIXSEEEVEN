// SIIXSEEEVEN v1.0 — the two-click shell around the Rust backend.
//
// Everything the window shows comes from a Tauri command; the launcher's own
// logic (tiers, downloads, settings, redaction) stays in Rust. This file only
// renders state, forwards the few user choices, and shows the Crash Doctor.

import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { confirm, open } from "@tauri-apps/plugin-dialog";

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
  type Upscaler,
  type UpscalerMode,
  type UserConfig,
} from "./api";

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

// ---------------------------------------------------------------------------
// State

let hardware: HardwareInfo | null = null;
let config: UserConfig | null = null;
let plan: LaunchPlan | null = null;
let runtime: RuntimeStatus | null = null;
let runningPid: number | null = null;
let detected: string | null = null;
let gameWarnings: string[] = [];
let busy = false;
let toastTimer: number | undefined;

const $hwPill = el("hw-pill");
const $notice = el("notice");
const $attachExe = el<HTMLButtonElement>("attach-exe");
const $attachFolder = el<HTMLButtonElement>("attach-folder");
const $dropzone = el("dropzone");
const $gameEmpty = el("game-empty");
const $gameFound = el("game-found");
const $gameName = el("game-name");
const $gameWarning = el("game-warning");
const $detectedRow = el("detected-row");
const $detectedText = el("detected-text");
const $useDetected = el<HTMLButtonElement>("use-detected");
const $changeGame = el<HTMLButtonElement>("change-game");
const $tierBadge = el("tier-badge");
const $planHint = el("plan-hint");
const $play = el<HTMLButtonElement>("play");
const $stop = el<HTMLButtonElement>("stop");
const $status = el("status");
const $progress = el("progress");
const $bar = el("bar");
const $tips = el("tips");
const $quick = el("quick");
const $reset = el<HTMLButtonElement>("reset");
const $drawerToggle = el<HTMLButtonElement>("drawer-toggle");
const $drawerBody = el("drawer-body");
const $previewCommand = el("preview-command");
const $previewEnv = el("preview-env");
const $envCount = el("env-count");
const $crash = el("crash");
const $crashTitle = el("crash-title");
const $crashCause = el("crash-cause");
const $crashFix = el("crash-fix");
const $crashAction = el<HTMLButtonElement>("crash-action");
const $toast = el("toast");

// ---------------------------------------------------------------------------
// Rendering

function renderHardware(): void {
  if (!hardware) return;
  const tier = plan ? ` · Auto: ${plan.tierBadge}` : "";
  text($hwPill, `${hardware.gpuName} · ${vramGb(hardware)}${tier}`);
}

function renderNotices(): void {
  const warning = plan?.experimentalGpuWarning ?? null;
  text($notice, warning ?? "");
  show($notice, warning !== null);

  const notes = plan?.notes ?? [];
  if (notes.length === 0) {
    show($tips, false);
  } else {
    $tips.replaceChildren(
      ...notes.map((note) => {
        const line = document.createElement("p");
        line.textContent = note;
        return line;
      }),
    );
    show($tips, true);
  }
}

function renderGame(): void {
  const attached = config?.game_exe ?? null;
  if (attached) {
    text($gameName, baseName(attached));
    show($gameFound, true);
    show($gameEmpty, false);
  } else {
    show($gameFound, false);
    show($gameEmpty, true);
    if (detected) {
      text($detectedText, `Found ${baseName(detected)} on this PC.`);
      show($detectedRow, true);
    } else {
      show($detectedRow, false);
    }
  }
  if (gameWarnings.length > 0) {
    text($gameWarning, gameWarnings.join(" "));
    show($gameWarning, true);
  } else {
    show($gameWarning, false);
  }
}

function renderPlay(): void {
  const attached = config?.game_exe != null;
  if (plan) {
    text($tierBadge, plan.tierBadge);
    text($planHint, `${plan.vramSavingsHint} · Stream budget ${plan.streamBudgetMb} MB`);
  }
  const needsSetup = runtime !== null && !runtime.ready;
  text($play, needsSetup ? "Setup Runtimes & Play" : "PLAY");
  $play.disabled = !attached || busy || runningPid !== null;
  show($stop, runningPid !== null);
  $stop.disabled = busy;
  // The shader-replace warning is not fatal; show it beside the game card.
  if (runtime?.shaderReplace.warning && gameWarnings.length === 0) {
    text($gameWarning, runtime.shaderReplace.warning);
    show($gameWarning, true);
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

// ---------------------------------------------------------------------------
// Quick settings

type QuickField =
  | "resolution"
  | "upscaler"
  | "upscaler_mode"
  | "frame_gen"
  | "console_profile"
  | "prompts"
  | "no_tearing";

interface QuickSpec {
  field: QuickField;
  label: string;
  options: [value: string, label: string][];
}

const QUICK: QuickSpec[] = [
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
      ["fsr", "FSR 3.1"],
      ["off", "Off"],
    ],
  },
  {
    field: "upscaler_mode",
    label: "Quality",
    options: [
      ["performance", "Performance"],
      ["balanced", "Balanced"],
      ["quality", "Quality"],
      ["dlaa", "DLAA"],
    ],
  },
  {
    field: "frame_gen",
    label: "Frame Gen",
    options: [
      ["fsr", "2× FSR"],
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
    field: "no_tearing",
    label: "No-Tearing",
    options: [
      ["on", "On"],
      ["off", "Off"],
    ],
  },
];

let quickBuilt = false;

function buildQuick(): void {
  const nodes: HTMLElement[] = QUICK.map((spec) => {
    const wrap = document.createElement("label");
    wrap.className = "field";
    const caption = document.createElement("span");
    caption.textContent = spec.label;
    const select = document.createElement("select");
    select.id = `quick-${spec.field}`;
    for (const [value, label] of spec.options) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      select.append(option);
    }
    select.addEventListener("change", () => void choose(spec.field, select.value));
    wrap.append(caption, select);
    return wrap;
  });
  $quick.replaceChildren(...nodes);
  quickBuilt = true;
}

function quickValue(field: QuickField): string {
  if (!plan || !config) return "";
  switch (field) {
    case "resolution":
      return plan.resolution;
    case "upscaler":
      return plan.upscaler;
    case "upscaler_mode":
      return plan.upscalerMode;
    case "frame_gen":
      return plan.frameGen;
    case "console_profile":
      return plan.consoleProfile;
    case "prompts":
      return config.prompts ?? "auto";
    case "no_tearing":
      return (config.no_tearing ?? true) ? "on" : "off";
  }
}

function renderQuick(): void {
  if (!quickBuilt) buildQuick();
  for (const spec of QUICK) {
    const select = el<HTMLSelectElement>(`quick-${spec.field}`);
    select.value = quickValue(spec.field);
  }
}

function assign(field: QuickField, value: string): void {
  if (!config) return;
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
    case "no_tearing":
      config.no_tearing = value === "on";
      break;
  }
}

async function choose(field: QuickField, value: string): Promise<void> {
  assign(field, value);
  await persist();
}

async function persist(): Promise<void> {
  if (!config) return;
  try {
    config = await api.saveConfig(config);
    plan = await api.launchPlan();
    renderHardware();
    renderNotices();
    renderPlay();
    renderQuick();
  } catch (error) {
    toast(message(error), true);
  }
}

async function resetAuto(): Promise<void> {
  if (!config) return;
  config.resolution = null;
  config.upscaler = null;
  config.upscaler_mode = null;
  config.frame_gen = null;
  config.console_profile = null;
  config.prompts = null;
  config.no_tearing = null;
  config.sharpening = null;
  config.frame_rate = null;
  config.borderless = null;
  await persist();
  toast("Auto-tuned settings restored.");
}

// ---------------------------------------------------------------------------
// Game attachment

async function attach(path: string): Promise<void> {
  try {
    const attachment = await api.attachGame(path);
    gameWarnings = attachment.warnings;
    config = await api.loadConfig();
    detected = null;
    renderGame();
    renderPlay();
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
      $dropzone.classList.add("over");
    } else if (payload.type === "leave") {
      $dropzone.classList.remove("over");
    } else if (payload.type === "drop") {
      $dropzone.classList.remove("over");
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
  renderPlay();
  try {
    if (!runtime?.ready) {
      setStatus("Checking runtimes…");
      setProgress(0);
      runtime = await api.provisionRuntimes();
      renderPlay();
    }
    setProgress(null);
    setStatus("Starting the game…");
    runningPid = await api.launchGame();
    setStatus("Launching…");
  } catch (error) {
    setProgress(null);
    setStatus("The game did not start.");
    toast(message(error), true);
  } finally {
    busy = false;
    renderPlay();
  }
}

async function stop(): Promise<void> {
  try {
    await api.stopGame();
    runningPid = null;
    setStatus("Stopped.");
    renderPlay();
  } catch (error) {
    toast(message(error), true);
  }
}

function showCrash(diagnosis: CrashDiagnosis): void {
  text($crashTitle, diagnosis.title);
  text($crashCause, diagnosis.cause);
  text($crashFix, diagnosis.fix);
  const action = diagnosis.action;
  if (action === "openLogs") {
    text($crashAction, "Open Logs");
  } else if (action === "provisionRuntimes") {
    text($crashAction, "Re-verify Runtimes");
  } else if (action === "verifyGame") {
    text($crashAction, "Change Game File");
  } else {
    text($crashAction, "Re-verify Runtimes");
  }
  $crash.dataset.action = action;
  show($crash, true);
}

function hideCrash(): void {
  show($crash, false);
}

async function runCrashAction(): Promise<void> {
  const action = $crash.dataset.action;
  hideCrash();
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
      setProgress(null);
      setStatus("Running · press F9 in-game for the HUD");
    } else if (game.kind === "exited") {
      runningPid = null;
      setProgress(null);
      renderPlay();
      if (game.diagnosis) {
        showCrash(game.diagnosis);
        setStatus("The game stopped early.");
      } else {
        setStatus("Game closed.");
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Advanced & support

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

async function verifyRuntimes(): Promise<void> {
  try {
    setStatus("Re-verifying runtimes…");
    setProgress(0);
    runtime = await api.provisionRuntimes();
    setProgress(null);
    renderPlay();
    toast(runtime.ready ? "Runtimes are ready." : "Some runtimes are still missing; see the log.");
  } catch (error) {
    setProgress(null);
    toast(message(error), true);
  }
}

async function clearCache(): Promise<void> {
  const yes = await confirm(
    "Clear the shader cache? The next launch rebuilds it, which can take a few minutes.",
    { title: "Clear Shader Cache", kind: "warning" },
  );
  if (!yes) return;
  try {
    await api.clearCache();
    toast("Shader cache cleared.");
  } catch (error) {
    toast(message(error), true);
  }
}

async function loadPreview(): Promise<void> {
  try {
    const preview = await api.launchPreview();
    const command = preview.command ?? "";
    text($previewCommand, command);
    const entries = Object.entries(preview).filter(([key]) => key !== "command");
    text($envCount, String(entries.length));
    const lines = entries.map(([key, value]) => `${key}=${value}`);
    text($previewEnv, lines.join("\n"));
  } catch (error) {
    text($previewCommand, message(error));
  }
}

function toggleDrawer(): void {
  const openNow = $drawerBody.classList.contains("hidden");
  show($drawerBody, openNow);
  $drawerToggle.classList.toggle("open", openNow);
  $drawerToggle.setAttribute("aria-expanded", String(openNow));
  if (openNow) void loadPreview();
}

// ---------------------------------------------------------------------------
// Boot

function renderAll(): void {
  renderHardware();
  renderNotices();
  renderGame();
  renderPlay();
  renderQuick();
}

async function boot(): Promise<void> {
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
    if (!config.game_exe) {
      detected = await api.detectGame();
    }
    renderAll();
    if (runningPid !== null) setStatus("Running · press F9 in-game for the HUD.");
    setStatus(
      config.game_exe
        ? runtime.ready
          ? "Ready. Press PLAY."
          : "Press Setup Runtimes & Play: missing DLLs are fetched and verified first."
        : "Attach the game to begin.",
    );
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

$attachExe.addEventListener("click", () => void pickExe());
$attachFolder.addEventListener("click", () => void pickFolder());
$changeGame.addEventListener("click", () => void pickExe());
$useDetected.addEventListener("click", () => {
  if (detected) void attach(detected);
});
$play.addEventListener("click", () => void play());
$stop.addEventListener("click", () => void stop());
$reset.addEventListener("click", () => void resetAuto());
$drawerToggle.addEventListener("click", toggleDrawer);
el("open-saves").addEventListener("click", () => void openFolder("data"));
el("open-logs").addEventListener("click", () => void openFolder("logs"));
el("export-log").addEventListener("click", () => void exportLog());
el("verify-runtimes").addEventListener("click", () => void verifyRuntimes());
el("clear-cache").addEventListener("click", () => void clearCache());
el("crash-dismiss").addEventListener("click", hideCrash);
el("crash-export").addEventListener("click", () => void exportLog());
$crashAction.addEventListener("click", () => void runCrashAction());

void boot();
