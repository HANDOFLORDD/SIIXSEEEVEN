// The Rust backend's types and the Tauri commands, in one place. Field names
// follow each command's serde attributes: `UserConfig` is snake_case (it is
// the on-disk file), everything else is camelCase.

import { invoke } from "@tauri-apps/api/core";

export type Vendor = "nvidia" | "amd" | "intel" | { other: number };
export type Resolution = "1080p" | "1440p" | "native";
export type Upscaler = "dlss" | "fsr" | "off";
export type UpscalerMode = "performance" | "balanced" | "quality" | "dlaa";
export type FrameGen = "fsr" | "off";
export type ConsoleProfile = "series-s" | "series-x";
export type Prompts = "auto" | "xbox" | "playstation";
export type Tier = "compact-6gb" | "champion-8gb" | "ultra-12gb-plus";

export interface HardwareInfo {
  gpuName: string;
  vendor: Vendor;
  vramMb: number;
  sharedRamMb: number;
  driverVersion: string;
  systemRamGb: number;
  cpuThreads: number;
  displayWidth: number;
  displayHeight: number;
  refreshHz: number;
  hagsEnabled: boolean | null;
  vcRuntimePresent: boolean;
  webview2Ok: boolean;
}

export interface UserConfig {
  game_exe: string | null;
  profile_mode: "auto" | "custom";
  resolution: Resolution | null;
  upscaler: Upscaler | null;
  upscaler_mode: UpscalerMode | null;
  sharpening: number | null;
  frame_gen: FrameGen | null;
  console_profile: ConsoleProfile | null;
  borderless: boolean | null;
  no_tearing: boolean | null;
  minimize_on_launch: boolean;
  prompts: Prompts | null;
  frame_rate: number | null;
  extra_env: Record<string, string>;
}

export interface LaunchPlan {
  tier: Tier;
  tierBadge: string;
  vramSavingsHint: string;
  consoleProfile: ConsoleProfile;
  streamBudgetMb: number;
  upscaler: Upscaler;
  upscalerMode: UpscalerMode;
  frameGen: FrameGen;
  sharpening: number;
  reflex: string;
  resolution: Resolution;
  args: string[];
  env: Record<string, string>;
  settings: Record<string, string>;
  experimentalGpuWarning: string | null;
  notes: string[];
}

export interface PackageStatus {
  id: string;
  title: string;
  detail: string;
  required: boolean;
  ready: boolean;
  missing: string[];
}

export interface ShaderReplaceStatus {
  present: boolean;
  dxilCount: number;
  warning: string | null;
}

export interface RuntimeStatus {
  packages: PackageStatus[];
  shaderReplace: ShaderReplaceStatus;
  larpPresent: boolean;
  ready: boolean;
}

export interface DownloadProgress {
  packageId: string;
  title: string;
  file: string;
  done: number;
  total: number;
  percent: number;
}

export interface GameAttachment {
  exe: string;
  warnings: string[];
}

export interface SavesBackup {
  files: number;
  folder: string;
}

export type CrashAction =
  | "provisionRuntimes"
  | "installVcRuntime"
  | "updateDriver"
  | "freeMemory"
  | "freeDisk"
  | "verifyGame"
  | "openLogs";

export interface CrashDiagnosis {
  title: string;
  cause: string;
  fix: string;
  action: CrashAction;
  code: string | null;
}

export type GameEvent =
  | { kind: "warmingShaders"; done: number; total: number }
  | { kind: "running" }
  | { kind: "exited"; code: number | null; diagnosis: CrashDiagnosis | null };

export const api = {
  hardware: () => invoke<HardwareInfo>("hardware_info"),
  loadConfig: () => invoke<UserConfig>("load_config"),
  saveConfig: (config: UserConfig) => invoke<UserConfig>("save_config", { config }),
  launchPlan: () => invoke<LaunchPlan>("launch_plan"),
  detectGame: () => invoke<string | null>("detect_game"),
  attachGame: (path: string) => invoke<GameAttachment>("attach_game", { path }),
  runtimeStatus: () => invoke<RuntimeStatus>("runtime_status"),
  provisionRuntimes: () => invoke<RuntimeStatus>("provision_runtimes"),
  runningPid: () => invoke<number | null>("running_pid"),
  launchGame: () => invoke<number>("launch_game"),
  stopGame: () => invoke<void>("stop_game"),
  exportAnonymizedLog: () => invoke<string>("export_anonymized_log"),
  clearCache: () => invoke<void>("clear_cache"),
  backupSaves: () => invoke<SavesBackup>("backup_saves"),
  openFolder: (which: "logs" | "data" | "cache" | "game") =>
    invoke<{ opened: string }>("open_folder", { which }),
  launchPreview: () => invoke<Record<string, string>>("launch_preview"),
};

/** The last path segment, for a compact label that never shows a full path. */
export function baseName(path: string): string {
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts.length > 0 ? parts[parts.length - 1] : path;
}

/** The card's memory as the hardware pill shows it. */
export function vramGb(hardware: HardwareInfo): string {
  if (hardware.vramMb === 0) return "unknown VRAM";
  return `${Math.ceil(hardware.vramMb / 1024)} GB`;
}

export function vendorLabel(vendor: Vendor): string {
  if (typeof vendor === "string") {
    return vendor === "nvidia" ? "NVIDIA" : vendor === "amd" ? "AMD" : "Intel";
  }
  return "Other";
}
