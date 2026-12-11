//! Tauri commands: the thin shell between the UI and the pure modules.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::json;
use tauri::{AppHandle, Emitter, Manager, State};

use crate::config::UserConfig;
use crate::game::{self, GameAttachment};
use crate::hardware::{self, HardwareInfo};
use crate::paths::AppPaths;
use crate::process::{self, CREATE_NO_WINDOW, GameEvent, LaunchSpec, RunningGame};
use crate::runtimes::{self, RuntimeStatus};
use crate::settings;
use crate::tuner::{self, LaunchPlan};

pub const GAME_EVENT: &str = "game-event";
pub const RUNTIME_PROGRESS: &str = "runtime-progress";

pub struct AppState {
    pub paths: AppPaths,
    pub hardware: HardwareInfo,
    pub config: Mutex<UserConfig>,
    pub running: Mutex<Option<Arc<RunningHandle>>>,
}

#[derive(Debug, Clone, Copy)]
pub struct RunningHandle {
    pub pid: u32,
}

impl AppState {
    pub fn new(paths: AppPaths) -> Self {
        let (config, warning) = UserConfig::load_or_default(&paths.config_file);
        if let Some(warning) = warning {
            eprintln!("SIIXSEEEVEN: {warning}");
        }
        Self {
            hardware: hardware::detect(),
            paths,
            config: Mutex::new(config),
            running: Mutex::new(None),
        }
    }

    fn plan(&self, config: &UserConfig) -> LaunchPlan {
        tuner::compute_launch_plan(&self.hardware, config, &self.paths)
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Copy a save tree, counting the files. Folders are created as they are met,
/// so an empty save folder still produces a usable backup folder.
fn copy_tree(from: &Path, to: &Path, files: &mut usize) -> io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let target = to.join(entry.file_name());
        if kind.is_dir() {
            copy_tree(&entry.path(), &target, files)?;
        } else if kind.is_file() {
            fs::copy(entry.path(), &target)?;
            *files += 1;
        }
    }
    Ok(())
}

/// `YYYYMMDD-HHMMSS` in the machine's local time (UTC where that API is not
/// available), so save backups sort by name.
fn local_stamp() -> String {
    #[cfg(windows)]
    {
        let now = unsafe { windows::Win32::System::SystemInformation::GetLocalTime() };
        format!(
            "{:04}{:02}{:02}-{:02}{:02}{:02}",
            now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute, now.wSecond
        )
    }
    #[cfg(not(windows))]
    {
        let seconds = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_secs());
        utc_stamp(seconds)
    }
}

/// Unix seconds to UTC `YYYYMMDD-HHMMSS` (the non-Windows fallback).
#[cfg(not(windows))]
fn utc_stamp(seconds: u64) -> String {
    let days = (seconds / 86_400) as i64;
    let rest = seconds % 86_400;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let day_of_era = z - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    };
    let year = if month <= 2 { year + 1 } else { year };
    format!(
        "{year:04}{month:02}{day:02}-{:02}{:02}{:02}",
        rest / 3_600,
        (rest % 3_600) / 60,
        rest % 60
    )
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SavesBackup {
    pub files: usize,
    /// Relative to `data\`, so the UI never shows the profile path.
    pub folder: String,
}

/// Copy `data\7952987A\storage` into `data\backups\saves-<stamp>`.
fn backup_saves_in(paths: &AppPaths) -> Result<SavesBackup, String> {
    let source = paths
        .data_dir
        .join(settings::SETTINGS_FOLDER)
        .join("storage");
    if !source.is_dir() {
        return Err("No save data has been written yet.".to_owned());
    }
    let backups = paths.data_dir.join("backups");
    fs::create_dir_all(&backups)
        .map_err(|error| format!("Creating the backups folder: {error}"))?;
    let stem = format!("saves-{}", local_stamp());
    let mut name = stem.clone();
    let mut suffix = 1;
    while backups.join(&name).exists() {
        name = format!("{stem}-{suffix}");
        suffix += 1;
    }
    let target = backups.join(&name);
    let mut files = 0;
    copy_tree(&source, &target, &mut files)
        .map_err(|error| format!("Copying the save files: {error}"))?;
    Ok(SavesBackup {
        files,
        folder: format!("backups/{name}"),
    })
}

#[tauri::command]
pub fn hardware_info(state: State<'_, AppState>) -> HardwareInfo {
    state.hardware.clone()
}

#[tauri::command]
pub fn load_config(state: State<'_, AppState>) -> UserConfig {
    lock(&state.config).clone()
}

#[tauri::command]
pub fn save_config(
    state: State<'_, AppState>,
    mut config: UserConfig,
) -> Result<UserConfig, String> {
    config.normalize();
    config
        .save(&state.paths.config_file)
        .map_err(|error| format!("Saving settings: {error}"))?;
    *lock(&state.config) = config.clone();
    Ok(config)
}

#[tauri::command]
pub fn launch_plan(state: State<'_, AppState>) -> LaunchPlan {
    let config = lock(&state.config).clone();
    state.plan(&config)
}

#[tauri::command]
pub fn detect_game() -> Option<String> {
    let roots = game::drive_roots();
    game::autodetect(&roots)
        .filter(|candidate| game::validate_game(candidate).is_ok())
        .map(|exe| exe.to_string_lossy().to_string())
}

#[tauri::command]
pub fn attach_game(state: State<'_, AppState>, path: String) -> Result<GameAttachment, String> {
    let selection = PathBuf::from(path);
    let attachment = game::resolve_selection(&selection).map_err(|error| error.to_string())?;
    let mut config = lock(&state.config);
    config.game_exe = Some(attachment.exe.clone());
    config
        .save(&state.paths.config_file)
        .map_err(|error| format!("Saving the game path: {error}"))?;
    Ok(attachment)
}

#[tauri::command]
pub fn runtime_status(state: State<'_, AppState>) -> RuntimeStatus {
    runtimes::status(&state.paths, &state.hardware)
}

#[tauri::command]
pub fn provision_runtimes(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<RuntimeStatus, String> {
    state
        .paths
        .ensure_layout()
        .map_err(|error| format!("Creating the launcher folders: {error}"))?;
    let emitter = app.clone();
    runtimes::provision(&state.paths, &state.hardware, move |progress| {
        let _ = emitter.emit(RUNTIME_PROGRESS, &progress);
    })
    .map_err(|error| error.to_string())?;
    Ok(runtimes::status(&state.paths, &state.hardware))
}

#[tauri::command]
pub fn running_pid(state: State<'_, AppState>) -> Option<u32> {
    lock(&state.running).as_ref().map(|handle| handle.pid)
}

#[tauri::command]
pub fn launch_game(app: AppHandle, state: State<'_, AppState>) -> Result<u32, String> {
    let config = lock(&state.config).clone();
    let game_exe = config
        .game_exe
        .clone()
        .ok_or_else(|| "Select the game folder or game_scarlett_master.exe first.".to_owned())?;
    let attachment = game::validate_game(&game_exe).map_err(|error| error.to_string())?;

    let readiness = runtimes::status(&state.paths, &state.hardware);
    if !readiness.ready {
        let missing: Vec<String> = readiness
            .packages
            .iter()
            .filter(|package| package.required && !package.ready)
            .map(|package| package.title.clone())
            .collect();
        return Err(format!(
            "The runtimes are not ready yet ({}). Click Setup Runtimes & Play.",
            if missing.is_empty() {
                "bin\\larp.exe is missing".to_owned()
            } else {
                missing.join(", ")
            }
        ));
    }

    let plan = state.plan(&config);
    // Managed settings only; a failure here is not fatal (the env carries the
    // same choices to the engine).
    let _ = settings::apply(&state.paths.data_dir, &plan.settings);

    let spec = LaunchSpec::for_plan(&state.paths, &plan, &attachment.exe);
    let log_path = process::rotate_logs(&state.paths.logs_dir)
        .map_err(|error| format!("Preparing logs\\play.log: {error}"))?;

    let minimize_on_launch = config.minimize_on_launch;
    let events = app.clone();
    let emit = move |event: GameEvent| {
        match &event {
            GameEvent::Running if minimize_on_launch => {
                if let Some(window) = events.get_webview_window("main") {
                    let _ = window.minimize();
                }
            }
            GameEvent::Exited { .. } => {
                if minimize_on_launch && let Some(window) = events.get_webview_window("main") {
                    let _ = window.unminimize();
                    let _ = window.set_focus();
                }
                if let Some(state) = events.try_state::<AppState>() {
                    *lock(&state.running) = None;
                }
            }
            _ => {}
        }
        let _ = events.emit(GAME_EVENT, &event);
    };
    let running: RunningGame = process::spawn(&spec, &log_path, emit)
        .map_err(|error| format!("Starting the game: {error}"))?;
    let handle = Arc::new(RunningHandle { pid: running.pid });
    *lock(&state.running) = Some(handle);
    Ok(running.pid)
}

#[tauri::command]
pub fn stop_game(state: State<'_, AppState>) -> Result<(), String> {
    let Some(handle) = lock(&state.running).take() else {
        return Ok(());
    };
    let mut command = Command::new("taskkill");
    command.args(["/PID", &handle.pid.to_string(), "/T", "/F"]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
        .status()
        .map_err(|error| format!("Stopping the game: {error}"))?;
    Ok(())
}

#[tauri::command]
pub fn export_anonymized_log(state: State<'_, AppState>) -> Result<String, String> {
    let config = lock(&state.config).clone();
    let plan = state.plan(&config);
    let log_text = fs::read_to_string(state.paths.play_log()).unwrap_or_default();
    let tail: Vec<&str> = {
        let lines: Vec<&str> = log_text.lines().collect();
        lines[lines.len().saturating_sub(4_000)..].to_vec()
    };
    let header = format!(
        "SIIXSEEEVEN v{} diagnostic log (privacy-scrubbed)\n{}",
        env!("CARGO_PKG_VERSION"),
        serde_json::to_string_pretty(&json!({
            "hardware": &state.hardware,
            "profile": {
                "tier": plan.tier_badge,
                "streamBudgetMb": plan.stream_budget_mb,
                "upscaler": plan.upscaler.settings_value(),
                "upscalerMode": plan.upscaler_mode.settings_value(),
                "frameGeneration": plan.frame_gen.settings_value(),
                "resolution": plan.resolution,
                "consoleProfile": plan.console_profile,
            },
        }))
        .unwrap_or_else(|_| "{}".to_owned())
    );
    let body = crate::privacy::redact_private_text(&tail.join("\n"), config.game_exe.as_deref());
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs());
    let target = state.paths.logs_dir.join(format!("diagnostic-{stamp}.log"));
    fs::create_dir_all(&state.paths.logs_dir).map_err(|error| format!("Creating logs: {error}"))?;
    fs::write(&target, format!("{header}\n\n{body}\n"))
        .map_err(|error| format!("Writing the diagnostic log: {error}"))?;
    Ok(target.to_string_lossy().to_string())
}

#[tauri::command]
pub fn clear_cache(state: State<'_, AppState>) -> Result<(), String> {
    let cache = &state.paths.cache_dir;
    if cache.is_dir() {
        fs::remove_dir_all(cache).map_err(|error| format!("Clearing the cache: {error}"))?;
    }
    fs::create_dir_all(cache).map_err(|error| format!("Recreating the cache: {error}"))?;
    Ok(())
}

#[tauri::command]
pub fn backup_saves(state: State<'_, AppState>) -> Result<SavesBackup, String> {
    backup_saves_in(&state.paths)
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FolderOpened {
    pub opened: String,
}

#[tauri::command]
pub fn open_folder(state: State<'_, AppState>, which: String) -> Result<FolderOpened, String> {
    let target: PathBuf = match which.as_str() {
        "logs" => state.paths.logs_dir.clone(),
        "data" => state.paths.data_dir.clone(),
        "cache" => state.paths.cache_dir.clone(),
        "game" => lock(&state.config)
            .game_exe
            .as_deref()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .ok_or_else(|| "No game folder is attached yet.".to_owned())?,
        other => return Err(format!("Unknown folder {other}.")),
    };
    if !target.is_dir() {
        return Err(format!("{} does not exist yet.", target.display()));
    }
    let mut command = Command::new("explorer");
    command.arg(&target);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
        .status()
        .map_err(|error| format!("Opening {}: {error}", target.display()))?;
    Ok(FolderOpened {
        opened: target.to_string_lossy().to_string(),
    })
}

/// A compact BTreeMap used by the UI's advanced drawer.
#[tauri::command]
pub fn launch_preview(state: State<'_, AppState>) -> Result<BTreeMap<String, String>, String> {
    let config = lock(&state.config);
    let plan = state.plan(&config);
    let game_exe = config
        .game_exe
        .clone()
        .unwrap_or_else(|| PathBuf::from("game_scarlett_master.exe"));
    let spec = LaunchSpec::for_plan(&state.paths, &plan, &game_exe);
    let mut preview = BTreeMap::new();
    preview.insert("command".to_owned(), process::render_command(&spec));
    for (key, value) in &plan.env {
        preview.insert(key.clone(), value.clone());
    }
    Ok(preview)
}

pub fn run() {
    let paths = AppPaths::detect();
    let _ = paths.ensure_layout();
    let state = AppState::new(paths);
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            hardware_info,
            load_config,
            save_config,
            launch_plan,
            detect_game,
            attach_game,
            runtime_status,
            provision_runtimes,
            running_pid,
            launch_game,
            stop_game,
            export_anonymized_log,
            clear_cache,
            backup_saves,
            open_folder,
            launch_preview,
        ])
        .run(tauri::generate_context!())
        .expect("running SIIXSEEEVEN");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_starts_with_defaults_without_a_config_file() {
        let dir = tempfile::tempdir().unwrap();
        let paths = AppPaths::resolve_with(dir.path(), true, None);
        let state = AppState::new(paths);
        assert_eq!(lock(&state.config).game_exe, None);
        assert!(state.plan(&lock(&state.config).clone()).stream_budget_mb > 0);
    }

    #[test]
    fn state_loads_an_existing_config() {
        let dir = tempfile::tempdir().unwrap();
        let paths = AppPaths::resolve_with(dir.path(), true, None);
        let mut config = UserConfig::default();
        config.upscaler = Some(crate::config::Upscaler::Fsr);
        config.save(&paths.config_file).unwrap();
        let state = AppState::new(paths);
        assert_eq!(
            lock(&state.config).upscaler,
            Some(crate::config::Upscaler::Fsr)
        );
    }

    #[test]
    fn backup_saves_copies_the_storage_tree() {
        let dir = tempfile::tempdir().unwrap();
        let paths = AppPaths::resolve_with(dir.path(), true, None);
        paths.ensure_layout().unwrap();
        let storage = paths
            .data_dir
            .join(crate::settings::SETTINGS_FOLDER)
            .join("storage");
        fs::create_dir_all(storage.join("nested")).unwrap();
        fs::write(storage.join("slot1.sav"), b"one").unwrap();
        fs::write(storage.join("nested").join("slot2.sav"), b"two").unwrap();

        let first = backup_saves_in(&paths).unwrap();
        assert_eq!(first.files, 2);
        assert!(first.folder.starts_with("backups/saves-"));
        let target = paths.data_dir.join(&first.folder);
        assert_eq!(fs::read(target.join("slot1.sav")).unwrap(), b"one");
        assert_eq!(
            fs::read(target.join("nested").join("slot2.sav")).unwrap(),
            b"two"
        );

        // A same-second second backup must not overwrite the first.
        let second = backup_saves_in(&paths).unwrap();
        assert_ne!(second.folder, first.folder);
        assert_eq!(second.files, 2);
    }

    #[test]
    fn backup_saves_without_data_is_a_friendly_error() {
        let dir = tempfile::tempdir().unwrap();
        let paths = AppPaths::resolve_with(dir.path(), true, None);
        paths.ensure_layout().unwrap();
        let error = backup_saves_in(&paths).unwrap_err();
        assert!(error.contains("No save data"));
        assert!(!error.contains("Users"));
    }

    #[test]
    fn save_stamps_have_the_backup_shape() {
        let stamp = local_stamp();
        assert_eq!(stamp.len(), 15);
        assert_eq!(&stamp[8..9], "-");
        assert!(stamp[..8].chars().all(|c| c.is_ascii_digit()));
        assert!(stamp[9..].chars().all(|c| c.is_ascii_digit()));
    }
}
