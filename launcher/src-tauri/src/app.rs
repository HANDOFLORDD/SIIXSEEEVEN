//! Tauri commands: the thin shell between the UI and the pure modules.

use std::collections::BTreeMap;
use std::fs;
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

    let events = app.clone();
    let emit = move |event: GameEvent| {
        if matches!(&event, GameEvent::Exited { .. })
            && let Some(state) = events.try_state::<AppState>()
        {
            *lock(&state.running) = None;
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
}
