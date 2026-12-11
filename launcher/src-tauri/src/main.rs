//! SIIXSEEEVEN v1.0 launcher.
//!
//! Starts the Tauri UI, or with `--self-check` prints a JSON report (hardware,
//! the auto-tuned launch plan, runtime readiness and `bin\larp.exe`) and exits
//! 0. The headless mode exists so a clean-room machine can verify the whole
//! backend without a second desktop.

// The release build is a GUI app; `--self-check` attaches to the parent
// console explicitly.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod config;
mod game;
mod hardware;
mod paths;
mod privacy;
mod process;
mod runtimes;
mod settings;
mod tuner;

use serde_json::json;

fn main() {
    if std::env::args().skip(1).any(|arg| arg == "--self-check") {
        let report = self_check();
        print_report(&report);
        std::process::exit(0);
    }
    app::run();
}

/// The `--self-check` payload: no user configuration paths, no personal data.
fn self_check() -> String {
    let paths = paths::AppPaths::detect();
    let hardware = hardware::detect();
    let (config, warning) = config::UserConfig::load_or_default(&paths.config_file);
    let plan = tuner::compute_launch_plan(&hardware, &config, &paths);
    let runtimes = runtimes::status(&paths, &hardware);
    let report = json!({
        "app": "SIIXSEEEVEN",
        "version": env!("CARGO_PKG_VERSION"),
        "engine": "siixseeeven-v1.0",
        "portable": paths.portable,
        "configWarning": warning,
        "hardware": hardware,
        "launchPlan": plan,
        "runtimes": runtimes,
        "larpExePresent": paths.larp_exe().is_file(),
        "shaderReplacePresent": paths.shader_replace_dir().is_dir(),
    });
    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_owned())
}

fn print_report(report: &str) {
    use std::io::Write;
    let mut stdout = std::io::stdout();
    let _ = writeln!(stdout, "{report}");
    let _ = stdout.flush();

    #[cfg(windows)]
    if !has_console() {
        // GUI subsystem: attach to the parent console and write there.
        use windows::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};
        if unsafe { AttachConsole(ATTACH_PARENT_PROCESS) }.is_ok()
            && let Ok(mut console) = std::fs::OpenOptions::new().write(true).open("CONOUT$")
        {
            let _ = writeln!(console, "{report}");
        }
    }
}

#[cfg(windows)]
/// Returns 	rue when the launcher already inherits a valid STD_OUTPUT_HANDLE. 
fn has_console() -> bool {
    use windows::Win32::System::Console::{GetStdHandle, STD_OUTPUT_HANDLE};
    match unsafe { GetStdHandle(STD_OUTPUT_HANDLE) } {
        Ok(handle) => !handle.is_invalid(),
        Err(_) => false,
    }
}
