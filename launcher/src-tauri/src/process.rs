//! Running the game, streaming its log and diagnosing a bad exit.
//!
//! `larp.exe` is started with `CREATE_NO_WINDOW`, its stdout/stderr are copied
//! to `logs\play.log` (the previous run rotated to `play.prev.log`), and the
//! interesting lines are turned into structured events for the UI.

use std::collections::VecDeque;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::paths::AppPaths;
use crate::tuner::LaunchPlan;

/// `CREATE_NO_WINDOW`: the game's console must never flash on screen.
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const TAIL_LINES: usize = 200;
const EARLY_EXIT: Duration = Duration::from_secs(10);
const ASSUME_PRESENTING_AFTER: Duration = Duration::from_secs(25);

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LaunchSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env: std::collections::BTreeMap<String, String>,
    pub cwd: PathBuf,
}

impl LaunchSpec {
    /// `larp.exe run <game> --execute --console ... --stream-budget ...`.
    pub fn for_plan(paths: &AppPaths, plan: &LaunchPlan, game_exe: &Path) -> Self {
        let mut args = vec!["run".to_owned(), game_exe.to_string_lossy().to_string()];
        args.extend(plan.args.iter().cloned());
        Self {
            program: paths.larp_exe(),
            args,
            env: plan.env.clone(),
            cwd: paths.bin_dir.clone(),
        }
    }
}

/// A printable, copy-pasteable command line for the Advanced drawer.
pub fn render_command(spec: &LaunchSpec) -> String {
    let mut parts = vec![quote(&spec.program.to_string_lossy())];
    parts.extend(spec.args.iter().map(|arg| quote(arg)));
    parts.join(" ")
}

fn quote(value: &str) -> String {
    if value.is_empty() || value.contains([' ', '\t', '"']) {
        format!("\"{}\"", value.replace('"', "\\\""))
    } else {
        value.to_owned()
    }
}

/// Inherited `LARP_*` / `MIMALLOC_*` variables are removed before the plan's
/// own values are applied, so a stale user environment cannot override the
/// auto-tuner.
pub fn is_inherited_override(key: &str) -> bool {
    key.starts_with("LARP_") || key.starts_with("MIMALLOC_")
}

pub fn command_for(spec: &LaunchSpec) -> Command {
    let mut command = Command::new(&spec.program);
    command
        .args(&spec.args)
        .current_dir(&spec.cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (key, _) in std::env::vars_os() {
        if let Some(key) = key.to_str()
            && is_inherited_override(key)
        {
            command.env_remove(key);
        }
    }
    for (key, value) in &spec.env {
        command.env(key, value);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", tag = "kind")]
pub enum GameEvent {
    WarmingShaders {
        done: u64,
        total: u64,
    },
    Running,
    Exited {
        code: Option<i32>,
        diagnosis: Option<CrashDiagnosis>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum CrashAction {
    ProvisionRuntimes,
    InstallVcRuntime,
    UpdateDriver,
    FreeMemory,
    FreeDisk,
    VerifyGame,
    OpenLogs,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CrashDiagnosis {
    pub title: String,
    pub cause: String,
    pub fix: String,
    pub action: CrashAction,
    pub code: Option<String>,
}

impl CrashDiagnosis {
    fn new(
        title: impl Into<String>,
        cause: impl Into<String>,
        fix: impl Into<String>,
        action: CrashAction,
        code: Option<i32>,
    ) -> Self {
        Self {
            title: title.into(),
            cause: cause.into(),
            fix: fix.into(),
            action,
            code: code.map(|code| format!("0x{:08X}", code as u32)),
        }
    }
}

impl fmt::Display for CrashDiagnosis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.title, self.cause)
    }
}

/// Parse a warm-up/pipeline progress line. Supports the forms the engine and
/// its helpers print, and never mistakes a date or a resolution for progress.
pub fn parse_progress(line: &str) -> Option<(u64, u64)> {
    let text = line.trim();
    if text.is_empty() {
        return None;
    }
    if let Some(rest) = text
        .strip_prefix("PROGRESS ")
        .or_else(|| text.strip_prefix("progress "))
    {
        return parse_pair(rest);
    }
    let lower = text.to_ascii_lowercase();
    let contextual = ["pipeline", "shader", "warm", "compile", "queued"]
        .iter()
        .any(|word| lower.contains(word));
    if !contextual {
        return None;
    }
    if let (Some(queued), Some(total)) = (
        field_value(&lower, "queued="),
        field_value(&lower, "total="),
    ) {
        return valid(queued, total);
    }
    if let (Some(done), Some(total)) = (field_value(&lower, "done="), field_value(&lower, "total="))
    {
        return valid(done, total);
    }
    parse_pair(text)
}

fn field_value(text: &str, field: &str) -> Option<u64> {
    let start = text.find(field)? + field.len();
    let digits: String = text[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok()
}

fn parse_pair(text: &str) -> Option<(u64, u64)> {
    let compact: String = text
        .chars()
        .map(|c| {
            if c == '/' || c.is_ascii_digit() {
                c
            } else {
                ' '
            }
        })
        .collect();
    for token in compact.split_whitespace() {
        if let Some((left, right)) = token.split_once('/')
            && let (Ok(done), Ok(total)) = (left.parse::<u64>(), right.parse::<u64>())
        {
            return valid(done, total);
        }
    }
    // "12 86" / "12 of 86": only when two bare numbers are adjacent.
    let words: Vec<&str> = text.split_whitespace().collect();
    for pair in words.windows(2) {
        if pair[1] == "of" {
            continue;
        }
        if let (Ok(done), Ok(total)) = (pair[0].parse::<u64>(), pair[1].parse::<u64>()) {
            return valid(done, total);
        }
    }
    for (index, word) in words.iter().enumerate() {
        if *word == "of"
            && index > 0
            && index + 1 < words.len()
            && let (Ok(done), Ok(total)) = (
                words[index - 1].parse::<u64>(),
                words[index + 1].parse::<u64>(),
            )
        {
            return valid(done, total);
        }
    }
    None
}

fn valid(done: u64, total: u64) -> Option<(u64, u64)> {
    (total > 0 && done <= total).then_some((done, total))
}

/// The engine says this once the swap chain starts presenting frames.
pub fn is_presenting(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    lower.contains("swap chain: presenting")
        || lower.contains("swapchain: presenting")
        || lower.contains("first frame presented")
        || lower.contains("presenting to a window")
}

/// Turn the last lines of `play.log` into a friendly diagnosis. `None` means
/// a normal run (exit code 0 after the early-exit window).
pub fn diagnose(code: Option<i32>, elapsed: Duration, tail: &str) -> Option<CrashDiagnosis> {
    let lower = tail.to_ascii_lowercase();
    let unsigned = code.map(|code| code as u32);
    let early = elapsed < EARLY_EXIT;

    if code == Some(0) {
        if early {
            return Some(CrashDiagnosis::new(
                "The game closed right after starting",
                "It exited within 10 seconds with code 0, before the title could present a frame.",
                "Check that the selected file is the game's main executable, that bin\\shader-replace\\ came with the launcher, then export the log if it keeps happening.",
                CrashAction::VerifyGame,
                code,
            ));
        }
        return None;
    }

    if code.is_none() {
        return None;
    }

    if lower.contains("d3d12core.dll")
        && (lower.contains("not found")
            || lower.contains("failed")
            || lower.contains("could not")
            || lower.contains("missing"))
    {
        return Some(CrashDiagnosis::new(
            "The Direct3D 12 runtime is missing",
            "Windows could not load D3D12Core.dll from bin\\D3D12\\.",
            "Re-verify the runtimes: the launcher downloads and verifies the Agility SDK 1.620.2 for you.",
            CrashAction::ProvisionRuntimes,
            code,
        ));
    }
    if lower.contains("dxgi_error_device_removed")
        || lower.contains("dxgi_error_device_hung")
        || lower.contains("device removed")
    {
        return Some(CrashDiagnosis::new(
            "The GPU stopped responding",
            "Windows reset the graphics device (a TDR), usually a driver timeout or a crashed shader.",
            "Update the GPU driver, close overlays and overclocks, turn on hardware-accelerated GPU scheduling, then try again.",
            CrashAction::UpdateDriver,
            code,
        ));
    }
    if lower.contains("out of memory")
        || lower.contains("outofmemory")
        || lower.contains("e_outofmemory")
    {
        return Some(CrashDiagnosis::new(
            "Out of memory",
            "The game asked for more memory than Windows could give it.",
            "Close other applications, keep the launcher's auto-tuned profile (it is the VRAM shield), and try the 6 GB profile if the card is small.",
            CrashAction::FreeMemory,
            code,
        ));
    }
    if lower.contains("disk full")
        || lower.contains("not enough space")
        || lower.contains("no space left")
    {
        return Some(CrashDiagnosis::new(
            "The disk is full",
            "The game could not write its cache or save files.",
            "Free space on the drive holding the launcher's data and cache folders, then start again.",
            CrashAction::FreeDisk,
            code,
        ));
    }
    if lower.contains("panicked at") {
        return Some(CrashDiagnosis::new(
            "The compatibility layer hit an internal error",
            "larp logged a Rust panic before exiting.",
            "Export the anonymized log and attach it to a bug report; the panic line names the failing component.",
            CrashAction::OpenLogs,
            code,
        ));
    }

    match unsigned {
        Some(0xC000_0135) => Some(CrashDiagnosis::new(
            "A required Windows DLL is missing",
            "Windows could not load a DLL the game needs (0xC0000135).",
            "Install the Microsoft Visual C++ 2015-2022 x64 runtime, then start the game again.",
            CrashAction::InstallVcRuntime,
            code,
        )),
        Some(0xC000_0142) => Some(CrashDiagnosis::new(
            "A DLL failed to initialize",
            "A library loaded but its initialization routine failed (0xC0000142).",
            "Re-verify the runtimes and install the Microsoft Visual C++ 2015-2022 x64 runtime.",
            CrashAction::ProvisionRuntimes,
            code,
        )),
        Some(0x8007_007E) => Some(CrashDiagnosis::new(
            "A required DLL is missing",
            "Windows could not resolve a module the game imports.",
            "Re-verify the runtimes: bin\\D3D12\\, bin\\fsr\\ and bin\\dlss\\ must all be present.",
            CrashAction::ProvisionRuntimes,
            code,
        )),
        Some(0x887A_0004) => Some(CrashDiagnosis::new(
            "The GPU does not support a required feature",
            "Direct3D 12 rejected a device or feature the layer asked for (0x887A0004).",
            "Update the GPU driver and Windows, and make sure the card supports DirectX 12 with enhanced barriers.",
            CrashAction::UpdateDriver,
            code,
        )),
        Some(0x887A_0005) | Some(0x887A_0006) => Some(CrashDiagnosis::new(
            "The GPU device was lost",
            "The driver removed or hung the device (0x887A0005 / 0x887A0006).",
            "Update the GPU driver, close overlays and overclocks, and turn hardware-accelerated GPU scheduling on.",
            CrashAction::UpdateDriver,
            code,
        )),
        Some(0xC000_0005) => Some(CrashDiagnosis::new(
            "The game crashed with an access violation",
            "It read or wrote memory it does not own (0xC0000005).",
            "Verify the game files, make sure the selected .exe is the game's main executable, and export the log.",
            CrashAction::VerifyGame,
            code,
        )),
        Some(0xC000_0017) | Some(0x8007_000E) | Some(0x8000_0002) => Some(CrashDiagnosis::new(
            "Out of memory",
            "Windows ran out of committed memory while the game was running.",
            "Close other applications and increase the page file if it was disabled.",
            CrashAction::FreeMemory,
            code,
        )),
        Some(0x8007_0070) | Some(0x8007_006F) => Some(CrashDiagnosis::new(
            "The disk is full",
            "The game could not write a file (ERROR_DISK_FULL).",
            "Free space on the drive holding the game's cache and saves.",
            CrashAction::FreeDisk,
            code,
        )),
        Some(_) if early => Some(CrashDiagnosis::new(
            "The game closed right after starting",
            "It exited before the title could present a frame.",
            "Check that bin\\shader-replace\\ came with the launcher and that the game folder is complete, then export the log.",
            CrashAction::VerifyGame,
            code,
        )),
        Some(_) => Some(CrashDiagnosis::new(
            "The game exited with an error",
            format!(
                "It returned code 0x{:08X}.",
                code.unwrap_or_default() as u32
            ),
            "Export the anonymized log: the last lines of play.log name the failing step.",
            CrashAction::OpenLogs,
            code,
        )),
        None => None,
    }
}

/// Rotate `play.log` to `play.prev.log` and return the fresh log's path.
pub fn rotate_logs(logs_dir: &Path) -> io::Result<PathBuf> {
    fs::create_dir_all(logs_dir)?;
    let log = logs_dir.join("play.log");
    let previous = logs_dir.join("play.prev.log");
    if log.is_file() {
        if previous.is_file() {
            let _ = fs::remove_file(&previous);
        }
        fs::rename(&log, &previous)?;
    }
    Ok(log)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunningGame {
    pub pid: u32,
    pub log_path: PathBuf,
}

struct Line {
    source: &'static str,
    text: String,
}

fn read_lines(
    stream: impl io::Read + Send + 'static,
    source: &'static str,
    output: mpsc::Sender<Line>,
) {
    let reader = BufReader::new(stream);
    for line in reader.lines() {
        let Ok(text) = line else { break };
        if output.send(Line { source, text }).is_err() {
            break;
        }
    }
}

/// Start the game and stream its log. Returns immediately; `emit` is called on
/// the monitor thread with warm-up, running and exit events.
pub fn spawn(
    spec: &LaunchSpec,
    log_path: &Path,
    emit: impl Fn(GameEvent) + Send + 'static,
) -> io::Result<RunningGame> {
    if let Some(parent) = log_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)?;
    writeln!(
        log,
        "SIIXSEEEVEN launcher {}: {}",
        env!("CARGO_PKG_VERSION"),
        render_command(spec)
    )?;
    log.flush()?;

    let mut command = command_for(spec);
    let mut child = command.spawn()?;
    let pid = child.id();
    let started = Instant::now();
    let (sender, receiver) = mpsc::channel::<Line>();
    let mut readers = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        let sender = sender.clone();
        readers.push(std::thread::spawn(move || {
            read_lines(stdout, "out", sender)
        }));
    }
    if let Some(stderr) = child.stderr.take() {
        let sender = sender.clone();
        readers.push(std::thread::spawn(move || {
            read_lines(stderr, "err", sender)
        }));
    }
    drop(sender);

    std::thread::Builder::new()
        .name("siixseeeven-monitor".to_owned())
        .spawn(move || {
            let mut tail: VecDeque<String> = VecDeque::with_capacity(TAIL_LINES);
            let mut warming = None;
            let mut running = false;
            loop {
                match receiver.recv_timeout(Duration::from_millis(500)) {
                    Ok(line) => {
                        let _ = writeln!(log, "[{}] {}", line.source, line.text);
                        if let Some(progress) = parse_progress(&line.text)
                            && warming != Some(progress)
                        {
                            warming = Some(progress);
                            emit(GameEvent::WarmingShaders {
                                done: progress.0,
                                total: progress.1,
                            });
                        }
                        if !running && is_presenting(&line.text) {
                            running = true;
                            emit(GameEvent::Running);
                        }
                        if tail.len() == TAIL_LINES {
                            tail.pop_front();
                        }
                        tail.push_back(line.text);
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if !running && started.elapsed() > ASSUME_PRESENTING_AFTER {
                            running = true;
                            emit(GameEvent::Running);
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            let _ = log.flush();
            let status = child.wait();
            for reader in readers {
                let _ = reader.join();
            }
            let code = status.ok().and_then(|status| status.code());
            let _ = writeln!(
                log,
                "SIIXSEEEVEN launcher: the game exited with {} after {:.1} s",
                code.map_or_else(|| "no code".to_owned(), |code| format!("0x{code:08X}")),
                started.elapsed().as_secs_f64()
            );
            let _ = log.flush();
            let diagnosis = diagnose(
                code,
                started.elapsed(),
                &tail.into_iter().collect::<Vec<_>>().join("\n"),
            );
            emit(GameEvent::Exited { code, diagnosis });
        })
        .map_err(|error| io::Error::other(format!("Starting the log monitor: {error}")))?;

    Ok(RunningGame {
        pid,
        log_path: log_path.to_path_buf(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::UserConfig;
    use crate::hardware::{HardwareInfo, VENDOR_NVIDIA};
    use crate::tuner::compute_launch_plan;

    fn spec() -> LaunchSpec {
        let paths = AppPaths::resolve_with(Path::new("C:\\SIIXSEEEVEN"), true, None);
        let hardware = HardwareInfo::synthetic("RTX 3070", VENDOR_NVIDIA, 8192, 32, 16);
        let mut config = UserConfig::default();
        config.game_exe = Some("D:\\My Games\\Title\\game_scarlett_master.exe".into());
        let plan = compute_launch_plan(&hardware, &config, &paths);
        LaunchSpec::for_plan(
            &paths,
            &plan,
            Path::new("D:\\My Games\\Title\\game_scarlett_master.exe"),
        )
    }

    #[test]
    fn the_launch_spec_matches_the_engine_cli() {
        let spec = spec();
        assert_eq!(spec.program, Path::new("C:\\SIIXSEEEVEN\\bin\\larp.exe"));
        assert_eq!(spec.args[0], "run");
        assert_eq!(
            spec.args[1],
            "D:\\My Games\\Title\\game_scarlett_master.exe"
        );
        assert!(spec.args.contains(&"--execute".to_owned()));
        assert!(spec.args.contains(&"--console".to_owned()));
        assert!(spec.args.contains(&"--stream-budget".to_owned()));
        assert!(spec.args.contains(&"-skipToIIS".to_owned()));
        assert_eq!(spec.cwd, Path::new("C:\\SIIXSEEEVEN\\bin"));
        let rendered = render_command(&spec);
        assert!(rendered.contains("\"D:\\My Games\\Title\\game_scarlett_master.exe\""));
        assert!(rendered.starts_with("C:\\SIIXSEEEVEN\\bin\\larp.exe"));
    }

    #[test]
    fn inherited_overrides_are_identified() {
        assert!(is_inherited_override("LARP_CACHE_DIR"));
        assert!(is_inherited_override("MIMALLOC_PURGE_DELAY"));
        assert!(!is_inherited_override("PATH"));
        assert!(!is_inherited_override("RUST_LOG"));
    }

    #[test]
    fn progress_parses_the_supported_forms() {
        assert_eq!(parse_progress("PROGRESS 12 86"), Some((12, 86)));
        assert_eq!(parse_progress("PROGRESS 12/86"), Some((12, 86)));
        assert_eq!(parse_progress("shader warmup [3/86]"), Some((3, 86)));
        assert_eq!(
            parse_progress("pipelines: 40 of 86 compiled"),
            Some((40, 86))
        );
        assert_eq!(parse_progress("queued=7 total=86"), Some((7, 86)));
        assert_eq!(
            parse_progress("pipeline cache: done=86 total=86"),
            Some((86, 86))
        );
    }

    #[test]
    fn progress_rejects_noise() {
        assert_eq!(parse_progress("resolution 1920/1080"), None);
        assert_eq!(parse_progress("date 12/25/2026"), None);
        assert_eq!(parse_progress("queued=7"), None);
        assert_eq!(parse_progress("pipeline 900/86"), None);
        assert_eq!(parse_progress(""), None);
    }

    #[test]
    fn the_presenting_marker_is_recognised() {
        assert!(is_presenting("swap chain: presenting to a window"));
        assert!(is_presenting("first frame presented"));
        assert!(!is_presenting("swap chain: made"));
    }

    #[test]
    fn a_clean_long_run_has_no_diagnosis() {
        assert_eq!(diagnose(Some(0), Duration::from_secs(600), ""), None);
    }

    #[test]
    fn an_early_clean_exit_is_flagged() {
        let diagnosis = diagnose(Some(0), Duration::from_secs(3), "").unwrap();
        assert_eq!(diagnosis.action, CrashAction::VerifyGame);
    }

    #[test]
    fn missing_runtime_codes_map_to_their_fixes() {
        let diagnosis = diagnose(Some(0xC000_0135u32 as i32), Duration::from_secs(2), "").unwrap();
        assert_eq!(diagnosis.action, CrashAction::InstallVcRuntime);
        assert_eq!(diagnosis.code.as_deref(), Some("0xC0000135"));
        let missing = diagnose(Some(1), Duration::from_secs(1), "D3D12Core.dll not found").unwrap();
        assert_eq!(missing.action, CrashAction::ProvisionRuntimes);
    }

    #[test]
    fn gpu_removed_and_out_of_memory_are_recognised() {
        let tdr = diagnose(Some(0x887A_0005u32 as i32), Duration::from_secs(120), "").unwrap();
        assert_eq!(tdr.action, CrashAction::UpdateDriver);
        let vram = diagnose(
            Some(1),
            Duration::from_secs(60),
            "DXGI_ERROR_DEVICE_REMOVED: out of memory",
        )
        .unwrap();
        assert!(matches!(
            vram.action,
            CrashAction::UpdateDriver | CrashAction::FreeMemory
        ));
        let disk = diagnose(Some(0x8007_0070u32 as i32), Duration::from_secs(5), "").unwrap();
        assert_eq!(disk.action, CrashAction::FreeDisk);
    }

    #[test]
    fn a_panic_line_is_reported() {
        let diagnosis = diagnose(
            Some(101),
            Duration::from_secs(30),
            "thread 'main' panicked at src/x.rs",
        )
        .unwrap();
        assert_eq!(diagnosis.action, CrashAction::OpenLogs);
        assert!(diagnosis.cause.contains("panic"));
    }

    #[test]
    fn stop_codes_without_a_code_are_quiet() {
        assert_eq!(diagnose(None, Duration::from_secs(300), ""), None);
    }

    #[test]
    fn logs_rotate_to_play_prev() {
        let dir = tempfile::tempdir().unwrap();
        let logs = dir.path().join("logs");
        fs::create_dir_all(&logs).unwrap();
        fs::write(logs.join("play.log"), "first run").unwrap();
        let rotated = rotate_logs(&logs).unwrap();
        assert_eq!(rotated, logs.join("play.log"));
        assert!(!logs.join("play.log").exists());
        assert_eq!(
            fs::read_to_string(logs.join("play.prev.log")).unwrap(),
            "first run"
        );
        fs::write(logs.join("play.log"), "second run").unwrap();
        rotate_logs(&logs).unwrap();
        assert_eq!(
            fs::read_to_string(logs.join("play.prev.log")).unwrap(),
            "second run"
        );
    }

    #[test]
    fn events_serialize_with_a_kind_tag() {
        let json = serde_json::to_value(GameEvent::WarmingShaders { done: 3, total: 86 }).unwrap();
        assert_eq!(json["kind"], "warmingShaders");
        assert_eq!(json["done"], 3);
        let diagnosis = diagnose(Some(0xC000_0135u32 as i32), Duration::from_secs(1), "").unwrap();
        let json = serde_json::to_value(GameEvent::Exited {
            code: Some(0xC000_0135u32 as i32),
            diagnosis: Some(diagnosis),
        })
        .unwrap();
        assert_eq!(json["kind"], "exited");
        assert_eq!(json["diagnosis"]["action"], "installVcRuntime");
    }
}
