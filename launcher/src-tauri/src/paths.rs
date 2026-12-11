//! Where the launcher and its mutable state live.
//!
//! The launcher is portable by default: everything it writes stays in the
//! folder it was unpacked into (next to `bin\`). If that folder cannot be
//! written to (Program Files, a read-only drive), mutable state moves to
//! `%LOCALAPPDATA%\SIIXSEEEVEN`, while `bin\larp.exe` and `bin\shader-replace\`
//! are still read from the folder the executable sits in.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Folder name used under `%LOCALAPPDATA%` when the app folder is read-only.
pub const APP_DIR_NAME: &str = "SIIXSEEEVEN";
/// User configuration file, inside the state root.
pub const CONFIG_FILE_NAME: &str = "siixseeeven.json";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppPaths {
    /// Folder holding `SIIXSEEEVEN.exe` and `bin\`.
    pub app_root: PathBuf,
    /// `bin\`, read-only assets (larp.exe, shader-replace\).
    pub bin_dir: PathBuf,
    pub data_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub config_file: PathBuf,
    /// True when the state folders sit in `app_root`.
    pub portable: bool,
}

impl AppPaths {
    /// Paths for the running executable.
    pub fn detect() -> Self {
        let root = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| PathBuf::from("."));
        Self::from_root(root)
    }

    /// Paths for an explicit app folder, deciding portability by probing it.
    pub fn from_root(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        let local = local_app_data();
        let portable = probe_writable(&root);
        Self::resolve_with(&root, portable, local.as_deref())
    }

    /// Pure resolution with the writability decision supplied by the caller.
    pub fn resolve_with(app_root: &Path, portable: bool, local_app_data: Option<&Path>) -> Self {
        let state_root = if portable {
            app_root.to_path_buf()
        } else {
            match local_app_data {
                Some(base) => base.join(APP_DIR_NAME),
                // Nowhere else to go: stay beside the executable, read-only
                // or not (creating the folders will surface a clear error).
                None => app_root.to_path_buf(),
            }
        };
        Self {
            app_root: app_root.to_path_buf(),
            bin_dir: app_root.join("bin"),
            data_dir: state_root.join("data"),
            cache_dir: state_root.join("cache"),
            logs_dir: state_root.join("logs"),
            runtime_dir: state_root.join("runtime"),
            config_file: state_root.join(CONFIG_FILE_NAME),
            portable: state_root == app_root,
        }
    }

    /// Create the folders mutable state lives in.
    pub fn ensure_layout(&self) -> io::Result<()> {
        for dir in [
            &self.data_dir,
            &self.cache_dir,
            &self.logs_dir,
            &self.runtime_dir,
        ] {
            fs::create_dir_all(dir)?;
        }
        Ok(())
    }

    pub fn larp_exe(&self) -> PathBuf {
        self.bin_dir.join("larp.exe")
    }

    pub fn shader_replace_dir(&self) -> PathBuf {
        self.bin_dir.join("shader-replace")
    }

    pub fn fsr_dir(&self) -> PathBuf {
        self.bin_dir.join("fsr")
    }

    pub fn dlss_dir(&self) -> PathBuf {
        self.bin_dir.join("dlss")
    }

    pub fn sdl_folder(&self) -> PathBuf {
        self.bin_dir.clone()
    }

    pub fn play_log(&self) -> PathBuf {
        self.logs_dir.join("play.log")
    }
}

/// `%LOCALAPPDATA%` when the variable names a usable path.
pub fn local_app_data() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Whether a folder accepts a small probe file. Never creates `dir` itself:
/// an app folder that does not exist is not a portable install.
pub fn probe_writable(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let probe = dir.join(format!(".siixseeeven-probe-{}-{nanos}", std::process::id()));
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_install_keeps_state_beside_the_exe() {
        let root = Path::new("C:\\Portable\\SIIXSEEEVEN");
        let paths = AppPaths::resolve_with(root, true, None);
        assert!(paths.portable);
        assert_eq!(paths.data_dir, root.join("data"));
        assert_eq!(paths.cache_dir, root.join("cache"));
        assert_eq!(paths.logs_dir, root.join("logs"));
        assert_eq!(paths.runtime_dir, root.join("runtime"));
        assert_eq!(paths.config_file, root.join(CONFIG_FILE_NAME));
        assert_eq!(paths.bin_dir, root.join("bin"));
        assert_eq!(paths.larp_exe(), root.join("bin").join("larp.exe"));
    }

    #[test]
    fn read_only_install_moves_state_but_keeps_bin() {
        let root = Path::new("C:\\Program Files\\SIIXSEEEVEN");
        let local = Path::new("C:\\State");
        let paths = AppPaths::resolve_with(root, false, Some(local));
        assert!(!paths.portable);
        assert_eq!(paths.app_root, root);
        assert_eq!(paths.bin_dir, root.join("bin"));
        assert_eq!(paths.larp_exe(), root.join("bin").join("larp.exe"));
        assert_eq!(paths.data_dir, local.join(APP_DIR_NAME).join("data"));
        assert_eq!(paths.logs_dir, local.join(APP_DIR_NAME).join("logs"));
        assert_eq!(
            paths.config_file,
            local.join(APP_DIR_NAME).join(CONFIG_FILE_NAME)
        );
    }

    #[test]
    fn missing_local_app_data_falls_back_to_the_app_folder() {
        let root = Path::new("D:\\Games\\Launcher");
        let paths = AppPaths::resolve_with(root, false, None);
        assert!(paths.portable);
        assert_eq!(paths.data_dir, root.join("data"));
    }

    #[test]
    fn a_writable_temp_folder_is_detected_and_laid_out() {
        let dir = tempfile::tempdir().unwrap();
        assert!(probe_writable(dir.path()));
        let paths = AppPaths::from_root(dir.path());
        assert!(paths.portable);
        paths.ensure_layout().unwrap();
        assert!(paths.data_dir.is_dir());
        assert!(paths.cache_dir.is_dir());
        assert!(paths.logs_dir.is_dir());
        assert!(paths.runtime_dir.is_dir());
        // The probe must not leave anything behind.
        let leftovers = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".siixseeeven-probe")
            })
            .count();
        assert_eq!(leftovers, 0);
    }

    #[test]
    fn a_missing_folder_is_not_writable() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!probe_writable(&dir.path().join("does-not-exist")));
    }

    #[test]
    fn derived_folders_match_the_engine_layout() {
        let paths = AppPaths::resolve_with(Path::new("C:\\App"), true, None);
        assert_eq!(
            paths.shader_replace_dir(),
            Path::new("C:\\App\\bin\\shader-replace")
        );
        assert_eq!(paths.fsr_dir(), Path::new("C:\\App\\bin\\fsr"));
        assert_eq!(paths.dlss_dir(), Path::new("C:\\App\\bin\\dlss"));
        assert_eq!(paths.play_log(), Path::new("C:\\App\\logs\\play.log"));
    }
}
