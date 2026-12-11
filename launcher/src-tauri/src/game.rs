//! Finding and validating the game executable.
//!
//! The launcher accepts either the game folder or the `.exe` itself, and on a
//! first run it looks through the usual non-personal drive folders. Nothing
//! here hardcodes a local path.

use std::collections::VecDeque;
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::Serialize;

/// The title's main executable.
pub const GAME_EXE: &str = "game_scarlett_master.exe";
/// DLLs the title loads beside itself; missing ones explain most cryptic exits.
pub const SIBLING_DLLS: [&str; 2] = ["xboxbvhbuilder.dll", "amd_fidelityfx_loader_xbox.dll"];
/// Below this the file is a launcher stub, not a game.
const MIN_EXE_BYTES: u64 = 1 << 20;
const PE32_PLUS_MACHINE: u16 = 0x8664;
const MAX_AUTODETECT_DIRS: usize = 768;
const AUTODETECT_DEPTH: usize = 3;

/// Folders `A..Z:\` that exist, in drive order.
pub fn drive_roots() -> Vec<PathBuf> {
    (b'A'..=b'Z')
        .map(|letter| PathBuf::from(format!("{}:\\", letter as char)))
        .filter(|root| root.is_dir())
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GameError {
    NotFound(String),
    NotAFile(String),
    NotExecutable(String),
    TooSmall(String),
    NotPe64(String),
    Io(String),
}

impl fmt::Display for GameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(path) => write!(f, "No {GAME_EXE} was found in {path}."),
            Self::NotAFile(path) => write!(f, "{path} is not a file."),
            Self::NotExecutable(path) => {
                write!(f, "{path} is not a Windows executable (no MZ header).")
            }
            Self::TooSmall(path) => {
                write!(f, "{path} is too small to be the game executable.")
            }
            Self::NotPe64(path) => {
                write!(f, "{path} is not a 64-bit Windows executable.")
            }
            Self::Io(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for GameError {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GameAttachment {
    pub exe: PathBuf,
    /// Non-fatal problems the UI should show as an amber note.
    pub warnings: Vec<String>,
}

/// Resolve a folder or `.exe` selection into a validated game executable.
pub fn resolve_selection(selection: &Path) -> Result<GameAttachment, GameError> {
    let exe = if selection.is_dir() {
        find_in_dir(selection, 2)
            .ok_or_else(|| GameError::NotFound(selection.display().to_string()))?
    } else {
        selection.to_path_buf()
    };
    let attachment = validate_game(&exe)?;
    Ok(attachment)
}

/// Validate the executable and report the sibling DLLs it is missing.
pub fn validate_game(exe: &Path) -> Result<GameAttachment, GameError> {
    validate_exe(exe)?;
    let mut warnings = Vec::new();
    let name = exe
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default();
    if !name.eq_ignore_ascii_case(GAME_EXE) {
        warnings.push(format!(
            "The selected file is {name}, not {GAME_EXE}; make sure it is the game's main executable."
        ));
    }
    let folder = exe.parent().unwrap_or_else(|| Path::new("."));
    let missing: Vec<&str> = SIBLING_DLLS
        .iter()
        .copied()
        .filter(|dll| !folder.join(dll).is_file())
        .collect();
    if !missing.is_empty() {
        warnings.push(format!(
            "{} is missing beside the game executable; the game may fail to start.",
            missing.join(" and ")
        ));
    }
    Ok(GameAttachment {
        exe: exe.to_path_buf(),
        warnings,
    })
}

/// Cheap PE32+ check: MZ, a sane `e_lfanew`, the PE signature and the x64
/// machine word. No section mapping, no loading.
pub fn validate_exe(path: &Path) -> Result<(), GameError> {
    let meta = fs::metadata(path).map_err(|error| match error.kind() {
        std::io::ErrorKind::NotFound => GameError::NotAFile(path.display().to_string()),
        _ => GameError::Io(format!("Reading {}: {error}", path.display())),
    })?;
    if !meta.is_file() {
        return Err(GameError::NotAFile(path.display().to_string()));
    }
    if meta.len() < MIN_EXE_BYTES {
        return Err(GameError::TooSmall(path.display().to_string()));
    }
    let mut file = File::open(path)
        .map_err(|error| GameError::Io(format!("Opening {}: {error}", path.display())))?;
    let mut dos = [0u8; 64];
    file.read_exact(&mut dos)
        .map_err(|error| GameError::Io(format!("Reading {}: {error}", path.display())))?;
    if &dos[0..2] != b"MZ" {
        return Err(GameError::NotExecutable(path.display().to_string()));
    }
    let pe_offset = u32::from_le_bytes([dos[0x3C], dos[0x3D], dos[0x3E], dos[0x3F]]) as u64;
    if pe_offset < 64 || pe_offset + 24 > meta.len() {
        return Err(GameError::NotPe64(path.display().to_string()));
    }
    file.seek(SeekFrom::Start(pe_offset))
        .map_err(|error| GameError::Io(format!("Seeking {}: {error}", path.display())))?;
    let mut header = [0u8; 24];
    file.read_exact(&mut header)
        .map_err(|error| GameError::Io(format!("Reading {}: {error}", path.display())))?;
    if &header[0..4] != b"PE\0\0" {
        return Err(GameError::NotExecutable(path.display().to_string()));
    }
    let machine = u16::from_le_bytes([header[4], header[5]]);
    if machine != PE32_PLUS_MACHINE {
        return Err(GameError::NotPe64(path.display().to_string()));
    }
    Ok(())
}

/// Breadth-first search for `game_scarlett_master.exe`, `depth` folders deep.
pub fn find_in_dir(dir: &Path, depth: usize) -> Option<PathBuf> {
    let mut queue = VecDeque::from([(dir.to_path_buf(), 0usize)]);
    while let Some((current, level)) = queue.pop_front() {
        let direct = current.join(GAME_EXE);
        if direct.is_file() {
            return Some(direct);
        }
        if level >= depth {
            continue;
        }
        for child in sorted_subdirs(&current) {
            queue.push_back((child, level + 1));
        }
    }
    None
}

/// Look for the game on the usual non-personal drive folders:
/// `<root>\Games\<title>\game\`, `<root>\<title>\game\` and the same one
/// folder shallower, at most [`AUTODETECT_DEPTH`] deep.
pub fn autodetect(roots: &[PathBuf]) -> Option<PathBuf> {
    for root in roots {
        if !root.is_dir() {
            continue;
        }
        let mut queue = VecDeque::from([(root.clone(), 0usize)]);
        let mut visited = 0usize;
        while let Some((current, level)) = queue.pop_front() {
            if visited >= MAX_AUTODETECT_DIRS {
                break;
            }
            visited += 1;
            for candidate in [current.join(GAME_EXE), current.join("game").join(GAME_EXE)] {
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
            if level >= AUTODETECT_DEPTH {
                continue;
            }
            for child in sorted_subdirs(&current) {
                if is_skipped_dir(&child) {
                    continue;
                }
                queue.push_back((child, level + 1));
            }
        }
    }
    None
}

fn sorted_subdirs(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .map(|entry| entry.path())
        .collect();
    dirs.sort();
    dirs
}

fn is_skipped_dir(path: &Path) -> bool {
    const SKIPPED: [&str; 18] = [
        "windows",
        "windowsapps",
        "$recycle.bin",
        "system volume information",
        "program files",
        "program files (x86)",
        "programdata",
        "users",
        "perflogs",
        "recovery",
        "$winreagent",
        "config.msi",
        "msocache",
        "appdata",
        "node_modules",
        "target",
        "temp",
        "tmp",
    ];
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    name.starts_with('.')
        || SKIPPED.contains(&name.as_str())
        || name == "intel"
        || name == "amd"
        || name == "nvidia"
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_pe(path: &Path, machine: u16, size: u64) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut data = vec![0u8; 0x200];
        data[0] = b'M';
        data[1] = b'Z';
        data[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        data[0x80..0x84].copy_from_slice(b"PE\0\0");
        data[0x84..0x86].copy_from_slice(&machine.to_le_bytes());
        let mut file = File::create(path).unwrap();
        file.write_all(&data).unwrap();
        file.set_len(size).unwrap();
    }

    fn game_folder(root: &Path) -> PathBuf {
        let folder = root.join("Games").join("My Title").join("game");
        let exe = folder.join(GAME_EXE);
        write_pe(&exe, PE32_PLUS_MACHINE, 2 << 20);
        for dll in SIBLING_DLLS {
            fs::write(folder.join(dll), b"stub").unwrap();
        }
        folder
    }

    #[test]
    fn accepts_the_game_folder_and_finds_the_exe_two_levels_down() {
        let dir = tempfile::tempdir().unwrap();
        let folder = game_folder(dir.path());
        let attached =
            resolve_selection(dir.path().join("Games").join("My Title").as_path()).unwrap();
        assert_eq!(attached.exe, folder.join(GAME_EXE));
        assert!(attached.warnings.is_empty(), "{:?}", attached.warnings);
    }

    #[test]
    fn accepts_the_exe_directly() {
        let dir = tempfile::tempdir().unwrap();
        let folder = game_folder(dir.path());
        let attached = resolve_selection(&folder.join(GAME_EXE)).unwrap();
        assert_eq!(attached.exe, folder.join(GAME_EXE));
    }

    #[test]
    fn rejects_a_text_file_and_a_32_bit_exe() {
        let dir = tempfile::tempdir().unwrap();
        let text = dir.path().join(GAME_EXE);
        fs::write(&text, vec![b'x'; 2 << 20]).unwrap();
        assert!(matches!(
            resolve_selection(&text),
            Err(GameError::NotExecutable(_))
        ));

        let pe32 = dir.path().join("pe32.exe");
        write_pe(&pe32, 0x014C, 2 << 20);
        assert!(matches!(
            resolve_selection(&pe32),
            Err(GameError::NotPe64(_))
        ));
    }

    #[test]
    fn rejects_stubs_and_missing_folders() {
        let dir = tempfile::tempdir().unwrap();
        let stub = dir.path().join("stub.exe");
        write_pe(&stub, PE32_PLUS_MACHINE, 4096);
        assert!(matches!(
            resolve_selection(&stub),
            Err(GameError::TooSmall(_))
        ));

        let missing = dir.path().join("nothing-here");
        assert!(matches!(
            resolve_selection(&missing),
            Err(GameError::NotAFile(_))
        ));

        let empty = dir.path().join("empty");
        fs::create_dir(&empty).unwrap();
        assert!(matches!(
            resolve_selection(&empty),
            Err(GameError::NotFound(_))
        ));
    }

    #[test]
    fn a_differently_named_exe_is_accepted_with_a_warning() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("other.exe");
        write_pe(&exe, PE32_PLUS_MACHINE, 2 << 20);
        let attached = resolve_selection(&exe).unwrap();
        assert!(
            attached
                .warnings
                .iter()
                .any(|w| w.contains("not game_scarlett_master.exe"))
        );
        assert!(
            attached
                .warnings
                .iter()
                .any(|w| w.contains("xboxbvhbuilder.dll"))
        );
    }

    #[test]
    fn autodetect_walks_the_games_folder_pattern() {
        let dir = tempfile::tempdir().unwrap();
        let folder = game_folder(dir.path());
        let found = autodetect(&[dir.path().to_path_buf()]).unwrap();
        assert_eq!(found, folder.join(GAME_EXE));
    }

    #[test]
    fn autodetect_skips_system_folders() {
        let dir = tempfile::tempdir().unwrap();
        let decoy = dir.path().join("Windows").join("system32");
        write_pe(&decoy.join(GAME_EXE), PE32_PLUS_MACHINE, 2 << 20);
        assert_eq!(autodetect(&[dir.path().to_path_buf()]), None);
    }

    #[test]
    fn autodetect_handles_missing_and_empty_roots() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(autodetect(&[dir.path().join("nope")]), None);
        assert_eq!(autodetect(&[]), None);
    }

    #[test]
    fn drive_roots_are_formatted_as_drive_letters() {
        for root in drive_roots() {
            let text = root.to_string_lossy().to_string();
            assert_eq!(text.len(), 3, "{text}");
            assert!(text.ends_with(":\\"));
        }
    }

    #[test]
    fn find_in_dir_respects_the_depth_limit() {
        let dir = tempfile::tempdir().unwrap();
        let deep = dir.path().join("a").join("b").join("c");
        write_pe(&deep.join(GAME_EXE), PE32_PLUS_MACHINE, 2 << 20);
        assert_eq!(find_in_dir(dir.path(), 2), None);
        assert!(find_in_dir(dir.path(), 3).is_some());
    }
}
