//! Safe editing of the title's `settings.ini`.
//!
//! Only the six keys the launcher owns are touched
//! (`upscaler`, `upscaler_mode`, `upscaler_sharpening`, `frame_generation`,
//! `frame_generator`, `reflex`). Every other key, comment, blank line and the
//! original line-ending style are preserved byte for byte.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Folder the title stores its settings in.
pub const SETTINGS_FOLDER: &str = "7952987A";
pub const SETTINGS_FILE: &str = "settings.ini";
/// The keys the launcher manages; everything else is the user's.
pub const MANAGED_KEYS: [&str; 6] = [
    "upscaler",
    "upscaler_mode",
    "upscaler_sharpening",
    "frame_generation",
    "frame_generator",
    "reflex",
];

pub fn path(data_dir: &Path) -> PathBuf {
    data_dir.join(SETTINGS_FOLDER).join(SETTINGS_FILE)
}

/// Parse `key = value` lines, ignoring comments and section headers.
#[cfg(test)]
pub fn parse_entries(text: &str) -> BTreeMap<String, String> {
    let mut values = BTreeMap::new();
    for line in text.trim_start_matches('\u{feff}').lines() {
        if let Some((key, value)) = entry(line) {
            values.insert(key.to_owned(), value.to_owned());
        }
    }
    values
}

fn entry(line: &str) -> Option<(&str, &str)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with([';', '#', '[']) {
        return None;
    }
    let (key, value) = line.split_once('=')?;
    let value = value.split([';', '#']).next().unwrap_or_default().trim();
    Some((key.trim(), value))
}

/// Replace the value of a managed key while keeping indentation and the
/// inline comment.
fn rewrite_entry(line: &str, value: &str) -> String {
    let Some((prefix, rest)) = line.split_once('=') else {
        return line.to_owned();
    };
    let after = rest.trim_start();
    let indent = &rest[..rest.len() - after.len()];
    let comment = after
        .find([';', '#'])
        .map(|index| after[index..].trim_end());
    match comment {
        Some(comment) if !comment.is_empty() => format!("{prefix}={indent}{value} {comment}"),
        _ => format!("{prefix}={indent}{value}"),
    }
}

fn is_section_header(line: &str) -> bool {
    line.trim_start().starts_with('[')
}

/// Apply managed-key updates to `text`, leaving everything else untouched.
pub fn merge_managed(text: &str, updates: &BTreeMap<String, String>) -> String {
    if updates.is_empty() {
        return text.to_owned();
    }
    let bom = text.strip_prefix('\u{feff}');
    let (bom, source) = match bom {
        Some(source) => ("\u{feff}", source),
        None => ("", text),
    };
    let newline = if source.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let trailing = source.ends_with('\n');
    let mut lines: Vec<String> = source
        .split('\n')
        .map(|line| line.trim_end_matches('\r').to_owned())
        .collect();
    if trailing {
        lines.pop();
    }

    let mut last: BTreeMap<String, usize> = BTreeMap::new();
    for (index, line) in lines.iter().enumerate() {
        if let Some((key, _)) = entry(line)
            && updates.contains_key(key)
        {
            last.insert(key.to_owned(), index);
        }
    }

    // Where a new managed key goes: inside the [picture] section, or a new
    // section at the end.
    let mut insert_at = None;
    let mut missing: Vec<(&String, &String)> = updates
        .iter()
        .filter(|(key, _)| !last.contains_key(key.as_str()))
        .collect();
    if !missing.is_empty() {
        let section = lines
            .iter()
            .rposition(|line| line.trim().eq_ignore_ascii_case("[picture]"));
        insert_at = Some(match section {
            Some(start) => {
                let end = lines[start + 1..]
                    .iter()
                    .position(|line| is_section_header(line))
                    .map_or(lines.len(), |next| start + 1 + next);
                lines[start + 1..end]
                    .iter()
                    .rposition(|line| entry(line).is_some())
                    .map_or(start + 1, |offset| start + 2 + offset)
            }
            None => {
                if !lines.is_empty() && !lines.last().is_some_and(|line| line.trim().is_empty()) {
                    lines.push(String::new());
                }
                lines.push("[picture]".to_owned());
                lines.len()
            }
        });
    }

    for (key, value) in updates {
        if let Some(&index) = last.get(key.as_str()) {
            lines[index] = rewrite_entry(&lines[index], value);
        }
    }

    if let Some(mut at) = insert_at {
        missing.sort_by(|a, b| a.0.cmp(b.0));
        for (key, value) in missing {
            lines.insert(at, format!("{key} = {value}"));
            at += 1;
        }
    }

    if lines.is_empty() {
        return bom.to_owned();
    }
    let body = lines.join(newline);
    if trailing {
        format!("{bom}{body}{newline}")
    } else {
        format!("{bom}{body}")
    }
}

fn atomic_write(path: &Path, data: &[u8]) -> io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    temp.write_all(data)?;
    temp.as_file().sync_all()?;
    temp.persist(path).map_err(|error| error.error)?;
    Ok(())
}

/// Merge the values into `data\7952987A\settings.ini`, creating it when the
/// title has never run. Returns the file's path.
pub fn apply(data_dir: &Path, updates: &BTreeMap<String, String>) -> io::Result<PathBuf> {
    let unknown: Vec<&String> = updates
        .keys()
        .filter(|key| !MANAGED_KEYS.contains(&key.as_str()))
        .collect();
    if !unknown.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} is not a launcher-managed setting",
                unknown
                    .iter()
                    .map(|k| k.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ));
    }
    let file = path(data_dir);
    let before = match fs::read_to_string(&file) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(error),
    };
    let after = merge_managed(&before, updates);
    if after != before || !file.is_file() {
        atomic_write(&file, after.as_bytes())?;
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn updates(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect()
    }

    const SAMPLE: &str = "\
; larp settings, hand-edited
[picture]
resolution = 1920x1080
upscaler = off ; the title's own
upscaler_mode = native
frame_generation = off
frame_generator = dlss
reflex = off
my_custom_key = keep me

[untested]
mystery = 42
";

    #[test]
    fn updates_managed_keys_and_preserves_everything_else() {
        let out = merge_managed(
            SAMPLE,
            &updates(&[
                ("upscaler", "dlss"),
                ("upscaler_mode", "quality"),
                ("frame_generation", "2x"),
                ("reflex", "boost"),
            ]),
        );
        assert!(out.contains("; larp settings, hand-edited"));
        assert!(out.contains("resolution = 1920x1080"));
        assert!(out.contains("upscaler = dlss ; the title's own"));
        assert!(out.contains("upscaler_mode = quality"));
        assert!(out.contains("frame_generation = 2x"));
        assert!(out.contains("reflex = boost"));
        assert!(out.contains("my_custom_key = keep me"));
        assert!(out.contains("[untested]"));
        assert!(out.contains("mystery = 42"));
        // Comments on untouched keys stay put.
        assert!(out.contains("upscaler = dlss ; the title's own"));
    }

    #[test]
    fn appends_a_missing_managed_key_inside_the_picture_section() {
        let text = "[picture]\nresolution = 1920x1080\n\n[untested]\nmystery = 42\n";
        let out = merge_managed(text, &updates(&[("upscaler_sharpening", "0.4")]));
        let lines: Vec<&str> = out.lines().collect();
        let added = lines
            .iter()
            .position(|line| line.starts_with("upscaler_sharpening"))
            .unwrap();
        let untested = lines.iter().position(|line| *line == "[untested]").unwrap();
        assert!(added < untested);
        assert_eq!(lines[added], "upscaler_sharpening = 0.4");
    }

    #[test]
    fn creates_a_picture_section_when_the_file_has_none() {
        let out = merge_managed(
            "[untested]\nmystery = 42\n",
            &updates(&[("upscaler", "fsr")]),
        );
        assert!(out.contains("[untested]"));
        assert!(out.contains("[picture]"));
        assert!(out.ends_with("upscaler = fsr\n") || out.ends_with("upscaler = fsr"));
    }

    #[test]
    fn preserves_crlf_and_a_bom() {
        let text = "\u{feff}[picture]\r\nupscaler = off\r\ncustom = x\r\n";
        let out = merge_managed(text, &updates(&[("upscaler", "dlss")]));
        assert!(out.starts_with('\u{feff}'));
        assert!(out.contains("upscaler = dlss"));
        assert!(!out.contains("\n") || !out.replace("\r\n", "").contains('\n'));
    }

    #[test]
    fn no_updates_returns_the_text_untouched() {
        assert_eq!(merge_managed(SAMPLE, &BTreeMap::new()), SAMPLE);
    }

    #[test]
    fn a_second_merge_is_idempotent() {
        let once = merge_managed(
            SAMPLE,
            &updates(&[("upscaler", "dlss"), ("reflex", "boost")]),
        );
        let twice = merge_managed(
            &once,
            &updates(&[("upscaler", "dlss"), ("reflex", "boost")]),
        );
        assert_eq!(once, twice);
    }

    #[test]
    fn apply_creates_and_then_rewrites_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = apply(dir.path(), &updates(&[("upscaler", "dlss")])).unwrap();
        assert_eq!(file, dir.path().join(SETTINGS_FOLDER).join(SETTINGS_FILE));
        let first = fs::read_to_string(&file).unwrap();
        assert!(first.contains("[picture]"));
        assert!(first.contains("upscaler = dlss"));

        fs::write(&file, "upscaler = off\nother = 1\n").unwrap();
        apply(dir.path(), &updates(&[("upscaler", "fsr")])).unwrap();
        let second = fs::read_to_string(&file).unwrap();
        assert!(second.contains("upscaler = fsr"));
        assert!(second.contains("other = 1"));
    }

    #[test]
    fn unknown_managed_keys_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let error = apply(dir.path(), &updates(&[("resolution", "1080p")])).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn parse_entries_reads_values_and_ignores_comments() {
        let values = parse_entries(SAMPLE);
        assert_eq!(values.get("upscaler").map(String::as_str), Some("off"));
        assert_eq!(
            values.get("resolution").map(String::as_str),
            Some("1920x1080")
        );
        assert_eq!(values.get("mystery").map(String::as_str), Some("42"));
    }

    #[test]
    fn empty_files_and_trailing_newlines_are_handled() {
        assert_eq!(merge_managed("", &BTreeMap::new()), "");
        let out = merge_managed("", &updates(&[("upscaler", "dlss")]));
        assert!(out.contains("upscaler = dlss"));
        let no_trailing = merge_managed(
            "[picture]\nupscaler = off",
            &updates(&[("upscaler", "fsr")]),
        );
        assert!(!no_trailing.ends_with('\n'));
    }
}
