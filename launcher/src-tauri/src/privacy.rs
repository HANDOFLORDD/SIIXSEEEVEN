//! Privacy scrubbing for exported logs.
//!
//! The launcher's "Export Diagnostic Log" runs every exported line through
//! [`redact_private_text`], which strips the Windows account name, the profile
//! folder, the computer name and the selected game folder before anything is
//! written or copied.

use std::path::Path;

/// Redaction of the current process' environment and an attached game path.
pub fn redact_private_text(input: &str, game_exe: Option<&Path>) -> String {
    redact_with(
        input,
        game_exe,
        std::env::var("USERPROFILE").ok().as_deref(),
        std::env::var("USERNAME").ok().as_deref(),
        std::env::var("COMPUTERNAME").ok().as_deref(),
    )
}

/// Like [`redact_private_text`], with the identity supplied by the caller so
/// the behaviour is testable without touching the process environment.
pub fn redact_with(
    input: &str,
    game_exe: Option<&Path>,
    profile: Option<&str>,
    user: Option<&str>,
    computer: Option<&str>,
) -> String {
    // Longest first, so the whole profile folder becomes `<USER_HOME>` rather
    // than the account name inside it becoming `<USER>` (either is safe, but
    // the former reads better).
    let mut replacements: Vec<(String, &'static str)> = Vec::new();
    push_path(&mut replacements, profile, "<USER_HOME>");
    // Both slash spellings, since logs mix them.
    if let Some(profile) = profile {
        let slashed = profile.replace('\\', "/");
        push_path(&mut replacements, Some(&slashed), "<USER_HOME>");
    }
    if let Some(computer) = computer {
        push_path(&mut replacements, Some(computer), "<PC>");
    }
    if let Some(user) = user {
        push_path(&mut replacements, Some(user), "<USER>");
    }
    if let Some(game) = game_exe {
        if let Some(parent) = game.parent() {
            let parent = parent.to_string_lossy();
            let trimmed = parent.trim_end_matches(['\\', '/']);
            push_path(&mut replacements, Some(trimmed), "<GAME_DIR>");
            let slashed = trimmed.replace('\\', "/");
            push_path(&mut replacements, Some(&slashed), "<GAME_DIR>");
        }
        let exe = game.to_string_lossy();
        push_path(
            &mut replacements,
            Some(exe.trim_end_matches(['\\', '/'])),
            "<GAME_EXE>",
        );
        let slashed = exe.replace('\\', "/");
        push_path(&mut replacements, Some(&slashed), "<GAME_EXE>");
    }
    replacements.retain(|(needle, _)| !needle.is_empty() && needle.len() >= 3);
    replacements.sort_by_key(|(needle, _)| std::cmp::Reverse(needle.len()));
    replace_all_ignore_ascii_case(input, &replacements)
}

fn push_path(
    list: &mut Vec<(String, &'static str)>,
    value: Option<&str>,
    replacement: &'static str,
) {
    if let Some(value) = value {
        let trimmed = value.trim_end_matches(['\\', '/']);
        if !trimmed.is_empty() {
            list.push((trimmed.to_owned(), replacement));
        }
    }
}

/// Single-pass, case-insensitive replacement: a replacement's own text is
/// never rescanned, so `<USER_HOME>` cannot decay into `<<USER>_HOME>`.
fn replace_all_ignore_ascii_case(
    haystack: &str,
    replacements: &[(String, &'static str)],
) -> String {
    let lowered = haystack.to_ascii_lowercase();
    let lowered_needles: Vec<(String, &'static str)> = replacements
        .iter()
        .map(|(needle, replacement)| (needle.to_ascii_lowercase(), *replacement))
        .collect();
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0;
    while cursor < haystack.len() {
        if let Some((needle, replacement)) = lowered_needles
            .iter()
            .find(|(needle, _)| lowered[cursor..].starts_with(needle.as_str()))
        {
            out.push_str(replacement);
            cursor += needle.len();
        } else {
            let ch = haystack[cursor..]
                .chars()
                .next()
                .expect("cursor is on a boundary");
            out.push(ch);
            cursor += ch.len_utf8();
        }
    }
    out
}

/// Read a log file and return it scrubbed, with a short header that never
/// names a local path.
#[cfg(test)]
pub fn anonymized_log(contents: &str, game_exe: Option<&Path>, header: &str) -> String {
    let body = redact_private_text(contents, game_exe);
    format!("{header}\n\n{body}\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Built at run time so the source never contains a profile path.
    fn profile() -> String {
        ["C:", "Users", "Somebody"].join("\\")
    }
    const USER: &str = "Somebody";
    const PC: &str = "DESKTOP-ABC123";
    const GAME: &str = "D:\\My Games\\Example Title\\game_scarlett_master.exe";

    fn scrub(input: &str) -> String {
        let profile = profile();
        redact_with(
            input,
            Some(Path::new(GAME)),
            Some(&profile),
            Some(USER),
            Some(PC),
        )
    }

    #[test]
    fn scrubs_profile_user_pc_and_the_game_folder() {
        let profile = profile();
        let input = format!(
            "opened {profile}\\Documents\\play.log\nuser={USER} pc={PC}\ngame={GAME}\nsaves=D:\\My Games\\Example Title\\saves\\storage\n",
        );
        let out = scrub(&input);
        assert!(!out.contains(&profile), "{out}");
        assert!(!out.contains(USER), "{out}");
        assert!(!out.contains(PC), "{out}");
        assert!(!out.contains("Example Title"), "{out}");
        assert!(out.contains("<USER_HOME>"));
        assert!(out.contains("<USER>"));
        assert!(out.contains("<PC>"));
        assert!(out.contains("<GAME_DIR>"));
        assert!(out.contains("<GAME_EXE>"));
    }

    #[test]
    fn is_case_insensitive_and_handles_both_slashes() {
        let profile = profile();
        let slashed = profile.replace('\\', "/");
        let input = format!(
            "{}/log and {}\\log",
            slashed.to_lowercase(),
            profile.to_uppercase()
        );
        let out = scrub(&input);
        assert_eq!(out, "<USER_HOME>/log and <USER_HOME>\\log");
    }

    #[test]
    fn leaves_unrelated_text_alone() {
        let input = "shader warmup: 12/86 pipelines\nswap chain created\n";
        assert_eq!(scrub(input), input);
    }

    #[test]
    fn replacement_text_is_not_rescanned_into_a_leak() {
        // A user named like the replacement token must not break the pass.
        let out = redact_with("hello USER", None, None, Some("USER"), Some("PC"));
        assert_eq!(out, "hello <USER>");
    }

    #[test]
    fn missing_identity_is_harmless() {
        let out = redact_with("plain text", None, None, None, None);
        assert_eq!(out, "plain text");
    }

    #[test]
    fn short_needles_are_not_replaced() {
        // One- and two-character account names would shred the log.
        let out = redact_with("a b c", None, None, Some("a"), Some("bc"));
        assert_eq!(out, "a b c");
    }

    #[test]
    fn anonymized_log_adds_a_header_and_scrubs() {
        let profile = std::env::var("USERPROFILE").unwrap_or_default();
        let text = anonymized_log(
            &format!("started {profile}\\x"),
            Some(Path::new(GAME)),
            "SIIXSEEEVEN diagnostic log",
        );
        assert!(text.starts_with("SIIXSEEEVEN diagnostic log\n\n"));
        if !profile.is_empty() {
            assert!(!text.contains(&profile), "{text}");
        }
        assert!(!text.contains("Example Title"), "{text}");
    }
}
