//! User configuration (`siixseeeven.json`) and the small enums the UI and the
//! tuner share.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProfileMode {
    Auto,
    Custom,
}

impl Default for ProfileMode {
    fn default() -> Self {
        Self::Auto
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Resolution {
    #[serde(rename = "1080p")]
    P1080,
    #[serde(rename = "1440p")]
    P1440,
    #[serde(rename = "native")]
    Native,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Upscaler {
    Dlss,
    Fsr,
    Off,
}

impl Upscaler {
    /// The `upscaler` value in the title's `settings.ini`.
    pub fn settings_value(self) -> &'static str {
        match self {
            Self::Dlss => "dlss",
            Self::Fsr => "fsr",
            Self::Off => "off",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpscalerMode {
    Performance,
    Balanced,
    Quality,
    /// DLAA: the upscaler at native resolution (anti-aliasing only).
    Dlaa,
}

impl UpscalerMode {
    pub fn settings_value(self) -> &'static str {
        match self {
            Self::Performance => "performance",
            Self::Balanced => "balanced",
            Self::Quality => "quality",
            Self::Dlaa => "native",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FrameGen {
    Fsr,
    Off,
}

impl FrameGen {
    pub fn settings_value(self) -> &'static str {
        match self {
            Self::Fsr => "2x",
            Self::Off => "off",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConsoleProfile {
    #[serde(rename = "series-s")]
    SeriesS,
    #[serde(rename = "series-x")]
    SeriesX,
}

impl ConsoleProfile {
    pub fn cli_value(self) -> &'static str {
        match self {
            Self::SeriesS => "series-s",
            Self::SeriesX => "series-x",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Prompts {
    Auto,
    Xbox,
    #[serde(rename = "playstation")]
    PlayStation,
}

impl Prompts {
    /// The `LARP_PROMPTS` value the engine understands.
    pub fn env_value(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Xbox => "xbox",
            Self::PlayStation => "playstation",
        }
    }
}

/// Everything the launcher persists. Every field is optional in the file, so
/// newer engines can ignore and older launchers can keep unknown keys.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserConfig {
    pub game_exe: Option<std::path::PathBuf>,
    pub profile_mode: ProfileMode,
    pub resolution: Option<Resolution>,
    pub upscaler: Option<Upscaler>,
    pub upscaler_mode: Option<UpscalerMode>,
    pub sharpening: Option<f32>,
    pub frame_gen: Option<FrameGen>,
    pub console_profile: Option<ConsoleProfile>,
    pub borderless: Option<bool>,
    pub no_tearing: Option<bool>,
    /// Minimize the launcher while the game runs and bring it back on exit.
    #[serde(default = "default_true")]
    pub minimize_on_launch: bool,
    pub prompts: Option<Prompts>,
    pub frame_rate: Option<u32>,
    pub extra_env: BTreeMap<String, String>,
}

impl Default for UserConfig {
    fn default() -> Self {
        Self {
            game_exe: None,
            profile_mode: ProfileMode::Auto,
            resolution: None,
            upscaler: None,
            upscaler_mode: None,
            sharpening: None,
            frame_gen: None,
            console_profile: None,
            borderless: None,
            no_tearing: None,
            minimize_on_launch: true,
            prompts: None,
            frame_rate: None,
            extra_env: BTreeMap::new(),
        }
    }
}

impl UserConfig {
    /// Repair values a hand-edited file could carry: clamp the sharpening and
    /// frame-rate ranges and drop unusable environment overrides.
    pub fn normalize(&mut self) {
        self.sharpening = self
            .sharpening
            .filter(|value| value.is_finite())
            .map(|value| value.clamp(0.0, 1.0));
        self.frame_rate = self.frame_rate.map(|rate| rate.clamp(30, 60));
        self.extra_env.retain(|key, value| {
            !key.is_empty() && !key.contains('\0') && !key.contains('=') && !value.contains('\0')
        });
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|error| format!("Reading {}: {error}", path.display()))?;
        let mut config: Self = serde_json::from_str(&text)
            .map_err(|error| format!("Parsing {}: {error}", path.display()))?;
        config.normalize();
        Ok(config)
    }

    /// Load, or return defaults plus a warning. A missing file is not a
    /// warning (that is a normal first run); the message never names a path.
    pub fn load_or_default(path: &Path) -> (Self, Option<String>) {
        if !path.is_file() {
            return (Self::default(), None);
        }
        match Self::load(path) {
            Ok(config) => (config, None),
            Err(_) => (
                Self::default(),
                Some(
                    "The launcher's settings file could not be read; defaults are used.".to_owned(),
                ),
            ),
        }
    }

    /// Atomic write: a temporary file in the same folder, then rename.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let mut data = serde_json::to_vec_pretty(self).map_err(io::Error::other)?;
        data.push(b'\n');
        let mut temp = tempfile::NamedTempFile::new_in(parent)?;
        temp.write_all(&data)?;
        temp.as_file().sync_all()?;
        temp.persist(path).map_err(|error| error.error)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_auto_and_empty() {
        let config = UserConfig::default();
        assert_eq!(config.profile_mode, ProfileMode::Auto);
        assert_eq!(config.game_exe, None);
        assert!(config.minimize_on_launch);
        assert!(config.extra_env.is_empty());
    }

    #[test]
    fn minimize_on_launch_defaults_to_true_and_keeps_explicit_false() {
        let defaulted: UserConfig = serde_json::from_str(r#"{"game_exe":null}"#).unwrap();
        assert!(defaulted.minimize_on_launch);

        let off: UserConfig = serde_json::from_str(r#"{"minimize_on_launch":false}"#).unwrap();
        assert!(!off.minimize_on_launch);

        let text = serde_json::to_string(&off).unwrap();
        assert!(text.contains("\"minimize_on_launch\":false"));
    }

    #[test]
    fn round_trips_through_json() {
        let mut config = UserConfig::default();
        config.game_exe = Some("D:\\Games\\Title\\game_scarlett_master.exe".into());
        config.resolution = Some(Resolution::P1440);
        config.upscaler = Some(Upscaler::Fsr);
        config.upscaler_mode = Some(UpscalerMode::Balanced);
        config.sharpening = Some(0.4);
        config.frame_gen = Some(FrameGen::Fsr);
        config.console_profile = Some(ConsoleProfile::SeriesX);
        config.borderless = Some(true);
        config.no_tearing = Some(false);
        config.minimize_on_launch = false;
        config.prompts = Some(Prompts::PlayStation);
        config.frame_rate = Some(60);
        config.extra_env.insert("LARP_LOG".into(), "info".into());

        let text = serde_json::to_string(&config).unwrap();
        let mut back: UserConfig = serde_json::from_str(&text).unwrap();
        back.normalize();
        assert_eq!(back, config);
        assert!(text.contains("\"series-x\""));
        assert!(text.contains("\"1440p\""));
    }

    #[test]
    fn unknown_keys_are_ignored_and_missing_ones_defaulted() {
        let mut config: UserConfig = serde_json::from_str(
            r#"{"game_exe":"C:\\Game\\game_scarlett_master.exe","future_option":true}"#,
        )
        .unwrap();
        config.normalize();
        assert_eq!(
            config.game_exe.as_deref(),
            Some(Path::new("C:\\Game\\game_scarlett_master.exe"))
        );
        assert_eq!(config.profile_mode, ProfileMode::Auto);
        assert_eq!(config.sharpening, None);
    }

    #[test]
    fn normalize_clamps_and_drops_bad_overrides() {
        let mut config = UserConfig::default();
        config.sharpening = Some(7.5);
        config.frame_rate = Some(400);
        config.extra_env.insert("".into(), "x".into());
        config.extra_env.insert("LARP_BAD=KEY".into(), "x".into());
        config.extra_env.insert("LARP_OK".into(), "1".into());
        config.normalize();
        assert_eq!(config.sharpening, Some(1.0));
        assert_eq!(config.frame_rate, Some(60));
        assert_eq!(config.extra_env.len(), 1);
        assert_eq!(
            config.extra_env.get("LARP_OK").map(String::as_str),
            Some("1")
        );

        config.sharpening = Some(f32::NAN);
        config.normalize();
        assert_eq!(config.sharpening, None);
    }

    #[test]
    fn save_then_load_creates_folders_and_matches() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("siixseeeven.json");
        let mut config = UserConfig::default();
        config.upscaler = Some(Upscaler::Dlss);
        config.save(&path).unwrap();
        let back = UserConfig::load(&path).unwrap();
        assert_eq!(back, config);
        assert!(path.is_file());
    }

    #[test]
    fn corrupt_files_report_a_warning_and_default() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("siixseeeven.json");
        fs::write(&path, "{not json").unwrap();
        let (config, warning) = UserConfig::load_or_default(&path);
        assert_eq!(config, UserConfig::default());
        assert!(warning.is_some());
    }

    #[test]
    fn enums_use_the_engine_and_json_spellings() {
        assert_eq!(Upscaler::Dlss.settings_value(), "dlss");
        assert_eq!(UpscalerMode::Dlaa.settings_value(), "native");
        assert_eq!(FrameGen::Fsr.settings_value(), "2x");
        assert_eq!(ConsoleProfile::SeriesS.cli_value(), "series-s");
        assert_eq!(Prompts::PlayStation.env_value(), "playstation");
        assert_eq!(
            serde_json::to_string(&Resolution::P1080).unwrap(),
            "\"1080p\""
        );
    }
}
