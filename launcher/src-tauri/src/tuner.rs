//! SIIXSEEEVEN v1.0's dynamic auto-tuner.
//!
//! One pure function turns the detected hardware and the user's overrides into
//! the exact command line and environment the engine runs with. The tier
//! matrix is the champion configuration measured on the reference 8 GB RTX
//! 3070, scaled to 6 GB and 12 GB+ cards.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::config::{
    ConsoleProfile, FrameGen, Prompts, Resolution, Upscaler, UpscalerMode, UserConfig,
};
use crate::hardware::HardwareInfo;
use crate::paths::AppPaths;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VramTier {
    #[serde(rename = "compact-6gb")]
    Compact6Gb,
    #[serde(rename = "champion-8gb")]
    Champion8Gb,
    #[serde(rename = "ultra-12gb-plus")]
    Ultra12GbPlus,
}

impl VramTier {
    pub fn from_vram(vram_mb: u64) -> Self {
        if vram_mb < 7_000 {
            Self::Compact6Gb
        } else if vram_mb < 10_500 {
            Self::Champion8Gb
        } else {
            Self::Ultra12GbPlus
        }
    }

    pub fn badge(self) -> &'static str {
        match self {
            Self::Compact6Gb => "6 GB VRAM Shield",
            Self::Champion8Gb => "8 GB Champion",
            Self::Ultra12GbPlus => "12 GB+ Ultra",
        }
    }

    pub fn stream_budget_mb(self) -> u32 {
        match self {
            Self::Compact6Gb => 2100,
            Self::Champion8Gb => 2700,
            Self::Ultra12GbPlus => 3600,
        }
    }

    pub fn mip_backlog_mb(self) -> u32 {
        match self {
            Self::Compact6Gb => 160,
            Self::Champion8Gb => 192,
            Self::Ultra12GbPlus => 256,
        }
    }

    pub fn rt_kept_limit_mib(self) -> u32 {
        match self {
            Self::Compact6Gb => 48,
            Self::Champion8Gb => 64,
            Self::Ultra12GbPlus => 96,
        }
    }

    /// The badge the UI shows under the hardware pill.
    pub fn explanation(self) -> &'static str {
        match self {
            Self::Compact6Gb => "6 GB VRAM Shield Active (-1.6 GB SIIXSEEEVEN engine)",
            Self::Champion8Gb => "8 GB Champion profile Active (-1.6 GB SIIXSEEEVEN engine)",
            Self::Ultra12GbPlus => "12 GB+ Ultra profile Active (-1.6 GB SIIXSEEEVEN engine)",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LaunchPlan {
    pub tier: VramTier,
    pub tier_badge: String,
    pub vram_savings_hint: String,
    pub console_profile: ConsoleProfile,
    pub stream_budget_mb: u32,
    pub upscaler: Upscaler,
    pub upscaler_mode: UpscalerMode,
    pub frame_gen: FrameGen,
    pub sharpening: f32,
    pub reflex: &'static str,
    pub resolution: Resolution,
    /// Arguments after `larp.exe run <game>`.
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    /// The six `settings.ini` keys the launcher manages.
    pub settings: BTreeMap<String, String>,
    pub experimental_gpu_warning: Option<String>,
    pub notes: Vec<String>,
}

/// System RAM tier for `LARP_ARENA_KEEP`.
pub fn arena_keep_mb(system_ram_gb: u64) -> u32 {
    if system_ram_gb >= 24 {
        256
    } else if system_ram_gb >= 16 {
        128
    } else {
        0
    }
}

/// MMCSS relay only wins with enough cores; 6-core parts regress.
pub fn mmcss_relay(cpu_threads: usize) -> u32 {
    if cpu_threads > 12 { 1 } else { 0 }
}

pub fn compute_launch_plan(hw: &HardwareInfo, cfg: &UserConfig, paths: &AppPaths) -> LaunchPlan {
    let tier = VramTier::from_vram(hw.vram_mb);
    let nvidia = hw.vendor.is_nvidia();
    let mut notes = Vec::new();

    // Upscaler: NVIDIA-first, honest FSR fallback everywhere else.
    let upscaler = match cfg.upscaler {
        Some(Upscaler::Off) => Upscaler::Off,
        Some(Upscaler::Dlss) if !nvidia => {
            notes.push(
                "DLSS needs an NVIDIA RTX GPU; FSR 3.1 is used instead on this card.".to_owned(),
            );
            Upscaler::Fsr
        }
        Some(upscaler) => upscaler,
        None if nvidia => Upscaler::Dlss,
        None => Upscaler::Fsr,
    };

    // Resolution: 1440p only where both the monitor and the card can carry it.
    let resolution = cfg.resolution.unwrap_or(match tier {
        VramTier::Compact6Gb | VramTier::Champion8Gb => Resolution::P1080,
        VramTier::Ultra12GbPlus => {
            if hw.display_height >= 1440 && hw.vram_mb >= 12_000 {
                Resolution::P1440
            } else {
                Resolution::P1080
            }
        }
    });

    let upscaler_mode = cfg
        .upscaler_mode
        .unwrap_or_else(|| match (resolution, tier) {
            (Resolution::Native, _) => UpscalerMode::Dlaa,
            (_, VramTier::Compact6Gb) => UpscalerMode::Balanced,
            _ => UpscalerMode::Quality,
        });

    let frame_gen = if upscaler == Upscaler::Off {
        if cfg.frame_gen == Some(FrameGen::Fsr) {
            notes.push(
                "Frame generation needs an upscaler; it stays off while the upscaler is off."
                    .to_owned(),
            );
        }
        FrameGen::Off
    } else {
        cfg.frame_gen.unwrap_or(FrameGen::Fsr)
    };

    let sharpening = cfg
        .sharpening
        .unwrap_or(if upscaler == Upscaler::Off { 0.0 } else { 0.4 });

    let console_profile = cfg.console_profile.unwrap_or(ConsoleProfile::SeriesS);
    let stream_budget_mb = tier.stream_budget_mb();

    if hw.hags_enabled == Some(false) {
        notes.push(
            "Hardware-accelerated GPU scheduling (HAGS) is off; turning it on can improve frame pacing (Windows Settings > System > Display > Graphics > Change default graphics settings)."
                .to_owned(),
        );
    }
    if !hw.vc_runtime_present {
        notes.push(
            "The Microsoft Visual C++ 2015-2022 x64 runtime was not found; install it if the game or a launcher component fails to start."
                .to_owned(),
        );
    }

    let mut env = BTreeMap::new();
    let mut put = |key: &str, value: String| {
        env.insert(key.to_owned(), value);
    };

    // Universal SIIXSEEEVEN v1.0 wins: VRAM shield, pacing and streaming.
    put("LARP_OPT_ASYNC_FG", "0".into());
    put("LARP_FG_PACE_MADE", "0".into());
    put("LARP_STREAM_BUDGET_MODE", "categories".into());
    put("LARP_OPT_TIGHT_ALIGNMENT", "1".into());
    put("LARP_RESIDENCY_ALIAS_POOL", "1".into());
    put("LARP_RESIDENCY_PRIORITY", "0".into());
    put("LARP_OPT_NOT_ZEROED", "1".into());
    put("LARP_OPT_RT_REHYDRATE_COMPACT", "1".into());
    put("LARP_DRIVER_CACHE_TRIM", "once".into());
    put("LARP_OPT_STAGING_LARGE_POOL", "1".into());
    put("LARP_OPT_COPY_DESC_FAST", "1".into());
    put("LARP_OPT_SKIP_UNTOUCHED_LISTS", "1".into());
    put("LARP_OPT_DEDUP_TARGETS", "1".into());
    put("LARP_FOLD_SENDS", "1".into());
    put("LARP_OPT_FENCE_WAIT", "1".into());
    put("LARP_OPT_NIS_DIRECT", "1".into());
    put("LARP_OPT_NIS_FP16", "1".into());
    put("LARP_BATCH_MIP_BARRIERS", "1".into());
    put("LARP_DISCARD_RESOURCE", "1".into());
    put("LARP_SLAB_FREELIST", "0".into());
    put("LARP_VRS_SHADERS", "0".into());
    put("LARP_KEEP_WORLD_LOAD", "1".into());
    put("LARP_PIPELINE_WAIT_MS", "4".into());
    put("LARP_WARM_DRAWN_ONLY", "1".into());
    put(
        "LARP_NO_TEARING",
        u8::from(cfg.no_tearing.unwrap_or(true)).to_string(),
    );
    put(
        "LARP_PROMPTS",
        cfg.prompts.unwrap_or(Prompts::Auto).env_value().to_owned(),
    );
    put(
        "LARP_FRAME_RATE",
        cfg.frame_rate.unwrap_or(60).clamp(30, 60).to_string(),
    );
    put("MIMALLOC_PURGE_DELAY", "-1".into());
    put("MIMALLOC_PURGE_DECOMMITS", "0".into());

    // Tier's streaming budgets.
    put("LARP_MIP_TIME_BUDGET_MS", "4".into());
    put("LARP_MIP_MAX_BACKLOG_MB", tier.mip_backlog_mb().to_string());
    put("LARP_MIP_VALVE_BUDGET_MS", "10".into());
    put("LARP_MIP_EMERGENCY_BUDGET_MS", "14".into());
    put(
        "LARP_RT_KEPT_LIMIT_MIB",
        tier.rt_kept_limit_mib().to_string(),
    );

    // System RAM and CPU tiers.
    put(
        "LARP_ARENA_KEEP",
        arena_keep_mb(hw.system_ram_gb).to_string(),
    );
    put("LARP_MMCSS_RELAY", mmcss_relay(hw.cpu_threads).to_string());

    // Vendor-specific compiler and math paths.
    if nvidia {
        put("LARP_HOST_FLOAT", "1".into());
        put("LARP_OPT_NVIDIA_UNIFORM_HANDLES", "1".into());
        put("LARP_OPT_MS_CLAMP_LANES", "1".into());
        put("LARP_OPT_STRENGTH_REDUCE_MUL", "1".into());
        put("LARP_SHADER_OPT_V3", "1".into());
        put("LARP_SHADER_OPT_V3_MASK", "0x9FF".into());
        put("LARP_SHADER_FAST_LEGACY_MUL", "3".into());
        put("LARP_SHADER_OPT_V2", "1".into());
        put("LARP_SHADER_OPT_V2_MASK", "0x73".into());
        put("LARP_SHADER_ELIDE_SELECTS", "1".into());
        put("LARP_SHADER_SPLIT_I64_CMP", "1".into());
        put("LARP_SHADER_GUESS_WIDEN", "1".into());
        put("LARP_FAST_SHADER", "1".into());
    } else {
        put("LARP_HOST_FLOAT", "0".into());
        put("LARP_OPT_NVIDIA_UNIFORM_HANDLES", "0".into());
        put("LARP_SHADER_OPT_V3", "0".into());
        put("LARP_SHADER_OPT_V2", "0".into());
    }

    // Runtime folders derived from the install, never from a hardcoded path.
    let path_env = |path: &Path| path.to_string_lossy().to_string();
    put("LARP_CACHE_DIR", path_env(&paths.cache_dir));
    put("LARP_DATA_DIR", path_env(&paths.data_dir));
    put("LARP_DLSS_PATH", path_env(&paths.dlss_dir()));
    put("LARP_FSR_PATH", path_env(&paths.fsr_dir()));
    put("LARP_SDL_PATH", path_env(&paths.sdl_folder()));

    for (key, value) in &cfg.extra_env {
        env.insert(key.clone(), value.clone());
    }

    let args = vec![
        "--execute".to_owned(),
        "--console".to_owned(),
        console_profile.cli_value().to_owned(),
        "--stream-budget".to_owned(),
        stream_budget_mb.to_string(),
        "--".to_owned(),
        "-skipToIIS".to_owned(),
    ];

    let mut settings = BTreeMap::new();
    settings.insert("upscaler".to_owned(), upscaler.settings_value().to_owned());
    settings.insert(
        "upscaler_mode".to_owned(),
        upscaler_mode.settings_value().to_owned(),
    );
    settings.insert(
        "upscaler_sharpening".to_owned(),
        format_sharpening(sharpening),
    );
    settings.insert(
        "frame_generation".to_owned(),
        frame_gen.settings_value().to_owned(),
    );
    settings.insert("frame_generator".to_owned(), "fsr".to_owned());
    settings.insert(
        "reflex".to_owned(),
        if nvidia { "boost" } else { "off" }.to_owned(),
    );

    let tier_badge = tier.badge().to_owned();
    LaunchPlan {
        tier,
        tier_badge,
        vram_savings_hint: tier.explanation().to_owned(),
        console_profile,
        stream_budget_mb,
        upscaler,
        upscaler_mode,
        frame_gen,
        sharpening,
        reflex: if nvidia { "boost" } else { "off" },
        resolution,
        args,
        env,
        settings,
        experimental_gpu_warning: if nvidia {
            None
        } else {
            Some(format!(
                "SIIXSEEEVEN v1.0 is tuned & verified for NVIDIA RTX. Running in untested safe mode for {} GPUs (FSR 3.1, NVIDIA-only flags disabled).",
                hw.vendor.label()
            ))
        },
        notes,
    }
}

/// The six `settings.ini` values accept one decimal place for sharpening.
fn format_sharpening(value: f32) -> String {
    let clamped = value.clamp(0.0, 1.0);
    if clamped <= f32::EPSILON {
        return "off".to_owned();
    }
    let rounded = (clamped * 10.0).round() / 10.0;
    let text = format!("{rounded:.1}");
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{VENDOR_AMD, VENDOR_INTEL, VENDOR_NVIDIA};
    use std::path::PathBuf;

    fn paths() -> AppPaths {
        AppPaths::resolve_with(Path::new("C:\\SIIXSEEEVEN"), true, None)
    }

    fn plan(vendor: u32, vram_mb: u64, ram_gb: u64, threads: usize) -> LaunchPlan {
        let mut hw = HardwareInfo::synthetic("Test GPU", vendor, vram_mb, ram_gb, threads);
        hw.display_height = 1080;
        compute_launch_plan(&hw, &UserConfig::default(), &paths())
    }

    #[test]
    fn six_gigabyte_nvidia_gets_the_compact_shield() {
        let plan = plan(VENDOR_NVIDIA, 6144, 16, 8);
        assert_eq!(plan.tier, VramTier::Compact6Gb);
        assert_eq!(plan.stream_budget_mb, 2100);
        assert_eq!(plan.env["LARP_MIP_MAX_BACKLOG_MB"], "160");
        assert_eq!(plan.env["LARP_RT_KEPT_LIMIT_MIB"], "48");
        assert_eq!(plan.env["LARP_ARENA_KEEP"], "128");
        assert_eq!(plan.env["LARP_MMCSS_RELAY"], "0");
        assert_eq!(plan.upscaler, Upscaler::Dlss);
        assert_eq!(plan.upscaler_mode, UpscalerMode::Balanced);
        assert_eq!(plan.frame_gen, FrameGen::Fsr);
        assert_eq!(plan.reflex, "boost");
        assert!(plan.experimental_gpu_warning.is_none());
        assert_eq!(plan.tier_badge, "6 GB VRAM Shield");
        assert!(plan.vram_savings_hint.contains("-1.6 GB"));
        assert!(plan.settings["upscaler_sharpening"] == "0.4");
    }

    #[test]
    fn eight_gigabyte_nvidia_matches_the_champion_profile() {
        let plan = plan(VENDOR_NVIDIA, 8192, 32, 16);
        assert_eq!(plan.tier, VramTier::Champion8Gb);
        assert_eq!(plan.tier_badge, "8 GB Champion");
        assert_eq!(plan.stream_budget_mb, 2700);
        assert_eq!(plan.env["LARP_ARENA_KEEP"], "256");
        assert_eq!(plan.env["LARP_MMCSS_RELAY"], "1");
        assert_eq!(plan.upscaler_mode, UpscalerMode::Quality);
        assert_eq!(plan.env["LARP_SHADER_OPT_V3"], "1");
        assert_eq!(plan.env["LARP_SHADER_OPT_V3_MASK"], "0x9FF");
        assert_eq!(plan.env["LARP_OPT_NVIDIA_UNIFORM_HANDLES"], "1");
        assert_eq!(
            plan.args,
            vec![
                "--execute",
                "--console",
                "series-s",
                "--stream-budget",
                "2700",
                "--",
                "-skipToIIS"
            ]
        );
    }

    #[test]
    fn ultra_tier_picks_1440p_only_on_a_1440p_monitor() {
        let mut hw = HardwareInfo::synthetic("RTX 4070", VENDOR_NVIDIA, 12288, 32, 16);
        hw.display_height = 1440;
        let plan = compute_launch_plan(&hw, &UserConfig::default(), &paths());
        assert_eq!(plan.tier, VramTier::Ultra12GbPlus);
        assert_eq!(plan.resolution, Resolution::P1440);
        assert_eq!(plan.stream_budget_mb, 3600);
        assert_eq!(plan.env["LARP_MIP_MAX_BACKLOG_MB"], "256");

        hw.display_height = 1080;
        let plan = compute_launch_plan(&hw, &UserConfig::default(), &paths());
        assert_eq!(plan.resolution, Resolution::P1080);
    }

    #[test]
    fn a_twelve_gigabyte_card_on_a_1080p_monitor_stays_1080p() {
        let plan = plan(VENDOR_NVIDIA, 12288, 32, 16);
        assert_eq!(plan.tier, VramTier::Ultra12GbPlus);
        assert_eq!(plan.resolution, Resolution::P1080);
    }

    #[test]
    fn amd_and_intel_get_an_honest_fsr_fallback() {
        for vendor in [VENDOR_AMD, VENDOR_INTEL] {
            let plan = plan(vendor, 8192, 32, 16);
            assert_eq!(plan.upscaler, Upscaler::Fsr);
            assert_eq!(plan.reflex, "off");
            assert_eq!(plan.env["LARP_HOST_FLOAT"], "0");
            assert_eq!(plan.env["LARP_OPT_NVIDIA_UNIFORM_HANDLES"], "0");
            assert_eq!(plan.env["LARP_SHADER_OPT_V3"], "0");
            assert_eq!(plan.env["LARP_SHADER_OPT_V2"], "0");
            let warning = plan.experimental_gpu_warning.as_deref().unwrap();
            assert!(warning.contains("tuned & verified for NVIDIA RTX"));
            assert!(warning.contains("untested safe mode"));
            assert_eq!(plan.settings["reflex"], "off");
            assert!(!plan.env.contains_key("LARP_OPT_MS_CLAMP_LANES"));
        }
    }

    #[test]
    fn sixteen_gigabyte_amd_is_ultra_but_still_warns() {
        let plan = plan(VENDOR_AMD, 16384, 32, 16);
        assert_eq!(plan.tier, VramTier::Ultra12GbPlus);
        assert!(plan.experimental_gpu_warning.is_some());
        assert_eq!(plan.upscaler, Upscaler::Fsr);
    }

    #[test]
    fn cpu_and_ram_tiers_follow_the_matrix() {
        assert_eq!(mmcss_relay(8), 0);
        assert_eq!(mmcss_relay(12), 0);
        assert_eq!(mmcss_relay(16), 1);
        assert_eq!(mmcss_relay(24), 1);
        assert_eq!(arena_keep_mb(8), 0);
        assert_eq!(arena_keep_mb(15), 0);
        assert_eq!(arena_keep_mb(16), 128);
        assert_eq!(arena_keep_mb(23), 128);
        assert_eq!(arena_keep_mb(24), 256);
        assert_eq!(arena_keep_mb(64), 256);
    }

    #[test]
    fn tier_boundaries_are_exact() {
        assert_eq!(VramTier::from_vram(6999), VramTier::Compact6Gb);
        assert_eq!(VramTier::from_vram(7000), VramTier::Champion8Gb);
        assert_eq!(VramTier::from_vram(10499), VramTier::Champion8Gb);
        assert_eq!(VramTier::from_vram(10500), VramTier::Ultra12GbPlus);
    }

    #[test]
    fn custom_overrides_win_over_the_autotuner() {
        let hw = HardwareInfo::synthetic("Test", VENDOR_NVIDIA, 8192, 32, 16);
        let mut cfg = UserConfig::default();
        cfg.profile_mode = crate::config::ProfileMode::Custom;
        cfg.console_profile = Some(ConsoleProfile::SeriesX);
        cfg.upscaler_mode = Some(UpscalerMode::Performance);
        cfg.sharpening = Some(0.7);
        cfg.prompts = Some(Prompts::Xbox);
        cfg.no_tearing = Some(false);
        cfg.frame_rate = Some(40);
        cfg.extra_env.insert("LARP_LOG".into(), "info".into());
        let plan = compute_launch_plan(&hw, &cfg, &paths());
        assert_eq!(plan.console_profile, ConsoleProfile::SeriesX);
        assert!(plan.args.contains(&"series-x".to_owned()));
        assert_eq!(plan.upscaler_mode, UpscalerMode::Performance);
        assert_eq!(plan.sharpening, 0.7);
        assert_eq!(plan.settings["upscaler_sharpening"], "0.7");
        assert_eq!(plan.env["LARP_PROMPTS"], "xbox");
        assert_eq!(plan.env["LARP_NO_TEARING"], "0");
        assert_eq!(plan.env["LARP_FRAME_RATE"], "40");
        assert_eq!(plan.env["LARP_LOG"], "info");
    }

    #[test]
    fn turning_the_upscaler_off_disables_frame_generation() {
        let hw = HardwareInfo::synthetic("Test", VENDOR_NVIDIA, 8192, 32, 16);
        let mut cfg = UserConfig::default();
        cfg.upscaler = Some(Upscaler::Off);
        cfg.frame_gen = Some(FrameGen::Fsr);
        let plan = compute_launch_plan(&hw, &cfg, &paths());
        assert_eq!(plan.upscaler, Upscaler::Off);
        assert_eq!(plan.frame_gen, FrameGen::Off);
        assert_eq!(plan.sharpening, 0.0);
        assert_eq!(plan.settings["frame_generation"], "off");
        assert_eq!(plan.env["LARP_FRAME_RATE"], "60");
        assert!(
            plan.notes
                .iter()
                .any(|note| note.contains("needs an upscaler"))
        );
    }

    #[test]
    fn a_dlss_override_on_amd_falls_back_to_fsr_with_a_note() {
        let hw = HardwareInfo::synthetic("RX 6600", VENDOR_AMD, 8192, 16, 12);
        let mut cfg = UserConfig::default();
        cfg.upscaler = Some(Upscaler::Dlss);
        let plan = compute_launch_plan(&hw, &cfg, &paths());
        assert_eq!(plan.upscaler, Upscaler::Fsr);
        assert!(
            plan.notes
                .iter()
                .any(|note| note.contains("DLSS needs an NVIDIA"))
        );
    }

    #[test]
    fn native_resolution_means_dlaa_by_default() {
        let hw = HardwareInfo::synthetic("Test", VENDOR_NVIDIA, 8192, 32, 16);
        let mut cfg = UserConfig::default();
        cfg.resolution = Some(Resolution::Native);
        let plan = compute_launch_plan(&hw, &cfg, &paths());
        assert_eq!(plan.upscaler_mode, UpscalerMode::Dlaa);
        assert_eq!(plan.settings["upscaler_mode"], "native");
    }

    #[test]
    fn paths_come_from_the_install_not_from_the_machine() {
        let plan = plan(VENDOR_NVIDIA, 8192, 32, 16);
        let expected = paths();
        assert_eq!(
            plan.env["LARP_FSR_PATH"],
            expected.fsr_dir().to_string_lossy()
        );
        assert_eq!(
            plan.env["LARP_DLSS_PATH"],
            expected.dlss_dir().to_string_lossy()
        );
        assert_eq!(
            plan.env["LARP_CACHE_DIR"],
            expected.cache_dir.to_string_lossy()
        );
        assert_eq!(
            plan.env["LARP_SDL_PATH"],
            expected.sdl_folder().to_string_lossy()
        );
        assert!(!plan.env["LARP_CACHE_DIR"].contains("Users"));
    }

    #[test]
    fn hags_off_and_missing_vc_runtime_are_amber_notes() {
        let mut hw = HardwareInfo::synthetic("Test", VENDOR_NVIDIA, 8192, 32, 16);
        hw.hags_enabled = Some(false);
        hw.vc_runtime_present = false;
        let plan = compute_launch_plan(&hw, &UserConfig::default(), &paths());
        assert!(plan.notes.iter().any(|note| note.contains("HAGS")));
        assert!(plan.notes.iter().any(|note| note.contains("Visual C++")));
    }

    #[test]
    fn settings_are_the_six_managed_keys_with_engine_spellings() {
        let plan = plan(VENDOR_NVIDIA, 8192, 32, 16);
        let keys: Vec<&str> = plan.settings.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            vec![
                "frame_generation",
                "frame_generator",
                "reflex",
                "upscaler",
                "upscaler_mode",
                "upscaler_sharpening"
            ]
        );
        assert_eq!(plan.settings["upscaler"], "dlss");
        assert_eq!(plan.settings["frame_generation"], "2x");
        assert_eq!(plan.settings["frame_generator"], "fsr");
        assert_eq!(plan.settings["reflex"], "boost");
    }

    #[test]
    fn sharpening_formats_like_the_ini_expects() {
        assert_eq!(format_sharpening(0.0), "off");
        assert_eq!(format_sharpening(0.4), "0.4");
        assert_eq!(format_sharpening(0.7), "0.7");
        assert_eq!(format_sharpening(1.0), "1");
        assert_eq!(format_sharpening(2.0), "1");
        assert_eq!(format_sharpening(-1.0), "off");
    }

    #[test]
    fn launch_plan_serializes_for_the_ui() {
        let plan = plan(VENDOR_NVIDIA, 8192, 32, 16);
        let json = serde_json::to_value(&plan).unwrap();
        assert_eq!(json["tier"], "champion-8gb");
        assert_eq!(json["tierBadge"], "8 GB Champion");
        assert!(json["env"]["LARP_STREAM_BUDGET_MODE"] == "categories");
        assert!(json["experimentalGpuWarning"].is_null());
    }

    #[test]
    fn paths_argument_is_only_used_for_the_install_folders() {
        let custom = AppPaths::resolve_with(&PathBuf::from("D:\\Portable App"), true, None);
        let plan = compute_launch_plan(
            &HardwareInfo::synthetic("Test", VENDOR_NVIDIA, 8192, 32, 16),
            &UserConfig::default(),
            &custom,
        );
        assert_eq!(plan.env["LARP_FSR_PATH"], "D:\\Portable App\\bin\\fsr");
    }
}
