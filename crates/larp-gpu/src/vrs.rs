//! Opt-in per-shader hardware variable-rate shading (VRS): `LARP_VRS_SHADERS`
//! names the pixel programs whose draws run at `LARP_VRS_RATE`.
//!
//! Every draw runs at `1x1` unless its pixel program is named, so the hook is
//! an A/B switch for one program at a time with no shader recompile: a
//! whitelisted pixel stage's pipeline carries the rate ([`rate_for`], read
//! once when the pipeline is made), and a bind of it sets the list's shading
//! rate ([`transition`]) only when the list's rate differs.
//!
//! `LARP_VRS_SHADERS`: unset, empty, `0`, `off`, `false` or `no` is off (the
//! default: no per-draw work at all); otherwise 16-hex-digit pixel program
//! hashes (the shader cache's, case-insensitive, trimmed), separated by
//! commas: `19acd330dacc8f32,3b8e20bfbc47af72`.
//!
//! `LARP_VRS_RATE`: `1x1`, `1x2`, `2x1` or `2x2` (the default), and `2x4`,
//! `4x2` or `4x4` on a tier-2 host with additional shading rates; those fall
//! back on `2x2` elsewhere.

use std::collections::HashSet;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;

/// A run's VRS configuration: the pixel programs named and the rate asked for.
struct Config {
    /// The named pixel programs, lowercase 16-hex-digit hashes.
    hashes: HashSet<String>,
    /// The rate `LARP_VRS_RATE` asked for, before the host's tier limits it.
    requested: D3D12_SHADING_RATE,
}

/// What the host device supports of VRS (`D3D12_OPTIONS6`), read once at
/// device init.
#[derive(Clone, Copy)]
struct Caps {
    tier: D3D12_VARIABLE_SHADING_RATE_TIER,
    /// Tier 2's `2x4`, `4x2` and `4x4`.
    additional: bool,
}

/// The configuration, read from the environment once: `None` when VRS is off.
fn config() -> Option<&'static Config> {
    static CONFIGURED: OnceLock<Option<Config>> = OnceLock::new();
    CONFIGURED
        .get_or_init(|| {
            let hashes = parse_shaders(std::env::var("LARP_VRS_SHADERS").ok().as_deref())?;
            let requested = parse_rate(std::env::var("LARP_VRS_RATE").ok().as_deref());
            Some(Config { hashes, requested })
        })
        .as_ref()
}

/// The device's VRS capabilities, kept by [`announce`].
static CAPS: OnceLock<Option<Caps>> = OnceLock::new();

/// What the device's VRS supports, once [`announce`] has asked it.
fn caps() -> Option<Caps> {
    CAPS.get().copied().flatten()
}

/// Whether the run has VRS on: the one check a bind makes when it is off.
pub(crate) fn active() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| config().is_some())
}

/// The rate a pipeline whose pixel stage is `hash` runs at: `None` for a
/// program not named (`1x1`), for a run without VRS, and for a host whose VRS
/// the rate does not fit.
pub(crate) fn rate_for(hash: &str) -> Option<D3D12_SHADING_RATE> {
    let config = config()?;
    if !config.hashes.contains(hash) {
        return None;
    }
    let caps = caps()?;
    resolve(config.requested, caps.tier, caps.additional)
}

/// The rate to set for a bind that wants `want` where the list has `current`
/// (none: unknown, as a new or reset list): `None` when it is already set.
pub(crate) fn transition(
    current: Option<D3D12_SHADING_RATE>,
    want: D3D12_SHADING_RATE,
) -> Option<D3D12_SHADING_RATE> {
    (current != Some(want)).then_some(want)
}

/// The rate `requested` resolves to on a host of `tier` with `additional`
/// rates (tier 2 only): `None` where the host has no VRS at all, `2x2` where
/// `2x4`, `4x2` or `4x4` was asked for and cannot be had.
fn resolve(
    requested: D3D12_SHADING_RATE,
    tier: D3D12_VARIABLE_SHADING_RATE_TIER,
    additional: bool,
) -> Option<D3D12_SHADING_RATE> {
    if tier == D3D12_VARIABLE_SHADING_RATE_TIER_NOT_SUPPORTED {
        return None;
    }
    let generous = tier == D3D12_VARIABLE_SHADING_RATE_TIER_2 && additional;
    let coarse = [
        D3D12_SHADING_RATE_2X4,
        D3D12_SHADING_RATE_4X2,
        D3D12_SHADING_RATE_4X4,
    ];
    if coarse.contains(&requested) && !generous {
        return Some(D3D12_SHADING_RATE_2X2);
    }
    Some(requested)
}

/// Whether `hash` is 16 hex digits, as the shader cache writes them.
fn is_hash(hash: &str) -> bool {
    hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The pixel programs `LARP_VRS_SHADERS` names, lowercase: `None` when it is
/// off (unset, empty, or an off word), with a warning for each entry that is
/// not a 16-hex-digit hash.
fn parse_shaders(value: Option<&str>) -> Option<HashSet<String>> {
    let value = value?.trim();
    if value.is_empty()
        || ["0", "off", "false", "no"].iter().any(|off| value.eq_ignore_ascii_case(off))
    {
        return None;
    }
    let hashes: HashSet<String> = value
        .split(',')
        .map(|entry| entry.trim().to_ascii_lowercase())
        .filter(|entry| !entry.is_empty())
        .filter(|entry| {
            let ok = is_hash(entry);
            if !ok {
                tracing::warn!(
                    entry = %entry,
                    "LARP_VRS_SHADERS: not a 16-hex-digit pixel program hash; skipped"
                );
            }
            ok
        })
        .collect();
    (!hashes.is_empty()).then_some(hashes)
}

/// The rate `LARP_VRS_RATE` asks for: `2x2` for unset, empty or a word that is
/// no rate, with a warning.
fn parse_rate(value: Option<&str>) -> D3D12_SHADING_RATE {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return D3D12_SHADING_RATE_2X2;
    };
    let rates = [
        ("1x1", D3D12_SHADING_RATE_1X1),
        ("1x2", D3D12_SHADING_RATE_1X2),
        ("2x1", D3D12_SHADING_RATE_2X1),
        ("2x2", D3D12_SHADING_RATE_2X2),
        ("2x4", D3D12_SHADING_RATE_2X4),
        ("4x2", D3D12_SHADING_RATE_4X2),
        ("4x4", D3D12_SHADING_RATE_4X4),
    ];
    match rates.iter().find(|(word, _)| value.eq_ignore_ascii_case(word)) {
        Some((_, rate)) => *rate,
        None => {
            tracing::warn!(
                value = %value,
                "LARP_VRS_RATE: not 1x1, 1x2, 2x1, 2x2, 2x4, 4x2 or 4x4; read as 2x2"
            );
            D3D12_SHADING_RATE_2X2
        }
    }
}

/// Reads the host device's VRS tier once, and says in one line what the run
/// does: the tier, the rate and how many pixel programs are named (or why
/// nothing is shaded coarser). Called at host device init; a run without
/// `LARP_VRS_SHADERS` asks the device nothing.
pub(crate) fn announce(device: &ID3D12Device) {
    static ANNOUNCED: OnceLock<()> = OnceLock::new();
    let Some(config) = config() else { return };
    ANNOUNCED.get_or_init(|| {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS6::default();
        // SAFETY: a plain query into a struct of its size.
        let asked = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS6,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        let queried = asked.is_ok();
        let caps = Caps {
            tier: options.VariableShadingRateTier,
            additional: queried && options.AdditionalShadingRatesSupported.as_bool(),
        };
        let _ = CAPS.set(queried.then_some(caps));
        let hashes = config.hashes.len();
        let requested = describe(config.requested);
        match resolve(config.requested, caps.tier, caps.additional) {
            Some(rate) if rate == config.requested => tracing::info!(
                tier = caps.tier.0,
                rate = %describe(rate),
                shaders = hashes,
                "variable-rate shading: per-pixel-program rates on (LARP_VRS_SHADERS)"
            ),
            Some(rate) => tracing::info!(
                tier = caps.tier.0,
                rate = %describe(rate),
                asked = %requested,
                shaders = hashes,
                "variable-rate shading: per-pixel-program rates on (LARP_VRS_SHADERS); the host does not have \
                 the rate asked for, 2x2 in its place"
            ),
            None => tracing::warn!(
                shaders = hashes,
                "variable-rate shading: LARP_VRS_SHADERS names pixel programs but the host device has no VRS \
                 (D3D12_OPTIONS6 tier 0); every draw stays at 1x1"
            ),
        }
    });
}

/// A shading rate as it is written (`2x2`).
fn describe(rate: D3D12_SHADING_RATE) -> String {
    match rate {
        D3D12_SHADING_RATE_1X1 => "1x1",
        D3D12_SHADING_RATE_1X2 => "1x2",
        D3D12_SHADING_RATE_2X1 => "2x1",
        D3D12_SHADING_RATE_2X2 => "2x2",
        D3D12_SHADING_RATE_2X4 => "2x4",
        D3D12_SHADING_RATE_4X2 => "4x2",
        D3D12_SHADING_RATE_4X4 => "4x4",
        _ => "other",
    }
    .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaders_off_words_and_empty_are_off() {
        for off in [None, Some(""), Some("   "), Some("0"), Some("off"), Some(" FALSE "), Some("No")] {
            assert_eq!(parse_shaders(off), None, "{off:?}");
        }
    }

    #[test]
    fn shaders_take_trimmed_case_insensitive_hashes() {
        let parsed = parse_shaders(Some(" 19ACD330DACC8F32 , 3b8e20bfbc47af72 ")).expect("named");
        assert_eq!(parsed.len(), 2);
        assert!(parsed.contains("19acd330dacc8f32"));
        assert!(parsed.contains("3b8e20bfbc47af72"));

        let single = parse_shaders(Some("6539386abadf88c7")).expect("named");
        assert_eq!(single.len(), 1);
    }

    #[test]
    fn shaders_skip_entries_that_are_not_hashes() {
        let parsed = parse_shaders(Some("19acd330dacc8f32,19acd3,zzzz330dacc8f32,,")).expect("named");
        assert_eq!(parsed.len(), 1);
        assert!(parsed.contains("19acd330dacc8f32"));

        assert_eq!(parse_shaders(Some("not-a-hash")), None);
    }

    #[test]
    fn rates_parse_every_word_and_default_to_2x2() {
        for (word, rate) in [
            ("1x1", D3D12_SHADING_RATE_1X1),
            ("1X2", D3D12_SHADING_RATE_1X2),
            (" 2x1 ", D3D12_SHADING_RATE_2X1),
            ("2x2", D3D12_SHADING_RATE_2X2),
            ("2x4", D3D12_SHADING_RATE_2X4),
            ("4x2", D3D12_SHADING_RATE_4X2),
            ("4x4", D3D12_SHADING_RATE_4X4),
        ] {
            assert_eq!(parse_rate(Some(word)), rate, "{word}");
        }
        for unset in [None, Some(""), Some("  "), Some("3x3"), Some("2x2x2")] {
            assert_eq!(parse_rate(unset), D3D12_SHADING_RATE_2X2, "{unset:?}");
        }
    }

    #[test]
    fn resolve_keeps_rates_the_tier_has() {
        for tier in [D3D12_VARIABLE_SHADING_RATE_TIER_1, D3D12_VARIABLE_SHADING_RATE_TIER_2] {
            for rate in [
                D3D12_SHADING_RATE_1X1,
                D3D12_SHADING_RATE_1X2,
                D3D12_SHADING_RATE_2X1,
                D3D12_SHADING_RATE_2X2,
            ] {
                assert_eq!(resolve(rate, tier, false), Some(rate));
            }
        }
        assert_eq!(resolve(D3D12_SHADING_RATE_2X2, D3D12_VARIABLE_SHADING_RATE_TIER_NOT_SUPPORTED, false), None);
    }

    #[test]
    fn resolve_needs_tier_2_and_additional_rates_for_the_coarse_ones() {
        let coarse = [D3D12_SHADING_RATE_2X4, D3D12_SHADING_RATE_4X2, D3D12_SHADING_RATE_4X4];
        for rate in coarse {
            assert_eq!(resolve(rate, D3D12_VARIABLE_SHADING_RATE_TIER_2, true), Some(rate));
            // Tier 1 never has them; tier 2 without `AdditionalShadingRatesSupported` neither.
            assert_eq!(resolve(rate, D3D12_VARIABLE_SHADING_RATE_TIER_1, true), Some(D3D12_SHADING_RATE_2X2));
            assert_eq!(resolve(rate, D3D12_VARIABLE_SHADING_RATE_TIER_2, false), Some(D3D12_SHADING_RATE_2X2));
        }
    }

    #[test]
    fn transition_sets_only_a_different_rate() {
        let listed = Some(D3D12_SHADING_RATE_2X2);
        assert_eq!(transition(listed, D3D12_SHADING_RATE_2X2), None);
        assert_eq!(transition(listed, D3D12_SHADING_RATE_1X1), Some(D3D12_SHADING_RATE_1X1));
        // A new or reset list has nothing set: the first bind sets its rate.
        assert_eq!(transition(None, D3D12_SHADING_RATE_1X1), Some(D3D12_SHADING_RATE_1X1));
        assert_eq!(transition(None, D3D12_SHADING_RATE_2X2), Some(D3D12_SHADING_RATE_2X2));
    }

    #[test]
    fn hashes_are_sixteen_hex_digits() {
        assert!(is_hash("19acd330dacc8f32"));
        assert!(is_hash("19ACD330DACC8F32"));
        assert!(!is_hash("19acd330dacc8f3"));
        assert!(!is_hash("19acd330dacc8f321"));
        assert!(!is_hash("19acd330dacc8f3g"));
    }
}
