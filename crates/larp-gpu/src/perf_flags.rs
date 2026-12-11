//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding.

use std::sync::OnceLock;

/// Runtime-only environment variables that MUST NEVER be added to
/// `larp_shader::SWITCHES` (guaranteed `cache:none`).
pub(crate) const RUNTIME_ONLY: &[&str] = &[
    "LARP_MIP_TIER0_MAX_SLOTS",
    "LARP_MIP_TIER0_BUDGET_MS",
    "LARP_MIP_TIER1_MAX_SLOTS",
    "LARP_ARENA_KEEP",
    "LARP_STREAM_BUDGET_MODE",
    "LARP_OPT_ASYNC_FG_PACER",
    "LARP_MMCSS_RELAY",
    "LARP_OPT_ASYNC_FG",
    "LARP_FG_PACE_MADE",
];

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_OPT_COPY_BATCH=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

/// Whether to install the title's native fence wait detour on supported builds.
pub fn opt_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_FENCE_WAIT", "title fence wait")
}

#[inline]
pub(crate) fn opt_staging_large_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_STAGING_LARGE_POOL", "staging large-upload pool & warm arena floor")
}

/// Whether placed GPU-owned buffers may take the Agility SDK's tight
/// placed-buffer alignment (`crate::ownedslab`, `LARP_OPT_TIGHT_ALIGNMENT`).
#[inline]
pub(crate) fn opt_tight_alignment() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_TIGHT_ALIGNMENT", "tight placed buffer alignment")
}

#[inline]
pub(crate) fn opt_copy_desc_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_DESC_FAST", "CopyDescriptorsSimple identical-skip & CPU descriptor cache")
}

#[inline]
pub(crate) fn opt_skip_untouched_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_SKIP_UNTOUCHED_LISTS",
        "skip submitting untouched title command lists",
    )
}

#[cfg(test)]
mod tests {
    use super::{RUNTIME_ONLY, flag_on};
    use std::ffi::OsStr;

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(
                !flag_on(Some(OsStr::new(v))),
                "{v:?} should turn the flag off"
            );
        }
    }

    #[test]
    fn runtime_only_vars_are_never_in_shader_switches() {
        assert!(RUNTIME_ONLY.contains(&"LARP_MIP_TIER0_MAX_SLOTS"));
        assert!(RUNTIME_ONLY.contains(&"LARP_MIP_TIER0_BUDGET_MS"));
        assert!(RUNTIME_ONLY.contains(&"LARP_MIP_TIER1_MAX_SLOTS"));
        assert!(RUNTIME_ONLY.contains(&"LARP_ARENA_KEEP"));
        assert!(RUNTIME_ONLY.contains(&"LARP_STREAM_BUDGET_MODE"));
        assert!(RUNTIME_ONLY.contains(&"LARP_OPT_ASYNC_FG_PACER"));
        assert!(RUNTIME_ONLY.contains(&"LARP_MMCSS_RELAY"));
        assert!(RUNTIME_ONLY.contains(&"LARP_OPT_ASYNC_FG"));
        assert!(RUNTIME_ONLY.contains(&"LARP_FG_PACE_MADE"));
        for var in RUNTIME_ONLY {
            assert!(
                !larp_shader::SWITCHES.contains(var),
                "{var} must remain runtime-only and never appear in larp_shader::SWITCHES"
            );
        }
        // The two switches that live in `apps/larp` / `larp-hle` must stay
        // runtime-only too (no shader-cache-key contamination).
        for var in ["LARP_TURN_LIMIT", "LARP_MOUSE_RAW_THREAD"] {
            assert!(!larp_shader::SWITCHES.contains(&var), "{var} must remain a runtime switch");
        }
    }
}
