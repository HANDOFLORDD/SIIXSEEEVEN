//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. Entries go through
//! `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use larp_pipeline::{Cache, Converter};
use larp_shader::emit::{HostShader, StaticSampler, UserData};
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What identifies this translator: the BLAKE3 of its sources
/// (`larp_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached`]), of this file (the entries' encoding),
/// and of the translation settings it runs with (the loop limit, the view heap's null slot and the
/// end of the title's slots there, the clean-up passes, and every
/// `LARP_` switch a translation reads, `larp_shader::SWITCHES`).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| build_hash(larp_shader::emit::fast_shader_bits()))
}

/// [`build`]'s hash with the fast-shader bitmask given: the once-lock hands this run's
/// value (the one a translation was made under), and the isolation test hands two.
fn build_hash(fast_bits: u32) -> [u8; 32] {
    {
        let limit = larp_shader::emit::loop_limit();
        if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::info!(
                limit,
                "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut hash = blake3::Hasher::new();
        for source in larp_shader::sources().iter().copied().chain([include_str!("shader_cache.rs")]) {
            hash.update(&(source.len() as u64).to_le_bytes());
            hash.update(source.as_bytes());
        }
        hash.update(&limit.to_le_bytes());
        // So are the view heap's null slot (it differs by host GPU) and the
        // null slot that ends the title's slots there (it follows from the
        // host's own regions, `descriptor/host.rs`): a translation cached
        // with another clamp must not be served.
        crate::descriptor::host::probe_view_limit();
        hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
        hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
        // And whether the host runs waves of 32 (wave64 programs are made
        // for them then): known once the host is made, as it is now.
        hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
        hash.update(&larp_shader::emit::host_float_bits().to_le_bytes());
        // And whether the host is NVIDIA's, whose graphics stages read user
        // data at rows the driver cannot know (`larp_shader::emit::USER_ZERO`).
        hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);
        // The NVIDIA uniform-handle win (`LARP_OPT_NVIDIA_UNIFORM_HANDLES`): on by
        // default, and off translates every stage's size query and scalar memory
        // load another way, so a run with it off must not be served these.
        hash.update(&[u8::from(larp_shader::emit::opt_nvidia_uniform_handles())]);
        // And the `mul`-by-constant strength reduction (`LARP_OPT_STRENGTH_REDUCE_MUL`):
        // its shifts and adds are not the `IMAD`s the default makes.
        hash.update(&[u8::from(larp_shader::emit::opt_strength_reduce_mul())]);
        // The Ampere fast-shader pass (`LARP_FAST_SHADER`), bitmask for bitmask: a
        // run with it on must never be served the strict translations of a run with
        // it off (or of another bitmask).
        hash.update(&fast_bits.to_le_bytes());
        // The structural shader optimizer (`LARP_SHADER_OPT_V2`): only when it is
        // on do its mask (and the legacy-multiply lowering it can enable) change
        // the translation, so only then is it part of the key. With it off (the
        // default) nothing is added here: the key is the one it had before the
        // optimizer was ported, and the older cache stays warm.
        hash_opt_v2(
            &mut hash,
            larp_shader::emit::opt_v2(),
            larp_shader::emit::opt_v2_mask(),
            larp_shader::emit::fast_legacy_mul(),
        );
        // The legacy-multiply lowering's mode (`LARP_SHADER_FAST_LEGACY_MUL`):
        // modes `0` and `1` are keyed by [`hash_opt_v2`] above, exactly as
        // they were; the exact and direct-only refinements (`2`, `3`) name
        // their own translations.
        hash_fast_legacy_mode(&mut hash, larp_shader::emit::fast_legacy_mul_mode());
        // The third structural optimizer (`LARP_SHADER_OPT_V3`), the same way:
        // nothing at all with it off, so the key stays the one it had, and its
        // mask with it on, so every mask keeps its own translations.
        hash_opt_v3(
            &mut hash,
            larp_shader::emit::opt_v3(),
            larp_shader::emit::opt_v3_mask(),
            larp_shader::emit::sink_pressure_threshold(),
        );
        // And the clean-up's structural passes that each have their own
        // opt-out (`LARP_SHADER_ELIDE_SELECTS`, `LARP_SHADER_SPLIT_I64_CMP`,
        // `LARP_SHADER_GUESS_WIDEN`): they change every translation, so a run
        // that turned one off must never be served the other run's programs.
        hash_structural_passes(
            &mut hash,
            larp_shader::emit::elide_selects(),
            larp_shader::emit::split_i64_cmp(),
            larp_shader::emit::guess_widen(),
        );
        // So are the switches a translation reads: without them here a
        // run with a translator switch set is served the translations an
        // earlier run of the same executable cached with the switch unset.
        for name in larp_shader::SWITCHES {
            hash.update(name.as_bytes());
            hash.update(b"=");
            if let Some(value) = std::env::var_os(name) {
                hash.update(value.as_encoded_bytes());
            }
            hash.update(&[0]);
        }
        // And which clean-up passes ran over the translated code.
        hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
        *hash.finalize().as_bytes()
    }
}

/// [`build_hash`]'s structural-optimizer section: nothing at all with the
/// optimizer off, so a run that boots without `LARP_SHADER_OPT_V2` keeps the
/// exact key it had before the optimizer was ported; its mask (and whether the
/// legacy-multiply lowering is enabled) with it on, so every mask has its own
/// translations.
fn hash_opt_v2(hash: &mut blake3::Hasher, on: bool, mask: u32, legacy_mul: bool) {
    if on {
        hash.update(b"shader-opt-v2");
        hash.update(&mask.to_le_bytes());
        hash.update(&[u8::from(legacy_mul)]);
    } else if legacy_mul {
        // (The legacy-multiply lowering can run on its own; its runs must not
        // be served the strict translations.)
        hash.update(b"shader-fast-legacy-mul");
    }
}

/// [`build_hash`]'s section for the legacy-multiply lowering's mode
/// (`LARP_SHADER_FAST_LEGACY_MUL`): nothing for the modes [`hash_opt_v2`]
/// already keys (`0`, `1`), and the mode byte for the exact (`2`) and
/// direct-only (`3`) refinements, which translate differently.
fn hash_fast_legacy_mode(hash: &mut blake3::Hasher, mode: u8) {
    if mode >= 2 {
        hash.update(b"fast-legacy-mul-mode");
        hash.update(&[mode]);
    }
}

/// [`build_hash`]'s section for the third structural optimizer
/// (`LARP_SHADER_OPT_V3`): nothing at all with it off, so a run that boots
/// without it keeps the exact key it had before it existed (and its warm cache
/// stays valid); its mask with it on, so every mask has its own translations.
/// The cone sinking's pressure threshold (`LARP_SHADER_SINK_PRESSURE`) is keyed
/// only by the masks that run it (`0x200` and up): `0x1FF` writes exactly the
/// bytes `19.2` wrote.
fn hash_opt_v3(hash: &mut blake3::Hasher, on: bool, mask: u32, sink_pressure: u32) {
    if on {
        hash.update(b"shader-opt-v3");
        hash.update(&mask.to_le_bytes());
        if larp_shader::emit::opt_v3_sinks_cones(mask) {
            hash.update(b"sink-pressure");
            hash.update(&sink_pressure.to_le_bytes());
        }
    }
}

/// [`build_hash`]'s section for the structural passes with opt-out switches
/// (`LARP_SHADER_ELIDE_SELECTS`, `LARP_SHADER_SPLIT_I64_CMP`,
/// `LARP_SHADER_GUESS_WIDEN`): the run's resolved answers, one bit each, so a
/// run with one off is served neither its own nor the default run's
/// translations.
fn hash_structural_passes(
    hash: &mut blake3::Hasher,
    elide_selects: bool,
    split_i64_cmp: bool,
    guess_widen: bool,
) {
    hash.update(b"structural-passes");
    hash.update(&[u8::from(elide_selects) | u8::from(split_i64_cmp) << 1 | u8::from(guess_widen) << 2]);
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate(c).map_err(|e| e.to_string());
    translation(container, "shader.dxil", translate)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_quad_masked(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask.dxil", translate)
}

fn translation(
    container: &[u8],
    id: &'static str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    match CACHE.get() {
        Some(cache) => cached(
            cache,
            id,
            build(),
            larp_shader::emit::host_uses_wave32(),
            larp_shader::emit::differs_by_diagnostics(container),
            &larp_shader::emit::rules_for(container),
            container,
            translate,
        ),
        None => translate(container),
    }
}

/// The cache entry's converter: the build, host wave mode, diagnostics mark,
/// rules and container in ([`KEYED`] bytes before the container), the encoded
/// translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    /// The converter's name: the translation or its quad mask variant.
    id: &'static str,
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        // Version 1 did not distinguish translations made for 32-lane hosts.
        2
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[KEYED..]).map_err(anyhow::Error::msg)?;
        let _zone = larp_tracy::zone!("shader cache: encode");
        Ok(encode(&shader))
    }
}

/// The key's bytes before the container: the build, the host wave mode, the
/// diagnostics mark and the rules.
const KEYED: usize = 32 + 1 + 1 + 32;

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`larp_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them. `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`).
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], &[u8::from(wave32)], &[u8::from(diagnostics)], &rules[..], container].concat();
    debug_assert_eq!(input.len(), KEYED + container.len());
    let converter = Translate {
        id,
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        let read = {
            let _zone = larp_tracy::zone!("shader cache: read");
            std::fs::read(&path).ok().and_then(|b| decode(&b))
        };
        if let Some(shader) = read {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(path = %path.display(), "shader cache: {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "shader cache: entry unreadable, translated again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
    })
}

#[cfg(test)]
#[path = "../../larp-shader/tests/page_boundaries/dispatch.rs"]
mod page_boundary;

#[cfg(test)]
#[test]
#[ignore = "requires D3D12 with shader model 6.6"]
fn page_boundary_shader_cache_replays_dispatch() {
    use larp_shader::emit::{self, host::Host};

    let host = Host::new().expect("D3D12 host");
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-boundary-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("create empty shader cache");
    let lookup = |cache: &Cache, container: &[u8], translate: fn(&[u8]) -> Result<HostShader, String>| {
        let build = build();
        cached(
            cache,
            "shader.dxil",
            build,
            emit::host_uses_wave32(),
            emit::differs_by_diagnostics(container),
            &emit::rules_for(container),
            container,
            translate,
        )
        .expect("load shader translation")
    };

    let before = counts();
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |bytes| emit::translate(bytes).map_err(|e| e.to_string()))
    });
    assert_eq!(counts(), (before.0, before.1 + 1), "cold dispatch must translate");

    let cache = Cache::open(&dir).expect("reopen populated shader cache");
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |_| panic!("disk cache did not serve the translation"))
    });
    assert_eq!(counts(), (before.0 + 1, before.1 + 1), "warm dispatch must load from disk");
    std::fs::remove_dir_all(dir).expect("remove test shader cache");
}

#[cfg(test)]
mod fast_shader_tests {
    use super::{build_hash, hash_fast_legacy_mode, hash_opt_v2, hash_opt_v3, hash_structural_passes};

    /// `LARP_FAST_SHADER` bitmask for bitmask: a run with the pass on (or on another
    /// mask, for a bisect) gets its own shader cache, never the strict translations.
    #[test]
    fn the_fast_shader_bitmask_has_its_own_cache() {
        assert_eq!(build_hash(0), build_hash(0));
        for bits in [1u32, 2, 4, 8, 16, 31] {
            assert_ne!(build_hash(0), build_hash(bits), "bits {bits} must have its own cache");
        }
        assert_ne!(build_hash(1), build_hash(2), "a single-transform bisect is isolated too");
    }

    /// With `LARP_SHADER_OPT_V2` off (the default), the optimizer adds nothing to
    /// the key: the key is exactly the one it had before the optimizer was ported,
    /// so the older cache is reused. When it is on, its mask is part of the key.
    #[test]
    fn the_structural_optimizer_is_out_of_the_key_until_it_is_on() {
        let mut off = blake3::Hasher::new();
        hash_opt_v2(&mut off, false, 0x73, false);
        assert_eq!(off.finalize(), blake3::hash(b""), "off adds nothing at all");

        let mut legacy = blake3::Hasher::new();
        hash_opt_v2(&mut legacy, false, 0x73, true);
        assert_ne!(legacy.finalize(), blake3::hash(b""), "the standalone legacy-multiply lowering is keyed");

        let mut on = blake3::Hasher::new();
        hash_opt_v2(&mut on, true, 0x73, false);
        assert_ne!(on.finalize(), blake3::hash(b""), "on is part of the key");

        let mut other_mask = blake3::Hasher::new();
        hash_opt_v2(&mut other_mask, true, 0x7F, false);
        assert_ne!(on.finalize(), other_mask.finalize(), "each mask has its own key");

        assert!(!larp_shader::emit::opt_v2(), "the default is off");
    }

    /// With `LARP_SHADER_OPT_V3` off (the default), the third optimizer adds
    /// nothing to the key, so a run without it is served the translations of a
    /// run that never had it; when it is on, its mask is part of the key.
    #[test]
    fn the_third_optimizer_is_out_of_the_key_until_it_is_on() {
        let mut off = blake3::Hasher::new();
        hash_opt_v3(&mut off, false, 0x0F, 80);
        assert_eq!(off.finalize(), blake3::hash(b""), "off adds nothing at all");

        let mut on = blake3::Hasher::new();
        hash_opt_v3(&mut on, true, 0x0F, 80);
        assert_ne!(on.finalize(), blake3::hash(b""), "on is part of the key");

        let mut other_mask = blake3::Hasher::new();
        hash_opt_v3(&mut other_mask, true, 0x07, 80);
        assert_ne!(on.finalize(), other_mask.finalize(), "each mask has its own key");

        assert!(!larp_shader::emit::opt_v3(), "the default is off");
    }

    /// Each opt-out structural pass has its own section of the key, so a run
    /// that turned one off (`LARP_SHADER_ELIDE_SELECTS=0`,
    /// `LARP_SHADER_SPLIT_I64_CMP=0`, `LARP_SHADER_GUESS_WIDEN=0`) never
    /// shares another run's programs.
    #[test]
    fn each_structural_pass_switch_has_its_own_cache() {
        let key = |elide: bool, split: bool, guess: bool| {
            let mut h = blake3::Hasher::new();
            hash_structural_passes(&mut h, elide, split, guess);
            h.finalize()
        };
        let both_on = key(true, true, true);
        let no_elide = key(false, true, true);
        let no_split = key(true, false, true);
        let no_guess = key(true, true, false);
        let neither = key(false, false, false);

        for (name, other) in [
            ("elide", no_elide),
            ("split", no_split),
            ("guess", no_guess),
            ("neither", neither),
        ] {
            assert_ne!(both_on, other, "{name} must have its own cache");
        }
        assert_ne!(no_elide, no_split, "each switch is its own bit");
        assert_ne!(no_elide, no_guess);
        assert_ne!(no_split, no_guess);
        assert_ne!(no_elide, neither);
        assert_ne!(no_split, neither);
        assert_ne!(no_guess, neither);
    }

    /// The legacy-multiply lowering's two refinements (`LARP_SHADER_FAST_LEGACY_MUL=2`
    /// and `3`) translate differently from each other and from mode `1`, so each
    /// names its own cache; modes `0` and `1` add nothing here, as they are keyed
    /// by [`hash_opt_v2`].
    #[test]
    fn each_legacy_multiply_mode_has_its_own_cache() {
        let key = |mode: u8| {
            let mut h = blake3::Hasher::new();
            hash_opt_v2(&mut h, false, 0x73, mode >= 1);
            hash_fast_legacy_mode(&mut h, mode);
            h.finalize()
        };
        let (off, one, two, three) = (key(0), key(1), key(2), key(3));
        assert_eq!(
            {
                let mut h = blake3::Hasher::new();
                hash_opt_v2(&mut h, false, 0x73, true);
                hash_fast_legacy_mode(&mut h, 1);
                h.finalize()
            },
            one,
            "mode 1 writes what mode 1 wrote: the refinement adds no bytes below 2"
        );
        assert_ne!(off, one, "the lowering on is not the lowering off");
        for (name, other) in [("2", two), ("3", three)] {
            assert_ne!(one, other, "mode {name} must not share mode 1's cache");
        }
        assert_ne!(two, three, "the exact and direct-only modes differ");
    }

    /// The two Cycle 14 `LARP_SHADER_OPT_V3` passes (`0x10`, `0x20`) are named
    /// by the mask, so `0x3F` never shares the `0x0F` translations.
    #[test]
    fn the_cycle14_opt_v3_bits_have_their_own_cache() {
        let key = |mask: u32| {
            let mut h = blake3::Hasher::new();
            hash_opt_v3(&mut h, true, mask, 80);
            h.finalize()
        };
        let (base, reach, mbcnt, all) = (key(0x0F), key(0x1F), key(0x2F), key(0x3F));
        assert_eq!(key(0x0F), base, "the default set keeps its key");
        for (name, other) in [("0x1F", reach), ("0x2F", mbcnt), ("0x3F", all)] {
            assert_ne!(base, other, "{name} must not share 0x0F's cache");
        }
        assert_ne!(reach, mbcnt, "each bit is its own key");
        assert_ne!(reach, all);
        assert_ne!(mbcnt, all);
    }

    /// The Cycle 15 `LARP_SHADER_OPT_V3` passes (`0x40`, `0x80`, `0x100`) are
    /// named by the mask too: `0x3F` and `0x1FF` never share a cache, and
    /// neither does the default `0x0F` set.
    #[test]
    fn the_cycle15_opt_v3_bits_have_their_own_cache() {
        let key = |mask: u32| {
            let mut h = blake3::Hasher::new();
            hash_opt_v3(&mut h, true, mask, 80);
            h.finalize()
        };
        let (dflt, c14, dedup, clamp, diet, all) =
            (key(0x0F), key(0x3F), key(0x7F), key(0xFF), key(0x1FF), key(0x1FF));
        assert_eq!(dflt, key(0x0F), "the default set keeps its key");
        assert_eq!(c14, key(0x3F), "Cycle 14 keeps its key");
        for (name, other) in [
            ("0x3F", c14),
            ("0x7F", dedup),
            ("0xFF", clamp),
            ("0x1FF", diet),
        ] {
            assert_ne!(dflt, other, "{name} must not share 0x0F's cache");
        }
        for (a, b) in [(c14, dedup), (dedup, clamp), (clamp, diet)] {
            assert_ne!(a, b, "each mask is its own key");
        }
        assert_eq!(all, diet, "0x1FF names every Cycle 15 bit");
    }

    /// Cycle 19.3a's cone sinking (`0x200`) is the only pass that reads
    /// `LARP_SHADER_SINK_PRESSURE`, so only masks that run it key the pressure
    /// with it: `0x1FF` writes exactly the bytes `19.2` wrote whatever the
    /// pressure says, while `0x3FF` separates its values (and never shares
    /// `0x1FF`'s translations).
    #[test]
    fn the_cone_sinking_pressure_is_keyed_only_with_its_bit() {
        let key = |mask: u32, pressure: u32| {
            let mut h = blake3::Hasher::new();
            hash_opt_v3(&mut h, true, mask, pressure);
            h.finalize()
        };
        assert_eq!(key(0x1FF, 80), key(0x1FF, 64), "0x1FF never reads the pressure");
        assert_eq!(key(0x1FF, 80), key(0x1FF, 112));
        assert_ne!(key(0x3FF, 80), key(0x3FF, 64), "0x3FF keys the pressure");
        assert_ne!(key(0x3FF, 80), key(0x3FF, 112));
        assert_eq!(key(0x3FF, 80), key(0x3FF, 80), "the same run keeps its key");
        assert_ne!(key(0x3FF, 80), key(0x1FF, 80), "0x3FF never shares 19.2's cache");
        assert!(larp_shader::emit::opt_v3_sinks_cones(0x200));
        assert!(larp_shader::emit::opt_v3_sinks_cones(0x3FF));
        assert!(!larp_shader::emit::opt_v3_sinks_cones(0x1FF));
        assert_eq!(
            larp_shader::emit::sink_pressure_threshold(),
            80,
            "the default pressure is GA104's 96-VGPR cliff minus ABI headroom"
        );
    }
}

/// A scoped rules digest (one per program, `emit::rules_for`) invalidates only
/// the entries it names: the build digest and the rules of the other buckets
/// stay warm on disk. This is what Phase 19.2's scoped cache keys buy: a rule
/// by hash edited for one program family translates that family again and
/// serves every other translation from disk.
#[cfg(test)]
#[test]
fn scoped_rules_invalidation_preserves_unaffected_cache_entries() {
    use std::sync::atomic::AtomicUsize;

    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-scoped-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("open scoped cache");

    let stub = |tag: u8| -> HostShader {
        HostShader {
            stage: HwStage::Cs,
            dxil: vec![0x44, 0x58, 0x42, 0x43, tag],
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    };

    let build_digest = [0xAAu8; 32];
    let containers: [&[u8]; 4] = [
        b"bucket-rayquery",
        b"bucket-alike",
        b"bucket-own-bits",
        b"bucket-plain",
    ];
    let base_rules: [[u8; 32]; 4] = [[1u8; 32], [2u8; 32], [3u8; 32], [0u8; 32]];

    let run_pass = |rules: &[[u8; 32]; 4]| -> usize {
        let misses = AtomicUsize::new(0);
        for (i, &c) in containers.iter().enumerate() {
            let tag = i as u8;
            let got = cached(&cache, "shader.dxil", &build_digest, true, false, &rules[i], c, |_| {
                misses.fetch_add(1, Ordering::Relaxed);
                Ok(stub(tag))
            })
            .expect("cached lookup");
            assert_eq!(got.dxil, vec![0x44, 0x58, 0x42, 0x43, tag]);
        }
        misses.load(Ordering::Relaxed)
    };

    // Cold pass: all 4 entries miss.
    assert_eq!(run_pass(&base_rules), 4);
    // Warm pass: all 4 hit on disk.
    assert_eq!(run_pass(&base_rules), 0);

    // Independent change in each scoped bucket invalidates only that 1 entry; 3 remain warm.
    for bucket in 0..3 {
        let mut mutated = base_rules;
        mutated[bucket][0] ^= 0xFF;
        assert_eq!(run_pass(&mutated), 1, "bucket {bucket} flip must miss exactly 1 entry");
        // Immediate replay with the mutated rules is 100% warm again.
        assert_eq!(run_pass(&mutated), 0);
    }

    // Aux-only edit leaves both `build_digest` and `rules` unchanged: 0 misses.
    assert_eq!(run_pass(&base_rules), 0);
    std::fs::remove_dir_all(dir).expect("remove test scoped cache");
}
