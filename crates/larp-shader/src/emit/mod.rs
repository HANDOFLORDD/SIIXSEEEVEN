//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`), so the host device must support it.
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A view
//!   table (CBV/SRV/UAV) is the byte offset of its list in
//!   `t<`[`SLOT_TABLES`]`>` times 8 (below); a sampler table is the byte
//!   offset of its first descriptor in its heap, the descriptor index times
//!   16 (the console's descriptor size). The code adds offsets in the
//!   console's units (32 bytes a view descriptor, 16 a sampler). The heap
//!   bases of dynamic resources are 0 and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`. The root signature needs
//!   `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//!   - A view descriptor loaded through a root parameter of type `Table` is
//!     the view at the heap slot the host wrote in dword (address / 32) of
//!     the raw buffer `t<`[`SLOT_TABLES`]`>` in [`ROOT_CBV_SPACE`] (listed
//!     in [`HostShader::root_srvs`]): the stage's lists of host view slots,
//!     one per view table.
//!   - A table's constant view is no descriptor of its own: the dword of
//!     its list says where its constants lie, in the raw view of the title
//!     memory the card reads in place ([`heap_view_slot`], by offset:
//!     [`CONSTANTS_IN_HEAP`]) or at the start of a raw view the host made
//!     for them, and the scalar loads of the console code read raw bytes
//!     there.
//!   - A sampler descriptor through a table, and any descriptor through the
//!     heap itself (root types `ResourceHeap`, `SamplerHeap`: an index the
//!     program computes), is at the index the console address gives: the
//!     host heaps keep the title's order for the title's own slots. A
//!     computed view index is clamped to [`view_title_limit`], the null
//!     slot that ends the title's slots in the host heap.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling: an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host.
//! * **Root CBVs and root SRVs** (raw buffers) as root descriptors
//!   `b<i>` / `t<i>` in [`ROOT_CBV_SPACE`], `i` the title's root parameter
//!   index ([`HostShader::root_cbvs`], [`HostShader::root_srvs`]); the
//!   address the title sets is the buffer's.
//! * **Vertex fetch**. The title's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the host binds the root SRV `t<slot>` above with the
//!   address the title sets, nothing more. The vertex index, the stride
//!   and the attribute offset are the shader's own arithmetic on data in
//!   that buffer (per-stream headers), not descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit float channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. The host's view at
//!   that index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way.
//!
//! * **Texture atomics** use a scalar integer UAV. The host binds R32_UINT
//!   for 32-bit operations and R32G32_UINT for 64-bit operations. The latter
//!   require SM 6.6 atomic support on typed and descriptor-heap resources.
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).
//! * **Rectangle lists** ([`rect_list_gs`], `gs_6_6`): the console draws a
//!   rectangle from three vertices; the host has no such topology. A
//!   pipeline the title makes for rectangles (topology type 19) gets a
//!   geometry shader of ours between the translated vertex and pixel
//!   shaders and draws triangle lists with the title's own vertex counts.
//!   It binds nothing.

mod alike;
mod bitcode;
/// Typed buffer accesses run on the host GPU (normalized codes, d16 data).
#[cfg(test)]
mod buffer_tests;
pub(crate) mod by_hash;
pub use by_hash::{code_key, rules_for};
pub mod sites;
mod container;
mod counted;
#[cfg(any(feature = "host", all(test, windows)))]
pub mod host;
mod lower;
mod made;
mod own_bits;
mod rect;
mod sampler;
mod shader;
mod threading;
pub mod validator;
mod wave;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

pub use sampler::StaticSampler;
pub use lower::{fast_shader_bits, host_float_bits, host_nvidia, host_uses_wave32, set_host_max_wave, set_host_nvidia};
pub use rect::rect_list_gs;
pub use shader::{
    BYTES_IN_HEAP, CONSTANTS_IN_HEAP, CONSTANTS_REACH, MEMORY_FAULTS, MEMORY_PAGES, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_FAULTS, SLOT_MEMORY, SHIFT_STRUCTURE, SLOT_SHIFTS, SLOT_STRIDES,
    SLOT_STRIDES_COUNT, SLOT_TABLES, TABLE_SLOT_MASK, USER_DATA_SPACE, USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_ZERO,
    USER_VIEW_ADDRESS, USER_VIEW_BIAS, VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS, heap_view_slot, set_view_heap_limit, set_view_title_limit, view_heap_limit, view_title_limit,
};
pub use shader::{LOOP_REPORT_ENTRIES, loop_report_read, loop_report_slot};

/// The loop limit without an override: 2^20.
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`].
///
/// With the `diagnostics` feature, `LARP_SHADER_LOOP_LIMIT` (decimal or
/// `0x` hex, at least 1) sets it instead. A loop that hits the limit in
/// every lane of a full-screen pass still runs for seconds (2^20 times a
/// 4K screen is about 10^13 iterations); a much lower limit shows whether
/// such loops are what makes a frame slow. The value is part of the
/// translation, so the shader cache must key on it (`larp-gpu`'s does).
pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            parse_loop_limit(std::env::var("LARP_SHADER_LOOP_LIMIT").ok().as_deref())
        } else {
            lower::LOOP_LIMIT
        }
    })
}

/// Whether a lane stopped by the iteration limit ([`loop_limit`]) says so:
/// with the `diagnostics` feature and `LARP_LOOP_REPORT` set (not `0`),
/// the back edge that stops it stores the program's hash and the loop
/// header's console offset into the host's report buffer
/// ([`loop_report_slot`], `shader::Shader::report_loop`), and the host says
/// each loop once (`larp-gpu`'s `loopreport`). So one run names every
/// program whose loop ends at the limit and not by its own test: a
/// translation that does not end (a value two host waves do not share), or
/// a count read from data the host has not got. The store changes the
/// translation, so the switch is part of the shader cache's key
/// ([`crate::SWITCHES`]); a pixel program with it writes a view, which the
/// card may run without early depth tests.
pub fn loop_report() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("LARP_LOOP_REPORT").is_some_and(|v| v != "0")
    })
}

/// The clean-up passes that run over a translated program before it is
/// written (`bitcode::opt`): a set of that module's pass bits. Every pass
/// is exact, so the switch is for telling a translator fault from a
/// clean-up fault, and for measuring what the clean-up is worth.
/// `LARP_SHADER_OPT`:
/// - unset: every pass.
/// - `0`: none (the module as the lowering made it).
/// - a number (decimal or `0x` hex): those passes; 1 dead code, 2 constants
///   and identities, 4 one instruction for one value, 8 what a branch taken
///   says about its condition, 16 one read for one place within a block,
///   32 a first-lane read of two host waves without the round that asks
///   which half has a lane (where every lane has one).
///   64 one read for one place of a buffer the program cannot change,
///   over the blocks above it.
///
/// Part of the translation: the shader cache keys on it (`larp-gpu`'s
/// does).
pub fn shader_opt() -> u32 {
    static PASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| parse_shader_opt(std::env::var("LARP_SHADER_OPT").ok().as_deref()))
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_OPT_V2: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_OPT_V3: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_FAST_LEGACY_MUL: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_ELIDE_SELECTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_SPLIT_I64_CMP: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_GUESS_WIDEN: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_NVIDIA_UNIFORM_HANDLES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_MS_CLAMP_LANES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_STRENGTH_REDUCE_MUL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_SINK_PRESSURE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// `LARP_OPT_NVIDIA_UNIFORM_HANDLES` (default on): on an NVIDIA host, a
/// buffer's `getDimensions` size query reuses the view's cached uniform heap
/// handle instead of forcing a non-uniform one. The forced non-uniform handle
/// is the `amdxc64` (RX 9060/9070 XT) crash workaround in
/// [`lower::Lower::size_view_handle`]; NVIDIA needs none, and
/// `createHandleFromHeap` with `nonUniformIndex` serializes the query.
/// `0`, `off`, `false` or `no` keeps the workaround on every host for an A/B.
pub fn opt_nvidia_uniform_handles() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_NVIDIA_UNIFORM_HANDLES.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_opt_out(std::env::var("LARP_OPT_NVIDIA_UNIFORM_HANDLES").ok().as_deref()))
}

/// `LARP_OPT_MS_CLAMP_LANES` (default on): a mesh program always declares its
/// output counts at the lane count (`min(declared, threads)`) instead of only
/// when the outputs would pass D3D12's 32 KiB cap
/// ([`lower::Lower::mesh_prologue`]). No lane writes past its own index, so
/// the maxima past the lanes are never reached: this cuts the export buffer
/// reservation and the second `emitIndices` cull pass on every mesh shader
/// declaring `max_vertices`/`max_primitives > threads`. Only mesh programs'
/// keys take it (the scoped digest), so `0` rebuilds Mesh shaders alone.
pub fn opt_ms_clamp_lanes() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_MS_CLAMP_LANES.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_opt_out(std::env::var("LARP_OPT_MS_CLAMP_LANES").ok().as_deref()))
}

/// `LARP_OPT_STRENGTH_REDUCE_MUL` (default on): a 32-bit `mul` by a constant
/// becomes shifts and adds, which run on `alu` instead of GA104's `fmaheavy`
/// `IMAD` pipe (`bitcode::opt::Module::strength_reduce_mul`, bit-exact for
/// every input). `0`, `off`, `false` or `no` keeps every multiply an `IMAD`
/// for an A/B; the emitted code differs, so [`crate::SWITCHES`] does not hold
/// it and the shader cache keys on this value directly
/// (`larp-gpu`'s `shader_cache`).
pub fn opt_strength_reduce_mul() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_STRENGTH_REDUCE_MUL.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_opt_out(std::env::var("LARP_OPT_STRENGTH_REDUCE_MUL").ok().as_deref()))
}

/// The structural shader optimizer (`LARP_SHADER_OPT_V2`): off unless the
/// launch asks for it (`1`/`on`/`true`/`yes`), so booting without it hits the
/// warm translator's own cache with zero recompilation.
pub fn opt_v2() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_OPT_V2.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_opt_v2(std::env::var("LARP_SHADER_OPT_V2").ok().as_deref()))
}

/// [`opt_v2`] for one launch value: `1`, `on`, `true` or `yes` turn it on;
/// anything else (or nothing at all) leaves it off.
fn parse_opt_v2(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    })
}

pub(crate) const OPT_V2_LOWER_VEC_LOADS: u32 = 1 << 0;   // 0x01
pub(crate) const OPT_V2_LOWER_SHIFTED_RAW: u32 = 1 << 1; // 0x02
pub(crate) const OPT_V2_LOWER_MATH_FMAD: u32 = 1 << 2;   // 0x04
pub(crate) const OPT_V2_LOWER_RCP_ARCP: u32 = 1 << 3;    // 0x08
pub(crate) const OPT_V2_OPT_SIMPLIFY: u32 = 1 << 4;      // 0x10
pub(crate) const OPT_V2_OPT_DOMAINS_LDS: u32 = 1 << 5;   // 0x20
pub(crate) const OPT_V2_OPT_VEC_LOADS: u32 = 1 << 6;     // 0x40

/// The structural passes on by default under `LARP_SHADER_OPT_V2=1`: vector
/// loads, shifted raw loads, integer range simplification, LDS write domains
/// and the post-lowering vector pass. `FMad` (0x04) and `rcp`/`arcp` (0x08)
/// are opt-in through `LARP_SHADER_OPT_V2_MASK` (0x7F has them): the fast
/// shader pass `LARP_FAST_SHADER=1` already covers `rcp`, and Ampere's own
/// scalar fusing gave the FMad forms nothing.
pub(crate) const OPT_V2_STRUCTURAL: u32 =
    OPT_V2_LOWER_VEC_LOADS | OPT_V2_LOWER_SHIFTED_RAW | OPT_V2_OPT_SIMPLIFY | OPT_V2_OPT_DOMAINS_LDS | OPT_V2_OPT_VEC_LOADS;

pub fn opt_v2_mask() -> u32 {
    #[cfg(test)]
    if TEST_OPT_V2.get().is_some() {
        return u32::MAX;
    }
    static MASK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        let Ok(raw) = std::env::var("LARP_SHADER_OPT_V2_MASK") else {
            return OPT_V2_STRUCTURAL;
        };
        let s = raw.trim();
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            u32::from_str_radix(hex, 16).unwrap_or(OPT_V2_STRUCTURAL)
        } else {
            s.parse::<u32>().unwrap_or(OPT_V2_STRUCTURAL)
        }
    })
}

pub(crate) fn opt_v2_bit(bit: u32) -> bool {
    opt_v2() && (opt_v2_mask() & bit) != 0
}

/// The third structural optimizer (`LARP_SHADER_OPT_V3`): off unless the
/// launch asks for it, as [`opt_v2`] is, so a run without it keeps the exact
/// translations it had before it was added (and the warm cache stays warm).
pub fn opt_v3() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_OPT_V3.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_opt_v2(std::env::var("LARP_SHADER_OPT_V3").ok().as_deref()))
}

/// [`opt_v3`]'s passes, one bit each under `LARP_SHADER_OPT_V3_MASK`.
pub(crate) const OPT_V3_HOIST_HANDLES: u32 = 1 << 0;            // 0x01
pub(crate) const OPT_V3_ELIDE_PROVEN_CLAMPS: u32 = 1 << 1;     // 0x02
pub(crate) const OPT_V3_COALESCE_T252_AND_OVERLAP: u32 = 1 << 2; // 0x04
pub(crate) const OPT_V3_SATURATE_CLEARS_RISKY: u32 = 1 << 3;   // 0x08
pub(crate) const OPT_V3_TRUST_HEAP_CBV_REACH: u32 = 1 << 4;    // 0x10
pub(crate) const OPT_V3_EXACT_MBCNT_LANE: u32 = 1 << 5;        // 0x20
pub(crate) const OPT_V3_DEDUP_HEAP_HANDLES: u32 = 1 << 6;      // 0x40
pub(crate) const OPT_V3_CLAMP_AND_VEC_LOADS: u32 = 1 << 7;     // 0x80
pub(crate) const OPT_V3_BITCAST_AND_SELECT_DIET: u32 = 1 << 8; // 0x100
/// The Cycle 19.3 passes: the cone sinking of pure per-lane work across a
/// long-latency stall (`bitcode::opt::Module::sink_cones_for_pressure`), the
/// `waveReadLaneFirst` anchors of provably wave-uniform SGPR chains
/// (`lower::Lower::anchor_uniform_sgpr`), and the Tier-B `halves` LDS slot's
/// elision where the counter it holds is always zero
/// (`lower::need_halves_counter`).
pub(crate) const OPT_V3_CONE_SINKING: u32 = 1 << 9; // 0x200
/// `waveReadLaneFirst` anchors of provably wave-uniform SGPR chains, so the
/// host's scalar compiler promotes them into GA104's uniform register file
/// (`lower::Lower::anchor_uniform_sgpr`).
pub(crate) const OPT_V3_UNIFORM_DATAPATH: u32 = 1 << 10; // 0x400
/// The `4 B` `halves` LDS slot's elision where the console-thread counter it
/// holds is always zero (`lower::need_halves_counter`).
pub(crate) const OPT_V3_ELIDE_TIER_B_HALVES: u32 = 1 << 11; // 0x800

/// Every [`opt_v3`] pass: what `LARP_SHADER_OPT_V3=1` runs without a mask.
/// (The Cycle 14/15/19.3 passes stay opt-in via `LARP_SHADER_OPT_V3_MASK`.)
pub(crate) const OPT_V3_ALL: u32 = 0x0F;

/// Every [`opt_v3`] pass a mask may name.
pub(crate) const OPT_V3_MASKABLE: u32 = 0xFFF;

/// Whether a run with `mask` ([`opt_v3_mask`]) runs [`OPT_V3_CONE_SINKING`]:
/// the mask under which [`sink_pressure_threshold`] translates anything, so
/// the one `larp-gpu`'s `shader_cache` keys the pressure with (and only it).
pub fn opt_v3_sinks_cones(mask: u32) -> bool {
    mask & OPT_V3_CONE_SINKING != 0
}

/// The [`opt_v3`] passes the run asks for: [`OPT_V3_ALL`] unless
/// `LARP_SHADER_OPT_V3_MASK` (decimal or `0x` hex) narrows them.
pub fn opt_v3_mask() -> u32 {
    #[cfg(test)]
    if TEST_OPT_V3.get().is_some() {
        return u32::MAX;
    }
    static MASK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        let Ok(raw) = std::env::var("LARP_SHADER_OPT_V3_MASK") else {
            return OPT_V3_ALL;
        };
        let s = raw.trim();
        let parsed = match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => s.parse::<u32>().ok(),
        };
        parsed.unwrap_or(OPT_V3_ALL) & OPT_V3_MASKABLE
    })
}

pub(crate) fn opt_v3_bit(bit: u32) -> bool {
    opt_v3() && (opt_v3_mask() & bit) != 0
}

/// `LARP_SHADER_SINK_PRESSURE` (default `80`): the 32-bit scalar slots the
/// clean-up counts as live at a long-latency stall before
/// [`OPT_V3_CONE_SINKING`] sinks a pure cone across it. The default sits
/// under GA104's `96`-VGPR occupancy cliff with room for the option
/// allocator's addresses; `64`, `96` and `112` are the neighbours an A/B
/// sweeps. Only read with the pass on, and only keyed then (`larp-gpu`'s
/// `shader_cache`), so `0x1FF` keeps the exact key `19.2` wrote.
pub fn sink_pressure_threshold() -> u32 {
    #[cfg(test)]
    if let Some(v) = TEST_SINK_PRESSURE.get() {
        return v;
    }
    static PRESSURE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PRESSURE.get_or_init(|| {
        std::env::var("LARP_SHADER_SINK_PRESSURE")
            .ok()
            .and_then(|raw| raw.trim().parse::<u32>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(80)
    })
}

/// `LARP_SHADER_ELIDE_SELECTS`: the clean-up's intra-block elision of masked
/// selects that are dead when their mask is false (`bitcode::opt::
/// elide_masked_selects`). On by default; `0`, `off`, `false` or `no` leaves
/// it out for an A/B, and the value is part of the shader cache's key
/// (`larp-gpu`'s `shader_cache`), so neither run is served the other's
/// translations.
pub fn elide_selects() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_ELIDE_SELECTS.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_opt_out(std::env::var("LARP_SHADER_ELIDE_SELECTS").ok().as_deref()))
}

/// `LARP_SHADER_SPLIT_I64_CMP`: the clean-up's split of 64-bit pair
/// equality/inequality comparisons into native 32-bit ones (`bitcode::opt::
/// split_i64_pair_eq`). On by default, as [`elide_selects`] is.
pub fn split_i64_cmp() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_SPLIT_I64_CMP.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_opt_out(std::env::var("LARP_SHADER_SPLIT_I64_CMP").ok().as_deref()))
}

/// A structural pass' opt-out switch: on unless it says `0`, `off`, `false`
/// or `no` (case and surrounding whitespace ignored, as cmd keeps them).
fn parse_opt_out(value: Option<&str>) -> bool {
    !value.is_some_and(|value| {
        matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

#[cfg(test)]
mod structural_switch_tests {
    use super::parse_opt_out;

    #[test]
    fn a_structural_pass_is_on_unless_the_switch_says_off() {
        for on in [None, Some(""), Some("   "), Some("1"), Some("on"), Some(" TRUE "), Some("yes"), Some("2")] {
            assert!(parse_opt_out(on), "{on:?}");
        }
        for off in [Some("0"), Some("off"), Some(" FALSE "), Some("No")] {
            assert!(!parse_opt_out(off), "{off:?}");
        }
    }

    /// The default `OPT_V3_ALL` set stays `0x0F`; the Cycle 15 and 19.3 bits
    /// widen what a mask may name to `0xFFF` without changing the default.
    #[test]
    fn the_opt_v3_mask_names_every_cycle15_and_19_3_bit_but_the_default_set_is_unchanged() {
        use super::{
            OPT_V3_ALL, OPT_V3_BITCAST_AND_SELECT_DIET, OPT_V3_CLAMP_AND_VEC_LOADS,
            OPT_V3_CONE_SINKING, OPT_V3_DEDUP_HEAP_HANDLES, OPT_V3_ELIDE_TIER_B_HALVES,
            OPT_V3_MASKABLE, OPT_V3_UNIFORM_DATAPATH,
        };
        assert_eq!(OPT_V3_ALL, 0x0F);
        assert_eq!(OPT_V3_MASKABLE, 0xFFF);
        assert_eq!(OPT_V3_DEDUP_HEAP_HANDLES, 0x40);
        assert_eq!(OPT_V3_CLAMP_AND_VEC_LOADS, 0x80);
        assert_eq!(OPT_V3_BITCAST_AND_SELECT_DIET, 0x100);
        assert_eq!(OPT_V3_CONE_SINKING, 0x200);
        assert_eq!(OPT_V3_UNIFORM_DATAPATH, 0x400);
        assert_eq!(OPT_V3_ELIDE_TIER_B_HALVES, 0x800);
        assert_eq!(OPT_V3_ALL & !OPT_V3_MASKABLE, 0, "every default bit is nameable");
        assert_eq!(
            OPT_V3_MASKABLE & !OPT_V3_ALL,
            0xFF0,
            "the opt-in bits are Cycle 14's 0x10/0x20, Cycle 15's 0x40/0x80/0x100 and Cycle 19.3's 0x200/0x400/0x800"
        );
    }
}

/// Opt-in IEEE `v_mul_legacy_f32` / `v_mad_legacy_f32` / `v_mac_legacy_f32`
/// lowering for non-transcendental operands (`LARP_SHADER_FAST_LEGACY_MUL`):
/// `0` off; `1` the guard is kept on every value a reciprocal, logarithm,
/// exponential or division can reach, however far downstream (the taint
/// propagates through every float operation); `2` the same taint with two
/// exact refinements (a `v_fract_f32` clears it, and a reciprocal or
/// reciprocal square root of a provably positive finite value seeds none);
/// `3` the direct guard alone: the taint passes through copies and division
/// chains only, so a multiply of a reciprocal/logarithm/division result —
/// directly or through a copy — keeps its `0 * Inf = 0` guard while every
/// other multiply lowers to one `fmul` and every legacy `mad` to one `FMad`.
///
/// Modes `>= 2` never reach a pixel program that writes depth
/// ([`lower::legacy_mul_mode_for`]) nor a software division's own block.
pub fn fast_legacy_mul_mode() -> u8 {
    #[cfg(test)]
    if let Some(v) = TEST_FAST_LEGACY_MUL.get() {
        return v;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_fast_legacy_mul(std::env::var("LARP_SHADER_FAST_LEGACY_MUL").ok().as_deref()))
}

/// [`fast_legacy_mul_mode`] as the on/off switch the earlier passes read
/// (`mode >= 1`).
pub fn fast_legacy_mul() -> bool {
    fast_legacy_mul_mode() >= 1
}

/// `LARP_SHADER_FAST_LEGACY_MUL`'s value as a mode: `1`, `2` or `3` (a
/// larger number is the last mode there is), the switches `1` used to take
/// (`on`, `true`, `yes`) as mode `1`, and anything else off.
fn parse_fast_legacy_mul(value: Option<&str>) -> u8 {
    let Some(value) = value.map(str::trim).map(str::to_ascii_lowercase) else {
        return 0;
    };
    if matches!(value.as_str(), "on" | "true" | "yes") {
        return 1;
    }
    value.parse::<u8>().map_or(0, |m| m.min(3))
}

#[cfg(test)]
mod fast_legacy_mul_switch_tests {
    use super::parse_fast_legacy_mul;

    #[test]
    fn the_legacy_multiply_switch_is_a_mode() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("no"), Some("x")] {
            assert_eq!(parse_fast_legacy_mul(off), 0, "{off:?}");
        }
        for (value, mode) in [
            (Some("1"), 1),
            (Some(" 2 "), 2),
            (Some("3"), 3),
            (Some("on"), 1),
            (Some("True"), 1),
            (Some("yes"), 1),
            // (the last mode there is: a newer switch is not an older one)
            (Some("9"), 3),
        ] {
            assert_eq!(parse_fast_legacy_mul(value), mode, "{value:?}");
        }
    }
}

/// `LARP_SHADER_OPT`'s value; every pass when it is unset or
/// unreadable.
fn parse_shader_opt(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    parsed.map_or(bitcode::opt::ALL, |n| n & bitcode::opt::ALL)
}

/// `LARP_SHADER_LOOP_LIMIT`'s value; the default when it is unset,
/// unreadable or 0.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}

/// The digest D3D12 checks in a DXBC container's header (bytes 4..20): the
/// hash of the container's bytes from 20 on, as translations carry it
/// (`container::hash`). For containers made elsewhere (shader replacement).
pub fn container_digest(container: &[u8]) -> [u8; 16] {
    container::hash(container.get(20..).unwrap_or_default())
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads: `t<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader reads or writes: `u<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_uavs: Vec<u8>,
    /// Heap descriptors that can be selected from root state at bind time.
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
    /// Table descriptors (root parameter, dword in the table), in order,
    /// whose buffer the shader moves sixteen bits a channel through as
    /// unsigned integers, through an unsigned handle: every access through
    /// the place is a d16
    /// typed access (`buffer_load_format_d16_*`, `buffer_store_format_d16_*`)
    /// or a format load whose result the code reads only as halves, and the
    /// program picks nothing from that table at run time. On the console
    /// those 16 bits move as they are through a 16-bit integer view (the
    /// title's `R16G16B16A16_UINT` and `R16_UINT` buffers) and a 16-bit
    /// float one alike; an unsigned view carries them unchanged, and the
    /// host shows a 16-bit float or signed buffer view at these places as
    /// the unsigned format of the same layout.
    pub half_views: Vec<(u8, u32)>,
    /// The accesses lowered so, for the log.
    pub half_accesses: u32,
    /// A console wave64 compute program run as two host waves of 32 that meet at a group
    /// barrier around its LDS accesses (`lower::Lower::split_lds`): the meetings made, and
    /// those left out where no LDS write can lie since the halves last met
    /// (`lower::lds_left_out`). Zero for every other program.
    pub lds_meetings: [u32; 2],
    /// The tables' constant views the program reads, each one it loads from
    /// a fixed place in a table ([`SLOT_TABLES`]): root parameter, dword of
    /// the view in its table, the end of the bytes it reads there at
    /// offsets fixed in its code, and the number of its reads at offsets
    /// the code computes. For the host's diagnostics: the reads past a
    /// view's size.
    pub constant_reads: Vec<(u8, u32, u32, u32)>,
    /// The table entries (root parameter, entry) whose dword the program
    /// takes as a view's heap slot alone: it reads the view's descriptor as
    /// numbers (its size), or reads or writes the view through a handle that
    /// is no raw shader view's. With
    /// [`EVERY_ENTRY`] for the entry: any entry of the table (it reaches
    /// the table for such a use at a place its code does not fix). At
    /// every other entry the host may name a buffer view's bytes where they
    /// lie in place of a view ([`BYTES_IN_HEAP`]): the program makes only
    /// raw handles of it, which take the dword either way, or none.
    pub slot_views: Vec<(u8, u32)>,
}

/// The entry of [`HostShader::slot_views`] that stands for every entry of
/// its table.
pub const EVERY_ENTRY: u32 = u32::MAX;

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    let _zone = larp_tracy::zone!("shader: translate");
    let c = Container::parse(container)?;
    let native = translated_program(&c)?;
    let p = crate::spill::build(&native)?;
    // Host ray queries in place of listed structure walks ([`sites`]); as before if that
    // form does not translate.
    if let Some(q) = sites::substituted(&c, &native, &p) {
        match translate_built(&c, &native, &q) {
            Ok(shader) => return Ok(shader),
            Err(e) => sites::note(by_hash::hash(&c), &format!("translated with its walks: {e}")),
        }
    }
    translate_built(&c, &native, &p)
}

/// [`translate`] of a pixel program's container, as the variant that takes the
/// quad sample mask: the program begins by killing every pixel whose bit of the
/// [`USER_QUAD_MASK`] dword is clear, and is depth-tested after it runs
/// (`lower::with_quad_mask`). Programs of other stages translate as by [`translate`].
pub fn translate_quad_masked(container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::with_quad_mask(|| translate(container))
}

/// The pixel stage of the quad mask variant of a pipeline that has none (depth or
/// stencil only): it reads the position the first stage writes (`first`, its
/// translation's container, at the same row of its signature), kills the pixels
/// whose bit of the [`USER_QUAD_MASK`] dword is clear and writes no target.
pub fn quad_mask_ps(first: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(first)?;
    let outputs = match c.part(FourCC::OSG1) {
        Some(part) => signature(part.data)?,
        None => Vec::new(),
    };
    let mut position = outputs
        .into_iter()
        .find(|e| e.kind == 3)
        .ok_or(ShaderError::Malformed("a first stage that writes no position"))?;
    position.interp = 4;
    position.usage = 0;
    let mut s = shader::Shader::new(true);
    s.inputs = vec![position];
    let b = s.entry;
    let h = s.user_data_handle();
    s.user_data = 1;
    let row = s.m.i32(0);
    let r = s.op(b, "cbufferLoadLegacy.i32", bitcode::Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row]);
    let mask = s.m.extract(b, r, 0);
    s.kill_by_quad_mask(b, 0, mask);
    s.m.terminate(b, bitcode::Term::Ret);
    Ok(HostShader {
        stage: HwStage::Ps,
        dxil: s.finish(),
        user_data: vec![UserData { index: 0, slot: 0, root: RootType::Other(USER_QUAD_MASK), dword: 0 }],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        lds_meetings: [0; 2],
    })
}

/// The program of `c` that [`translate`] translates: its vertex, pixel, compute or mesh
/// program.
fn translated_program(c: &Container) -> Result<NativeProgram, ShaderError> {
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute or mesh program",
        })
}

/// Whether [`translate`] of `container` can differ between builds with and without the
/// `diagnostics` feature: in a diagnostics build, for a program with a site with a candidate body
/// in [`sites`]' table, which such a build counts ([`sites::counted`], for no other program).
/// The translation reads the feature nowhere else but in [`loop_limit`], whose value is a setting
/// of its own. The shader cache keys on it.
pub fn differs_by_diagnostics(container: &[u8]) -> bool {
    sites::counted() && Container::parse(container).is_ok_and(|c| sites::has_bodies(by_hash::hash(&c)))
}

/// [`translate`] of the program built. A pixel program whose killed lanes go on with their
/// quad ([`structure::live_quad_sources`]) and does not translate so is translated with them
/// leaving at the kill ([`structure::without_live_quads`]), as before they went on.
fn translate_built(c: &Container, native: &NativeProgram, p: &ir::Program) -> Result<HostShader, ShaderError> {
    FELL_BACK.with(|f| f.set(None));
    if native.stage != HwStage::Ps {
        // Whole-quad mode is a pixel program's: no other stage has a kill that goes on.
        return structure::without_live_quads(|| translate_structured(c, native, p));
    }
    match translate_structured(c, native, p) {
        Err(e) if !structure::live_quad_sources(p).is_empty() => {
            FELL_BACK.with(|f| f.set(Some(e)));
            structure::without_live_quads(|| translate_structured(c, native, p))
        }
        r => r,
    }
}

thread_local! {
    /// Why the last [`translate_built`] on this thread left its killed lanes leaving at the
    /// kill, if it did ([`live_quads_fell_back`]).
    static FELL_BACK: std::cell::Cell<Option<ShaderError>> = const { std::cell::Cell::new(None) };
}

/// Whether the last translation on this thread fell back to killed lanes leaving at the kill,
/// with the error of the attempt that had them go on; taken once.
pub fn live_quads_fell_back() -> Option<ShaderError> {
    FELL_BACK.take()
}

/// The kills of the last emission on this thread ([`emit`]) whose branch a lane takes by its
/// quad ([`structure::live_quad_sources`]): those where a quad with no live lane leaves, and
/// those where every lane goes on (the kill sits where a quad's lanes may be apart).
pub fn live_quads_lowered() -> [u32; 2] {
    lower::take_live_quads()
}

/// The kills of `container`'s pixel program whose killed lanes go on with their quad
/// ([`structure::live_quad_sources`]): mask operations whose result an `s_wqm` reads and whose
/// SCC a branch reads. Zero for any other program, and for one that does not build.
pub fn live_quad_kills(container: &[u8]) -> usize {
    let Ok(c) = Container::parse(container) else { return 0 };
    let Ok(native) = translated_program(&c) else { return 0 };
    if native.stage != HwStage::Ps {
        return 0;
    }
    let Ok(p) = crate::spill::build(&native) else { return 0 };
    let sources = structure::live_quad_sources(&p);
    let read: std::collections::HashSet<_> = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.name().starts_with("s_cbranch_scc"))
        .filter_map(|i| i.read(ir::Reg::Scc))
        .collect();
    p.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.write(ir::Reg::Scc).is_some_and(|s| read.contains(&s)))
        .filter(|i| i.writes.iter().any(|&(r, v)| matches!(r, ir::Reg::S(_)) && sources.contains(&v)))
        .count()
}

/// The instructions of `container`'s program that read other lanes as the console's lanes:
/// [pixel reads within a quad, compute samples with implicit derivatives, `ds_bpermute_b32` in a
/// compute wave of 64] ([`lower::lane_reads`]). Zeros for a program that does not build.
pub fn lane_reads(container: &[u8]) -> [usize; 3] {
    let Ok(c) = Container::parse(container) else { return [0; 3] };
    let Ok(native) = translated_program(&c) else { return [0; 3] };
    let Ok(p) = crate::spill::build(&native) else { return [0; 3] };
    lower::lane_reads(&p, native.stage, native.wave64)
}

/// [`translate_built`] of one structurisation.
fn translate_structured(c: &Container, native: &NativeProgram, p: &ir::Program) -> Result<HostShader, ShaderError> {
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let st = structure::structure(p);
    let res = resource::track(p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(p, native)?;
    let st = st?;
    emit(c, native, p, &st, &io, &res)
}

/// Emits a program whose earlier stages already ran.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let _zone = larp_tracy::zone!("shader: emit");
    ir::with_gone(by_hash::stripped_gone(c), || {
        match emit_forms(c, native, p, st, io, res) {
            // A descriptor only measured: once more with eight-dword loads taken for 2D
            // images ([`lower::with_measured_descriptors`]).
            Err(ShaderError::Unsupported { what, .. }) if what == lower::ONLY_DATA => {
                lower::with_measured_descriptors(|| emit_forms(c, native, p, st, io, res))
            }
            r => r,
        }
    })
}

/// [`emit`]: the forms tried.
fn emit_forms(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    // (what an earlier program's lowering on this thread left behind)
    lower::take_needs();
    lower::take_live_quads();
    // the rules of this one program, for every form of it tried below
    let _rules = by_hash::enter(by_hash::rules(c));
    let _hash = by_hash::enter_hash(by_hash::hash(c));
    // and its lowering details by its own hash ([`by_hash::Lowering`])
    let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
    // A program named in [`by_hash`]: each host wave as a wave of its own, where its wave-wide
    // values are the allocation idiom's ([`lower::wave_local`]), before the form that has the
    // two host waves exchange them.
    if by_hash::rule(c) == Some(by_hash::Rule::LocalWaves)
        && native.stage == HwStage::Cs
        && native.wave64
        && host_uses_wave32()
        && lower::wave_local(p, st).is_ok()
    {
        let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
        if matches!(&local, Ok((_, wave)) if *wave != Some(64)) {
            return local.map(|(shader, _)| shader);
        }
    }
    let original = emit_program(c, native, p, st, io, res);
    // A console wave64 compute program on a host of 32-lane waves that
    // still needs 64 lanes, or whose cross-lane code sits where not every
    // lane runs: once more with its early-outs left out
    // ([`ir::without_early_outs`]), which is what usually keeps the whole
    // body from being a block every lane runs.
    let stuck = match &original {
        Ok((_, wave)) => *wave == Some(64),
        Err(ShaderError::Unsupported { what, .. }) => lower::needs_every_lane(what),
        Err(_) => false,
    };
    // (a mask with lanes elsewhere is only helped by the exact forms: not by each half-wave
    // on its own)
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::MASK_ELSEWHERE);
    if stuck && native.stage == HwStage::Cs && native.wave64 && host_uses_wave32() {
        let done = |r: &Result<(HostShader, Option<u32>), ShaderError>| matches!(r, Ok((_, wave)) if *wave != Some(64));
        // A program named in [`by_hash`]: as the console runs it, two console lanes to a
        // host thread ([`lane_pairs`]).
        if by_hash::rule(c) == Some(by_hash::Rule::LanePairs) {
            let paired = lane_pairs(c, native, p);
            if done(&paired) {
                return paired.map(|(shader, _)| shader);
            }
        }
        // Each host wave as a wave of its own (`lower::with_local_waves`),
        // for programs still stopped where not every lane runs. Where the
        // wave operations are the allocation idiom ([`lower::wave_local`])
        // that is exact. Other programs are taken the same way last of all,
        // each half-wave giving its own results (approximate: a tile-wide
        // result becomes two half-tile ones).
        let idiom = |p: &ir::Program, st: &structure::Structured| match lower::wave_local(p, st) {
            Ok(()) => true,
            Err(_) => false,
        };
        // The program in two other forms: without its early-outs, and
        // without any branch that only skips code no lane is left for.
        let form = |p: Option<ir::Program>| {
            p.and_then(|p| {
                let st = structure::structure(&p).ok()?;
                let io = io::raise(&p, native).ok()?;
                let res = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
                Some((p, st, io, res))
            })
        };
        // A program named in [`by_hash`]: as the console runs it. No skip is left out (a
        // lane the console keeps out of a region stays out of it), the per-lane branches
        // around its cross-lane code are the whole wave's ([`widen`]), and the two host
        // waves exchange there.
        if by_hash::rule(c) == Some(by_hash::Rule::WaveWide) {
            let again = widen(c, native, p, false, Some((st, io, res)));
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        // A program named in [`by_hash`]: as the console runs it. No skip is left out (a
        // lane the console keeps out of a region stays out of it), the per-lane branches
        // around its cross-lane code are the whole wave's ([`widen`]), the two host waves
        // exchange there, and first-lane reads of values made of scalars need no exchange
        // ([`lower::with_made`]).
        if by_hash::rule(c) == Some(by_hash::Rule::WaveWideMade) {
            let again = lower::with_made(|| widen(c, native, p, false, Some((st, io, res))));
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        let forms = [form(ir::without_early_outs(p)), form(ir::without_skips(p, false))];
        for f in &forms {
            if let Some((p, st, io, res)) = f {
                let again = emit_program(c, native, p, st, io, res);
                if done(&again) {
                    return again.map(|(shader, _)| shader);
                }
            }
        }
        // The form with every skip left out that the code after it cannot see
        // ([`ir::without_skips`]): made where it is first tried (below), taken again last.
        let mut deep = None;
        // exact first: each host wave on its own where that is exact (the idiom, every
        // form; no barriers), then the other exact forms; then approximate
        for exact in [true, false] {
            if !exact {
                // Before anything approximate, the exact forms that cost group barriers.
                // Every skip left out that the code after it cannot see
                // ([`ir::without_skips`], `deep`): most of the body is then code every
                // lane runs, where the two host waves can exchange.
                let deep = deep.get_or_insert_with(|| form(ir::without_skips(p, true)));
                if let Some((p, st, io, res)) = &*deep {
                    let again = emit_program(c, native, p, st, io, res);
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
                // A program named in [`by_hash`]: as the console runs it. The branches around
                // its wave-wide values are taken by the whole console wave ([`widen`], on the
                // program as it is: no skip is left out, so a wave with no lane left for a
                // region stays out of it as on the console), and the two host waves exchange
                // those values there.
                if by_hash::rule(c) == Some(by_hash::Rule::ConsoleBranches) {
                    let again = lower::with_console_branches(|| widen(c, native, p, true, None));
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
            }
            if exact_only {
                continue;
            }
            // The program as it is before its other forms: a host wave on
            // its own may leave at an early-out as the console's wave does,
            // so nothing is gained by leaving the early-outs out, and
            // without them the lanes and groups the console drops after a
            // few loads walk every loop on whatever their records hold
            // (CS_Prop_BatchCull and CS_Tree_BatchCull: counts and offsets
            // read from the heap, in loops nested three deep).
            if idiom(p, st) == exact {
                let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
            for f in &forms {
                if let Some((p, st, io, res)) = f
                    && idiom(p, st) == exact
                {
                    let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
            }
        }
        if !exact_only {
            // Last: every mask and lane read per host wave.
            for f in &forms {
                if let Some((p, st, io, res)) = f {
                    let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
            }
            let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
            if done(&local) {
                return local.map(|(shader, _)| shader);
            }
        }
        // Last of all: the per-lane branches around the places still stopped taken as the
        // console takes them, by the whole wave at once ([`widen`]), at two group barriers per
        // such branch, for a program every other form left at 64 lanes. It comes after every
        // other form because it puts group barriers inside branches and loops, and four runs
        // lost the card in a submission of two programs that had just moved to it
        // (`ptfx_CS_lightAtlas_Sprite` and `_Trail`); those programs are taken by an earlier
        // form and never get here. A program left at 64 lanes is refused by a host of 32-lane
        // waves (its pipeline fails, E_INVALIDARG on an RTX 5070), so it never runs either
        // way. On an RTX 5070 this brings `CS_Tiling_Generate_Opaque` and `CS_Visibility` to
        // 32 lanes.
        let deep = deep.get_or_insert_with(|| form(ir::without_skips(p, true)));
        let bases = [
            deep.as_ref().map(|f| &f.0),
            forms[1].as_ref().map(|f| &f.0),
            forms[0].as_ref().map(|f| &f.0),
            Some(p),
        ];
        if let Some(base) = bases.into_iter().flatten().next() {
            let first = std::ptr::eq(base, p).then_some((st, io, res));
            let again = widen(c, native, base, false, first);
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        // Still at 64 lanes: the host refuses the pipeline (E_INVALIDARG) and the program
        // never runs. Once more without the cautious half of the stall guard of
        // `ir::without_skips` (a skip kept in front of any region that reads lanes and has a
        // loop; one in front of a loop that provably never ends for an empty wave stays): with
        // it CS_CalcRasterClassificationListCounts (eae3498e6553afa8) and its two variants
        // (67353810417f6c19, 4e9b58cc637d9272) keep the skip in front of the thread-0 prefix sum
        // over the group's waves (0xfb8 in eae3...), whose two loops are bounded by scalar
        // counters and end on any wave, and an RTX 4070 refused all three.
        if matches!(&original, Ok((_, Some(64)))) {
            if ir::stall_guard_off() {
                ir::note_still_wide();
            } else {
                let (again, wide) =
                    ir::without_stall_guard(|| emit_forms(c, native, p, st, io, res));
                if again.is_ok() && !wide {
                    return again;
                }
            }
        }
    }
    // SCC of a mask operation joined with a scalar test behind a per-lane skip (the 32-lane
    // trace programs), or a scalar descriptor joined there (`lower::Lower::split_join`): right
    // once the wave takes that skip together ([`widen`]; the lowering has named the skipped
    // blocks).
    let original = match original {
        Err(ShaderError::Unsupported { what, .. })
            if native.stage == HwStage::Cs && what == lower::LANE_MASK =>
        {
            let initial_needs = lower::take_needs();
            let initial_wide = if initial_needs.is_empty() {
                Vec::new()
            } else {
                lower::branches_around_of(p, st, res, &initial_needs).unwrap_or_default()
            };
            let again = widen_with(c, native, p, false, initial_wide, Some((st, io, res)));
            match again {
                Ok(_) => again,
                // (a descriptor joined after a per-lane skip: each lane's own, non-uniform,
                // rather than no translation)
                Err(_) => lower::with_split_joins(|| emit_program(c, native, p, st, io, res)),
            }
        }
        other => other,
    };
    let original = original.map(|(shader, _)| shader);
    // Retry unsupported programs only. Threading can separate an unknown
    // register value from its apparent use on a mutually exclusive path.
    if !matches!(original, Err(ShaderError::Unsupported { .. })) {
        return original;
    }
    let edges = threading::constant_edges(p, st);
    if edges.is_empty() {
        return original;
    }
    let p = ir::thread_edges(p, &edges)?;
    let st = structure::structure(&p)?;
    let io = io::raise(&p, native)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    match emit_program(c, native, &p, &st, &io, &res) {
        // (a descriptor joined after a per-lane skip, as above: each lane's own rather than
        // no translation)
        Err(ShaderError::Unsupported { what, .. }) if what == lower::LANE_MASK => {
            lower::with_split_joins(|| emit_program(c, native, &p, &st, &io, &res))
        }
        r => r,
    }
    .map(|(shader, _)| shader)
}

#[cfg(test)]
thread_local! {
    /// How many branches the last [`widen`] on this thread took wave-wide, for tests.
    pub(super) static WIDENED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How many rounds (structure, lowering) the last [`widen`] on this thread made, for tests.
    pub(super) static WIDEN_ROUNDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// [`widen`] without its guess of the inner branches ([`inner_lane_branches`]), for tests.
    pub(super) static NO_GUESS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// [`widen`] with the passes of the round that tries its guess refusing that round, as a
    /// structure pass would a guessed branch whose lane conditions grow too large, for tests.
    pub(super) static REFUSE_TRIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) with the per-lane
/// branches around its cross-lane code taken wave-wide ([`structure::structure_wide`]): the
/// lowering names the blocks where the two host waves must meet and could not
/// (`lower::take_needs`), the branches whose regions hold them are widened, and so on until
/// it translates or a branch cannot be widened. Only where a thread group is one console
/// wave: with several, the waves of a group would decide differently and a barrier inside
/// such a branch would wait for threads that never come.
///
/// `per_lane_resources`: the resources are tracked on the per-lane form of the program
/// instead of the widened one. A waterfall loop is proven on what a lane knows where it
/// enters the loop ([`resource::track`]); inside a widened branch a lane knows nothing of
/// its own EXEC bit, the proof fails, and the loop's first-lane read would be exchanged
/// between the host waves inside a loop each lane leaves on its own. The loop is the same
/// console code either way: a lane in EXEC is served on the pass that reads its own value,
/// and a lane outside EXEC (which the per-lane form does not bring there) has every
/// instruction of the loop masked off and leaves after one pass.
fn widen(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    per_lane_resources: bool,
    first: Option<(&structure::Structured, &io::Io, &resource::Resources)>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    widen_with(c, native, p, per_lane_resources, Vec::new(), first)
}

/// [`widen`], with the branches of `initial_wide` wide from the first round on. `first`: the
/// caller's structure, IO and resources of `p` (`structure(p)`, no branch wide), taken for the
/// first round when it has none wide rather than made again.
///
/// Each round is a structure pass and a lowering of the whole program, and a branch on a lane
/// mask inside one taken wave-wide often turns per-lane only once that one is wide (the lanes
/// outside its mask run there now): the rounds would widen the branches around a need one
/// ring at a time. So the first stuck round also widens those inner branches
/// ([`inner_lane_branches`]), as a guess: kept if the round it makes translates, else (stuck,
/// refused by the lowering or by the structure, IO or resource passes before it) dropped, and
/// that round made again without them, as without the guess.
fn widen_with(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    per_lane_resources: bool,
    initial_wide: Vec<usize>,
    first: Option<(&structure::Structured, &io::Io, &resource::Resources)>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "wave-wide branches in a thread group of several console waves",
    };
    match native.io {
        // (a program whose waves are the host's meets no one: no barrier, any group)
        crate::native::StageIo::Cs(_) if !(native.wave64 && host_uses_wave32()) => {}
        crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64 => {}
        _ => return Err(NOT),
    }
    let mut wide: std::collections::HashSet<usize> = initial_wide.into_iter().collect();
    let per_lane = if per_lane_resources {
        let st = structure::structure(p)?;
        Some(resource::track(p, &native.layout, native.stage, Some(&st))?)
    } else {
        None
    };
    // (a first round with no branch wide is `structure(p)`: the caller's, when it has it)
    let mut first = first.filter(|_| !per_lane_resources && wide.is_empty());
    // (the inner branches guessed on the first stuck round, on trial in the next one)
    let mut may_guess = guess_allowed();
    let mut guessed: Vec<usize> = Vec::new();
    #[cfg(test)]
    WIDEN_ROUNDS.set(0);
    loop {
        #[cfg(test)]
        WIDEN_ROUNDS.set(WIDEN_ROUNDS.get() + 1);
        let (made_st, made_io, tracked);
        let (st, io, res) = match first.take() {
            Some(f) => f,
            None => {
                let made = structure::structure_wide(p, &wide).and_then(|st| {
                    let raised = io::raise(p, native)?;
                    let tracked = match per_lane {
                        Some(_) => None,
                        None => Some(resource::track(p, &native.layout, native.stage, Some(&st))?),
                    };
                    Ok((st, raised, tracked))
                });
                #[cfg(test)]
                let made = if REFUSE_TRIAL.get() && !guessed.is_empty() {
                    Err(ShaderError::Isa {
                        offset: 0,
                        reason: "a guess refused, for tests",
                    })
                } else {
                    made
                };
                (made_st, made_io, tracked) = match made {
                    Ok(made) => made,
                    Err(_) if !guessed.is_empty() => {
                        // (the passes refused the round with the guess: again without it)
                        let trial = std::mem::take(&mut guessed);
                        wide.retain(|b| !trial.contains(b));
                        continue;
                    }
                    Err(e) => return Err(e),
                };
                let res = match (&per_lane, &tracked) {
                    (Some(res), _) | (None, Some(res)) => res,
                    (None, None) => unreachable!("tracked when there is no per-lane form"),
                };
                (&made_st, &made_io, res)
            }
        };
        lower::take_needs();
        let r = emit_program(c, native, p, st, io, res);
        let needs = lower::take_needs();
        // (or translated for 64-lane waves still: shared memory read and written where not
        // every lane runs, whose blocks the lowering names too)
        let stuck = matches!(&r, Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || *what == lower::LANE_MASK && !needs.is_empty())
            || matches!(&r, Ok((_, Some(64)))) && !needs.is_empty();
        if !guessed.is_empty() {
            let trial = std::mem::take(&mut guessed);
            if stuck || r.is_err() {
                // (the guess did not make it translate: this round again without it)
                wide.retain(|b| !trial.contains(b));
                continue;
            }
        }
        if !stuck {
            // The console-wave form ([`lower::with_made`]) gives every thread the console
            // wave's scalars only if none written where some lanes run is read where the
            // others run too (a thread that skipped the writer would hold another value):
            // refused otherwise.
            if lower::made_on() && r.is_ok() {
                let escapes = lower::scalar_escapes(p, st);
                if escapes.is_none_or(|e| !e.is_empty()) {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "a scalar written where some lanes run, read where the others run",
                    });
                }
            }
            #[cfg(test)]
            WIDENED.set(wide.len());
            return r;
        }
        let around = lower::branches_around_of(p, st, res, &needs).unwrap_or_default();
        let more: Vec<usize> = around
            .iter()
            .copied()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() {
            #[cfg(test)]
            WIDENED.set(wide.len());
            return r;
        }
        if std::mem::take(&mut may_guess) {
            guessed = inner_lane_branches(p, st, &around, &needs);
            guessed.retain(|b| !wide.contains(b));
        }
        wide.extend(more);
        wide.extend(guessed.iter().copied());
    }
}

/// Whether [`widen_with`] guesses the inner branches: always, but in tests that ask it not to
/// ([`NO_GUESS`]).
fn guess_allowed() -> bool {
    #[cfg(test)]
    if NO_GUESS.get() {
        return false;
    }
    guess_widen()
}

/// `LARP_SHADER_GUESS_WIDEN`: whether [`widen_with`] guesses the lane-mask
/// branches inside the branches it widens (`LARP_SHADER_GUESS_WIDEN`). On by
/// default; `0`, `off`, `false` or `no` widens one ring a round as before
/// the guess, for an A/B. Its value is part of the shader cache's key
/// (`larp-gpu`'s `shader_cache`), so neither run is served the other's
/// translations.
pub fn guess_widen() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_GUESS_WIDEN.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_opt_out(std::env::var("LARP_SHADER_GUESS_WIDEN").ok().as_deref()))
}

/// The branches on a lane mask (`s_cbranch_execz`, `execnz`, `vccz`, `vccnz`) inside the
/// region of a branch of `around` (per-lane branches of `st` about to be taken wave-wide,
/// [`lower::lane_regions`]) whose own region in `p`'s control flow (the blocks reached from
/// the branch before its immediate post-dominator) holds a block of `needs`: those that
/// [`widen_with`]'s later rounds may find per-lane, one ring at a time.
fn inner_lane_branches(
    p: &ir::Program,
    st: &structure::Structured,
    around: &[usize],
    needs: &[usize],
) -> Vec<usize> {
    let regions = lower::lane_regions(st).unwrap_or_default();
    let inside = |d: usize| {
        regions
            .iter()
            .any(|(a, r)| around.contains(a) && r.get(d).copied().unwrap_or(false))
    };
    let lane_mask = |d: usize| {
        matches!(p.blocks[d].exit, ir::Exit::Branch { .. })
            && matches!(
                p.blocks[d].insts.last().map(|i| i.name()),
                Some("s_cbranch_execz" | "s_cbranch_execnz" | "s_cbranch_vccz" | "s_cbranch_vccnz")
            )
    };
    let candidates: Vec<usize> = (0..p.blocks.len())
        .filter(|&d| !around.contains(&d) && lane_mask(d) && inside(d))
        .collect();
    if candidates.is_empty() {
        return Vec::new();
    }
    // post-dominator sets (bit `x` of row `b`: `x` post-dominates `b`), the exits' their own
    let n = p.blocks.len();
    let words = n.div_ceil(64);
    let mut pdom = vec![u64::MAX; n * words];
    for b in 0..n {
        if p.blocks[b].exit.successors().is_empty() {
            let row = &mut pdom[b * words..(b + 1) * words];
            row.fill(0);
            row[b / 64] |= 1 << (b % 64);
        }
    }
    let mut row = vec![0u64; words];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let succ = p.blocks[b].exit.successors();
            if succ.is_empty() {
                continue;
            }
            row.fill(u64::MAX);
            for &s in succ.iter() {
                for (w, x) in row.iter_mut().enumerate() {
                    *x &= pdom[s * words + w];
                }
            }
            row[b / 64] |= 1 << (b % 64);
            if row[..] != pdom[b * words..(b + 1) * words] {
                pdom[b * words..(b + 1) * words].copy_from_slice(&row);
                changed = true;
            }
        }
    }
    let post = |b: usize, x: usize| pdom[b * words + x / 64] >> (x % 64) & 1 == 1;
    candidates
        .into_iter()
        .filter(|&d| {
            // the immediate post-dominator: the strict one every other strict one post-dominates
            // (none for a block with no path to an exit, which keeps the full set: its walk is
            // bounded by `seen` alone and can only guess more, which the trial round covers)
            let strict: Vec<usize> = (0..n).filter(|&x| x != d && post(d, x)).collect();
            let ipdom = strict
                .iter()
                .copied()
                .find(|&x| strict.iter().all(|&y| y == x || post(x, y)));
            let mut seen = vec![false; n];
            let mut stack: Vec<usize> = p.blocks[d].exit.successors().iter().copied().collect();
            while let Some(b) = stack.pop() {
                if Some(b) == ipdom || b == d || std::mem::replace(&mut seen[b], true) {
                    continue;
                }
                if needs.contains(&b) {
                    return true;
                }
                stack.extend(p.blocks[b].exit.successors().iter().copied());
            }
            false
        })
        .collect()
}

/// The bits of a corner's vertex index in a mesh primitive export. The hardware's export
/// gives each corner ten bits: a 9-bit index and above it the corner's edge flag (bits 9,
/// 19 and 29), which is no part of the index. `LARP_MESH_EDGE_FLAGS=1` reads it so;
/// without it all ten bits are taken as the index, and a primitive with an edge flag set
/// names a vertex past the declared count and is culled.
fn corner_index_mask() -> u32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("LARP_MESH_EDGE_FLAGS").is_some_and(|v| v == "1")) {
        0x1FF
    } else {
        0x3FF
    }
}

/// A console wave64 compute program for a host of 32-lane waves, exact and without a group
/// barrier in its body: the program as the console runs it, each host thread running two
/// console lanes.
///
/// Every branch on a lane mask is taken by the whole wave ([`structure::structure_wide`]
/// with all of them), so the lanes of a wave stay together from the first instruction to the
/// last as on the console, EXEC is a guard on each vector instruction, and a scalar register
/// holds the wave's one value. Lowered as for a host of 64-lane waves, that is the console's
/// program lane for lane. [`lower::with_lane_pairs`] then gives each host thread lanes `n` and
/// `n + 32` of a console wave: a host wave of 32 holds all 64, and a ballot, a reduction, a
/// first-lane read is the console wave's without anything crossing between host waves.
///
/// For a thread group of whole console waves that uses no group memory (the console waves of
/// a group then share nothing; each is a host wave of the group's `threads / 2` host
/// threads).
fn lane_pairs(c: &Container, native: &NativeProgram, p: &ir::Program) -> Result<(HostShader, Option<u32>), ShaderError> {
    let per_lane = structure::structure(p)?;
    let wide: std::collections::HashSet<usize> =
        (0..p.blocks.len()).filter(|&b| per_lane.wave_any.get(b).copied().flatten().is_some()).collect();
    let st = structure::structure_wide(p, &wide)?;
    let io = io::raise(p, native)?;
    let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
    lower::take_needs();
    let r = lower::with_lane_pairs(|| emit_program(c, native, p, &st, &io, &res));
    lower::take_needs();
    r
}

/// The translated program, and the wave size it requires of the host.
fn emit_program(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    // Interpolation as the console container's PSV0 declares it, falling back
    // to DXC's defaults when no PSV0 is present; pixel inputs that are read
    // also get the mode their barycentrics say.
    let psv_modes = c
        .part(FourCC::PSV0)
        .and_then(|p| psv_interps(p.data, pixel));
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        let from_psv = psv_modes.as_ref().and_then(|m| {
            let key = match e.row {
                Some(r) => (true, r, e.col, 0),
                None => (false, 0, 0, e.kind),
            };
            m.get(&key).copied().filter(|&mode| mode != 0)
        });
        e.interp = from_psv.unwrap_or(match (e.kind, e.comp) {
            (3, _) => 4,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            // Until a read says which mode (`lower`).
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        });
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            if !matches!(e.interp, 5 | 7) {
                e.interp = 5;
            }
        }
    }
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (the title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let parts = lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride,
    };
    let l = lower::with_idle_lds_reads(by_hash::idle_lds_reads(c), || lower::lower(&parts))?;
    let wave_size = l.wave_size;
    let shader = HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter |= 0x80;
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views: l.half_views,
        half_accesses: l.half_accesses,
        lds_meetings: l.lds_meetings,
        constant_reads: l.constant_reads,
        slot_views: l.slot_views,
    };
    Ok((shader, wave_size))
}

/// Per-element interpolation modes from a console container's `PSV0` part,
/// keyed by `(allocated, row, col, unallocated_kind)`.
fn psv_interps(
    d: &[u8],
    inputs: bool,
) -> Option<std::collections::HashMap<(bool, u32, u8, u8), u8>> {
    use crate::dxbc::u32_at;
    let info_sz = u32_at(d, 0).ok()? as usize;
    if info_sz < 36 || 4 + info_sz > d.len() {
        return None;
    }
    let in_el = usize::from(*d.get(4 + 28)?);
    let out_el = usize::from(*d.get(4 + 29)?);
    let mut pos = 4 + info_sz;
    let res_cnt = u32_at(d, pos).ok()? as usize;
    pos += 4;
    if res_cnt > 0 {
        let res_sz = u32_at(d, pos).ok()? as usize;
        pos = pos.checked_add(4)?.checked_add(res_cnt.checked_mul(res_sz)?)?;
    }
    let str_len = u32_at(d, pos).ok()? as usize;
    pos = pos.checked_add(4)?.checked_add(str_len)?;
    let idx_cnt = u32_at(d, pos).ok()? as usize;
    pos = pos.checked_add(4)?.checked_add(idx_cnt.checked_mul(4)?)?;
    if pos >= d.len() {
        return Some(std::collections::HashMap::new());
    }
    let el_sz = u32_at(d, pos).ok()? as usize;
    pos += 4;
    if el_sz < 14 {
        return None;
    }
    let (start, count) = if inputs { (0, in_el) } else { (in_el, out_el) };
    let end = start.checked_add(count)?;
    if pos.checked_add(end.checked_mul(el_sz)?)? > d.len() {
        return None;
    }
    let mut out = std::collections::HashMap::with_capacity(count);
    for k in start..end {
        let e = &d[pos + k * el_sz..pos + (k + 1) * el_sz];
        let alloc = e[10] >> 6 & 1 != 0;
        let key = if alloc {
            (true, u32::from(e[9]), (e[10] >> 4) & 3, 0)
        } else {
            (false, 0, 0, e[11])
        };
        out.insert(key, e[13]);
    }
    Some(out)
}

/// The rows of an `ISG1`/`OSG1` part.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // barycentrics
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}
