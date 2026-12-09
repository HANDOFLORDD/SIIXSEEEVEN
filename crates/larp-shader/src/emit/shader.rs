//! A DXIL vertex, pixel, compute or mesh shader under construction: the module,
//! the `dx.op` declarations it calls, its signatures and bound resources,
//! and the metadata and container that wrap it up (SM 6.6, validator 1.6).

use super::bitcode::{Attr, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};

#[cfg(test)]
thread_local! {
    /// `(sampler, nonuniform)` of each view-heap handle made on this thread
    /// ([`Shader::heap_handle`]), for tests.
    pub(crate) static HEAP_HANDLES: std::cell::RefCell<Vec<(bool, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads buffers through descriptors it picks from the view heap at an
/// index it computes (SM 6.6 dynamic resources): a raw buffer of
/// [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the bytes per
/// element of the buffer view at heap slot `i` (0: none or not a buffer).
/// The console's descriptor holds that stride and its hardware multiplies
/// the element index by it; the program's code does not say it, and the
/// used-resource list only names what tables hold. A shader that has this
/// root SRV also tells the host that the buffer views of the whole heap
/// must be ready when it runs, not only those its tables name. The dword's
/// top bits say more of a typed buffer view ([`VIEW_INTEGER`],
/// [`VIEW_SIGNED`]): a reader of the stride takes [`VIEW_STRIDE_BITS`].
pub const SLOT_STRIDES: u8 = 255;
/// Dwords of the [`SLOT_STRIDES`] buffer: heap indices are clamped to it.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;
/// The bits of a [`SLOT_STRIDES`] dword that hold the stride.
pub const VIEW_STRIDE_BITS: u32 = (1 << 30) - 1;
/// In a [`SLOT_STRIDES`] dword: a typed buffer view of an integer format
/// (`UINT` or `SINT`), whose 16-bit typed accesses (`_d16`) move the
/// channels' low 16 bits, not halves converted to and from floats (the
/// face network keeps its tensors in `R16G16B16A16_UINT` and `R16_UINT`
/// views). After VIctory 4243a96a (by cool_fox 9a6c829d6).
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed (`SINT`) format.
pub const VIEW_SIGNED: u32 = 1 << 30;

/// The root SRV `t<SLOT_SHIFTS>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads a buffer through a descriptor from a table or the view heap: a raw
/// buffer of [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the
/// bytes (0, 4, 8 or 12) by which the raw view at host view heap slot `i`
/// begins before the console's view it was made from (0 for any other
/// kind of view). D3D12 requires a raw view to begin on 16 bytes; the
/// console's untyped views (structured and raw) begin on any dword (the
/// instance culling's index lists), so the host makes each from
/// the 16 bytes at or below its start. The shader adds the dword to every
/// byte offset through such a view, except where the sum passes 2^32 (an
/// offset the console finds outside the view stays outside it), and takes
/// it from the bytes a size query reports. Root views have their own
/// dword for it ([`USER_VIEW_BIAS`]).
///
/// A slot that shows a host ray-tracing structure has [`SHIFT_STRUCTURE`]
/// there instead.
pub const SLOT_SHIFTS: u8 = 253;

/// The [`SLOT_SHIFTS`] dword of a host view heap slot that shows a host
/// ray-tracing structure (`larp_gpu::rt::show`), and of no other slot. A
/// replacement that picks a structure from the view heap by a slot it reads
/// from memory (a light record's) traces only a slot with it
/// (`shaders/replace/trace_shadow_rays.hlsli` `shows_structure`): any other
/// descriptor read as a structure is undefined, and on AMD RDNA 2 the walk
/// took its bytes as a node address, page-faulted in the descriptor range
/// and removed the device, or never ended and hung the GPU, at the world's
/// first frames. No raw read goes through such a slot, so no offset takes it.
pub const SHIFT_STRUCTURE: u32 = 0x80;

/// `t<SLOT_TABLES>` in [`ROOT_CBV_SPACE`] is a raw buffer of host view
/// slots the host binds for the stage: a view table's user-data dword is
/// the byte offset of the table's list there times 8, and the descriptor at
/// byte `b` of the table (its address as the console code computes it) is
/// the view at the heap slot in dword `b / 32` of the list. A stage that
/// reads a view table's descriptor lists the slot in
/// [`super::HostShader::root_srvs`]. Sampler tables are not read through
/// lists.
///
/// The dword of a constant view says where its constants lie, and the
/// shader reads them as raw bytes: with [`CONSTANTS_IN_HEAP`] set, at the
/// offset in its low 28 bits, in units of 16 bytes, of the raw view at
/// heap slot [`heap_view_slot`]; otherwise at byte 0 of the raw view at the
/// heap slot the dword names.
///
/// The dword of a buffer view may say the same of the view's bytes
/// ([`BYTES_IN_HEAP`]), except where the shader takes the dword as a slot
/// alone ([`super::HostShader::slot_views`]): the host then makes no view
/// of them.
///
/// For any slot word (bit 31 clear), bits 0..=28 ([`TABLE_SLOT_MASK`]) hold
/// the host view-heap slot and bits 29..=30 hold bits 2..=3 of the slot's
/// raw-view alignment shift (0, 4, 8 or 12 bytes, matching [`SLOT_SHIFTS`]).
/// Translated shaders unpack the shift directly from the table word instead
/// of loading `t<SLOT_SHIFTS>`.
pub const SLOT_TABLES: u8 = 252;

/// Mask for the host view-heap slot in a [`SLOT_TABLES`] word (bits 0..=28;
/// bits 29..=30 carry the raw-view alignment shift and bit 31 is
/// [`BYTES_IN_HEAP`] / [`CONSTANTS_IN_HEAP`]).
pub const TABLE_SLOT_MASK: u32 = 0x1fff_ffff;

/// The bit of a constant view's dword in a table's list ([`SLOT_TABLES`])
/// that says its constants lie in title memory the card reads in place.
pub const CONSTANTS_IN_HEAP: u32 = 1 << 31;

/// The bit of a buffer view's dword in a table's list ([`SLOT_TABLES`])
/// that says its bytes lie in title memory the card reads in place, in the
/// form of [`CONSTANTS_IN_HEAP`]: the view's first byte is at the offset in
/// the dword's low 28 bits, in units of 16 bytes, of the raw view at heap
/// slot [`heap_view_slot`]. The view has no end there: a read past its
/// bytes reads what lies after them in the title's memory. At no entry of
/// [`super::HostShader::slot_views`].
pub const BYTES_IN_HEAP: u32 = CONSTANTS_IN_HEAP;

/// The most bytes the view at [`heap_view_slot`] may show: a list's dword
/// names an offset in 28 bits of 16 bytes ([`CONSTANTS_IN_HEAP`]), and the
/// translation keeps the byte offset of every raw load below 2^31 - 64.
pub const CONSTANTS_REACH: u64 = 0x7fff_0000;

/// The view-heap slot of the raw view of the title memory the card reads
/// in place (the title's graphics heap), which a table's constants are
/// read through by offset ([`CONSTANTS_IN_HEAP`]): the first slot past the
/// null slot that ends the title's slots ([`view_title_limit`]), the same
/// in every shader translated under one limit. The host makes the view
/// there once and never again.
pub fn heap_view_slot() -> u32 {
    view_title_limit() + 1
}

/// Entries of the loop report's buffer ([`loop_report_slot`]), a power of
/// two; an entry is four dwords.
pub const LOOP_REPORT_ENTRIES: u32 = 1 << 16;

/// The view-heap slot of the loop report's buffer ([`super::loop_report`]):
/// the slot after [`heap_view_slot`], the same in every shader translated
/// under one limit. The host shows the buffer there, writable; where it
/// does not, the slot is null and the stores do nothing.
pub fn loop_report_slot() -> u32 {
    heap_view_slot() + 1
}

/// What the loop at console offset `offset` of program `hash` stores when a
/// lane of it is stopped by the iteration limit: the entry it stores to,
/// and the entry's dwords (the hash's halves, the offset, and the three
/// exclusive-ored with a mark, by which [`loop_report_read`] tells an entry
/// two programs wrote at once from a whole one).
pub fn loop_report_entry(hash: u64, offset: u32) -> (u32, [u32; 4]) {
    let (hi, lo) = ((hash >> 32) as u32, hash as u32);
    let entry = (lo ^ offset.wrapping_mul(0x9e37_79b1)) & (LOOP_REPORT_ENTRIES - 1);
    (entry, [hi, lo, offset, hi ^ lo ^ offset ^ LOOP_REPORT_MARK])
}

const LOOP_REPORT_MARK: u32 = 0x4c4f_4f50;

/// The program and loop offset of a loop report entry, if it is whole
/// ([`loop_report_entry`]).
pub fn loop_report_read(d: [u32; 4]) -> Option<(u64, u32)> {
    (d[3] == d[0] ^ d[1] ^ d[2] ^ LOOP_REPORT_MARK).then(|| (u64::from(d[0]) << 32 | u64::from(d[1]), d[2]))
}

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host keeps copies of the title
/// memory shaders use; a shader with such an access finds the copy by the
/// address:
///
/// - the root SRV `t<SLOT_MEMORY>` in [`ROOT_CBV_SPACE`] is a directory of
///   [`MEMORY_PAGES`] entries of two dwords, one per 64 KiB of title
///   address space: the number of the host copy holding that page (0: none
///   yet) and the page's byte offset in that copy;
/// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base`
///   the user-data dword of kind [`USER_MEMORY_BASE`]; slot `base` itself
///   reads zeros and drops writes;
/// - the root UAV `u<SLOT_FAULTS>` takes the page numbers of accesses that
///   found no copy ([`MEMORY_FAULTS`] dwords, dword 0 a sink), which the
///   host reads afterwards to make those copies for the frames to come.
pub const SLOT_MEMORY: u8 = 254;
/// See [`SLOT_MEMORY`].
pub const SLOT_FAULTS: u8 = 253;
/// Entries of the [`SLOT_MEMORY`] directory: title addresses below 128 GiB.
pub const MEMORY_PAGES: u32 = 1 << 21;
/// Dwords of the [`SLOT_FAULTS`] buffer.
pub const MEMORY_FAULTS: u32 = 4096;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the memory copies' views ([`SLOT_MEMORY`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV, and for the root SRVs of programs with
/// a spilled user-data table.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host sets: the number of
/// the first thread group in x. The console dispatches any number of groups
/// in one dimension; the host at most 65,535, so a larger dispatch runs in
/// parts, each with the groups before it here. Asked for by compute programs
/// that are told the x number alone (the one-dimensional ones).
pub const USER_GROUP_BASE: u32 = 0x104;
/// `RootType::Other` code of a user-data dword the host sets: the pixels of
/// a 2 x 2 quad the draw enables (the title's quad sample mask), bit
/// `(x & 1) | (y & 1) << 1` for the pixel at window position (x, y). Asked
/// for by the quad mask variant of a pixel program
/// (`super::translate_quad_masked`) and by the pixel stage a pipeline
/// without one gets in its variant (`super::quad_mask_ps`).
/// (`sites::USER_RTAS` takes 0x105 to 0x108.)
pub const USER_QUAD_MASK: u32 = 0x109;
/// `RootType::Other` code of a user-data dword the host sets to 0. On NVIDIA,
/// every other user-data read of a graphics stage adds it to its row
/// (`lower.rs` `user_at`, `user_zero_wanted`), so the
/// row is one the driver cannot know when it compiles the program: NVIDIA
/// drivers (seen on generations 20 to 50, drivers 566 to 621) return stale
/// values for some reads of root constants at a row the code names, in pixel
/// programs of mesh-shader pipelines (objects drawn black or flashing). The
/// same rows read at an unknown row are always right.
pub const USER_ZERO: u32 = 0x10a;

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const DOUBLES: u64 = 1 << 2;
    /// ForceEarlyDepthStencil (no `SFI0` bit).
    pub const EARLY_DEPTH: u64 = 1 << 3;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    pub const WAVE_OPS: u64 = 1 << 19;
    pub const BARYCENTRICS: u64 = 1 << 22;
    pub const INT64: u64 = 1 << 20;
    pub const ATOMIC_TYPED64: u64 = 1 << 27;
    pub const ATOMIC_HEAP64: u64 = 1 << 32;
    /// Inline ray queries (`crate::emit::sites`).
    pub const RAYTRACING_TIER_1_1: u64 = 1 << 25;
    /// Rasterizer-ordered views (`Shader::ordered_views`).
    pub const ROVS: u64 = 1 << 18;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
}

pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a geometry shader declares: triangles in, triangle strips out on
/// stream 0, one instance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub max_vertices: u32,
}

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a retail game's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The end of the title's slots in the host's view heap, itself a null
/// slot (0: none). The host's own regions lie past it,
/// so an index a program computes into the heap (root type `ResourceHeap`)
/// is clamped to it; indices read from a table's list are not.
static TITLE_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`TITLE_LIMIT`].
pub fn set_view_title_limit(null_slot: u32) {
    TITLE_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`TITLE_LIMIT`].
pub fn view_title_limit() -> u32 {
    TITLE_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) struct Shader {
    pub m: Module,
    pub t: Types,
    pub pixel: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader's per-primitive outputs.
    pub prims: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// A geometry shader (the rectangle stage, `rect.rs`); `pixel` is false.
    pub geometry: Option<Geometry>,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// Root CBVs read, by root parameter index, with their handles.
    pub root_cbvs: Vec<(u8, V)>,
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    /// Root UAVs (raw buffers) read or written, likewise.
    pub root_uavs: Vec<(u8, V)>,
    /// Immediate sampler handles made in the entry block, by register and
    /// whether the sampler compares (`OPT_V3_HOIST_HANDLES`).
    sampler_handles: Vec<(u32, bool, V)>,
    /// Slots of host-written [`SLOT_TABLES`] words, which the host keeps
    /// within its view heap: the heap handle need not clamp them
    /// (`OPT_V3_ELIDE_PROVEN_CLAMPS`).
    listed_slots: Vec<V>,
    /// Byte offsets (or slots) a host-verified table word bounds
    /// (`OPT_V3_TRUST_HEAP_CBV_REACH`): every byte offset below a
    /// `CONSTANTS_REACH` word, or such a value plus a constant, needs no
    /// `UMin(off, 0x7fff_ffc0)` clamp.
    reach_bounded: Vec<V>,
    /// A table's row dwords already lowered in a block, by block and the
    /// address they begin at (`OPT_V3_COALESCE_T252_AND_OVERLAP`).
    table_rows: Vec<(usize, V, V)>,
    /// The slot addresses made from those rows, by block, address and slot.
    table_addrs: Vec<(usize, V, u32, V)>,
    pub flags: u64,
    /// Every UAV heap handle is rasterizer ordered (`by_hash::ORDERED_VIEWS`).
    pub ordered_views: bool,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    lds: Option<V>,
    main: V,
    pub entry: usize,
}

impl Shader {
    /// Whether a compute shader's thread group is declared as one row (see
    /// [`Shader::host_threads`]).
    pub fn flat_group(&self) -> bool {
        match (self.threads, self.wave_size, self.mesh) {
            (Some(t), Some(wave), None) => {
                wave != 0 && t[0] % wave != 0 && t.iter().product::<u32>() % wave == 0
            }
            _ => false,
        }
    }

    /// The thread group the DXIL declares: the console's, except that a
    /// compute shader requiring a wave size its group's width is not a
    /// multiple of (8x4 threads in waves of 32) declares the same threads
    /// in one row, and takes each thread's place in the console's group
    /// from its flat index.
    ///
    /// Such a shader takes a host wave to hold a wave-aligned run of the
    /// group's flat thread indices (`Lower::thread_id`). D3D12 drivers form
    /// waves that way. Vulkan promises full subgroups only to a compute
    /// shader whose group width is a multiple of the subgroup size, and
    /// vkd3d-proton asks for them only then (`state.c`: `cs_workgroup_size[0]
    /// % subgroup_size_alignment`); otherwise the lanes of a wave are the
    /// driver's choice, two threads can take the same place in the group,
    /// and the title's ray-tracing programs, which keep a stack per thread
    /// in shared memory, never finish (seen
    /// under Proton on an NVIDIA GPU: the submission stood on
    /// the card until the title's watchdog ended the run).
    pub fn host_threads(&self) -> Option<[u32; 3]> {
        let t = self.threads?;
        Some(if self.flat_group() { [t.iter().product(), 1, 1] } else { t })
    }

    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let main = m.function("main", main_ty, None, true);
        let entry = m.new_block();
        Shader {
            m,
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh: None,
            geometry: None,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            sampler_handles: Vec::new(),
            listed_slots: Vec::new(),
            reach_bounded: Vec::new(),
            table_rows: Vec::new(),
            table_addrs: Vec::new(),
            flags: 0,
            ordered_views: false,
            threads: None,
            wave_size: None,
            lds_dwords: 0,
            lds: None,
            main,
            entry,
        }
    }

    /// A compute shader written for waves of 64 lanes, rewritten for host waves of 32 whose
    /// threads each carry console lanes `n` and `n + 32` ([`super::bitcode`]'s lane pairs): it
    /// then requires waves of 32 and declares half the console's threads, in one row (a
    /// width that is a multiple of the wave size, so the host fills its waves). A group of
    /// several console waves gets one dword of group memory, from which its host waves take
    /// their console wave's number behind a group barrier of `mode` in the entry block.
    pub fn pair_lanes(&mut self, mode: u32) -> Result<(), &'static str> {
        let threads = self.threads.map(|t| t.iter().product::<u32>());
        let group = match (threads, self.wave_size, self.mesh) {
            (Some(g), Some(64), None) if g % 64 == 0 && self.lds_dwords == 0 && self.lds.is_none() => g,
            _ => return Err("lane pairs: not a compute program of whole 64-lane waves without group memory"),
        };
        let counter = if group > 64 {
            self.lds_dwords = 1;
            Some((self.lds(), 0, mode))
        } else {
            None
        };
        self.m.pair_lanes(counter)?;
        self.threads = Some([group / 2, 1, 1]);
        self.wave_size = Some(32);
        self.flags |= flags::WAVE_OPS;
        Ok(())
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        if let Some(g) = self.lds {
            return g;
        }
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        let g = self.m.global("lds", arr, 3);
        self.lds = Some(g);
        g
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        #[cfg(test)]
        record(|| name.to_owned());
        // A buffer offset or element index stays below 2 GiB of bytes.
        // Offsets the title computes from data wrap to near 2^32 (a record
        // before the first, `(x - 1) * stride`); the console reads zeros
        // there and so does a host that bounds the access, but NVIDIA's
        // card under vkd3d-proton adds such an offset to the buffer's
        // address without bounding it: an MMU fault on memory that is no
        // buffer's, a submission that never ends, and the title's watchdog
        // (its breadcrumbs named a different program every run; the base
        // project's pull requests 526 and 542 measured the same on an RTX
        // 5090). Clamped, the access is still past every host buffer, which
        // is bounded as before.
        let mut bounded_stack = [V::Const(0); 16];
        let bounded_heap: Vec<V>;
        let args = match opcode {
            // rawBufferLoad, rawBufferStore: bytes. bufferLoad, bufferStore:
            // elements of at most 16 bytes. atomicCompareExchange, atomicBinOp:
            // the first coordinate.
            139 | 140 | 68 | 69 | 79 | 78 => {
                let at = if opcode == 78 { 2 } else { 1 };
                let most = if matches!(opcode, 68 | 69) { 0x07ff_ffff } else { 0x7fff_ffc0 };
                let i32t = self.t.i32;
                // A constant offset at or below the bound is what the clamp
                // would give: it needs no `dx.op.binary` at all. (Most
                // accesses carry one — 0, 4, 16, 64, a field's own offset —
                // and each clamp was a call, a constant and an instruction
                // the card ran per access.)
                if args.len() > at
                    && self.m.type_of(args[at]) == i32t
                    && !self.m.const_i32(args[at]).is_some_and(|k| k <= most)
                    && !(most == 0x7fff_ffc0
                        && ((super::opt_v3_bit(super::OPT_V3_TRUST_HEAP_CBV_REACH)
                            && self.within_buffer_bound(args[at]))
                            || (super::opt_v3_bit(super::OPT_V3_CLAMP_AND_VEC_LOADS)
                                && self
                                    .max_u32_offset(args[at], 8)
                                    .is_some_and(|m| m <= u64::from(most)))))
                {
                    let last = self.m.i32(most);
                    let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[args[at], last]);
                    if args.len() <= bounded_stack.len() {
                        bounded_stack[..args.len()].copy_from_slice(args);
                        bounded_stack[at] = v;
                        &bounded_stack[..args.len()]
                    } else {
                        let mut all = args.to_vec();
                        all[at] = v;
                        bounded_heap = all;
                        &bounded_heap[..]
                    }
                } else {
                    args
                }
            }
            _ => args,
        };
        let f = if let Some(f) = self.m.existing_dx_op(name, ret, self.t.i32, args) {
            f
        } else {
            let mut params = Vec::with_capacity(1 + args.len());
            params.push(self.t.i32);
            params.extend(args.iter().map(|&a| self.m.type_of(a)));
            let fty = self.m.func_ty(ret, params);
            self.m.ptr(fty);
            self.m
                .function(&format!("dx.op.{name}"), fty, Some(attr), false)
        };
        let mut all = Vec::with_capacity(1 + args.len());
        all.push(self.m.i32(opcode));
        all.extend_from_slice(args);
        self.m.call(block, f, all)
    }

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let bind = [
            self.m.i32(0),
            self.m.i32(0),
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let (i, f) = (self.m.i32(0), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the root CBV of root parameter `slot`, made in the
    /// entry block.
    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 13, 65536);
        self.root_cbvs.push((slot, h));
        h
    }

    /// The handle of the root SRV (a raw buffer) of root parameter `slot`.
    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of the host ray-tracing structure `t<slot>` in [`ROOT_CBV_SPACE`]
    /// (`crate::emit::sites::SLOT_RTAS`), made in the entry block.
    pub fn rtas_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        // (shape 16: a ray-tracing structure)
        let h = self.annotate(block, h, 16, 0);
        self.flags |= flags::RAW_BUFFERS | flags::RAYTRACING_TIER_1_1;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of the root UAV (a raw buffer) of root parameter `slot`:
    /// `u<slot>` in [`ROOT_CBV_SPACE`].
    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, h));
        h
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set).
    ///
    /// `OPT_V3_HOIST_HANDLES`: made once, in the entry block, so every branch
    /// that samples through `s<n>` reuses the one handle (the translation
    /// used to make a `createHandleFromBinding` + `annotateHandle` pair per
    /// branch: 66 pairs in one dumped compute program, 17 in another). A
    /// handle is `ReadNone` and its binding is a constant, so the entry
    /// block's handle dominates and equals every branch's.
    pub fn sampler_handle(&mut self, block: usize, n: u32) -> V {
        let cmp = self.cmp_samplers >> n & 1 != 0;
        let hoist = super::opt_v3_bit(super::OPT_V3_HOIST_HANDLES);
        if hoist && let Some(&(_, _, h)) = self.sampler_handles.iter().find(|r| r.0 == n && r.1 == cmp) {
            return h;
        }
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let block = if hoist { self.entry } else { block };
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if cmp { 0x8000 } else { 0 };
        let h = self.annotate(block, h, 14 | cmp, 0);
        if hoist {
            self.sampler_handles.push((n, cmp != 0, h));
        }
        h
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        #[cfg(test)]
        record(|| format!("handle {props0:#x} {props1:#x}"));
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
        )
    }

    /// Records `v` as the slot a host-written [`SLOT_TABLES`] word names
    /// (the word itself, or the choice of the heap's view and the word's
    /// masked slot): [`Self::heap_handle`] leaves it unclamped under
    /// `OPT_V3_ELIDE_PROVEN_CLAMPS`, which the host's own slots make exact
    /// (`larp-gpu`'s `descriptor/host.rs`: every slot it hands out is at or
    /// below the heap's null slot, the limit the clamp would apply).
    pub fn note_listed_slot(&mut self, v: V) {
        self.listed_slots.push(v);
    }

    /// Records `v` as a byte offset a table's word bounds: the host encodes
    /// such a word's bytes as an offset below [`CONSTANTS_REACH`]
    /// (`larp-gpu`'s `descriptor/host.rs`, whose `heap_view_units` asserts
    /// it). [`Self::op`] then leaves the `UMin(off, 0x7fff_ffc0)` clamp off
    /// `v` and off `v + k` for a constant `k` within the `0xffc0` bytes the
    /// reach leaves below that bound (`OPT_V3_TRUST_HEAP_CBV_REACH`).
    pub fn note_reach_bounded(&mut self, v: V) {
        self.reach_bounded.push(v);
    }

    /// Whether `v` is a byte offset proved below the buffer offset clamp
    /// `0x7fff_ffc0`: a [`Self::note_reach_bounded`] base (`< CONSTANTS_REACH`)
    /// plus a total of at most `0x7fff_ffc0 - CONSTANTS_REACH = 0xffc0` bytes
    /// of constant offsets added to it.
    fn within_buffer_bound(&self, v: V) -> bool {
        const SLACK: u64 = 0x7fff_ffc0 - CONSTANTS_REACH;
        fn added(shader: &Shader, v: V, depth: u32) -> Option<u64> {
            if shader.reach_bounded.contains(&v) {
                return Some(0);
            }
            if depth == 0 {
                return None;
            }
            let (op, a, b) = shader.m.bin_op(v)?;
            if !matches!(op, super::bitcode::Bin::Add) || shader.m.type_of(v) != shader.t.i32 {
                return None;
            }
            // (One side a constant: what it adds to the same bounded base.)
            let (constant, base) = match (shader.m.const_i32(a), shader.m.const_i32(b)) {
                (Some(k), None) => (u64::from(k), b),
                (None, Some(k)) => (u64::from(k), a),
                _ => return None,
            };
            added(shader, base, depth - 1)?.checked_add(constant)
        }
        added(self, v, 4).is_some_and(|bytes| bytes <= SLACK)
    }

    /// Mathematically proven unsigned 32-bit upper bound for byte offset `v`
    /// (`OPT_V3_CLAMP_AND_VEC_LOADS`, `0x80`). Every arithmetic step verifies
    /// zero 32-bit unsigned wrap (rejecting any intermediate `> 0x7fff_ffc0`).
    fn max_u32_offset(&self, v: V, depth: u32) -> Option<u64> {
        use super::bitcode::{Bin, Op};
        const BOUND: u64 = 0x7fff_ffc0;
        if self.m.type_of(v) != self.t.i32 {
            return None;
        }
        if let Some(k) = self.m.const_i32(v) {
            let k = u64::from(k);
            return (k <= BOUND).then_some(k);
        }
        if self.reach_bounded.contains(&v) {
            return Some(CONSTANTS_REACH);
        }
        if depth == 0 {
            return None;
        }
        if let Some((a, b)) = self.m.dx_umin_args(v) {
            let ma = self.max_u32_offset(a, depth - 1);
            let mb = self.max_u32_offset(b, depth - 1);
            return match (ma, mb) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            };
        }
        match *self.m.inst_op(v)? {
            Op::Bin(Bin::Add, a, b) | Op::Bin(Bin::Or, a, b) => {
                // Both `a + b` and `a | b` are bounded above by `ma + mb` with
                // zero 32-bit unsigned wrap whenever `ma + mb <= BOUND`.
                let ma = self.max_u32_offset(a, depth - 1)?;
                let mb = self.max_u32_offset(b, depth - 1)?;
                let sum = ma.checked_add(mb)?;
                (sum <= BOUND).then_some(sum)
            }
            Op::Bin(Bin::And, a, b) => {
                let ma = self.m.const_i32(a).map(u64::from).or_else(|| self.max_u32_offset(a, depth - 1));
                let mb = self.m.const_i32(b).map(u64::from).or_else(|| self.max_u32_offset(b, depth - 1));
                let upper = match (ma, mb) {
                    (Some(x), Some(y)) => x.min(y),
                    (Some(x), None) | (None, Some(x)) => x,
                    (None, None) => return None,
                };
                (upper <= BOUND).then_some(upper)
            }
            Op::Bin(Bin::LShr, a, b) => {
                let s = self.m.const_i32(b)?;
                if s >= 32 {
                    return None;
                }
                let ma = self.max_u32_offset(a, depth - 1).unwrap_or(u64::from(u32::MAX));
                let shifted = ma >> s;
                (shifted <= BOUND).then_some(shifted)
            }
            Op::Bin(Bin::Shl, a, b) => {
                let s = self.m.const_i32(b)?;
                if s >= 32 {
                    return None;
                }
                let ma = self.max_u32_offset(a, depth - 1)?;
                let shifted = ma.checked_shl(s)?;
                (shifted <= BOUND).then_some(shifted)
            }
            Op::Select(_, t, f) => {
                let mt = self.max_u32_offset(t, depth - 1)?;
                let mf = self.max_u32_offset(f, depth - 1)?;
                let upper = mt.max(mf);
                (upper <= BOUND).then_some(upper)
            }
            _ => None,
        }
    }

    /// The dwords of a table's list from the slot whose byte address begins
    /// at `addr` of the address `base`, lowered in `block`: the byte address
    /// of slot zero of that run, made once per block and base
    /// (`OPT_V3_COALESCE_T252_AND_OVERLAP`), so the loads of consecutive
    /// slots share it and read as one vector load.
    ///
    /// `addr` is `base` plus a whole number of 32-byte slots: the address is
    /// taken down to its slot first and the slot's dwords added after, which
    /// is the same dword for every offset within the run as long as the sum
    /// cannot wrap 32 bits. The bound keeps it from wrapping: a table base
    /// past it is no table's (the host's lists are a few megabytes, and the
    /// read is out of bounds either way, its dwords zero).
    pub fn table_row(&mut self, block: usize, base: V, slots: u32) -> V {
        use super::bitcode::Bin;
        const ROW_REACH: u32 = 0x7FF0_0000;
        if let Some(&(_, _, _, addr)) = self
            .table_addrs
            .iter()
            .find(|r| r.0 == block && r.1 == base && r.2 == slots)
        {
            return addr;
        }
        let row = match self.table_rows.iter().find(|r| r.0 == block && r.1 == base) {
            Some(&(_, _, row)) => row,
            None => {
                let reach = self.m.i32(ROW_REACH);
                let i32t = self.t.i32;
                let at = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[base, reach]);
                let five = self.m.i32(5);
                let two = self.m.i32(2);
                let index = self.m.bin(block, Bin::LShr, at, five);
                let row = self.m.bin(block, Bin::Shl, index, two);
                self.table_rows.push((block, base, row));
                row
            }
        };
        let addr = if slots == 0 {
            row
        } else {
            let k = self.m.i32(slots * 4);
            self.m.bin(block, Bin::Add, row, k)
        };
        self.table_addrs.push((block, base, slots, addr));
        addr
    }

    /// The handle of a view or sampler read from the view heap, annotated
    /// with `props`; `nonuniform` when the index may differ between lanes
    /// (`NonUniformResourceIndex`).
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        // a view index past the host heap (`set_view_heap_limit`) reads its null slot instead
        let limit = VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed);
        // (A slot the host wrote into a table's list ([`SLOT_TABLES`]) is
        // already within the heap: the heap's null slot is past every slot
        // the host hands out, the lists' included, so the clamp the host's
        // limit asks for can never change it
        // (`OPT_V3_ELIDE_PROVEN_CLAMPS`).)
        let proven = !sampler
            && limit != 0
            && super::opt_v3_bit(super::OPT_V3_ELIDE_PROVEN_CLAMPS)
            && self.listed_slots.contains(&index);
        // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
        let index = if !sampler && limit != 0 && !proven {
            let null = self.m.i32(limit);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, null]);
            v
        } else if sampler {
            // A sampler heap has at most 2,048 samplers on any host: an
            // index past that (a number read from memory the host has not
            // got yet) stays inside the largest heap there is.
            // shortcut: not the bound heap's own count, which a title
            // heap smaller than 2,048 would need.
            let last = self.m.i32(2047);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
            v
        } else {
            index
        };
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        #[cfg(test)]
        HEAP_HANDLES.with(|h| h.borrow_mut().push((sampler, nonuniform)));
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        // a UAV (bit 12) of a program of ordered views: rasterizer ordered (bit 13)
        let props0 = if self.ordered_views && props.0 & 0x1000 != 0 {
            self.flags |= flags::ROVS;
            props.0 | 0x2000
        } else {
            props.0
        };
        self.annotate(block, h, props0, props.1)
    }

    /// Stores, in `block`, the loop report's entry of the loop at console
    /// offset `offset` of program `hash` ([`loop_report_entry`]) through the
    /// view at [`loop_report_slot`]. Every lane that gets here stores the
    /// same dwords.
    pub fn report_loop(&mut self, block: usize, hash: u64, offset: u32) {
        let (entry, d) = loop_report_entry(hash, offset);
        let slot = self.m.i32(loop_report_slot());
        let (s, n) = (self.m.bool(false), self.m.bool(false));
        let h = self.op(block, "createHandleFromHeap", Attr::ReadNone, self.t.handle, 218, &[slot, s, n]);
        // (a raw buffer, writable)
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RESOURCE_HEAP | flags::RAW_BUFFERS;
        let at = self.m.i32(entry * 16);
        let undef = self.m.undef(self.t.i32);
        let [d0, d1, d2, d3] = d.map(|x| self.m.i32(x));
        let (all, align) = (self.m.i8(15), self.m.i32(4));
        let void = self.t.void;
        self.op(block, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[h, at, undef, d0, d1, d2, d3, all, align]);
    }

    /// Kills the pixel in `block` when its bit of `mask` (a [`USER_QUAD_MASK`]
    /// dword) is clear: bit `(x & 1) | (y & 1) << 1` of its window position,
    /// read from input element `position` (`SV_Position`, the pixel's
    /// centre). A killed pixel goes on as a helper of its quad: it writes no
    /// target, no depth or stencil and stores nothing.
    pub fn kill_by_quad_mask(&mut self, block: usize, position: usize, mask: V) {
        use super::bitcode::{Bin, Cast, pred};
        self.inputs[position].usage |= 0b11;
        let one = self.m.i32(1);
        let parity = |s: &mut Self, col: u8| {
            let args = [s.m.i32(position as u32), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
            let f = s.op(block, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
            let i = s.m.cast(block, Cast::FpToUi, f, s.t.i32);
            s.m.bin(block, Bin::And, i, one)
        };
        let x = parity(self, 0);
        let y = parity(self, 1);
        let y = self.m.bin(block, Bin::Shl, y, one);
        let bit = self.m.bin(block, Bin::Or, x, y);
        let shifted = self.m.bin(block, Bin::LShr, mask, bit);
        let keep = self.m.bin(block, Bin::And, shifted, one);
        let zero = self.m.i32(0);
        let kill = self.m.cmp(block, pred::EQ, keep, zero);
        self.op(block, "discard", Attr::NoUnwind, self.t.void, 82, &[kill]);
    }

    /// The finished container.
    pub fn finish(mut self) -> Vec<u8> {
        let ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        // The clean-up, before anything is declared about the code: a
        // feature whose last use it removed must not be declared (the
        // validator compares the flags with what the code uses).
        let passes = super::shader_opt() & super::bitcode::opt::MODULE;
        if passes != 0 {
            self.m.optimise(passes);
            let used = self.m.usage();
            for (flag, used) in [
                (flags::WAVE_OPS, used.wave_ops),
                (flags::INT64, used.int64),
                (flags::TYPED_UAV_LOADS, used.typed_uav_loads),
                (flags::RESOURCE_HEAP, used.heap_views),
                (flags::SAMPLER_HEAP, used.heap_samplers),
                (flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64, used.atomic64),
            ] {
                if !used {
                    self.flags &= !flag;
                }
            }
        }
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || !self.root_cbvs.is_empty()
            || !self.root_srvs.is_empty()
            || !self.root_uavs.is_empty()
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, 0)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: 0,
                    dxil_kind: 13,
                });
            }
            let blob = self.m.array(16384, self.t.i32);
            let ty = self.m.named_struct("RootCbv", vec![blob]);
            let p = self.m.ptr(ty);
            let u = self.m.undef(p);
            for (slot, _) in self.root_cbvs.clone() {
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, ROOT_CBV_SPACE)),
                    Some(i32c(&mut self, u32::from(slot))),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, 65536)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: ROOT_CBV_SPACE,
                    register: u32::from(slot),
                    dxil_kind: 13,
                });
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            let mut srvs = None;
            if !self.root_srvs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_srvs.clone().into_iter().enumerate() {
                    // A host ray-tracing structure (`crate::emit::sites`): shape 16, its element
                    // type (tag 0) i32 (4), as the HLSL compiler declares one.
                    let rtas = super::sites::is_rtas_slot(slot);
                    let (u, shape, extra) = if rtas {
                        let ty = self.m.named_struct("struct.RaytracingAccelerationStructure", vec![self.t.i32]);
                        let p = self.m.ptr(ty);
                        let extra = vec![Some(i32c(&mut self, 0)), Some(i32c(&mut self, 4))];
                        (self.m.undef(p), 16, Some(self.m.md_node(extra)))
                    } else {
                        (u, 11, None)
                    };
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, shape)),
                        Some(i32c(&mut self, 0)),
                        extra,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: shape,
                    });
                }
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !self.root_uavs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_uavs.clone().into_iter().enumerate() {
                    // Id, variable, name, space, lower bound, range size,
                    // shape (11: raw buffer), globally coherent, counter,
                    // rasterizer ordered, no extra properties.
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(no),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 7,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, n)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them as the module does: CBVs, samplers, SRVs, UAVs.
            bindings.sort_by_key(|b| match b.kind {
                2 => 0,
                1 => 1,
                7 => 3,
                _ => 2,
            });
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        if graphics {
            // shortcut: every output is declared to depend on every input; the
            // exact sets need a dependence pass. Drivers read this state.
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count.
            if self.mesh.is_some() {
                view.push(scalars(&self.prims));
            }
            for _ in 0..ni {
                for k in 0..no.div_ceil(32) {
                    let bits = (no - 32 * k).min(32);
                    view.push(if bits == 32 {
                        u32::MAX
                    } else {
                        (1 << bits) - 1
                    });
                }
            }
            // A geometry shader lists four streams: the other three have
            // no outputs.
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(self.prims.clone());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
        if self.pixel && self.outputs.iter().any(|o| o.kind == 20) {
            self.flags |= flags::STENCIL_REF;
        }
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            props.push(self.m.md_value(f));
        }
        if let Some(g) = self.geometry {
            // Input primitive (3: triangles), maximum vertices, stream
            // mask, output topology (5: triangle strips), instances.
            props.push(i32c(&mut self, 1));
            let state = [3, g.max_vertices, 1, 5, 1].map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(threads) = self.host_threads() {
            let t = threads.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        if let Some(n) = self.wave_size {
            props.push(i32c(&mut self, 11));
            let n = Some(i32c(&mut self, n));
            props.push(self.m.md_node(vec![n]));
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("larp");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        let version = self.m.md_node(vec![Some(one), Some(six)]);
        self.m.named_md("dx.version", vec![version]);
        self.m.named_md("dx.valver", vec![version]);
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(six)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);

        // dxil-spirv's structurizer (vkd3d-proton v3.1-83 and later) takes
        // the module as the lowering made it, once every loop has one latch.
        self.m.single_latches();
        let bitcode = self.m.write();
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend((kind << 16 | 0x66).to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend(0x106u32.to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let mut features = 0u64;
        if self.flags & flags::DOUBLES != 0 {
            features |= 0x1;
        }
        if self.flags & flags::STENCIL_REF != 0 {
            features |= 0x200;
        }
        if self.flags & flags::TYPED_UAV_LOADS != 0 {
            features |= 0x800;
        }
        if self.flags & flags::ROVS != 0 {
            features |= 0x1000;
        }
        if self.flags & flags::WAVE_OPS != 0 {
            features |= 0x4000;
        }
        if self.flags & flags::INT64 != 0 {
            features |= 0x8000;
        }
        if self.flags & flags::BARYCENTRICS != 0 {
            features |= 0x2_0000;
        }
        if self.flags & flags::RESOURCE_HEAP != 0 {
            features |= 0x200_0000;
        }
        if self.flags & flags::SAMPLER_HEAP != 0 {
            features |= 0x400_0000;
        }
        if self.flags & flags::ATOMIC_TYPED64 != 0 {
            features |= 0x40_0000;
        }
        if self.flags & flags::ATOMIC_HEAP64 != 0 {
            features |= 0x1000_0000;
        }
        if self.flags & flags::RAYTRACING_TIER_1_1 != 0 {
            features |= 0x10_0000;
        }
        let sfi0 = features.to_le_bytes();
        let isg1 = container::signature(&self.inputs, true);
        let osg1 = container::signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: self.mesh.map(|m| (m, self.lds_dwords * 4)),
            geometry: self.geometry.map(|g| g.max_vertices),
            bindings: &bindings,
            threads: self.host_threads().unwrap_or_default(),
            wave_size: self.wave_size,
        });
        let hash = [0u8; 20];
        let psg1 = container::signature(&self.prims, false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        container::build(&parts)
    }

    /// The user-data buffer's annotation carries its size, known only now.
    fn fix_user_data_size(&mut self, size: u32) {
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        let new = self.m.aggregate(self.t.props, &new);
        self.m.replace_const(old, new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Bin, Term};

    fn slow_op(
        s: &mut Shader,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let mut params = vec![s.t.i32];
        params.extend(args.iter().map(|&a| s.m.type_of(a)));
        let fty = s.m.func_ty(ret, params);
        s.m.ptr(fty);
        let f = s.m.function(&format!("dx.op.{name}"), fty, Some(attr), false);
        let mut all = vec![s.m.i32(opcode)];
        all.extend(args);
        s.m.call(block, f, all)
    }

    /// The clamp [`Shader::op`] puts on a buffer offset, as the unoptimised
    /// path made it: a constant at or below the bound is already what the
    /// clamp gives, so it is the offset itself.
    fn slow_clamp(s: &mut Shader, block: usize, off: V) -> V {
        const MOST: u32 = 0x7fff_ffc0;
        if s.m.const_i32(off).is_some_and(|k| k <= MOST) {
            return off;
        }
        let i32t = s.t.i32;
        let last = s.m.i32(MOST);
        slow_op(s, block, "binary.i32", Attr::ReadNone, i32t, 40, &[off, last])
    }

    fn build_shader(use_fast: bool) -> Vec<u8> {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(1);
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let undef = s.m.undef(s.t.i32);
        let four = s.m.i32(4);
        let mask = s.m.i8(15);
        let i32t = s.t.i32;
        let res_ret = s.t.res_ret;
        let voidt = s.t.void;
        let mut acc = zero;
        for step in 0..16u32 {
            let off = s.m.i32(step * 4);
            let loaded = if use_fast {
                s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_ret, 139, &[h_srv, off, undef, mask, four])
            } else {
                let clamped = slow_clamp(&mut s, b, off);
                slow_op(&mut s, b, "rawBufferLoad.i32", Attr::ReadOnly, res_ret, 139, &[h_srv, clamped, undef, mask, four])
            };
            let v0 = s.m.extract(b, loaded, 0);
            let sum = if use_fast {
                s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[v0, acc])
            } else {
                slow_op(&mut s, b, "binary.i32", Attr::ReadNone, i32t, 40, &[v0, acc])
            };
            acc = s.m.bin(b, Bin::Add, sum, one);
        }
        // (A constant offset below the bound takes no clamp; one that may be
        // past it — `acc`, here — does: both paths make the same of both.)
        let store_off = s.m.i32(64);
        for off in [store_off, acc] {
            if use_fast {
                s.op(b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, off, undef, acc, acc, acc, acc, mask, four]);
            } else {
                let clamped = slow_clamp(&mut s, b, off);
                slow_op(&mut s, b, "rawBufferStore.i32", Attr::NoUnwind, voidt, 140, &[h_uav, clamped, undef, acc, acc, acc, acc, mask, four]);
            }
        }
        s.m.terminate(b, Term::Ret);
        s.finish()
    }

    #[test]
    fn shader_op_fast_path_matches_slow_path_bit_exact() {
        assert_eq!(build_shader(true), build_shader(false));
    }

    fn set_opt_v3(on: Option<bool>) -> Option<bool> {
        crate::emit::TEST_OPT_V3.replace(on)
    }

    /// `OPT_V3_HOIST_HANDLES`: an immediate sampler's handle is made once, in
    /// the entry block, and every branch that samples through it reuses it;
    /// without the pass each use makes its own pair.
    #[test]
    fn hoisting_makes_one_sampler_handle_for_every_branch() {
        let build = || {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            s.samplers = 2;
            let entry = s.entry;
            let other = s.m.new_block();
            let first = s.sampler_handle(entry, 0);
            let again = s.sampler_handle(other, 0);
            let second = s.sampler_handle(other, 1);
            let last = s.sampler_handle(other, 0);
            s.m.terminate(entry, Term::Br(other));
            s.m.terminate(other, Term::Ret);
            (entry, first, again, second, last)
        };
        let sampler_annotations = |ops: &[String]| {
            ops.iter().filter(|o| o.starts_with("handle 0xe ")).count()
        };

        let prev = set_opt_v3(Some(false));
        let (plain, ops) = crate::emit::shader::recording(build);
        assert_eq!(sampler_annotations(&ops), 4, "one pair per use without the pass");
        assert_ne!(plain.1, plain.2, "each use made its own handle");
        set_opt_v3(prev);

        let prev = set_opt_v3(Some(true));
        let (hoisted, ops) = crate::emit::shader::recording(build);
        assert_eq!(sampler_annotations(&ops), 2, "one pair per distinct sampler with it");
        assert_eq!(hoisted.1, hoisted.2, "the branch reuses the entry block's handle");
        assert_eq!(hoisted.1, hoisted.4, "and so does a later use of the same sampler");
        assert_ne!(hoisted.1, hoisted.3, "another sampler has a handle of its own");
        set_opt_v3(prev);
    }

    /// `OPT_V3_COALESCE_T252_AND_OVERLAP`'s table rows: the dwords of
    /// consecutive slots come from one slot-zero address (so the clean-up's
    /// vector pass can read four at once), and the address is taken down to
    /// its slot once per block and table base.
    #[test]
    fn a_table_row_takes_the_slot_once_and_adds_the_slot_index() {
        let prev = set_opt_v3(Some(true));
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let base = s.m.i32(0x1234);
        let ((first, second, again), ops) = crate::emit::shader::recording(|| {
            let first = s.table_row(b, base, 0);
            let second = s.table_row(b, base, 3);
            let again = s.table_row(b, base, 0);
            (first, second, again)
        });
        assert_eq!(
            ops.iter().filter(|o| *o == "binary.i32").count(),
            1,
            "one clamp of the table's base for every row of it, got {ops:?}"
        );
        assert_ne!(first, second, "the slot index is part of the address");
        assert_eq!(first, again, "the same slot is the same address");
        set_opt_v3(prev);
    }

    /// `OPT_V3_TRUST_HEAP_CBV_REACH`: a byte offset the host bounds below
    /// `CONSTANTS_REACH` takes no `UMin(off, 0x7fff_ffc0)`, and neither does
    /// it plus a constant inside the `0xffc0` bytes the reach leaves below
    /// that bound - while a larger constant offset, and a run without the
    /// bit, keep their clamp.
    #[test]
    fn a_host_bounded_byte_offset_needs_no_clamp() {
        let clamps = |on: bool, mark: bool, added: u32| {
            let prev = set_opt_v3(Some(on));
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h = s.root_srv_handle(0);
            let lane = s.op(b, "waveGetLaneIndex", Attr::ReadOnly, s.t.i32, 111, &[]);
            if mark {
                s.note_reach_bounded(lane);
            }
            let (k, undef, mask, four) = (s.m.i32(added), s.m.undef(s.t.i32), s.m.i8(15), s.m.i32(4));
            let off = s.m.bin(b, Bin::Add, lane, k);
            let (_, ops) = crate::emit::shader::recording(|| {
                s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h, off, undef, mask, four]);
            });
            s.m.terminate(b, Term::Ret);
            set_opt_v3(prev);
            ops.iter().filter(|o| *o == "binary.i32").count()
        };
        assert_eq!(clamps(true, true, 0), 0, "a bounded base needs no clamp");
        assert_eq!(clamps(true, true, 0xffc0), 0, "nor does it plus the whole margin");
        assert_eq!(clamps(true, true, 0xffc4), 1, "one byte past the margin keeps it");
        assert_eq!(clamps(true, false, 0), 1, "an unbounded base keeps it");
        assert_eq!(clamps(false, true, 0), 1, "the bit off keeps it");
    }
}

#[cfg(test)]
thread_local! {
    /// While set ([`recording`]): the `dx.op` calls a translation on this
    /// thread emits, by name, and its handles' properties, in order.
    static RECORDED: std::cell::RefCell<Option<Vec<String>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn record(what: impl FnOnce() -> String) {
    RECORDED.with(|r| {
        if let Some(all) = r.borrow_mut().as_mut() {
            all.push(what());
        }
    });
}

/// Runs `f`, and gives what it emitted ([`RECORDED`]) with its result.
#[cfg(test)]
pub(crate) fn recording<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
    RECORDED.with(|r| *r.borrow_mut() = Some(Vec::new()));
    let out = f();
    let all = RECORDED.with(|r| r.borrow_mut().take()).unwrap_or_default();
    (out, all)
}
