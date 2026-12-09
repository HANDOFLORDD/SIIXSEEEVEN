//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned copies), placed in heaps shared by many.
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! A copy is placed at the next free offset of the heap made last, and a
//! range is never placed twice: a heap is zeroed when it is made, so a copy
//! starts with zeroed bytes, as a committed buffer did. When a copy does not
//! fit, a new heap is made and the last one is let go here: each placed copy
//! holds its heap (`crate::poolheap::hold`), so a heap goes with the last
//! copy in it, after the card is done with that copy. A copy larger than
//! [`LARGEST`] is committed as before, and so is one whose heap or placement
//! the host refuses.
//!
//! **What heaps keep.** A copy that lives on keeps its whole heap, with the
//! ranges of copies gone before it. So the bytes of the copies alive
//! (`Counts::live`) and of the heaps they keep (`Counts::kept`) are
//! counted, and a heap is made only while the heaps kept, with it, stay
//! within twice the copies alive and [`SLACK`] ([`may_grow`]). Past that a
//! copy is committed on its own until copies are let go. So the heaps
//! kept never pass twice the most bytes of copies alive at once, the slack
//! and the heap being filled; a committed buffer each kept the bytes alive.
//!
//! **Tight alignment.** A copy smaller than 64 KiB used to take a whole
//! 64 KiB range of its heap. Where the Agility SDK's placed-buffer tight
//! alignment is there (`D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT`, tier 1; not
//! on RenderDoc, older drivers or Wine/vkd3d), the copy is placed on 256
//! bytes at the driver's own allocation size instead
//! (`D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`, `GetResourceAllocationInfo`,
//! `LARP_OPT_TIGHT_ALIGNMENT=0` to turn it off): ~50-150 MiB of an 8 GiB
//! card's L1 VRAM for the thousands of small copies a world load makes.
//! Where the query says a tight placement would take a whole 64 KiB page
//! anyway, the standard placement is kept unchanged.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAGS,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12Heap,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
/// The largest copy placed: one heap holds 16 of them at least.
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;

/// `D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT` (`d3d12.h`).
const FEATURE_TIGHT_ALIGNMENT: D3D12_FEATURE = D3D12_FEATURE(54);
/// `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT` (`d3d12.h`, also in
/// `D3D12MemAlloc.cpp:250`). Not in `windows` 0.62.2 yet.
pub(crate) const FLAG_USE_TIGHT_ALIGNMENT: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAGS(0x400);
/// `D3D12_TIGHT_ALIGNMENT_TIER_1` (`d3d12.h`).
const TIGHT_ALIGNMENT_TIER_1: u32 = 1;
/// Minimum alignment floor (`D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT`
/// = `D3D12_TIGHT_ALIGNMENT_MAX_PLACED_BUFFER_ALIGNMENT`).
pub(crate) const TIGHT_ALIGN_FLOOR: u64 = 256;

/// `D3D12_FEATURE_DATA_D3D12_TIGHT_ALIGNMENT` (`d3d12.h`).
#[repr(C)]
struct FeatureDataTightAlignment {
    support_tier: u32,
}

/// Copies placed on [`TIGHT_ALIGN_FLOOR`] bytes instead of 64 KiB: alive,
/// their bytes, the bytes they saved against the 64 KiB rounding, and the
/// total made.
static TIGHT_LIVE_COUNT: AtomicU64 = AtomicU64::new(0);
static TIGHT_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static TIGHT_SAVED_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static TIGHT_TOTAL_ALLOCS: AtomicU64 = AtomicU64::new(0);

/// The copies placed tight and alive, their bytes, the bytes they saved
/// against a 64 KiB placement, the total ever placed, and the heap bytes
/// kept (`Counts::kept`); `(live_count, live_bytes, saved_live_bytes,
/// total_allocs, slabs_kept_bytes)`.
pub(crate) fn tight_stats() -> (u64, u64, u64, u64, u64) {
    (
        TIGHT_LIVE_COUNT.load(Relaxed),
        TIGHT_LIVE_BYTES.load(Relaxed),
        TIGHT_SAVED_LIVE_BYTES.load(Relaxed),
        TIGHT_TOTAL_ALLOCS.load(Relaxed),
        COUNTS.kept.load(Relaxed),
    )
}

/// Whether the device takes placed-buffer tight alignment
/// (`D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT`, tier 1), asked once.
///
/// RenderDoc, older drivers and Wine/vkd3d answer nothing usable, and every
/// placement stays on 64 KiB there.
pub(crate) fn tight_alignment_supported(device: &ID3D12Device) -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        if !crate::perf_flags::opt_tight_alignment() {
            tracing::info!(supported = false, reason = "disabled by LARP_OPT_TIGHT_ALIGNMENT",
                "ownedslab: D3D12 tight placed buffer alignment (LARP_OPT_TIGHT_ALIGNMENT)");
            return false;
        }
        let mut data = FeatureDataTightAlignment { support_tier: 0 };
        // SAFETY: writes `data`, of the size given.
        let res = unsafe {
            device.CheckFeatureSupport(
                FEATURE_TIGHT_ALIGNMENT,
                (&raw mut data).cast(),
                size_of::<FeatureDataTightAlignment>() as u32,
            )
        };
        let supported = res.is_ok() && data.support_tier >= TIGHT_ALIGNMENT_TIER_1;
        tracing::info!(
            supported,
            tier = data.support_tier,
            asked = ?res.as_ref().err(),
            "ownedslab: D3D12 tight placed buffer alignment (LARP_OPT_TIGHT_ALIGNMENT)"
        );
        supported
    })
}

/// The width, allocation bytes and alignment of a tight placement of a copy
/// of `len` bytes: the driver's own size for the buffer, `None` where the
/// query is not usable or the placement would take a whole 64 KiB page.
fn tight_alloc(device: &ID3D12Device, len: u64) -> Option<(u64, u64, u64)> {
    let width = len.max(1).next_multiple_of(TIGHT_ALIGN_FLOOR);
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: TIGHT_ALIGN_FLOOR,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | FLAG_USE_TIGHT_ALIGNMENT,
        ..Default::default()
    };
    // SAFETY: a live device and a well-formed buffer description.
    let info = unsafe { device.GetResourceAllocationInfo(0, &[desc]) };
    if info.Alignment == 0
        || !info.Alignment.is_power_of_two()
        || info.SizeInBytes == u64::MAX
        || info.SizeInBytes == 0
    {
        return None;
    }
    let align = info.Alignment.max(TIGHT_ALIGN_FLOOR);
    let bytes = info.SizeInBytes.max(width).next_multiple_of(align);
    (bytes < ALIGN).then_some((width, bytes, align))
}

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// A heap's share of `Counts::kept`, given back when the last copy in it
/// and the heap's turn as the one placed in are over.
struct Book {
    counts: &'static Counts,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(HEAP, Relaxed);
    }
}

/// Returns a freed `(heap_id, offset, bytes)` range back into its slab state.
trait FreeSink: Send + Sync {
    fn release(&self, heap_id: usize, offset: u64, bytes: u64);
}

#[derive(Clone)]
enum SinkRef {
    Static(&'static dyn FreeSink),
    #[cfg(test)]
    Shared(Arc<dyn FreeSink>),
}

impl SinkRef {
    fn release(&self, heap_id: usize, offset: u64, bytes: u64) {
        match self {
            SinkRef::Static(s) => s.release(heap_id, offset, bytes),
            #[cfg(test)]
            SinkRef::Shared(s) => s.release(heap_id, offset, bytes),
        }
    }
}

/// A copy's place: kept with the copy (or its resource private data), it counts
/// the copy's bytes as alive and returns its `[offset, offset + bytes)` range
/// to the heap's free list when released.
pub(crate) struct Placed {
    counts: &'static Counts,
    sink: SinkRef,
    heap_id: usize,
    offset: u64,
    /// The heap range reserved: the copy's 64 KiB rounding, or the driver's
    /// own allocation size of a tight placement.
    bytes: u64,
    /// A tight placement (`TIGHT_LIVE_*` count it), and what it saved
    /// against the copy's 64 KiB rounding.
    tight: bool,
    saved: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.counts.live.fetch_sub(self.bytes, Relaxed);
        if self.tight {
            TIGHT_LIVE_COUNT.fetch_sub(1, Relaxed);
            TIGHT_LIVE_BYTES.fetch_sub(self.bytes, Relaxed);
            TIGHT_SAVED_LIVE_BYTES.fetch_sub(self.saved, Relaxed);
        }
        self.sink.release(self.heap_id, self.offset, self.bytes);
    }
}

impl Placed {
    /// Reserves `[offset, offset + bytes)` of heap `heap_id` for `counts`,
    /// counting a tight placement's bytes and savings (see [`tight_stats`]).
    fn new(
        counts: &'static Counts,
        sink: SinkRef,
        heap_id: usize,
        offset: u64,
        bytes: u64,
        tight_saved: Option<u64>,
    ) -> Placed {
        if let Some(saved) = tight_saved {
            TIGHT_LIVE_COUNT.fetch_add(1, Relaxed);
            TIGHT_LIVE_BYTES.fetch_add(bytes, Relaxed);
            TIGHT_SAVED_LIVE_BYTES.fetch_add(saved, Relaxed);
            TIGHT_TOTAL_ALLOCS.fetch_add(1, Relaxed);
        }
        Placed { counts, sink, heap_id, offset, bytes, tight: tight_saved.is_some(), saved: tight_saved.unwrap_or(0) }
    }
}

/// Where in a heap whose next free offset is `next` a buffer of `size`
/// bytes goes on `align` (the offset, and the next free one after it);
/// `None` if it does not fit.
#[cfg_attr(not(test), allow(dead_code))]
fn fit_aligned(next: u64, size: u64, align: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(align)?;
    let end = at.checked_add(size.checked_next_multiple_of(align)?)?;
    (end <= HEAP).then_some((at, end))
}

/// [`fit_aligned`] on a 64 KiB placement.
#[cfg_attr(not(test), allow(dead_code))]
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    fit_aligned(next, size, ALIGN)
}

/// Where a free range `[free_at, free_at + free_len)` of `len` bytes takes a
/// buffer of `bytes` on `align`: its offset, `None` where it does not fit.
fn free_fit(free_at: u64, free_len: u64, bytes: u64, align: u64) -> Option<u64> {
    let at = free_at.checked_next_multiple_of(align)?;
    (at - free_at).checked_add(bytes).filter(|&need| need <= free_len).map(|_| at)
}

/// Whether one more heap may be made for a copy of `size` bytes, with
/// `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow(live: u64, kept: u64, size: u64) -> bool {
    kept.saturating_add(HEAP)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

/// One 16 MiB heap with bump-from-pristine (`fresh..HEAP`) and coalesced
/// reusable freed ranges (`free`).
struct SlabHeap<H> {
    heap: H,
    /// Bytes `[fresh, HEAP)` have never been placed and remain zero-initialized.
    fresh: u64,
    /// Freed ranges `[offset, offset + len)` inside `[0, fresh)`, coalesced.
    free: BTreeMap<u64, u64>,
    live_bytes: u64,
    _book: Arc<Book>,
}

impl<H> SlabHeap<H> {
    fn empty(&self) -> bool {
        self.live_bytes == 0
    }
}

struct SlabsState<H> {
    counts: &'static Counts,
    heaps: Vec<Option<SlabHeap<H>>>,
}

impl<H> SlabsState<H> {
    const fn new(counts: &'static Counts) -> Self {
        Self { counts, heaps: Vec::new() }
    }

    /// Finds the fullest existing heap that can fit `bytes` on `align`,
    /// returning `(heap_idx, offset, needs_zero)`.
    fn find_fit_aligned(&mut self, bytes: u64, align: u64, allow_reuse: bool) -> Option<(usize, u64, bool)> {
        let mut best: Option<(u64, usize, u64, u64, bool)> = None;
        for (idx, slot) in self.heaps.iter().enumerate() {
            let Some(h) = slot.as_ref() else { continue };
            let remaining = HEAP - h.live_bytes;
            if allow_reuse {
                let mut pick: Option<(u64, u64)> = None;
                for (&free_at, &free_len) in h.free.iter() {
                    if let Some(at) = free_fit(free_at, free_len, bytes, align) {
                        pick = Some((at, free_at));
                        break;
                    }
                }
                if let Some((at, free_at)) = pick {
                    if best.as_ref().is_none_or(|b| remaining < b.0) {
                        best = Some((remaining, idx, at, free_at, true));
                    }
                    continue;
                }
            }
            let Some((at, _)) = fit_aligned(h.fresh, bytes, align) else { continue };
            if best.as_ref().is_none_or(|b| remaining < b.0) {
                best = Some((remaining, idx, at, at, false));
            }
        }
        let (_, idx, at, free_at, needs_zero) = best?;
        let h = self.heaps[idx].as_mut()?;
        if needs_zero {
            // Take `bytes` from the free range at `free_at`: keep any
            // leading alignment padding and any tail as free ranges.
            let len = h.free.remove(&free_at)?;
            let pad = at - free_at;
            if pad > 0 {
                h.free.insert(free_at, pad);
            }
            let rem = len - pad - bytes;
            if rem > 0 {
                h.free.insert(at + bytes, rem);
            }
        } else {
            // With placements on a `bytes` multiple of their alignment and a
            // heap base on 64 KiB, `at` is `h.fresh` except after a tight
            // placement narrows the step: the gap left, under `align`, goes
            // back to the free list where the free list is on.
            if at > h.fresh && slab_freelist() {
                h.free.insert(h.fresh, at - h.fresh);
            }
            h.fresh = at + bytes;
        }
        h.live_bytes += bytes;
        self.counts.live.fetch_add(bytes, Relaxed);
        Some((idx, at, needs_zero))
    }

    /// [`SlabsState::find_fit_aligned`] on a 64 KiB placement.
    #[cfg_attr(not(test), allow(dead_code))]
    fn find_fit(&mut self, bytes: u64, allow_reuse: bool) -> Option<(usize, u64, bool)> {
        self.find_fit_aligned(bytes, ALIGN, allow_reuse)
    }

    fn install_and_take(&mut self, heap: H, bytes: u64) -> (usize, u64) {
        self.counts.kept.fetch_add(HEAP, Relaxed);
        let book = Arc::new(Book { counts: self.counts });
        self.counts.live.fetch_add(bytes, Relaxed);
        let made = SlabHeap {
            heap,
            fresh: bytes,
            free: BTreeMap::new(),
            live_bytes: bytes,
            _book: book,
        };
        let idx = match self.heaps.iter().position(Option::is_none) {
            Some(i) => {
                self.heaps[i] = Some(made);
                i
            }
            None => {
                self.heaps.push(Some(made));
                self.heaps.len() - 1
            }
        };
        (idx, 0)
    }

    fn release_range(&mut self, heap_id: usize, at: u64, bytes: u64) -> Vec<SlabHeap<H>> {
        let mut trimmed = Vec::new();
        let Some(Some(h)) = self.heaps.get_mut(heap_id) else {
            return trimmed;
        };
        let mut start = at;
        let mut len = bytes;
        if crate::ownedslab::slab_freelist() {
            if let Some((&prev_at, &prev_len)) = h.free.range(..start).next_back()
                && prev_at + prev_len == start
            {
                h.free.remove(&prev_at);
                start = prev_at;
                len += prev_len;
            }
            if let Some(&next_len) = h.free.get(&(start + len)) {
                h.free.remove(&(start + len));
                len += next_len;
            }
            h.free.insert(start, len);
        }
        h.live_bytes = h.live_bytes.saturating_sub(bytes);

        let empty_count = self
            .heaps
            .iter()
            .filter(|slot| slot.as_ref().is_some_and(SlabHeap::empty))
            .count() as u64;
        let mut empty_bytes = empty_count * HEAP;
        let over_bound = self.counts.kept.load(Relaxed)
            > self
                .counts
                .live
                .load(Relaxed)
                .saturating_mul(2)
                .saturating_add(SLACK);
        let max_empty = if over_bound { HEAP } else { SLACK };
        if empty_bytes > max_empty {
            if self
                .heaps
                .get(heap_id)
                .and_then(Option::as_ref)
                .is_some_and(SlabHeap::empty)
                && let Some(h) = self.heaps[heap_id].take()
            {
                empty_bytes -= HEAP;
                trimmed.push(h);
            }
            for slot in self.heaps.iter_mut().rev() {
                if empty_bytes <= max_empty {
                    break;
                }
                if slot.as_ref().is_some_and(SlabHeap::empty)
                    && let Some(h) = slot.take()
                {
                    empty_bytes -= HEAP;
                    trimmed.push(h);
                }
            }
        }
        trimmed
    }
}

impl<H: Send> FreeSink for Mutex<SlabsState<H>> {
    fn release(&self, heap_id: usize, offset: u64, bytes: u64) {
        let trimmed = self
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release_range(heap_id, offset, bytes);
        // Drop trimmed heaps outside the slab lock.
        drop(trimmed);
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn place_in<H: Clone + Send>(
    state: &Mutex<SlabsState<H>>,
    sink: SinkRef,
    size: u64,
    allow_reuse: bool,
    make: impl FnOnce() -> Option<H>,
) -> Option<(H, u64, bool, Placed)> {
    let bytes = size.next_multiple_of(ALIGN);
    place_in_aligned(state, sink, size, bytes, ALIGN, allow_reuse, None, make)
}

#[allow(clippy::too_many_arguments)]
fn place_in_aligned<H: Clone + Send>(
    state: &Mutex<SlabsState<H>>,
    sink: SinkRef,
    size: u64,
    bytes: u64,
    align: u64,
    allow_reuse: bool,
    tight_saved: Option<u64>,
    make: impl FnOnce() -> Option<H>,
) -> Option<(H, u64, bool, Placed)> {
    if size == 0 || size > LARGEST || bytes == 0 {
        return None;
    }
    let counts = {
        let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
        let counts = s.counts;
        if let Some((heap_id, offset, needs_zero)) = s.find_fit_aligned(bytes, align, allow_reuse) {
            let heap = s.heaps[heap_id].as_ref()?.heap.clone();
            return Some((
                heap,
                offset,
                needs_zero,
                Placed::new(counts, sink, heap_id, offset, bytes, tight_saved),
            ));
        }
        if !may_grow(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes) {
            return None;
        }
        counts
    };
    let heap = make()?;
    let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((heap_id, offset, needs_zero)) = s.find_fit_aligned(bytes, align, allow_reuse) {
        let existing = s.heaps[heap_id].as_ref()?.heap.clone();
        drop(s);
        drop(heap);
        return Some((
            existing,
            offset,
            needs_zero,
            Placed::new(counts, sink, heap_id, offset, bytes, tight_saved),
        ));
    }
    if !may_grow(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes) {
        drop(s);
        drop(heap);
        return None;
    }
    let (heap_id, offset) = s.install_and_take(heap.clone(), bytes);
    Some((heap, offset, false, Placed::new(counts, sink, heap_id, offset, bytes, tight_saved)))
}

static SLABS: Mutex<SlabsState<ID3D12Heap>> = Mutex::new(SlabsState::new(&COUNTS));

/// `LARP_SLAB_FREELIST` (default off): a freed range in an owned slab heap is
/// reused (zeroed on the GPU first); off, the heap is only ever placed in
/// forward, as before the free list. `1`, `on`, `true` or `yes` turn it on.
///
/// Off by default since Cycle 11: with it on, every reused range was zeroed
/// over the copy queue and the graphics queue was told to wait for that queue
/// (`Host::behind_copies`), which spiked frame-to-frame jitter from 2.1 ms to
/// 10.3 ms and doubled the copy queue's stalls in the A/B (the memory win,
/// −1,966 MB, is the host lists' pooling and the allocators' trimming, which
/// stay). The fix in this commit (the padding tail is no longer zeroed)
/// needs its own A/B before the switch goes back on by default.
fn parse_slab_freelist(value: Option<&str>) -> bool {
    let Some(value) = value else { return false };
    let word = value.trim().to_ascii_lowercase();
    match word.as_str() {
        "1" | "on" | "true" | "yes" => true,
        "" | "0" | "off" | "false" | "no" => false,
        _ => {
            tracing::warn!(
                value = %value,
                "LARP_SLAB_FREELIST: not a switch word, read as off; use 1 or 0"
            );
            false
        }
    }
}

fn slab_freelist() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_SLAB_FREELIST.with(std::cell::Cell::get) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_slab_freelist(std::env::var("LARP_SLAB_FREELIST").ok().as_deref()))
}

#[cfg(test)]
thread_local! {
    /// [`slab_freelist`] for one test: the switch is off by default, and the
    /// free list's tests need it on.
    static TEST_SLAB_FREELIST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A slab range for a placed buffer: the heap, where in it, whether it must
/// be zeroed on the GPU first, and the resource description's width,
/// alignment and flags.
pub(crate) struct Placement {
    /// The heap to place the resource in.
    pub heap: ID3D12Heap,
    /// The offset in it.
    pub offset: u64,
    /// Whether the range was reused and must be zeroed on the GPU before use.
    pub needs_zero: bool,
    /// The resource descriptor's width: the copy's length rounded to
    /// [`TIGHT_ALIGN_FLOOR`] for a tight placement, else its 64 KiB size.
    pub width: u64,
    /// The alignment the resource must be created with
    /// ([`TIGHT_ALIGN_FLOOR`] or 64 KiB).
    pub align: u64,
    /// The resource's flags: unordered access, and the tight-alignment bit
    /// for a tight placement.
    pub flags: D3D12_RESOURCE_FLAGS,
    placed: Placed,
}

impl Placement {
    /// The heap bytes this placement reserves: the resource's own
    /// allocation (a tight placement's, or the 64 KiB rounding).
    pub(crate) fn alloc(&self) -> u64 {
        self.placed.bytes
    }

    /// Binds the range to `buffer`'s lifetime (see [`attach`]).
    pub(crate) fn attach(self, buffer: &ID3D12Resource) {
        attach(buffer, self.placed);
    }
}

/// A heap, offset in it, whether the range was reused and must be zeroed on
/// the GPU before use, and its [`Placed`] guard; `None` for a copy to commit
/// on its own.
///
/// `len` is the copy's own length (not rounded): a tight placement takes the
/// driver's allocation size for it, a standard one its 64 KiB rounding.
pub(crate) fn place(len: u64) -> Option<Placement> {
    if len == 0 || len > LARGEST {
        return None;
    }
    let size = len.next_multiple_of(ALIGN);
    let tight = crate::host::host()
        .filter(|host| tight_alignment_supported(&host.device))
        .and_then(|host| tight_alloc(&host.device, len));
    let (width, bytes, align, saved) = match tight {
        Some((width, bytes, align)) => (width, bytes, align, Some(size - bytes)),
        None => (size, size, ALIGN, None),
    };
    let allow_reuse = slab_freelist() && zero_source().is_some();
    let (heap, offset, needs_zero, placed) =
        place_in_aligned(&SLABS, SinkRef::Static(&SLABS), len, bytes, align, allow_reuse, saved, make)?;
    let flags = if saved.is_some() {
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | FLAG_USE_TIGHT_ALIGNMENT
    } else {
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    };
    Some(Placement { heap, offset, needs_zero, width, align, flags, placed })
}

#[repr(C)]
struct SlabTag {
    methods: &'static Methods,
    refs: AtomicU32,
    placed: Placed,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods {
    query: SlabTag::query,
    add_ref: SlabTag::add_ref,
    release: SlabTag::release,
};

const SLAB_KEY: GUID = GUID::from_u128(0x9c4a_1e72_3b0d_4f85_a127_8d3e_44c9_b201);

impl SlabTag {
    unsafe extern "system" fn query(
        this: *mut c_void,
        iid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: caller pointers and live `SlabTag`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                SlabTag::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: live `SlabTag`.
        unsafe { &*this.cast::<SlabTag>() }.refs.fetch_add(1, Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: live `SlabTag`.
        let left = unsafe { &*this.cast::<SlabTag>() }
            .refs
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
            - 1;
        if left == 0 {
            // SAFETY: last COM reference, allocated via `Box::into_raw` in `attach`.
            unsafe { drop(Box::from_raw(this.cast::<SlabTag>())) };
        }
        left
    }
}

/// Binds `placed` to `buffer`'s lifetime so the slab range is returned only
/// once D3D12 destroys the resource (after descriptor slots and command lists
/// finish with it).
pub(crate) fn attach(buffer: &ID3D12Resource, placed: Placed) {
    let tag = Box::into_raw(Box::new(SlabTag {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        placed,
    }));
    // SAFETY: `tag`'s first field is its COM vtable; `IUnknown` owns the initial ref.
    let unknown = unsafe { IUnknown::from_raw(tag.cast()) };
    // SAFETY: plain call on a live buffer.
    if unsafe { buffer.SetPrivateDataInterface(&SLAB_KEY, &unknown) }.is_err() {
        // Keep the range reserved while `buffer` may still live.
        std::mem::forget(unknown);
    }
}

static ZERO_QUEUE: Mutex<Vec<(ID3D12Resource, u64, u64)>> = Mutex::new(Vec::new());
static HAS_ZEROS: AtomicBool = AtomicBool::new(false);
static ZERO_SOURCE: OnceLock<ID3D12Resource> = OnceLock::new();

/// Reused ranges queued for GPU zeroing since the start, and their bytes
/// (monotonic; `LARP_CARD_TIMES` / `LARP_SPIKE_TRACE_MS`).
static ZEROS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The ranges queued for zeroing and their bytes, monotonic.
pub(crate) fn zero_totals() -> (u64, u64) {
    (ZEROS[0].load(Relaxed), ZEROS[1].load(Relaxed))
}

fn zero_source() -> Option<&'static ID3D12Resource> {
    if let Some(buf) = ZERO_SOURCE.get() {
        return Some(buf);
    }
    let host = crate::host::host()?;
    let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, LARGEST)?;
    // SAFETY: `upload_buffer` mapped `LARGEST` bytes for writing; never modified again.
    unsafe { std::ptr::write_bytes(data, 0, LARGEST as usize) };
    crate::host::name(&buffer, || "owned slab zero source".into());
    let _ = ZERO_SOURCE.set(buffer);
    ZERO_SOURCE.get()
}

/// Queues GPU zeroing of `[at, at + len)` in `buffer` before the next
/// submission uses it.
pub(crate) fn queue_zero_range(buffer: &ID3D12Resource, at: u64, len: u64) {
    if len == 0 {
        return;
    }
    if crate::submits::counting() {
        ZEROS[0].fetch_add(1, Relaxed);
        ZEROS[1].fetch_add(len, Relaxed);
    }
    ZERO_QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((buffer.clone(), at, len));
    HAS_ZEROS.store(true, std::sync::atomic::Ordering::Release);
}

/// Lock-free check whether reused slab ranges wait for GPU zeroing.
pub(crate) fn has_zeros() -> bool {
    HAS_ZEROS.load(std::sync::atomic::Ordering::Acquire)
}

/// Takes any pending GPU zero ranges and the shared zero upload buffer.
pub(crate) fn take_zeros() -> Option<(&'static ID3D12Resource, Vec<(ID3D12Resource, u64, u64)>)> {
    if !has_zeros() {
        return None;
    }
    let items = {
        let mut q = ZERO_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        HAS_ZEROS.store(false, std::sync::atomic::Ordering::Release);
        std::mem::take(&mut *q)
    };
    if items.is_empty() {
        return None;
    }
    Some((zero_source()?, items))
}

fn make() -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    let started = crate::xray_deep::enabled().then(std::time::Instant::now);
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    if let Some(t) = started {
        crate::xray_deep::record_create_heap(crate::xray_deep::HeapSite::OwnedSlab, desc.SizeInBytes, t.elapsed().as_micros() as u64);
    }
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(error = ?made.err(), "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::residency::set_heap(&host.device, &heap, crate::residency::Priority::Elevated);
    crate::host::name(&heap, || "host copies of memory the GPU owns".to_owned());
    tracing::debug!(
        live_mb = COUNTS.live.load(Relaxed) >> 20,
        kept_mb = (COUNTS.kept.load(Relaxed) + HEAP) >> 20,
        "host copies: a heap made for copies of memory the GPU owns"
    );
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `LARP_SLAB_FREELIST` is off unless the launch asks for it.
    #[test]
    fn the_slab_freelist_switch_is_off_unless_it_is_asked_on() {
        for off in [None, Some(""), Some("   "), Some("0"), Some("off"), Some("False"), Some(" NO "), Some("2")] {
            assert!(!parse_slab_freelist(off), "{off:?} leaves the free list off");
        }
        for on in [Some("1"), Some("on"), Some("TRUE"), Some(" yes ")] {
            assert!(parse_slab_freelist(on), "{on:?} turns the free list on");
        }
    }

    /// The free list on for one test: the switch is off by default now.
    struct FreeList(Option<bool>);

    impl FreeList {
        fn on() -> FreeList {
            FreeList(TEST_SLAB_FREELIST.replace(Some(true)))
        }
    }

    impl Drop for FreeList {
        fn drop(&mut self) {
            TEST_SLAB_FREELIST.set(self.0);
        }
    }

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    struct TestSlabs<H: Send + 'static> {
        state: Arc<Mutex<SlabsState<H>>>,
    }

    impl<H: Clone + Send + 'static> TestSlabs<H> {
        fn new(counts: &'static Counts) -> Self {
            Self {
                state: Arc::new(Mutex::new(SlabsState::new(counts))),
            }
        }

        fn place(&self, size: u64, make: impl FnOnce() -> Option<H>) -> Option<(H, u64, bool, Placed)> {
            let sink = SinkRef::Shared(Arc::clone(&self.state) as Arc<dyn FreeSink>);
            place_in(&self.state, sink, size, true, make)
        }

        /// A placement of `bytes` on `align` for a copy of `size` bytes, as
        /// [`place`] makes tight ones (narrower than its 64 KiB rounding).
        fn place_aligned(
            &self,
            size: u64,
            bytes: u64,
            align: u64,
            saved: Option<u64>,
            make: impl FnOnce() -> Option<H>,
        ) -> Option<(H, u64, bool, Placed)> {
            let sink = SinkRef::Shared(Arc::clone(&self.state) as Arc<dyn FreeSink>);
            place_in_aligned(&self.state, sink, size, bytes, align, true, saved, make)
        }

        fn clear_heaps(&self) {
            self.state.lock().unwrap().heaps.clear();
        }
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib() {
        assert_eq!(fit(0, 1), Some((0, ALIGN)));
        assert_eq!(fit(ALIGN, 3 * ALIGN), Some((ALIGN, 4 * ALIGN)));
        assert_eq!(fit(ALIGN + 1, ALIGN), Some((2 * ALIGN, 3 * ALIGN)));
    }

    #[test]
    fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
        assert_eq!(fit(HEAP - ALIGN, ALIGN), Some((HEAP - ALIGN, HEAP)));
        assert_eq!(fit(HEAP - ALIGN, ALIGN + 1), None);
        assert_eq!(fit(HEAP, 1), None);
        assert_eq!(fit(u64::MAX - 1, ALIGN), None);
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(fit(0, LARGEST), Some((0, LARGEST)));
    }

    #[test]
    fn copies_and_heaps_are_counted_until_let_go() {
        let c = counts();
        let slabs = TestSlabs::<u32>::new(c);
        let a = slabs.place(1, || Some(1)).unwrap();
        let b = slabs.place(ALIGN + 1, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, a.2, b.0, b.1, b.2), (1, 0, false, 1, ALIGN, false));
        assert_eq!(
            (c.live.load(Relaxed), c.kept.load(Relaxed)),
            (3 * ALIGN, HEAP)
        );
        assert!(slabs.place(LARGEST + 1, || unreachable!()).is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        // One empty heap (<= SLACK) stays warm.
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.clear_heaps();
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    #[test]
    fn freed_ranges_coalesce_and_reuse_with_needs_zero_and_trim_excess_empty_heaps() {
        let _free = FreeList::on();
        let c = counts();
        let slabs = TestSlabs::<u32>::new(c);
        let mut next_heap = 1u32;
        let mut make_heap = || {
            let id = next_heap;
            next_heap += 1;
            Some(id)
        };

        // Allocate 3 adjacent 64 KiB ranges in heap 1.
        let p0 = slabs.place(ALIGN, &mut make_heap).unwrap();
        let p1 = slabs.place(ALIGN, &mut make_heap).unwrap();
        let p2 = slabs.place(ALIGN, &mut make_heap).unwrap();
        assert_eq!((p0.1, p1.1, p2.1), (0, ALIGN, 2 * ALIGN));
        assert!(!p0.2 && !p1.2 && !p2.2);

        // Free p0 and p2, then p1: all three should coalesce into a single 3*ALIGN free block.
        drop(p0);
        drop(p2);
        drop(p1);
        let coalesced = slabs.place(3 * ALIGN, || unreachable!()).unwrap();
        assert_eq!((coalesced.0, coalesced.1, coalesced.2), (1, 0, true));
        drop(coalesced);

        // Verify empty-heap trimming when excess idle heaps exceed SLACK (64 MiB = 4 heaps).
        let trim_c = counts();
        let trim_slabs = TestSlabs::<u32>::new(trim_c);
        let per_heap = (HEAP / LARGEST) as usize;
        let mut per_heap_items: Vec<Vec<_>> = (0..6)
            .map(|_| {
                (0..per_heap)
                    .map(|_| trim_slabs.place(LARGEST, &mut make_heap).unwrap())
                    .collect()
            })
            .collect();
        assert_eq!(trim_c.kept.load(Relaxed), 6 * HEAP);

        // Drop all 6 heaps: excess empty heaps above SLACK (4 * 16 MiB = 64 MiB) are trimmed.
        per_heap_items.clear();
        assert_eq!(trim_c.live.load(Relaxed), 0);
        assert!(
            trim_c.kept.load(Relaxed) <= SLACK,
            "expected idle heaps trimmed to <= SLACK ({SLACK}), got {}",
            trim_c.kept.load(Relaxed)
        );
    }

    #[test]
    fn tight_ranges_pack_on_256_bytes_and_a_64_kib_copy_keeps_its_alignment() {
        let c = counts();
        let slabs = TestSlabs::<u32>::new(c);
        let saved = Some(ALIGN - 256);
        let t0 = slabs.place_aligned(256, 256, TIGHT_ALIGN_FLOOR, saved, || Some(1)).unwrap();
        let t1 = slabs.place_aligned(256, 256, TIGHT_ALIGN_FLOOR, saved, || unreachable!()).unwrap();
        let t2 = slabs.place_aligned(256, 256, TIGHT_ALIGN_FLOOR, saved, || unreachable!()).unwrap();
        assert_eq!((t0.1, t1.1, t2.1), (0, 256, 512), "three 256 B copies take three 256 B steps");
        assert!(!t0.2 && !t1.2 && !t2.2, "fresh ranges are zeroed already");
        assert_eq!(c.live.load(Relaxed), 3 * 256);
        // A 64 KiB copy skips the 256 B gap the tight placements left.
        let big = slabs.place_aligned(ALIGN, ALIGN, ALIGN, None, || unreachable!()).unwrap();
        assert_eq!(big.1, ALIGN);
        assert_eq!(c.live.load(Relaxed), 3 * 256 + ALIGN);
        drop((t0, t1, t2, big));
        assert_eq!(c.live.load(Relaxed), 0, "the tight ranges give their own bytes back");
    }

    #[test]
    fn tight_placements_and_their_gaps_split_and_coalesce_in_the_free_list() {
        let _free = FreeList::on();
        let c = counts();
        let slabs = TestSlabs::<u32>::new(c);
        let saved = Some(ALIGN - 256);
        let t = slabs.place_aligned(256, 256, TIGHT_ALIGN_FLOOR, saved, || Some(1)).unwrap();
        let big = slabs.place_aligned(ALIGN, ALIGN, ALIGN, None, || unreachable!()).unwrap();
        assert_eq!((t.1, big.1), (0, ALIGN));
        // The 256 B range goes back beside the gap [256, 64 KiB) the copy
        // above left, and the two coalesce: a 64 KiB copy fits at 0 again,
        // which is a reused range and must be zeroed first.
        drop(t);
        let reused = slabs.place_aligned(ALIGN, ALIGN, ALIGN, None, || unreachable!()).unwrap();
        assert_eq!((reused.0, reused.1, reused.2), (1, 0, true));
        // A tight copy inside a free range keeps its leading padding free.
        drop(big);
        drop(reused);
        let tight = slabs.place_aligned(256, 256, TIGHT_ALIGN_FLOOR, saved, || unreachable!()).unwrap();
        assert_eq!((tight.1, tight.2), (0, true), "the free range at 0 takes it, zeroed");
        let rest = slabs.place_aligned(ALIGN, ALIGN, ALIGN, None, || unreachable!()).unwrap();
        assert_eq!((rest.1, rest.2), (ALIGN, true), "the tail past the tight copy stays free");
    }

    #[test]
    fn aligned_fit_stops_at_the_heap_and_the_largest_copy() {
        assert_eq!(fit_aligned(0, 256, TIGHT_ALIGN_FLOOR), Some((0, 256)));
        assert_eq!(fit_aligned(256, 256, TIGHT_ALIGN_FLOOR), Some((256, 512)));
        assert_eq!(fit_aligned(100, 256, TIGHT_ALIGN_FLOOR), Some((256, 512)));
        assert_eq!(fit_aligned(HEAP - 256, 256, TIGHT_ALIGN_FLOOR), Some((HEAP - 256, HEAP)));
        assert_eq!(fit_aligned(HEAP, 256, TIGHT_ALIGN_FLOOR), None);
        assert_eq!(fit_aligned(HEAP - LARGEST, LARGEST, ALIGN), Some((HEAP - LARGEST, HEAP)));
        assert_eq!(fit_aligned(HEAP - ALIGN, LARGEST, ALIGN), None, "a 1 MiB copy needs 1 MiB free");
        // A copy past `LARGEST` never places, tight or not.
        let c = counts();
        let slabs = TestSlabs::<u32>::new(c);
        assert!(slabs.place(LARGEST + 1, || unreachable!()).is_none());
        assert!(slabs.place_aligned(LARGEST + 1, 256, TIGHT_ALIGN_FLOOR, Some(1), || unreachable!()).is_none());
        assert_eq!(c.kept.load(Relaxed), 0, "no heap is made for a copy that does not place");
    }

    /// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), and checks after each that the heaps kept
    /// stay within twice the most copies alive so far, the slack and the
    /// heap being filled. Returns the copies placed, those left to commit,
    /// and the bytes of copies alive and of heaps kept at the end.
    fn churn(life: impl Fn(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
        let _free = FreeList::on();
        let c = counts();
        let slabs = TestSlabs::<u32>::new(c);
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match slabs.place(ALIGN, || Some(n)) {
                Some((_, _, _, p)) => {
                    placed += 1;
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push(p),
                        None => forever.push(p),
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
            most = most.max(live);
            assert!(
                kept <= 2 * most + SLACK + HEAP,
                "kept {kept} most alive {most} at {n}"
            );
        }
        (
            placed,
            committed,
            c.live.load(Relaxed),
            c.kept.load(Relaxed),
        )
    }

    /// Copies let go after a few hundred others, as a frame's are: all are
    /// placed.
    #[test]
    fn short_lived_copies_are_all_placed() {
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300));
        assert_eq!((placed, committed), (200_000, 0));
        // Free-list reuse keeps total heaps compact.
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }

    /// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
    /// within the bound, and every copy is placed or committed.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        let (placed, committed, _, _) = churn(|n| Some(n.wrapping_mul(2_654_435_761) % 100_000));
        assert_eq!(placed + committed, 200_000);
    }

    /// Free-list reuse packs short-lived copies into holes while forever
    /// copies settle, keeping `kept` strictly within `may_grow` (`<= 2*live + SLACK + HEAP`).
    #[test]
    fn copies_kept_for_good_stay_within_bound_with_freelist_reuse() {
        let (placed, committed, live, kept) = churn(|n| (n % 7 != 0).then_some(300));
        assert_eq!(placed + committed, 200_000);
        assert!(placed > 0);
        assert!(kept <= 2 * live + SLACK + HEAP, "kept {kept} live {live}");
    }
}
