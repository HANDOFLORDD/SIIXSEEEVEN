//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! is [`size`] of its kind (32 MiB, 16 for read-back memory), so a kind's
//! slack is a heap's worth at most, not the 128 MiB heaps of before. A heap
//! with every piece free is let go of, but for one spare of each kind kept
//! empty for the next buffers, and a second one kept [`COOLDOWN`] (15 s) past
//! its emptying: made and let go every frame, they would otherwise make and
//! release a heap at the boundary, also while the card's use is past the
//! layer's target, where it stays on a small card, and a lull in a drive
//! would release a heap only to make it again seconds later. A burst that leaves three
//! empty at once gives the extra up immediately (`release_plan`). So memory
//! the reserved buffers give back is the card's again, but for one heap. A
//! heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size by kind, and the largest piece cut from one (larger buffers are committed, as
/// before). The card's and the CPU-filled kinds hold a frame's buffers in a few heaps of a
/// manageable size; read-back memory is the smallest (a frame's is tens of megabytes, in a few
/// heaps), so a small number of read-backs does not pin a heap's worth of it empty.
fn size(kind: Kind) -> u64 {
    match kind {
        Kind::Card | Kind::Upload | Kind::Shared => 32 << 20,
        Kind::ReadBack => 16 << 20,
    }
}

/// The largest piece cut from a heap of `kind`: a whole heap, so that any buffer `buffer` or
/// `tiles` takes fits one (a larger one is committed by its caller, as before).
fn most(kind: Kind) -> u64 {
    size(kind)
}

/// How long a heap of a kind stays empty past its kind's cushion before it is let go of: a
/// buffer made and let go each frame would otherwise make and release a heap at the boundary,
/// sixty times a second, and a lull in a drive (ten to twenty seconds between busy stretches)
/// would release a heap the next stretch makes again ([`release_plan`]).
const COOLDOWN: std::time::Duration = std::time::Duration::from_secs(15);

/// How many of a kind's empty heaps are kept ([`release_plan`]'s cushion).
///
/// Card memory is left exactly as it was: one heap always, the second for a
/// [`COOLDOWN`] after it empties. Upload heaps are PC RAM only (no byte of
/// dedicated VRAM), and the texture events' 32 MiB arenas roll over two to
/// four times in a fast drive: keeping four of them (128 MiB of PC RAM) means
/// a rollover cuts from an already-made heap with a `CreatePlacedResource`,
/// with no `CreateHeap` at all, instead of re-making heaps the driver then
/// serialises (the 420-510 ms freeze the single-flight drain also removes).
fn cushion(kind: Kind) -> usize {
    match kind {
        Kind::Upload => 4,
        Kind::Card | Kind::ReadBack | Kind::Shared => 2,
    }
}

/// How long an empty heap of `kind` past its cushion's last one is kept.
fn cooldown(kind: Kind) -> std::time::Duration {
    match kind {
        Kind::Upload => std::time::Duration::from_secs(60),
        Kind::Card | Kind::ReadBack | Kind::Shared => COOLDOWN,
    }
}

/// `LARP_VRAM_TIGHT=1` (default off): whether idle memory is let go of sooner
/// while the card's own budget has less than [`TIGHT_HEADROOM`] free, so a
/// title whose working set is just over an 8 GB card's budget (the Series X
/// boot: 7,656 MB against 7,201) fits without WDDM spilling. Off, every pool
/// keeps the cushions it had.
pub(crate) fn vram_tight() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_vram_tight(std::env::var("LARP_VRAM_TIGHT").ok().as_deref()))
}

/// `1`/`on`/`true`/`yes` turn [`vram_tight`] on; an unset value, `0`, `off`,
/// `false` and `no` leave it off.
pub(crate) fn parse_vram_tight(raw: Option<&str>) -> bool {
    raw.is_some_and(|raw| {
        matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    })
}

/// The headroom under which [`vram_tight`] trims: 768 MiB of the card's own
/// budget free.
const TIGHT_HEADROOM: u64 = 768 << 20;

/// How long an emptied card heap is kept under pressure ([`tight`]): five
/// seconds, the floor below which a heap would be made and released every
/// frame.
const TIGHT_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(5);

/// Whether the card's own budget had less than [`TIGHT_HEADROOM`] free at the
/// last look: what [`vram_tight`] trims by. Refreshed once a second by
/// [`trim_idle`], not per buffer given back (the DXGI query is a call).
static TIGHT_NOW: AtomicBool = AtomicBool::new(false);

/// Whether the card's memory is tight right now: `LARP_VRAM_TIGHT` on and the
/// headroom at the last look under [`TIGHT_HEADROOM`].
pub(crate) fn tight() -> bool {
    vram_tight() && TIGHT_NOW.load(Ordering::Relaxed)
}

/// The card's own headroom as DXGI reports it: its budget less what is in use.
fn headroom() -> Option<u64> {
    crate::host::host_if_initialized()
        .and_then(|h| h.video_memory_groups())
        .map(|[own, _]| own[0].saturating_sub(own[1]))
}

/// [`tight`] as the DXGI query answers it.
fn look_tight() -> bool {
    vram_tight() && headroom().is_some_and(|headroom| headroom < TIGHT_HEADROOM)
}

/// [`cushion`] under pressure ([`tight`]): the card's empty heaps thin to the
/// one kept for the next buffer. Every other kind keeps its own: upload memory
/// is the PC's, and its four heaps are what keeps the texture events' arenas
/// from re-making heaps the driver serialises.
fn cushion_tight(kind: Kind) -> usize {
    if kind == Kind::Card { 1 } else { cushion(kind) }
}

/// [`cooldown`] under pressure ([`tight`]): the card's last spare goes after
/// [`TIGHT_COOLDOWN`]. Every other kind keeps its own.
fn cooldown_tight(kind: Kind) -> std::time::Duration {
    if kind == Kind::Card { TIGHT_COOLDOWN } else { cooldown(kind) }
}

/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self == Kind::Card { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }

    /// The kind a pool's number names (`POOLS` is indexed by it).
    fn of(index: usize) -> Kind {
        Kind::ALL[index]
    }

    /// Every kind, in `POOLS`' order.
    const ALL: [Kind; 4] = [Kind::Card, Kind::Upload, Kind::ReadBack, Kind::Shared];
}

struct Heap {
    heap: ID3D12Heap,
    /// The bytes it was made with ([`size`] of its kind).
    size: u64,
    /// Free pieces: offset to length, none touching another.
    free: BTreeMap<u64, u64>,
    /// Their bytes.
    free_bytes: u64,
    /// Since when every piece has been free (`None` while one is taken), for [`release_plan`].
    emptied_at: Option<std::time::Instant>,
}

impl Heap {
    fn empty(&self) -> bool {
        self.free_bytes == self.size
    }
}

/// The heap to cut from among those that have a free piece long enough (`free`: how many bytes
/// each has free, and what names it): the one with the fewest, so a heap with pieces already in
/// it is cut from before an empty one, whose free bytes are all of it. The empty ones then stay
/// empty for [`release_plan`] to let go of.
fn fullest<T>(heaps: impl Iterator<Item = (u64, T)>) -> Option<T> {
    heaps.min_by_key(|&(free, _)| free).map(|(_, what)| what)
}

/// Which of a kind's heaps to let go of now (`now` on the trim's clock), from each heap's
/// emptiness and since when: every empty one past `cushion`, oldest first (a burst just
/// drained), then the older of the `cushion` that are left if it has been empty for
/// `cooldown`. The newest empty heap always stays.
fn release_plan(
    heaps: impl IntoIterator<Item = (bool, Option<std::time::Instant>)>,
    now: std::time::Instant,
    cushion: usize,
    cooldown: std::time::Duration,
) -> Vec<usize> {
    release_plan_keeping(heaps, now, cushion, cooldown, true)
}

/// [`release_plan`], and with `keep_newest` false even the last empty heap goes once it has
/// been empty for `cooldown` (the card's spare under pressure: its bytes go back to the
/// budget, and a heap is made again when a buffer of that kind needs one).
fn release_plan_keeping(
    heaps: impl IntoIterator<Item = (bool, Option<std::time::Instant>)>,
    now: std::time::Instant,
    cushion: usize,
    cooldown: std::time::Duration,
    keep_newest: bool,
) -> Vec<usize> {
    let mut empty: Vec<(std::time::Instant, usize)> = heaps
        .into_iter()
        .enumerate()
        .filter(|(_, (empty, _))| *empty)
        // (an empty heap with no clock on it is taken as just emptied: the newest, kept)
        .map(|(i, (_, since))| (since.unwrap_or(now), i))
        .collect();
    empty.sort_unstable_by_key(|&(since, _)| since);
    let excess = empty.len().saturating_sub(cushion.max(1));
    let mut release: Vec<usize> = empty.drain(..excess).map(|(_, i)| i).collect();
    let least = if keep_newest { 2 } else { 1 };
    if empty.len() >= least {
        let (since, i) = empty[0];
        if now.saturating_duration_since(since) >= cooldown {
            release.push(i);
        }
    }
    release
}

/// [`release_plan`] for `pool`, taken out of its table (`None` left in each number, kept for the
/// next heap made): the heaps are dropped by the caller, outside `POOLS`. Under pressure
/// ([`tight`]) the card's kind trims to one spare after [`TIGHT_COOLDOWN`]; every other kind
/// keeps its cushion ([`cushion_tight`]).
fn release_now(pool: &mut Pool, kind: Kind, now: std::time::Instant, tight: bool) -> Vec<Heap> {
    let (cushion, cooldown) = if tight {
        (cushion_tight(kind), cooldown_tight(kind))
    } else {
        (cushion(kind), cooldown(kind))
    };
    let plan = if tight {
        // (under pressure even the card's last spare goes: its bytes are the
        // card's budget's again)
        release_plan_keeping(
            pool.heaps.iter().map(|h| h.as_ref().map_or((false, None), |h| (h.empty(), h.emptied_at))),
            now,
            cushion,
            cooldown,
            false,
        )
    } else {
        release_plan(
            pool.heaps.iter().map(|h| h.as_ref().map_or((false, None), |h| (h.empty(), h.emptied_at))),
            now,
            cushion,
            cooldown,
        )
    };
    plan.into_iter().filter_map(|i| pool.heaps[i].take()).collect()
}

/// Lets go of `released` heaps, counted and dropped outside `POOLS` (the host's release of the
/// heap). Only an empty heap is ever here, so nothing the card may use names it.
fn release_heaps(kind: usize, released: impl IntoIterator<Item = Heap>) {
    let place = if kind == Kind::Card as usize { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc };
    for h in released {
        crate::hostmem::heap_of_pieces_gone(place, h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

/// Once a second ([`crate::host::sweep`]) and after a piece comes back: lets go of the heaps of
/// every kind that have been empty for [`COOLDOWN`] past the kind's cushion, and of any past the
/// second at once. Under `LARP_VRAM_TIGHT` with the card's headroom low, the card's kind trims
/// to one spare ([`cushion_tight`], [`cooldown_tight`]).
pub(crate) fn trim_idle() {
    // (the DXGI query once a second, not per buffer given back)
    TIGHT_NOW.store(look_tight(), Ordering::Relaxed);
    let now = std::time::Instant::now();
    let tight = tight();
    let released = {
        let mut pools = pools();
        let mut released: Vec<(usize, Heap)> = Vec::new();
        for (kind, pool) in pools.iter_mut().enumerate() {
            released.extend(release_now(pool, Kind::of(kind), now, tight).into_iter().map(|h| (kind, h)));
        }
        released
    };
    for (kind, h) in released {
        release_heaps(kind, [h]);
    }
}

#[derive(Default)]
struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    /// Said once: no more heaps of this kind can be made.
    refused: bool,
    /// One thread is making a heap of this kind for callers short of room:
    /// the others wait on [`POOL_READY`] ([`take`]).
    making: bool,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

static POOLS: Mutex<[Pool; 4]> = Mutex::new([
    Pool { heaps: Vec::new(), refused: false, making: false },
    Pool { heaps: Vec::new(), refused: false, making: false },
    Pool { heaps: Vec::new(), refused: false, making: false },
    Pool { heaps: Vec::new(), refused: false, making: false },
]);

/// Signalled when the thread making a heap of a kind has installed it (or
/// given the making up): the waiters look again ([`take`]).
static POOL_READY: std::sync::Condvar = std::sync::Condvar::new();

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pools() -> std::sync::MutexGuard<'static, [Pool; 4]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of a kind's heap size) never holds up the
/// buffers the host gives back ([`put_back`]) or another take that finds room.
/// The made heap is then installed under the lock, in a free number looked
/// for again (one may have been released meanwhile), with its first piece cut
/// from it. A heap is in `POOLS` only once installed, so nothing cuts from it
/// or releases it before.
///
/// A heap is made by **one** thread ([`crate::singleflight::run`]): a piece
/// smaller than a whole heap can share a new heap with the other callers, so
/// they wait for it and cut from it instead of making one each (twelve
/// concurrent detiling workers each making a 32 MiB upload heap measured a
/// 420-510 ms stall of the whole device). A piece that is a whole heap is
/// dedicated to its caller and does not wait: it makes its own as before.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let heap_size = size(kind);
    let index = kind as usize;
    let taken = crate::singleflight::run(
        &POOLS,
        &POOL_READY,
        // (a whole heap is one caller's own: there is nothing to share)
        len < heap_size,
        |pools: &[Pool; 4]| pools[index].making,
        |pools: &mut [Pool; 4], making: bool| pools[index].making = making,
        |pools: &mut [Pool; 4], made: Option<Heap>| {
            let pool = &mut pools[index];
            if let Some(heap) = made {
                return crate::singleflight::Attempt::Ready(install(pool, heap, len));
            }
            if let Some(found) = cut_from(pool, len) {
                return crate::singleflight::Attempt::Ready(found);
            }
            if pool.refused {
                return crate::singleflight::Attempt::Denied;
            }
            crate::singleflight::Attempt::Need(())
        },
        |()| make_heap(device, kind, heap_size, len),
    );
    if taken.is_none() {
        let mut pools = pools();
        let pool = &mut pools[index];
        if !pool.refused {
            pool.refused = true;
            tracing::warn!(kind = kind as usize, "no heap for placed buffers: buffers of this kind are committed from now on");
        }
    }
    taken
}

/// The fullest heap of `pool` with a free piece `len` long, cut from: the
/// heap, its number and the offset of its first fit.
fn cut_from(pool: &mut Pool, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let (i, at, n) = fullest(pool.heaps.iter().enumerate().filter_map(|(i, h)| {
        let h = h.as_ref()?;
        let (&at, &n) = h.free.iter().find(|&(_, &n)| n >= len)?;
        Some((h.free_bytes, (i, at, n)))
    }))?;
    let h = pool.heaps[i].as_mut()?;
    h.free.remove(&at);
    if n > len {
        h.free.insert(at + len, n - len);
    }
    h.free_bytes -= len;
    // (it holds a piece again: not one to trim)
    h.emptied_at = None;
    Some((h.heap.clone(), i, at))
}

/// `heap` put into `pool` in a free number, its first `len` bytes cut to the
/// caller: the heap, its number and 0.
fn install(pool: &mut Pool, heap: Heap, len: u64) -> (ID3D12Heap, usize, u64) {
    let handle = heap.heap.clone();
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(heap);
            i
        }
        None => {
            pool.heaps.push(Some(heap));
            pool.heaps.len() - 1
        }
    };
    debug_assert!(len <= pool.heaps[number].as_ref().map_or(0, |h| h.size));
    (handle, number, 0)
}

/// `LARP_OPT_NOT_ZEROED`, on unless set to `0`, `false`, `off` or `no`: the
/// kernel need not zero a heap or committed resource of the layer's before
/// its taker writes it, which takes the zero fill's page faults out of
/// `CreateHeap` (75-225 ms hitches on the title's memory).
pub(crate) fn not_zeroed_flag() -> D3D12_HEAP_FLAGS {
    static FLAG: std::sync::OnceLock<D3D12_HEAP_FLAGS> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        // (vkd3d-proton takes the flag as an unknown one and refuses the heap:
        // the flag is a native Windows runtime's.)
        let on = not_zeroed_on(std::env::var_os("LARP_OPT_NOT_ZEROED").as_deref()) && !crate::host::on_wine();
        tracing::info!(on, "buffers: heaps and committed resources may be made without zeroing (LARP_OPT_NOT_ZEROED)");
        if on { D3D12_HEAP_FLAG_CREATE_NOT_ZEROED } else { D3D12_HEAP_FLAG_NONE }
    })
}

/// Whether a switch's value leaves its optimization on: unset, or anything
/// but `0` / `false` / `off` / `no` (trimmed first).
fn not_zeroed_on(value: Option<&std::ffi::OsStr>) -> bool {
    value.and_then(|v| v.to_str()).map(str::trim).is_none_or(|v| {
        !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("no"))
    })
}

/// A heap of `kind`, `heap_size` bytes, its first `len` bytes cut to the
/// caller: made with no lock held ([`take`]).
fn make_heap(device: &ID3D12Device, kind: Kind, heap_size: u64, len: u64) -> Option<Heap> {
    // A piece holds what the buffer before it held (module comment), so the
    // card and CPU-visible heaps of buffers need no zeroing. Shared memory is
    // zeroed once more out of caution: it is read by shaders of the title's
    // before anything wrote it.
    let flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS
        | if kind == Kind::Shared { D3D12_HEAP_FLAG_NONE } else { not_zeroed_flag() };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_size,
        Properties: match kind {
            Kind::Card => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: flags,
    };
    let mut heap: Option<ID3D12Heap> = None;
    let started = crate::xray_deep::enabled().then(std::time::Instant::now);
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    if let Some(t) = started {
        crate::xray_deep::record_create_heap(crate::xray_deep::HeapSite::TexHeap, desc.SizeInBytes, t.elapsed().as_micros() as u64);
    }
    crate::spiketrace::record_heap_create();
    let heap = made.ok().and(heap)?;
    crate::made::at("heap of placed buffers", heap_size);
    crate::hostmem::heap_of_pieces(kind.place(), heap_size);
    crate::residency::set_heap(
        device,
        &heap,
        if kind == Kind::Card { crate::residency::Priority::Critical } else { crate::residency::Priority::Low },
    );
    crate::host::name(&heap, || "a heap of placed buffers".into());
    let mut free = BTreeMap::new();
    if heap_size > len {
        free.insert(len, heap_size - len);
    }
    Some(Heap { heap, size: heap_size, free, free_bytes: heap_size - len, emptied_at: None })
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. A heap it leaves empty is noted as
/// empty now, and the kind's empty heaps are let go of by [`release_plan`]: the cushion, then a
/// second one past [`COOLDOWN`].
fn put_back(kind: usize, heap: usize, mut at: u64, mut len: u64) {
    let released = {
        let mut pools = pools();
        let pool = &mut pools[kind];
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free_bytes += len;
        if let Some((&before, &n)) = h.free.range(..at).next_back()
            && before + n == at
        {
            h.free.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = h.free.get(&(at + len)) {
            h.free.remove(&(at + len));
            len += n;
        }
        h.free.insert(at, len);
        let now = std::time::Instant::now();
        if h.empty() {
            h.emptied_at.get_or_insert(now);
        }
        release_now(pool, Kind::of(kind), now, tight())
    };
    release_heaps(kind, released);
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = size.max(1).next_multiple_of(STEP);
    if len > most(kind) {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > most(kind) {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::{COOLDOWN, Kind, STEP, TIGHT_COOLDOWN, cooldown, cooldown_tight, cushion, cushion_tight, fullest, most,
                not_zeroed_on, parse_vram_tight, release_plan, release_plan_keeping, size};
    use std::time::{Duration, Instant};

    #[test]
    fn not_zeroed_is_off_only_for_zero_false_off_or_no() {
        use std::ffi::OsStr;
        for off in ["0", "false", "FALSE", "off", " no ", "\t0\r\n"] {
            assert!(!not_zeroed_on(Some(OsStr::new(off))), "{off:?} turns it off");
        }
        for on in ["", "1", "on", "yes", "true", "0.5", "noise"] {
            assert!(not_zeroed_on(Some(OsStr::new(on))), "{on:?} leaves it on");
        }
        assert!(not_zeroed_on(None));
    }

    /// [`release_plan`] with the card's cushion and cooldown (the rules every
    /// kind but upload memory keeps).
    fn plan(heaps: impl IntoIterator<Item = (bool, Option<Instant>)>, now: Instant) -> Vec<usize> {
        release_plan(heaps, now, cushion(Kind::Card), cooldown(Kind::Card))
    }

    #[test]
    fn a_kind_gets_a_heap_sized_for_it() {
        // (a frame's card and upload buffers in 32 MiB heaps, read-back's 51-54 MB in 16 MiB
        // ones, so a few of them do not pin a heap's worth empty)
        assert_eq!(size(Kind::Card), 32 << 20);
        assert_eq!(size(Kind::Upload), 32 << 20);
        assert_eq!(size(Kind::ReadBack), 16 << 20);
        assert_eq!(size(Kind::Shared), 32 << 20);
        // (a piece may fill its whole heap, and a heap is whole pieces)
        for kind in [Kind::Card, Kind::Upload, Kind::ReadBack, Kind::Shared] {
            assert_eq!(most(kind), size(kind));
            assert_eq!(size(kind) % STEP, 0);
        }
        // (the 128 MiB heaps of before are gone)
        assert!(size(Kind::Card) < 128 << 20);
    }

    #[test]
    fn the_fullest_heap_is_cut_from_first() {
        // (a heap with pieces in it has fewer free bytes than an empty one, whose free bytes
        // are all of it: the empty cushion is left for the next buffer)
        let partial = size(Kind::Card) - STEP;
        assert_eq!(fullest([(partial, 3usize), (size(Kind::Card), 7)].into_iter()), Some(3));
        assert_eq!(fullest([(size(Kind::Card), 7), (partial, 3)].into_iter()), Some(3));
        // (the fullest of three)
        assert_eq!(fullest([(30 << 20, 0usize), (8 << 20, 1), (20 << 20, 2)].into_iter()), Some(1));
        assert_eq!(fullest(std::iter::empty::<(u64, usize)>()), None);
    }

    #[test]
    fn one_empty_heap_stays_as_the_cushion_however_long_it_is_idle() {
        let t0 = Instant::now();
        assert_eq!(plan([(true, Some(t0))], t0 + COOLDOWN * 10), []);
        assert_eq!(plan([(true, None)], t0), []);
    }

    #[test]
    fn a_second_empty_heap_goes_only_once_it_has_been_idle_for_the_cooldown() {
        let t0 = Instant::now();
        // (long enough to ride a lull in a drive, not just one frame's boundary)
        assert!(COOLDOWN >= Duration::from_secs(15));
        let heaps = [(true, Some(t0)), (true, Some(t0 + Duration::from_millis(500)))];
        // (just emptied: the second stays, so a buffer made and let go each frame makes no heap)
        assert_eq!(plan(heaps, t0 + Duration::from_millis(900)), []);
        // (a ten second lull in a drive keeps it too: the heap to make it again would cost more
        // than the bytes it holds)
        assert_eq!(plan(heaps, t0 + Duration::from_secs(10)), []);
        // (past the cooldown of the older one: it goes, the newer stays as the cushion)
        assert_eq!(plan(heaps, t0 + COOLDOWN), [0]);
        // (exactly at the cooldown)
        assert_eq!(plan([(true, Some(t0)), (true, Some(t0))], t0 + COOLDOWN), [0]);
    }

    #[test]
    fn a_burst_past_two_empty_heaps_gives_the_excess_up_at_once() {
        let t0 = Instant::now();
        let t = |ms| Some(t0 + Duration::from_millis(ms));
        // (three, just emptied: the oldest goes at once, the two newest stay)
        assert_eq!(plan([(true, t(2)), (true, t(0)), (true, t(1))], t0 + Duration::from_millis(3)), [1]);
        // (four: the two oldest go, the two newest stay)
        assert_eq!(
            plan([(true, t(3)), (true, t(1)), (true, t(0)), (true, t(2))], t0 + Duration::from_millis(4)),
            [2, 1]
        );
        // (and the second of those two ages out afterwards)
        assert_eq!(
            plan([(true, t(3)), (true, t(1)), (true, t(0)), (true, t(2))], t0 + COOLDOWN + Duration::from_millis(3)),
            [2, 1, 3]
        );
    }

    #[test]
    fn a_heap_with_a_piece_in_it_is_never_let_go_of() {
        let t0 = Instant::now();
        // (the first is the oldest, but holds a piece: only the two empty ones are judged)
        assert_eq!(plan([(false, Some(t0)), (true, Some(t0)), (true, Some(t0))], t0 + COOLDOWN), [1]);
        assert_eq!(plan([(false, None), (false, None)], t0 + COOLDOWN * 10), []);
        // (one taken again has no clock on it: it is the newest, and kept)
        assert_eq!(plan([(true, Some(t0)), (false, None)], t0 + COOLDOWN * 10), []);
    }

    /// Upload heaps are PC RAM only, so their cushion is four heaps (128 MiB)
    /// and their cooldown a minute: the texture events' 32 MiB arenas roll
    /// over two to four times in a fast drive and must find an already-made
    /// heap instead of a `CreateHeap` the driver serialises. Card memory is
    /// untouched: one heap, a second for fifteen seconds after it empties.
    #[test]
    fn upload_heaps_keep_a_bigger_cushion_and_card_heaps_do_not() {
        assert_eq!((cushion(Kind::Card), cooldown(Kind::Card)), (2, COOLDOWN));
        assert_eq!(COOLDOWN, Duration::from_secs(15));
        assert_eq!((cushion(Kind::Upload), cooldown(Kind::Upload)), (4, Duration::from_secs(60)));
        for kind in [Kind::ReadBack, Kind::Shared] {
            assert_eq!((cushion(kind), cooldown(kind)), (2, COOLDOWN));
        }
    }

    #[test]
    fn card_heaps_trim_past_two_while_four_upload_heaps_stay() {        let t0 = Instant::now();
        let now = t0 + Duration::from_millis(50);
        let four = |n: usize| -> Vec<(bool, Option<Instant>)> {
            (0..n).map(|i| (true, Some(t0 + Duration::from_millis(i as u64)))).collect()
        };
        // (card: the two oldest of four go at once)
        assert_eq!(plan(four(4), now), [0, 1]);
        // (upload: four are the cushion, so none goes)
        assert_eq!(release_plan(four(4), now, cushion(Kind::Upload), cooldown(Kind::Upload)), Vec::<usize>::new());
        // (a fifth: only the oldest goes, the four newest stay)
        assert_eq!(release_plan(four(5), now, cushion(Kind::Upload), cooldown(Kind::Upload)), [0]);
    }

    #[test]
    fn the_upload_cushion_shrinks_only_after_a_minute() {
        let t0 = Instant::now();
        let two = [(true, Some(t0)), (true, Some(t0))];
        assert_eq!(
            release_plan(two, t0 + Duration::from_secs(15), cushion(Kind::Upload), cooldown(Kind::Upload)),
            Vec::<usize>::new(),
            "the card's 15 s cooldown does not trim an upload heap"
        );
        assert_eq!(
            release_plan(two, t0 + Duration::from_secs(59), cushion(Kind::Upload), cooldown(Kind::Upload)),
            Vec::<usize>::new()
        );
        assert_eq!(
            release_plan(two, t0 + Duration::from_secs(60), cushion(Kind::Upload), cooldown(Kind::Upload)),
            [0]
        );
    }

    /// Concurrent sub-heap takes wait on the single flight and share the one
    /// heap made, instead of calling `CreateHeap` once each (the 12-heap
    /// thundering herd). A whole-heap take does not wait: it is one caller's.
    #[test]
    fn concurrent_sub_heap_takes_share_one_new_heap() {
        use crate::singleflight::{Attempt, run};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Condvar, Mutex};

        const HEAP: u64 = 4096;
        const PIECE: u64 = 256;

        #[derive(Default)]
        struct Fake {
            making: bool,
            /// Bytes free in the heap made; `0` before one is made.
            free: u64,
            /// Where the next piece comes from (a stand-in for the number).
            next: u64,
        }

        let state = Mutex::new(Fake::default());
        let ready = Condvar::new();
        let makes = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..8 {
                let (state, ready, makes) = (&state, &ready, &makes);
                handles.push(scope.spawn(move || {
                    run(
                        state,
                        ready,
                        PIECE < HEAP,
                        |s: &Fake| s.making,
                        |s: &mut Fake, m: bool| s.making = m,
                        |s: &mut Fake, made: Option<()>| {
                            if made.is_some() {
                                s.free = HEAP;
                            }
                            if s.free < PIECE {
                                return Attempt::Need(());
                            }
                            s.free -= PIECE;
                            let at = s.next;
                            s.next += PIECE;
                            Attempt::Ready(at)
                        },
                        |()| {
                            makes.fetch_add(1, Ordering::SeqCst);
                            // (a driver creation takes a while)
                            std::thread::sleep(Duration::from_millis(5));
                            Some(())
                        },
                    )
                    .expect("a piece")
                }));
            }
            let mut cuts: Vec<u64> = handles.into_iter().map(|h| h.join().expect("no panic")).collect();
            cuts.sort_unstable();
            assert_eq!(makes.load(Ordering::SeqCst), 1, "one heap made for eight takes");
            assert_eq!(cuts, (0..8).map(|i| i * PIECE).collect::<Vec<_>>(), "distinct pieces of it");
        });
    }

    /// `LARP_VRAM_TIGHT`: `1`/`on`/`true`/`yes`, and off for anything else.
    #[test]
    fn the_vram_tight_switch_is_off_unless_it_is_asked_for() {
        for on in [Some("1"), Some("on"), Some("TRUE"), Some(" yes ")] {
            assert!(parse_vram_tight(on), "{on:?} is on");
        }
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("no"), Some("2")] {
            assert!(!parse_vram_tight(off), "{off:?} is off");
        }
    }

    /// Under pressure only the card's kind thins: one spare, five seconds.
    /// Upload memory keeps its four heaps and its minute (the texture events'
    /// arenas), and read-back and shared memory keep two and fifteen seconds.
    #[test]
    fn only_the_cards_heaps_thin_under_pressure() {
        assert_eq!((cushion_tight(Kind::Card), cooldown_tight(Kind::Card)), (1, Duration::from_secs(5)));
        assert_eq!((cushion_tight(Kind::Upload), cooldown_tight(Kind::Upload)), (4, Duration::from_secs(60)));
        for kind in [Kind::ReadBack, Kind::Shared] {
            assert_eq!((cushion_tight(kind), cooldown_tight(kind)), (2, COOLDOWN));
        }
        // (the floor below which a heap would be made and released every frame)
        assert_eq!(TIGHT_COOLDOWN, Duration::from_secs(5));
        assert!(cooldown_tight(Kind::Card) >= TIGHT_COOLDOWN);
    }

    /// Three empty card heaps just emptied: two go at once (one spare stays),
    /// and the spare goes after five seconds, not fifteen.
    #[test]
    fn tight_card_heaps_trim_to_one_spare_after_five_seconds() {
        let t0 = Instant::now();
        let t = |ms| Some(t0 + Duration::from_millis(ms));
        let three = [(true, t(0)), (true, t(1)), (true, t(2))];
        let tight = |heaps: &[(bool, Option<Instant>)], now: Instant| {
            // (the policy `release_now` takes under pressure: even the last spare goes)
            release_plan_keeping(heaps.to_vec(), now, cushion_tight(Kind::Card), cooldown_tight(Kind::Card), false)
        };
        assert_eq!(tight(&three, t0 + Duration::from_millis(3)), [0, 1]);
        // (five seconds after the spare emptied, it goes too: no heap is left
        // empty on the card's budget)
        assert_eq!(tight(&three, t0 + Duration::from_millis(5_003)), [0, 1, 2]);
        // (the same three at the normal cushion: only the oldest goes)
        assert_eq!(plan(three, t0 + Duration::from_millis(3)), [0]);
    }
}
