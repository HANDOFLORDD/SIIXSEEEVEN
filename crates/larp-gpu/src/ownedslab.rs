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

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap,
};

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
/// The largest copy placed: one heap holds 16 of them at least.
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;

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

/// A copy's place: kept with the copy, it counts the copy's bytes as alive
/// and its heap as kept until the copy is let go.
pub(crate) struct Placed {
    book: Arc<Book>,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.book.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

/// Where in a heap whose next free offset is `next` a buffer of `size`
/// bytes goes (the offset, and the next free one after it); `None` if it
/// does not fit.
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= HEAP).then_some((at, end))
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

/// The heap placed in now, and its next free offset.
struct Now<H> {
    heap: H,
    next: u64,
    book: Arc<Book>,
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests).
struct Slabs<H> {
    counts: &'static Counts,
    now: Option<Now<H>>,
    /// A heap made by a `place` that lost a race for `now`: the next one that
    /// rolls it over takes this instead of making another. Counted in
    /// `counts.kept` from the moment it is made (its `Book` travels with it),
    /// so the accounting stands whatever happens to it.
    spare: Option<(H, Arc<Book>)>,
}

impl<H: Clone> Slabs<H> {
    /// A place in the heap placed in now, or in the spare a raced `place`
    /// left: `None` where a heap must be made first (the caller makes it with
    /// no lock held and calls [`Slabs::install`]).
    ///
    /// The heap placed in now is let go here (the copies in it hold it) when
    /// it does not hold the copy: its `Book` goes with the last of them.
    fn cut(&mut self, bytes: u64) -> Option<(H, u64, Placed)> {
        let counts = self.counts;
        if let Some(n) = self.now.as_mut()
            && let Some((at, end)) = fit(n.next, bytes)
        {
            n.next = end;
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: n.book.clone(),
                bytes,
            };
            return Some((n.heap.clone(), at, placed));
        }
        self.now = None;
        let (heap, book) = self.spare.take()?;
        let (at, end) = fit(0, bytes)?;
        counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: book.clone(),
            bytes,
        };
        self.now = Some(Now {
            heap: heap.clone(),
            next: end,
            book,
        });
        Some((heap, at, placed))
    }

    /// Whether a heap may be made for a copy of `bytes` with the copies alive
    /// and the heaps kept as they are.
    fn may_make(&self, bytes: u64) -> bool {
        may_grow(self.counts.live.load(Relaxed), self.counts.kept.load(Relaxed), bytes)
    }

    /// Installs a heap made with the lock let go (`made`: the heap and its
    /// already-counted `Book`) and cuts `bytes`: from the heap placed in now
    /// where another `place` installed one while this made its own (the made
    /// heap waits in `spare`, or is the leftover if `spare` is taken), else
    /// from the made heap at offset 0. The leftover, if any, is dropped by
    /// the caller **outside** the lock.
    fn install(&mut self, made: (H, Arc<Book>), bytes: u64) -> ((H, u64, Placed), Option<(H, Arc<Book>)>) {
        let counts = self.counts;
        let raced = match self.now.as_mut() {
            Some(now) => fit(now.next, bytes).map(|(at, end)| {
                now.next = end;
                (at, end)
            }),
            None => None,
        };
        if let Some((at, _end)) = raced {
            let now = self.now.as_ref().expect("a heap placed in now");
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: now.book.clone(),
                bytes,
            };
            let cut = (now.heap.clone(), at, placed);
            if self.spare.is_none() {
                self.spare = Some(made);
                return (cut, None);
            }
            return (cut, Some(made));
        }
        let (heap, book) = made;
        let (at, end) = fit(0, bytes).expect("the largest copy fits a fresh heap");
        counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: book.clone(),
            bytes,
        };
        let cut = (heap.clone(), at, placed);
        self.now = Some(Now { heap, next: end, book });
        (cut, None)
    }
}

/// A heap made by `make`, counted as kept from now until its `Book` goes
/// (installed in a heap table, waited in a `spare`, or dropped).
fn made<H: Clone>(counts: &'static Counts, make: impl FnOnce() -> Option<H>) -> Option<(H, Arc<Book>)> {
    let heap = make()?;
    counts.kept.fetch_add(HEAP, Relaxed);
    Some((heap, Arc::new(Book { counts })))
}

static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs {
    counts: &COUNTS,
    now: None,
    spare: None,
});

fn slabs() -> std::sync::MutexGuard<'static, Slabs<ID3D12Heap>> {
    SLABS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A heap and an offset in it, never placed before, for a buffer of
/// `size` bytes, and the place to keep with the copy; `None` for a copy to
/// commit on its own.
///
/// The 16 MiB `CreateHeap` runs with **no lock held**: a slab rollover, which
/// a burst of short-lived copies makes mid-frame, no longer stalls every
/// other recording thread's `place` for a WDDM allocation. A thread that
/// loses the race for `now` leaves its heap as the spare, and the next
/// rollover takes it.
pub(crate) fn place(size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    if size == 0 || size > LARGEST {
        return None;
    }
    let bytes = size.next_multiple_of(ALIGN);
    {
        let mut slabs = slabs();
        if let Some(cut) = slabs.cut(bytes) {
            return Some(cut);
        }
        if !slabs.may_make(bytes) {
            return None;
        }
    }
    let made = made(&COUNTS, make)?;
    let mut slabs = slabs();
    let (cut, leftover) = slabs.install(made, bytes);
    drop(slabs);
    // (A heap nothing took goes here, with no lock held.)
    drop(leftover);
    Some(cut)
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
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    crate::spiketrace::record_heap_create();
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(error = ?made.err(), "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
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

    /// [`place`] without the lock: the same three steps, for a `Slabs` the
    /// test owns.
    fn place_in<H: Clone>(slabs: &mut Slabs<H>, size: u64, make: impl FnOnce() -> Option<H>) -> Option<(H, u64, Placed)> {
        if size == 0 || size > LARGEST {
            return None;
        }
        let bytes = size.next_multiple_of(ALIGN);
        if let Some(cut) = slabs.cut(bytes) {
            return Some(cut);
        }
        if !slabs.may_make(bytes) {
            return None;
        }
        let made = made(slabs.counts, make)?;
        let (cut, leftover) = slabs.install(made, bytes);
        drop(leftover);
        Some(cut)
    }
    fn counts() -> &'static Counts {
        Box::leak(Box::default())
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
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
            spare: None,
        };
        let a = place_in(&mut slabs, 1, || Some(1)).unwrap();
        let b = place_in(&mut slabs, ALIGN + 1, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!(
            (c.live.load(Relaxed), c.kept.load(Relaxed)),
            (3 * ALIGN, HEAP)
        );
        assert!(place_in(&mut slabs, LARGEST + 1, || unreachable!()).is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        // The heap placed in now is still kept.
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.now = None;
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    /// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), and checks after each that the heaps kept
    /// stay within twice the most copies alive so far, the slack and the
    /// heap being filled. Returns the copies placed, those left to commit,
    /// and the bytes of copies alive and of heaps kept at the end.
    fn churn(life: impl Fn(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
            spare: None,
        };
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match place_in(&mut slabs, ALIGN, || Some(n)) {
                Some((_, _, p)) => {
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
        // The copies of about two heaps alive at the end.
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }

    /// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
    /// within the bound, and every copy is placed or committed.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        let (placed, committed, _, _) = churn(|n| Some(n.wrapping_mul(2_654_435_761) % 100_000));
        assert_eq!(placed + committed, 200_000);
    }

    /// One copy in seven kept for good pins every heap: past the bound the
    /// rest are committed on their own, and the heaps kept stay within it.
    #[test]
    fn copies_kept_for_good_fall_back_to_their_own_buffers() {
        let (placed, committed, _, _) = churn(|n| (n % 7 != 0).then_some(300));
        assert!(
            placed > 0 && committed > 0,
            "placed {placed} committed {committed}"
        );
    }
    /// A `place` that made its heap while another thread installed `now`
    /// cuts from that heap and leaves its own as the spare, counted once; the
    /// next rollover takes the spare instead of making another.
    #[test]
    fn a_heap_made_against_a_raced_in_one_waits_as_the_spare() {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
            spare: None,
        };
        let first = place_in(&mut slabs, ALIGN, || Some(1)).unwrap();
        assert_eq!((first.0, first.1), (1, 0));
        // The race: this thread's `make` returned heap 2 while heap 1 is now.
        let made_heap = made(c, || Some(2)).unwrap();
        assert_eq!(c.kept.load(Relaxed), 2 * HEAP, "both heaps are live");
        let (cut, leftover) = slabs.install(made_heap, ALIGN);
        assert_eq!((cut.0, cut.1), (1, ALIGN), "cut from the heap installed in now");
        assert!(leftover.is_none(), "the made heap waits as the spare");
        assert!(slabs.spare.is_some());
        // Fill `now` to its end: the next copy has nowhere to go in it and
        // takes the spare (no `make` at all).
        let mut fillers = Vec::new();
        for _ in 0..15 {
            fillers.push(place_in(&mut slabs, LARGEST, || unreachable!("it fits in now")).unwrap());
        }
        assert_eq!(fillers.first().map(|f| f.1), Some(2 * ALIGN));
        // (15 MiB and the two 64 KiB lines placed: one more megabyte does not
        // fit in `now`.)
        let from_spare = place_in(&mut slabs, LARGEST, || unreachable!("the spare is taken")).unwrap();
        assert_eq!((from_spare.0, from_spare.1), (2, 0), "the spare became now");
        assert!(slabs.spare.is_none());
        assert_eq!(c.kept.load(Relaxed), 2 * HEAP);
        drop((first, from_spare, cut));
        drop(fillers);
        assert_eq!(c.live.load(Relaxed), 0, "live after the copies went");
        // (The first heap had no copy left when the spare took its place, so
        // it went with them; only the one placed in now is kept.)
        assert_eq!(c.kept.load(Relaxed), HEAP);
        assert_eq!(slabs.now.as_ref().map(|n| n.heap), Some(2));
    }

    /// A made heap nothing takes — the spare is already there — is the
    /// leftover, dropped by the caller outside the lock.
    #[test]
    fn a_second_raced_heap_is_left_over_and_given_back() {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
            spare: None,
        };
        let first = place_in(&mut slabs, ALIGN, || Some(1)).unwrap();
        let one = made(c, || Some(2)).unwrap();
        let _ = slabs.install(one, ALIGN);
        assert!(slabs.spare.is_some());
        let two = made(c, || Some(3)).unwrap();
        assert_eq!(c.kept.load(Relaxed), 3 * HEAP);
        let (cut, leftover) = slabs.install(two, ALIGN);
        assert_eq!(cut.0, 1, "still cut from now");
        let leftover = leftover.expect("the spare is taken: the heap is left over");
        assert_eq!(leftover.0, 3);
        drop(leftover);
        assert_eq!(c.kept.load(Relaxed), 2 * HEAP, "the leftover's bytes are given back");
        drop(first);
    }

    /// The spare is a live heap: dropping it gives its bytes back.
    #[test]
    fn a_spare_nothing_takes_is_given_back() {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
            spare: None,
        };
        slabs.spare = Some(made(c, || Some(1)).unwrap());
        assert_eq!(c.kept.load(Relaxed), HEAP, "a spare counts as kept");
        drop(slabs.spare.take());
        assert_eq!(c.kept.load(Relaxed), 0, "and gives its bytes back");
    }

    /// The cap is the kept heaps against the copies alive: a spare (kept,
    /// with no copy in it yet) counts with the rest.
    #[test]
    fn the_cap_counts_the_kept_heaps() {
        let c = counts();
        let slabs = Slabs::<u32> {
            counts: c,
            now: None,
            spare: None,
        };
        assert!(slabs.may_make(ALIGN), "a first heap has room");
        // (As if four heaps were live, one of them a spare.)
        c.kept.store(4 * HEAP, Relaxed);
        assert!(!slabs.may_make(ALIGN), "four kept heaps and nothing alive is past the bound");
        c.kept.store(0, Relaxed);
    }
}