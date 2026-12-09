//! Upload memory for bytes the CPU sends to buffers in the card's memory.
//! A user cuts a piece of `n` bytes, writes the bytes into it, and queues a
//! copy out of it; the submission that takes the copy marks the piece taken
//! by its number. Pieces are cut from arenas of [`ARENA`] bytes, and an arena
//! is cut from again once nothing waits in it and the highest submission
//! that took a piece of it has finished. A piece of more than
//! [`ARENA_PIECE_MOST`] bytes is an upload buffer of its own, which the
//! caller retires once its copy is on a queue.
//!
//! Each user keeps its own [`Staging`] behind its own lock (the buffer
//! objects' uploads, `crate::shadow`; the fed heap, `crate::heapfeed`): the
//! arenas are written only under it.
//!
//! The lock protects the arenas; the host's call that makes upload memory is
//! made with no lock held, since the submitting thread waits for the users'
//! locks. So [`Staging::cut`] never makes memory: where no arena has room
//! and none is free, or the piece is a buffer of its own, it says what is
//! wanted ([`Want`]). The user lets its lock go, has it made
//! ([`Want::make`]), takes the lock again and cuts the piece from what was
//! made ([`Staging::cut_with`]). An arena made by a thread that another
//! thread's arena overtook meanwhile is a spare. Idle spares go back
//! after the load ([`Staging::trim`]).
//!
//! What the users keep for it: a piece's bytes are read and its copy queued
//! in one section of the user's lock, the cut included, so that a later
//! copy holds later bytes whichever threads make them.

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

/// Bytes of an upload arena.
const ARENA: u64 = 16 << 20;
/// An upload of more than this gets a buffer of its own.
const ARENA_PIECE_MOST: u64 = 4 << 20;
const IDLE_MS: u64 = 5_000;
/// How long a spare arena stands idle before it goes back once the large-upload pool is on: the
/// arenas are kept warm so a burst never waits for a WDDM `CreateCommittedResource` again
/// (`arena_alloc_max_us` was 19-32 ms with the 5 s trim).
const WARM_IDLE_MS: u64 = 30_000;
/// How long an unused buffer of the large-upload pool stands before it goes back.
const LARGE_IDLE_MS: u64 = 30_000;
/// Maximum single upload buffer retained in the large-upload pool (32 MiB).
const LARGE_PIECE_MAX: u64 = 32 << 20;
/// Hard per-`Staging` cap on retained large-upload bytes (64 MiB — safe for 8 GB GPUs / 32 GB RAM).
const LARGE_POOL_CAP_BYTES: u64 = 64 << 20;
/// Maximum pooled large-upload buffers per `Staging` instance.
const LARGE_POOL_CAP_COUNT: usize = 4;
/// Keep at least this many arenas warm (1 current + 1 ready spare) while the pool is on.
const MIN_WARM_ARENAS: usize = 2;
/// High-bit tag in `Piece::arena` distinguishing a `large_pool` slot from a regular `arenas` slot.
const LARGE_TAG: usize = 1usize << (usize::BITS - 1);

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

/// One arena of upload memory.
struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    /// Bytes cut since it was last (re)started.
    used: u64,
    usage: Usage,
}

/// One retained large-upload buffer (its own committed upload resource, cut whole or in part
/// once at a time: `offset` is always `0`).
struct LargeEntry {
    buffer: ID3D12Resource,
    data: *mut u8,
    cap: u64,
    usage: Usage,
}

#[derive(Default)]
struct Usage {
    /// Pieces cut and not yet taken by a submission.
    waiting: u32,
    /// The highest submission that took a piece of it: it is used again
    /// once that one has finished and nothing waits in it.
    sent_in: u64,
    idle_since: Option<u64>,
}

impl Usage {
    fn reusable(&self, finished: u64) -> bool {
        self.waiting == 0 && self.sent_in <= finished
    }

    fn expired(&mut self, finished: u64, now: u64, idle_ms: u64) -> bool {
        self.reusable(finished) && now.saturating_sub(*self.idle_since.get_or_insert(now)) >= idle_ms
    }
}

/// A user's arenas.
pub(crate) struct Staging {
    // Keep indices stable while queued pieces still refer to them.
    arenas: Vec<Option<Arena>>,
    /// Retained large-upload buffers, best-fit from [`Staging::cut`] while
    /// [`crate::perf_flags::opt_staging_large_pool`] is on. Indices stay stable (slots are only
    /// emptied) since queued pieces name them (`LARGE_TAG | index`).
    large_pool: Vec<Option<LargeEntry>>,
    /// Bytes retained in `large_pool` (bounded by [`LARGE_POOL_CAP_BYTES`]).
    large_pool_bytes: u64,
    /// The arena pieces are cut from now.
    current: Option<usize>,
    /// Piece alignment in bytes (16 for general buffers, 512 for placed texture footprints).
    align: u64,
    /// The name its arenas are given on the host.
    name: &'static str,
    /// Told of every upload buffer made: whether an arena, and its bytes.
    made: fn(bool, u64),
}

// SAFETY: the arenas' mappings are written only by the holder of the
// `Staging` (each user keeps it behind its own lock); D3D12 objects are
// free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `made`: told of each upload buffer made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging {
            arenas: Vec::new(),
            large_pool: Vec::new(),
            large_pool_bytes: 0,
            current: None,
            align: 16,
            name,
            made,
        }
    }

    /// As [`Staging::new`], aligning each arena piece to `align` bytes (a power of two).
    pub(crate) const fn new_aligned(name: &'static str, made: fn(bool, u64), align: u64) -> Staging {
        Staging {
            arenas: Vec::new(),
            large_pool: Vec::new(),
            large_pool_bytes: 0,
            current: None,
            align,
            name,
            made,
        }
    }

    /// Upload memory for `len` bytes: from an arena, or a buffer of its own
    /// over [`ARENA_PIECE_MOST`]. Makes nothing: where that takes upload
    /// memory not yet made, what is wanted, which the caller makes with its
    /// lock let go and cuts from with [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let (name, made) = (self.name, self.made);
        let want = |own| Want { len, own, name, made };
        if len > ARENA_PIECE_MOST {
            if crate::perf_flags::opt_staging_large_pool() && len <= LARGE_PIECE_MAX {
                let n = len.max(1);
                let finished = crate::host::finished();
                let pick = best_fit_large(
                    self.large_pool.iter().enumerate().filter_map(|(i, slot)| {
                        slot.as_ref().map(|e| (i, e.cap, e.usage.reusable(finished)))
                    }),
                    n,
                );
                if let Some(idx) = pick {
                    let e = self.large_pool[idx].as_mut().unwrap();
                    e.usage.waiting += 1;
                    e.usage.idle_since = None;
                    crate::xray_deep::record_staging_cut(n, false);
                    crate::xray_deep::record_staging_pool_hit(e.cap);
                    // SAFETY: the whole entry is one piece (`offset` 0, its sole user).
                    return Ok(Piece {
                        buffer: e.buffer.clone(),
                        offset: 0,
                        data: e.data,
                        arena: Some(LARGE_TAG | idx),
                    });
                }
            }
            return Err(want(true));
        }
        let piece = len.max(1).next_multiple_of(self.align);
        let mut wrapped = false;
        if !self.has_room(piece) {
            let finished = crate::host::finished();
            let free = self
                .arenas
                .iter()
                .position(|a| a.as_ref().is_some_and(|a| a.usage.reusable(finished)));
            let Some(i) = free else {
                return Err(want(false));
            };
            self.arenas[i].as_mut().unwrap().used = 0;
            self.current = Some(i);
            wrapped = true;
        }
        crate::xray_deep::record_staging_cut(piece, wrapped);
        Ok(self.cut_current(piece))
    }

    /// Upload memory for `len` bytes from `made` (a [`Want`]'s, made with
    /// no lock held): a buffer of its own is the piece; an arena is added
    /// to the arenas, becomes the current one if that has no room for the
    /// piece, and the piece is cut from the current one. `Err(made)`, with
    /// nothing changed, where `made` cannot hold the piece (an arena for a
    /// piece over [`ARENA_PIECE_MOST`], a buffer of its own shorter than
    /// `len`): never for the `len` of the [`Want`] it was made for. The
    /// caller drops it with its lock let go.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            if crate::perf_flags::opt_staging_large_pool() && made.len <= LARGE_PIECE_MAX {
                let live = self.large_pool.iter().filter(|s| s.is_some()).count();
                if live < LARGE_POOL_CAP_COUNT
                    && self.large_pool_bytes.saturating_add(made.len) <= LARGE_POOL_CAP_BYTES
                {
                    let entry = LargeEntry {
                        buffer: made.buffer.clone(),
                        data: made.data,
                        cap: made.len,
                        usage: Usage { waiting: 1, sent_in: 0, idle_since: None },
                    };
                    let idx = self.large_pool.iter().position(Option::is_none).unwrap_or(self.large_pool.len());
                    if idx == self.large_pool.len() {
                        self.large_pool.push(Some(entry));
                    } else {
                        self.large_pool[idx] = Some(entry);
                    }
                    self.large_pool_bytes += made.len;
                    self.note_large_pool();
                    return Ok(Piece {
                        buffer: made.buffer,
                        offset: 0,
                        data: made.data,
                        arena: Some(LARGE_TAG | idx),
                    });
                }
            }
            return Ok(Piece { buffer: made.buffer, offset: 0, data: made.data, arena: None });
        }
        if len > ARENA_PIECE_MOST {
            return Err(made);
        }
        let arena = Some(Arena { buffer: made.buffer, data: made.data, used: 0, usage: Usage::default() });
        let i = self.arenas.iter().position(Option::is_none).unwrap_or(self.arenas.len());
        if i == self.arenas.len() {
            self.arenas.push(arena);
        } else {
            self.arenas[i] = arena;
        }
        let piece = len.max(1).next_multiple_of(self.align);
        if !self.has_room(piece) {
            self.current = Some(i);
        }
        Ok(self.cut_current(piece))
    }

    /// [`Staging::cut_with`] of `made` where there is some and it holds the
    /// piece, else [`Staging::cut`]. What of `made` is not used stays in it,
    /// for the caller to drop with its lock let go.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok(piece)) => Ok(piece),
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    fn has_room(&self, piece: u64) -> bool {
        self.current.is_some_and(|i| self.arenas[i].as_ref().unwrap().used + piece <= ARENA)
    }

    /// A piece of `piece` bytes (on 16) from the current arena, which has
    /// room for it.
    fn cut_current(&mut self, piece: u64) -> Piece {
        let i = self.current.expect("an arena with room is current");
        let a = self.arenas[i].as_mut().unwrap();
        let at = a.used;
        a.used += piece;
        a.usage.waiting += 1;
        a.usage.idle_since = None;
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Piece { buffer: a.buffer.clone(), offset: at, data: unsafe { a.data.add(at as usize) }, arena: Some(i) }
    }

    /// A piece cut from arena `arena` (a [`Piece`]'s) is taken by
    /// submission `number`: the arena is used again once that one has
    /// finished. Nothing for a buffer of its own.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        let Some(tok) = arena else { return };
        let usage = if tok & LARGE_TAG != 0 {
            match self.large_pool.get_mut(tok & !LARGE_TAG).and_then(Option::as_mut) {
                Some(e) => &mut e.usage,
                None => return,
            }
        } else {
            match self.arenas.get_mut(tok).and_then(Option::as_mut) {
                Some(a) => &mut a.usage,
                None => return,
            }
        };
        usage.waiting = usage.waiting.saturating_sub(1);
        usage.sent_in = usage.sent_in.max(number);
    }

    /// Tells the profiler how much the large-upload pool retains (a gauge, not a delta).
    fn note_large_pool(&self) {
        let live = self.large_pool.iter().filter(|s| s.is_some()).count() as u64;
        crate::xray_deep::set_staging_pool_live(self.large_pool_bytes, live);
    }

    /// Takes spare arenas no upload has used for a while. Keep the current
    /// arena ready for the next cut. The caller drops the returned buffers
    /// outside its lock.
    pub(crate) fn trim(&mut self, finished: u64, now: u64) -> Vec<ID3D12Resource> {
        let pool = crate::perf_flags::opt_staging_large_pool();
        let idle_ms = if pool { WARM_IDLE_MS } else { IDLE_MS };
        let mut released = Vec::new();
        let mut live = self.arenas.iter().filter(|s| s.is_some()).count();
        for (i, slot) in self.arenas.iter_mut().enumerate() {
            if Some(i) == self.current {
                continue;
            }
            // Keep the warm floor (current + a spare) while the pool is on.
            if keeps_warm_floor(pool, live) {
                break;
            }
            if slot.as_mut().is_some_and(|a| a.usage.expired(finished, now, idle_ms)) {
                released.push(slot.take().unwrap().buffer);
                live -= 1;
            }
        }
        if pool {
            let mut gone = 0u64;
            for slot in &mut self.large_pool {
                let expired =
                    slot.as_mut().is_some_and(|e| e.usage.expired(finished, now, LARGE_IDLE_MS));
                if expired {
                    let e = slot.take().unwrap();
                    self.large_pool_bytes = self.large_pool_bytes.saturating_sub(e.cap);
                    gone += 1;
                    released.push(e.buffer);
                }
            }
            if gone > 0 {
                crate::xray_deep::record_staging_pool_release(gone);
                self.note_large_pool();
            }
        }
        released
    }
}

/// The slot of the best reusable large-pool entry for `piece` bytes: the smallest capacity that
/// holds it and is at most twice it, so a 5 MiB upload never pins a 32 MiB buffer. `caps` yields
/// `(index, capacity, reusable)` for the live entries.
fn best_fit_large(caps: impl Iterator<Item = (usize, u64, bool)>, piece: u64) -> Option<usize> {
    caps.filter(|&(_, cap, reusable)| {
        reusable && cap >= piece && cap <= piece.saturating_mul(2)
    })
    .min_by_key(|&(_, cap, _)| cap)
    .map(|(i, _, _)| i)
}

/// Whether `live` arenas are at or under the warm floor: with the large-upload pool on, no spare
/// goes back while the current arena and its ready spare are all that are left.
fn keeps_warm_floor(pool: bool, live: usize) -> bool {
    pool && live <= MIN_WARM_ARENAS
}

/// Upload memory a [`Staging::cut`] wants made: an arena, or a buffer of
/// its own of `len` bytes.
pub(crate) struct Want {
    len: u64,
    own: bool,
    name: &'static str,
    made: fn(bool, u64),
}

impl Want {
    /// Makes it on the host, with no lock of the user's held (the host's
    /// call may wait). `None` if the host made no upload buffer.
    pub(crate) fn make(self) -> Option<Made> {
        let host = host()?;
        let bytes = if self.own { self.len } else { ARENA };
        let started = crate::xray_deep::enabled().then(std::time::Instant::now);
        let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, bytes)?;
        if let Some(t) = started {
            crate::xray_deep::record_staging_alloc(self.own, bytes, t.elapsed().as_micros() as u64);
        }
        if !self.own {
            let name = self.name;
            crate::host::name(&buffer, || name.into());
        }
        (self.made)(!self.own, bytes);
        Some(Made { buffer, data, own: self.own, len: bytes })
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made {
    buffer: ID3D12Resource,
    data: *mut u8,
    own: bool,
    len: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spare_waits_for_every_piece_and_its_last_submission() {
        let mut usage = Usage { waiting: 1, sent_in: 12, idle_since: None };
        assert!(!usage.expired(12, 0, IDLE_MS));
        assert!(!usage.expired(12, IDLE_MS, IDLE_MS));
        usage.waiting = 0;
        usage.sent_in = 14;
        assert!(!usage.expired(13, 2 * IDLE_MS, IDLE_MS));
        let idle_since = 3 * IDLE_MS;
        assert!(!usage.expired(14, idle_since, IDLE_MS));
        assert!(!usage.expired(14, idle_since + IDLE_MS - 1, IDLE_MS));
        assert!(usage.expired(14, idle_since + IDLE_MS, IDLE_MS));
    }

    #[test]
    fn large_pool_best_fit_respects_2x_overfit_and_reusability() {
        let caps = [(0, 8u64 << 20, true), (1, 32 << 20, true), (2, 64 << 20, false)];
        // A 5 MiB request takes the 8 MiB buffer (and never the 32 MiB one: > 2x).
        assert_eq!(best_fit_large(caps.into_iter(), 5 << 20), Some(0));
        // 11 MiB fits in neither the 8 MiB nor a 2x-of-11 MiB (22 MiB) window.
        assert_eq!(best_fit_large(caps.into_iter(), 11 << 20), None);
        // 20 MiB takes the 32 MiB buffer (<= 40 MiB).
        assert_eq!(best_fit_large(caps.into_iter(), 20 << 20), Some(1));
        // An entry in use is never picked, even when it is the only fit.
        let busy = [(0, 8u64 << 20, false)];
        assert_eq!(best_fit_large(busy.into_iter(), 4 << 20), None);
        // Smallest fitting capacity wins among several.
        let many = [(0, 32u64 << 20, true), (1, 8 << 20, true), (2, 16 << 20, true)];
        assert_eq!(best_fit_large(many.into_iter(), 6 << 20), Some(1));
    }

    #[test]
    fn warm_arena_floor_retains_two_arenas_under_trim() {
        // The floor is expressed by `keeps_warm_floor`: with the pool on, trim stops while the
        // current arena and its ready spare are all that are left.
        assert!(keeps_warm_floor(true, 0));
        assert!(keeps_warm_floor(true, 1));
        assert!(keeps_warm_floor(true, 2));
        assert!(!keeps_warm_floor(true, 3));
        // With the pool off, the legacy path sheds every idle spare.
        assert!(!keeps_warm_floor(false, 0));
        assert!(!keeps_warm_floor(false, 2));
        // Nothing to trim, nothing released.
        let mut staging = Staging::new("test upload", |_, _| {});
        assert!(staging.trim(0, WARM_IDLE_MS * 10).is_empty());
        // The tag split never collides with a regular arena index.
        assert_eq!(LARGE_TAG & 0xff, 0);
        assert_ne!(LARGE_TAG, 0);
    }

    #[test]
    fn large_tag_round_trips_distinct_from_arena_indices() {
        for idx in [0usize, 1, 3, LARGE_POOL_CAP_COUNT - 1] {
            let tok = LARGE_TAG | idx;
            assert_ne!(tok & LARGE_TAG, 0);
            assert_eq!(tok & !LARGE_TAG, idx);
            // A regular arena index is never read as a large-pool slot.
            assert_eq!(idx & LARGE_TAG, 0);
        }
    }

    #[test]
    fn large_pool_cap_bounds_memory_and_evicts_after_idle() {
        // The cap is the stricter of the two bounds; the 32 MiB maximum piece means two
        // entries always fit, and four 32 MiB pieces never do.
        assert!(LARGE_POOL_CAP_COUNT as u64 * LARGE_PIECE_MAX > LARGE_POOL_CAP_BYTES);
        assert_eq!(LARGE_POOL_CAP_BYTES / LARGE_PIECE_MAX, 2);
        // Idle expiry uses its own (30 s) window and the same reusability rule.
        let mut usage = Usage { waiting: 0, sent_in: 3, idle_since: None };
        // Not finished yet: never expired, and the idle clock does not start.
        assert!(!usage.expired(2, 10 * LARGE_IDLE_MS, LARGE_IDLE_MS));
        assert!(!usage.expired(3, 0, LARGE_IDLE_MS), "the idle clock starts now");
        assert!(!usage.expired(3, LARGE_IDLE_MS - 1, LARGE_IDLE_MS));
        assert!(usage.expired(3, LARGE_IDLE_MS, LARGE_IDLE_MS));
        assert!(WARM_IDLE_MS > IDLE_MS);
    }

    #[test]
    fn alignment_is_preserved_in_staging_config() {
        let default = Staging::new("default", |_, _| {});
        assert_eq!(default.align, 16);
        let aligned = Staging::new_aligned("textures", |_, _| {}, 512);
        assert_eq!(aligned.align, 512);
        assert_eq!(1u64.max(1).next_multiple_of(aligned.align), 512);
        assert_eq!(513u64.max(1).next_multiple_of(aligned.align), 1024);
    }

    #[test]
    #[ignore = "requires D3D12 upload buffers"]
    fn trimming_a_spare_preserves_the_indices_of_queued_uploads() {
        let mut staging = Staging::new("test upload", |_, _| {});
        let make = || Want { len: ARENA_PIECE_MOST, own: false, name: "test upload", made: |_, _| {} }.make().unwrap();
        let first = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        for _ in 1..ARENA / ARENA_PIECE_MOST {
            let piece = staging.cut(ARENA_PIECE_MOST).ok().unwrap();
            staging.taken(piece.arena, 7);
        }
        let active = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(first.arena, Some(0));
        assert_eq!(active.arena, Some(1));

        assert!(staging.trim(7, IDLE_MS).is_empty());
        staging.taken(first.arena, 8);
        assert!(staging.trim(7, IDLE_MS * 2).is_empty());
        assert!(staging.trim(8, IDLE_MS * 3).is_empty());
        let released = staging.trim(8, IDLE_MS * 4);
        assert_eq!(released.as_slice(), &[first.buffer]);
        assert!(staging.arenas[0].is_none());
        staging.taken(active.arena, 9);
        let _ = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(staging.arenas.len(), 2);
        assert_eq!(staging.arenas[1].as_ref().unwrap().usage.sent_in, 9);
    }
}
