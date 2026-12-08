//! Three-frame spike autopsy (`LARP_SPIKE_TRACE_MS`).
//!
//! When the variable holds a threshold in milliseconds (1 or more; `80` for
//! the 200-350 ms hitches, `40`-`50` for frame-to-frame micro-stutters) the
//! last three frames' counters are kept in memory, and a presented frame that
//! took at least that long logs the three of them (`N-2`, `N-1`, `N`) as one
//! `[SPIKE]` line each, oldest first, sharing a spike id. That is the
//! per-frame autopsy the five-second log lines cannot give: which of
//! preparing, submitting, waiting for the card, presenting, frame generation's
//! pacer, mips, copies, heap creation, draws or DirectStorage was high in the
//! frames around a hitch, beside the side work a micro-stutter comes from: the
//! frame gap itself, owned-slab ranges zeroed on the GPU, `DiscardResource`
//! and `ClearUnorderedAccessView*` calls, and the host command lists handed
//! to the queues.
//!
//! When the variable is unset, `0`, `off` or unreadable, or every frame stays
//! under the threshold, nothing is written and nothing is allocated: every
//! call site first checks [`enabled`], one relaxed load of an atomic that is
//! `false`, so the cost is a predicted-not-taken branch.
//!
//! The counters are this module's own ([`CPU_PREP_US`] and the rest), never
//! `SUBMISSION_US` or `PREPARING`: the frame-rate line and Tracy's plots
//! swap those to zero and must not see a frame's figures taken twice.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The threshold in milliseconds while tracing, `None` when off. Read once.
static THRESHOLD_MS: OnceLock<Option<u64>> = OnceLock::new();

/// `true` once a valid threshold was found: what every call site reads.
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Milliseconds a frame must take to be logged, `None` when off.
fn parse_threshold_ms(val: Option<&str>) -> Option<u64> {
    let raw = val?.trim();
    if raw.is_empty() {
        return None;
    }
    match raw.to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => return None,
        _ => {}
    }
    match raw.parse::<u64>() {
        Ok(ms) if ms >= 1 => Some(ms),
        _ => None,
    }
}

/// The configured threshold, reading `LARP_SPIKE_TRACE_MS` once.
///
/// The first call logs whether tracing is on, so a run's log says which
/// threshold its `[SPIKE]` lines (and none, if it was off) belong to.
pub(crate) fn threshold_ms() -> Option<u64> {
    *THRESHOLD_MS.get_or_init(|| {
        let parsed = parse_threshold_ms(std::env::var("LARP_SPIKE_TRACE_MS").ok().as_deref());
        if let Some(ms) = parsed {
            ACTIVE.store(true, Ordering::Relaxed);
            tracing::info!(
                threshold_ms = ms,
                "spike trace: logging 3-frame autopsies above threshold (LARP_SPIKE_TRACE_MS)"
            );
        }
        parsed
    })
}

/// `true` while spike tracing is on: check before taking a clock reading.
#[inline]
pub(crate) fn enabled() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// A frame's microseconds preparing submissions.
static CPU_PREP_US: AtomicU64 = AtomicU64::new(0);
/// A frame's microseconds handing lists to the D3D12 queues.
static SUBMIT_US: AtomicU64 = AtomicU64::new(0);
/// A frame's microseconds waiting for the card.
static GPU_WAIT_US: AtomicU64 = AtomicU64::new(0);
/// A frame's microseconds presenting.
static PRESENT_US: AtomicU64 = AtomicU64::new(0);
/// A frame's microseconds frame generation's pacer waited.
static FG_WAIT_US: AtomicU64 = AtomicU64::new(0);
/// A frame's microseconds landing mips.
static MIPS_US: AtomicU64 = AtomicU64::new(0);
/// A frame's bytes copied on the host.
static COPY_BYTES: AtomicU64 = AtomicU64::new(0);
/// A frame's lists handed to the copy queue.
static COPY_LISTS: AtomicU64 = AtomicU64::new(0);
/// A frame's heaps created.
static HEAP_CREATES: AtomicU64 = AtomicU64::new(0);

/// The copy-queue lists handed over since the start, monotonic (the frame's
/// figures are their difference, and `crate::submits` reads the total too).
pub(crate) fn copy_lists_total() -> u64 {
    COPY_LISTS.load(Ordering::Relaxed)
}

/// Adds `us` to the frame's preparing time.
#[inline]
pub(crate) fn record_cpu_prep_us(us: u64) {
    if ACTIVE.load(Ordering::Relaxed) {
        CPU_PREP_US.fetch_add(us, Ordering::Relaxed);
    }
}

/// Adds `us` to the frame's time handing lists to the queues.
#[inline]
pub(crate) fn record_submit_us(us: u64) {
    if ACTIVE.load(Ordering::Relaxed) {
        SUBMIT_US.fetch_add(us, Ordering::Relaxed);
    }
}

/// Adds `us` to the frame's time waiting for the card.
#[inline]
pub(crate) fn record_gpu_wait_us(us: u64) {
    if ACTIVE.load(Ordering::Relaxed) {
        GPU_WAIT_US.fetch_add(us, Ordering::Relaxed);
    }
}

/// Adds `us` to the frame's presenting time.
#[inline]
pub(crate) fn record_present_us(us: u64) {
    if ACTIVE.load(Ordering::Relaxed) {
        PRESENT_US.fetch_add(us, Ordering::Relaxed);
    }
}

/// Adds `us` to the frame's time in frame generation's pacer.
#[inline]
pub(crate) fn record_fg_wait_us(us: u64) {
    if ACTIVE.load(Ordering::Relaxed) {
        FG_WAIT_US.fetch_add(us, Ordering::Relaxed);
    }
}

/// Adds `us` to the frame's time landing mips.
#[inline]
pub(crate) fn record_mips_us(us: u64) {
    if ACTIVE.load(Ordering::Relaxed) {
        MIPS_US.fetch_add(us, Ordering::Relaxed);
    }
}

/// Adds `bytes` to the frame's copied bytes.
#[inline]
pub(crate) fn record_copy_bytes(bytes: u64) {
    if ACTIVE.load(Ordering::Relaxed) {
        COPY_BYTES.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Counts a list handed to the copy queue.
#[inline]
pub(crate) fn record_copy_list() {
    if ACTIVE.load(Ordering::Relaxed) {
        COPY_LISTS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Counts a heap created.
#[inline]
pub(crate) fn record_heap_create() {
    if ACTIVE.load(Ordering::Relaxed) {
        HEAP_CREATES.fetch_add(1, Ordering::Relaxed);
    }
}

/// One frame's figures: the message of its `[SPIKE]` line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FrameSnap {
    /// The title's frame index at its present.
    pub frame_idx: u64,
    /// The time between it and the frame before: the frame gap.
    pub total_us: u64,
    pub cpu_prep_us: u64,
    pub submit_us: u64,
    pub gpu_wait_us: u64,
    pub present_us: u64,
    pub fg_wait_us: u64,
    pub mips_us: u64,
    pub copy_bytes: u64,
    pub copy_lists: u64,
    pub heap_creates: u64,
    /// Draws in the frame.
    pub draws: u64,
    /// DirectStorage requests waiting or running when the frame was counted.
    pub dstorage: u64,
    /// Owned-slab ranges reused and zeroed on the GPU in the frame, and their
    /// bytes.
    pub slab_zeros: u64,
    pub slab_zero_bytes: u64,
    /// `DiscardResource` calls recorded in the frame.
    pub discard_calls: u64,
    /// `ClearUnorderedAccessView*` calls recorded in the frame.
    pub clear_uav_calls: u64,
    /// Host command lists handed to a queue in the frame.
    pub host_lists: u64,
}

/// The nine accumulators' monotonic totals and the draws counted, as they
/// were when the last frame started.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Totals {
    cpu_prep_us: u64,
    submit_us: u64,
    gpu_wait_us: u64,
    present_us: u64,
    fg_wait_us: u64,
    mips_us: u64,
    copy_bytes: u64,
    copy_lists: u64,
    heap_creates: u64,
    draws: u64,
    slab_zeros: u64,
    slab_zero_bytes: u64,
    discard_calls: u64,
    clear_uav_calls: u64,
    host_lists: u64,
}

impl Totals {
    /// The counters as they are now, with `draws` the title's draw count.
    fn read(draws: u64) -> Totals {
        let (slab_zeros, slab_zero_bytes) = crate::ownedslab::zero_totals();
        Totals {
            cpu_prep_us: CPU_PREP_US.load(Ordering::Relaxed),
            submit_us: SUBMIT_US.load(Ordering::Relaxed),
            gpu_wait_us: GPU_WAIT_US.load(Ordering::Relaxed),
            present_us: PRESENT_US.load(Ordering::Relaxed),
            fg_wait_us: FG_WAIT_US.load(Ordering::Relaxed),
            mips_us: MIPS_US.load(Ordering::Relaxed),
            copy_bytes: COPY_BYTES.load(Ordering::Relaxed),
            copy_lists: COPY_LISTS.load(Ordering::Relaxed),
            heap_creates: HEAP_CREATES.load(Ordering::Relaxed),
            draws,
            slab_zeros,
            slab_zero_bytes,
            discard_calls: crate::list::discard_calls(),
            clear_uav_calls: crate::list::clear_uav_calls(),
            host_lists: crate::submits::totals().host_lists,
        }
    }

    /// This frame's figures: each counter less what the frame before had.
    fn since(&self, now: Totals, frame_idx: u64, total_us: u64) -> FrameSnap {
        FrameSnap {
            frame_idx,
            total_us,
            cpu_prep_us: now.cpu_prep_us.saturating_sub(self.cpu_prep_us),
            submit_us: now.submit_us.saturating_sub(self.submit_us),
            gpu_wait_us: now.gpu_wait_us.saturating_sub(self.gpu_wait_us),
            present_us: now.present_us.saturating_sub(self.present_us),
            fg_wait_us: now.fg_wait_us.saturating_sub(self.fg_wait_us),
            mips_us: now.mips_us.saturating_sub(self.mips_us),
            copy_bytes: now.copy_bytes.saturating_sub(self.copy_bytes),
            copy_lists: now.copy_lists.saturating_sub(self.copy_lists),
            heap_creates: now.heap_creates.saturating_sub(self.heap_creates),
            draws: now.draws.saturating_sub(self.draws),
            dstorage: larp_core::DSTORAGE_PENDING.load(Ordering::Relaxed) as u64,
            slab_zeros: now.slab_zeros.saturating_sub(self.slab_zeros),
            slab_zero_bytes: now.slab_zero_bytes.saturating_sub(self.slab_zero_bytes),
            discard_calls: now.discard_calls.saturating_sub(self.discard_calls),
            clear_uav_calls: now.clear_uav_calls.saturating_sub(self.clear_uav_calls),
            host_lists: now.host_lists.saturating_sub(self.host_lists),
        }
    }
}

/// `[SPIKE]` line for `frame` as `role` (`N-2`, `N-1` or `N`) of spike `id`.
///
/// The exact shape `parse-bench.ps1` reads:
/// `[SPIKE] id=<n> role=<N-2|N-1|N> frame_idx=<n> total_ms=<f> … dstorage=<n>`.
/// The figures of the micro-stutter work follow `dstorage`: the frame gap,
/// the owned-slab ranges zeroed on the GPU, the discard and clear calls and
/// the host lists handed out (keys added after the ones above, so an older
/// reader still matches its prefix).
fn format_spike_line(id: u64, role: &str, frame: &FrameSnap) -> String {
    format!(
        "[SPIKE] id={id} role={role} frame_idx={} total_ms={:.1} cpu_prep_ms={:.1} submit_ms={:.1} \
         gpu_wait_ms={:.1} present_ms={:.1} fg_wait_ms={:.1} mips_ms={:.1} copy_mb={:.2} copy_lists={} \
         heap_creates={} draws={} dstorage={} frame_gap_ms={:.1} slab_zeros={} slab_zero_kib={:.1} \
         discard_calls={} clear_uav_calls={} host_lists={}",
        frame.frame_idx,
        frame.total_us as f64 / 1e3,
        frame.cpu_prep_us as f64 / 1e3,
        frame.submit_us as f64 / 1e3,
        frame.gpu_wait_us as f64 / 1e3,
        frame.present_us as f64 / 1e3,
        frame.fg_wait_us as f64 / 1e3,
        frame.mips_us as f64 / 1e3,
        frame.copy_bytes as f64 / 1e6,
        frame.copy_lists,
        frame.heap_creates,
        frame.draws,
        frame.dstorage,
        frame.total_us as f64 / 1e3,
        frame.slab_zeros,
        frame.slab_zero_bytes as f64 / 1024.0,
        frame.discard_calls,
        frame.clear_uav_calls,
        frame.host_lists,
    )
}

/// The last three frames' figures (`N-2`, `N-1`, `N`), and the id the next
/// spike takes.
#[derive(Debug)]
pub(crate) struct SpikeRing {
    prev: Totals,
    ring: [Option<FrameSnap>; 3],
    /// Where the next frame goes.
    next_slot: usize,
    spike_seq: u64,
}

impl SpikeRing {
    /// A ring starting from the counters as they are now, so the first
    /// frame's figures are only its own.
    pub(crate) fn new() -> SpikeRing {
        SpikeRing { prev: Totals::read(0), ring: [None; 3], next_slot: 0, spike_seq: 0 }
    }

    /// Pushes `frame` into the ring; when it passed `threshold_ms`, the
    /// `[SPIKE]` lines of the three frames, oldest first (`N-2`, `N-1`, `N`).
    ///
    /// Pure but for the ring's own state, so the ordering (a spike on the
    /// first or second frame logs only the frames there were), the id bump
    /// and the exact deltas are pinned by unit tests.
    fn push_and_check(&mut self, frame: FrameSnap, threshold_ms: u64) -> Option<Vec<String>> {
        self.ring[self.next_slot] = Some(frame);
        let newest = self.next_slot;
        self.next_slot = (self.next_slot + 1) % 3;
        if frame.total_us < threshold_ms.saturating_mul(1000) {
            return None;
        }
        self.spike_seq += 1;
        let mut lines = Vec::with_capacity(3);
        for back in (0..3).rev() {
            let Some(snap) = self.ring[(newest + 3 - back) % 3] else { continue };
            let role = match back {
                0 => "N",
                1 => "N-1",
                _ => "N-2",
            };
            lines.push(format_spike_line(self.spike_seq, role, &snap));
        }
        Some(lines)
    }

    /// Counts a presented frame: `frame_idx` from the title, `total_us`
    /// since the frame before, `drawn_total` the title's draw count.
    ///
    /// Only called with [`enabled`] true (the caller checks, so a run without
    /// `LARP_SPIKE_TRACE_MS` never reaches the clock readings or the loads).
    pub(crate) fn on_frame(&mut self, frame_idx: u64, total_us: u64, drawn_total: u64) {
        let Some(threshold) = threshold_ms() else { return };
        let now = Totals::read(drawn_total);
        let frame = self.prev.since(now, frame_idx, total_us);
        self.prev = now;
        if let Some(lines) = self.push_and_check(frame, threshold) {
            for line in lines {
                tracing::warn!(target: "larp_gpu::spike", "{line}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame with `total_ms` and the given figures, the rest zero.
    fn frame(idx: u64, total_us: u64, heap_creates: u64, draws: u64) -> FrameSnap {
        FrameSnap { frame_idx: idx, total_us, heap_creates, draws, ..FrameSnap::default() }
    }

    #[test]
    fn threshold_parses_only_a_positive_number() {
        assert_eq!(parse_threshold_ms(None), None);
        assert_eq!(parse_threshold_ms(Some("")), None);
        assert_eq!(parse_threshold_ms(Some("   ")), None);
        assert_eq!(parse_threshold_ms(Some("0")), None);
        assert_eq!(parse_threshold_ms(Some("off")), None);
        assert_eq!(parse_threshold_ms(Some("OFF")), None);
        assert_eq!(parse_threshold_ms(Some("false")), None);
        assert_eq!(parse_threshold_ms(Some("abc")), None);
        assert_eq!(parse_threshold_ms(Some("-80")), None);
        assert_eq!(parse_threshold_ms(Some("80")), Some(80));
        assert_eq!(parse_threshold_ms(Some(" 100 ")), Some(100));
        assert_eq!(parse_threshold_ms(Some("1")), Some(1));
    }

    #[test]
    fn a_smooth_frame_emits_nothing() {
        let mut ring = SpikeRing::new();
        assert_eq!(ring.push_and_check(frame(1, 16_000, 0, 7000), 80), None);
        assert_eq!(ring.push_and_check(frame(2, 17_000, 0, 7000), 80), None);
        assert_eq!(ring.push_and_check(frame(3, 79_999, 0, 7000), 80), None);
        assert_eq!(ring.spike_seq, 0);
    }

    #[test]
    fn a_spike_emits_n_minus_two_then_minus_one_then_n() {
        let mut ring = SpikeRing::new();
        assert_eq!(ring.push_and_check(frame(41, 16_000, 0, 7000), 80), None);
        assert_eq!(ring.push_and_check(frame(42, 17_000, 1, 7000), 80), None);
        let lines = ring.push_and_check(frame(43, 210_000, 3, 6900), 80).expect("a spike");
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("role=N-2") && lines[0].contains("frame_idx=41"), "{}", lines[0]);
        assert!(lines[1].contains("role=N-1") && lines[1].contains("frame_idx=42"), "{}", lines[1]);
        assert!(lines[2].contains("role=N") && lines[2].contains("frame_idx=43"), "{}", lines[2]);
        assert_eq!(ring.spike_seq, 1);
    }

    #[test]
    fn an_early_spike_logs_only_the_frames_there_were() {
        let mut ring = SpikeRing::new();
        let lines = ring.push_and_check(frame(1, 200_000, 1, 6000), 80).expect("a spike");
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("role=N") && lines[0].contains("frame_idx=1"), "{}", lines[0]);

        // A second spike on frame 2: N-1 (frame 1) then N (frame 2).
        let lines = ring.push_and_check(frame(2, 150_000, 0, 6000), 80).expect("a spike");
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("role=N-1") && lines[0].contains("frame_idx=1"), "{}", lines[0]);
        assert!(lines[1].contains("role=N") && lines[1].contains("frame_idx=2"), "{}", lines[1]);
        assert_eq!(ring.spike_seq, 2);
    }

    #[test]
    fn back_to_back_spikes_bump_the_id_and_keep_the_deltas_exact() {
        let mut prev = Totals::default();
        let one = Totals { cpu_prep_us: 1_000, submit_us: 200, gpu_wait_us: 3_000, draws: 100, ..Totals::default() };
        let two = Totals { cpu_prep_us: 9_000, submit_us: 900, gpu_wait_us: 40_000, draws: 250, ..Totals::default() };
        let first = prev.since(one, 1, 16_000);
        prev = one;
        let second = prev.since(two, 2, 90_000);
        assert_eq!(first.cpu_prep_us, 1_000);
        assert_eq!(first.gpu_wait_us, 3_000);
        assert_eq!(first.draws, 100);
        // The second frame's figures are its own, not the first's again.
        assert_eq!(second.cpu_prep_us, 8_000);
        assert_eq!(second.submit_us, 700);
        assert_eq!(second.gpu_wait_us, 37_000);
        assert_eq!(second.draws, 150);

        let mut ring = SpikeRing::new();
        assert_eq!(ring.push_and_check(first, 80), None);
        let lines = ring.push_and_check(second, 80).expect("a spike");
        assert_eq!(ring.spike_seq, 1);
        assert!(lines[1].contains("cpu_prep_ms=8.0"), "{}", lines[1]);
        // The frame after is smooth and the ring keeps rolling.
        assert_eq!(ring.push_and_check(frame(3, 16_000, 0, 250), 80), None);
        let lines = ring.push_and_check(frame(4, 120_000, 0, 250), 80).expect("a spike");
        assert_eq!(ring.spike_seq, 2);
        assert!(lines[0].contains("id=2") && lines[0].contains("role=N-2"), "{}", lines[0]);
        assert!(lines[0].contains("frame_idx=2"), "{}", lines[0]);
    }

    #[test]
    fn a_frame_with_no_figures_still_carries_the_previous_ring_positions() {
        let mut ring = SpikeRing::new();
        for idx in 1..=5 {
            let _ = ring.push_and_check(frame(idx, 16_000, 0, 7000), 80);
        }
        // After five frames the ring holds 3, 4, 5; a spike on 6 is 4, 5, 6.
        let lines = ring.push_and_check(frame(6, 300_000, 0, 7000), 80).expect("a spike");
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("frame_idx=4"), "{}", lines[0]);
        assert!(lines[1].contains("frame_idx=5"), "{}", lines[1]);
        assert!(lines[2].contains("frame_idx=6"), "{}", lines[2]);
    }

    #[test]
    fn the_line_matches_what_parse_bench_reads() {
        let snap = FrameSnap {
            frame_idx: 7_123,
            total_us: 214_640,
            cpu_prep_us: 41_230,
            submit_us: 2_500,
            gpu_wait_us: 61_000,
            present_us: 18_400,
            fg_wait_us: 33_000,
            mips_us: 4_200,
            copy_bytes: 12_345_678,
            copy_lists: 3,
            heap_creates: 2,
            draws: 6_842,
            dstorage: 11,
            slab_zeros: 5,
            slab_zero_bytes: 2_048,
            discard_calls: 7,
            clear_uav_calls: 4,
            host_lists: 9,
        };
        let line = format_spike_line(42, "N", &snap);
        assert!(regex_like_matches(&line), "line was: {line}");
    }

    /// The line checked against the shape `parse-bench.ps1` reads, without a
    /// regex crate: the exact prefix, the ordered keys and the decimal
    /// points.
    fn regex_like_matches(line: &str) -> bool {
        let expected = "[SPIKE] id=42 role=N frame_idx=7123 total_ms=214.6 cpu_prep_ms=41.2 submit_ms=2.5 \
                        gpu_wait_ms=61.0 present_ms=18.4 fg_wait_ms=33.0 mips_ms=4.2 copy_mb=12.35 copy_lists=3 \
                        heap_creates=2 draws=6842 dstorage=11 frame_gap_ms=214.6 slab_zeros=5 slab_zero_kib=2.0 \
                        discard_calls=7 clear_uav_calls=4 host_lists=9";
        let folded = line.split_whitespace().collect::<Vec<_>>().join(" ");
        folded == expected.split_whitespace().collect::<Vec<_>>().join(" ")
    }
}
