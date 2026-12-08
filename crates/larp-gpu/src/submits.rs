//! Why host command lists went to the queues, and how much side work they
//! carried (`LARP_CARD_TIMES`, `LARP_SPIKE_TRACE_MS`).
//!
//! A frame is not one submission: the title's lists go at its queue's submit
//! and at its present, and the layer's own work goes in lists of its own (the
//! mip handles' copies, texture uploads, the present's copy, ray-tracing
//! builds, readback objects' bytes up), each submission a chance to stall the
//! render thread or the card. The counters here say how many of each a second
//! (and a frame) carried, beside the side work the same submissions carry:
//! owned-slab ranges zeroed on the GPU, `DiscardResource` calls, `ClearUnorderedAccessView*`
//! calls and copy-queue lists. So a jitter A/B can tell "more submissions"
//! from "slower submissions".
//!
//! The counters are monotonic; [`report`] takes its own differences for one
//! line every five seconds (under `LARP_CARD_TIMES`) and the spike trace
//! takes its own per frame ([`totals`], through `crate::spiketrace`). Nothing
//! is touched in a run with both switches off: every recorder first reads
//! [`counting`], one `OnceLock<bool>`.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Why a submission of host lists (or a single list of the layer's) went out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// The title's own lists: its queue's submit, or its present.
    TitleBoundary = 0,
    /// The mip handles' copies (`Host::mips_send`).
    MipCopy = 1,
    /// A texture's upload from the title's events (`Host::texture_drain`).
    TextureUpload = 2,
    /// The present's copy, behind the title's lists.
    CopyBack = 3,
    /// A ray-tracing structure's build (`crate::rt`).
    RtBuild = 4,
    /// Readback objects' bytes up (`Host::small_and_heap_send`).
    Readback = 5,
    /// A compute-queue submission, and each group one submission is split
    /// into at a bottom-of-pipe write the card may wait for.
    ComputeSplit = 6,
    /// The layer's own looks (a capture, a pass record) and anything else.
    Other = 7,
}

impl Why {
    /// Every reason, in the order the line names them.
    pub(crate) const ALL: [Why; 8] = [
        Why::TitleBoundary,
        Why::MipCopy,
        Why::TextureUpload,
        Why::CopyBack,
        Why::RtBuild,
        Why::Readback,
        Why::ComputeSplit,
        Why::Other,
    ];

    /// The reason as the line writes it.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Why::TitleBoundary => "title_boundary",
            Why::MipCopy => "mip_copy",
            Why::TextureUpload => "texture_upload",
            Why::CopyBack => "copy_back",
            Why::RtBuild => "rt_build",
            Why::Readback => "readback",
            Why::ComputeSplit => "compute_split",
            Why::Other => "other",
        }
    }
}

/// Submissions by [`Why`], monotonic.
static SUBMISSIONS: [AtomicU64; 8] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Host command lists handed to a queue, monotonic.
static HOST_LISTS: AtomicU64 = AtomicU64::new(0);

/// Whether anything here is counted: `LARP_CARD_TIMES` or
/// `LARP_SPIKE_TRACE_MS` on. Read once; the spike trace's own switch is read
/// here too, so a run with only that one on counts as well.
#[inline]
pub(crate) fn counting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::cardzones::times() || crate::spiketrace::threshold_ms().is_some())
}

/// Counts one submission that went out for `why`.
#[inline]
pub(crate) fn record(why: Why) {
    if counting() {
        SUBMISSIONS[why as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// Counts `lists` host command lists in the submission just counted.
#[inline]
pub(crate) fn record_lists(lists: usize) {
    if lists > 0 && counting() {
        HOST_LISTS.fetch_add(lists as u64, Ordering::Relaxed);
    }
}

/// Counts a single list the layer sends on its own: one submission of one
/// list.
#[inline]
pub(crate) fn record_list(why: Why) {
    record(why);
    record_lists(1);
}

/// The counters as they are now, monotonic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Totals {
    /// Submissions by [`Why`], in its order.
    pub submissions: [u64; 8],
    /// Host command lists handed to a queue.
    pub host_lists: u64,
}

/// The counters, monotonic.
pub(crate) fn totals() -> Totals {
    Totals {
        submissions: std::array::from_fn(|i| SUBMISSIONS[i].load(Ordering::Relaxed)),
        host_lists: HOST_LISTS.load(Ordering::Relaxed),
    }
}

/// One window's figures, each a sum over its frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Figures {
    submissions: [u64; 8],
    lists: u64,
    copy_lists: u64,
    zero_ranges: u64,
    zero_bytes: u64,
    discards: u64,
    clears: u64,
}

/// [`Figures`] for one window: `over` the frames it covered. Pure, so the
/// division of every figure is pinned by a test.
fn line(figures: &Figures, over: f64) -> String {
    let over = over.max(1.0);
    let reasons: Vec<String> = Why::ALL
        .iter()
        .enumerate()
        .map(|(i, why)| format!("{} {:.1}", why.name(), figures.submissions[i] as f64 / over))
        .collect();
    format!(
        "{}; {:.1} host lists, {:.1} copy-queue lists; owned slab ranges zeroed on the GPU {:.1} ({:.3} MB); \
         DiscardResource {:.1}, ClearUnorderedAccessView {:.1}",
        reasons.join(", "),
        figures.lists as f64 / over,
        figures.copy_lists as f64 / over,
        figures.zero_ranges as f64 / over,
        figures.zero_bytes as f64 / 1e6 / over,
        figures.discards as f64 / over,
        figures.clears as f64 / over,
    )
}

/// The last line's reading and the figures summed since.
#[derive(Debug, Default)]
struct Window {
    last: Totals,
    last_zero: (u64, u64),
    last_discards: u64,
    last_clears: u64,
    last_copy_lists: u64,
    figures: Figures,
    frames: f64,
}

impl Window {
    /// A window starting from the counters as they are now.
    fn now() -> Window {
        Window {
            last: totals(),
            last_zero: crate::ownedslab::zero_totals(),
            last_discards: crate::list::discard_calls(),
            last_clears: crate::list::clear_uav_calls(),
            last_copy_lists: crate::spiketrace::copy_lists_total(),
            ..Window::default()
        }
    }
}

static WINDOW: Mutex<Option<(Window, std::time::Instant)>> = Mutex::new(None);

/// One line every five seconds (`LARP_CARD_TIMES`) saying why the host's
/// command lists went out and what side work they carried, per frame over
/// the frames presented since the line before, of which `frames` are this
/// call's.
pub(crate) fn report(frames: f64) {
    if !counting() || frames <= 0.0 {
        return;
    }
    let now = totals();
    let (zeros, zero_bytes) = crate::ownedslab::zero_totals();
    let discards = crate::list::discard_calls();
    let clears = crate::list::clear_uav_calls();
    let copy_lists = crate::spiketrace::copy_lists_total();
    let mut held = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let (window, since) = held.get_or_insert_with(|| (Window::now(), std::time::Instant::now()));
    window.frames += frames;
    for i in 0..Why::ALL.len() {
        window.figures.submissions[i] =
            window.figures.submissions[i].saturating_add(now.submissions[i].saturating_sub(window.last.submissions[i]));
    }
    window.figures.lists = window.figures.lists.saturating_add(now.host_lists.saturating_sub(window.last.host_lists));
    window.figures.copy_lists =
        window.figures.copy_lists.saturating_add(copy_lists.saturating_sub(window.last_copy_lists));
    window.figures.zero_ranges = window.figures.zero_ranges.saturating_add(zeros.saturating_sub(window.last_zero.0));
    window.figures.zero_bytes = window.figures.zero_bytes.saturating_add(zero_bytes.saturating_sub(window.last_zero.1));
    window.figures.discards = window.figures.discards.saturating_add(discards.saturating_sub(window.last_discards));
    window.figures.clears = window.figures.clears.saturating_add(clears.saturating_sub(window.last_clears));
    if since.elapsed() < std::time::Duration::from_secs(5) {
        return;
    }
    let (figures, over) = (window.figures, window.frames);
    *held = Some((Window::now(), std::time::Instant::now()));
    drop(held);
    tracing::info!(
        "why the host's command lists went out (LARP_CARD_TIMES), per frame over {:.0} frames: {}",
        over,
        line(&figures, over)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_reason_has_its_own_place_and_name() {
        for (i, why) in Why::ALL.iter().enumerate() {
            assert_eq!(*why as usize, i, "{why:?}");
        }
        let mut names: Vec<&str> = Why::ALL.iter().map(|w| w.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Why::ALL.len(), "every reason has a name of its own");
        assert_eq!(Why::TitleBoundary.name(), "title_boundary");
        assert_eq!(Why::ComputeSplit.name(), "compute_split");
    }

    #[test]
    fn the_line_divides_every_figure_by_the_frames_of_its_window() {
        let figures = Figures {
            submissions: [10, 5, 0, 4, 2, 30, 0, 1],
            lists: 51,
            copy_lists: 6,
            zero_ranges: 400,
            zero_bytes: 26_214_400,
            discards: 8,
            clears: 2,
        };
        let text = line(&figures, 100.0);
        for part in [
            "title_boundary 0.1",
            "mip_copy 0.1",
            "texture_upload 0.0",
            "copy_back 0.0",
            "rt_build 0.0",
            "readback 0.3",
            "compute_split 0.0",
            "other 0.0",
            "0.5 host lists",
            "0.1 copy-queue lists",
            "owned slab ranges zeroed on the GPU 4.0 (0.262 MB)",
            "DiscardResource 0.1",
            "ClearUnorderedAccessView 0.0",
        ] {
            assert!(text.contains(part), "{part} missing from {text}");
        }
        // (No frames: divided by one, so nothing is NaN or infinite.)
        assert!(line(&figures, 0.0).contains("title_boundary 10.0"));
    }
}
