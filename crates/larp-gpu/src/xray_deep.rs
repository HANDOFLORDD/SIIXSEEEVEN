//! X-Ray v3 deep runtime & GPU synchronization profiler (`LARP_XRAY_DEEP=1`).
//!
//! Strictly zero-overhead when disabled:
//! - Without `--features diagnostics`, every hook compiles down to an empty `#[inline(always)]` no-op.
//! - With `--features diagnostics` and `LARP_XRAY_DEEP` unset or `0`, every hook returns immediately
//!   after a single cached `OnceLock<bool>` check with zero D3D12 calls, zero allocations, and zero locks.
//! - With `--features diagnostics` and `LARP_XRAY_DEEP=1`, GPU barrier and copy-queue timestamps use
//!   pre-allocated fixed-capacity ring buffers and asynchronous readbacks on completed fences (never
//!   blocking mid-frame).
//!
//! Emits 9 structured `[XRAY_V3]` lines per 5-second `LARP_CARD_TIMES` window:
//! 1. `barriers`      — Per-site UAV / global NULL barrier GPU bubble breakdown (`rt.rs`, `host.rs`).
//! 2. `fence_waits`   — Per-wait cross-queue fence attribution by copy payload class (`host.rs`).
//! 3. `ecl_batch`     — `ExecuteCommandLists` batch-size histogram & solo-flush triggers (`host.rs`).
//! 4. `timeline`      — Unified QPC cross-queue timeline (Direct vs Copy vs Compute overlap & idle gaps).
//! 5. `staging_mips`  — Upload-ring arena churn & `LARP_MIP_MAX_BACKLOG_MB` safety-valve telemetry.
//! 6. `submit_stages` — Blind Spot #1: `Host::submit()` 17-stage CPU breakdown & lock contention.
//! 7. `drains_heaps`  — Blind Spot #2: Mid-submission `settle`/`relay_wait` drains & `CreateHeap` stalls.
//! 8. `write_watch`   — Blind Spot #3: `GetWriteWatch` kernel syscall cost & dirty-page volume.
//! 9. `descriptors`   — Blind Spot #4: `descriptor::remake`, `make_waiting`, and `CopyDescriptorsSimple` churn.

#[cfg(feature = "diagnostics")]
use std::collections::HashMap;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "diagnostics")]
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "diagnostics")]
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12CommandList, ID3D12Device, ID3D12GraphicsCommandList, ID3D12QueryHeap,
    ID3D12Resource,
};
#[cfg(feature = "diagnostics")]
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
#[cfg(feature = "diagnostics")]
use windows::core::{IUnknown, Interface};

/// Individual UAV / global pipeline flush barrier sites tracked by Probe 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum BarrierSite {
    RtPreBlasNull = 0,
    RtPreTlasNull = 1,
    RtPreMixedNull = 2,
    RtPostBlasNull = 3,
    RtPostTlasNull = 4,
    RtPostMixedNull = 5,
    RtWriteCopiesUav = 6,
    RtCopyUav = 7,
    RtPostSizesUav = 8,
    CardCompareNull = 9,
    OtherUav = 10,
}

#[cfg(feature = "diagnostics")]
const BARRIER_SITES: usize = 11;

#[cfg(feature = "diagnostics")]
const BARRIER_NAMES: [&str; BARRIER_SITES] = [
    "rt_pre_blas_null",
    "rt_pre_tlas_null",
    "rt_pre_mixed_null",
    "rt_post_blas_null",
    "rt_post_tlas_null",
    "rt_post_mixed_null",
    "rt_write_copies_uav",
    "rt_copy_uav",
    "rt_post_sizes_uav",
    "card_compare_null",
    "other_uav",
];

/// Exact trigger reason for an `ExecuteCommandLists` submission (Probe 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum EclTrigger {
    TitleBatch = 0,
    TitleSolo = 1,
    ComputeSplit = 2,
    MipCopy = 3,
    TexUpload = 4,
    ObjSend = 5,
    SmallOwned = 6,
    CopyQueue = 7,
    CardBefore = 8,
    RelayFetch = 9,
    RunOwn = 10,
    SyncSubmit = 11,
}

#[cfg(feature = "diagnostics")]
const ECL_TRIGGERS: usize = 12;

#[cfg(feature = "diagnostics")]
const ECL_TRIGGER_NAMES: [&str; ECL_TRIGGERS] = [
    "title_batch",
    "title_solo",
    "compute_split",
    "mip_copy",
    "tex_upload",
    "obj_send",
    "small_owned",
    "copy_queue",
    "card_before",
    "relay_fetch",
    "run_own",
    "sync_submit",
];

/// `CreateHeap` allocation sites tracked by Blind Spot #2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum HeapSite {
    TexHeap = 0,
    OwnedSlab = 1,
    PoolHeap = 2,
    CardMem = 3,
}

#[cfg(feature = "diagnostics")]
const HEAP_SITES: usize = 4;

#[cfg(feature = "diagnostics")]
const HEAP_SITE_NAMES: [&str; HEAP_SITES] = ["texheap", "ownedslab", "poolheap", "cardmem"];

/// Token returned by [`barrier_begin`] and consumed by [`barrier_end`].
#[derive(Clone, Copy)]
pub(crate) struct BarrierToken {
    #[cfg(feature = "diagnostics")]
    slot: u32,
}

/// Token returned by [`copy_ts_begin`] and consumed by [`copy_ts_end`].
#[derive(Clone, Copy)]
pub(crate) struct CopyTsToken {
    #[cfg(feature = "diagnostics")]
    slot: u32,
}

/// Parses the `LARP_XRAY_DEEP` toggle string (`1`, `true`, `yes`, `on` -> `true`; `0`, empty, `false` -> `false`).
#[cfg(any(feature = "diagnostics", test))]
fn parse_toggle(raw: &str) -> bool {
    let s = raw.trim();
    !s.is_empty() && !matches!(s.to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")
}

/// Whether X-Ray v3 deep instrumentation is active in this run.
#[inline(always)]
pub(crate) fn enabled() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("LARP_XRAY_DEEP").is_ok_and(|v| parse_toggle(&v)))
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        false
    }
}

/// Maps an `ExecuteCommandLists` batch length to one of 7 histogram buckets:
/// `0 -> 1`, `1 -> 2`, `2 -> 3..=4`, `3 -> 5..=8`, `4 -> 9..=16`, `5 -> 17..=32`, `6 -> 33+`.
#[cfg(any(feature = "diagnostics", test))]
#[inline]
fn batch_bucket(len: usize) -> usize {
    match len {
        0 | 1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        9..=16 => 4,
        17..=32 => 5,
        _ => 6,
    }
}

/// Merges overlapping `(start, end)` intervals (ignoring invalid or empty intervals) into
/// sorted, disjoint spans.
#[cfg(any(feature = "diagnostics", test))]
fn merge_intervals(mut spans: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    spans.retain(|&(a, b)| a.is_finite() && b.is_finite() && b > a);
    if spans.is_empty() {
        return spans;
    }
    spans.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(spans.len());
    for (s, e) in spans {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            if e > last.1 {
                last.1 = e;
            }
        } else {
            merged.push((s, e));
        }
    }
    merged
}

/// Total duration covered by a sorted, disjoint interval list.
#[cfg(any(feature = "diagnostics", test))]
fn total_span(spans: &[(f64, f64)]) -> f64 {
    spans.iter().map(|&(a, b)| (b - a).max(0.0)).sum()
}

/// Total overlap duration between two sorted, disjoint interval lists in `O(|a| + |b|)`.
#[cfg(any(feature = "diagnostics", test))]
fn overlap_span(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    let (mut i, mut j) = (0, 0);
    let mut sum = 0.0;
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if hi > lo {
            sum += hi - lo;
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    sum
}

/// Clamps sorted disjoint intervals to `[lo, hi]`.
#[cfg(any(feature = "diagnostics", test))]
fn clamp_intervals(spans: &[(f64, f64)], lo: f64, hi: f64) -> Vec<(f64, f64)> {
    if hi <= lo {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(spans.len());
    for &(a, b) in spans {
        let ca = a.max(lo);
        let cb = b.min(hi);
        if cb > ca {
            out.push((ca, cb));
        }
    }
    out
}

/// Converts a GPU timestamp tick to unified CPU QPC microseconds using `f64` math.
#[cfg(any(feature = "diagnostics", test))]
#[inline]
fn gpu_tick_to_qpc_us(tick: u64, cal_gpu: u64, cal_cpu: u64, gpu_hz: u64, qpc_hz: u64) -> f64 {
    if gpu_hz == 0 || qpc_hz == 0 {
        return 0.0;
    }
    let delta_s = (tick as i128 - cal_gpu as i128) as f64 / gpu_hz as f64;
    let base_s = cal_cpu as f64 / qpc_hz as f64;
    (base_s + delta_s) * 1e6
}

// ============================================================================
// Diagnostics implementation
// ============================================================================
#[cfg(feature = "diagnostics")]
mod imp {
    use super::*;

    const BARRIER_RING_CAP: usize = 8192;
    const COPY_RING_CAP: usize = 4096;
    const STALE_RECORDING_MS: u64 = 5000;

    #[inline]
    pub(super) fn fetch_max_relaxed(atom: &AtomicU64, val: u64) {
        let mut cur = atom.load(Ordering::Relaxed);
        while val > cur {
            match atom.compare_exchange_weak(cur, val, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
    }

    fn qpc_freq() -> u64 {
        static FREQ: OnceLock<u64> = OnceLock::new();
        *FREQ.get_or_init(|| {
            let mut f = 0i64;
            // SAFETY: plain Win32 query.
            unsafe {
                windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f);
            }
            f.max(1) as u64
        })
    }

    fn now_ms() -> u64 {
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
    }

    fn make_ts_pool(
        device: &ID3D12Device,
        heap_type: windows::Win32::Graphics::Direct3D12::D3D12_QUERY_HEAP_TYPE,
        slots: usize,
    ) -> Option<(ID3D12QueryHeap, ID3D12Resource, *const u64)> {
        let count = (slots * 2) as u32;
        let bytes = u64::from(count) * 8;
        let heap_desc = D3D12_QUERY_HEAP_DESC {
            Type: heap_type,
            Count: count,
            NodeMask: 0,
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: valid device & query heap descriptor.
        unsafe { device.CreateQueryHeap(&heap_desc, &mut heap).ok()? };
        let heap = heap?;

        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: valid readback buffer creation.
        unsafe {
            device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &buf_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .ok()?;
        }
        let readback = readback?;
        let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: persistently mapped readback buffer (`Map` with `None` range).
        unsafe { readback.Map(0, None, Some(&mut mapped)).ok()? };
        if mapped.is_null() {
            return None;
        }
        Some((heap, readback, mapped.cast::<u64>()))
    }

    // ---- Probe 1: Per-Site Barrier GPU Bubble Breakdown ----

    #[derive(Clone, Copy)]
    enum BarrierSlotState {
        Free,
        Recording { list_key: usize, at_ms: u64 },
        InFlight { fence: u64 },
    }

    #[derive(Clone, Copy)]
    struct BarrierSlot {
        site: u8,
        state: BarrierSlotState,
    }

    struct DirectBarrierPool {
        heap: ID3D12QueryHeap,
        readback: ID3D12Resource,
        mapped: *const u64,
        slots: Vec<BarrierSlot>,
        cursor: usize,
        by_list: HashMap<usize, Vec<u32>>,
    }

    // SAFETY: D3D12 query heap & persistently-mapped readback buffer accessed solely under `BARRIER_POOL` Mutex.
    unsafe impl Send for DirectBarrierPool {}

    static BARRIER_POOL: OnceLock<Option<Mutex<DirectBarrierPool>>> = OnceLock::new();
    static BARRIER_CALLS: [AtomicU64; BARRIER_SITES] = [const { AtomicU64::new(0) }; BARRIER_SITES];
    static BARRIER_SAMPLED: [AtomicU64; BARRIER_SITES] = [const { AtomicU64::new(0) }; BARRIER_SITES];
    static BARRIER_TICKS: [AtomicU64; BARRIER_SITES] = [const { AtomicU64::new(0) }; BARRIER_SITES];
    static BARRIER_MAX_TICKS: [AtomicU64; BARRIER_SITES] = [const { AtomicU64::new(0) }; BARRIER_SITES];
    static BARRIER_DROPPED: AtomicU64 = AtomicU64::new(0);

    fn barrier_pool() -> Option<&'static Mutex<DirectBarrierPool>> {
        BARRIER_POOL
            .get_or_init(|| {
                let host = crate::host::host()?;
                let (heap, readback, mapped) =
                    make_ts_pool(&host.device, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, BARRIER_RING_CAP)?;
                Some(Mutex::new(DirectBarrierPool {
                    heap,
                    readback,
                    mapped,
                    slots: vec![
                        BarrierSlot {
                            site: 0,
                            state: BarrierSlotState::Free,
                        };
                        BARRIER_RING_CAP
                    ],
                    cursor: 0,
                    by_list: HashMap::with_capacity(64),
                }))
            })
            .as_ref()
    }

    fn harvest_barrier_slot(pool: &mut DirectBarrierPool, idx: usize) {
        let slot = &mut pool.slots[idx];
        let site = slot.site as usize;
        // SAFETY: `idx < BARRIER_RING_CAP`, readback buffer holds `2 * BARRIER_RING_CAP` u64s,
        // and the submission's fence has completed on the GPU.
        let (t0, t1) = unsafe { (*pool.mapped.add(idx * 2), *pool.mapped.add(idx * 2 + 1)) };
        slot.state = BarrierSlotState::Free;
        if t1 >= t0 && site < BARRIER_SITES {
            let dt = t1 - t0;
            BARRIER_SAMPLED[site].fetch_add(1, Ordering::Relaxed);
            BARRIER_TICKS[site].fetch_add(dt, Ordering::Relaxed);
            fetch_max_relaxed(&BARRIER_MAX_TICKS[site], dt);
        }
    }

    pub(super) fn barrier_begin(list: &ID3D12GraphicsCommandList, site: BarrierSite) -> Option<BarrierToken> {
        let pool_mu = barrier_pool()?;
        let done = crate::host::host_if_initialized().map_or(0, |h| h.completed_fence(crate::queues::GRAPHICS));
        let now = now_ms();
        let list_key = list.cast::<IUnknown>().ok()?.as_raw() as usize;

        let mut pool = pool_mu.lock().unwrap_or_else(|e| e.into_inner());
        let mut chosen = None;
        for step in 0..16 {
            let idx = (pool.cursor + step) % BARRIER_RING_CAP;
            match pool.slots[idx].state {
                BarrierSlotState::Free => {
                    chosen = Some(idx);
                    break;
                }
                BarrierSlotState::InFlight { fence } if fence <= done => {
                    harvest_barrier_slot(&mut pool, idx);
                    chosen = Some(idx);
                    break;
                }
                BarrierSlotState::Recording { list_key: old_key, at_ms }
                    if now.saturating_sub(at_ms) > STALE_RECORDING_MS =>
                {
                    if let Some(v) = pool.by_list.get_mut(&old_key) {
                        v.retain(|&s| s as usize != idx);
                        if v.is_empty() {
                            pool.by_list.remove(&old_key);
                        }
                    }
                    pool.slots[idx].state = BarrierSlotState::Free;
                    chosen = Some(idx);
                    break;
                }
                _ => {}
            }
        }
        let Some(idx) = chosen else {
            BARRIER_DROPPED.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        pool.cursor = (idx + 1) % BARRIER_RING_CAP;
        pool.slots[idx] = BarrierSlot {
            site: site as u8,
            state: BarrierSlotState::Recording { list_key, at_ms: now },
        };
        pool.by_list.entry(list_key).or_default().push(idx as u32);
        // SAFETY: `list` is open; `pool.heap` lives for the process; `2 * idx < 2 * BARRIER_RING_CAP`.
        unsafe { list.EndQuery(&pool.heap, D3D12_QUERY_TYPE_TIMESTAMP, (idx * 2) as u32) };
        Some(BarrierToken { slot: idx as u32 })
    }

    pub(super) fn barrier_end(list: &ID3D12GraphicsCommandList, site: BarrierSite, token: Option<BarrierToken>) {
        BARRIER_CALLS[site as usize].fetch_add(1, Ordering::Relaxed);
        let Some(tok) = token else {
            return;
        };
        let Some(pool_mu) = barrier_pool() else {
            return;
        };
        let pool = pool_mu.lock().unwrap_or_else(|e| e.into_inner());
        let q0 = tok.slot * 2;
        // SAFETY: `list` is open; `pool.heap` and `pool.readback` are process-lifetime; slot bounds verified.
        unsafe {
            list.EndQuery(&pool.heap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 1);
            list.ResolveQueryData(&pool.heap, D3D12_QUERY_TYPE_TIMESTAMP, q0, 2, &pool.readback, u64::from(q0) * 8);
        }
    }

    pub(super) fn on_direct_submitted(lists: &[Option<ID3D12CommandList>], fence: u64) {
        let Some(pool_mu) = BARRIER_POOL.get().and_then(|o| o.as_ref()) else {
            return;
        };
        let mut pool = pool_mu.lock().unwrap_or_else(|e| e.into_inner());
        if pool.by_list.is_empty() {
            return;
        }
        for item in lists {
            let Some(cmd) = item else { continue };
            let Ok(unk) = cmd.cast::<IUnknown>() else { continue };
            let key = unk.as_raw() as usize;
            if let Some(slots) = pool.by_list.remove(&key) {
                for s in slots {
                    if let Some(slot) = pool.slots.get_mut(s as usize) {
                        slot.state = BarrierSlotState::InFlight { fence };
                    }
                }
            }
        }
    }

    pub(super) fn drain_barriers(done_gfx: u64) {
        let Some(pool_mu) = BARRIER_POOL.get().and_then(|o| o.as_ref()) else {
            return;
        };
        let mut pool = pool_mu.lock().unwrap_or_else(|e| e.into_inner());
        for idx in 0..BARRIER_RING_CAP {
            if let BarrierSlotState::InFlight { fence } = pool.slots[idx].state
                && fence <= done_gfx
            {
                harvest_barrier_slot(&mut pool, idx);
            }
        }
    }

    // ---- Probe 2: Per-Wait Cross-Queue Fence Attribution ----

    const COPY_PAYLOAD_CLASSES: usize = 5; // 0=heapfeed, 1=bufobj, 2=taken, 3=pieces, 4=mixed/none
    const COPY_PAYLOAD_NAMES: [&str; COPY_PAYLOAD_CLASSES] = ["heapfeed", "bufobj", "taken", "pieces", "mixed_none"];

    static PENDING_COPY_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static COPY_WAIT_TOTAL: AtomicU64 = AtomicU64::new(0);
    static COPY_WAIT_STALLED: AtomicU64 = AtomicU64::new(0);
    static COPY_WAIT_ALREADY: AtomicU64 = AtomicU64::new(0);
    static COPY_WAIT_CPU_US: AtomicU64 = AtomicU64::new(0);
    static COPY_WAIT_CLASS_STALLED: [AtomicU64; COPY_PAYLOAD_CLASSES] = [const { AtomicU64::new(0) }; COPY_PAYLOAD_CLASSES];
    static COPY_WAIT_CLASS_BYTES: [AtomicU64; COPY_PAYLOAD_CLASSES] = [const { AtomicU64::new(0) }; COPY_PAYLOAD_CLASSES];
    static COPY_GPU_BUBBLE_TICKS: AtomicU64 = AtomicU64::new(0);

    static CMP_ORDER_WAITS: AtomicU64 = AtomicU64::new(0);
    static CMP_ORDER_CPU_US: AtomicU64 = AtomicU64::new(0);

    // Cycle 16: early copy-queue kicks, interval-clipped disjoint copies, and the sparse
    // geometry-unmap waits that order them behind the copy queue.
    static COPY_EARLY_KICKS: AtomicU64 = AtomicU64::new(0);
    static COPY_EARLY_KICK_BYTES: AtomicU64 = AtomicU64::new(0);
    static COPY_EARLY_KICK_RUNS: AtomicU64 = AtomicU64::new(0);
    static COPY_CLIP_BATCHES: AtomicU64 = AtomicU64::new(0);
    static COPY_CLIP_IN: AtomicU64 = AtomicU64::new(0);
    static COPY_CLIP_OUT: AtomicU64 = AtomicU64::new(0);
    static COPY_CLIP_BYTES_IN: AtomicU64 = AtomicU64::new(0);
    static COPY_CLIP_BYTES_OUT: AtomicU64 = AtomicU64::new(0);
    static COPY_GEOM_UNMAP_WAITS: AtomicU64 = AtomicU64::new(0);

    pub(super) fn record_early_copy_kick(bytes: u64, runs: u64) {
        COPY_EARLY_KICKS.fetch_add(1, Ordering::Relaxed);
        COPY_EARLY_KICK_BYTES.fetch_add(bytes, Ordering::Relaxed);
        COPY_EARLY_KICK_RUNS.fetch_add(runs, Ordering::Relaxed);
    }

    pub(super) fn record_copy_clip(batch: usize, bytes_in: u64, out: usize, bytes_out: u64) {
        COPY_CLIP_IN.fetch_add(batch as u64, Ordering::Relaxed);
        COPY_CLIP_OUT.fetch_add(out as u64, Ordering::Relaxed);
        COPY_CLIP_BYTES_IN.fetch_add(bytes_in, Ordering::Relaxed);
        COPY_CLIP_BYTES_OUT.fetch_add(bytes_out, Ordering::Relaxed);
        if out != batch {
            COPY_CLIP_BATCHES.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn record_geometry_unmap_wait() {
        COPY_GEOM_UNMAP_WAITS.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn note_copy_payload(local_counts: &[u64; 8]) {
        // `local_counts` is `[count0, bytes0, count1, bytes1, count2, bytes2, count3, bytes3]`.
        for c in 0..4 {
            let bytes = local_counts[2 * c + 1];
            if bytes > 0 {
                PENDING_COPY_BYTES[c].fetch_add(bytes, Ordering::Relaxed);
            }
        }
    }

    pub(super) fn record_copy_wait(already_done: bool, cpu_us: u64) {
        COPY_WAIT_TOTAL.fetch_add(1, Ordering::Relaxed);
        COPY_WAIT_CPU_US.fetch_add(cpu_us, Ordering::Relaxed);
        let mut bytes = [0u64; 4];
        let mut total = 0u64;
        let mut dom_class = 4usize;
        let mut dom_bytes = 0u64;
        for c in 0..4 {
            bytes[c] = PENDING_COPY_BYTES[c].swap(0, Ordering::Relaxed);
            total += bytes[c];
            if bytes[c] > dom_bytes {
                dom_bytes = bytes[c];
                dom_class = c;
            }
        }
        if already_done {
            COPY_WAIT_ALREADY.fetch_add(1, Ordering::Relaxed);
        } else {
            COPY_WAIT_STALLED.fetch_add(1, Ordering::Relaxed);
            COPY_WAIT_CLASS_STALLED[dom_class].fetch_add(1, Ordering::Relaxed);
            if total > 0 {
                for c in 0..4 {
                    if bytes[c] > 0 {
                        COPY_WAIT_CLASS_BYTES[c].fetch_add(bytes[c], Ordering::Relaxed);
                    }
                }
            }
        }
    }

    pub(super) fn record_copy_wait_gpu_ticks(ticks: u64) {
        if ticks > 0 {
            COPY_GPU_BUBBLE_TICKS.fetch_add(ticks, Ordering::Relaxed);
        }
    }

    pub(super) fn record_compute_order_wait(cpu_us: u64) {
        CMP_ORDER_WAITS.fetch_add(1, Ordering::Relaxed);
        CMP_ORDER_CPU_US.fetch_add(cpu_us, Ordering::Relaxed);
    }

    // ---- Probe 3: ExecuteCommandLists Batch Size Histogram & Solo-Flush Triggers ----

    static ECL_TOTAL_CALLS: AtomicU64 = AtomicU64::new(0);
    static ECL_TOTAL_LISTS: AtomicU64 = AtomicU64::new(0);
    static ECL_CPU_US: AtomicU64 = AtomicU64::new(0);
    static ECL_HIST: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
    static ECL_SOLO: [AtomicU64; ECL_TRIGGERS] = [const { AtomicU64::new(0) }; ECL_TRIGGERS];

    pub(super) fn record_ecl(batch_len: usize, trigger: EclTrigger, cpu_us: u64) {
        let len = batch_len.max(1);
        ECL_TOTAL_CALLS.fetch_add(1, Ordering::Relaxed);
        ECL_TOTAL_LISTS.fetch_add(len as u64, Ordering::Relaxed);
        ECL_CPU_US.fetch_add(cpu_us, Ordering::Relaxed);
        ECL_HIST[batch_bucket(len)].fetch_add(1, Ordering::Relaxed);
        if len == 1 {
            ECL_SOLO[trigger as usize].fetch_add(1, Ordering::Relaxed);
        }
    }

    // ---- Probe 4: Unified Cross-Queue Timeline & Direct-Queue Idle Gaps ----

    #[derive(Clone, Copy)]
    enum CopySlotState {
        Free,
        InFlight { fence: u64 },
    }

    struct CopyTsPool {
        heap: ID3D12QueryHeap,
        readback: ID3D12Resource,
        mapped: *const u64,
        slots: Vec<CopySlotState>,
        cursor: usize,
    }

    // SAFETY: D3D12 query heap & readback buffer guarded exclusively by `COPY_TS_POOL` Mutex.
    unsafe impl Send for CopyTsPool {}

    static COPY_TS_POOL: OnceLock<Option<Mutex<CopyTsPool>>> = OnceLock::new();
    static COPY_TS_HW_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    #[derive(Default)]
    struct QueueCal {
        cal_gpu: u64,
        cal_cpu: u64,
        gpu_hz: u64,
    }

    struct TimelineState {
        cal: [QueueCal; 3], // 0=Direct, 1=Compute, 2=Copy
        spans: [Vec<(f64, f64)>; 3],
    }

    static TIMELINE: Mutex<TimelineState> = Mutex::new(TimelineState {
        cal: [
            QueueCal { cal_gpu: 0, cal_cpu: 0, gpu_hz: 0 },
            QueueCal { cal_gpu: 0, cal_cpu: 0, gpu_hz: 0 },
            QueueCal { cal_gpu: 0, cal_cpu: 0, gpu_hz: 0 },
        ],
        spans: [Vec::new(), Vec::new(), Vec::new()],
    });

    fn refresh_calibration(tl: &mut TimelineState) {
        let Some(host) = crate::host::host_if_initialized() else {
            return;
        };
        for q in 0..2 {
            if let Some((gpu, cpu, hz)) = host.queue_clock_calibrated(q)
                && hz > 0
            {
                tl.cal[q] = QueueCal { cal_gpu: gpu, cal_cpu: cpu, gpu_hz: hz };
            }
        }
        if let Some((gpu, cpu, hz)) = host.copy_clock_calibrated()
            && hz > 0
        {
            tl.cal[2] = QueueCal { cal_gpu: gpu, cal_cpu: cpu, gpu_hz: hz };
        }
    }

    fn copy_ts_pool() -> Option<&'static Mutex<CopyTsPool>> {
        COPY_TS_POOL
            .get_or_init(|| {
                let host = crate::host::host()?;
                if !host.copy_ts_usable() {
                    return None;
                }
                let made = make_ts_pool(
                    &host.device,
                    D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP,
                    COPY_RING_CAP,
                );
                if made.is_none() {
                    tracing::warn!("xray_deep: COPY_QUEUE_TIMESTAMP pool creation failed; falling back");
                    return None;
                }
                let (heap, readback, mapped) = made?;
                COPY_TS_HW_ACTIVE.store(true, Ordering::Release);
                Some(Mutex::new(CopyTsPool {
                    heap,
                    readback,
                    mapped,
                    slots: vec![CopySlotState::Free; COPY_RING_CAP],
                    cursor: 0,
                }))
            })
            .as_ref()
    }

    fn harvest_copy_slot(pool: &mut CopyTsPool, idx: usize, raw_spans: &mut Vec<(u64, u64)>) {
        // SAFETY: `idx < COPY_RING_CAP`, readback buffer holds `2 * COPY_RING_CAP` u64s, copy fence done.
        let (t0, t1) = unsafe { (*pool.mapped.add(idx * 2), *pool.mapped.add(idx * 2 + 1)) };
        pool.slots[idx] = CopySlotState::Free;
        if t1 > t0 {
            raw_spans.push((t0, t1));
        }
    }

    fn push_copy_raw_spans(raw_spans: &[(u64, u64)]) {
        if raw_spans.is_empty() {
            return;
        }
        let qpc_hz = qpc_freq();
        let mut tl = TIMELINE.lock().unwrap_or_else(|e| e.into_inner());
        if tl.cal[2].gpu_hz == 0 {
            refresh_calibration(&mut tl);
        }
        let cal = &tl.cal[2];
        if cal.gpu_hz == 0 {
            return;
        }
        let (cg, cc, hz) = (cal.cal_gpu, cal.cal_cpu, cal.gpu_hz);
        let spans = &mut tl.spans[2];
        if spans.len() < 16384 {
            for &(t0, t1) in raw_spans {
                let s = gpu_tick_to_qpc_us(t0, cg, cc, hz, qpc_hz);
                let e = gpu_tick_to_qpc_us(t1, cg, cc, hz, qpc_hz);
                if e > s {
                    spans.push((s, e));
                }
            }
        }
    }

    pub(super) fn copy_ts_begin(list: &ID3D12GraphicsCommandList) -> Option<CopyTsToken> {
        let pool_mu = copy_ts_pool()?;
        let done = crate::host::host_if_initialized().map_or(0, |h| h.completed_copy_fence());
        let mut raw_harvest = Vec::new();
        let mut pool = pool_mu.lock().unwrap_or_else(|e| e.into_inner());
        let mut chosen = None;
        for step in 0..16 {
            let idx = (pool.cursor + step) % COPY_RING_CAP;
            match pool.slots[idx] {
                CopySlotState::Free => {
                    chosen = Some(idx);
                    break;
                }
                CopySlotState::InFlight { fence } if fence <= done => {
                    harvest_copy_slot(&mut pool, idx, &mut raw_harvest);
                    chosen = Some(idx);
                    break;
                }
                _ => {}
            }
        }
        let idx = chosen?;
        pool.cursor = (idx + 1) % COPY_RING_CAP;
        pool.slots[idx] = CopySlotState::InFlight { fence: u64::MAX };
        // SAFETY: `list` is an open COPY command list; `pool.heap` is COPY_QUEUE_TIMESTAMP and lives for process.
        unsafe { list.EndQuery(&pool.heap, D3D12_QUERY_TYPE_TIMESTAMP, (idx * 2) as u32) };
        drop(pool);
        push_copy_raw_spans(&raw_harvest);
        Some(CopyTsToken { slot: idx as u32 })
    }

    pub(super) fn copy_ts_end(list: &ID3D12GraphicsCommandList, token: Option<CopyTsToken>, expected_fence: u64) {
        let Some(tok) = token else {
            return;
        };
        let Some(pool_mu) = copy_ts_pool() else {
            return;
        };
        let mut pool = pool_mu.lock().unwrap_or_else(|e| e.into_inner());
        let q0 = tok.slot * 2;
        // SAFETY: `list` is open; `pool.heap` & `pool.readback` are valid and live.
        unsafe {
            list.EndQuery(&pool.heap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 1);
            list.ResolveQueryData(&pool.heap, D3D12_QUERY_TYPE_TIMESTAMP, q0, 2, &pool.readback, u64::from(q0) * 8);
        }
        pool.slots[tok.slot as usize] = CopySlotState::InFlight { fence: expected_fence };
    }

    pub(super) fn drain_copy_ts(done_copy: u64) {
        let Some(pool_mu) = COPY_TS_POOL.get().and_then(|o| o.as_ref()) else {
            return;
        };
        let mut raw_harvest = Vec::new();
        {
            let mut pool = pool_mu.lock().unwrap_or_else(|e| e.into_inner());
            for idx in 0..COPY_RING_CAP {
                if let CopySlotState::InFlight { fence } = pool.slots[idx]
                    && fence <= done_copy
                {
                    harvest_copy_slot(&mut pool, idx, &mut raw_harvest);
                }
            }
        }
        push_copy_raw_spans(&raw_harvest);
    }

    pub(super) fn record_queue_span(queue: usize, start_tick: u64, end_tick: u64) {
        if queue >= 2 || end_tick <= start_tick {
            return;
        }
        let qpc_hz = qpc_freq();
        let mut tl = TIMELINE.lock().unwrap_or_else(|e| e.into_inner());
        if tl.cal[queue].gpu_hz == 0 {
            refresh_calibration(&mut tl);
        }
        let (cg, cc, hz) = (tl.cal[queue].cal_gpu, tl.cal[queue].cal_cpu, tl.cal[queue].gpu_hz);
        if hz == 0 {
            return;
        }
        let s = gpu_tick_to_qpc_us(start_tick, cg, cc, hz, qpc_hz);
        let e = gpu_tick_to_qpc_us(end_tick, cg, cc, hz, qpc_hz);
        if e > s && tl.spans[queue].len() < 32768 {
            tl.spans[queue].push((s, e));
        }
    }

    // ---- Probe 5: Upload-Ring / Staging & MIP_MAX_BACKLOG_MB Watermark ----

    static MIP_PENDING_PEAK: AtomicU64 = AtomicU64::new(0);
    static MIP_PENDING_SUM: AtomicU64 = AtomicU64::new(0);
    static MIP_PENDING_SAMPLES: AtomicU64 = AtomicU64::new(0);
    static MIP_VALVE_TRIGGERS: AtomicU64 = AtomicU64::new(0);
    static MIP_VALVE_CHANGES: AtomicU64 = AtomicU64::new(0);
    static MIP_VALVE_BYTES: AtomicU64 = AtomicU64::new(0);

    static RING_CUT_BYTES: AtomicU64 = AtomicU64::new(0);
    static RING_ARENA_WRAPS: AtomicU64 = AtomicU64::new(0);
    static RING_ARENA_ALLOCS: AtomicU64 = AtomicU64::new(0);
    static RING_ARENA_ALLOC_US: AtomicU64 = AtomicU64::new(0);
    static RING_ARENA_ALLOC_MAX_US: AtomicU64 = AtomicU64::new(0);
    static RING_OWN_ALLOCS: AtomicU64 = AtomicU64::new(0);
    static RING_OWN_ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
    static RING_OWN_ALLOC_US: AtomicU64 = AtomicU64::new(0);

    // Cycle 16A: the bounded large-upload pool (best-fit reuse + cap) and the warm arena floor.
    static RING_POOL_HITS: AtomicU64 = AtomicU64::new(0);
    static RING_POOL_HIT_BYTES: AtomicU64 = AtomicU64::new(0);
    static RING_POOL_RELEASES: AtomicU64 = AtomicU64::new(0);
    static RING_POOL_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
    static RING_POOL_LIVE_COUNT: AtomicU64 = AtomicU64::new(0);
    static RING_POOL_PEAK_BYTES: AtomicU64 = AtomicU64::new(0);

    pub(super) fn sample_mip_pending(bytes: u64) {
        fetch_max_relaxed(&MIP_PENDING_PEAK, bytes);
        MIP_PENDING_SUM.fetch_add(bytes, Ordering::Relaxed);
        MIP_PENDING_SAMPLES.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn record_mip_valve_trigger(changes: u64, bytes: u64) {
        MIP_VALVE_TRIGGERS.fetch_add(1, Ordering::Relaxed);
        MIP_VALVE_CHANGES.fetch_add(changes, Ordering::Relaxed);
        MIP_VALVE_BYTES.fetch_add(bytes, Ordering::Relaxed);
    }

    pub(super) fn record_staging_cut(bytes: u64, wrapped: bool) {
        RING_CUT_BYTES.fetch_add(bytes, Ordering::Relaxed);
        if wrapped {
            RING_ARENA_WRAPS.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn record_staging_alloc(own: bool, bytes: u64, us: u64) {
        if own {
            RING_OWN_ALLOCS.fetch_add(1, Ordering::Relaxed);
            RING_OWN_ALLOC_BYTES.fetch_add(bytes, Ordering::Relaxed);
            RING_OWN_ALLOC_US.fetch_add(us, Ordering::Relaxed);
        } else {
            RING_ARENA_ALLOCS.fetch_add(1, Ordering::Relaxed);
            RING_ARENA_ALLOC_US.fetch_add(us, Ordering::Relaxed);
            fetch_max_relaxed(&RING_ARENA_ALLOC_MAX_US, us);
        }
    }

    pub(super) fn record_staging_pool_hit(bytes: u64) {
        RING_POOL_HITS.fetch_add(1, Ordering::Relaxed);
        RING_POOL_HIT_BYTES.fetch_add(bytes, Ordering::Relaxed);
    }

    pub(super) fn set_staging_pool_live(bytes: u64, count: u64) {
        RING_POOL_LIVE_BYTES.store(bytes, Ordering::Relaxed);
        RING_POOL_LIVE_COUNT.store(count, Ordering::Relaxed);
        fetch_max_relaxed(&RING_POOL_PEAK_BYTES, bytes);
    }

    pub(super) fn record_staging_pool_release(count: u64) {
        RING_POOL_RELEASES.fetch_add(count, Ordering::Relaxed);
    }

    // ---- Blind Spot #1: Host::submit() 17-Stage CPU Breakdown ----

    pub(super) const SUBMIT_STAGES: usize = 17;
    const SUBMIT_STAGE_NAMES: [&str; SUBMIT_STAGES] = [
        "lock",
        "plan",
        "blocked",
        "sweep",
        "begin",
        "ask_once",
        "steps",
        "preludes",
        "flush",
        "snapshots",
        "pieces_send",
        "tex_send",
        "small_send",
        "card_before",
        "execute",
        "after",
        "sync",
    ];

    static SUBMIT_COUNT: AtomicU64 = AtomicU64::new(0);
    static SUBMIT_STAGE_US: [AtomicU64; SUBMIT_STAGES] = [const { AtomicU64::new(0) }; SUBMIT_STAGES];
    static SUBMIT_STAGE_MAX_US: [AtomicU64; SUBMIT_STAGES] = [const { AtomicU64::new(0) }; SUBMIT_STAGES];

    pub(super) fn record_submit_start() {
        SUBMIT_COUNT.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn record_submit_stage(stage: usize, us: u64) {
        if stage < SUBMIT_STAGES {
            SUBMIT_STAGE_US[stage].fetch_add(us, Ordering::Relaxed);
            fetch_max_relaxed(&SUBMIT_STAGE_MAX_US[stage], us);
        }
    }

    // ---- Blind Spot #2: Synchronous GPU Drains & CreateHeap Stalls ----

    // Maps `host.rs` `WHY_*` values (2, 4, 5, 6, 7, 8, 10, other) to 8 compact slots.
    const DRAIN_REASONS: usize = 8;
    const DRAIN_NAMES: [&str; DRAIN_REASONS] = [
        "sync", "value", "stale", "read", "run", "most", "fence", "other",
    ];

    fn drain_slot(why: usize) -> usize {
        match why {
            2 => 0,  // WHY_SYNC
            4 => 1,  // WHY_VALUE
            5 => 2,  // WHY_STALE
            6 => 3,  // WHY_READ
            7 => 4,  // WHY_RUN
            8 => 5,  // WHY_MOST
            10 => 6, // WHY_FENCE
            _ => 7,
        }
    }

    static DRAIN_CALLS: [AtomicU64; DRAIN_REASONS] = [const { AtomicU64::new(0) }; DRAIN_REASONS];
    static DRAIN_US: [AtomicU64; DRAIN_REASONS] = [const { AtomicU64::new(0) }; DRAIN_REASONS];
    static DRAIN_MAX_US: [AtomicU64; DRAIN_REASONS] = [const { AtomicU64::new(0) }; DRAIN_REASONS];

    static HEAP_CALLS: [AtomicU64; HEAP_SITES] = [const { AtomicU64::new(0) }; HEAP_SITES];
    static HEAP_BYTES: [AtomicU64; HEAP_SITES] = [const { AtomicU64::new(0) }; HEAP_SITES];
    static HEAP_US: [AtomicU64; HEAP_SITES] = [const { AtomicU64::new(0) }; HEAP_SITES];
    static HEAP_MAX_US: [AtomicU64; HEAP_SITES] = [const { AtomicU64::new(0) }; HEAP_SITES];

    pub(super) fn record_drain(why: usize, us: u64) {
        let s = drain_slot(why);
        DRAIN_CALLS[s].fetch_add(1, Ordering::Relaxed);
        DRAIN_US[s].fetch_add(us, Ordering::Relaxed);
        fetch_max_relaxed(&DRAIN_MAX_US[s], us);
    }

    pub(super) fn record_create_heap(site: HeapSite, bytes: u64, us: u64) {
        let s = site as usize;
        HEAP_CALLS[s].fetch_add(1, Ordering::Relaxed);
        HEAP_BYTES[s].fetch_add(bytes, Ordering::Relaxed);
        HEAP_US[s].fetch_add(us, Ordering::Relaxed);
        fetch_max_relaxed(&HEAP_MAX_US[s], us);
    }

    // ---- Blind Spot #3: GetWriteWatch Kernel Syscall Cost & Dirty-Page Volume ----

    static WW_ASK_CALLS: AtomicU64 = AtomicU64::new(0);
    static WW_ASK_US: AtomicU64 = AtomicU64::new(0);
    static WW_ASK_MAX_US: AtomicU64 = AtomicU64::new(0);
    static WW_ASK_PAGES: AtomicU64 = AtomicU64::new(0);
    static WW_MISS_CALLS: AtomicU64 = AtomicU64::new(0);
    static WW_MISS_US: AtomicU64 = AtomicU64::new(0);
    static WW_MISS_MAX_US: AtomicU64 = AtomicU64::new(0);
    static WW_MISS_PAGES: AtomicU64 = AtomicU64::new(0);

    pub(super) fn record_write_watch(is_miss: bool, pages: u64, us: u64) {
        if is_miss {
            WW_MISS_CALLS.fetch_add(1, Ordering::Relaxed);
            WW_MISS_US.fetch_add(us, Ordering::Relaxed);
            fetch_max_relaxed(&WW_MISS_MAX_US, us);
            WW_MISS_PAGES.fetch_add(pages, Ordering::Relaxed);
        } else {
            WW_ASK_CALLS.fetch_add(1, Ordering::Relaxed);
            WW_ASK_US.fetch_add(us, Ordering::Relaxed);
            fetch_max_relaxed(&WW_ASK_MAX_US, us);
            WW_ASK_PAGES.fetch_add(pages, Ordering::Relaxed);
        }
    }

    // ---- Blind Spot #4: Descriptor Churn ----

    static DESC_REMAKE_CALLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3]; // 0=Drain, 1=Write, 2=Draw
    static DESC_REMAKE_US: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    static DESC_WAITING_CALLS: AtomicU64 = AtomicU64::new(0);
    static DESC_WAITING_RES: AtomicU64 = AtomicU64::new(0);
    static DESC_WAITING_SLOTS: AtomicU64 = AtomicU64::new(0);
    static DESC_WAITING_US: AtomicU64 = AtomicU64::new(0);
    static DESC_COPY_CALLS: AtomicU64 = AtomicU64::new(0);
    static DESC_COPY_COUNT: AtomicU64 = AtomicU64::new(0);
    static DESC_COPY_US: AtomicU64 = AtomicU64::new(0);
    static DESC_HOST_COPY_CALLS: AtomicU64 = AtomicU64::new(0);
    static DESC_HOST_COPY_COUNT: AtomicU64 = AtomicU64::new(0);
    static DESC_HOST_COPY_US: AtomicU64 = AtomicU64::new(0);

    pub(super) fn record_remake(by_idx: usize, us: u64) {
        let i = by_idx.min(2);
        DESC_REMAKE_CALLS[i].fetch_add(1, Ordering::Relaxed);
        DESC_REMAKE_US[i].fetch_add(us, Ordering::Relaxed);
    }

    pub(super) fn record_make_waiting(resources: u64, slots: u64, us: u64) {
        DESC_WAITING_CALLS.fetch_add(1, Ordering::Relaxed);
        DESC_WAITING_RES.fetch_add(resources, Ordering::Relaxed);
        DESC_WAITING_SLOTS.fetch_add(slots, Ordering::Relaxed);
        DESC_WAITING_US.fetch_add(us, Ordering::Relaxed);
    }

    pub(super) fn record_copy_simple(title_side: bool, count: u64, us: u64) {
        if title_side {
            DESC_COPY_CALLS.fetch_add(1, Ordering::Relaxed);
            DESC_COPY_COUNT.fetch_add(count, Ordering::Relaxed);
            DESC_COPY_US.fetch_add(us, Ordering::Relaxed);
        } else {
            DESC_HOST_COPY_CALLS.fetch_add(1, Ordering::Relaxed);
            DESC_HOST_COPY_COUNT.fetch_add(count, Ordering::Relaxed);
            DESC_HOST_COPY_US.fetch_add(us, Ordering::Relaxed);
        }
    }

    // ---- 5-Second Window Report ----

    pub(super) fn drain_all_completed() {
        let Some(host) = crate::host::host_if_initialized() else {
            return;
        };
        drain_barriers(host.completed_fence(crate::queues::GRAPHICS));
        drain_copy_ts(host.completed_copy_fence());
    }

    pub(super) fn report(frames: f64) {
        drain_all_completed();
        let f = frames.max(1.0);
        let gfx_hz = crate::host::host_if_initialized()
            .and_then(|h| h.queue_clock(crate::queues::GRAPHICS))
            .map(|(_, hz)| hz)
            .filter(|&hz| hz != 0)
            .unwrap_or(1);
        let ticks_to_us = |ticks: u64| ticks as f64 * 1e6 / gfx_hz as f64;

        // 1. Per-site barriers
        let dropped = BARRIER_DROPPED.swap(0, Ordering::Relaxed);
        let mut b_parts = Vec::with_capacity(BARRIER_SITES);
        for i in 0..BARRIER_SITES {
            let calls = BARRIER_CALLS[i].swap(0, Ordering::Relaxed);
            let sampled = BARRIER_SAMPLED[i].swap(0, Ordering::Relaxed);
            let ticks = BARRIER_TICKS[i].swap(0, Ordering::Relaxed);
            let max_ticks = BARRIER_MAX_TICKS[i].swap(0, Ordering::Relaxed);
            // Scale sampled GPU time to total call count if ring overflow dropped any sample.
            let est_ticks = if sampled > 0 && calls > sampled {
                (ticks as f64 * (calls as f64 / sampled as f64)) as u64
            } else {
                ticks
            };
            b_parts.push(format!(
                "{}={:.2}/{:.1}/{:.1}",
                BARRIER_NAMES[i],
                calls as f64 / f,
                ticks_to_us(est_ticks) / f,
                ticks_to_us(max_ticks),
            ));
        }
        tracing::info!(
            "[XRAY_V3] barriers frames={f:.0} dropped={dropped} | {}",
            b_parts.join("; ")
        );

        // 2. Per-wait cross-queue fence attribution
        let cw_tot = COPY_WAIT_TOTAL.swap(0, Ordering::Relaxed);
        let cw_stall = COPY_WAIT_STALLED.swap(0, Ordering::Relaxed);
        let cw_already = COPY_WAIT_ALREADY.swap(0, Ordering::Relaxed);
        let cw_cpu = COPY_WAIT_CPU_US.swap(0, Ordering::Relaxed);
        let cw_gpu_us = ticks_to_us(COPY_GPU_BUBBLE_TICKS.swap(0, Ordering::Relaxed));
        let cmp_w = CMP_ORDER_WAITS.swap(0, Ordering::Relaxed);
        let cmp_cpu = CMP_ORDER_CPU_US.swap(0, Ordering::Relaxed);

        let mut class_stalled = [0u64; COPY_PAYLOAD_CLASSES];
        let mut class_bytes = [0u64; COPY_PAYLOAD_CLASSES];
        let mut total_stalled = 0u64;
        for c in 0..COPY_PAYLOAD_CLASSES {
            class_stalled[c] = COPY_WAIT_CLASS_STALLED[c].swap(0, Ordering::Relaxed);
            class_bytes[c] = COPY_WAIT_CLASS_BYTES[c].swap(0, Ordering::Relaxed);
            total_stalled += class_stalled[c];
        }
        let mut fw_parts = Vec::with_capacity(COPY_PAYLOAD_CLASSES);
        for c in 0..COPY_PAYLOAD_CLASSES {
            let share = if total_stalled > 0 {
                class_stalled[c] as f64 / total_stalled as f64
            } else {
                0.0
            };
            fw_parts.push(format!(
                "{}={:.2}/{:.2}/{:.1}",
                COPY_PAYLOAD_NAMES[c],
                class_stalled[c] as f64 / f,
                class_bytes[c] as f64 / (1024.0 * 1024.0 * f),
                (cw_gpu_us * share) / f,
            ));
        }
        tracing::info!(
            "[XRAY_V3] fence_waits frames={f:.0} copy_total={:.2} copy_stalled={:.2} copy_already={:.2} \
             copy_cpu_us={:.1} copy_gpu_bubble_us={:.1} cmp_order_waits={:.2} cmp_order_cpu_us={:.1} | {}",
            cw_tot as f64 / f,
            cw_stall as f64 / f,
            cw_already as f64 / f,
            cw_cpu as f64 / f,
            cw_gpu_us / f,
            cmp_w as f64 / f,
            cmp_cpu as f64 / f,
            fw_parts.join("; ")
        );

        // Cycle 16: early copy kicks, interval clipping, and geometry-unmap orderings.
        let ek = COPY_EARLY_KICKS.swap(0, Ordering::Relaxed);
        let ekb = COPY_EARLY_KICK_BYTES.swap(0, Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
        let ekr = COPY_EARLY_KICK_RUNS.swap(0, Ordering::Relaxed);
        let cb = COPY_CLIP_BATCHES.swap(0, Ordering::Relaxed);
        let ci = COPY_CLIP_IN.swap(0, Ordering::Relaxed);
        let co = COPY_CLIP_OUT.swap(0, Ordering::Relaxed);
        let cbi = COPY_CLIP_BYTES_IN.swap(0, Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
        let cbo = COPY_CLIP_BYTES_OUT.swap(0, Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
        let gu = COPY_GEOM_UNMAP_WAITS.swap(0, Ordering::Relaxed);
        tracing::info!(
            "[XRAY_V3] copy_kick frames={f:.0} early_kicks={:.2} early_kick_mb={:.2} early_kick_runs={:.2} \
             clip_batches={:.2} clip_in={:.2} clip_out={:.2} clip_mb_in={:.2} clip_mb_out={:.2} \
             geom_unmap_waits={:.3}",
            ek as f64 / f,
            ekb / f,
            ekr as f64 / f,
            cb as f64 / f,
            ci as f64 / f,
            co as f64 / f,
            cbi / f,
            cbo / f,
            gu as f64 / f,
        );

        // 3. ExecuteCommandLists batch histogram & solo-flush triggers
        let ecl_calls = ECL_TOTAL_CALLS.swap(0, Ordering::Relaxed);
        let ecl_lists = ECL_TOTAL_LISTS.swap(0, Ordering::Relaxed);
        let ecl_cpu = ECL_CPU_US.swap(0, Ordering::Relaxed);
        let avg_batch = if ecl_calls > 0 {
            ecl_lists as f64 / ecl_calls as f64
        } else {
            0.0
        };
        let mut h = [0u64; 7];
        for i in 0..7 {
            h[i] = ECL_HIST[i].swap(0, Ordering::Relaxed);
        }
        let mut solo_parts = Vec::with_capacity(ECL_TRIGGERS - 1);
        for i in 1..ECL_TRIGGERS {
            let n = ECL_SOLO[i].swap(0, Ordering::Relaxed);
            solo_parts.push(format!("{}={:.2}", ECL_TRIGGER_NAMES[i], n as f64 / f));
        }
        let _ = ECL_SOLO[0].swap(0, Ordering::Relaxed);
        tracing::info!(
            "[XRAY_V3] ecl_batch frames={f:.0} total_calls={:.2} total_lists={:.2} avg_batch={avg_batch:.2} \
             cpu_us={:.1} | hist 1={:.2} 2={:.2} 3_4={:.2} 5_8={:.2} 9_16={:.2} 17_32={:.2} 33p={:.2} | solo {}",
            ecl_calls as f64 / f,
            ecl_lists as f64 / f,
            ecl_cpu as f64 / f,
            h[0] as f64 / f,
            h[1] as f64 / f,
            h[2] as f64 / f,
            h[3] as f64 / f,
            h[4] as f64 / f,
            h[5] as f64 / f,
            h[6] as f64 / f,
            solo_parts.join(" ")
        );

        // 4. Unified cross-queue timeline & Direct-queue idle gaps
        let (direct_raw, cmp_raw, copy_raw) = {
            let mut tl = TIMELINE.lock().unwrap_or_else(|e| e.into_inner());
            refresh_calibration(&mut tl);
            (
                std::mem::take(&mut tl.spans[0]),
                std::mem::take(&mut tl.spans[1]),
                std::mem::take(&mut tl.spans[2]),
            )
        };
        let d_m = merge_intervals(direct_raw);
        let c_m = merge_intervals(cmp_raw);
        let x_m = merge_intervals(copy_raw);
        let (win_us, d_active_us, d_idle_us, x_active_us, x_overlap_us, x_starve_us, c_active_us, c_overlap_us) =
            if let (Some(first), Some(last)) = (d_m.first(), d_m.last()) {
                let (lo, hi) = (first.0, last.1);
                let win = (hi - lo).max(0.0);
                let d_act = total_span(&d_m);
                let d_idle = (win - d_act).max(0.0);
                let x_in = clamp_intervals(&x_m, lo, hi);
                let x_act = total_span(&x_in);
                let x_ov = overlap_span(&x_in, &d_m);
                let x_st = (x_act - x_ov).max(0.0);
                let c_in = clamp_intervals(&c_m, lo, hi);
                let c_act = total_span(&c_in);
                let c_ov = overlap_span(&c_in, &d_m);
                (win, d_act, d_idle, x_act, x_ov, x_st, c_act, c_ov)
            } else {
                (0.0, 0.0, 0.0, total_span(&x_m), 0.0, 0.0, total_span(&c_m), 0.0)
            };
        let x_ov_pct = if x_active_us > 0.0 {
            (x_overlap_us / x_active_us) * 100.0
        } else {
            0.0
        };
        let copy_ts_mode = if COPY_TS_HW_ACTIVE.load(Ordering::Acquire) {
            "hw"
        } else {
            "fallback"
        };
        tracing::info!(
            "[XRAY_V3] timeline frames={f:.0} copy_ts={copy_ts_mode} window_ms={:.3} direct_active_ms={:.3} \
             direct_idle_ms={:.3} copy_active_ms={:.3} copy_overlap_ms={:.3} copy_idle_starve_ms={:.3} \
             copy_overlap_pct={x_ov_pct:.1} cmp_active_ms={:.3} cmp_overlap_ms={:.3}",
            win_us / (1000.0 * f),
            d_active_us / (1000.0 * f),
            d_idle_us / (1000.0 * f),
            x_active_us / (1000.0 * f),
            x_overlap_us / (1000.0 * f),
            x_starve_us / (1000.0 * f),
            c_active_us / (1000.0 * f),
            c_overlap_us / (1000.0 * f),
        );

        // 5. Upload-ring / staging & MIP_MAX_BACKLOG_MB watermark
        let mip_cap_mb = crate::mips::max_backlog_bytes() as f64 / (1024.0 * 1024.0);
        let mip_peak = MIP_PENDING_PEAK.swap(0, Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
        let mip_sum = MIP_PENDING_SUM.swap(0, Ordering::Relaxed);
        let mip_n = MIP_PENDING_SAMPLES.swap(0, Ordering::Relaxed).max(1);
        let mip_avg = (mip_sum as f64 / mip_n as f64) / (1024.0 * 1024.0);
        let vt = MIP_VALVE_TRIGGERS.swap(0, Ordering::Relaxed);
        let vc = MIP_VALVE_CHANGES.swap(0, Ordering::Relaxed);
        let vm = MIP_VALVE_BYTES.swap(0, Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
        let r_cut = RING_CUT_BYTES.swap(0, Ordering::Relaxed) as f64 / (1024.0 * 1024.0 * f);
        let r_wraps = RING_ARENA_WRAPS.swap(0, Ordering::Relaxed) as f64 / f;
        let r_aa = RING_ARENA_ALLOCS.swap(0, Ordering::Relaxed) as f64 / f;
        let r_au = RING_ARENA_ALLOC_US.swap(0, Ordering::Relaxed) as f64 / f;
        let r_am = RING_ARENA_ALLOC_MAX_US.swap(0, Ordering::Relaxed);
        let r_oa = RING_OWN_ALLOCS.swap(0, Ordering::Relaxed) as f64 / f;
        let r_om = RING_OWN_ALLOC_BYTES.swap(0, Ordering::Relaxed) as f64 / (1024.0 * 1024.0 * f);
        let r_ou = RING_OWN_ALLOC_US.swap(0, Ordering::Relaxed) as f64 / f;
        let r_ph = RING_POOL_HITS.swap(0, Ordering::Relaxed) as f64 / f;
        let r_phm = RING_POOL_HIT_BYTES.swap(0, Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
        let r_pl = RING_POOL_LIVE_COUNT.load(Ordering::Relaxed);
        let r_plm = RING_POOL_LIVE_BYTES.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
        let r_ppm = RING_POOL_PEAK_BYTES.swap(0, Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
        let r_pr = RING_POOL_RELEASES.swap(0, Ordering::Relaxed) as f64 / f;
        tracing::info!(
            "[XRAY_V3] staging_mips frames={f:.0} mip_cap_mb={mip_cap_mb:.0} mip_peak_mb={mip_peak:.2} \
             mip_avg_mb={mip_avg:.2} valve_triggers={vt} valve_changes={vc} valve_mb={vm:.2} | \
             ring_cut_mb={r_cut:.2} arena_wraps={r_wraps:.2} arena_allocs={r_aa:.3} arena_alloc_us={r_au:.1} \
             arena_alloc_max_us={r_am} own_allocs={r_oa:.3} own_alloc_mb={r_om:.2} own_alloc_us={r_ou:.1} | \
             pool_hits={r_ph:.2} pool_hit_mb={r_phm:.2} pool_live={r_pl} pool_live_mb={r_plm:.2} \
             pool_peak_mb={r_ppm:.2} pool_releases={r_pr:.2}"
        );

        // 6. Blind Spot #1: Host::submit() 17-stage CPU breakdown
        let subs = SUBMIT_COUNT.swap(0, Ordering::Relaxed) as f64 / f;
        let mut s_parts = Vec::with_capacity(SUBMIT_STAGES);
        for i in 0..SUBMIT_STAGES {
            let us = SUBMIT_STAGE_US[i].swap(0, Ordering::Relaxed) as f64 / f;
            let max_u = SUBMIT_STAGE_MAX_US[i].swap(0, Ordering::Relaxed);
            s_parts.push(format!("{}={us:.1}/{max_u}", SUBMIT_STAGE_NAMES[i]));
        }
        tracing::info!(
            "[XRAY_V3] submit_stages frames={f:.0} submits={subs:.2} | {}",
            s_parts.join("; ")
        );

        // 7. Blind Spot #2: Synchronous GPU drains & CreateHeap stalls
        let mut d_parts = Vec::with_capacity(DRAIN_REASONS);
        for i in 0..DRAIN_REASONS {
            let c = DRAIN_CALLS[i].swap(0, Ordering::Relaxed) as f64 / f;
            let u = DRAIN_US[i].swap(0, Ordering::Relaxed) as f64 / f;
            let m = DRAIN_MAX_US[i].swap(0, Ordering::Relaxed);
            d_parts.push(format!("{}={c:.3}/{u:.1}/{m}", DRAIN_NAMES[i]));
        }
        let mut h_parts = Vec::with_capacity(HEAP_SITES);
        for i in 0..HEAP_SITES {
            let c = HEAP_CALLS[i].swap(0, Ordering::Relaxed) as f64 / f;
            let mb = HEAP_BYTES[i].swap(0, Ordering::Relaxed) as f64 / (1024.0 * 1024.0 * f);
            let u = HEAP_US[i].swap(0, Ordering::Relaxed) as f64 / f;
            let m = HEAP_MAX_US[i].swap(0, Ordering::Relaxed);
            h_parts.push(format!("{}={c:.3}/{mb:.2}/{u:.1}/{m}", HEAP_SITE_NAMES[i]));
        }
        tracing::info!(
            "[XRAY_V3] drains_heaps frames={f:.0} | drains {} | heaps {}",
            d_parts.join("; "),
            h_parts.join("; ")
        );

        // 8. Blind Spot #3: GetWriteWatch kernel syscall cost & dirty-page volume
        let ww_ac = WW_ASK_CALLS.swap(0, Ordering::Relaxed) as f64 / f;
        let ww_au = WW_ASK_US.swap(0, Ordering::Relaxed) as f64 / f;
        let ww_am = WW_ASK_MAX_US.swap(0, Ordering::Relaxed);
        let ww_ap = WW_ASK_PAGES.swap(0, Ordering::Relaxed) as f64 / f;
        let ww_mc = WW_MISS_CALLS.swap(0, Ordering::Relaxed) as f64 / f;
        let ww_mu = WW_MISS_US.swap(0, Ordering::Relaxed) as f64 / f;
        let ww_mm = WW_MISS_MAX_US.swap(0, Ordering::Relaxed);
        let ww_mp = WW_MISS_PAGES.swap(0, Ordering::Relaxed) as f64 / f;
        tracing::info!(
            "[XRAY_V3] write_watch frames={f:.0} ask_calls={ww_ac:.2} ask_us={ww_au:.1} ask_max_us={ww_am} \
             ask_pages={ww_ap:.1} miss_calls={ww_mc:.2} miss_us={ww_mu:.1} miss_max_us={ww_mm} miss_pages={ww_mp:.1}"
        );

        // 9. Blind Spot #4: Descriptor churn
        let rd_c = DESC_REMAKE_CALLS[0].swap(0, Ordering::Relaxed) as f64 / f;
        let rd_u = DESC_REMAKE_US[0].swap(0, Ordering::Relaxed) as f64 / f;
        let rw_c = DESC_REMAKE_CALLS[1].swap(0, Ordering::Relaxed) as f64 / f;
        let rw_u = DESC_REMAKE_US[1].swap(0, Ordering::Relaxed) as f64 / f;
        let rr_c = DESC_REMAKE_CALLS[2].swap(0, Ordering::Relaxed) as f64 / f;
        let rr_u = DESC_REMAKE_US[2].swap(0, Ordering::Relaxed) as f64 / f;
        let mw_c = DESC_WAITING_CALLS.swap(0, Ordering::Relaxed) as f64 / f;
        let mw_r = DESC_WAITING_RES.swap(0, Ordering::Relaxed) as f64 / f;
        let mw_s = DESC_WAITING_SLOTS.swap(0, Ordering::Relaxed) as f64 / f;
        let mw_u = DESC_WAITING_US.swap(0, Ordering::Relaxed) as f64 / f;
        let cs_c = DESC_COPY_CALLS.swap(0, Ordering::Relaxed) as f64 / f;
        let cs_n = DESC_COPY_COUNT.swap(0, Ordering::Relaxed) as f64 / f;
        let cs_u = DESC_COPY_US.swap(0, Ordering::Relaxed) as f64 / f;
        let hc_c = DESC_HOST_COPY_CALLS.swap(0, Ordering::Relaxed) as f64 / f;
        let hc_n = DESC_HOST_COPY_COUNT.swap(0, Ordering::Relaxed) as f64 / f;
        let hc_u = DESC_HOST_COPY_US.swap(0, Ordering::Relaxed) as f64 / f;
        tracing::info!(
            "[XRAY_V3] descriptors frames={f:.0} remake_drain={rd_c:.1}/{rd_u:.1}; \
             remake_write={rw_c:.1}/{rw_u:.1}; remake_draw={rr_c:.1}/{rr_u:.1} | \
             make_waiting={mw_c:.2}/{mw_r:.1}/{mw_s:.1}/{mw_u:.1} | \
             copy_simple={cs_c:.1}/{cs_n:.1}/{cs_u:.1}; host_copy_simple={hc_c:.1}/{hc_n:.1}/{hc_u:.1}"
        );
    }
}

// ============================================================================
// Public hooks (compiled to empty inline no-ops without `--features diagnostics`,
// and fast-path early-return with 0 D3D12 calls / 0 allocs when `LARP_XRAY_DEEP=0`)
// ============================================================================

#[inline(always)]
pub(crate) fn barrier_begin(
    #[allow(unused_variables)] list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    #[allow(unused_variables)] site: BarrierSite,
) -> Option<BarrierToken> {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return None;
        }
        imp::barrier_begin(list, site)
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        None
    }
}

#[inline(always)]
pub(crate) fn barrier_end(
    #[allow(unused_variables)] list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    #[allow(unused_variables)] site: BarrierSite,
    #[allow(unused_variables)] token: Option<BarrierToken>,
) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::barrier_end(list, site, token);
    }
}

/// Convenience helper: emits a Direct `ResourceBarrier` slice bracketed by Probe 1 timestamps
/// when `LARP_XRAY_DEEP=1`, or executes the raw barrier with zero overhead when off.
///
/// # Safety
/// Caller guarantees `list` is open and all `barriers` reference live resources in valid states.
#[inline(always)]
pub(crate) unsafe fn resource_barrier(
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    barriers: &[windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER],
    site: BarrierSite,
) {
    let tok = barrier_begin(list, site);
    // SAFETY: upheld by caller.
    unsafe { list.ResourceBarrier(barriers) };
    barrier_end(list, site, tok);
}

#[inline(always)]
pub(crate) fn on_direct_submitted(
    #[allow(unused_variables)] lists: &[Option<windows::Win32::Graphics::Direct3D12::ID3D12CommandList>],
    #[allow(unused_variables)] fence: u64,
) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::on_direct_submitted(lists, fence);
    }
}

#[inline(always)]
pub(crate) fn note_copy_payload(#[allow(unused_variables)] local_counts: &[u64; 8]) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::note_copy_payload(local_counts);
    }
}

#[inline(always)]
pub(crate) fn record_copy_wait(#[allow(unused_variables)] already_done: bool, #[allow(unused_variables)] cpu_us: u64) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_copy_wait(already_done, cpu_us);
    }
}

#[inline(always)]
pub(crate) fn record_copy_wait_gpu_ticks(#[allow(unused_variables)] ticks: u64) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_copy_wait_gpu_ticks(ticks);
    }
}

#[inline(always)]
pub(crate) fn record_compute_order_wait(#[allow(unused_variables)] cpu_us: u64) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_compute_order_wait(cpu_us);
    }
}

#[inline(always)]
pub(crate) fn record_ecl(
    #[allow(unused_variables)] batch_len: usize,
    #[allow(unused_variables)] trigger: EclTrigger,
    #[allow(unused_variables)] cpu_us: u64,
) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_ecl(batch_len, trigger, cpu_us);
    }
}

#[inline(always)]
pub(crate) fn copy_ts_begin(
    #[allow(unused_variables)] list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
) -> Option<CopyTsToken> {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return None;
        }
        imp::copy_ts_begin(list)
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        None
    }
}

#[inline(always)]
pub(crate) fn copy_ts_end(
    #[allow(unused_variables)] list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    #[allow(unused_variables)] token: Option<CopyTsToken>,
    #[allow(unused_variables)] expected_fence: u64,
) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::copy_ts_end(list, token, expected_fence);
    }
}

#[inline(always)]
pub(crate) fn record_queue_span(
    #[allow(unused_variables)] queue: usize,
    #[allow(unused_variables)] start_tick: u64,
    #[allow(unused_variables)] end_tick: u64,
) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_queue_span(queue, start_tick, end_tick);
    }
}

#[inline(always)]
pub(crate) fn sample_mip_pending(#[allow(unused_variables)] bytes: u64) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::sample_mip_pending(bytes);
    }
}

#[inline(always)]
pub(crate) fn record_mip_valve_trigger(
    #[allow(unused_variables)] changes: u64,
    #[allow(unused_variables)] bytes: u64,
) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_mip_valve_trigger(changes, bytes);
    }
}

#[inline(always)]
pub(crate) fn record_staging_cut(#[allow(unused_variables)] bytes: u64, #[allow(unused_variables)] wrapped: bool) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_staging_cut(bytes, wrapped);
    }
}

#[inline(always)]
pub(crate) fn record_staging_alloc(
    #[allow(unused_variables)] own: bool,
    #[allow(unused_variables)] bytes: u64,
    #[allow(unused_variables)] us: u64,
) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_staging_alloc(own, bytes, us);
    }
}

#[inline(always)]
pub(crate) fn record_staging_pool_hit(#[allow(unused_variables)] bytes: u64) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_staging_pool_hit(bytes);
    }
}

#[inline(always)]
pub(crate) fn set_staging_pool_live(#[allow(unused_variables)] bytes: u64, #[allow(unused_variables)] count: u64) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::set_staging_pool_live(bytes, count);
    }
}

#[inline(always)]
pub(crate) fn record_staging_pool_release(#[allow(unused_variables)] count: u64) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_staging_pool_release(count);
    }
}

#[inline(always)]
pub(crate) fn record_early_copy_kick(#[allow(unused_variables)] bytes: u64, #[allow(unused_variables)] runs: u64) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_early_copy_kick(bytes, runs);
    }
}

#[inline(always)]
pub(crate) fn record_copy_clip(
    #[allow(unused_variables)] batch: usize,
    #[allow(unused_variables)] bytes_in: u64,
    #[allow(unused_variables)] out: usize,
    #[allow(unused_variables)] bytes_out: u64,
) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_copy_clip(batch, bytes_in, out, bytes_out);
    }
}

#[inline(always)]
pub(crate) fn record_geometry_unmap_wait() {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_geometry_unmap_wait();
    }
}

#[inline(always)]
pub(crate) fn record_submit_start() {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_submit_start();
    }
}

#[inline(always)]
pub(crate) fn record_submit_stage(#[allow(unused_variables)] stage: usize, #[allow(unused_variables)] us: u64) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_submit_stage(stage, us);
    }
}

#[inline(always)]
pub(crate) fn record_drain(#[allow(unused_variables)] why: usize, #[allow(unused_variables)] us: u64) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_drain(why, us);
    }
}

#[inline(always)]
pub(crate) fn record_create_heap(
    #[allow(unused_variables)] site: HeapSite,
    #[allow(unused_variables)] bytes: u64,
    #[allow(unused_variables)] us: u64,
) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_create_heap(site, bytes, us);
    }
}

#[cfg(feature = "diagnostics")]
#[inline(always)]
pub(crate) fn record_write_watch(is_miss: bool, pages: u64, us: u64) {
    if !enabled() {
        return;
    }
    imp::record_write_watch(is_miss, pages, us);
}

#[inline(always)]
pub(crate) fn record_remake(#[allow(unused_variables)] by_idx: usize, #[allow(unused_variables)] us: u64) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_remake(by_idx, us);
    }
}

#[inline(always)]
pub(crate) fn record_make_waiting(
    #[allow(unused_variables)] resources: u64,
    #[allow(unused_variables)] slots: u64,
    #[allow(unused_variables)] us: u64,
) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_make_waiting(resources, slots, us);
    }
}

#[inline(always)]
pub(crate) fn record_copy_simple(
    #[allow(unused_variables)] title_side: bool,
    #[allow(unused_variables)] count: u64,
    #[allow(unused_variables)] us: u64,
) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::record_copy_simple(title_side, count, us);
    }
}

#[inline(always)]
pub(crate) fn drain_completed() {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::drain_all_completed();
    }
}

#[inline(always)]
pub(crate) fn report(#[allow(unused_variables)] frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        if !enabled() {
            return;
        }
        imp::report(frames);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toggle_parser_defaults_off_and_accepts_truthy_values() {
        assert!(!parse_toggle(""));
        assert!(!parse_toggle("0"));
        assert!(!parse_toggle("false"));
        assert!(!parse_toggle("OFF"));
        assert!(!parse_toggle("no"));
        assert!(parse_toggle("1"));
        assert!(parse_toggle("true"));
        assert!(parse_toggle("yes"));
        assert!(parse_toggle("on"));
    }

    #[test]
    fn batch_histogram_buckets_cover_all_sizes() {
        assert_eq!(batch_bucket(0), 0);
        assert_eq!(batch_bucket(1), 0);
        assert_eq!(batch_bucket(2), 1);
        assert_eq!(batch_bucket(3), 2);
        assert_eq!(batch_bucket(4), 2);
        assert_eq!(batch_bucket(5), 3);
        assert_eq!(batch_bucket(8), 3);
        assert_eq!(batch_bucket(9), 4);
        assert_eq!(batch_bucket(16), 4);
        assert_eq!(batch_bucket(17), 5);
        assert_eq!(batch_bucket(32), 5);
        assert_eq!(batch_bucket(33), 6);
        assert_eq!(batch_bucket(256), 6);
    }

    #[test]
    fn interval_merge_and_overlap_compute_direct_vs_copy_starvation() {
        let direct = merge_intervals(vec![(10.0, 20.0), (15.0, 30.0), (50.0, 70.0), (5.0, 5.0)]);
        assert_eq!(direct, vec![(10.0, 30.0), (50.0, 70.0)]);
        assert!((total_span(&direct) - 40.0).abs() < 1e-9);

        // Copy runs from 25..40 (5 us overlaps Direct 10..30, 10 us during Direct idle 30..50)
        // and from 65..80 (5 us overlaps Direct 50..70, 10 us outside envelope 10..70).
        let copy = merge_intervals(vec![(25.0, 40.0), (65.0, 80.0)]);
        let clamped = clamp_intervals(&copy, 10.0, 70.0);
        assert_eq!(clamped, vec![(25.0, 40.0), (65.0, 70.0)]);
        let copy_in = total_span(&clamped);
        let overlap = overlap_span(&clamped, &direct);
        let starve = copy_in - overlap;
        assert!((copy_in - 20.0).abs() < 1e-9);
        assert!((overlap - 10.0).abs() < 1e-9);
        assert!((starve - 10.0).abs() < 1e-9);
    }

    #[test]
    fn gpu_tick_to_qpc_us_handles_signed_delta_in_f64() {
        // 1 GHz GPU clock, 10 MHz QPC clock; tick 500_000 ahead of calibration = +500 us.
        let base = gpu_tick_to_qpc_us(1_000_000, 1_000_000, 10_000_000, 1_000_000_000, 10_000_000);
        let after = gpu_tick_to_qpc_us(1_500_000, 1_000_000, 10_000_000, 1_000_000_000, 10_000_000);
        let before = gpu_tick_to_qpc_us(750_000, 1_000_000, 10_000_000, 1_000_000_000, 10_000_000);
        assert!((base - 1_000_000.0).abs() < 1e-6);
        assert!((after - base - 500.0).abs() < 1e-6);
        assert!((base - before - 250.0).abs() < 1e-6);
    }
}
