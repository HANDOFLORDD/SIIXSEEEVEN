//! Working-set trim for the NVIDIA shader cache (`MEM_MAPPED` views of
//! `\nvidia\dxcache\`).
//!
//! At startup the driver maps multi-gigabyte shader cache files into the
//! process address space and reads large portions of them while the pipelines
//! are warmed; `VirtualUnlock` on unlocked file-backed views releases clean
//! pages to the OS standby list without altering backing files, keeping soft
//! faults fast while reclaiming working-set pages. It is done **once**, when
//! the warmup finishes ([`trim_now`] from `pipeline::wait_until_all_made`), in
//! 64 MiB pieces with a 2 ms pause between them so no other thread waits long
//! on the working-set lock. It never calls `EmptyWorkingSet` or
//! `SetProcessWorkingSetSizeEx`: nothing of the process's own memory is
//! touched.
//!
//! - `LARP_DRIVER_CACHE_TRIM`: `once` (or unset) trims on the warmup and
//!   never scans again; `0` / `off` disables it; a number of seconds also
//!   scans that often (for a run that collects more views as it goes).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, Once};
use std::time::Duration;

/// `VirtualUnlock` chunk size: the working-set lock is held for one piece at a
/// time, never for a whole multi-gigabyte view.
const PIECE: usize = 64 << 20;
/// The pause between pieces.
const PAUSE: Duration = Duration::from_millis(2);

/// How the trimmer runs (`LARP_DRIVER_CACHE_TRIM`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Trim once, when [`trim_now`] says the warmup is done (unset, empty or
    /// `once`).
    Once,
    /// Trim once now and every `every` seconds (a number of seconds > 0).
    Every(u64),
    /// Never (`0`, `off`, `false`, `no`).
    Off,
}

/// `LARP_DRIVER_CACHE_TRIM`'s value as a [`Mode`]; a value that is neither
/// `once`, a number nor off is `once` (the default).
fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        None | Some("") => Mode::Once,
        Some(v) if v.eq_ignore_ascii_case("once") => Mode::Once,
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("no") =>
        {
            Mode::Off
        }
        Some(v) => match v.parse::<u64>() {
            Ok(0) => Mode::Off,
            Ok(seconds) => Mode::Every(seconds),
            Err(_) => Mode::Once,
        },
    }
}

/// Whether a mapped file path belongs to the NVIDIA DXCache directory.
fn is_driver_cache(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.contains("\\nvidia\\dxcache\\") || lower.contains("\\nvidia\\perdriverversion\\dxcache\\")
}

/// Generation counter + condvar waking the trimmer thread on [`trim_now`].
static WAKE: (Mutex<u64>, Condvar) = (Mutex::new(0), Condvar::new());
/// Whether the trimmer's thread runs.
static STARTED: AtomicBool = AtomicBool::new(false);

fn wait_for_cycle(seen: &mut u64, timeout: Option<Duration>) {
    let guard = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
    let guard = match timeout {
        Some(timeout) => WAKE
            .1
            .wait_timeout_while(guard, timeout, |g| *g == *seen)
            .unwrap_or_else(|e| e.into_inner())
            .0,
        None => WAKE.1.wait_while(guard, |g| *g == *seen).unwrap_or_else(|e| e.into_inner()),
    };
    *seen = *guard;
}

/// Wakes the trimmer so it takes the driver shader cache's dead pages out of
/// the working set now (the pipeline warmup calls it once). Never blocks the
/// caller.
pub(crate) fn trim_now() {
    if !STARTED.load(Ordering::Acquire) {
        return;
    }
    let mut epoch = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
    *epoch = epoch.wrapping_add(1);
    WAKE.1.notify_all();
}

/// Starts the background trimmer once, at device init, unless
/// `LARP_DRIVER_CACHE_TRIM` turns it off.
pub(crate) fn second() {
    static STARTED_ONCE: Once = Once::new();
    STARTED_ONCE.call_once(|| {
        let mode = parse_mode(std::env::var("LARP_DRIVER_CACHE_TRIM").ok().as_deref());
        if mode == Mode::Off {
            tracing::info!("driver shader cache: left in the working set (LARP_DRIVER_CACHE_TRIM=0)");
            return;
        }
        tracing::info!(
            periodic_seconds = match mode {
                Mode::Every(seconds) => seconds,
                _ => 0,
            },
            "driver shader cache: its dead pages are taken out of the working set once the pipelines are \
             warmed (LARP_DRIVER_CACHE_TRIM)"
        );
        STARTED.store(true, Ordering::Release);
        let _ = std::thread::Builder::new()
            .name("larp driver cache trim".into())
            .spawn(move || run(mode));
    });
}

fn run(mode: Mode) {
    let mut done: Vec<usize> = Vec::new();
    let mut seen = *WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        match mode {
            Mode::Off => return,
            Mode::Once => {
                // The warmup's one wake; the thread ends after it.
                wait_for_cycle(&mut seen, None);
                trim(&mut done);
                return;
            }
            Mode::Every(seconds) => {
                wait_for_cycle(&mut seen, Some(Duration::from_secs(seconds)));
                trim(&mut done);
            }
        }
    }
}

/// The views not taken out yet, out of the working set; the working set's
/// sizes around it logged.
fn trim(done: &mut Vec<usize>) {
    let views = fresh(find(), done);
    if views.is_empty() {
        return;
    }
    let before = working_set();
    for &(base, len) in &views {
        take_out(base, len);
        if !done.contains(&base) {
            done.push(base);
        }
    }
    let after = working_set();
    let mb = |b: u64| b >> 20;
    tracing::info!(
        "driver shader cache: {} views of {} MB taken out of the working set; the working set {} -> {} MB",
        views.len(),
        mb(views.iter().map(|v| v.1 as u64).sum()),
        mb(before),
        mb(after),
    );
}

/// The views of `found` whose base is not among those taken out already.
fn fresh(found: Vec<(usize, usize)>, done: &[usize]) -> Vec<(usize, usize)> {
    found.into_iter().filter(|v| !done.contains(&v.0)).collect()
}

/// Enumerates committed `MEM_MAPPED` views belonging to `\nvidia\dxcache\`.
fn find() -> Vec<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery};
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut at = 0usize;
    let mut buf = [0u16; 512];
    let mut last_alloc: Option<(usize, bool)> = None;
    // SAFETY: the current process's pseudo handle.
    let process = unsafe { GetCurrentProcess() };
    loop {
        // SAFETY: a zeroed struct filled in by VirtualQuery.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the struct's exact size.
        if unsafe { VirtualQuery(at as *const c_void, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        let base = m.BaseAddress as usize;
        if m.State == MEM_COMMIT && m.Type == MEM_MAPPED && m.RegionSize > 0 {
            let alloc = m.AllocationBase as usize;
            // The mapped file's name is asked once per allocation, not once per region.
            let matched = match last_alloc {
                Some((prev_alloc, prev_match)) if prev_alloc == alloc => prev_match,
                _ => {
                    // SAFETY: queries the mapped file name of a live MEM_MAPPED region.
                    let chars = unsafe {
                        K32GetMappedFileNameW(process, m.BaseAddress, buf.as_mut_ptr(), buf.len() as u32)
                    } as usize;
                    let is_match = chars > 0
                        && is_driver_cache(&String::from_utf16_lossy(&buf[..chars.min(buf.len())]));
                    last_alloc = Some((alloc, is_match));
                    is_match
                }
            };
            if matched {
                if let Some(prev) = out.last_mut()
                    && prev.0.saturating_add(prev.1) == base
                {
                    prev.1 = prev.1.saturating_add(m.RegionSize);
                } else {
                    out.push((base, m.RegionSize));
                }
            }
        }
        match base.checked_add(m.RegionSize) {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    out
}

/// Calls `VirtualUnlock` in [`PIECE`] chunks with [`PAUSE`] between them, so
/// page faults on other threads never wait long on the working-set lock.
fn take_out(base: usize, len: usize) {
    use windows_sys::Win32::System::Memory::VirtualUnlock;
    let mut offset = 0usize;
    while offset < len {
        let chunk = (len - offset).min(PIECE);
        // SAFETY: VirtualUnlock on an unlocked file-mapped view only moves its clean pages to
        // the standby list; the mapping and its data are unchanged.
        unsafe { VirtualUnlock((base + offset) as *const c_void, chunk) };
        offset += chunk;
        if offset < len {
            std::thread::sleep(PAUSE);
        }
    }
}

/// The current process's working set size in bytes (0 where it cannot be
/// asked).
fn working_set() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: the current process's handle and a struct of the size it names.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) } != 0 {
        counters.WorkingSetSize as u64
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_the_driver_cache() {
        assert!(is_driver_cache(
            r"\Device\HarddiskVolume3\Users\player\AppData\Local\NVIDIA\DXCache\a0b1c2d3.nvph"
        ));
        assert!(is_driver_cache(
            r"\Device\HarddiskVolume3\Users\player\AppData\LocalLow\NVIDIA\PerDriverVersion\DXCache\a0b1c2d3.bin"
        ));
        assert!(!is_driver_cache(r"\Device\HarddiskVolume3\Windows\System32\d3d12.dll"));
        assert!(!is_driver_cache(r"\Device\HarddiskVolume3\Users\player\AppData\Local\NVIDIA\GLCache\foo.bin"));
    }

    #[test]
    fn a_view_is_taken_out_once() {
        let found = vec![(0x1000_0000, 8 << 30), (0x9000_0000, 2 << 30)];
        assert_eq!(fresh(found.clone(), &[]), found);
        assert_eq!(fresh(found.clone(), &[0x1000_0000]), vec![(0x9000_0000, 2 << 30)]);
        assert!(fresh(found, &[0x1000_0000, 0x9000_0000]).is_empty());
    }

    #[test]
    fn the_switch_is_once_by_default_and_off_or_periodic_when_asked() {
        assert_eq!(parse_mode(None), Mode::Once);
        assert_eq!(parse_mode(Some("")), Mode::Once);
        assert_eq!(parse_mode(Some("once")), Mode::Once);
        assert_eq!(parse_mode(Some(" ONCE ")), Mode::Once);
        assert_eq!(parse_mode(Some("whenever")), Mode::Once);
        for off in ["0", "off", "OFF", " no ", "false"] {
            assert_eq!(parse_mode(Some(off)), Mode::Off, "{off:?}");
        }
        assert_eq!(parse_mode(Some("60")), Mode::Every(60));
        assert_eq!(parse_mode(Some(" 5 ")), Mode::Every(5));
    }
}
