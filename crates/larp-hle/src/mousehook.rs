//! Direct 1:1 mouse camera (`LARP_MOUSE_CAMERA=direct`, default on when MnK is
//! active), for build 1.0.2.1 (RVAs from the preferred base `0x140000000`). Set
//! `LARP_MOUSE_CAMERA=stick` (or `0`/`off`) to restore emulated right-stick
//! camera control (`gameinput::mouse`).
//!
//! Ported from Darner (`crates/darner-hle/src/mousehook.rs`, GPL-3.0,
//! TrustNo1, git.gtahub.st/trustno1/Darner): the look hook and the radial
//! wheel check.
//!
//! Hooks `look_pull` (`0x140e4e3d0`), the one consumer that fills the
//! `LookInputBlock` `(dHeading, dPitch)` radian deltas for both of the
//! title's look cameras. When it returns, the raw mouse motion since the last
//! call, times the sensitivity and the title's own zoom scale (`[block +
//! 0x30]`, `[block + 0x34]`), is added to the deltas `[block + 0x00]`
//! (heading) and `[block + 0x04]` (pitch): no stick, no dead zone, no
//! smoothing, no acceleration. While the weapon / radio wheel is open, or
//! the title has not asked for the camera lately (menus, the map), the mouse
//! goes to the right stick as before. Nothing is hooked unless the hook's
//! prologue matches that build's bytes.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

use larp_loader::callhook::{self, Regs};

use crate::modules::gameinput::mouse;

const PREFERRED: usize = 0x1_4000_0000;
const LOOK_PULL: usize = 0x00e4_e3d0;
const LOOK_PULL_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

const ENGINE_TIME_MS: usize = 0x0abb_ef40;
const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
const USER_PAUSE: usize = 0x0abb_e2e0;
const MENU_PAUSE: usize = 0x0abb_e2e1;
const SYS_PAUSE: usize = 0x0744_6278;
const LOCAL_PLAYER: usize = 0x0ab5_6e38;
const UI_HUD_MGR: usize = 0x0999_abd8;
const HUD_STD_STATE_VFN: usize = 0x04df_8430;

const HUD_QUICK_SELECT: u32 = 0x2c79_0e9c; // joaat("hud_quick_select"): weapon / equipment / radio wheel
const HUD_PAUSE_MENU: u32 = 0x01c4_6ad2; // joaat("pause_menu")
const HUD_SHOP_MENU: u32 = 0x4ce0_2008; // joaat("shop_menu")

/// Radians per mouse count at `sensitivity = 1.0` (Darner's default).
const DEFAULT_CAMERA_SENS: f32 = 0.0015;
/// The camera counts as live while the title asked for it this recently.
const LIVE_US: u64 = 100_000;
/// A second look camera that asks within this time gets the same motion.
const BLEND_US: u64 = 1_500;
/// Maximum age of the cached radial-wheel hint before falling back to a live HUD check.
const RADIAL_HINT_MAX_AGE_US: u64 = 50_000;

/// The image, once the look hook is in (0: not hooked).
static BASE: AtomicUsize = AtomicUsize::new(0);
static AFTER: AtomicUsize = AtomicUsize::new(0);
/// Cached radial-wheel flag refreshed on the 8 ms poll so `look_returned` avoids
/// walking the HUD table on the camera thread.
static RADIAL_WHEEL_CACHED: AtomicBool = AtomicBool::new(false);
static RADIAL_WHEEL_CACHED_US: AtomicU64 = AtomicU64::new(0);
/// Mouse counts not yet given to the camera.
///
/// One packed `(dx, dy)` in one `AtomicU64` (the [`AtomicPair`] ported from
/// `skuza-oss/vodka` `79a6612b`, `crates/larp-hle/src/mouselook.rs`): a
/// reader takes both from one swap, so a diagonal never tears between the x
/// of one packet and the y of the next (MnK camera stepping).
static CAM_MOTION: AtomicPair = AtomicPair::new();
/// When the title last asked for the camera (µs since [`START`]; 0: never).
static LAST_LOOK_US: AtomicU64 = AtomicU64::new(0);
/// `(block, when, dx, dy)` of the last hand-out, for the second camera.
static BLEND_LATCH: Mutex<(usize, u64, i32, i32)> = Mutex::new((0, 0, 0, 0));
static START: LazyLock<Instant> = LazyLock::new(Instant::now);

fn parse_direct_camera(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => true,
        Some(v) if v.is_empty() => true,
        Some(v) => !matches!(v.as_str(), "0" | "off" | "false" | "no" | "stick" | "emulated"),
    }
}

/// `LARP_MOUSE_RAW_THREAD`: the dedicated raw-input thread is on unless the
/// value is `0`/`off`/`false`/`no` (then the title window's own
/// `PeekMessageA` pump reads `WM_INPUT`, as before).
fn parse_raw_thread(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => true,
        Some(v) if v.is_empty() => true,
        Some(v) => !matches!(v.as_str(), "0" | "off" | "false" | "no"),
    }
}

/// A packed `(dx, dy)` of 32-bit mouse counts in one `AtomicU64`.
///
/// GPL-3.0: ported from `skuza-oss/vodka` `79a6612b`
/// (`crates/larp-hle/src/mouselook.rs`), which packs the two relative
/// counts in one atomic so a diagonal never tears; the direct camera here
/// takes them with one swap.
#[derive(Debug, Default)]
struct AtomicPair(AtomicU64);

impl AtomicPair {
    const fn new() -> AtomicPair {
        AtomicPair(AtomicU64::new(0))
    }

    #[inline]
    fn pack(dx: i32, dy: i32) -> u64 {
        ((dx as u32 as u64) << 32) | (dy as u32 as u64)
    }

    #[inline]
    fn unpack(value: u64) -> (i32, i32) {
        ((value >> 32) as u32 as i32, (value & 0xFFFF_FFFF) as u32 as i32)
    }

    /// Adds `(dx, dy)`, each wrapping as the counts do on a fast flick.
    fn add(&self, dx: i32, dy: i32) {
        let mut current = self.0.load(Ordering::Relaxed);
        loop {
            let (cx, cy) = Self::unpack(current);
            let next = Self::pack(cx.wrapping_add(dx), cy.wrapping_add(dy));
            match self.0.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return,
                Err(seen) => current = seen,
            }
        }
    }

    /// Takes both counts, leaving none.
    fn take(&self) -> (i32, i32) {
        Self::unpack(self.0.swap(0, Ordering::AcqRel))
    }

    /// Drops the pending motion.
    fn clear(&self) {
        self.0.store(0, Ordering::Release);
    }

    /// The pending motion, not taken.
    #[cfg(test)]
    fn peek(&self) -> (i32, i32) {
        Self::unpack(self.0.load(Ordering::Acquire))
    }
}

/// Dedicated raw-input thread (`LARP_MOUSE_RAW_THREAD`, default on), started
/// with the direct camera: zero cost with a controller (the thread sleeps in
/// `GetMessageW`, and `mouse::add_raw_motion` drops anything while the mouse
/// is not captured).
static RAW_THREAD_WANTED: LazyLock<bool> =
    LazyLock::new(|| parse_raw_thread(std::env::var("LARP_MOUSE_RAW_THREAD").ok().as_deref()));

/// Direct 1:1 mouse camera is on by default when mouse and keyboard are active,
/// unless opted out via `LARP_MOUSE_CAMERA=stick|0|off|false|emulated`.
static WANTED: LazyLock<bool> = LazyLock::new(|| {
    mouse::mnk_enabled() && parse_direct_camera(std::env::var("LARP_MOUSE_CAMERA").ok().as_deref())
});
/// Radians per count at `sensitivity = 1.0` (`LARP_MOUSE_CAMERA_SENS`).
static CAMERA_SENS: LazyLock<f32> = LazyLock::new(|| {
    std::env::var("LARP_MOUSE_CAMERA_SENS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && (0.00005..=0.05).contains(v))
        .unwrap_or(DEFAULT_CAMERA_SENS)
});

thread_local! {
    /// Calls of `look_pull` under way on this thread: `(real_ret, block)`.
    static LOOK_CALLS: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

fn now_us() -> u64 {
    START.elapsed().as_micros() as u64 + 1
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

/// The mapped image's size, from its headers.
fn image_size(base: usize) -> usize {
    // SAFETY: a mapped image keeps its headers: `e_lfanew` at 0x3c, and the
    // 64-bit optional header's `SizeOfImage` at NT headers + 0x50.
    unsafe {
        let nt = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((nt + 0x50) as *const u32).read_unaligned() as usize
    }
}

fn bytes(base: usize, rva: usize, n: usize) -> Vec<u8> {
    if rva.saturating_add(n) > image_size(base) {
        return Vec::new();
    }
    // SAFETY: inside the mapped image, whose headers gave its size.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, n) }.to_vec()
}

/// Whether the direct 1:1 mouse camera hook is installed (`LARP_MOUSE_CAMERA=direct`).
pub fn active() -> bool {
    BASE.load(Ordering::Acquire) != 0
}

/// Refreshes the cached radial-wheel state from the 8 ms input poll thread.
pub fn refresh_radial_wheel_cache() -> bool {
    let open = is_radial_wheel_active();
    RADIAL_WHEEL_CACHED.store(open, Ordering::Relaxed);
    RADIAL_WHEEL_CACHED_US.store(now_us(), Ordering::Release);
    open
}

fn cached_radial_wheel_active() -> bool {
    let last = RADIAL_WHEEL_CACHED_US.load(Ordering::Acquire);
    if last != 0 && now_us().saturating_sub(last) <= RADIAL_HINT_MAX_AGE_US {
        RADIAL_WHEEL_CACHED.load(Ordering::Relaxed)
    } else {
        is_radial_wheel_active()
    }
}

/// Raw mouse motion (counts), from `WM_INPUT` while the mouse is captured.
pub fn add_motion(dx: i32, dy: i32) {
    if BASE.load(Ordering::Relaxed) != 0 {
        CAM_MOTION.add(dx, dy);
    }
}

/// Drops motion not yet given to the camera (the mouse was let go).
pub fn clear_motion() {
    CAM_MOTION.clear();
}

/// Whether the mouse turns the camera directly now: the hook is in, the
/// title asked for the camera lately, and no weapon / radio wheel is open.
/// Otherwise the mouse goes to the right stick.
pub fn camera_live() -> bool {
    if BASE.load(Ordering::Relaxed) == 0 || mouse::right_stick_mouse_active() {
        return false;
    }
    let last = LAST_LOOK_US.load(Ordering::Relaxed);
    last != 0 && now_us().saturating_sub(last) < LIVE_US && !cached_radial_wheel_active()
}

/// The motion since the last hand-out; repeated for the second camera that
/// asks within [`BLEND_US`]. Motion gathered while the camera was not asked
/// for (menus, the map) is dropped, so the view does not jump afterwards.
fn take_motion(block: usize) -> (i32, i32) {
    let now = now_us();
    let last = LAST_LOOK_US.swap(now, Ordering::Relaxed);
    let mut latch = BLEND_LATCH.lock().unwrap_or_else(|e| e.into_inner());
    let (last_block, last_us, last_dx, last_dy) = *latch;
    if block != last_block && last_block != 0 && now.saturating_sub(last_us) < BLEND_US {
        return (last_dx, last_dy);
    }
    let (dx, dy) = CAM_MOTION.take();
    let (dx, dy) = if last == 0 || now.saturating_sub(last) >= LIVE_US { (0, 0) } else { (dx, dy) };
    *latch = (block, now, dx, dy);
    (dx, dy)
}

unsafe extern "C" fn look_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers and stack return slot.
    let regs = unsafe { &mut *regs };
    let block = regs.rcx;
    if !ptr_ok(block) {
        return;
    }
    LOOK_CALLS.with(|c| c.borrow_mut().push((regs.ret, block)));
    regs.ret = AFTER.load(Ordering::Relaxed) as u64;
}

unsafe extern "C" fn look_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, block)) = LOOK_CALLS.with(|c| c.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: `after_code`'s return-address slot on the stack.
    unsafe { *slot = ret };

    if !mouse::mouse_captured() {
        clear_motion();
        LAST_LOOK_US.store(now_us(), Ordering::Relaxed);
        return;
    }
    if cached_radial_wheel_active() || mouse::right_stick_mouse_active() {
        clear_motion();
        return;
    }
    let (dx, dy) = take_motion(block as usize);
    if dx == 0 && dy == 0 {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        let base = BASE.load(Ordering::Relaxed);
        let sens = *CAMERA_SENS * mouse::camera_look_sensitivity();
        let invert_y = mouse::look_invert_y();
        // SAFETY: `block` is the live `LookInputBlock` whose callee just
        // filled `+0x00..+0x38`; `base + ENGINE_TIME_MS` lies inside mapped `.data`.
        unsafe {
            let zoom_x = (block as *const u8).add(0x30).cast::<f32>().read_unaligned();
            let zoom_y = (block as *const u8).add(0x34).cast::<f32>().read_unaligned();
            let sx = if zoom_x.is_finite() && (0.02..=2.0).contains(&zoom_x) { zoom_x } else { 1.0 };
            let sy = if zoom_y.is_finite() && (0.02..=2.0).contains(&zoom_y) { zoom_y } else { 1.0 };
            // Z up, right handed: the mouse right (+dx) turns clockwise
            // (-heading), the mouse up (-dy) raises the pitch.
            let dh = -(dx as f32) * sens * sx;
            let dp = if invert_y { dy as f32 } else { -(dy as f32) } * sens * sy;
            let heading_ptr = (block as *mut u8).cast::<f32>();
            let pitch_ptr = (block as *mut u8).add(0x04).cast::<f32>();
            let cur_h = heading_ptr.read_unaligned();
            let cur_p = pitch_ptr.read_unaligned();
            heading_ptr.write_unaligned(if cur_h.is_finite() { cur_h + dh } else { dh });
            pitch_ptr.write_unaligned(if cur_p.is_finite() { cur_p + dp } else { dp });
            // The block's "looked lately" fields, as a stick that moved.
            let now_ms = ((base + ENGINE_TIME_MS) as *const u32).read_unaligned();
            (block as *mut u8).add(0x8c).cast::<f32>().write_unaligned(1.0);
            (block as *mut u8).add(0x90).cast::<u32>().write_unaligned(now_ms);
            (block as *mut u8).add(0x94).write(1);
        }
    });
}

/// Whether the HUD component `hash` is shown, from the HUD manager's sorted
/// table (`count` entries at `entries`).
unsafe fn hud_comp_visible(base: usize, entries: u64, count: usize, hash: u32) -> bool {
    let (mut lo, mut hi) = (0usize, count);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = entries + (mid * 16) as u64;
        // SAFETY: the caller checked `entries` points at a table of `count` entries.
        let entry_hash = unsafe { (entry as *const u32).read_unaligned() };
        match entry_hash.cmp(&hash) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                // SAFETY: each pointer is checked before it is read through.
                unsafe {
                    let comp = ((entry + 8) as *const u64).read_unaligned();
                    if !ptr_ok(comp) {
                        return false;
                    }
                    let vtbl = (comp as *const u64).read_unaligned();
                    if !ptr_ok(vtbl)
                        || ((vtbl + 0x28) as *const u64).read_unaligned()
                            != (base + HUD_STD_STATE_VFN) as u64
                    {
                        return false;
                    }
                    if ((comp + 0x3a) as *const u8).read() != 2
                        || ((comp + 0x38) as *const u16).read_unaligned() != 0
                    {
                        return false;
                    }
                    let vis = ((comp + 0x34) as *const u32).read_unaligned();
                    return (vis & 2) != 0 || (vis & 1) == 0;
                }
            }
        }
    }
    false
}

/// The HUD table, when it is there: `(entries, count)`.
unsafe fn hud_table(base: usize) -> Option<(u64, usize)> {
    // SAFETY: `base + UI_HUD_MGR` lies in the known build's `.data`; the
    // manager is checked before it is read through.
    unsafe {
        let mgr = ((base + UI_HUD_MGR) as *const u64).read_unaligned();
        if !ptr_ok(mgr) {
            return None;
        }
        let entries = ((mgr + 0x20) as *const u64).read_unaligned();
        let count = ((mgr + 0x28) as *const u16).read_unaligned() as usize;
        ((1..=4096).contains(&count) && ptr_ok(entries)).then_some((entries, count))
    }
}

/// Whether the title shows its weapon / equipment / radio wheel
/// (`hud_quick_select`), and no pause or shop menu.
pub fn is_radial_wheel_active() -> bool {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return false;
    }
    // SAFETY: `BASE` is set only for the known build; the RVAs lie in its `.data`.
    unsafe {
        if *((base + UI_FRONTEND_ACTIVE) as *const u8) != 0
            || *((base + USER_PAUSE) as *const u8) != 0
            || *((base + MENU_PAUSE) as *const u8) != 0
            || *((base + SYS_PAUSE) as *const u8) != 0
            || ((base + LOCAL_PLAYER) as *const u64).read_unaligned() == 0
        {
            return false;
        }
        if let Some((entries, count)) = hud_table(base) {
            if hud_comp_visible(base, entries, count, HUD_PAUSE_MENU)
                || hud_comp_visible(base, entries, count, HUD_SHOP_MENU)
            {
                return false;
            }
            return hud_comp_visible(base, entries, count, HUD_QUICK_SELECT);
        }
    }
    false
}

/// Places the look hook when `LARP_MOUSE_CAMERA=direct` and the image is
/// build 1.0.2.1 (its hook's prologue matches).
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(base: usize) {
    if !*WANTED {
        return;
    }
    let found = bytes(base, LOOK_PULL, LOOK_PULL_PROLOGUE.len());
    if found != LOOK_PULL_PROLOGUE {
        tracing::warn!(
            ?found,
            "mouse camera: the title's look function differs (another build?): the mouse stays on the right stick"
        );
        return;
    }
    let stub = match callhook::after_stub(look_returned) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "mouse camera: no direct camera (after_stub failed)");
            return;
        }
    };
    AFTER.store(stub, Ordering::Relaxed);
    BASE.store(base, Ordering::Release);
    // SAFETY: the caller's promise; `hook_entry` checks the 8-byte prologue again.
    match unsafe { callhook::hook_entry(base + LOOK_PULL, &LOOK_PULL_PROLOGUE, look_entered) } {
        Ok(()) => {
            tracing::info!(
                at = format_args!("{:#x}", PREFERRED + LOOK_PULL),
                radians_per_count = *CAMERA_SENS,
                "mouse camera: direct 1:1 camera hook installed (LARP_MOUSE_CAMERA=direct)"
            );
            // The dedicated raw-input thread, once the camera's hook is in.
            start_raw_thread();
        }
        Err(e) => {
            BASE.store(0, Ordering::Release);
            tracing::warn!(error = %e, "mouse camera: hook not placed; the mouse stays on the right stick");
        }
    }
}

/// Whether the dedicated raw-input thread owns `WM_INPUT`
/// (`LARP_MOUSE_RAW_THREAD`): the title window then leaves Raw Input's
/// registration to it (`mouse::register_raw_mouse`).
pub fn raw_thread_owns_input() -> bool {
    RAW_INPUT_OWNED.load(Ordering::Acquire)
}

/// Set once the raw-input thread's `RIDEV_INPUTSINK` registration has
/// succeeded.
static RAW_INPUT_OWNED: AtomicBool = AtomicBool::new(false);

/// Starts the dedicated raw-input thread when the direct camera is in and
/// `LARP_MOUSE_RAW_THREAD` leaves it on.
///
/// GPL-3.0: the dedicated raw-input thread and its `RIDEV_INPUTSINK`
/// message-only window are adapted from `skuza-oss/vodka` `79a6612b`
/// (`crates/larp-hle/src/mouselook.rs`, `vodka-raw-mouse`), via
/// `larpcity/larp` `mousehook`.
fn start_raw_thread() {
    if !*RAW_THREAD_WANTED {
        tracing::info!("mouse camera: LARP_MOUSE_RAW_THREAD off; WM_INPUT stays on the title window");
        return;
    }
    match std::thread::Builder::new().name("larp-raw-mouse".into()).spawn(raw_mouse_thread) {
        Ok(_) => tracing::info!("mouse camera: dedicated raw-input thread (larp-raw-mouse, RIDEV_INPUTSINK)"),
        Err(e) => tracing::warn!(error = %e, "mouse camera: no raw-input thread; WM_INPUT stays on the title window"),
    }
}

#[cfg(windows)]
fn raw_mouse_thread() {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::Input::{RAWINPUTDEVICE, RIDEV_INPUTSINK, RegisterRawInputDevices};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DispatchMessageW, GetMessageW, HWND_MESSAGE, MSG, RegisterClassW, TranslateMessage, WNDCLASSW,
    };

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }

    let class = wide("larp-raw-mouse");
    // SAFETY: the process's own module handle; a static window callback; the
    // message-only window and its events are ours for the process's life.
    unsafe {
        let instance = GetModuleHandleW(std::ptr::null());
        let wc = WNDCLASSW {
            lpfnWndProc: Some(raw_mouse_window),
            hInstance: instance,
            lpszClassName: class.as_ptr(),
            ..std::mem::zeroed()
        };
        // (A class left registered by an earlier run is harmless.)
        RegisterClassW(&wc);
        let hwnd: HWND = CreateWindowExW(
            0,
            class.as_ptr(),
            std::ptr::null(),
            0,
            0,
            0,
            0,
            0,
            HWND_MESSAGE,
            std::ptr::null_mut(),
            instance,
            std::ptr::null(),
        );
        if hwnd.is_null() {
            tracing::warn!("mouse camera: no message-only raw-input window; WM_INPUT stays on the title window");
            return;
        }
        let rid = RAWINPUTDEVICE {
            usUsagePage: 0x01, // HID_USAGE_PAGE_GENERIC
            usUsage: 0x02,     // HID_USAGE_GENERIC_MOUSE
            // The sink keeps WM_INPUT coming while the title is not
            // foreground; the title window's registration is replaced.
            dwFlags: RIDEV_INPUTSINK,
            hwndTarget: hwnd,
        };
        if RegisterRawInputDevices(&rid, 1, std::mem::size_of::<RAWINPUTDEVICE>() as u32) == 0 {
            tracing::warn!(
                "mouse camera: RegisterRawInputDevices failed on the raw-input thread; WM_INPUT stays on the title \
                 window"
            );
            return;
        }
        RAW_INPUT_OWNED.store(true, Ordering::Release);
        let mut msg: MSG = std::mem::zeroed();
        // Event-driven (`GetMessageW` blocks): no polling spin when the
        // mouse is still, so this thread is free with a controller.
        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

#[cfg(windows)]
unsafe extern "system" fn raw_mouse_window(
    hwnd: windows_sys::Win32::Foundation::HWND,
    msg: u32,
    wparam: windows_sys::Win32::Foundation::WPARAM,
    lparam: windows_sys::Win32::Foundation::LPARAM,
) -> windows_sys::Win32::Foundation::LRESULT {
    if msg == windows_sys::Win32::UI::WindowsAndMessaging::WM_INPUT {
        read_raw_motion(lparam);
        return 0;
    }
    // SAFETY: the default handler for everything else.
    unsafe { windows_sys::Win32::UI::WindowsAndMessaging::DefWindowProcW(hwnd, msg, wparam, lparam) }
}

/// Reads one `WM_INPUT` mouse packet from the raw-input thread's window and
/// gives its relative counts to the mouse controls (the right-stick hold,
/// the vehicle's motion, and the direct camera, via
/// `mouse::add_raw_motion`).
#[cfg(windows)]
fn read_raw_motion(lparam: windows_sys::Win32::Foundation::LPARAM) {
    use std::mem::size_of;
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTHEADER, RID_INPUT, RIM_TYPEMOUSE,
    };
    let mut raw = std::mem::MaybeUninit::<RAWINPUT>::zeroed();
    let mut size = size_of::<RAWINPUT>() as u32;
    // SAFETY: `raw` is sized for the largest raw packet; `lparam` is the
    // packet handle from a WM_INPUT of our own window.
    let got = unsafe {
        GetRawInputData(
            lparam as HRAWINPUT,
            RID_INPUT,
            raw.as_mut_ptr().cast(),
            &mut size,
            size_of::<RAWINPUTHEADER>() as u32,
        )
    };
    if got == u32::MAX {
        return;
    }
    // SAFETY: the call filled `raw` for the packet the header names.
    let raw = unsafe { raw.assume_init() };
    if raw.header.dwType != RIM_TYPEMOUSE as u32 {
        return;
    }
    // SAFETY: a mouse packet (the header says so).
    let m = unsafe { raw.data.mouse };
    if m.usFlags & 1 != 0 || (m.lLastX == 0 && m.lLastY == 0) {
        return;
    }
    mouse::add_raw_motion(m.lLastX, m.lLastY);
}

#[cfg(not(windows))]
fn start_raw_thread() {
    // (No raw-input thread off Windows; the flag stays unread.)
    let _ = *RAW_THREAD_WANTED;
}

#[cfg(test)]
mod tests {
    use super::{AtomicPair, parse_direct_camera, parse_raw_thread};

    #[test]
    fn direct_camera_defaults_on_with_stick_opt_out() {
        assert!(parse_direct_camera(None));
        assert!(parse_direct_camera(Some("")));
        assert!(parse_direct_camera(Some("direct")));
        assert!(parse_direct_camera(Some("1")));
        assert!(parse_direct_camera(Some("native")));
        assert!(!parse_direct_camera(Some("stick")));
        assert!(!parse_direct_camera(Some("emulated")));
        assert!(!parse_direct_camera(Some("0")));
        assert!(!parse_direct_camera(Some("off")));
        assert!(!parse_direct_camera(Some("false")));
        assert!(!parse_direct_camera(Some(" OFF ")));
    }

    #[test]
    fn the_raw_input_thread_is_on_unless_told_otherwise() {
        for on in [None, Some(""), Some("1"), Some("on"), Some(" ON "), Some("yes")] {
            assert!(parse_raw_thread(on), "{on:?} leaves it on");
        }
        for off in ["0", "off", "OFF", "false", "no", " 0 "] {
            assert!(!parse_raw_thread(Some(off)), "{off:?} disables the thread");
        }
    }

    #[test]
    fn an_atomic_pair_packs_unpacks_and_wraps_each_axis() {
        let pair = AtomicPair::new();
        assert_eq!(pair.peek(), (0, 0));
        pair.add(3, 4);
        assert_eq!(pair.peek(), (3, 4));
        pair.add(-1, 2);
        assert_eq!(pair.peek(), (2, 6));
        // Negative deltas round-trip (the sign bit of each 32-bit half).
        let pair = AtomicPair::new();
        pair.add(-7, -9);
        assert_eq!(pair.peek(), (-7, -9));
        // One axis wrapping does not touch the other.
        let pair = AtomicPair::new();
        pair.add(i32::MAX, 1);
        pair.add(1, 1);
        assert_eq!(pair.peek(), (i32::MIN, 2));
    }

    #[test]
    fn an_atomic_pair_takes_and_clears() {
        let pair = AtomicPair::new();
        pair.add(11, -13);
        assert_eq!(pair.take(), (11, -13));
        assert_eq!(pair.peek(), (0, 0), "take leaves none");
        pair.add(5, 6);
        pair.clear();
        assert_eq!(pair.take(), (0, 0));
    }
}
