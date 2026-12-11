//! Frame generation between the title's presented frames, by one of two
//! generators: NVIDIA's DLSS frame generation, or AMD's FSR frame
//! generation ([`crate::fsrfg`]). How many frames are generated to each of
//! the title's (none, or one to five: 2x to 6x) and by which
//! generator are asked for at any time ([`ask`], [`ask_generator`], from the
//! layer's settings: at the start and from its menu), within what the
//! generator offers ([`offered`]: DLSS up to five, FSR one); off until
//! asked. Unless one is named, DLSS generates where NGX offers frame
//! generation, else FSR where AMD's runtime does. Either generator works
//! with either of the layer's upscalers: both answer the title's upscaler
//! dispatch, which gives frame generation its inputs.
//!
//! DittoSR's generator ([`Generator::Ditto`]) is the FSR path
//! ([`crate::fsrfg`]) on DittoSR's runtime ([`crate::ffx::Library::Ditto`]),
//! one frame to each of the title's. It is named, never the default.
//!
//! DLSS's feature is NGX's frame generation, made and evaluated through the
//! same core the upscaler uses ([`crate::dlss`]); nothing of NVIDIA's is
//! linked. FSR's context is made and driven through AMD's runtime
//! ([`crate::ffx`]). Both write into the same pictures of ours, and need
//! the same three things of each of the title's frames:
//!
//! - its depth and motion vectors, which the title names in its upscaler
//!   dispatch and may write again before its present: [`dispatched`] copies
//!   them, in the title's list where the dispatch stands, into textures of
//!   ours;
//! - its camera, read from the title's viewport record at the same point
//!   (through what `apps/larp` set with [`set_camera_source`]);
//! - its final picture, which is what the title presents: [`present`].
//!
//! The title records a frame's dispatch, submits its lists and presents on
//! different threads, and it records the next frame while this one is still
//! to be presented; so what [`dispatched`] gathers waits by title list until
//! that list is submitted ([`submitted`], on the thread that also presents).
//!
//! At a present the frames between the last picture and this one are
//! generated on a list of ours and the first is shown at once; the others
//! and the title's own picture, kept in a texture of ours, are shown at
//! even steps of the title's frame time by a thread of ours ([`pacer`]).
//! The title's present call never waits for any of it.
//!
//! Where the title presents more planes than its picture (`crate::planes`:
//! its interface, of another size), frames are generated from the picture
//! alone, at its own size. The other planes are copied into textures of
//! ours at the present, since the title draws into its own again before
//! the last of the frame's pictures is shown, and every picture shown is
//! drawn over the window with those copies blended over it: the generated
//! ones carry the interface of the frame they lead up to, and no interface
//! goes through the generation.
//!
//! A count asked for is taken at the title's next present ([`switch`]),
//! the one point where nothing of ours is between two of its frames but
//! what still waits to be shown of the last, which every present catches
//! up with:
//!
//! - on: the presenting side ([`Presenting`]) is made there and the pacer
//!   started; inputs gathered before are let go, so the first frame
//!   generated to is one whose dispatch was copied after; the feature is
//!   made at the first frame with inputs;
//! - off: what waits of the last frame is caught up with, our lists are
//!   waited for, and the presenting side, the feature, our pictures and
//!   input copies are released; the title's presents go the plain way, as
//!   in a run that never had frame generation;
//! - from one count to another: the feature stays, since the count is
//!   given to it with each evaluation (`DLSSG.MultiFrameCount`), not at its
//!   making; our pictures are made again for the new count and its next
//!   evaluation starts anew;
//! - from one generator to the other: the other's feature is made at the
//!   next frame with inputs, and the one before goes once the lists that
//!   named it have run; the generation starts anew.
//!
//! A generator given up after failures ([`give_up`]) goes off at the next
//! present and stays off: a count asked of it later is not taken, and
//! [`offered`] says why; unless one is named, the other generates if it
//! can. A feature a generator refuses to make is not asked of it again
//! for the same picture, render size and flags; it steps aside meanwhile,
//! and the other does not take over.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_COMMAND_QUEUE_FLAG_NONE, D3D12_COMMAND_QUEUE_PRIORITY_HIGH, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL,
    D3D12_FENCE_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES, ID3D12CommandAllocator, ID3D12CommandList,
    ID3D12CommandQueue, ID3D12Fence, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::core::Interface;

use crate::dlss::{Map, Params, init_result_text, result_text, succeeded};
use crate::host::{Host, HostList, transition};
use crate::object::This;

/// `NVSDK_NGX_Feature_FrameGeneration`.
const NGX_FEATURE_FRAME_GENERATION: i32 = 11;

/// The most frames generated to one of the title's (a 6x rate).
const MOST_GENERATED: u32 = 5;

/// The state our input copies are in between the lists that use them.
const INPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// The state our pictures (the kept frame and the generated ones) are in
/// between the lists that use them: the two they are shown from, a copy
/// where a picture has the window's size and nothing lies over it, a draw
/// where not.
const PICTURE_REST: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0);

/// The state our copies of the planes over the picture are in between the
/// lists that use them: the one they are drawn from.
const OVER_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

/// Evaluations that fail in a row before a generator is given up for the
/// run.
const FAILURES_TO_GIVE_UP: u32 = 8;

/// The frames FSR generates to one of the title's: the one between two of
/// them (`frame-interpolation.md`).
const FSR_MOST: u32 = 1;

/// What generates the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generator {
    /// NVIDIA's, through NGX.
    Dlss,
    /// AMD's, through its FidelityFX runtime ([`crate::fsrfg`]).
    Fsr,
    /// The layer's own, from the title's motion vectors ([`crate::mvfg`]).
    Mvfg,
    /// DittoSR's, through its runtime, on the same path as AMD's.
    Ditto,
}

impl Generator {
    const ALL: [Generator; 4] = [Generator::Dlss, Generator::Fsr, Generator::Mvfg, Generator::Ditto];

    fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Generator::Dlss => "DLSS",
            Generator::Fsr => "FSR",
            Generator::Mvfg => "MVFG",
            Generator::Ditto => "DittoSR",
        }
    }

    /// What the card's time in its generation goes under
    /// (`crate::cardzones`).
    fn card_name(self) -> &'static str {
        match self {
            Generator::Dlss => "layer: DLSS frame generation",
            Generator::Fsr => "layer: FSR frame generation",
            Generator::Mvfg => "layer: MVFG frame generation",
            Generator::Ditto => "layer: DittoSR frame generation",
        }
    }

    /// The FidelityFX runtime of a generator on the FSR path.
    fn library(self) -> crate::ffx::Library {
        match self {
            Generator::Ditto => crate::ffx::Library::Ditto,
            _ => crate::ffx::Library::Amd,
        }
    }
}

/// The count last given to [`ask`].
static ASKED: AtomicU32 = AtomicU32::new(0);

/// The generator last given to [`ask_generator`]: 1 DLSS, 2 FSR, 3 MVFG,
/// 4 DittoSR, 0 the default.
static ASKED_GENERATOR: AtomicU32 = AtomicU32::new(0);

/// [`prepare`]'s findings by generator: the raw hardware/driver most frames
/// each generates to one of the title's, or why it is not there.
/// (`crate::mfg::effective_max_generated` is applied dynamically so late
/// `nvngx_dlssg.dll` loads on Ada/Blackwell are never frozen at 2x.)
static OFFERED: [OnceLock<Result<u32, String>>; 4] = [const { OnceLock::new() }; 4];

/// The versions of FSR frame generation AMD's runtime offers on the card,
/// newest first; and the one it runs for the last context made.
static FSR_VERSIONS: OnceLock<Vec<String>> = OnceLock::new();
static FSR_RUNS: Mutex<Option<String>> = Mutex::new(None);

/// Why a generator was given up for the run, once it was.
static GAVE_UP: [OnceLock<String>; 4] = [const { OnceLock::new() }; 4];

/// Frame generation does without [`prepare`] only where the layer does not
/// answer the title's upscaler.
const NO_UPSCALER: &str =
    "the layer does not answer the title's upscaler, and the frame's depth and motion vectors come from its dispatch";

const NO_CAMERA_HOOK: &str = "no hook for this build (the title's viewport records): no camera";

/// `generator` can generate in this run.
fn can(generator: Generator) -> bool {
    GAVE_UP[generator.index()].get().is_none() && matches!(OFFERED[generator.index()].get(), Some(Ok(_)))
}

/// The most frames `generator` can generate to one of the title's, or why
/// it cannot in this run.
fn offered_by(generator: Generator) -> Result<u32, String> {
    if let Some(why) = GAVE_UP[generator.index()].get() {
        return Err(format!("given up for the rest of the run: {why}"));
    }
    let raw = OFFERED[generator.index()].get().cloned().unwrap_or_else(|| Err(NO_UPSCALER.to_owned()))?;
    Ok(match generator {
        Generator::Dlss => crate::mfg::effective_max_generated(raw).clamp(1, MOST_GENERATED),
        _ => raw,
    })
}

/// The generator [`ask_generator`] named; unless it named one, DLSS where it
/// can generate, else FSR where it can.
fn chosen() -> Generator {
    match ASKED_GENERATOR.load(Relaxed) {
        1 => Generator::Dlss,
        2 => Generator::Fsr,
        3 => Generator::Mvfg,
        4 => Generator::Ditto,
        _ if !can(Generator::Dlss) && can(Generator::Fsr) => Generator::Fsr,
        _ => Generator::Dlss,
    }
}

/// The generator that generates when frames are asked for, and the most
/// frames it can generate to one of the title's (DLSS 1 to 3, FSR 1); or
/// why there is no frame generation in this run (no upscaler of the
/// layer's, no camera hook, an old driver, no AMD runtime, given up after
/// failures, ...).
pub fn offered() -> Result<(Generator, u32), String> {
    let generator = chosen();
    offered_by(generator).map(|most| (generator, most)).map_err(|why| {
        if ASKED_GENERATOR.load(Relaxed) == 0 {
            let fsr = offered_by(Generator::Fsr).err().unwrap_or_default();
            format!("DLSS: {why}; FSR: {fsr}")
        } else {
            format!("{}: {why}", generator.name())
        }
    })
}

/// Asks for `count` frames generated to each of the title's (0: off), from
/// any thread at any time; taken at the title's next present. What will be
/// generated: `count` within what [`offered`] says, 0 where it offers none.
pub fn ask(count: u32) -> u32 {
    ASKED.store(count.min(MOST_GENERATED), Relaxed);
    wanted().1
}

/// Asks for a generator (1 DLSS, 2 FSR, 3 MVFG, 4 DittoSR; `None`: the
/// default, DLSS where it can generate, else FSR), from any thread at any
/// time; taken at the title's next present.
pub fn ask_generator(which: Option<u32>) {
    ASKED_GENERATOR.store(
        match which {
            Some(n @ (1..=4)) => n,
            _ => 0,
        },
        Relaxed,
    );
}

/// For the settings menu: how frame generation stands against what was
/// asked for, and which generator generates; empty while none is asked for.
pub fn status() -> String {
    let asked = asked();
    if asked == 0 {
        return String::new();
    }
    if let Some(said) = crate::slfg::status() {
        return said;
    }
    let (generator, most) = match offered() {
        Ok(found) => found,
        Err(why) => return larp_core::i18n::format("status.not_there", &[&why]),
    };
    // The layer's upscaler, whose dispatch gives the inputs: as the title
    // was last told, without fixing what it is told first.
    if !crate::dlss::on() {
        return larp_core::i18n::text("status.fg_needs_upscaler").to_owned();
    }
    let count = asked.min(most);
    let mut said = if (running(), generated_each()) != (Some(generator), count) {
        larp_core::i18n::format("status.fg_next_present", &[&generator.name()])
    } else {
        match generator {
            Generator::Dlss => larp_core::i18n::format("status.fg_dlss_active", &[&count, &(count + 1)]),
            Generator::Fsr => larp_core::i18n::format("status.fg_fsr_active", &[&count, &(count + 1), &fsr_version()]),
            Generator::Mvfg => larp_core::i18n::format("status.fg_mvfg_active", &[&count, &(count + 1)]),
            Generator::Ditto => larp_core::i18n::format("status.fg_ditto_active", &[&count, &(count + 1)]),
        }
    };
    if asked > most {
        said.push(' ');
        said.push_str(&larp_core::i18n::format("status.fg_most", &[&(most + 1)]));
    }
    if generator == Generator::Dlss
        && let Some(note) = crate::mfg::status_note()
    {
        said.push(' ');
        said.push_str(&note);
    }
    said
}

/// The version of FSR frame generation that runs: the one AMD's runtime
/// named for the last context made, else the newest it offers, which it
/// makes unless told otherwise.
fn fsr_version() -> String {
    held(&FSR_RUNS).clone().unwrap_or_else(|| {
        FSR_VERSIONS.get().and_then(|v| v.first()).map_or_else(|| "?".to_owned(), |v| format!("{v} (offered)"))
    })
}

/// What was asked for.
fn asked() -> u32 {
    ASKED.load(Relaxed)
}

/// The generator asked for, and the count asked for within what it offers.
fn wanted() -> (Generator, u32) {
    let generator = chosen();
    match offered_by(generator) {
        Ok(most) if can(generator) => (generator, asked().min(most)),
        _ => (generator, 0),
    }
}

/// The frames generated to each of the title's as of its last present (0:
/// off), and the generator (its index and one; 0: off); changed only by
/// [`switch`], under the lock of [`PRESENTING`], which holds a presenting
/// side exactly while they are not 0.
static GENERATED_EACH: AtomicU32 = AtomicU32::new(0);
static RUNNING: AtomicU32 = AtomicU32::new(0);

/// The frames generated to each of the title's now (0: off).
pub fn generated_each() -> u32 {
    GENERATED_EACH.load(Relaxed)
}

/// The generator that generates now.
pub fn running() -> Option<Generator> {
    Generator::ALL.into_iter().find(|g| g.index() as u32 + 1 == RUNNING.load(Relaxed))
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's camera for the frame it is drawing: its camera matrix (rows
/// right, up, back and position in the world; a point of the camera's
/// space times the matrix is the point in the world) and its projection's
/// near and far distance, vertical field of view in degrees and aspect.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub matrix: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect: f32,
}

static CAMERA_SOURCE: OnceLock<fn() -> Option<Camera>> = OnceLock::new();

/// Sets what reads the title's camera on the thread that records its
/// upscaler dispatch. Without one no frame is generated.
pub fn set_camera_source(source: fn() -> Option<Camera>) {
    let _ = CAMERA_SOURCE.set(source);
}

/// Asks each generator whether it is there, and keeps the answers for
/// [`offered`]: NGX, once [`crate::dlss::prepare`] made it ready, and AMD's
/// runtime, once [`crate::ffx::prepare`] loaded it. The lines to print:
/// each generator's answer, and what frame generation starts with.
pub fn prepare() -> Vec<String> {
    let mut lines = Vec::new();
    for generator in Generator::ALL {
        let _ = OFFERED[generator.index()].get_or_init(|| match generator {
            Generator::Dlss => available_dlss(),
            Generator::Fsr => available_fsr(),
            Generator::Mvfg => available_mvfg(),
            Generator::Ditto => available_ditto(),
        });
        let found = offered_by(generator);
        let name = generator.name();
        lines.push(match found {
            Ok(most) => format!(
                "frame generation by {name} available: at most {most} generated to each frame of the title ({}x){}",
                most + 1,
                match generator {
                    Generator::Dlss | Generator::Mvfg | Generator::Ditto => String::new(),
                    Generator::Fsr => format!("; versions {}", FSR_VERSIONS.get().map_or(String::new(), |v| v.join(", "))),
                }
            ),
            Err(why) => format!("frame generation by {name} not there: {why}"),
        });
    }
    let ((generator, start), asked) = (wanted(), asked());
    let name = generator.name();
    lines.push(format!(
        "frame generation {}; changed in the layer's menu, made at the first present it is on for",
        match start {
            0 => "off at the start".to_owned(),
            n if n < asked => format!("by {name} at the start, {n} generated to each frame ({}x; asked {}x)", n + 1, asked + 1),
            n => format!("by {name} at the start, {n} generated to each frame ({}x)", n + 1),
        },
    ));
    lines
}

/// The most frames NGX's feature generates to one of the title's, or why
/// it is not there.
fn available_dlss() -> Result<u32, String> {
    let ngx = crate::dlss::ngx().ok_or("NGX is not ready (DLSS's line says why)")?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let _held = crate::dlss::lock();
    let mut caps = std::ptr::null_mut();
    // SAFETY: the core's export; it writes the map's pointer.
    let result = unsafe { (ngx.capability)(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!(
            "NGX gave no capability parameters ({})",
            result_text(result)
        ));
    }
    let map = Map { params: caps, layout: ngx.layout };
    let available = map.get_i32(c"FrameGeneration.Available");
    let old_driver = map.get_i32(c"FrameGeneration.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"FrameGeneration.FeatureInitResult");
    let driver = (map.get_u32(c"FrameGeneration.MinDriverVersionMajor"), map.get_u32(c"FrameGeneration.MinDriverVersionMinor"));
    let most = map.get_u32(c"DLSSG.MultiFrameCountMax");
    // SAFETY: a map from the capability call, which the caller destroys.
    unsafe { (ngx.destroy)(caps) };
    if old_driver.is_some_and(|v| v != 0) {
        return Err(format!("frame generation needs a newer driver (at least {:?}.{:?})", driver.0, driver.1));
    }
    if available != Some(1) {
        return Err(format!(
            "frame generation is not available (FrameGeneration.Available {available:?}, FeatureInitResult \
             {}; the model nvngx_dlssg.dll is looked for in {})",
            init_result_text(init_result),
            models_place(crate::dlss::model_folder().is_some())
        ));
    }
    if let Some(note) = count_note(most, crate::dlss::model_folder().is_some(), dlssg_version) {
        tracing::info!("{note}");
    }
    crate::mfg::try_unlock_loaded_providers();
    Ok(most.unwrap_or(1).clamp(1, MOST_GENERATED))
}

/// Where NGX looks for the model `nvngx_dlssg.dll`, as a message says it:
/// `folder_named` is whether `LARP_DLSS_PATH` names a model folder
/// (`crate::dlss::model_folder`); without one NGX has the program's own.
fn models_place(folder_named: bool) -> &'static str {
    let named = folder_named;
    if named {
        "the model folder LARP_DLSS_PATH"
    } else {
        "larp.exe's folder, as LARP_DLSS_PATH names no model folder"
    }
}

/// What is said where NGX reports no maximum of generated frames and 1 is
/// taken: `most` is its `DLSSG.MultiFrameCountMax`, none where it has none.
/// Nothing where it reports one. `folder_named` is as for [`models_place`];
/// `dlssg_version` gives what is said of the model's version
/// ([`dlssg_version`]), and is asked only for a note.
fn count_note(
    most: Option<u32>,
    folder_named: bool,
    dlssg_version: impl FnOnce() -> String,
) -> Option<String> {
    most.is_none().then(|| {
        format!(
            "frame generation by DLSS: NGX reports no maximum number of generated frames \
             (DLSSG.MultiFrameCountMax), so at most 1 is generated to each frame of the title (2x)\n  3x and 4x may \
             need a newer nvngx_dlssg.dll in {}; {}",
            models_place(folder_named),
            dlssg_version()
        )
    })
}

/// The file version of a program file (a DLL), as its version resource
/// holds it: major, minor, build and revision. Read from the resource's
/// `VS_FIXEDFILEINFO`, found by its signature with the structure version
/// 1.0 behind it (`verrsrc.h`); the signature alone is also in the code of
/// a file that reads version resources itself.
fn file_version(file: &[u8]) -> Option<[u16; 4]> {
    // The signature, then the structure's version where the whole is sought.
    let start = [0xFEEF_04BD_u32.to_le_bytes(), 0x0001_0000_u32.to_le_bytes()].concat();
    let at = file.windows(start.len()).position(|w| w == start)?;
    let u32_at = |at: usize| Some(u32::from_le_bytes(file.get(at..at + 4)?.try_into().ok()?));
    let (most, least) = (u32_at(at + 8)?, u32_at(at + 12)?);
    Some([
        (most >> 16) as u16,
        most as u16,
        (least >> 16) as u16,
        least as u16,
    ])
}

/// What a message says of the version of DLSS frame generation's model,
/// `nvngx_dlssg.dll`: `loaded` is the version of the file the process has
/// loaded by that name, `in_folder` that of the file in the model folder.
/// NGX may load a model from elsewhere (one it downloaded, under a name of
/// its own), so only a loaded file's version is said to be the one in use.
fn dlssg_version_said(loaded: Option<[u16; 4]>, in_folder: Option<[u16; 4]>) -> String {
    let dotted = |v: [u16; 4]| format!("{}.{}.{}.{}", v[0], v[1], v[2], v[3]);
    match (loaded, in_folder) {
        (Some(version), _) => format!("the nvngx_dlssg.dll loaded is version {}", dotted(version)),
        (None, Some(version)) => format!(
            "the nvngx_dlssg.dll in the model folder is version {}; NGX may have loaded another",
            dotted(version)
        ),
        (None, None) => {
            "no nvngx_dlssg.dll is loaded by that name or in the model folder: its version is not known".to_owned()
        }
    }
}

/// [`dlssg_version_said`] of this process and its model folder; the
/// folder's file is read only where none is loaded.
fn dlssg_version() -> String {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const FILE: &str = "nvngx_dlssg.dll";
    let loaded = || {
        let name: Vec<u16> = FILE.encode_utf16().chain(Some(0)).collect();
        // SAFETY: a terminated name.
        let module = unsafe { GetModuleHandleW(name.as_ptr()) };
        if module.is_null() {
            return None;
        }
        let mut path = [0u16; 1024];
        // SAFETY: a module's handle and a buffer of the length given.
        let length =
            unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
        // The whole buffer: a path cut short.
        let path = path
            .get(..length)
            .filter(|p| !p.is_empty() && p.len() < 1024)?;
        file_version(&std::fs::read(std::ffi::OsString::from_wide(path)).ok()?)
    };
    let in_folder = || {
        let folder = crate::dlss::model_folder()?;
        file_version(&std::fs::read(std::path::Path::new(&folder).join(FILE)).ok()?)
    };
    let loaded = loaded();
    let in_folder = if loaded.is_none() { in_folder() } else { None };
    dlssg_version_said(loaded, in_folder)
}

#[cfg(test)]
mod dlssg_version_tests {
    use super::{count_note, dlssg_version, dlssg_version_said, file_version, models_place};

    /// A `VS_FIXEDFILEINFO` up to its file version.
    fn fixed(structure: u32, version: [u16; 4]) -> Vec<u8> {
        let [major, minor, build, revision] = version.map(u32::from);
        [
            0xFEEF_04BD,
            structure,
            (major << 16) | minor,
            (build << 16) | revision,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
    }

    #[test]
    fn a_file_version_is_read_from_the_version_resource() {
        let mut file = vec![0x4D, 0x5A, 0x90, 0x00, 0x03];
        file.extend(fixed(0x0001_0000, [310, 2, 1, 0]));
        file.extend([0u8; 16]);
        assert_eq!(file_version(&file), Some([310, 2, 1, 0]));
    }

    /// The driver's `nvngx_dlssg.dll` 310.2.1 has the signature three times
    /// in its code before its resource, each with other bytes behind it.
    #[test]
    fn the_signature_in_code_before_the_resource_is_passed_over() {
        let mut file = fixed(0x00D8_850F, [442, 0, 18432, 0]);
        file.extend([0xCC; 3]);
        file.extend(fixed(0x0001_0000, [310, 9, 16, 0]));
        assert_eq!(file_version(&file), Some([310, 9, 16, 0]));
    }

    #[test]
    fn a_file_without_a_version_resource_has_no_version() {
        assert_eq!(file_version(b"MZ, and nothing of a version"), None);
        assert_eq!(file_version(&fixed(0x00D8_850F, [442, 0, 18432, 0])), None);
        // The resource cut short of its version.
        assert_eq!(
            file_version(&fixed(0x0001_0000, [310, 2, 1, 0])[..12]),
            None
        );
        assert_eq!(file_version(&[]), None);
    }

    #[test]
    fn the_loaded_file_is_the_one_whose_version_is_said_to_be_in_use() {
        let said = dlssg_version_said(Some([310, 2, 1, 0]), Some([310, 9, 16, 0]));
        assert_eq!(said, "the nvngx_dlssg.dll loaded is version 310.2.1.0");
    }

    #[test]
    fn the_folders_file_is_not_said_to_be_the_one_in_use() {
        let said = dlssg_version_said(None, Some([310, 9, 16, 0]));
        assert_eq!(
            said,
            "the nvngx_dlssg.dll in the model folder is version 310.9.16.0; NGX may have loaded another"
        );
    }

    #[test]
    fn no_file_found_is_said_so() {
        let said = dlssg_version_said(None, None);
        assert_eq!(
            said,
            "no nvngx_dlssg.dll is loaded by that name or in the model folder: its version is not known"
        );
    }

    /// Whatever this process and its environment have, one of the three is said.
    #[test]
    fn something_is_said_of_this_process() {
        let said = dlssg_version();
        assert!(said.contains("nvngx_dlssg.dll"), "{said}");
    }

    #[test]
    fn a_missing_most_count_is_noted_with_the_models_version() {
        let note = count_note(None, true, || {
            "the nvngx_dlssg.dll loaded is version 310.2.1.0".to_owned()
        })
        .expect("a note");
        assert!(
            note.contains("at most 1 is generated to each frame of the title (2x)"),
            "{note}"
        );
        assert!(note.starts_with("frame generation by DLSS: "), "{note}");
        assert!(note.contains("DLSSG.MultiFrameCountMax"), "{note}");
        assert!(
            note.contains("3x and 4x may need a newer nvngx_dlssg.dll"),
            "{note}"
        );
        assert!(
            note.ends_with(
                "in the model folder LARP_DLSS_PATH; the nvngx_dlssg.dll loaded is version 310.2.1.0"
            ),
            "{note}"
        );
    }

    #[test]
    fn without_a_model_folder_the_note_names_the_programs_own() {
        let note =
            count_note(None, false, || "its version is not known".to_owned()).expect("a note");
        assert!(
            note.ends_with(
                "nvngx_dlssg.dll in larp.exe's folder, as LARP_DLSS_PATH names no model folder; its version is not known"
            ),
            "{note}"
        );
        assert!(!note.contains("the model folder LARP_DLSS_PATH"), "{note}");
    }

    #[test]
    fn the_models_place_is_the_folder_named_or_the_programs_own() {
        assert_eq!(models_place(true), "the model folder LARP_DLSS_PATH");
        assert_eq!(
            models_place(false),
            "larp.exe's folder, as LARP_DLSS_PATH names no model folder"
        );
    }

    #[test]
    fn a_most_count_ngx_reports_is_not_noted_and_no_file_is_read() {
        for most in [1, 3] {
            assert_eq!(
                count_note(Some(most), true, || panic!("the version was asked for")),
                None
            );
            assert_eq!(
                count_note(Some(most), false, || panic!("the version was asked for")),
                None
            );
        }
    }
}

/// The most frames FSR generates to one of the title's, or why it is not
/// there: AMD's runtime, and a version of its frame generation for the card.
/// The layer's own generator needs only the frame's inputs, which come with the title's upscaler dispatch.
fn available_mvfg() -> Result<u32, String> {
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    Ok(crate::mvfg::MOST)
}

fn available_fsr() -> Result<u32, String> {
    let amd = crate::ffx::Library::Amd;
    crate::ffx::prepare(amd).map_err(|why| format!("AMD's FidelityFX runtime is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let versions: Vec<String> =
        crate::ffx::versions(amd, crate::ffx::CREATE_FRAMEGENERATION).into_iter().map(|(_, name)| name).collect();
    if versions.is_empty() {
        return Err("AMD's FidelityFX runtime offers no frame generation on this card".to_owned());
    }
    let _ = FSR_VERSIONS.set(versions);
    Ok(FSR_MOST)
}

/// The most frames DittoSR generates to one of the title's, or why it is
/// not there: its runtime. It lists no frame generation versions; whether
/// it makes a context (its ini's `frame_gen=1`) is found when one is made.
fn available_ditto() -> Result<u32, String> {
    crate::ffx::prepare(crate::ffx::Library::Ditto).map_err(|why| format!("DittoSR is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    Ok(FSR_MOST)
}

/// What the layer's answer to the title's upscaler dispatch (DLSS's or
/// FSR's) knows of the frame.
pub(crate) struct Dispatched {
    /// The title's depth and motion vector textures.
    pub depth: This,
    pub vectors: This,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// As passed to the upscaler, in render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    /// The two plane distances of the description (the title swaps them
    /// when its depth is inverted) and its vertical field of view, radians.
    pub planes: [f32; 2],
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
}

/// Our copies of a frame's depth and motion vectors. Whoever names them in
/// a list holds a share until the list has run.
struct InputCopies {
    depth: ID3D12Resource,
    vectors: ID3D12Resource,
    /// Width, height and format of the title's two textures.
    made_for: [(u64, u32, i32); 2],
}

/// A frame's inputs, from its dispatch to its present.
struct Inputs {
    copies: Arc<InputCopies>,
    render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    vectors_size: [u32; 2],
    vectors_scale: [f32; 2],
    jitter: [f32; 2],
    reset: bool,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    vectors_jittered: bool,
    vectors_at_output: bool,
    camera: Option<Camera>,
}

/// FidelityFX scales vectors to pixels. NGX DLSS-G and Streamline both
/// expect normalized screen-space motion over the active vector extent.
fn normalized_motion_scale(scale: [f32; 2], extent: [u32; 2]) -> [f32; 2] {
    [0, 1].map(|i| {
        let pixels = if scale[i] == 0.0 { 1.0 } else { scale[i] };
        pixels / extent[i].max(1) as f32
    })
}

/// The most copies of frames' inputs in flight at once: one the frame being
/// generated to, one the frame recorded after it (frame generation's async
/// pass, `LARP_OPT_ASYNC_FG`), one spare.
const INPUT_COPY_SLOTS: usize = 3;

/// Our copies of frames' depth and motion vectors, in flight by slot:
/// whoever names them in a list holds a share until the list has run (the
/// dispatch's own list, a `PENDING` frame, a `SUBMITTED` one, the async
/// pass), so a slot no one else holds is free.
struct InputCopyRing {
    slots: [Option<Arc<InputCopies>>; INPUT_COPY_SLOTS],
    /// Where copies go when every slot is in flight.
    next: usize,
}

static COPIES: Mutex<InputCopyRing> = Mutex::new(InputCopyRing { slots: [None, None, None], next: 0 });

/// The slot of `slots` a frame's copies go to: one free (nothing else holds
/// it, `Arc::strong_count` 1) and made for the same textures (`same`), else
/// any free slot's place, and whether it is one made for them. With none
/// free: the place in turn (`next`), whose own share is let go (a list still
/// holding the copies keeps them alive).
fn ring_slot<T>(slots: &[Option<Arc<T>>], same: impl Fn(&T) -> bool, next: usize) -> (usize, bool) {
    let mut spare = None;
    for (i, slot) in slots.iter().enumerate() {
        let Some(copies) = slot else {
            spare.get_or_insert(i);
            continue;
        };
        if Arc::strong_count(copies) != 1 {
            continue;
        }
        if same(copies) {
            return (i, true);
        }
        spare.get_or_insert(i);
    }
    (spare.unwrap_or(next % slots.len().max(1)), false)
}

/// Inputs by the title list their dispatch was recorded into, until that
/// list is submitted; and whether there are any.
static PENDING: Mutex<Vec<(usize, Inputs)>> = Mutex::new(Vec::new());
static PENDING_ANY: AtomicBool = AtomicBool::new(false);

/// The inputs of the dispatch last submitted, until a present takes them.
static SUBMITTED: Mutex<Option<Inputs>> = Mutex::new(None);

// Since the last report.
/// By generator ([`Generator::index`]).
static GENERATED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static PRESENTED: AtomicU64 = AtomicU64::new(0);
static TITLE_FRAMES: AtomicU64 = AtomicU64::new(0);
/// By generator.
static FAILED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static NO_INPUTS: AtomicU64 = AtomicU64::new(0);
static NO_CAMERA: AtomicU64 = AtomicU64::new(0);
static STEPPED_ASIDE: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static UNSUBMITTED: AtomicU64 = AtomicU64::new(0);
/// Since the start; by generator.
static FEATURES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static COPIES_MADE: AtomicU64 = AtomicU64::new(0);

fn describe(texture: &ID3D12Resource) -> (D3D12_RESOURCE_DESC, (u64, u32, i32)) {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    (desc, (desc.Width, desc.Height, desc.Format.0))
}

/// A texture of ours like `desc`, in `state`.
pub(crate) fn texture(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    match unsafe {
        host.device.CreateCommittedResource(&heap, crate::heaps::not_zeroed_flag(), desc, state, None, &mut made)
    } {
        Ok(()) => made.inspect(|t| {
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t);
            crate::residency::set_resource(&host.device, t, crate::residency::Priority::Critical);
        }),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    error = %e,
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "frame generation: a texture of ours could not be made (said once)"
                );
            }
            None
        }
    }
}

/// Our copies for a depth and a motion vector texture of the title: the
/// ones there are if they fit, else new ones.
fn input_copies(depth: &ID3D12Resource, vectors: &ID3D12Resource) -> Option<Arc<InputCopies>> {
    let (depth_desc, depth_key) = describe(depth);
    let (vectors_desc, vectors_key) = describe(vectors);
    let made_for = [depth_key, vectors_key];
    let mut ring = held(&COPIES);
    // A slot a list still to run holds is not written over: the frame after
    // this one has its own (its dispatch is recorded while this one's
    // generation may still run).
    let (index, reuse) = ring_slot(&ring.slots, |c: &InputCopies| c.made_for == made_for, ring.next);
    if reuse {
        return ring.slots[index].clone();
    }
    // As the title's, less what only its own use needs: a copy is written
    // by copies and read by the feature.
    let like = |mut desc: D3D12_RESOURCE_DESC| {
        desc.Alignment = 0;
        desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        desc
    };
    let made = Arc::new(InputCopies {
        depth: texture(&like(depth_desc), INPUT_REST)?,
        vectors: texture(&like(vectors_desc), INPUT_REST)?,
        made_for,
    });
    COPIES_MADE.fetch_add(1, Relaxed);
    tracing::debug!(
        depth = format_args!("{}x{} format {}", depth_key.0, depth_key.1, depth_key.2),
        motion_vectors = format_args!("{}x{} format {}", vectors_key.0, vectors_key.1, vectors_key.2),
        "frame generation: copies of the frame's depth and motion vectors made"
    );
    ring.slots[index] = Some(made.clone());
    ring.next = (index + 1) % INPUT_COPY_SLOTS;
    Some(made)
}

#[cfg(test)]
#[test]
fn a_slot_a_list_still_holds_is_not_reused_for_the_next_frame() {
    let made = |key: u32| Arc::new((key, 7u32));
    let same = |c: &(u32, u32)| c.1 == 7;
    // (a free slot made for the same textures: reused)
    let (a, b) = (made(1), made(2));
    let slots = [Some(a.clone()), Some(b.clone()), None];
    drop((a, b));
    assert_eq!(ring_slot(&slots, same, 0), (0, true));
    // (the first held by a list still to run: the second, free, is taken)
    let held = slots[0].clone().unwrap();
    assert_eq!(ring_slot(&slots, same, 0), (1, true));
    drop(held);
    // (a free slot made for other textures is not reused for these)
    let (other, a) = (Arc::new((9u32, 8u32)), Arc::new((1u32, 7u32)));
    let slots = [Some(other.clone()), Some(a.clone()), None];
    drop((other, a));
    assert_eq!(ring_slot(&slots, same, 0), (1, true));
    // (every slot in flight: the place in turn, its own share let go)
    let (c, d, e) = (made(3), made(4), made(5));
    let slots = [Some(c.clone()), Some(d.clone()), Some(e.clone())];
    assert_eq!(ring_slot(&slots, same, 1), (1, false));
    drop((c, d, e));
}

/// What the card's time in [`dispatched`]'s copies goes under
/// (`crate::cardzones`).
pub(crate) const CARD_INPUTS: &str = "layer: frame generation's copies of depth and motion vectors";

/// The title's upscaler dispatch was answered on `list`, the host side of
/// `title_list`: the frame's depth and motion vectors are copied where the
/// dispatch stands, and its camera is read.
pub(crate) fn dispatched(list: &HostList, title_list: This, d: &Dispatched) {
    // Streamline's frame generation (`crate::slfg`) tags the same copies.
    if generated_each() == 0 && !(crate::slfg::live() && asked() != 0) {
        return;
    }
    let _zone = larp_tracy::zone!("frame generation: copy the frame's inputs");
    let (Some(depth), Some(vectors)) = (crate::resource::host_resource(d.depth), crate::resource::host_resource(d.vectors)) else {
        return;
    };
    let Some(copies) = input_copies(depth, vectors) else { return };
    const COPY_SOURCE: u32 = 0x800;
    crate::list::uses(list, d.depth, COPY_SOURCE);
    crate::list::uses(list, d.vectors, COPY_SOURCE);
    crate::cardzones::own(list, CARD_INPUTS);
    // SAFETY: an open host list; the title's two textures in the layouts
    // it hands them to its upscaler in, which shaders read and so a copy
    // may (`crate::barriers`); our two, which every list leaves in their
    // state of rest.
    unsafe {
        list.list.ResourceBarrier(&[
            transition(&copies.depth, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
            transition(&copies.vectors, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.list.CopyResource(&copies.depth, depth);
        list.list.CopyResource(&copies.vectors, vectors);
        list.list.ResourceBarrier(&[
            transition(&copies.depth, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
            transition(&copies.vectors, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
        ]);
    }
    list.hold(Box::new(copies.clone()));
    COPIED.fetch_add(1, Relaxed);
    let inputs = Inputs {
        copies,
        render: d.render,
        vectors_size: if d.vectors_at_output { d.upscale } else { d.render },
        vectors_scale: d.vectors_scale,
        jitter: d.jitter,
        reset: d.reset,
        planes: d.planes,
        fov: d.fov,
        depth_inverted: d.depth_inverted,
        vectors_jittered: d.vectors_jittered,
        vectors_at_output: d.vectors_at_output,
        camera: CAMERA_SOURCE.get().and_then(|read| read()),
    };
    let key = title_list as usize;
    let mut pending = held(&PENDING);
    // A list may record another upscaler dispatch before it is submitted.
    pending.retain(|(k, _)| *k != key);
    if pending.len() >= 8 {
        pending.remove(0);
        UNSUBMITTED.fetch_add(1, Relaxed);
    }
    pending.push((key, inputs));
    PENDING_ANY.store(true, Relaxed);
}

fn take_pending<T>(pending: &mut Vec<(usize, T)>, list: usize) -> Option<T> {
    let index = pending.iter().position(|(key, _)| *key == list)?;
    Some(pending.remove(index).1)
}

/// The title discards this recording on list reset or destruction. Inputs
/// already moved to SUBMITTED still belong to the upcoming present.
pub(crate) fn discard_recording(list: This) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    let _ = take_pending(&mut pending, list as usize);
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

/// The title submits `lists`, in this order, on the thread that presents:
/// on the card's queue now, or held by their queue and run by the next
/// present at the latest (`crate::queue::release_held`).
pub(crate) fn submitted(lists: &[This]) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    for &list in lists {
        if let Some(mut inputs) = take_pending(&mut pending, list as usize) {
            let mut submitted = held(&SUBMITTED);
            // A dispatch no present took: its reset still counts.
            inputs.reset |= submitted.as_ref().is_some_and(|earlier| earlier.reset);
            *submitted = Some(inputs);
        }
    }
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

#[cfg(test)]
#[test]
fn a_discarded_recording_has_no_inputs_when_its_list_is_reused() {
    let mut pending = vec![(1, "discarded recording"), (2, "another list")];
    assert_eq!(take_pending(&mut pending, 1), Some("discarded recording"));
    assert_eq!(take_pending(&mut pending, 1), None);
    assert_eq!(take_pending(&mut pending, 2), Some("another list"));
}

type M4 = [[f64; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn single(m: &M4) -> [[f32; 4]; 4] {
    m.map(|row| row.map(|v| v as f32))
}

/// A camera as the feature wants it. Vectors are rows and a matrix stands
/// to their right, as in the title: translation in the fourth row.
#[derive(Clone, Copy)]
struct View {
    /// Camera space to the world, and back.
    to_world: M4,
    from_world: M4,
    /// Camera space to clip space without jitter, and back.
    to_clip: M4,
    from_clip: M4,
    near: f32,
    far: f32,
    /// Radians.
    fov: f32,
    aspect: f32,
}

impl View {
    /// From the title's camera, if it is one: finite, its axes of length
    /// one and at right angles, and its projection the one the dispatch
    /// names.
    fn of(camera: &Camera, inputs: &Inputs) -> Option<View> {
        let m = camera.matrix;
        let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let all = [right, up, back, at];
        if !all.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
        if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)) {
            return None;
        }
        // Whichever way round the record has them (the title swaps the
        // dispatch's two when its depth is inverted).
        let (near, far) = (f64::from(camera.near.min(camera.far)), f64::from(camera.near.max(camera.far)));
        let fov = f64::from(camera.fov_degrees).to_radians();
        let aspect = f64::from(camera.aspect);
        if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
            return None;
        }
        // The dispatch's planes and field of view come from this record.
        let (least, most) = (f64::from(inputs.planes[0].min(inputs.planes[1])), f64::from(inputs.planes[0].max(inputs.planes[1])));
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
        if !(close(near, least) && close(far, most) && close(fov, f64::from(inputs.fov))) {
            return None;
        }
        let to_world = [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [back[0], back[1], back[2], 0.0],
            [at[0], at[1], at[2], 1.0],
        ];
        // The inverse of a rotation and a translation.
        let from_world = [
            [right[0], up[0], back[0], 0.0],
            [right[1], up[1], back[1], 0.0],
            [right[2], up[2], back[2], 0.0],
            [-dot(at, right), -dot(at, up), -dot(at, back), 1.0],
        ];
        // The camera looks down its negative third axis; depth runs from 0
        // at the near plane to 1 at the far one, or the other way round.
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = if inputs.depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View { to_world, from_world, to_clip, from_clip, near: near as f32, far: far as f32, fov: fov as f32, aspect: aspect as f32 })
    }

    /// This camera's clip space to `other`'s.
    fn clip_to_clip_of(&self, other: &View) -> M4 {
        mul(&mul(&mul(&self.from_clip, &self.to_world), &other.from_world), &other.to_clip)
    }

    /// The camera in the world: its right, up and forward axes and its
    /// position.
    fn axes(&self) -> [[f32; 3]; 4] {
        let row = |i: usize, sign: f64| [0, 1, 2].map(|j| (self.to_world[i][j] * sign) as f32);
        [row(0, 1.0), row(1, 1.0), row(2, -1.0), row(3, 1.0)]
    }
}

/// A list of ours and its allocator, our fence's value behind its last
/// run, and that run's marks for the card's time.
struct OwnList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
    zones: crate::cardzones::OwnerLanded,
}

/// What the card's time goes under (`crate::cardzones`) in the list that
/// generates, before the generation; and in a list that shows a picture.
const CARD_KEPT: &str = "layer: frame generation's copies of the title's picture";
const CARD_SHOWN: &str = "layer: frame generation's pictures into the window";

/// Of lists whose last runs our fence was signalled `sent` behind (0: never
/// run), the places of those that have run by the fence's value `finished`,
/// in the order they ran.
fn ran_in_order(sent: impl Iterator<Item = u64>, finished: u64) -> Vec<usize> {
    let mut ran: Vec<(u64, usize)> = sent
        .enumerate()
        .filter(|&(_, sent)| sent != 0 && sent <= finished)
        .map(|(place, sent)| (sent, place))
        .collect();
    ran.sort_unstable();
    ran.into_iter().map(|(_, place)| place).collect()
}

/// The pictures of ours a frame goes through: the title's own, kept until
/// it is shown, and the generated ones; and our copies of the planes the
/// title lays over its picture, each with the format it is read in.
struct Pictures {
    kept: ID3D12Resource,
    generated: Vec<ID3D12Resource>,
    over: Vec<(ID3D12Resource, DXGI_FORMAT)>,
    made_for: (u32, u32, i32),
    /// Width, height and format of each of the title's planes over it.
    over_for: Vec<(u64, u32, i32)>,
    /// [`Presenting::pictures_slots`] slot these pictures are for.
    slot: usize,
}

/// What a generator's feature is made for: one is made again when any of
/// it changes.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Made {
    generator: Generator,
    /// The pictures' width, height and format.
    picture: (u32, u32, i32),
    render: [u32; 2],
    /// FSR's creation flags ([`crate::fsrfg::flags`]); 0 for DLSS.
    flags: u32,
}

/// A generator's feature: NGX's, or AMD's context.
struct Feature {
    of: Of,
    made_for: Made,
}

enum Of {
    Ngx(NgxFeature),
    Fsr(crate::fsrfg::Context),
    Mvfg(crate::mvfg::Context),
}

/// NGX's feature and the map it is evaluated with.
struct NgxFeature {
    handle: usize,
    params: usize,
}

impl Drop for NgxFeature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::ngx() else { return };
        let _held = crate::dlss::lock();
        // SAFETY: a handle and a map from the core; every list of ours that
        // evaluated the feature has run ([`Presenting::retire`], or waited
        // for when frame generation goes off: [`switch`]).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = %result_text(result), "DLSS frame generation: the feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

/// One of our pictures to show.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Shown {
    Generated(usize),
    Kept,
}

/// One of the pictures that waits to be shown: when, which picture, the
/// [`Presenting::pictures_slots`] slot it belongs to, and the frame's
/// generation (so a frame's own entries can be found again when the card has
/// made its generated picture).
#[derive(Clone, Copy, PartialEq, Debug)]
struct WaitingPicture {
    at: Instant,
    shown: Shown,
    slot: usize,
    generation: u64,
}

/// Moves what waits by `shift`, the time the anchor's picture took to be
/// made: everything on the synchronous path (its list makes the picture the
/// fence is behind); on the async path only the pictures after the first
/// generated one, which is due the moment the compute list that made it has
/// run. The double-buffered pacer (mode `2`) does not use this: it schedules
/// each frame's `Kept` from the moment its `Generated(0)` is shown
/// ([`even_cadence`]).
fn shift_waiting(waiting: &mut VecDeque<WaitingPicture>, shift: Duration, shift_generated: bool) {
    for w in waiting.iter_mut() {
        if shift_generated || w.shown != Shown::Generated(0) {
            w.at += shift;
        }
    }
}

/// The even-cadence deadlines of a frame the card made at `made_at`: its
/// first generated picture now, the title's own picture a step after it.
/// Cycle 21 (`LARP_OPT_ASYNC_FG_PACER=2`): `Kept` at `made_at + step`, not at
/// `present + step + shift` (the `11 ms -> 23 ms -> 11 ms` sawtooth).
fn even_cadence(made_at: Instant, step: Duration) -> (Instant, Instant) {
    (made_at, made_at + step)
}

/// Whether `w` may be shown now even though an anchor is pending: a due
/// picture other than the anchored frame's own first generated picture. A
/// previous frame's `Kept` must never wait behind this frame's fence (the
/// pacer's `min(wait_cap, front_due - now)` timeout, below).
fn due_before_anchor(w: &WaitingPicture, now: Instant, anchored_generation: Option<u64>) -> bool {
    if w.at > now {
        return false;
    }
    !(w.shown == Shown::Generated(0) && anchored_generation == Some(w.generation))
}

/// Removes and returns the waiting pictures of `slot`, leaving the other
/// slot's in place and in order (Cycle 21's double-buffered pacer: the slot
/// two frames old is flushed, the frame just presented keeps its midpoint).
fn take_slot(waiting: &mut VecDeque<WaitingPicture>, slot: usize) -> VecDeque<WaitingPicture> {
    let mut taken = VecDeque::new();
    waiting.retain(|w| {
        if w.slot == slot {
            taken.push_back(*w);
            false
        } else {
            true
        }
    });
    taken
}

/// A late pacer cannot display pictures at deadlines already passed.
/// Keep the newest one due, but never skip the title's own picture.
fn take_due(waiting: &mut VecDeque<WaitingPicture>, now: Instant) -> Option<(WaitingPicture, u64)> {
    let mut skipped = 0;
    while let Some(w) = waiting.front().copied() {
        if w.at > now {
            break;
        }
        waiting.pop_front();
        if w.shown == Shown::Kept || waiting.front().is_none_or(|next| next.at > now) {
            return Some((w, skipped));
        }
        skipped += 1;
    }
    None
}

#[cfg(test)]
#[test]
fn late_pacer_skips_only_superseded_generated_pictures() {
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let wp = |ms: u64, shown| WaitingPicture { at: at(ms), shown, slot: 0, generation: 0 };
    let batch = || {
        VecDeque::from([wp(8, Shown::Generated(1)), wp(16, Shown::Generated(2)), wp(24, Shown::Kept)])
    };
    let mut q = batch();
    assert!(take_due(&mut q, at(7)).is_none());
    for (ms, want) in [(8, Shown::Generated(1)), (16, Shown::Generated(2)), (24, Shown::Kept)] {
        assert_eq!(take_due(&mut q, at(ms)).map(|(w, n)| (w.shown, n)), Some((want, 0)));
    }
    let mut q = batch();
    assert_eq!(take_due(&mut q, at(17)).map(|(w, n)| (w.shown, n)), Some((Shown::Generated(2), 1)));
    assert_eq!(take_due(&mut q, at(24)).map(|(w, n)| (w.shown, n)), Some((Shown::Kept, 0)));
    let mut q = batch();
    assert_eq!(take_due(&mut q, at(40)).map(|(w, n)| (w.shown, n)), Some((Shown::Kept, 2)));
    assert!(q.is_empty());
}

#[cfg(test)]
#[test]
fn an_async_anchors_wait_leaves_the_generated_picture_due() {
    let t = Instant::now();
    let step = Duration::from_millis(8);
    let shift = Duration::from_micros(1500);
    let wp = |at: Instant, shown| WaitingPicture { at, shown, slot: 0, generation: 0 };
    // (the async path's two: the generated picture due now, the title's own a
    // step after the present)
    let mut q = VecDeque::from([wp(t, Shown::Generated(0)), wp(t + step, Shown::Kept)]);
    shift_waiting(&mut q, shift, false);
    assert_eq!(q[0].at, t);
    assert_eq!(q[1].at, t + step + shift);
    // (the synchronous path moves both: its list made the picture)
    let mut q = VecDeque::from([wp(t, Shown::Generated(0)), wp(t + step, Shown::Kept)]);
    shift_waiting(&mut q, shift, true);
    assert_eq!(q[0].at, t + shift);
    assert_eq!(q[1].at, t + step + shift);
    // (`each` is the frames generated to one of the title's, not what waits:
    // at 2x the cap is half the interval less a millisecond, so `Kept` stays
    // ahead of the next present)
    assert_eq!(anchor_wait_cap(Duration::from_millis(16), 1), Duration::from_millis(7));
}

/// Cycle 21's even-cadence midpoint: a generation the card made at
/// `t0 + 22 ms`, of a 34 ms interval, shows its generated picture at
/// `22 ms` and the title's own at `39 ms` -- a step after it, NOT the
/// legacy `17 + 16 = 33 ms` (then `23 ms` to the next generated picture:
/// the 2:1 sawtooth).
#[cfg(test)]
#[test]
fn the_double_buffered_pacer_keeps_an_even_step_from_made() {
    let t0 = Instant::now();
    let interval = Duration::from_millis(34);
    let step = interval / 2;
    let made_at = t0 + Duration::from_millis(22);
    let (generated, kept) = even_cadence(made_at, step);
    assert_eq!(generated, made_at, "Generated(0) is due the moment the card made it");
    assert_eq!(kept, made_at + Duration::from_millis(17), "Kept is a step after it");
    assert_eq!(kept, t0 + Duration::from_millis(39), "39 ms, not the legacy 33 ms");
    // ...and the next frame's generated picture is a step after that, not 23 ms.
    assert_eq!(kept + step, t0 + Duration::from_millis(56));
}

/// A previous frame's `Kept` at `39 ms` is shown on time while this frame's
/// `Generated(0)` anchor still waits for `56 ms`.
#[cfg(test)]
#[test]
fn a_previous_frames_kept_is_not_held_behind_the_next_frames_anchor() {
    let t0 = Instant::now();
    let at = |ms: u64| t0 + Duration::from_millis(ms);
    let kept = WaitingPicture { at: at(39), shown: Shown::Kept, slot: 0, generation: 1 };
    let next_generated = WaitingPicture { at: at(34), shown: Shown::Generated(0), slot: 1, generation: 2 };
    assert!(due_before_anchor(&kept, at(39), Some(2)), "the previous frame's Kept is due and free");
    assert!(!due_before_anchor(&next_generated, at(39), Some(2)), "the anchored Generated(0) waits");
    assert!(due_before_anchor(&next_generated, at(56), None), "once the anchor is done it is due");
}

/// `catch_up_slot` takes only the reused slot's entries, leaving the frame
/// just presented in the other slot to show at its midpoint.
#[cfg(test)]
#[test]
fn catch_up_slot_takes_only_the_reused_slot() {
    let t0 = Instant::now();
    let at = |ms: u64| t0 + Duration::from_millis(ms);
    let mut q = VecDeque::from([
        WaitingPicture { at: at(22), shown: Shown::Generated(0), slot: 0, generation: 1 },
        WaitingPicture { at: at(39), shown: Shown::Kept, slot: 0, generation: 1 },
        WaitingPicture { at: at(56), shown: Shown::Generated(0), slot: 1, generation: 2 },
        WaitingPicture { at: at(73), shown: Shown::Kept, slot: 1, generation: 2 },
    ]);
    let stale = take_slot(&mut q, 1);
    assert_eq!(stale.len(), 2, "the reused slot's two entries");
    assert!(stale.iter().all(|w| w.slot == 1));
    assert_eq!(q.len(), 2);
    assert!(q.iter().all(|w| w.slot == 0), "the other slot's Kept is preserved");
    assert_eq!(q[1].at, at(39), "and keeps its exact midpoint");
}

/// Everything the presenting side has, under one lock: the thread that
/// presents the title's frames and [`pacer`] take turns.
/// The title's steps the pictures are shown at the interval of: five, so one
/// or two long frames leave the median where it was and a change of the
/// scene's load reaches it in three.
const STEPS: usize = 5;

/// The median of `steps`: their middle (the mean of the two middle ones when
/// there is an even number of them), `None` for none.
fn median_of(steps: &[Duration]) -> Option<Duration> {
    if steps.is_empty() {
        return None;
    }
    let mut sorted = steps.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    Some(if n % 2 == 1 { sorted[n / 2] } else { (sorted[n / 2 - 1] + sorted[n / 2]) / 2 })
}

/// `steps` â€” a ring of [`STEPS`] of the title's frame times, `count` of them
/// filled, the next at `pos` â€” with `step` added: the interval the pictures
/// are shown at, the median of the filled ones.
fn step_interval(steps: &mut [Duration; STEPS], count: &mut usize, pos: &mut usize, step: Duration) -> Duration {
    steps[*pos] = step;
    *pos = (*pos + 1) % STEPS;
    *count = (*count + 1).min(STEPS);
    median_of(&steps[..*count]).unwrap_or(step)
}

struct Presenting {
    swap_chain: IDXGISwapChain3,
    /// The size and format of the swap chain's buffers.
    window: ([u32; 2], DXGI_FORMAT),
    fence: ID3D12Fence,
    /// The value last signalled behind a list of ours.
    sent: u64,
    lists: Vec<OwnList>,
    pictures_slots: [Option<Arc<Pictures>>; 2],
    /// The slot the next async frame makes its pictures in
    /// (`LARP_OPT_ASYNC_FG_PACER=2`); slot `0` on the synchronous path and
    /// the legacy pacer, so neither allocates the second slot's textures.
    picture_slot: usize,
    /// Counts the title's presented frames: a queued picture says which
    /// makes it (the pacer finds a frame's entries again by it).
    generation: u64,
    feature: Option<Arc<Feature>>,
    /// What a feature that could not be made was asked for: not asked again.
    refused: Option<Made>,
    /// Things lists of ours name, each until our fence passes its value.
    retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    /// The pictures still to show of the title's last frame, with their times.
    waiting: VecDeque<WaitingPicture>,
    /// The title's last present, and the time between its presents.
    last: Option<Instant>,
    interval: Duration,
    /// The last steps the title's frames took, the newest at `step_pos`
    /// when `step_count` has filled them: what the interval is the median
    /// of.
    steps: [Duration; STEPS],
    /// How many of `steps` are the title's (up to [`STEPS`]), and where the
    /// next goes.
    step_count: usize,
    step_pos: usize,
    /// The last frame's camera, if the frame before this one was generated to.
    earlier: Option<View>,
    /// The next evaluation starts anew: the frame before it was not given
    /// to the feature.
    anew: bool,
    /// The time between the title's last two presents.
    step: Duration,
    failures: u32,
    /// The first generated picture of the title's last frame, until the card
    /// has made it: the fence behind it, its value, and the title's present.
    /// The pictures that wait are shown at their steps from when it is made
    /// ([`pacer`]), not from the present: it is shown the moment it is made,
    /// a generation's time after the present, and the title's own picture,
    /// ready long before its time, would otherwise follow it by that much
    /// less than a step (short and long steps in turn).
    anchor: Option<Anchor>,
    /// The dedicated compute queue FSR's generation runs on
    /// (`LARP_OPT_ASYNC_FG`), its fence and the value last signalled, its
    /// lists, and what they name, each until its fence passes the value.
    /// None: the synchronous path (the queue could not be made, or the
    /// switch is off).
    async_queue: Option<ID3D12CommandQueue>,
    async_fence: Option<ID3D12Fence>,
    async_sent: u64,
    async_lists: Vec<OwnList>,
    async_retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    /// Pictures (and the colour without the interface) an async pass read and
    /// left in compute states, which the Direct queue must put back to
    /// `PICTURE_REST` / `COPY_DEST` once its fence has reached the value.
    /// One for each slot in flight (at most two with the double-buffered
    /// pacer; the hudless ring has four textures, so two are never starved).
    async_pending: Vec<AsyncPending>,
}

/// The first generated picture's fence and the present it was queued at; and
/// whether the wait for it moves `Shown::Generated(0)` too.
struct Anchor {
    fence: ID3D12Fence,
    value: u64,
    since: Instant,
    /// The synchronous path's list makes the picture the fence is behind: it
    /// is shown when the fence passes, and the pictures after it shift by
    /// the wait. The async path's compute list makes it: `Generated(0)` is
    /// due the moment it passes, and only `Kept` shifts.
    shift_generated: bool,
    /// The frame whose entries this anchor gates (the pacer finds them by it).
    generation: u64,
}

/// An async FSR pass that has run and left the pictures it read in compute
/// states: what the Direct queue puts back to rest before it shows them.
struct AsyncPending {
    /// The async fence's value behind the pass.
    fence_value: u64,
    pictures: Arc<Pictures>,
    /// The slot of [`Presenting::pictures_slots`] the pass wrote: a frame
    /// reusing the slot puts this back before it writes the textures again.
    slot: usize,
    /// The colour without the interface, held out of `crate::hudless`'s ring
    /// until the Direct restore has run.
    hudless: Option<(ID3D12Resource, crate::hudless::InFlightGuard)>,
}

// SAFETY: host objects that are free-threaded (a swap chain, a fence, lists
// used by whoever holds the lock) and plain values.
unsafe impl Send for Presenting {}
// SAFETY: two integers that name NGX objects, used under `crate::dlss::lock`.
unsafe impl Send for NgxFeature {}
// SAFETY: as above.
unsafe impl Sync for NgxFeature {}

static PRESENTING: Mutex<Option<Presenting>> = Mutex::new(None);

/// Told when [`Presenting::waiting`] gains a picture.
static WAITING: Condvar = Condvar::new();

/// Whether FSR's generation runs on a compute queue of its own: cheaply, at
/// every present ([`use_async_fsr`]).
fn async_fg_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let pacer = async_fg_pacer_mode();
        let on = async_fg_switch(std::env::var("LARP_OPT_ASYNC_FG").ok().as_deref()) && pacer != 0;
        tracing::info!(
            on,
            pacer,
            "frame generation: FSR 3.1 runs on a dedicated async compute queue (LARP_OPT_ASYNC_FG, \
             LARP_OPT_ASYNC_FG_PACER)"
        );
        on
    })
}

/// `LARP_OPT_ASYNC_FG_PACER`: `2` (the default) the double-buffered
/// even-cadence pacer (Cycle 21), `1` the legacy single-slot pacer of Cycle
/// 18.5 (exact `45a21d62` behavior for A/B), `0` disables the async compute
/// offload (the synchronous FG path, as `LARP_OPT_ASYNC_FG=0`).
fn async_fg_pacer_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_async_fg_pacer(std::env::var("LARP_OPT_ASYNC_FG_PACER").ok().as_deref()))
}

/// The pacer mode a value names: `2` unless it says otherwise (unset, empty
/// and unreadable all keep the default), `1` for the legacy pacer, `0` for
/// the synchronous path.
fn parse_async_fg_pacer(value: Option<&str>) -> u8 {
    let Some(value) = value else { return 2 };
    match value.trim().to_ascii_lowercase().as_str() {
        "" => 2,
        "0" | "off" | "false" | "no" | "sync" => 0,
        "1" | "legacy" | "single" => 1,
        "2" | "on" | "true" | "yes" | "double" => 2,
        _ => 2,
    }
}

#[cfg(test)]
#[test]
fn the_async_fg_pacer_defaults_to_double_buffered_cadence() {
    for default in [None, Some(""), Some("   "), Some("2"), Some("on"), Some("true"), Some("double"), Some("junk")] {
        assert_eq!(parse_async_fg_pacer(default), 2, "{default:?} is the new default");
    }
    for legacy in ["1", " 1 ", "legacy", "single", "LEGACY"] {
        assert_eq!(parse_async_fg_pacer(Some(legacy)), 1, "{legacy:?} is the legacy pacer");
    }
    for off in ["0", "off", "OFF", "false", "no", "sync", " 0 "] {
        assert_eq!(parse_async_fg_pacer(Some(off)), 0, "{off:?} disables async FG");
    }
}

/// The switch's value read: off unless it says `1`, `on`, `true` or `yes`
/// (case-insensitive, trimmed). Unset and empty are the synchronous path,
/// the proven champion default (Cycle 21.1): explicit opt-in only.
fn async_fg_switch(value: Option<&str>) -> bool {
    let Some(value) = value else { return false };
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "on" | "true" | "yes"
    )
}

#[cfg(test)]
#[test]
fn the_async_switch_is_off_unless_explicitly_enabled() {
    for off in [None, Some(""), Some("   "), Some("0"), Some("off"), Some("FALSE"), Some(" no "), Some("0 "), Some("junk")] {
        assert!(!async_fg_switch(off), "{off:?} leaves it off");
    }
    for on in [Some("1"), Some("on"), Some(" ON "), Some("true"), Some("yes")] {
        assert!(async_fg_switch(on), "{on:?} turns it on");
    }
}

/// The async queue or one of its lists could not be made, or the generation
/// refused the compute list: the rest of the run takes the synchronous path
/// (the same generation on the Direct queue), never no generation at all.
static ASYNC_FG_FAILED: AtomicBool = AtomicBool::new(false);

/// Whether this frame's FSR generation goes to the async compute queue: only
/// AMD's generator (DLSS's and DittoSR's stay on the Direct queue), only
/// until the first failure.
fn use_async_fsr(generator: Generator) -> bool {
    generator == Generator::Fsr && async_fg_enabled() && !ASYNC_FG_FAILED.load(Relaxed)
}

/// The compute queue FSR's generation runs on, and its fence; none with the
/// switch off or the card refusing them (a WARN once, the synchronous path
/// then).
fn async_compute_queue(host: &Host) -> Option<(ID3D12CommandQueue, ID3D12Fence)> {
    if !async_fg_enabled() {
        return None;
    }
    let made = (|| -> windows::core::Result<(ID3D12CommandQueue, ID3D12Fence)> {
        let queue = |priority| {
            // SAFETY: plain object creation on our device.
            unsafe {
                host.device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    Priority: priority,
                    Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                    NodeMask: 0,
                })
            }
        };
        let queue = queue(D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0).or_else(|_| queue(D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0))?;
        // SAFETY: plain object creation on our device.
        let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }?;
        Ok((queue, fence))
    })();
    match made {
        Ok(made) => Some(made),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            ASYNC_FG_FAILED.store(true, Relaxed);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(error = %e, "frame generation: no async compute queue; FSR's generation runs on the Direct queue (said once)");
            }
            None
        }
    }
}

impl Presenting {
    fn new(host: &Host, swap_chain: &IDXGISwapChain3, window: ([u32; 2], DXGI_FORMAT)) -> Option<Presenting> {
        // SAFETY: plain object creation.
        let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        let (async_queue, async_fence) = match async_compute_queue(host) {
            Some((queue, fence)) => (Some(queue), Some(fence)),
            None => (None, None),
        };
        Some(Presenting {
            swap_chain: swap_chain.clone(),
            window,
            fence,
            sent: 0,
            lists: Vec::new(),
            pictures_slots: [None, None],
            picture_slot: 0,
            generation: 0,
            feature: None,
            refused: None,
            retiring: Vec::new(),
            waiting: VecDeque::new(),
            last: None,
            interval: Duration::from_micros(33_333),
            steps: [Duration::from_micros(33_333); STEPS],
            step_count: 0,
            step_pos: 0,
            earlier: None,
            anew: true,
            step: Duration::from_micros(33_333),
            failures: 0,
            anchor: None,
            async_queue,
            async_fence,
            async_sent: 0,
            async_lists: Vec::new(),
            async_retiring: Vec::new(),
            async_pending: Vec::new(),
        })
    }

    /// The title's frame took `step`: the interval the pictures are shown at
    /// becomes the median of its last [`STEPS`] frames
    /// ([`step_interval`]).
    fn take_step(&mut self, step: Duration) {
        self.interval = step_interval(&mut self.steps, &mut self.step_count, &mut self.step_pos, step);
    }

    /// With the card's time summed (`crate::cardzones::times`): every list
    /// of ours that has run lands its marks, in the order the lists ran.
    /// (A list landed already lands nothing.)
    fn land(&mut self) {
        self.land_async();
        if !crate::cardzones::times() {
            return;
        }
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        for place in ran_in_order(self.lists.iter().map(|l| l.sent), finished) {
            self.lists[place].zones.landed();
        }
    }

    /// The card has run the async lists whose fence value its reading passes:
    /// what they name retires, and their marks land on the compute queue's
    /// row (`crate::cardzones`).
    fn land_async(&mut self) {
        let Some(fence) = self.async_fence.clone() else { return };
        // SAFETY: our fence.
        let finished = unsafe { fence.GetCompletedValue() };
        self.async_retiring.retain(|(value, _)| *value > finished);
        if !crate::cardzones::times() {
            return;
        }
        for place in ran_in_order(self.async_lists.iter().map(|l| l.sent), finished) {
            self.async_lists[place].zones.landed_on_queue(crate::queues::COMPUTE);
        }
    }

    /// Records with `record` into a list of ours on the async compute queue,
    /// which the card runs behind the Direct list signalled `wait_direct_value`
    /// (the one that copied and prepared the pictures it reads), and signals
    /// the async fence behind it. False if no list was sent, or the
    /// generation refused the list (`record` false). Its marks land on the
    /// compute queue's row (`crate::cardzones::OwnerLanded::close_on_queue`).
    fn run_async_compute(
        &mut self,
        host: &Host,
        wait_direct_value: u64,
        name: &'static str,
        record: impl FnOnce(&ID3D12GraphicsCommandList, &crate::cardzones::OwnerLanded) -> bool,
    ) -> bool {
        let (Some(queue), Some(fence)) = (self.async_queue.clone(), self.async_fence.clone()) else {
            return false;
        };
        // SAFETY: our fence.
        let finished = unsafe { fence.GetCompletedValue() };
        self.async_retiring.retain(|(value, _)| *value > finished);
        self.land_async();
        let index = match self.async_lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator =
                            host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)?;
                        list.Close()?;
                        Ok(OwnList {
                            allocator,
                            list,
                            sent: 0,
                            zones: Default::default(),
                        })
                    })()
                };
                match made {
                    Ok(list) => {
                        self.async_lists.push(list);
                        self.async_lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no host compute list");
                        return false;
                    }
                }
            }
        };
        let own = &mut self.async_lists[index];
        // SAFETY: the list's last run has finished; `record` records into an
        // open list; the list is closed before it runs; the queue waits only
        // for the Direct list whose fence is `self.fence`'s, then runs it and
        // signals the async fence.
        let ran = unsafe {
            (|| -> windows::core::Result<bool> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                own.zones.begin(&own.list, name);
                if !record(&own.list, &own.zones) {
                    own.zones.not_sent();
                    let _ = own.list.Close();
                    return Ok(false);
                }
                own.zones.close_on_queue(host, &own.list, crate::queues::COMPUTE);
                own.list.Close()?;
                queue.Wait(&self.fence, wait_direct_value)?;
                queue.ExecuteCommandLists(&[Some(own.list.cast::<ID3D12CommandList>()?)]);
                queue.Signal(&fence, self.async_sent + 1)?;
                Ok(true)
            })()
        };
        match ran {
            Ok(true) => {
                self.async_sent += 1;
                own.sent = self.async_sent;
                true
            }
            Ok(false) => false,
            Err(e) => {
                own.zones.not_sent();
                static SAID: AtomicBool = AtomicBool::new(false);
                ASYNC_FG_FAILED.store(true, Relaxed);
                if !SAID.swap(true, Relaxed) {
                    tracing::warn!(
                        error = %e,
                        "frame generation: FSR's list did not run on the async queue; the Direct queue is used from \
                         here (said once)"
                    );
                }
                false
            }
        }
    }

    /// Puts the pictures a Direct list prepared for a generation that will
    /// not run back to their states of rest (`prepared`: it moved the
    /// generated one and the colour without the interface too), on a list of
    /// ours behind it. False if that list did not run.
    fn restore_prepared(
        &mut self,
        host: &Host,
        pictures: &Arc<Pictures>,
        hudless: Option<&ID3D12Resource>,
        prepared: bool,
    ) -> bool {
        let pictures = pictures.clone();
        let hudless = hudless.cloned();
        self.run(host, CARD_SHOWN, |list, _| {
            let mut barriers = vec![transition(
                &pictures.kept,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                PICTURE_REST,
            )];
            if prepared {
                barriers.push(transition(
                    &pictures.generated[0],
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    PICTURE_REST,
                ));
                if let Some(hudless) = &hudless {
                    barriers.push(transition(
                        hudless,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ));
                }
            }
            // SAFETY: an open list of ours; textures the list before it left
            // in the states above, on the same queue.
            unsafe { list.ResourceBarrier(&barriers) };
        })
    }

    /// Puts the pictures an async pass left in compute states back to rest on
    /// the Direct queue (every slot: generation stopped, resized, or caught
    /// up with its pictures).
    fn flush_async_restore(&mut self, host: &Host) {
        let pending = std::mem::take(&mut self.async_pending);
        for one in pending {
            self.flush_pending(host, one);
        }
    }

    /// Puts one async pass's pictures back to rest, and either retires them
    /// behind the restore list or leaves them to the async fence when no list
    /// of ours ran.
    fn flush_pending(&mut self, host: &Host, pending: AsyncPending) {
        if let Some(fence) = self.async_fence.clone()
            // SAFETY: our fence.
            && unsafe { fence.GetCompletedValue() } < pending.fence_value
        {
            // (The card waits, not the CPU: the restore follows the pass.)
            host.wait_own(&fence, pending.fence_value);
        }
        let hudless = pending.hudless.as_ref().map(|(texture, _)| texture.clone());
        if self.restore_prepared(host, &pending.pictures, hudless.as_ref(), true) {
            // The guard on the colour without the interface, and the pictures,
            // until the restore has run.
            self.retire(Box::new(pending));
        } else {
            // (No list of ours ran: the async fence still owns the guard.)
            self.async_retiring.push((pending.fence_value, Box::new(pending)));
        }
    }

    /// Records with `record` into a list of ours whose last run has
    /// finished (a new one if none has), runs it on the graphics queue and
    /// signals our fence behind it. False if there was no list or it did
    /// not run. The card's time in the list goes under `name` up to where
    /// `record` marks another (`crate::cardzones::OwnerLanded::mark`).
    fn run(
        &mut self,
        host: &Host,
        name: &'static str,
        record: impl FnOnce(&ID3D12GraphicsCommandList, &crate::cardzones::OwnerLanded),
    ) -> bool {
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        self.retiring.retain(|(value, _)| *value > finished);
        // (Behind the fence's reading: the list taken below has landed.)
        self.land();
        let index = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                        list.Close()?;
                        Ok(OwnList {
                            allocator,
                            list,
                            sent: 0,
                            zones: Default::default(),
                        })
                    })()
                };
                match made {
                    Ok(list) => {
                        self.lists.push(list);
                        self.lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no host list");
                        return false;
                    }
                }
            }
        };
        let own = &mut self.lists[index];
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; the list is closed before it runs.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                own.zones.begin(&own.list, name);
                record(&own.list, &own.zones);
                own.zones.close(host, &own.list);
                own.list.Close()?;
                host.run_own(&own.list, &self.fence, self.sent + 1)
            })()
        };
        match ran {
            Ok(()) => {
                self.sent += 1;
                own.sent = self.sent;
                true
            }
            Err(e) => {
                own.zones.not_sent();
                tracing::warn!(error = %e, "frame generation: a list of ours did not run");
                false
            }
        }
    }

    /// Keeps `thing` until the list of ours run last has finished.
    fn retire(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.retiring.push((self.sent, thing));
    }

    /// Shows one of our pictures: put into the swap chain's buffer on a
    /// list of ours, with the planes over it, then presented. `slot` names
    /// the [`Presenting::pictures_slots`] entry the picture belongs to.
    fn show(&mut self, host: &Host, shown: Shown, slot: usize) {
        let Some(pictures) = self.pictures_slots.get(slot).and_then(|p| p.clone()) else { return };
        debug_assert_eq!(pictures.slot, slot, "the slot's pictures must name the slot");
        let source = match shown {
            Shown::Kept => &pictures.kept,
            Shown::Generated(i) => &pictures.generated[i],
        };
        // SAFETY: our swap chain.
        let back = unsafe {
            let index = self.swap_chain.GetCurrentBackBufferIndex();
            self.swap_chain.GetBuffer::<ID3D12Resource>(index)
        };
        let Ok(back) = back else { return };
        let (size, format) = self.window;
        // Copied where it has the window's size, drawn stretched where not.
        let whole = [pictures.made_for.0, pictures.made_for.1] == size
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport(size).is_none();
        // The layer's panel over the picture, if one shows: its buffer.
        let mut panel = None;
        // The pictures an async pass left in compute states: the Direct queue
        // waits for it (the card, not the CPU) where it has not finished, and
        // this list puts them back to rest before it reads one.
        let restoring = self
            .async_pending
            .iter()
            .position(|p| p.slot == slot)
            .map(|i| self.async_pending.remove(i));
        if let Some(pending) = &restoring
            && let Some(fence) = &self.async_fence
            // SAFETY: our fence.
            && unsafe { fence.GetCompletedValue() } < pending.fence_value
        {
            host.wait_own(fence, pending.fence_value);
        }
        let ran = self.run(host, CARD_SHOWN, |list, _| {
            if let Some(pending) = &restoring {
                let mut barriers = vec![
                    transition(&pending.pictures.generated[0], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PICTURE_REST),
                    transition(&pending.pictures.kept, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, PICTURE_REST),
                ];
                if let Some((hudless, _)) = &pending.hudless {
                    barriers.push(transition(
                        hudless,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ));
                }
                // SAFETY: an open list of ours; the pictures the async pass
                // left in the states above, whose fence the queue waits for.
                unsafe { list.ResourceBarrier(&barriers) };
            }
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                if *state != next {
                    // SAFETY: an open list of ours and the swap chain's
                    // current buffer, in the state the list left it in.
                    unsafe { list.ResourceBarrier(&[transition(&back, *state, next)]) };
                    *state = next;
                }
            };
            // SAFETY: an open list of ours, the swap chain's current buffer
            // and textures of ours in their states of rest.
            unsafe {
                if whole {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    list.CopyResource(&back, source);
                }
                if !whole || !pictures.over.is_empty() {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if !whole {
                        crate::planes::record(host, list, &back, size, format, source, DXGI_FORMAT(pictures.made_for.2), false);
                    }
                    for (plane, viewed) in &pictures.over {
                        crate::planes::record(host, list, &back, size, format, plane, *viewed, true);
                    }
                }
                if crate::overlay::shown() {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    panel = crate::overlay::record(host, list, &back, format, size[0], size[1]);
                }
                to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
            }
        });
        if let Some(pending) = restoring {
            if ran {
                // The guard on the colour without the interface, and the
                // pictures, until this list has run.
                self.retire(Box::new(pending));
            } else {
                // (No list of ours ran: nothing put them back; the async
                // fence still owns the guard.)
                self.async_retiring.push((pending.fence_value, Box::new(pending)));
            }
        }
        if let Some(panel) = panel {
            // Until that list has run (or at once, if it did not).
            self.retire(Box::new(panel));
        }
        if ran {
            self.present();
        }
    }

    fn present(&self) {
        let _zone = larp_tracy::zone!("frame generation: swap chain Present");
        // SAFETY: our swap chain, whose current buffer a list on the queue writes.
        crate::host::presented(unsafe { self.swap_chain.Present(0, crate::host::present_flags()) });
        PRESENTED.fetch_add(1, Relaxed);
    }

    /// The title's next frame is here: of what still waits, the generated
    /// pictures are let go and the title's own picture is shown now.
    fn catch_up(&mut self, host: &Host) {
        self.anchor = None;
        let waiting = std::mem::take(&mut self.waiting);
        for w in waiting {
            match w.shown {
                Shown::Generated(_) => {
                    DROPPED.fetch_add(1, Relaxed);
                }
                Shown::Kept => {
                    LATE.fetch_add(1, Relaxed);
                    self.show(host, Shown::Kept, w.slot);
                }
            }
        }
        // An async pass no show took (nothing still waited of its frame).
        self.flush_async_restore(host);
    }

    /// The double-buffered pacer's catch-up: flushes ONLY the slot about to
    /// be reused (its entries are two frames old), leaving the frame just
    /// presented in the other slot to show at its exact `made_at + step`
    /// midpoint.
    fn catch_up_slot(&mut self, host: &Host, slot: usize) {
        let stale = take_slot(&mut self.waiting, slot);
        for w in stale {
            match w.shown {
                Shown::Generated(_) => {
                    DROPPED.fetch_add(1, Relaxed);
                }
                Shown::Kept => {
                    LATE.fetch_add(1, Relaxed);
                    self.show(host, Shown::Kept, slot);
                }
            }
        }
        // A pass still in flight for this slot must put its textures back
        // before the slot is written again.
        if let Some(i) = self.async_pending.iter().position(|p| p.slot == slot) {
            let pending = self.async_pending.remove(i);
            self.flush_pending(host, pending);
        }
    }

    /// The next presented frame's number.
    fn next_generation(&mut self) -> u64 {
        self.generation += 1;
        self.generation
    }

    /// Queues a picture in time order: the pacer takes the earliest due one,
    /// and a later frame's `Generated(0)` may fall between an earlier frame's
    /// `Kept` and its own (`catch_up_slot` leaves that `Kept` in place).
    fn push_waiting(&mut self, w: WaitingPicture) {
        let at = self.waiting.iter().position(|e| e.at > w.at).unwrap_or(self.waiting.len());
        self.waiting.insert(at, w);
    }

    /// Re-orders what waits after an anchor moved some deadlines (Cycle 21's
    /// even-cadence rewrite).
    fn sort_waiting(&mut self) {
        if self.waiting.len() > 1 {
            let mut v: Vec<WaitingPicture> = self.waiting.drain(..).collect();
            v.sort_by_key(|w| w.at);
            self.waiting.extend(v);
        }
    }

    /// Waits until every list of ours has run, on either queue (bounded: a
    /// removed device never signals).
    fn wait(&self) {
        let until = Instant::now() + Duration::from_secs(2);
        // SAFETY: our fence.
        while unsafe { self.fence.GetCompletedValue() } < self.sent && Instant::now() < until {
            std::thread::sleep(Duration::from_micros(200));
        }
        if let Some(fence) = &self.async_fence {
            // SAFETY: our fence.
            while unsafe { fence.GetCompletedValue() } < self.async_sent && Instant::now() < until {
                std::thread::sleep(Duration::from_micros(200));
            }
        }
    }

    /// Our pictures for a frame of this size and format, with `count`
    /// generated ones, in slot `slot` of [`Presenting::pictures_slots`], and
    /// our copies for the planes `over` it.
    fn pictures_for(
        &mut self,
        slot: usize,
        size: [u32; 2],
        format: DXGI_FORMAT,
        count: usize,
        over: &[Over],
    ) -> Option<Arc<Pictures>> {
        let key = (size[0], size[1], format.0);
        let (over_descs, over_for): (Vec<_>, Vec<_>) = over.iter().map(|plane| describe(&plane.0.texture)).unzip();
        if let Some(p) = self.pictures_slots[slot]
            .as_ref()
            .filter(|p| p.made_for == key && p.generated.len() == count && p.over_for == over_for)
        {
            return Some(p.clone());
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let kept = texture(&desc, PICTURE_REST)?;
        let generated = (0..count).map(|_| texture(&desc, PICTURE_REST)).collect::<Option<Vec<_>>>()?;
        // As the title's, less what only its own use needs: a copy is
        // written by copies and read by the draw.
        let over = over_descs
            .into_iter()
            .zip(over)
            .map(|(mut desc, plane)| {
                desc.Alignment = 0;
                desc.Flags = D3D12_RESOURCE_FLAG_NONE;
                Some((texture(&desc, OVER_REST)?, plane.1))
            })
            .collect::<Option<Vec<_>>>()?;
        let made = Arc::new(Pictures { kept, generated, over, made_for: key, over_for, slot });
        if let Some(old) = self.pictures_slots[slot].replace(made.clone()) {
            self.retire(Box::new(old));
        }
        Some(made)
    }
}

/// Makes the feature `made` names (NGX's on `list`).
fn make_feature(list: &ID3D12GraphicsCommandList, made: Made) -> Option<Feature> {
    let _zone = larp_tracy::zone!("frame generation: make the feature");
    let (picture, render) = (made.picture, made.render);
    // (What the feature takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory("right before the frame generation feature is made");
    let of = match made.generator {
        Generator::Dlss => make_ngx(list, picture, render).map(Of::Ngx),
        generator @ (Generator::Fsr | Generator::Ditto) => match crate::fsrfg::Context::make(
            generator.library(),
            [picture.0, picture.1],
            DXGI_FORMAT(picture.2),
            render,
            made.flags,
        ) {
            Ok(context) => Some(Of::Fsr(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    flags = format_args!("{:#x}", made.flags),
                    "{} frame generation: {why}; the title's frames are presented as they are",
                    generator.name()
                );
                None
            }
        },
        Generator::Mvfg => match crate::mvfg::Context::make([picture.0, picture.1], DXGI_FORMAT(picture.2), render) {
            Ok(context) => Some(Of::Mvfg(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    "MVFG frame generation: {why}; the title's frames are presented as they are"
                );
                None
            }
        },
    };
    memory("right after the frame generation feature is made");
    let of = of?;
    FEATURES[made.generator.index()].fetch_add(1, Relaxed);
    match &of {
        Of::Ngx(_) => tracing::info!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            generated_each = generated_each(),
            "DLSS frame generation: feature made"
        ),
        Of::Fsr(context) => {
            if made.generator == Generator::Fsr {
                *held(&FSR_RUNS) = Some(context.provider.clone());
            }
            tracing::info!(
                picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                render = format_args!("{}x{}", render[0], render[1]),
                flags = format_args!("{:#x}", made.flags),
                version = %context.provider,
                card_memory_mb = context.memory / (1 << 20),
                "{} frame generation: context made",
                made.generator.name()
            );
        }
        Of::Mvfg(context) => tracing::info!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            card_memory_mb = context.memory / (1 << 20),
            generated_each = generated_each(),
            "MVFG frame generation: context made"
        ),
    }
    Some(Feature { of, made_for: made })
}

/// Makes NGX's feature on `list` for pictures of `picture` and inputs of
/// `render`.
fn make_ngx(list: &ID3D12GraphicsCommandList, picture: (u32, u32, i32), render: [u32; 2]) -> Option<NgxFeature> {
    let ngx = crate::dlss::ngx()?;
    let _held = crate::dlss::lock();
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        tracing::error!(result = %result_text(result), "DLSS frame generation: no parameter map");
        return None;
    }
    let map = Map { params, layout: ngx.layout };
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", picture.0);
    map.set_u32(c"Height", picture.1);
    map.set_u32(c"DLSSG.BackbufferFormat", picture.2 as u32);
    map.set_u32(c"DLSSG.InternalWidth", render[0]);
    map.set_u32(c"DLSSG.InternalHeight", render[1]);
    map.set_u32(c"DLSSG.DynamicResolution", 0);
    crate::mfg::try_unlock_loaded_providers();
    let mut handle = std::ptr::null_mut();
    // SAFETY: an open list of ours, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list.as_raw(), NGX_FEATURE_FRAME_GENERATION, params, &mut handle) };
    crate::mfg::try_unlock_loaded_providers();
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        tracing::error!(
            result = %result_text(result),
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            "DLSS frame generation: the feature could not be made; the title's frames are presented as they are"
        );
        return None;
    }
    Some(NgxFeature { handle: handle as usize, params: params as usize })
}

/// What one of NGX's evaluations is told, besides its index.
struct Evaluation<'a> {
    feature: &'a NgxFeature,
    pictures: &'a Pictures,
    inputs: &'a Inputs,
    view: &'a View,
    clip_to_earlier: [[f32; 4]; 4],
    earlier_to_clip: [[f32; 4]; 4],
    reset: bool,
    count: u32,
    /// The colour without the interface (`crate::hudless`), read as
    /// `DLSSG.HUDLess`; none: the input stays empty.
    hudless: Option<&'a ID3D12Resource>,
}

/// Evaluates NGX's generated frame `index` (from 1) on `list`; the result
/// code.
fn evaluate(list: &ID3D12GraphicsCommandList, e: &Evaluation, index: u32) -> u32 {
    let Some(ngx) = crate::dlss::ngx() else { return 0xBAD0_0000 };
    let map = Map { params: e.feature.params as *mut Params, layout: ngx.layout };
    let (inputs, view) = (e.inputs, e.view);
    let to_clip = single(&view.to_clip);
    let from_clip = single(&view.from_clip);
    let identity = single(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);
    let [right, up, forward, at] = view.axes();
    let (width, height) = (inputs.render[0].max(1) as f32, inputs.render[1].max(1) as f32);
    let [scale_x, scale_y] = normalized_motion_scale(inputs.vectors_scale, inputs.vectors_size);
    let _held = crate::dlss::lock();
    map.set_resource(c"DLSSG.Backbuffer", e.pictures.kept.as_raw());
    map.set_resource(c"DLSSG.MVecs", inputs.copies.vectors.as_raw());
    map.set_resource(c"DLSSG.Depth", inputs.copies.depth.as_raw());
    map.set_resource(
        c"DLSSG.HUDLess",
        e.hudless.map_or(std::ptr::null_mut(), |t| t.as_raw() as *mut c_void),
    );
    map.set_resource(c"DLSSG.UI", std::ptr::null_mut());
    map.set_resource(c"DLSSG.UIAlpha", std::ptr::null_mut());
    map.set_resource(c"DLSSG.BidirectionalDistortionField", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputInterpolated", e.pictures.generated[index as usize - 1].as_raw());
    map.set_resource(c"DLSSG.OutputReal", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputDisableInterpolation", std::ptr::null_mut());
    map.set_u32(c"DLSSG.MultiFrameCount", e.count);
    map.set_u32(c"DLSSG.MultiFrameIndex", index);
    map.set_pointer(c"DLSSG.CameraViewToClip", to_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToCameraView", from_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToLensClip", identity.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToPrevClip", e.clip_to_earlier.as_ptr().cast());
    map.set_pointer(c"DLSSG.PrevClipToClip", e.earlier_to_clip.as_ptr().cast());
    // The upscaler's jitter is in render pixels; in clip space as the title
    // gives it to its shaders: twice it, with y down, over the size.
    map.set_f32(c"DLSSG.JitterOffsetX", 2.0 * inputs.jitter[0] / width);
    map.set_f32(c"DLSSG.JitterOffsetY", -2.0 * inputs.jitter[1] / height);
    map.set_f32(c"DLSSG.MvecScaleX", scale_x);
    map.set_f32(c"DLSSG.MvecScaleY", scale_y);
    map.set_f32(c"DLSSG.CameraPinholeOffsetX", 0.0);
    map.set_f32(c"DLSSG.CameraPinholeOffsetY", 0.0);
    for (names, v) in [
        ([c"DLSSG.CameraPosX", c"DLSSG.CameraPosY", c"DLSSG.CameraPosZ"], at),
        ([c"DLSSG.CameraUpX", c"DLSSG.CameraUpY", c"DLSSG.CameraUpZ"], up),
        ([c"DLSSG.CameraRightX", c"DLSSG.CameraRightY", c"DLSSG.CameraRightZ"], right),
        ([c"DLSSG.CameraFwdX", c"DLSSG.CameraFwdY", c"DLSSG.CameraFwdZ"], forward),
    ] {
        for (name, value) in names.into_iter().zip(v) {
            map.set_f32(name, value);
        }
    }
    map.set_f32(c"DLSSG.CameraNear", view.near);
    map.set_f32(c"DLSSG.CameraFar", view.far);
    map.set_f32(c"DLSSG.CameraFOV", view.fov);
    map.set_f32(c"DLSSG.CameraAspectRatio", view.aspect);
    map.set_u32(c"DLSSG.ColorBuffersHDR", u32::from(e.pictures.made_for.2 == DXGI_FORMAT_R16G16B16A16_FLOAT.0));
    map.set_u32(c"DLSSG.DepthInverted", u32::from(inputs.depth_inverted));
    map.set_u32(c"DLSSG.CameraMotionIncluded", 1);
    map.set_u32(c"DLSSG.Reset", u32::from(e.reset && index == 1));
    map.set_u32(c"DLSSG.NotRenderingGameFrames", 0);
    map.set_u32(c"DLSSG.OrthoProjection", 0);
    map.set_u32(c"DLSSG.MvecDilated", 0);
    map.set_u32(c"DLSSG.MvecJittered", u32::from(inputs.vectors_jittered));
    map.set_u32(c"DLSSG.MenuDetectionEnabled", 0);
    // The title's textures may be larger than the part a frame uses.
    for (base, size, used) in [
        ([c"DLSSG.MVecsSubrectBaseX", c"DLSSG.MVecsSubrectBaseY"], [c"DLSSG.MVecsSubrectWidth", c"DLSSG.MVecsSubrectHeight"], inputs.vectors_size),
        ([c"DLSSG.DepthSubrectBaseX", c"DLSSG.DepthSubrectBaseY"], [c"DLSSG.DepthSubrectWidth", c"DLSSG.DepthSubrectHeight"], inputs.render),
    ] {
        map.set_u32(base[0], 0);
        map.set_u32(base[1], 0);
        map.set_u32(size[0], used[0]);
        map.set_u32(size[1], used[1]);
    }
    // SAFETY: an open list of ours, a live feature and its map; the
    // matrices the map points to live until the call returns.
    unsafe { (ngx.evaluate)(list.as_raw(), e.feature.handle as *const c_void, map.params, std::ptr::null()) }
}

/// Why a generation failed where NGX's evaluation returned the failure
/// `result`.
fn evaluation_failure(result: u32) -> String {
    format!("an evaluation returned {}", result_text(result))
}

#[cfg(test)]
#[test]
fn a_failed_evaluation_names_its_result() {
    assert!(
        evaluation_failure(0xBAD0_0005)
            .starts_with("an evaluation returned 0xbad00005 (InvalidParameter: ")
    );
}

/// A plane the title lays over its picture (a title texture's host copy)
/// and the format it is read in.
pub(crate) type Over<'a> = (&'a crate::resource::HostTexture, DXGI_FORMAT);

/// `generator` goes off at the title's next present ([`switch`]) and stays
/// off: what failed would fail again.
///
/// `to_try` gives what the player can do about it, if anything; it is asked
/// only where this is the call that gives the generator up.
fn give_up(
    generator: Generator,
    why: std::fmt::Arguments,
    to_try: impl FnOnce() -> Option<String>,
) {
    let why = why.to_string();
    if GAVE_UP[generator.index()].set(why.clone()).is_ok() {
        let named = ASKED_GENERATOR.load(Relaxed) != 0;
        tracing::error!(
            "{}",
            give_up_line(generator, &why, named, to_try().as_deref())
        );
    }
}

/// The line that says `generator` is given up for the run: why, what
/// follows (`named`: a generator was asked for by name, so no other takes
/// over) and, on a line of its own, what to try.
fn give_up_line(generator: Generator, why: &str, named: bool, to_try: Option<&str>) -> String {
    let after = if named {
        "the title's frames are presented as they are"
    } else {
        "the other generator takes over where it can"
    };
    let to_try = to_try.map_or(String::new(), |what| format!("\n  to try: {what}"));
    format!(
        "{} frame generation is off for the rest of the run: {why}; {after}{to_try}",
        generator.name()
    )
}

/// Whether a generator is given up for the run, now that `failures` of its
/// generations failed in a row.
fn gives_up(failures: u32) -> bool {
    failures >= FAILURES_TO_GIVE_UP
}

/// Why a generator is given up after failures in a row, the last of them
/// for `why`.
fn failures_in_a_row(why: &str) -> String {
    format!("{FAILURES_TO_GIVE_UP} generations failed in a row, the last: {why}")
}

/// What a player can try once `generator` is given up after failed
/// generations: for DLSS, whose failures are NGX's refusals, another model
/// or another generator. `folder_named` is as for [`models_place`];
/// `dlssg_version` gives what is said of the model's version
/// ([`dlssg_version`]), and is asked only for DLSS.
fn to_try(
    generator: Generator,
    folder_named: bool,
    dlssg_version: impl FnOnce() -> String,
) -> Option<String> {
    (generator == Generator::Dlss).then(|| {
        format!(
            "another version of nvngx_dlssg.dll in {} ({}), or another generator: \
             LARP_FRAME_GENERATOR=fsr, mvfg or ditto, or the layer's menu (with none named, FSR takes over where it \
             can)",
            models_place(folder_named),
            dlssg_version()
        )
    })
}

#[cfg(test)]
mod give_up_tests {
    use super::{
        FAILURES_TO_GIVE_UP, Generator, failures_in_a_row, give_up_line, gives_up, to_try,
    };

    #[test]
    fn a_generator_is_given_up_at_the_eighth_failure_in_a_row() {
        assert_eq!(FAILURES_TO_GIVE_UP, 8);
        assert!((0..8).all(|failures| !gives_up(failures)));
        assert!(gives_up(8) && gives_up(9));
    }

    #[test]
    fn the_reason_names_the_count_and_the_last_failure() {
        let why =
            failures_in_a_row("an evaluation returned 0xbad00005 (InvalidParameter: a parameter)");
        assert_eq!(
            why,
            "8 generations failed in a row, the last: an evaluation returned 0xbad00005 (InvalidParameter: a parameter)"
        );
    }

    #[test]
    fn what_to_try_is_said_for_dlss_with_the_models_version_and_the_other_generators() {
        let said = to_try(Generator::Dlss, true, || {
            "the nvngx_dlssg.dll loaded is version 310.2.1.0".to_owned()
        })
        .expect("advice");
        assert!(
            said.starts_with(
                "another version of nvngx_dlssg.dll in the model folder LARP_DLSS_PATH (the nvngx_dlssg.dll loaded \
                 is version 310.2.1.0), or another generator"
            ),
            "{said}"
        );
        assert!(
            said.contains("with none named, FSR takes over where it can"),
            "{said}"
        );
        assert!(
            said.contains("LARP_FRAME_GENERATOR=fsr, mvfg or ditto"),
            "{said}"
        );
    }

    #[test]
    fn without_a_model_folder_what_to_try_names_the_programs_own() {
        let said = to_try(Generator::Dlss, false, || {
            "its version is not known".to_owned()
        })
        .expect("advice");
        assert!(
            said.starts_with(
                "another version of nvngx_dlssg.dll in larp.exe's folder, as LARP_DLSS_PATH names no model folder (its \
                 version is not known), or another generator"
            ),
            "{said}"
        );
    }

    #[test]
    fn nothing_to_try_is_said_for_the_other_generators_and_no_file_is_read() {
        for generator in [Generator::Fsr, Generator::Mvfg, Generator::Ditto] {
            assert_eq!(
                to_try(generator, true, || panic!("the version was asked for")),
                None,
                "{generator:?}"
            );
        }
    }

    #[test]
    fn the_line_says_the_generator_why_and_what_follows() {
        assert_eq!(
            give_up_line(Generator::Fsr, "no fence", false, None),
            "FSR frame generation is off for the rest of the run: no fence; the other generator takes over where it can"
        );
        assert_eq!(
            give_up_line(Generator::Dlss, "no fence", true, None),
            "DLSS frame generation is off for the rest of the run: no fence; the title's frames are presented as they are"
        );
    }

    #[test]
    fn what_to_try_is_on_a_second_indented_line() {
        let line = give_up_line(
            Generator::Dlss,
            "8 failed, the last: 0xbad00005",
            true,
            Some("another model"),
        );
        let lines: Vec<&str> = line.lines().collect();
        assert_eq!(lines.len(), 2, "{line}");
        assert!(
            lines[0].contains("0xbad00005") && lines[0].ends_with("presented as they are"),
            "{line}"
        );
        assert_eq!(lines[1], "  to try: another model");
    }
}

/// Inputs gathered so far are let go: no present takes them.
fn forget_inputs() {
    {
        let mut pending = held(&PENDING);
        pending.clear();
        PENDING_ANY.store(false, Relaxed);
    }
    *held(&SUBMITTED) = None;
    {
        let mut copies = held(&COPIES);
        copies.slots = [None, None, None];
        copies.next = 0;
    }
}

/// Takes up `wanted`, the generator and count asked for, at this present
/// of the title's where they are not the ones in use (the module's comment
/// says what each change does); the count in use after.
fn switch(
    presenting: &mut Option<Presenting>,
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    window: ([u32; 2], DXGI_FORMAT),
    (generator, wanted): (Generator, u32),
) -> u32 {
    let current = generated_each();
    if wanted == current && (wanted == 0 || running() == Some(generator)) {
        return current;
    }
    if wanted == 0 {
        if let Some(mut p) = presenting.take() {
            // The last frame's own picture before the caller presents this
            // one; then nothing of ours runs when all of it is released.
            p.catch_up(host);
            p.wait();
            p.land();
        }
        forget_inputs();
        GENERATED_EACH.store(0, Relaxed);
        RUNNING.store(0, Relaxed);
        tracing::info!("frame generation: off; the title's frames are presented as they are");
        return 0;
    }
    match presenting {
        Some(p) => {
            p.anew = true;
            p.earlier = None;
            p.failures = 0;
        }
        None => {
            // Of frames before it was on, and maybe of one long before.
            forget_inputs();
            let Some(made) = Presenting::new(host, swap_chain, window) else {
                give_up(generator, format_args!("no fence"), || None);
                return 0;
            };
            *presenting = Some(made);
            static PACER: Once = Once::new();
            PACER.call_once(|| {
                let _ = std::thread::Builder::new().name("larp-frame-pacer".into()).spawn(pacer);
            });
        }
    }
    GENERATED_EACH.store(wanted, Relaxed);
    RUNNING.store(generator.index() as u32 + 1, Relaxed);
    tracing::info!(
        generated_each = wanted,
        "{} frame generation: on, {wanted} generated to each frame of the title ({}x)",
        generator.name(),
        wanted + 1
    );
    wanted
}

/// The title presents `shown` (a title texture's host copy of `size`)
/// with the planes `over` it, in a window of `window`; `format` is the
/// swap chain's, which fits `shown`. True: its picture is shown by us,
/// after the frames generated before it. False: the caller presents it as
/// it always did (`plain`: it has to, the frame is read back at once), and
/// nothing of ours waits to be shown.
pub(crate) fn present(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
) -> bool {
    // The frame's colour without the interface: this present's texture joins the
    // ring of textures the title presents, and the first copy submitted for it
    // since its last present, if any, is it (`crate::hudless`). Consumed
    // here whether or not this frame is generated: a copy of an earlier
    // frame's composite is never taken for a later one's.
    let hudless = crate::hudless::presented(&shown.texture);
    let target = wanted();
    if target.1 == 0 && generated_each() == 0 {
        // Off, and nothing of ours is left.
        return false;
    }
    let locked = crate::spiketrace::enabled().then(Instant::now);
    let mut presenting = held(&PRESENTING);
    if let Some(started) = locked {
        crate::spiketrace::record_fg_wait_us(started.elapsed().as_micros() as u64);
    }
    let _zone = larp_tracy::zone!("frame generation: present");
    let each = switch(&mut presenting, host, swap_chain, (window, format), target);
    if each == 0 {
        return false;
    }
    let generator = target.0;
    let Some(p) = presenting.as_mut() else { return false };
    if p.swap_chain != *swap_chain {
        p.swap_chain = swap_chain.clone();
    }
    // (A frame that steps aside below records no list of ours.)
    p.land();
    // FSR's generation on the compute queue of its own (`LARP_OPT_ASYNC_FG`):
    // this list copies and prepares what it reads, and the compute list made
    // after it runs concurrently with the title's next frame.
    let async_fsr = use_async_fsr(generator);
    let even_cadence_mode = async_fsr && async_fg_pacer_mode() >= 2;
    if even_cadence_mode {
        // Cycle 21: leave the frame just presented in the other slot to show
        // at its exact `made_at + step` midpoint. Only the slot this frame
        // reuses (two frames old) is flushed, when its pictures are taken
        // (`p.catch_up_slot`).
    } else {
        // What still waits is shown in the window as it was when it was made.
        p.catch_up(host);
    }
    p.window = (window, format);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    let now = Instant::now();
    if let Some(last) = p.last.replace(now) {
        p.step = now.duration_since(last);
        // The interval is the median of the title's last frames, not half
        // the last step and half the one before it: one 90-150 ms hitch
        // moved the old mean up by 30-50 ms, the next fast frame arrived
        // before the picture queued at that interval was due, and the
        // pictures were presented in alternating 17 ms and 60 ms steps.
        // A median of five leaves a hitch or two unmoved and follows a real
        // change of the scene's load in three frames.
        p.take_step(clamp_step(p.step));
    }
    let inputs = held(&SUBMITTED).take();
    // Why this frame is presented as it is, if it is.
    let aside = |p: &mut Presenting, counter: &AtomicU64| {
        counter.fetch_add(1, Relaxed);
        p.anew = true;
        p.earlier = None;
        false
    };
    if plain {
        return aside(p, &STEPPED_ASIDE);
    }
    let Some(inputs) = inputs else { return aside(p, &NO_INPUTS) };
    let Some(view) = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                camera = ?inputs.camera,
                planes = ?inputs.planes,
                fov = inputs.fov,
                "frame generation: the title's viewport record is not the camera of its upscaler dispatch (no \
                 record, axes not of length one and at right angles, or other planes or field of view); such frames \
                 are presented as they are (said once; counted)"
            );
        }
        return aside(p, &NO_CAMERA);
    };
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                camera = ?inputs.camera,
                render = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                motion_vectors = format_args!("{}x{} scale {} {}", inputs.vectors_size[0], inputs.vectors_size[1], inputs.vectors_scale[0], inputs.vectors_scale[1]),
                jitter = format_args!("{} {}", inputs.jitter[0], inputs.jitter[1]),
                depth_inverted = inputs.depth_inverted,
                picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                window = format_args!("{}x{}", window[0], window[1]),
                planes_over = over.len(),
                "frame generation: the first frame with inputs"
            );
        }
    }
    let failed = &FAILED[generator.index()];
    let picture = (size[0], size[1], format.0);
    let wanted = Made {
        generator,
        picture,
        render: inputs.render,
        flags: match generator {
            Generator::Dlss | Generator::Mvfg => 0,
            Generator::Fsr | Generator::Ditto => {
                crate::fsrfg::flags(inputs.depth_inverted, inputs.vectors_jittered, inputs.vectors_at_output, format)
            }
        },
    };
    if p.refused == Some(wanted) {
        return aside(p, failed);
    }
    let slot = if even_cadence_mode {
        let reuse = p.picture_slot;
        // (Its entries are two frames old: flush them while the other
        // slot's pending `Kept` keeps its exact midpoint.)
        p.catch_up_slot(host, reuse);
        p.picture_slot = 1 - reuse;
        reuse
    } else {
        // The legacy pacer and the synchronous path keep one slot: no
        // second set of textures is allocated.
        p.picture_slot = 0;
        0
    };
    let Some(pictures) = p.pictures_for(slot, size, format, each as usize, over) else {
        give_up(
            generator,
            format_args!("no textures for the generated frames"),
            || None,
        );
        return aside(p, failed);
    };
    let reset = p.anew || inputs.reset || p.earlier.is_none();
    let earlier = p.earlier.unwrap_or(view);
    // Whether this list moved the generated picture and the colour without
    // the interface for a generation (as the async path leaves them).
    let mut prepared = false;
    let mut feature = p.feature.clone().filter(|f| f.made_for == wanted);
    let mut made = None;
    // Why the generation failed, if it did.
    let mut failure: Option<String> = None;
    let swap_chain = p.swap_chain.as_raw();
    let frame_ms = p.step.as_secs_f32() * 1000.0;
    // The colour without the interface is only wanted where the interface is no
    // plane of the present ([`crate::hudless`]).
    let hudless = if over.is_empty() { hudless } else { None };
    let ran = p.run(host, CARD_KEPT, |list, zones| {
        if feature.is_none() {
            made = Some(make_feature(list, wanted).map(Arc::new));
            feature = made.clone().flatten();
        }
        // SAFETY: an open list of ours; the title's textures, read where
        // the layouts they have hold a copy's read or bracketed to where
        // one does (`crate::barriers::bracket`); our pictures and copies in
        // their states of rest, which they are left in.
        unsafe {
            let (mut read, mut unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
            for plane in over {
                let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_COPY_SOURCE);
                read.extend(there);
                unread.extend(from);
            }
            crate::barriers::record_textures(list, &read);
            list.ResourceBarrier(&[transition(&pictures.kept, PICTURE_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.CopyResource(&pictures.kept, &shown.texture);
            for ((ours, _), plane) in pictures.over.iter().zip(over) {
                list.ResourceBarrier(&[transition(ours, OVER_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.CopyResource(ours, &plane.0.texture);
                list.ResourceBarrier(&[transition(ours, D3D12_RESOURCE_STATE_COPY_DEST, OVER_REST)]);
            }
            crate::barriers::record_textures(list, &unread);
            // The kept picture, the pictures the generation writes and the
            // colour without the interface all go to the states the generation
            // reads them in with no command between: one batched call.
            let mut preparing: Vec<_> = Vec::with_capacity(4);
            preparing.push(transition(
                &pictures.kept,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
            if feature.is_some() {
                // (FSR's generation makes one picture. On the async path the
                // compute list makes it, and is the only writer; the rest are
                // left for it in the states the generation reads them in.)
                if async_fsr {
                    preparing.push(transition(
                        &pictures.generated[0],
                        PICTURE_REST,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ));
                } else {
                    preparing.extend(
                        pictures
                            .generated
                            .iter()
                            .map(|g| transition(g, PICTURE_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)),
                    );
                }
                // The colour without the interface, read by the evaluation
                // (ours, a copy's destination at rest).
                if let Some(hudless) = &hudless {
                    preparing.push(transition(
                        hudless,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    ));
                }
            }
            list.ResourceBarrier(&preparing);
            let mut after_generation: Vec<_> = Vec::new();
            if let Some(feature) = &feature {
                prepared = async_fsr;
                if async_fsr {
                    // The generation runs on the compute queue, this list's
                    // copy and the states above behind it; the Direct list
                    // that shows the pictures puts them back to rest
                    // ([`Presenting::show`]).
                } else {
                    zones.mark(list, feature.made_for.generator.card_name());
                    match &feature.of {
                        Of::Ngx(ngx) => {
                            let evaluation = Evaluation {
                                feature: ngx,
                                pictures: &pictures,
                                inputs: &inputs,
                                view: &view,
                                clip_to_earlier: single(&view.clip_to_clip_of(&earlier)),
                                earlier_to_clip: single(&earlier.clip_to_clip_of(&view)),
                                reset,
                                count: each,
                                hudless: hudless.as_ref(),
                            };
                            for index in 1..=each {
                                let result = evaluate(list, &evaluation, index);
                                if !succeeded(result) {
                                    failure = Some(evaluation_failure(result));
                                    break;
                                }
                            }
                        }
                        Of::Fsr(context) => {
                            // DittoSR's generation ignores the picture without the
                            // interface its configuration names, and moves all it is
                            // given: it is given that picture, and the interface is
                            // put back over its frame, unmoved ([`crate::mvfg::interface`]).
                            let bare = hudless.as_ref().filter(|h| {
                                context.library() == crate::ffx::Library::Ditto && crate::mvfg::interface_ready() && {
                                    let (a, b) = (h.GetDesc(), pictures.kept.GetDesc());
                                    (a.Width, a.Height, a.Format) == (b.Width, b.Height, b.Format)
                                }
                            });
                            let [right, up, forward, position] = view.axes();
                            let frame = crate::fsrfg::Frame {
                                swap_chain,
                                depth: &inputs.copies.depth,
                                vectors: &inputs.copies.vectors,
                                picture: bare.unwrap_or(&pictures.kept),
                                output: &pictures.generated[0],
                                size,
                                format,
                                render: inputs.render,
                                jitter: inputs.jitter,
                                vectors_scale: inputs.vectors_scale,
                                planes: inputs.planes,
                                fov: inputs.fov,
                                frame_ms,
                                reset,
                                position,
                                up,
                                right,
                                forward,
                                hudless: hudless.as_ref(),
                                allow_async: false,
                            };
                            failure = context.generate(list, &frame).err();
                            if let (None, Some(bare)) = (&failure, bare) {
                                let generated = &pictures.generated[..1];
                                if let Err(why) = crate::mvfg::interface(list, &pictures.kept, bare, generated, size, format) {
                                    static SAID: AtomicBool = AtomicBool::new(false);
                                    if !SAID.swap(true, Relaxed) {
                                        tracing::warn!("DittoSR frame generation: the interface not put back ({why})");
                                    }
                                }
                            }
                        }
                        Of::Mvfg(context) => {
                            let frame = crate::mvfg::Frame {
                                depth: &inputs.copies.depth,
                                vectors: &inputs.copies.vectors,
                                picture: &pictures.kept,
                                outputs: &pictures.generated,
                                size,
                                format,
                                render: inputs.vectors_size,
                                vectors_scale: inputs.vectors_scale,
                                planes: inputs.planes,
                                depth_inverted: inputs.depth_inverted,
                                reset,
                            };
                            failure = context.generate(list, &frame).err();
                        }
                    }
                    // The generated pictures, the colour without the interface
                    // and the kept picture are put back with no command between:
                    // one batched call after the generation.
                    after_generation.extend(
                        pictures
                            .generated
                            .iter()
                            .map(|g| transition(g, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PICTURE_REST)),
                    );
                    if let Some(hudless) = &hudless {
                        after_generation.push(transition(
                            hudless,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        ));
                    }
                }
            }
            // (The async path leaves the kept picture and the colour without
            // the interface where its compute list reads them: the Direct list
            // that shows the pictures puts them back to rest. The sync path
            // restores the kept picture here even if `make_feature` failed, so
            // a refused generation never leaves it in the shader-read state.)
            if !async_fsr {
                after_generation.push(transition(
                    &pictures.kept,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    PICTURE_REST,
                ));
            }
            if !after_generation.is_empty() {
                list.ResourceBarrier(&after_generation);
            }
        }
    });
    // What the list names, until it has run.
    p.retire(Box::new((pictures.clone(), inputs.copies.clone(), feature.clone(), hudless.clone())));
    match made {
        Some(Some(new)) => {
            if let Some(old) = p.feature.replace(new) {
                p.retire(Box::new(old));
            }
        }
        Some(None) => p.refused = Some(wanted),
        None => {}
    }
    if !ran {
        // Nothing of ours ran: the caller's copy shows the frame.
        give_up(
            generator,
            format_args!("a list of ours did not run"),
            || None,
        );
        return aside(p, failed);
    }
    if feature.is_none() || failure.is_some() {
        failed.fetch_add(1, Relaxed);
        if let Some(why) = failure {
            static SAID: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
            if !SAID[generator.index()].swap(true, Relaxed) {
                tracing::error!(
                    "{} frame generation: {why}; the frame is presented as it is (said once; counted)",
                    generator.name()
                );
            }
            p.failures += 1;
            if gives_up(p.failures) {
                give_up(
                    generator,
                    format_args!("{}", failures_in_a_row(&why)),
                    || {
                        to_try(
                            generator,
                            crate::dlss::model_folder().is_some(),
                            dlssg_version,
                        )
                    },
                );
            }
        }
        // The title's picture is in ours: shown from there, once.
        if async_fsr {
            // The list prepared the pictures for a generation that will not
            // run: back to rest, then the title's own picture.
            p.restore_prepared(host, &pictures, hudless.as_ref(), prepared);
        }
        p.anew = true;
        p.earlier = None;
        p.anchor = None;
        p.show(host, Shown::Kept, slot);
        return true;
    }
    if async_fsr {
        // The generation on the compute queue of its own, behind the Direct
        // list that copied and prepared what it reads: it runs while the
        // title's next frame renders on the graphics queue, and this present
        // does not wait for it.
        let mut why = None;
        let generated = p.run_async_compute(host, p.sent, Generator::Fsr.card_name(), |list, _| {
            let Some(feature) = feature.as_deref() else { return false };
            let Of::Fsr(context) = &feature.of else { return false };
            let [right, up, forward, position] = view.axes();
            let frame = crate::fsrfg::Frame {
                swap_chain,
                depth: &inputs.copies.depth,
                vectors: &inputs.copies.vectors,
                picture: &pictures.kept,
                output: &pictures.generated[0],
                size,
                format,
                render: inputs.render,
                jitter: inputs.jitter,
                vectors_scale: inputs.vectors_scale,
                planes: inputs.planes,
                fov: inputs.fov,
                frame_ms,
                reset,
                position,
                up,
                right,
                forward,
                hudless: hudless.as_ref(),
                allow_async: true,
            };
            match context.generate(list, &frame) {
                Ok(()) => true,
                Err(e) => {
                    why = Some(e);
                    false
                }
            }
        });
        if !generated {
            // (The compute list refused the generation, or did not run: the
            // Direct path from here, and this frame's picture shown as the
            // title's own.)
            ASYNC_FG_FAILED.store(true, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    why = why.as_deref().unwrap_or("the compute list did not run"),
                    "frame generation: FSR's generation on the async compute queue failed; the Direct queue is \
                     used from here (said once; counted)"
                );
            }
            failed.fetch_add(1, Relaxed);
            p.failures += 1;
            p.anew = true;
            p.earlier = None;
            p.anchor = None;
            p.restore_prepared(host, &pictures, hudless.as_ref(), prepared);
            p.show(host, Shown::Kept, slot);
            return true;
        }
        let value = p.async_sent;
        // What the pass read and wrote, until its fence passes; and the
        // colour without the interface held out of `crate::hudless`'s ring
        // until the Direct restore has run (`show`).
        p.async_retiring.push((
            value,
            Box::new((pictures.clone(), inputs.copies.clone(), feature.clone(), hudless.clone())),
        ));
        let in_flight = hudless.as_ref().map(|t| (t.clone(), crate::hudless::mark_in_flight(t)));
        p.async_pending.push(AsyncPending {
            fence_value: value,
            pictures: pictures.clone(),
            slot,
            hudless: in_flight,
        });
        p.failures = 0;
        p.anew = false;
        p.earlier = Some(view);
        RESETS.fetch_add(u64::from(reset), Relaxed);
        GENERATED[generator.index()].fetch_add(u64::from(each), Relaxed);
        // The generated picture is due the moment the compute list has run;
        // the title's own picture a step after the present (moved by the wait
        // where the generation took longer) -- or, in the double-buffered
        // even-cadence mode, a step after the generated picture is shown
        // (`pacer`).
        let step = p.interval / (each + 1);
        let generation = p.next_generation();
        p.push_waiting(WaitingPicture { at: now, shown: Shown::Generated(0), slot, generation });
        p.push_waiting(WaitingPicture { at: now + step, shown: Shown::Kept, slot, generation });
        if pace_from_made()
            && let Some(fence) = p.async_fence.clone()
        {
            if even_cadence_mode && let Some(old) = p.anchor.take() {
                // (The previous frame's generation did not finish before this
                // present: let its pictures be shown now, its own kept a step
                // after. `show` still waits on its fence on the card.)
                let released = Instant::now();
                for w in p.waiting.iter_mut().filter(|w| w.generation == old.generation) {
                    w.at = match w.shown {
                        Shown::Generated(0) => released,
                        Shown::Kept => released + step,
                        _ => w.at,
                    };
                }
            }
            p.anchor = Some(Anchor { fence, value, since: now, shift_generated: false, generation });
        }
        drop(presenting);
        WAITING.notify_one();
        // (The pacer may be waiting on the fence's event, not on `WAITING`.)
        if let Some(events) = AnchorWake::get() {
            events.wake();
        }
        return true;
    }
    p.failures = 0;
    p.anew = false;
    p.earlier = Some(view);
    RESETS.fetch_add(u64::from(reset), Relaxed);
    GENERATED[generator.index()].fetch_add(u64::from(each), Relaxed);
    // The first generated frame now; the others and the title's own at
    // even steps of its frame time.
    p.show(host, Shown::Generated(0), slot);
    let step = p.interval / (each + 1);
    let generation = p.next_generation();
    // The steps start when the card has made that picture (`pacer`).
    p.anchor = pace_from_made().then_some(Anchor {
        fence: p.fence.clone(),
        value: p.sent,
        since: now,
        shift_generated: true,
        generation,
    });
    for k in 1..each {
        p.push_waiting(WaitingPicture {
            at: now + step * k,
            shown: Shown::Generated(k as usize),
            slot,
            generation,
        });
    }
    p.push_waiting(WaitingPicture { at: now + step * each, shown: Shown::Kept, slot, generation });
    drop(presenting);
    WAITING.notify_one();
    // (The pacer may be waiting on the fence's event, not on `WAITING`.)
    if let Some(events) = AnchorWake::get() {
        events.wake();
    }
    true
}

/// The swap chain's buffers are about to be made again: nothing of ours
/// waits to be shown, and no list of ours that names a buffer still runs.
pub(crate) fn before_resize() {
    let mut presenting = held(&PRESENTING);
    let Some(p) = presenting.as_mut() else { return };
    DROPPED.fetch_add(p.waiting.len() as u64, Relaxed);
    p.waiting.clear();
    p.anchor = None;
    p.anew = true;
    p.earlier = None;
    // The pictures an async pass left in compute states, back to rest before
    // anything of ours is waited for.
    if let Some(host) = crate::host::host() {
        p.flush_async_restore(host);
    }
    p.wait();
}

/// Whether the steps between shown pictures start when the card has made
/// the first generated one (`LARP_FG_PACE_MADE`). Off unless it says `1`,
/// `on`, `true` or `yes` (case-insensitive, trimmed): the proven champion
/// default is VODKA's direct-interval pacer (Cycle 21.1).
fn pace_from_made() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_pace_from_made(std::env::var("LARP_FG_PACE_MADE").ok().as_deref());
        tracing::info!(on, "frame generation: pace from GPU anchor fence (LARP_FG_PACE_MADE)");
        on
    })
}

/// The anchor-fence pacing switch's value read: on only for `1`, `on`,
/// `true` or `yes` (case-insensitive, trimmed); unset, empty and anything
/// else keep the direct-interval pacer.
fn parse_pace_from_made(value: Option<&str>) -> bool {
    let Some(value) = value else { return false };
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "on" | "true" | "yes"
    )
}

#[cfg(test)]
#[test]
fn pace_from_made_is_off_unless_explicitly_enabled() {
    for off in [None, Some(""), Some("   "), Some("0"), Some("off"), Some("FALSE"), Some(" no "), Some("junk")] {
        assert!(!parse_pace_from_made(off), "{off:?} keeps direct-interval pacing");
    }
    for on in [Some("1"), Some("on"), Some(" ON "), Some("true"), Some("yes")] {
        assert!(parse_pace_from_made(on), "{on:?} re-enables anchor-fence pacing");
    }
}

/// `LARP_FG_EVENT_WAIT` (default on): the pacer waits for the anchor fence's
/// own event (or a wake from a present) instead of polling
/// `GetCompletedValue` every 500 µs; `0` (or `off`/`false`/`no`) polls as
/// before.
fn pace_event_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_FG_EVENT_WAIT").map_or(true, |v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "no"
            )
        });
        tracing::info!(on, "frame generation: the pacer waits on the anchor's fence (LARP_FG_EVENT_WAIT)");
        on
    })
}

/// The events the pacer waits on instead of polling: the anchor fence's
/// completion, and a wake when a present changes what waits. Both manual
/// reset; the fence one is reset before each arming and the wake one after
/// each wait.
struct AnchorWake {
    fence: windows::Win32::Foundation::HANDLE,
    wake: windows::Win32::Foundation::HANDLE,
}

// SAFETY: Win32 event objects are free-threaded: any thread may set, reset
// and wait on them, which is what the pacer and the present do.
unsafe impl Send for AnchorWake {}
// SAFETY: as above.
unsafe impl Sync for AnchorWake {}

impl AnchorWake {
    /// The events, made once; `None` where the host refused them (the pacer
    /// then polls, as before).
    fn get() -> Option<&'static AnchorWake> {
        static EVENTS: std::sync::OnceLock<Option<AnchorWake>> = std::sync::OnceLock::new();
        EVENTS
            .get_or_init(|| {
                use windows::Win32::System::Threading::CreateEventW;
                // SAFETY: plain creation of two events of our own.
                let (fence, wake) = unsafe {
                    (
                        CreateEventW(None, true, false, None),
                        CreateEventW(None, true, false, None),
                    )
                };
                match (fence, wake) {
                    (Ok(fence), Ok(wake)) => Some(AnchorWake { fence, wake }),
                    _ => {
                        tracing::warn!(
                            "frame generation: no events for the pacer's anchor; it polls the fence as before"
                        );
                        None
                    }
                }
            })
            .as_ref()
    }

    /// Waits up to `wait` for `fence` to reach `value`, or for a wake. Called
    /// with `PRESENTING` **let go**: the wait is the pacer's own, and nothing
    /// in `present()` may block on it.
    fn wait(&self, fence: &ID3D12Fence, value: u64, wait: Duration) {
        use windows::Win32::System::Threading::{ResetEvent, WaitForMultipleObjects};
        let wait = wait.as_millis().clamp(1, 100) as u32;
        // SAFETY: our events and a live fence. (A fence that refuses the
        // call leaves the wait to the loop's next pass.)
        unsafe {
            let _ = ResetEvent(self.fence);
            if fence.SetEventOnCompletion(value, self.fence).is_err() {
                return;
            }
            let events = [self.fence, self.wake];
            let _ = WaitForMultipleObjects(&events, false, wait);
            let _ = ResetEvent(self.wake);
        }
    }

    /// A present changed what waits: the pacer's wait ends here.
    fn wake(&self) {
        use windows::Win32::System::Threading::SetEvent;
        // SAFETY: a live event of ours.
        unsafe {
            let _ = SetEvent(self.wake);
        }
    }
}

/// Clamps a measured title frame step before smoothing into `Presenting::interval`.
fn clamp_step(step: Duration) -> Duration {
    step.clamp(Duration::from_millis(4), Duration::from_millis(160))
}

/// Maximum schedule-shift budget (and sync-path fence-wait budget) for
/// `pacer()`'s anchor.
///
/// `present()` queues `Shown::Kept` at `interval * each / (each + 1)` after the
/// title's present, and `pacer()` adds the anchor shift to every waiting entry.
/// Capping the shift at `interval / (each + 1)` minus a small margin keeps
/// `Kept` strictly ahead of the next title present at 2x, 3x, and 4x.
fn anchor_wait_cap(interval: Duration, each: u32) -> Duration {
    let slot = interval / (each.max(1) + 1);
    let margin = Duration::from_millis(1).min(slot / 4);
    slot.saturating_sub(margin)
}

/// The most `pacer()` waits for the async FSR fence before shifting the
/// waiting pictures: three quarters of the interval (`LARP_ASYNC_FG_WAIT_PCT`,
/// clamped `50..=88`, default `75`), under `interval - 4 ms` and never below
/// [`anchor_wait_cap`]. Waiting this long lets `DIRECT` queue enough of
/// `Frame N+1` ahead of `show(Generated(0))` to hide the fence; the `Kept`
/// deadline still shifts by at most [`anchor_wait_cap`], so it never slips
/// past its next present.
fn async_anchor_wait_cap(interval: Duration) -> Duration {
    static PCT: OnceLock<u32> = OnceLock::new();
    let pct = *PCT.get_or_init(|| {
        std::env::var("LARP_ASYNC_FG_WAIT_PCT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(75, |v| v.clamp(50, 88))
    });
    let target = interval * pct / 100;
    let floor = anchor_wait_cap(interval, 1);
    let ceiling = interval.saturating_sub(Duration::from_millis(4));
    target.max(floor).min(ceiling)
}

/// The thread that shows the pictures that wait, each at its time.
fn pacer() {
    crate::host::frame_thread();
    let Some(host) = crate::host::host() else { return };
    let mut presenting = held(&PRESENTING);
    loop {
        if let Some(p) = presenting.as_mut() {
            p.land();
        }
        // A due picture that is not the anchored generation's own first
        // generated one is shown before any wait: a previous frame's `Kept`
        // must never be held behind this frame's async fence (Cycle 21's
        // even-cadence pacer). The anchored `Generated(0)` still waits for
        // its fence, below.
        let mut shown_due = false;
        if let Some(p) = presenting.as_mut() {
            let now = Instant::now();
            let anchored = p.anchor.as_ref().map(|a| a.generation);
            if p.waiting.front().is_some_and(|w| due_before_anchor(w, now, anchored))
                && let Some((w, skipped)) = take_due(&mut p.waiting, now)
            {
                if skipped != 0 {
                    DROPPED.fetch_add(skipped, Relaxed);
                }
                let _zone = larp_tracy::zone!("frame generation: show a waiting picture");
                p.show(host, w.shown, w.slot);
                shown_due = true;
            }
        }
        if shown_due {
            continue;
        }
        // The first generated picture not yet made: once the card has made
        // it, the pictures that wait move by the time that took, so that
        // each follows the one before by a whole step. Waited for by the
        // fence's own event where the host has one (`LARP_FG_EVENT_WAIT`),
        // else polled every half millisecond.
        //
        // The wait budget and the deadline shift are separate. The async FSR
        // path waits up to `async_anchor_wait_cap` (three quarters of the
        // interval), so `DIRECT` queues enough of `Frame N+1` ahead of
        // `show(Generated(0))` to hide the fence; the `Kept` deadline still
        // shifts by at most `anchor_wait_cap` (`interval / (each + 1) -
        // margin`), so the title's own picture (`Kept`, queued at `interval *
        // each / (each + 1)`) always stays strictly ahead of its next present
        // across 2x, 3x, and 4x.
        let anchor = presenting.as_ref().and_then(|p| {
            let a = p.anchor.as_ref()?;
            // (`each` is the frames generated to one of the title's, not what
            // waits: at 2x the async path queues `Generated(0)` and `Kept`,
            // and `Kept`'s step is still half the interval.)
            let each = generated_each().max(1);
            let shift_cap = anchor_wait_cap(p.interval, each);
            let wait_cap = if a.shift_generated {
                shift_cap
            } else {
                async_anchor_wait_cap(p.interval)
            };
            let step = p.interval / (each + 1);
            Some((
                a.value,
                a.since,
                wait_cap,
                shift_cap,
                a.fence.clone(),
                a.shift_generated,
                a.generation,
                step,
                p.waiting.front().copied(),
            ))
        });
        if let Some((value, since, wait_cap, shift_cap, fence, shift_generated, generation, step, front)) = anchor {
            // SAFETY: our fence.
            let made = unsafe { fence.GetCompletedValue() } >= value;
            let took = since.elapsed();
            if made || took >= wait_cap {
                if let Some(p) = presenting.as_mut() {
                    p.anchor = None;
                    if !shift_generated && async_fg_pacer_mode() >= 2 {
                        // Cycle 21: the generated picture now, the title's own
                        // a full step after it (`made_at + step`), whatever the
                        // generation took. NOT `present + step + min(took,
                        // shift_cap)`: that 11/23 ms sawtooth is what this
                        // fixes.
                        let made_at = Instant::now();
                        let (generated_at, kept_at) = even_cadence(made_at, step);
                        for w in p.waiting.iter_mut().filter(|w| w.generation == generation) {
                            w.at = match w.shown {
                                Shown::Generated(0) => generated_at,
                                Shown::Kept => kept_at,
                                _ => w.at,
                            };
                        }
                        p.sort_waiting();
                    } else {
                        let shift = took.min(shift_cap);
                        shift_waiting(&mut p.waiting, shift, shift_generated);
                    }
                }
            } else {
                // Wait no longer than the next due picture that is not the
                // anchored generation's own `Generated(0)`: a previous
                // frame's `Kept` is shown on its time, not after this
                // frame's fence.
                let mut wait = wait_cap.saturating_sub(took).max(Duration::from_millis(1));
                if let Some(w) = front
                    && !(w.shown == Shown::Generated(0) && w.generation == generation)
                {
                    let until = w.at.saturating_duration_since(Instant::now()).max(Duration::from_millis(1));
                    wait = wait.min(until);
                }
                // The wait is the pacer's own, outside `PRESENTING`: nothing
                // in a present can block on it. It is NOT the main thread's
                // `[SPIKE]` FG Wait (only `present()`'s lock wait is), so it
                // is not recorded as one.
                if pace_event_wait()
                    && let Some(events) = AnchorWake::get()
                {
                    drop(presenting);
                    events.wait(&fence, value, wait);
                    presenting = held(&PRESENTING);
                } else {
                    presenting = WAITING.wait_timeout(presenting, wait).unwrap_or_else(|e| e.into_inner()).0;
                }
                continue;
            }
        }
        let due = presenting.as_ref().and_then(|p| p.waiting.front().map(|w| w.at));
        presenting = match due {
            None => WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner()),
            Some(at) => {
                let now = Instant::now();
                if at > now {
                    WAITING.wait_timeout(presenting, at - now).unwrap_or_else(|e| e.into_inner()).0
                } else {
                    if let Some(p) = presenting.as_mut()
                        && let Some((w, skipped)) = take_due(&mut p.waiting, now)
                    {
                        if skipped != 0 { DROPPED.fetch_add(skipped, Relaxed); }
                        let _zone = larp_tracy::zone!("frame generation: show a waiting picture");
                        p.show(host, w.shown, w.slot);
                    }
                    presenting
                }
            }
        };
    }
}

/// The report's line (diagnostics builds): what was counted since the last;
/// none for a stretch it was off all through.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let seconds = held(&LAST).replace(Instant::now()).map_or(0.0, |last| last.elapsed().as_secs_f64());
    if generated_each() == 0 && TITLE_FRAMES.load(Relaxed) == 0 {
        return;
    }
    let take = |v: &AtomicU64| v.swap(0, Relaxed) as f64;
    let per_second = |v: f64| if seconds > 0.0 { v / seconds } else { 0.0 };
    let [dlss, fsr, mvfg, ditto] = Generator::ALL.map(|g| g.index());
    for (name, index) in [("MVFG", mvfg), ("DittoSR", ditto)] {
        tracing::debug!(
            "  frame generation by {name}: per second {:.1} frames generated; per frame of the title {:.2} failed; \
             since the start {} contexts made",
            per_second(take(&GENERATED[index])),
            take(&FAILED[index]) / frames,
            FEATURES[index].load(Relaxed),
        );
    }
    let (presented, title) = (take(&PRESENTED), take(&TITLE_FRAMES));
    tracing::debug!(
        "  frame generation {}: per second {:.1} frames generated by DLSS and {:.1} by FSR, {:.1} presented by \
         it, {:.1} of the title's frames; per frame of the title {:.2} input copies, {:.2} presented as they are \
         for no submitted dispatch, {:.2} for no camera, {:.2} read back at once, {:.2} failed with DLSS and \
         {:.2} with FSR (generation, feature or list), {:.2} resets, {:.2} of its own pictures shown late (the \
         next frame was there), {:.2} generated pictures let go; {} inputs of lists never submitted; since the \
         start {} DLSS features and {} FSR contexts made, {} input copy pairs",
        match (running(), generated_each()) {
            (Some(generator), n) if n != 0 => format!("{} {}x", generator.name(), n + 1),
            _ => "off".to_owned(),
        },
        per_second(take(&GENERATED[dlss])),
        per_second(take(&GENERATED[fsr])),
        per_second(presented),
        per_second(title),
        take(&COPIED) / frames,
        take(&NO_INPUTS) / frames,
        take(&NO_CAMERA) / frames,
        take(&STEPPED_ASIDE) / frames,
        take(&FAILED[dlss]) / frames,
        take(&FAILED[fsr]) / frames,
        take(&RESETS) / frames,
        take(&LATE) / frames,
        take(&DROPPED) / frames,
        UNSUBMITTED.swap(0, Relaxed),
        FEATURES[dlss].load(Relaxed),
        FEATURES[fsr].load(Relaxed),
        COPIES_MADE.load(Relaxed),
    );
}


/// The frames asked to be generated to each of the title's (0 off, up to
/// five), for Streamline's frame generation (`crate::slfg`), which says
/// itself what the card gives.
pub(crate) fn asked_count() -> u32 {
    asked()
}

/// A frame's inputs for Streamline's frame generation: the copies of its
/// depth and motion vectors and what its constants are made of.
pub(crate) struct ForStreamline {
    pub depth: ID3D12Resource,
    pub vectors: ID3D12Resource,
    pub render: [u32; 2],
    pub vectors_size: [u32; 2],
    /// Whether the camera came from the title's viewport record (else a
    /// projection of the dispatch's planes and field of view, the camera's
    /// motion left to the motion vectors, as Darner does).
    pub camera: bool,
    view: View,
    earlier: View,
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    reset: bool,
    depth_inverted: bool,
    vectors_jittered: bool,
    /// Held until a later present (the copies the tags name).
    pub keep: Box<dyn std::any::Any + Send>,
}

/// The view of the last frame given to Streamline, and whether it was the
/// title's camera.
static SL_EARLIER: Mutex<Option<(View, bool)>> = Mutex::new(None);

impl View {
    /// No camera record: the camera at the origin looking down its negative
    /// third axis, with the dispatch's planes, field of view and the render
    /// size's aspect.
    fn projection_only(inputs: &Inputs) -> Option<View> {
        let (near, far) = (f64::from(inputs.planes[0].min(inputs.planes[1])), f64::from(inputs.planes[0].max(inputs.planes[1])));
        let fov = f64::from(inputs.fov);
        let aspect = f64::from(inputs.render[0].max(1)) / f64::from(inputs.render[1].max(1));
        if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1) {
            return None;
        }
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = if inputs.depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View {
            to_world: identity,
            from_world: identity,
            to_clip,
            from_clip,
            near: near as f32,
            far: far as f32,
            fov: fov as f32,
            aspect: aspect as f32,
        })
    }
}

/// The inputs of the frame last submitted, taken (each frame's once), for
/// Streamline's frame generation; `None` without one or without a usable
/// camera.
pub(crate) fn for_streamline() -> Option<ForStreamline> {
    let inputs = held(&SUBMITTED).take()?;
    let recorded = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs));
    let camera = recorded.is_some();
    let Some(view) = recorded.or_else(|| View::projection_only(&inputs)) else {
        NO_CAMERA.fetch_add(1, Relaxed);
        *held(&SL_EARLIER) = None;
        return None;
    };
    let mut earlier_slot = held(&SL_EARLIER);
    // A change between the title's camera and none starts anew.
    let earlier = earlier_slot.filter(|(_, was)| *was == camera).map(|(v, _)| v);
    *earlier_slot = Some((view, camera));
    drop(earlier_slot);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    Some(ForStreamline {
        depth: inputs.copies.depth.clone(),
        vectors: inputs.copies.vectors.clone(),
        render: inputs.render,
        vectors_size: inputs.vectors_size,
        camera,
        view,
        earlier: earlier.unwrap_or(view),
        jitter: inputs.jitter,
        vectors_scale: inputs.vectors_scale,
        reset: inputs.reset || earlier.is_none(),
        depth_inverted: inputs.depth_inverted,
        vectors_jittered: inputs.vectors_jittered,
        keep: Box::new(inputs.copies.clone()),
    })
}

impl ForStreamline {
    /// Streamline's common constants of the frame. As Darner gives them
    /// (which shows generated frames under Proton): the jitter in render
    /// pixels as the title's upscaler takes it, and the motion vector scale
    /// to normalised screen space (FidelityFX's scale over the vectors'
    /// size).
    pub(crate) fn constants(&self) -> crate::slfg::abi::Constants {
        use crate::slfg::abi;
        let [right, up, forward, at] = self.view.axes();
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        abi::Constants {
            base: abi::BaseStructure::new(abi::CONSTANTS, 2),
            camera_view_to_clip: single(&self.view.to_clip),
            clip_to_camera_view: single(&self.view.from_clip),
            clip_to_lens_clip: identity,
            clip_to_prev_clip: single(&self.view.clip_to_clip_of(&self.earlier)),
            prev_clip_to_clip: single(&self.earlier.clip_to_clip_of(&self.view)),
            jitter_offset: self.jitter,
            mvec_scale: normalized_motion_scale(self.vectors_scale, self.vectors_size),
            camera_pinhole_offset: [0.0, 0.0],
            camera_pos: at,
            camera_up: up,
            camera_right: right,
            camera_fwd: forward,
            camera_near: self.view.near,
            camera_far: self.view.far,
            camera_fov: self.view.fov,
            camera_aspect_ratio: self.view.aspect,
            motion_vectors_invalid_value: 0.0,
            depth_inverted: abi::boolean(self.depth_inverted),
            camera_motion_included: abi::TRUE,
            motion_vectors_3d: abi::FALSE,
            reset: abi::boolean(self.reset),
            orthographic_projection: abi::FALSE,
            motion_vectors_dilated: abi::FALSE,
            motion_vectors_jittered: abi::boolean(self.vectors_jittered),
            min_relative_linear_depth_object_separation: 40.0,
        }
    }
}

#[cfg(test)]
mod motion_scale_tests {
    use super::normalized_motion_scale;

    #[test]
    fn dlssg_normalizes_render_and_output_resolution_vectors() {
        assert_eq!(normalized_motion_scale([960.0, -544.0], [960, 544]), [1.0, -1.0]);
        assert_eq!(normalized_motion_scale([960.0, -540.0], [1920, 1080]), [0.5, -0.5]);
        assert_eq!(normalized_motion_scale([1.0, 1.0], [960, 544]), [1.0 / 960.0, 1.0 / 544.0]);
    }

    #[test]
    fn a_zero_scale_keeps_the_ngx_identity_pixel_scale() {
        assert_eq!(normalized_motion_scale([0.0, -544.0], [960, 544]), [1.0 / 960.0, -1.0]);
    }
}

#[cfg(test)]
mod pacing_tests {
    use super::{Duration, anchor_wait_cap, async_anchor_wait_cap, clamp_step};

    #[test]
    fn clamp_step_bounds_low_fps_and_spikes() {
        assert_eq!(clamp_step(Duration::from_millis(1)), Duration::from_millis(4));
        assert_eq!(clamp_step(Duration::from_micros(33_333)), Duration::from_micros(33_333));
        assert_eq!(clamp_step(Duration::from_micros(66_667)), Duration::from_micros(66_667));
        assert_eq!(clamp_step(Duration::from_millis(120)), Duration::from_millis(120));
        assert_eq!(clamp_step(Duration::from_millis(250)), Duration::from_millis(160));
    }

    #[test]
    fn anchor_wait_cap_keeps_kept_before_next_present() {
        // 15 FPS (~66.7 ms), 30 FPS (~33.3 ms), 60 FPS (~16.7 ms), and clamped 160 ms.
        for interval in [
            Duration::from_micros(16_667),
            Duration::from_micros(33_333),
            Duration::from_micros(66_667),
            Duration::from_millis(160),
        ] {
            for each in 1..=3 {
                let step = interval / (each + 1);
                let cap = anchor_wait_cap(interval, each);
                let kept_at = step * each + cap;
                assert!(
                    kept_at < interval,
                    "each={each} interval={interval:?}: kept_at={kept_at:?} must stay < interval"
                );
                assert!(cap > Duration::ZERO, "each={each} interval={interval:?}: cap must be positive");
            }
        }
        // Verify concrete 2x caps at 15 FPS and 30 FPS (slot - 1 ms margin).
        assert_eq!(anchor_wait_cap(Duration::from_millis(66), 1), Duration::from_millis(32));
        assert_eq!(anchor_wait_cap(Duration::from_millis(34), 1), Duration::from_millis(16));
        // At 4x (each=3), cap stays below 1/4 interval so 4x never overflows the next present.
        assert_eq!(anchor_wait_cap(Duration::from_millis(64), 3), Duration::from_millis(15));
    }

    #[test]
    fn async_anchor_wait_cap_reaches_three_quarters_under_the_interval() {
        // 32 ms frames: three quarters is 24 ms, under the `interval - 4 ms` ceiling.
        let interval = Duration::from_millis(32);
        assert_eq!(async_anchor_wait_cap(interval), Duration::from_millis(24));
        assert!(
            async_anchor_wait_cap(interval) < interval - Duration::from_millis(4),
            "the async wait cap must stay under interval - 4 ms"
        );
        // Floored at the sync cap and always under the interval at any frame step.
        for interval in [
            Duration::from_micros(16_667),
            Duration::from_micros(33_333),
            Duration::from_micros(66_667),
            Duration::from_millis(160),
        ] {
            let cap = async_anchor_wait_cap(interval);
            assert!(cap >= anchor_wait_cap(interval, 1), "{interval:?}: floored at anchor_wait_cap");
            assert!(cap < interval, "{interval:?}: under the interval");
        }
    }

    #[test]
    fn widened_async_wait_still_shifts_kept_before_the_next_present() {
        // `Kept` is queued at `interval * each / (each + 1)`; the async wait now
        // reaches the wider cap, but `shift = took.min(shift_cap)` keeps the
        // deadline shift bounded by `anchor_wait_cap`, so `Kept` stays strictly
        // ahead of the next present even when `took == wait_cap`.
        let interval = Duration::from_millis(32);
        let each = 1u32;
        let kept_at = interval / (each + 1) * each;
        let wait_cap = async_anchor_wait_cap(interval);
        let shift_cap = anchor_wait_cap(interval, each);
        let took = wait_cap;
        let shift = took.min(shift_cap);
        assert_eq!(shift, shift_cap, "the deadline shift is still capped at anchor_wait_cap");
        assert!(
            kept_at + shift < interval,
            "Kept at {kept_at:?} + shift {shift:?} must stay strictly before {interval:?}"
        );
    }
}

#[cfg(test)]
mod card_time_tests {
    use super::{CARD_KEPT, CARD_SHOWN, Generator, ran_in_order};

    /// The card's time is summed by a mark's name: two kinds of work under
    /// one name are one row, and a name changed changes the rows a report
    /// is read by.
    #[test]
    fn each_generator_and_each_list_of_ours_has_a_card_name_of_its_own() {
        let mut names: Vec<&str> = Generator::ALL.iter().map(|g| g.card_name()).collect();
        names.extend([CARD_KEPT, CARD_SHOWN]);
        let wanted = [
            "layer: DLSS frame generation",
            "layer: FSR frame generation",
            "layer: MVFG frame generation",
            "layer: DittoSR frame generation",
            "layer: frame generation's copies of the title's picture",
            "layer: frame generation's pictures into the window",
        ];
        assert_eq!(names, wanted);
    }

    /// The profiler's row takes zones in the order the card ran them.
    #[test]
    fn lists_that_have_run_land_in_the_order_they_ran() {
        // By place: run fifth, never run, run third, still to run, run fourth.
        let sent = [5, 0, 3, 7, 4];
        assert_eq!(ran_in_order(sent.into_iter(), 6), [2, 4, 0]);
        assert_eq!(ran_in_order(sent.into_iter(), 7), [2, 4, 0, 3]);
        assert_eq!(ran_in_order(sent.into_iter(), 2), [0usize; 0]);
    }
}

#[cfg(test)]
mod step_interval_tests {
    use super::{median_of, step_interval, STEPS};
    use std::time::Duration;

    fn run(steps: &mut [Duration; STEPS], count: &mut usize, pos: &mut usize, ms: u64) -> Duration {
        step_interval(steps, count, pos, Duration::from_millis(ms))
    }

    /// A steady 35 ms stream hit by one 150 ms frame keeps the interval at
    /// 35 ms. (The half-and-half mean it replaces went to 92.5 ms, and the
    /// next 35 ms frame arrived before the picture queued at that interval
    /// was due: 17 ms and 60 ms presents in turn.)
    #[test]
    fn one_long_frame_moves_no_interval() {
        let (mut steps, mut count, mut pos) = ([Duration::ZERO; STEPS], 0, 0);
        for _ in 0..5 {
            assert_eq!(run(&mut steps, &mut count, &mut pos, 35), Duration::from_millis(35));
        }
        let old = (Duration::from_millis(35) + Duration::from_millis(150)) / 2;
        assert_eq!(old, Duration::from_micros(92_500), "what the mean would have said");
        assert_eq!(run(&mut steps, &mut count, &mut pos, 150), Duration::from_millis(35));
        assert_eq!(run(&mut steps, &mut count, &mut pos, 35), Duration::from_millis(35));
        // Two long frames of five still leave the median at 35.
        assert_eq!(run(&mut steps, &mut count, &mut pos, 150), Duration::from_millis(35));
        assert_eq!(run(&mut steps, &mut count, &mut pos, 35), Duration::from_millis(35));
    }

    /// A real change of the scene's load (35 ms to 25 ms) is followed: three
    /// frames of the new step are the median's middle, and the interval is
    /// 25 ms from there, without ever jumping past the new step's own.
    #[test]
    fn a_change_of_load_is_followed_in_three_frames() {
        let (mut steps, mut count, mut pos) = ([Duration::ZERO; STEPS], 0, 0);
        for _ in 0..5 {
            run(&mut steps, &mut count, &mut pos, 35);
        }
        assert_eq!(run(&mut steps, &mut count, &mut pos, 25), Duration::from_millis(35));
        assert_eq!(run(&mut steps, &mut count, &mut pos, 25), Duration::from_millis(35));
        assert_eq!(run(&mut steps, &mut count, &mut pos, 25), Duration::from_millis(25), "third frame");
        // And it stays there while the stream holds.
        assert_eq!(run(&mut steps, &mut count, &mut pos, 25), Duration::from_millis(25));
        assert_eq!(run(&mut steps, &mut count, &mut pos, 25), Duration::from_millis(25));
    }

    /// Fewer samples than the ring holds are their own median; an even count
    /// is the mean of its two middle ones.
    #[test]
    fn a_short_history_is_its_own_median() {
        assert_eq!(median_of(&[]), None);
        assert_eq!(median_of(&[Duration::from_millis(30)]), Some(Duration::from_millis(30)));
        assert_eq!(
            median_of(&[Duration::from_millis(40), Duration::from_millis(20), Duration::from_millis(30)]),
            Some(Duration::from_millis(30))
        );
        assert_eq!(
            median_of(&[Duration::from_millis(40), Duration::from_millis(20)]),
            Some(Duration::from_millis(30))
        );
        assert_eq!(median_of(&[Duration::from_millis(33); STEPS]), Some(Duration::from_millis(33)));
    }
}
#[cfg(test)]
mod pacer_event_tests {
    use super::{Duration, anchor_wait_cap, pace_event_wait};

    /// The switch is on unless it says otherwise: the pacer waits on the
    /// fence's event, not on a 500 µs poll.
    #[test]
    fn the_event_wait_is_on_unless_the_switch_says_no() {
        // (`pace_event_wait` reads the environment once per process, so the
        // test states the rule it applies rather than the cached answer.)
        let rule = |value: Option<&str>| {
            value.map_or(true, |v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "off" | "false" | "no"
                )
            })
        };
        for on in [None, Some(""), Some("1"), Some("on"), Some("yes"), Some(" true ")] {
            assert!(rule(on), "{on:?} leaves it on");
        }
        for off in ["0", "off", "false", "no", " OFF "] {
            assert!(!rule(Some(off)), "{off:?} turns it off");
        }
        // (And the cached answer is a bool, whatever this process read.)
        let _ = pace_event_wait();
    }

    /// The anchor's cap is a fraction of the interval, so a fence wait never
    /// runs past the title's own picture's turn.
    #[test]
    fn the_anchor_cap_stays_under_a_step() {
        for each in 1..=4u32 {
            let interval = Duration::from_micros(33_333);
            let cap = anchor_wait_cap(interval, each);
            assert!(cap > Duration::ZERO);
            assert!(cap < interval / (each + 1) + Duration::from_millis(1));
        }
    }
}
