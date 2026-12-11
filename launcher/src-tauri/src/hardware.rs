//! Native Windows hardware probe.
//!
//! Everything comes from DXGI, `GlobalMemoryStatusEx`, `EnumDisplaySettingsW`
//! and the registry: no PowerShell, no WMI, no UI. The whole probe is a few
//! milliseconds and never blocks on a service.

use serde::{Deserialize, Serialize};

pub const VENDOR_NVIDIA: u32 = 0x10DE;
pub const VENDOR_AMD: u32 = 0x1002;
pub const VENDOR_INTEL: u32 = 0x8086;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Other(u32),
}

impl GpuVendor {
    pub fn from_id(vendor_id: u32) -> Self {
        match vendor_id {
            VENDOR_NVIDIA => Self::Nvidia,
            VENDOR_AMD => Self::Amd,
            VENDOR_INTEL => Self::Intel,
            other => Self::Other(other),
        }
    }

    pub fn is_nvidia(self) -> bool {
        matches!(self, Self::Nvidia)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD",
            Self::Intel => "Intel",
            Self::Other(_) => "Other",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareInfo {
    pub gpu_name: String,
    pub vendor: GpuVendor,
    pub vram_mb: u64,
    pub shared_ram_mb: u64,
    pub driver_version: String,
    pub system_ram_gb: u64,
    pub cpu_threads: usize,
    pub display_width: u32,
    pub display_height: u32,
    pub refresh_hz: u32,
    pub hags_enabled: Option<bool>,
    pub vc_runtime_present: bool,
    pub webview2_ok: bool,
}

impl HardwareInfo {
    /// A synthetic machine for tests and for a machine without DXGI.
    #[cfg(test)]
    pub fn synthetic(
        gpu_name: &str,
        vendor_id: u32,
        vram_mb: u64,
        system_ram_gb: u64,
        cpu_threads: usize,
    ) -> Self {
        Self {
            gpu_name: gpu_name.to_owned(),
            vendor: GpuVendor::from_id(vendor_id),
            vram_mb,
            shared_ram_mb: system_ram_gb * 512,
            driver_version: "0.0.0.0".to_owned(),
            system_ram_gb,
            cpu_threads,
            display_width: 1920,
            display_height: 1080,
            refresh_hz: 60,
            hags_enabled: Some(true),
            vc_runtime_present: true,
            webview2_ok: true,
        }
    }

    /// `8 GB`-style label for the hardware pill.
    #[cfg(test)]
    pub fn vram_label(&self) -> String {
        if self.vram_mb == 0 {
            "unknown VRAM".to_owned()
        } else {
            format!("{} GB", self.vram_mb.div_ceil(1024))
        }
    }
}

/// Rounded total physical memory in GiB (16 GB machines report ~15.9 GiB).
pub fn ram_gb(total_bytes: u64) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    if total_bytes == 0 {
        return 0;
    }
    (total_bytes + GIB / 2) / GIB
}

/// Decode the packed `LARGE_INTEGER` `CheckInterfaceSupport` returns.
pub fn decode_driver_version(value: i64) -> String {
    let value = value as u64;
    let parts = [
        (value >> 48) & 0xFFFF,
        (value >> 32) & 0xFFFF,
        (value >> 16) & 0xFFFF,
        value & 0xFFFF,
    ];
    format!("{}.{}.{}.{}", parts[0], parts[1], parts[2], parts[3])
}

/// The primary high-performance adapter, then the system details.
pub fn detect() -> HardwareInfo {
    detect_windows()
}

#[cfg(windows)]
fn detect_windows() -> HardwareInfo {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
        IDXGIAdapter1, IDXGIFactory1, IDXGIFactory6,
    };
    use windows::core::Interface;

    let adapter = unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
            return fallback();
        };
        let mut chosen: Option<(
            windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_DESC1,
            IDXGIAdapter1,
        )> = None;
        if let Ok(factory6) = factory.cast::<IDXGIFactory6>() {
            let mut index = 0u32;
            while let Ok(candidate) = factory6.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                index,
                DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
            ) {
                if let Ok(desc) = candidate.GetDesc1() {
                    let hardware = desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0;
                    if hardware && desc.DedicatedVideoMemory > 0 {
                        chosen = Some((desc, candidate));
                        break;
                    }
                }
                index += 1;
            }
        }
        if chosen.is_none() {
            let mut index = 0u32;
            let mut first_hardware = None;
            while let Ok(candidate) = factory.EnumAdapters1(index) {
                if let Ok(desc) = candidate.GetDesc1() {
                    if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                        if desc.DedicatedVideoMemory > 0 {
                            chosen = Some((desc, candidate));
                            break;
                        }
                        if first_hardware.is_none() {
                            first_hardware = Some((desc, candidate));
                        }
                    }
                }
                index += 1;
            }
            if chosen.is_none() {
                chosen = first_hardware;
            }
        }
        chosen
    };

    let (gpu_name, vendor, vram_mb, shared_ram_mb, driver_version) = match adapter {
        Some((desc, adapter)) => {
            let name = String::from_utf16_lossy(&desc.Description)
                .trim_end_matches('\0')
                .trim()
                .to_owned();
            let driver = unsafe { driver_version_of(&adapter) };
            (
                if name.is_empty() {
                    "Direct3D 12 GPU".to_owned()
                } else {
                    name
                },
                GpuVendor::from_id(desc.VendorId),
                (desc.DedicatedVideoMemory as u64) / (1024 * 1024),
                (desc.SharedSystemMemory as u64) / (1024 * 1024),
                driver,
            )
        }
        None => (String::new(), GpuVendor::Other(0), 0, 0, String::new()),
    };

    let (display_width, display_height, refresh_hz) = display_mode();
    HardwareInfo {
        gpu_name,
        vendor,
        vram_mb,
        shared_ram_mb,
        driver_version,
        system_ram_gb: ram_gb(total_physical_ram()),
        cpu_threads: std::thread::available_parallelism().map_or(1, usize::from),
        display_width,
        display_height,
        refresh_hz,
        hags_enabled: hags_enabled(),
        vc_runtime_present: vc_runtime_present(),
        webview2_ok: webview2_present(),
    }
}

#[cfg(not(windows))]
fn detect_windows() -> HardwareInfo {
    fallback()
}

fn fallback() -> HardwareInfo {
    HardwareInfo {
        gpu_name: String::new(),
        vendor: GpuVendor::Other(0),
        vram_mb: 0,
        shared_ram_mb: 0,
        driver_version: String::new(),
        system_ram_gb: ram_gb(total_physical_ram()),
        cpu_threads: std::thread::available_parallelism().map_or(1, usize::from),
        display_width: 0,
        display_height: 0,
        refresh_hz: 0,
        hags_enabled: None,
        vc_runtime_present: false,
        webview2_ok: false,
    }
}

#[cfg(windows)]
unsafe fn driver_version_of(adapter: &windows::Win32::Graphics::Dxgi::IDXGIAdapter1) -> String {
    use windows::core::GUID;
    // IID_ID3D10Device: the documented interface for QueryInterface-style UMD
    // version reporting through DXGI.
    const IID_ID3D10_DEVICE: GUID = GUID::from_u128(0x9B7E4C0F_342C_4106_A19F_4F2704F689F0);
    let queried = unsafe { adapter.CheckInterfaceSupport(&IID_ID3D10_DEVICE) };
    match queried {
        Ok(value) => decode_driver_version(value),
        Err(_) => registry_string(
            "SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0000",
            "DriverVersion",
        )
        .unwrap_or_default(),
    }
}

#[cfg(windows)]
fn total_physical_ram() -> u64 {
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    if unsafe { GlobalMemoryStatusEx(&mut status) }.is_ok() {
        status.ullTotalPhys
    } else {
        0
    }
}

#[cfg(not(windows))]
fn total_physical_ram() -> u64 {
    0
}

#[cfg(windows)]
fn display_mode() -> (u32, u32, u32) {
    use windows::Win32::Graphics::Gdi::{DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW};
    use windows::core::PCWSTR;
    let mut mode = DEVMODEW {
        dmSize: std::mem::size_of::<DEVMODEW>() as u16,
        ..Default::default()
    };
    if unsafe { EnumDisplaySettingsW(PCWSTR::null(), ENUM_CURRENT_SETTINGS, &mut mode) }.as_bool() {
        (mode.dmPelsWidth, mode.dmPelsHeight, mode.dmDisplayFrequency)
    } else {
        (0, 0, 0)
    }
}

#[cfg(not(windows))]
fn display_mode() -> (u32, u32, u32) {
    (0, 0, 0)
}

#[cfg(windows)]
fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

#[cfg(windows)]
fn registry_dword(subkey: &str, value: &str) -> Option<u32> {
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RegGetValueW};
    use windows::core::PCWSTR;
    let subkey = wide(subkey);
    let value = wide(value);
    let mut data = 0u32;
    let mut size = std::mem::size_of::<u32>() as u32;
    let result = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(subkey.as_ptr()),
            PCWSTR(value.as_ptr()),
            RRF_RT_REG_DWORD,
            None,
            Some((&mut data as *mut u32).cast()),
            Some(&mut size),
        )
    };
    (result == ERROR_SUCCESS).then_some(data)
}

#[cfg(not(windows))]
fn registry_dword(_subkey: &str, _value: &str) -> Option<u32> {
    None
}

#[cfg(windows)]
fn registry_string(subkey: &str, value: &str) -> Option<String> {
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    use windows::core::PCWSTR;
    let subkey = wide(subkey);
    let value = wide(value);
    let mut buffer = vec![0u16; 64];
    let mut size = (buffer.len() * 2) as u32;
    let result = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(subkey.as_ptr()),
            PCWSTR(value.as_ptr()),
            RRF_RT_REG_SZ,
            None,
            Some(buffer.as_mut_ptr().cast()),
            Some(&mut size),
        )
    };
    if result != ERROR_SUCCESS {
        return None;
    }
    let len = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..len]))
}

#[cfg(not(windows))]
fn registry_string(_subkey: &str, _value: &str) -> Option<String> {
    None
}

/// `HwSchMode == 2` means hardware-accelerated GPU scheduling is on.
fn hags_enabled() -> Option<bool> {
    registry_dword(
        "SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers",
        "HwSchMode",
    )
    .map(|mode| mode == 2)
}

/// The VC++ 2015-2022 x64 runtime is present if both DLLs load.
#[cfg(windows)]
fn vc_runtime_present() -> bool {
    use windows::Win32::Foundation::FreeLibrary;
    use windows::Win32::System::LibraryLoader::LoadLibraryW;
    use windows::core::PCWSTR;
    let mut loaded = Vec::new();
    for dll in ["vcruntime140.dll", "msvcp140.dll"] {
        let name = wide(dll);
        let module = unsafe { LoadLibraryW(PCWSTR(name.as_ptr())) };
        match module {
            Ok(module) => loaded.push(module),
            Err(_) => {
                for module in loaded {
                    let _ = unsafe { FreeLibrary(module) };
                }
                return false;
            }
        }
    }
    for module in loaded {
        let _ = unsafe { FreeLibrary(module) };
    }
    true
}

#[cfg(not(windows))]
fn vc_runtime_present() -> bool {
    false
}

/// WebView2 is what Tauri renders with; the Evergreen runtime installs here.
fn webview2_present() -> bool {
    if std::env::var_os("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER").is_some() {
        return true;
    }
    let mut bases = Vec::new();
    if let Some(program_files) = std::env::var_os("ProgramFiles(x86)") {
        bases.push(std::path::PathBuf::from(program_files));
    }
    if let Some(program_files) = std::env::var_os("ProgramFiles") {
        bases.push(std::path::PathBuf::from(program_files));
    }
    bases.into_iter().any(|base| {
        base.join("Microsoft")
            .join("EdgeWebView")
            .join("Application")
            .is_dir()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vendors_map_to_their_pci_ids() {
        assert_eq!(GpuVendor::from_id(VENDOR_NVIDIA), GpuVendor::Nvidia);
        assert_eq!(GpuVendor::from_id(VENDOR_AMD), GpuVendor::Amd);
        assert_eq!(GpuVendor::from_id(VENDOR_INTEL), GpuVendor::Intel);
        assert_eq!(GpuVendor::from_id(0x1234), GpuVendor::Other(0x1234));
        assert!(GpuVendor::Nvidia.is_nvidia());
        assert!(!GpuVendor::Amd.is_nvidia());
        assert_eq!(GpuVendor::Other(0x1234).label(), "Other");
    }

    #[test]
    fn driver_versions_decode_like_dxdiag() {
        // 31.0.15.5222
        let packed = (31u64 << 48) | (15u64 << 16) | 5222;
        assert_eq!(decode_driver_version(packed as i64), "31.0.15.5222");
    }

    #[test]
    fn memory_rounds_to_the_nearest_gib() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(ram_gb(0), 0);
        assert_eq!(ram_gb(16 * GIB), 16);
        assert_eq!(ram_gb(17_025_000_000), 16);
        assert_eq!(ram_gb(32 * GIB), 32);
        assert_eq!(ram_gb(24 * GIB + GIB / 3), 24);
    }

    #[test]
    fn synthetic_hardware_feeds_the_ui_pill() {
        let hardware = HardwareInfo::synthetic("Test GPU", VENDOR_NVIDIA, 8192, 32, 16);
        assert_eq!(hardware.vendor, GpuVendor::Nvidia);
        assert_eq!(hardware.vram_label(), "8 GB");
        assert_eq!(hardware.cpu_threads, 16);
    }

    #[test]
    fn an_empty_gpu_reports_unknown_vram() {
        let mut hardware = HardwareInfo::synthetic("", 0, 0, 8, 4);
        hardware.vram_mb = 0;
        assert_eq!(hardware.vram_label(), "unknown VRAM");
    }

    #[test]
    fn the_probe_returns_a_well_formed_machine() {
        let hardware = detect();
        assert!(hardware.cpu_threads >= 1);
        assert!(hardware.gpu_name.len() < 256);
        if hardware.vram_mb > 0 {
            assert!(!hardware.gpu_name.is_empty());
        }
    }
}
