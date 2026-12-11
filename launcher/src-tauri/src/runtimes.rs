//! SHA-256 pinned runtime provisioner.
//!
//! Every DLL is fetched from its publisher's own release (NuGet, GitHub
//! Releases, the FidelityFX signed binaries, NVIDIA's DLSS repository),
//! checked against a pinned SHA-256 and renamed into place atomically. When
//! the files already exist and look like PE images, no network call is made —
//! the launcher works fully offline.

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use reqwest::blocking::Client;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::hardware::HardwareInfo;
use crate::paths::AppPaths;

/// A single file of a package: where it comes from and what it must be.
#[derive(Debug, Clone, Copy)]
pub struct FilePin {
    /// Destination file name.
    pub name: &'static str,
    /// Member inside the download when it is an archive; empty for raw files.
    pub member: &'static str,
    /// Lowercase hex SHA-256 of the file itself.
    pub sha256: &'static str,
    pub size: u64,
}

#[derive(Debug, Clone, Copy)]
pub enum Source {
    /// A ZIP or NuGet package, with the archive's own SHA-256 when known.
    Zip {
        url: &'static str,
        archive_sha256: Option<&'static str>,
    },
    /// One URL per file: `base/name`.
    RawFiles { base: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequiredFor {
    Always,
    Nvidia,
    /// Recommended, never blocking: downloaded when possible, ignored offline.
    Optional,
}

#[derive(Debug, Clone, Copy)]
pub struct Package {
    pub id: &'static str,
    pub title: &'static str,
    pub detail: &'static str,
    /// Folder under `bin\` (`""` means `bin\` itself).
    pub folder: &'static str,
    pub source: Source,
    pub files: &'static [FilePin],
    pub required_for: RequiredFor,
}

const AGILITY_MEMBER: &str = "build/native/bin/x64/D3D12Core.dll";

pub const PACKAGES: &[Package] = &[
    Package {
        id: "agility",
        title: "Direct3D 12 Agility SDK 1.620.2",
        detail: "Microsoft's Direct3D 12 runtime; enables the tight-alignment VRAM win.",
        folder: "D3D12",
        source: Source::Zip {
            url: "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/1.620.2/microsoft.direct3d.d3d12.1.620.2.nupkg",
            archive_sha256: Some(
                "70489669c2bbeaf318b62d72b0ac3e753d521387bfc848c9763791c4e920bfcc",
            ),
        },
        files: &[FilePin {
            name: "D3D12Core.dll",
            member: AGILITY_MEMBER,
            sha256: "70a6d47d335b4a15180544c01a35b84474522a369dc582d85fe057313a3aeaa0",
            size: 4_874_024,
        }],
        required_for: RequiredFor::Always,
    },
    Package {
        id: "fsr",
        title: "AMD FidelityFX SDK 2.4.0 (FSR 3.1.6)",
        detail: "FSR upscaling and 2x frame generation for every Direct3D 12 GPU.",
        folder: "fsr",
        source: Source::RawFiles {
            base: "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/v2.4.0/Kits/FidelityFX/signedbin",
        },
        files: &[
            FilePin {
                name: "amd_fidelityfx_loader_dx12.dll",
                member: "",
                sha256: "e2191d3c0828be45eb8affd4e3ec0378f2293adc345b772a7170edcf3b021ecb",
                size: 39_184,
            },
            FilePin {
                name: "amd_fidelityfx_upscaler_dx12.dll",
                member: "",
                sha256: "aad4fccccb29084a655f9a4f9f613bd22c8c03fb4a0f8840148cc6543b4ccace",
                size: 57_664_272,
            },
            FilePin {
                name: "amd_fidelityfx_framegeneration_dx12.dll",
                member: "",
                sha256: "e6843252f58b0341a0d80f6a20bc0d840643ee95bc48c22cac08745344577bb6",
                size: 29_679_376,
            },
        ],
        required_for: RequiredFor::Always,
    },
    Package {
        id: "dlss",
        title: "NVIDIA DLSS 310.9.16",
        detail: "DLSS super resolution for GeForce RTX cards.",
        folder: "dlss",
        source: Source::RawFiles {
            base: "https://raw.githubusercontent.com/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689/lib/Windows_x86_64/rel",
        },
        files: &[FilePin {
            name: "nvngx_dlss.dll",
            member: "",
            sha256: "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e",
            size: 58_956_912,
        }],
        required_for: RequiredFor::Nvidia,
    },
    Package {
        id: "sdl",
        title: "SDL3 3.4.20",
        detail: "DualSense / DualShock 4 adaptive triggers and rumble; XInput needs nothing.",
        folder: "",
        source: Source::Zip {
            url: "https://github.com/libsdl-org/SDL/releases/download/release-3.4.20/SDL3-3.4.20-win32-x64.zip",
            archive_sha256: Some(
                "368bed8b24e44ad9ea372990814f2343fcfb9e468abb7f8f4a3bc146c7304752",
            ),
        },
        files: &[FilePin {
            name: "SDL3.dll",
            member: "SDL3.dll",
            sha256: "66844f10251cc1c10619ed5d8e4e3224f564900ee6d69ba87d63de782addae40",
            size: 2_848_768,
        }],
        required_for: RequiredFor::Optional,
    },
];

const MIN_DLL_BYTES: u64 = 1024;
const MAX_DOWNLOAD: u64 = 256 * 1024 * 1024;
const MAX_MEMBER: u64 = 192 * 1024 * 1024;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PackageStatus {
    pub id: String,
    pub title: String,
    pub detail: String,
    pub required: bool,
    pub ready: bool,
    pub missing: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShaderReplaceStatus {
    pub present: bool,
    pub dxil_count: usize,
    pub warning: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeStatus {
    pub packages: Vec<PackageStatus>,
    pub shader_replace: ShaderReplaceStatus,
    pub larp_present: bool,
    /// Every required package for this GPU is on disk.
    pub ready: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgress {
    pub package_id: String,
    pub title: String,
    pub file: String,
    pub done: u64,
    pub total: u64,
    pub percent: u8,
}

#[derive(Debug)]
pub enum RuntimeError {
    Http(String),
    Io(String),
    Hash {
        file: String,
        expected: String,
        actual: String,
    },
    Size {
        file: String,
        expected: u64,
        actual: u64,
    },
    Archive(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http(error) => write!(f, "Download failed: {error}"),
            Self::Io(error) => write!(f, "{error}"),
            Self::Hash {
                file,
                expected,
                actual,
            } => write!(
                f,
                "{file} failed verification (expected SHA-256 {expected}, got {actual}); the download was rejected."
            ),
            Self::Size {
                file,
                expected,
                actual,
            } => write!(
                f,
                "{file} has the wrong size (expected {expected} bytes, got {actual}); the download was rejected."
            ),
            Self::Archive(error) => write!(f, "Unpacking failed: {error}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

fn io_error(context: &str, error: io::Error) -> RuntimeError {
    RuntimeError::Io(format!("{context}: {error}"))
}

fn required(package: &Package, hardware: &HardwareInfo) -> bool {
    match package.required_for {
        RequiredFor::Always => true,
        RequiredFor::Nvidia => hardware.vendor.is_nvidia(),
        RequiredFor::Optional => false,
    }
}

fn destination(paths: &AppPaths, package: &Package, file: &FilePin) -> PathBuf {
    let mut dir = paths.bin_dir.clone();
    if !package.folder.is_empty() {
        dir = dir.join(package.folder);
    }
    dir.join(file.name)
}

/// An existing file counts when it is a plausible PE image, whatever version
/// the user installed. Re-downloading 87 MB every launch would be worse.
pub fn is_usable_dll(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() || meta.len() < MIN_DLL_BYTES {
        return false;
    }
    let mut magic = [0u8; 2];
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    if file.read_exact(&mut magic).is_err() {
        return false;
    }
    &magic == b"MZ"
}

pub fn status(paths: &AppPaths, hardware: &HardwareInfo) -> RuntimeStatus {
    let mut packages = Vec::new();
    let mut ready = true;
    for package in PACKAGES {
        let is_required = required(package, hardware);
        let mut missing = Vec::new();
        for file in package.files {
            if !is_usable_dll(&destination(paths, package, file)) {
                missing.push(file.name.to_owned());
            }
        }
        let package_ready = missing.is_empty();
        if is_required && !package_ready {
            ready = false;
        }
        packages.push(PackageStatus {
            id: package.id.to_owned(),
            title: package.title.to_owned(),
            detail: package.detail.to_owned(),
            required: is_required,
            ready: package_ready,
            missing,
        });
    }
    let shader_replace = shader_replace_status(paths);
    let larp_present = paths.larp_exe().is_file();
    if !larp_present {
        ready = false;
    }
    RuntimeStatus {
        packages,
        shader_replace,
        larp_present,
        ready,
    }
}

pub fn shader_replace_status(paths: &AppPaths) -> ShaderReplaceStatus {
    let dir = paths.shader_replace_dir();
    if !dir.is_dir() {
        return ShaderReplaceStatus {
            present: false,
            dxil_count: 0,
            warning: Some(
                "bin\\shader-replace\\ is missing. Extract the whole launcher archive, not only SIIXSEEEVEN.exe."
                    .to_owned(),
            ),
        };
    }
    let mut dxil_count = 0usize;
    let mut visited = 0usize;
    let mut stack = vec![dir.clone()];
    while let Some(current) = stack.pop() {
        visited += 1;
        if visited > 5_000 {
            break;
        }
        let Ok(entries) = fs::read_dir(&current) else {
            continue;
        };
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("dxil"))
            {
                dxil_count += 1;
            }
        }
    }
    let warning = if dxil_count == 0 {
        Some(
            "bin\\shader-replace\\ has no .dxil files; the title will use the engine's built-in translation instead."
                .to_owned(),
        )
    } else {
        None
    };
    ShaderReplaceStatus {
        present: true,
        dxil_count,
        warning,
    }
}

/// Download and verify every missing required runtime. Returns the ids that
/// were provisioned (empty when everything was already there).
pub fn provision(
    paths: &AppPaths,
    hardware: &HardwareInfo,
    mut progress: impl FnMut(DownloadProgress),
) -> Result<Vec<String>, RuntimeError> {
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(1_800))
        .user_agent(concat!("SIIXSEEEVEN/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|error| RuntimeError::Http(error.to_string()))?;

    let mut provisioned = Vec::new();
    for package in PACKAGES {
        let is_required = required(package, hardware);
        // Optional packages (SDL3) are best-effort: never block a launch.
        if !is_required && package.required_for != RequiredFor::Optional {
            continue;
        }
        let missing: Vec<&FilePin> = package
            .files
            .iter()
            .filter(|file| !is_usable_dll(&destination(paths, package, file)))
            .collect();
        if missing.is_empty() {
            continue;
        }
        match provision_package(&client, paths, package, &missing, &mut progress) {
            Ok(()) => {
                if is_required {
                    provisioned.push(package.id.to_owned());
                }
            }
            Err(error) if is_required => return Err(error),
            Err(_) => {
                // A recommended package that cannot be fetched is not fatal.
            }
        }
    }
    Ok(provisioned)
}

fn provision_package(
    client: &Client,
    paths: &AppPaths,
    package: &Package,
    missing: &[&FilePin],
    progress: &mut impl FnMut(DownloadProgress),
) -> Result<(), RuntimeError> {
    match package.source {
        Source::RawFiles { base } => {
            for file in missing {
                let url = format!("{base}/{}", file.name);
                let dest = destination(paths, package, file);
                download_verified(
                    client,
                    &url,
                    &dest,
                    file.sha256,
                    file.size,
                    package,
                    progress,
                )?;
            }
        }
        Source::Zip {
            url,
            archive_sha256,
        } => {
            let archive = download_archive(client, url, archive_sha256.as_deref())?;
            let mut zip = zip::ZipArchive::new(
                File::open(&archive).map_err(|error| io_error("Opening the download", error))?,
            )
            .map_err(|error| RuntimeError::Archive(error.to_string()))?;
            for file in missing {
                let dest = destination(paths, package, file);
                extract_member(&mut zip, file, &dest, package, progress)?;
            }
        }
    }
    Ok(())
}

fn download_archive(
    client: &Client,
    url: &str,
    expected_sha256: Option<&str>,
) -> Result<tempfile::NamedTempFile, RuntimeError> {
    let temp = tempfile::Builder::new()
        .prefix("siixseeeven-dl-")
        .suffix(".zip")
        .tempfile()
        .map_err(|error| io_error("Creating a temporary file", error))?;
    let mut response = client
        .get(url)
        .send()
        .map_err(|error| RuntimeError::Http(format!("{url}: {error}")))?
        .error_for_status()
        .map_err(|error| RuntimeError::Http(format!("{url}: {error}")))?;
    let total = response.content_length().unwrap_or(0);
    let mut file = temp
        .as_file()
        .try_clone()
        .map_err(|error| io_error("Preparing the download", error))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    let mut done = 0u64;
    loop {
        let read = response
            .read(&mut buffer)
            .map_err(|error| RuntimeError::Http(format!("{url}: {error}")))?;
        if read == 0 {
            break;
        }
        done += read as u64;
        if done > MAX_DOWNLOAD || total > MAX_DOWNLOAD {
            return Err(RuntimeError::Http(format!(
                "{url}: the download is larger than the {MAX_DOWNLOAD} byte limit"
            )));
        }
        file.write_all(&buffer[..read])
            .map_err(|error| io_error("Writing the download", error))?;
        hasher.update(&buffer[..read]);
    }
    file.sync_all()
        .map_err(|error| io_error("Writing the download", error))?;
    if let Some(expected) = expected_sha256 {
        let actual = hex(&hasher.finalize());
        if actual != expected.to_ascii_lowercase() {
            return Err(RuntimeError::Hash {
                file: url.to_owned(),
                expected: expected.to_owned(),
                actual,
            });
        }
    }
    Ok(temp)
}

fn download_verified(
    client: &Client,
    url: &str,
    destination: &Path,
    expected_sha256: &str,
    expected_size: u64,
    package: &Package,
    progress: &mut impl FnMut(DownloadProgress),
) -> Result<(), RuntimeError> {
    let parent = destination.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|error| io_error("Creating the runtime folder", error))?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)
        .map_err(|error| io_error("Creating a temporary file", error))?;
    let mut response = client
        .get(url)
        .send()
        .map_err(|error| RuntimeError::Http(format!("{url}: {error}")))?
        .error_for_status()
        .map_err(|error| RuntimeError::Http(format!("{url}: {error}")))?;
    let total = response.content_length().unwrap_or(expected_size);
    if total > MAX_DOWNLOAD {
        return Err(RuntimeError::Http(format!(
            "{url}: the download is larger than the {MAX_DOWNLOAD} byte limit"
        )));
    }
    let mut hasher = Sha256::new();
    let mut done = 0u64;
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = response
            .read(&mut buffer)
            .map_err(|error| RuntimeError::Http(format!("{url}: {error}")))?;
        if read == 0 {
            break;
        }
        temp.write_all(&buffer[..read])
            .map_err(|error| io_error("Writing the download", error))?;
        hasher.update(&buffer[..read]);
        done += read as u64;
        if done > MAX_DOWNLOAD {
            return Err(RuntimeError::Http(format!(
                "{url}: the download is larger than the {MAX_DOWNLOAD} byte limit"
            )));
        }
        progress(DownloadProgress {
            package_id: package.id.to_owned(),
            title: package.title.to_owned(),
            file: destination
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_default(),
            done,
            total: total.max(done),
            percent: percent(done, total.max(done)),
        });
    }
    temp.as_file()
        .sync_all()
        .map_err(|error| io_error("Writing the download", error))?;
    let actual = hex(&hasher.finalize());
    if actual != expected_sha256.to_ascii_lowercase() {
        return Err(RuntimeError::Hash {
            file: destination.display().to_string(),
            expected: expected_sha256.to_owned(),
            actual,
        });
    }
    if done != expected_size {
        return Err(RuntimeError::Size {
            file: destination.display().to_string(),
            expected: expected_size,
            actual: done,
        });
    }
    if destination.exists() {
        fs::remove_file(destination)
            .map_err(|error| io_error("Replacing an old runtime", error))?;
    }
    temp.persist(destination)
        .map_err(|error| io_error("Installing the runtime", error.error))?;
    Ok(())
}

fn extract_member(
    zip: &mut zip::ZipArchive<File>,
    file: &FilePin,
    destination: &Path,
    package: &Package,
    progress: &mut impl FnMut(DownloadProgress),
) -> Result<(), RuntimeError> {
    let mut member = zip
        .by_name(file.member)
        .map_err(|error| RuntimeError::Archive(format!("{}: {error}", file.member)))?;
    if member.size() > MAX_MEMBER {
        return Err(RuntimeError::Archive(format!(
            "{} is larger than the {MAX_MEMBER} byte limit",
            file.member
        )));
    }
    let parent = destination.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|error| io_error("Creating the runtime folder", error))?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)
        .map_err(|error| io_error("Creating a temporary file", error))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    let mut done = 0u64;
    loop {
        let read = member
            .read(&mut buffer)
            .map_err(|error| RuntimeError::Archive(error.to_string()))?;
        if read == 0 {
            break;
        }
        temp.write_all(&buffer[..read])
            .map_err(|error| io_error("Writing the runtime", error))?;
        hasher.update(&buffer[..read]);
        done += read as u64;
        if done > MAX_MEMBER {
            return Err(RuntimeError::Archive(format!(
                "{} is larger than the {MAX_MEMBER} byte limit",
                file.member
            )));
        }
    }
    temp.as_file()
        .sync_all()
        .map_err(|error| io_error("Writing the runtime", error))?;
    let actual = hex(&hasher.finalize());
    if actual != file.sha256 {
        return Err(RuntimeError::Hash {
            file: file.name.to_owned(),
            expected: file.sha256.to_owned(),
            actual,
        });
    }
    if done != file.size {
        return Err(RuntimeError::Size {
            file: file.name.to_owned(),
            expected: file.size,
            actual: done,
        });
    }
    if destination.exists() {
        fs::remove_file(destination)
            .map_err(|error| io_error("Replacing an old runtime", error))?;
    }
    temp.persist(destination)
        .map_err(|error| io_error("Installing the runtime", error.error))?;
    progress(DownloadProgress {
        package_id: package.id.to_owned(),
        title: package.title.to_owned(),
        file: file.name.to_owned(),
        done,
        total: done,
        percent: 100,
    });
    Ok(())
}

fn percent(done: u64, total: u64) -> u8 {
    if total == 0 {
        return 0;
    }
    ((done.saturating_mul(100) / total).min(100)) as u8
}

#[cfg(test)]
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{HardwareInfo, VENDOR_AMD, VENDOR_NVIDIA};

    fn paths(root: &Path) -> AppPaths {
        AppPaths::resolve_with(root, true, None)
    }

    fn write_fake_dll(path: &Path) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut bytes = vec![0u8; 4096];
        bytes[0] = b'M';
        bytes[1] = b'Z';
        fs::write(path, bytes).unwrap();
    }

    fn nvidia() -> HardwareInfo {
        HardwareInfo::synthetic("RTX 3070", VENDOR_NVIDIA, 8192, 32, 16)
    }

    fn amd() -> HardwareInfo {
        HardwareInfo::synthetic("RX 6600", VENDOR_AMD, 8192, 32, 16)
    }

    #[test]
    fn sha256_matches_known_vectors() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn pins_are_well_formed_and_download_urls_are_https() {
        assert!(!PACKAGES.is_empty());
        for package in PACKAGES {
            assert!(!package.id.is_empty());
            assert!(!package.title.is_empty());
            assert!(!package.files.is_empty());
            match package.source {
                Source::Zip {
                    url,
                    archive_sha256,
                } => {
                    assert!(url.starts_with("https://"), "{url}");
                    if let Some(pin) = archive_sha256 {
                        assert_eq!(pin.len(), 64, "{pin}");
                        assert!(pin.chars().all(|c| c.is_ascii_hexdigit()));
                    }
                }
                Source::RawFiles { base } => assert!(base.starts_with("https://"), "{base}"),
            }
            for file in package.files {
                assert_eq!(file.sha256.len(), 64, "{}", file.name);
                assert!(file.sha256.chars().all(|c| c.is_ascii_hexdigit()));
                assert!(file.size > 0);
                if let Source::Zip { .. } = package.source {
                    assert!(!file.member.is_empty());
                }
            }
        }
    }

    #[test]
    fn dlss_is_required_only_on_nvidia() {
        let nvidia_pkg = PACKAGES.iter().find(|p| p.id == "dlss").unwrap();
        assert!(required(nvidia_pkg, &nvidia()));
        assert!(!required(nvidia_pkg, &amd()));
        let fsr = PACKAGES.iter().find(|p| p.id == "fsr").unwrap();
        assert!(required(fsr, &nvidia()));
        assert!(required(fsr, &amd()));
    }

    #[test]
    fn sdl3_is_recommended_not_required() {
        let dir = tempfile::tempdir().unwrap();
        let paths = paths(dir.path());
        for package in PACKAGES {
            if package.id == "sdl" {
                continue;
            }
            for file in package.files {
                write_fake_dll(&destination(&paths, package, file));
            }
        }
        write_fake_dll(&paths.larp_exe());
        fs::create_dir_all(paths.shader_replace_dir()).unwrap();
        fs::write(paths.shader_replace_dir().join("a.dxil"), b"x").unwrap();

        let report = status(&paths, &nvidia());
        let sdl = report.packages.iter().find(|p| p.id == "sdl").unwrap();
        assert!(!sdl.required);
        assert!(!sdl.ready);
        assert!(
            report.ready,
            "a missing recommended SDL3 must not block Play"
        );
    }

    #[test]
    fn a_complete_install_reports_ready_without_touching_the_network() {
        let dir = tempfile::tempdir().unwrap();
        let paths = paths(dir.path());
        for package in PACKAGES {
            for file in package.files {
                write_fake_dll(&destination(&paths, package, file));
            }
        }
        write_fake_dll(&paths.larp_exe());
        fs::create_dir_all(paths.shader_replace_dir()).unwrap();
        fs::write(paths.shader_replace_dir().join("a.dxil"), b"x").unwrap();
        fs::write(paths.shader_replace_dir().join("b.dxil"), b"x").unwrap();

        let report = status(&paths, &nvidia());
        assert!(report.ready, "{report:?}");
        assert!(report.larp_present);
        assert_eq!(report.shader_replace.dxil_count, 2);
        assert!(report.shader_replace.warning.is_none());

        let provisioned = provision(&paths, &nvidia(), |_| {}).unwrap();
        assert!(provisioned.is_empty(), "{provisioned:?}");
    }

    #[test]
    fn missing_files_are_reported_and_a_partial_download_is_not_ready() {
        let dir = tempfile::tempdir().unwrap();
        let paths = paths(dir.path());
        let report = status(&paths, &amd());
        assert!(!report.ready);
        assert!(!report.larp_present);
        let agility = report.packages.iter().find(|p| p.id == "agility").unwrap();
        assert_eq!(agility.missing, vec!["D3D12Core.dll"]);
        assert!(agility.required);
        let dlss = report.packages.iter().find(|p| p.id == "dlss").unwrap();
        assert!(!dlss.required);
        assert!(!report.shader_replace.present);
        assert!(report.shader_replace.warning.is_some());
    }

    #[test]
    fn a_text_file_is_not_accepted_as_a_runtime() {
        let dir = tempfile::tempdir().unwrap();
        let fake = dir.path().join("fake.dll");
        fs::write(&fake, vec![b'x'; 4096]).unwrap();
        assert!(!is_usable_dll(&fake));
        assert!(!is_usable_dll(&dir.path().join("missing.dll")));
        assert!(is_usable_dll(&dir.path().join("fake.dll")) == false);
    }

    #[test]
    fn shader_replace_counts_dxil_files_recursively() {
        let dir = tempfile::tempdir().unwrap();
        let paths = paths(dir.path());
        let nested = paths.shader_replace_dir().join("sub");
        fs::create_dir_all(&nested).unwrap();
        fs::write(nested.join("one.DXIL"), b"x").unwrap();
        fs::write(nested.join("notes.txt"), b"x").unwrap();
        let status = shader_replace_status(&paths);
        assert!(status.present);
        assert_eq!(status.dxil_count, 1);
    }

    #[test]
    fn percent_is_clamped() {
        assert_eq!(percent(0, 0), 0);
        assert_eq!(percent(50, 100), 50);
        assert_eq!(percent(150, 100), 100);
    }

    #[test]
    fn progress_messages_serialize_for_the_ui() {
        let message = DownloadProgress {
            package_id: "fsr".into(),
            title: "AMD FidelityFX".into(),
            file: "amd_fidelityfx_loader_dx12.dll".into(),
            done: 64,
            total: 128,
            percent: 50,
        };
        let json = serde_json::to_value(message).unwrap();
        assert_eq!(json["percent"], 50);
        assert_eq!(json["packageId"], "fsr");
    }
}
