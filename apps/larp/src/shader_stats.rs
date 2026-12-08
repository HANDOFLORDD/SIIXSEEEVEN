//! `larp shader-stats`: what the dumped top programs carry, one markdown
//! table a shader — the figures Cycle 12's native-f16 / Top-8 replacement
//! decisions are made from.
//!
//! The input is a folder (or file) of the dumps `LARP_SHADER_SAVE_HASHES`
//! (`LARP_SHADER_SAVE`) writes: `<hash>.<stage>.cdxil` for the program as the
//! title gave it, and `<hash>.<stage>.dxil` for its translation when there is
//! one. The console side is decoded here (`larp_shader::gfx10`): wave size,
//! VGPRs, the SGPRs the disassembly names, and the counts of half-precision,
//! LDS, buffer-load and image instructions. The translated side is read from
//! its DXIL: its size, and the `dx.op` functions it names (the bitcode stores
//! each op's name once, so those are the ops a program uses, not their call
//! counts — the size stands in for how often they are called).
//!
//! Nothing here touches the translator, and nothing is written anywhere: it
//! reads the dumps and prints.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use larp_shader::gfx10;
use larp_shader::{Container, DxilProgram, FourCC, native_programs};

/// One shader's figures, console and translated.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Stats {
    /// The program's hash, from its file name.
    pub hash: String,
    /// The stage `HwStage` names it by (and the file name carries).
    pub stage: String,
    /// Every program of the container summed (a merged stage has one).
    pub programs: usize,
    /// Runs as 64 lanes per wave (else 32).
    pub wave64: bool,
    /// Console machine code bytes and instructions decoded.
    pub code_bytes: usize,
    pub instructions: usize,
    /// Instructions the decoder's table does not name.
    pub unnamed: usize,
    /// VGPRs the console program uses (its own metadata's bound).
    pub vgprs: u16,
    /// The SGPRs its disassembly names, less a lower bound: the highest
    /// index named plus one.
    pub sgprs_named: u16,
    /// `v_*_f16` instructions (any half-precision vector op).
    pub f16_ops: usize,
    /// The `v_pk_*` ones of those (two halves an instruction).
    pub f16_packed: usize,
    /// `ds_read*` and `ds_write*` (the LDS traffic).
    pub lds_reads: usize,
    pub lds_writes: usize,
    /// `buffer_load*` and `s_buffer_load*`.
    pub buffer_loads: usize,
    pub sbuffer_loads: usize,
    /// `image_sample*` and `image_load*`.
    pub image_samples: usize,
    pub image_loads: usize,
    /// The translated `.dxil`'s bytes, when the dump has it.
    pub dxil_size: Option<u64>,
    /// `dx.op` names its bitcode carries: used at least once each.
    pub dxil_raw_buffer_load: usize,
    pub dxil_wave_ops: usize,
    pub dxil_alloca: usize,
}

impl Stats {
    /// A one-row table's cells, in [`Stats::COLUMNS`]' order.
    fn cells(&self) -> Vec<String> {
        vec![
            self.hash.clone(),
            self.stage.clone(),
            if self.wave64 { "wave64".to_owned() } else { "wave32".to_owned() },
            self.vgprs.to_string(),
            self.sgprs_named.to_string(),
            format!("{} ({})", self.f16_ops, self.f16_packed),
            format!("{} / {}", self.lds_reads, self.lds_writes),
            format!("{} / {}", self.buffer_loads, self.sbuffer_loads),
            format!("{} / {}", self.image_samples, self.image_loads),
            self.dxil_size.map_or_else(|| "-".to_owned(), |b| b.to_string()),
            self.dxil_raw_buffer_load.to_string(),
            self.dxil_wave_ops.to_string(),
            self.dxil_alloca.to_string(),
        ]
    }

    /// The columns of [`Stats::cells`], as the summary table's header.
    const COLUMNS: [&'static str; 13] = [
        "hash",
        "stage",
        "console wave",
        "VGPRs",
        "SGPRs named",
        "f16 ops (packed)",
        "LDS read / write",
        "buffer_load / s_buffer_load",
        "image_sample / image_load",
        "DXIL bytes",
        "rawBufferLoad names",
        "wave op names",
        "alloca names",
    ];
}

/// Whether an instruction's name is a half-precision vector op.
fn is_f16(name: &str) -> bool {
    name.starts_with("v_") && name.contains("_f16")
}

/// Whether it is one of the packed (`v_pk`) half-precision ops.
fn is_f16_packed(name: &str) -> bool {
    name.starts_with("v_pk_") && name.contains("_f16")
}

/// The highest `s<N>` (or `s[N:M]`) register a disassembly line names, plus
/// one: the SGPRs its code shows. (`s_bpermute` and the names of instructions
/// are not registers: the digit or `[` right after the `s` is what makes one.)
fn sgprs_named(text: &str) -> u16 {
    let bytes = text.as_bytes();
    let mut highest: Option<u32> = None;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b's' || i + 1 >= bytes.len() {
            i += 1;
            continue;
        }
        let (start, last) = if bytes[i + 1] == b'[' {
            // `s[N]` or `s[N:M]`: the last index of the range.
            let Some(close) = text[i + 2..].find(']').map(|at| i + 2 + at) else {
                i += 1;
                continue;
            };
            let inner = &text[i + 2..close];
            let last = inner.split(':').next_back().unwrap_or(inner);
            (inner, last)
        } else if bytes[i + 1].is_ascii_digit() {
            let mut end = i + 1;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            (&text[i + 1..end], &text[i + 1..end])
        } else {
            i += 1;
            continue;
        };
        if start.is_empty() {
            i += 1;
            continue;
        }
        if let Ok(index) = last.parse::<u32>() {
            highest = Some(highest.map_or(index, |h| h.max(index)));
        }
        i += 1;
    }
    highest.map_or(0, |h| (h + 1).min(u32::from(u16::MAX)) as u16)
}

/// The figures of one program as it decodes, added into `stats`.
fn add_program(stats: &mut Stats, code: &[u8], wave64: bool, vgprs: u16) {
    stats.programs += 1;
    stats.wave64 |= wave64;
    stats.vgprs = stats.vgprs.max(vgprs);
    stats.code_bytes += code.len();
    let Ok(insts) = gfx10::decode(code) else { return };
    stats.instructions += insts.len();
    for inst in &insts {
        let Some(name) = inst.name() else {
            stats.unnamed += 1;
            continue;
        };
        if is_f16(name) {
            stats.f16_ops += 1;
            if is_f16_packed(name) {
                stats.f16_packed += 1;
            }
        }
        if name.starts_with("ds_read") {
            stats.lds_reads += 1;
        } else if name.starts_with("ds_write") {
            stats.lds_writes += 1;
        } else if name.starts_with("buffer_load") {
            stats.buffer_loads += 1;
        } else if name.starts_with("s_buffer_load") {
            stats.sbuffer_loads += 1;
        } else if name.starts_with("image_sample") {
            stats.image_samples += 1;
        } else if name.starts_with("image_load") {
            stats.image_loads += 1;
        }
        stats.sgprs_named = stats.sgprs_named.max(sgprs_named(&inst.text(wave64)));
    }
}

/// How many times `needle` is found in `haystack`.
fn names_in(haystack: &[u8], needle: &str) -> usize {
    memchr::memmem::find_iter(haystack, needle.as_bytes()).count()
}

/// The translated side's figures from the DXIL part of a `.dxil` container.
fn add_translated(stats: &mut Stats, bytes: &[u8]) {
    stats.dxil_size = Some(bytes.len() as u64);
    let Ok(container) = Container::parse(bytes) else { return };
    let Some(part) = container.part(FourCC::DXIL) else { return };
    let Ok(program) = DxilProgram::parse(part.data) else { return };
    stats.dxil_raw_buffer_load = names_in(program.bitcode, "dx.op.rawBufferLoad");
    stats.dxil_wave_ops = names_in(program.bitcode, "dx.op.wave");
    stats.dxil_alloca = names_in(program.bitcode, "alloca");
}

/// The console side's figures from a `.cdxil` container.
fn add_console(stats: &mut Stats, bytes: &[u8]) -> Result<()> {
    let container = Container::parse(bytes).context("not a shader container")?;
    let part = container
        .part(FourCC::DXIL)
        .context("no DXIL part (no console program)")?;
    let programs = native_programs(part.data).context("the console programs do not parse")?;
    for program in &programs {
        add_program(stats, &program.code, program.wave64, program.vgprs);
    }
    if stats.stage.is_empty() {
        if let Some(program) = programs.first() {
            stats.stage = format!("{:?}", program.stage).to_lowercase();
        }
    }
    Ok(())
}

/// `<hash>.<stage>.cdxil`'s hash and stage, from its file name.
fn split_stem(stem: &str) -> Option<(String, String)> {
    let (hash, stage) = stem.rsplit_once('.')?;
    (hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then(|| (hash.to_ascii_lowercase(), stage.to_owned()))
}

/// Every dump under `paths`: `.cdxil` files by hash, so a `.dxil` beside one
/// is its translation.
fn dumps(paths: &[PathBuf]) -> Result<BTreeMap<String, (Stats, Option<PathBuf>, Option<PathBuf>)>> {
    let mut found: BTreeMap<String, (Stats, Option<PathBuf>, Option<PathBuf>)> = BTreeMap::new();
    for path in paths {
        if path.is_file() {
            visit(path, &mut found)?;
        } else if path.is_dir() {
            for entry in walkdir::WalkDir::new(path).into_iter().filter_map(Result::ok) {
                if entry.file_type().is_file() {
                    visit(entry.path(), &mut found)?;
                }
            }
        } else {
            anyhow::bail!("{}: no such file or folder", path.display());
        }
    }
    Ok(found)
}

/// Takes one file into `found` if it is a dump.
fn visit(path: &Path, found: &mut BTreeMap<String, (Stats, Option<PathBuf>, Option<PathBuf>)>) -> Result<()> {
    let Some(extension) = path.extension().and_then(|e| e.to_str()) else { return Ok(()) };
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { return Ok(()) };
    match extension.to_ascii_lowercase().as_str() {
        "cdxil" => {
            let Some((hash, stage)) = split_stem(stem) else { return Ok(()) };
            let bytes = std::fs::read(path).with_context(|| format!("{}: reading it failed", path.display()))?;
            let entry = found.entry(hash.clone()).or_insert_with(|| {
                (
                    Stats { hash, stage: String::new(), ..Stats::default() },
                    None,
                    None,
                )
            });
            entry.0.stage = stage;
            add_console(&mut entry.0, &bytes).with_context(|| format!("{}", path.display()))?;
            entry.1 = Some(path.to_path_buf());
        }
        "dxil" => {
            let Some((hash, _stage)) = split_stem(stem) else { return Ok(()) };
            let bytes = std::fs::read(path).with_context(|| format!("{}: reading it failed", path.display()))?;
            let entry = found.entry(hash.clone()).or_insert_with(|| {
                (
                    Stats { hash, ..Stats::default() },
                    None,
                    None,
                )
            });
            add_translated(&mut entry.0, &bytes);
            entry.2 = Some(path.to_path_buf());
        }
        _ => {}
    }
    Ok(())
}

/// One markdown table a shader: its figures by name.
fn shader_table(stats: &Stats, cdxil: Option<&Path>, dxil: Option<&Path>) -> String {
    let mut out = String::new();
    out.push_str(&format!("### `{}` ({})", stats.hash, stats.stage));
    out.push_str("\n\n| figure | value |\n|---|---|\n");
    let mut row = |name: &str, value: String| out.push_str(&format!("| {name} | {value} |\n"));
    row("console program", stats.programs.to_string());
    row("console wave", if stats.wave64 { "wave64 (64 lanes)".to_owned() } else { "wave32 (32 lanes)".to_owned() });
    row("console code", format!("{} B, {} instructions ({} unnamed)", stats.code_bytes, stats.instructions, stats.unnamed));
    row("VGPRs", stats.vgprs.to_string());
    row("SGPRs named (highest + 1)", stats.sgprs_named.to_string());
    row("f16 ops", format!("{} (packed `v_pk`: {})", stats.f16_ops, stats.f16_packed));
    row("LDS reads / writes", format!("{} / {}", stats.lds_reads, stats.lds_writes));
    row("buffer_load / s_buffer_load", format!("{} / {}", stats.buffer_loads, stats.sbuffer_loads));
    row("image_sample / image_load", format!("{} / {}", stats.image_samples, stats.image_loads));
    row(
        "translated DXIL",
        stats.dxil_size.map_or_else(|| "(no `.dxil` dump)".to_owned(), |b| format!("{b} B")),
    );
    row("DXIL rawBufferLoad names", stats.dxil_raw_buffer_load.to_string());
    row("DXIL wave op names", stats.dxil_wave_ops.to_string());
    row("DXIL alloca names", stats.dxil_alloca.to_string());
    if let Some(path) = cdxil {
        row("console dump", format!("`{}`", path.display()));
    }
    if let Some(path) = dxil {
        row("translated dump", format!("`{}`", path.display()));
    }
    out
}

/// Runs the command over `paths`.
pub fn run(paths: Vec<PathBuf>) -> Result<()> {
    let found = dumps(&paths)?;
    if found.is_empty() {
        println!("No `.<hash>.<stage>.cdxil` dumps under {}.", paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "));
        println!("Dump them with LARP_SHADER_SAVE_HASHES=<the 16-hex hashes> and LARP_SHADER_SAVE=<folder>.");
        return Ok(());
    }
    for (_, (stats, cdxil, dxil)) in &found {
        println!("{}", shader_table(stats, cdxil.as_deref(), dxil.as_deref()));
        println!();
    }
    // The same figures as one table, for a report or a spreadsheet.
    println!("### all shaders\n");
    println!("| {} |", Stats::COLUMNS.join(" | "));
    println!("|{}", "---|".repeat(Stats::COLUMNS.len()));
    for (_, (stats, ..)) in &found {
        println!("| {} |", stats.cells().join(" | "));
    }
    println!();
    println!(
        "`names`: each `dx.op` is stored once in a bitcode's string table, so these count the ops a program uses \
         (`1` or more: used), not how often it calls them; `alloca` is an LLVM opcode and this emitter writes none, \
         so `0` is the expected reading. `SGPRs named` is the highest register the disassembly shows plus one. \
         `f16 ops` counts every `v_*_f16` (the `v_pk_*` ones among them use two halves an instruction)."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_precision_ops_are_classified_by_name() {
        assert!(is_f16("v_add_f16"));
        assert!(is_f16("v_pk_mul_f16"));
        assert!(is_f16("v_cvt_f16_f32"));
        assert!(is_f16_packed("v_pk_mul_f16"));
        assert!(!is_f16_packed("v_add_f16"));
        assert!(!is_f16("v_add_f32"));
        assert!(!is_f16("s_mov_b32"));
    }

    #[test]
    fn the_sgpr_scan_takes_the_highest_register_named() {
        assert_eq!(sgprs_named("s_mov_b32 s0, s1"), 2);
        assert_eq!(sgprs_named("s_load_dwordx4 s[8:11], s[12:13], 0x0"), 14);
        assert_eq!(sgprs_named("s_mov_b32 s33, s2"), 34);
        // Instruction names and other words hold no `s` register.
        assert_eq!(sgprs_named("s_buffer_load_dword s0, s[0:1], 0x4"), 2);
        assert_eq!(sgprs_named("image_sample v[0:3], v[4:7], s[8:11], s[12:15]"), 16);
        assert_eq!(sgprs_named("s_endpgm"), 0);
        assert_eq!(sgprs_named("v_add_f16 v0, v1, v2"), 0);
    }

    #[test]
    fn a_stem_splits_into_its_hash_and_stage() {
        assert_eq!(
            split_stem("19acd330dacc8f32.pixel"),
            Some(("19acd330dacc8f32".to_owned(), "pixel".to_owned()))
        );
        assert_eq!(split_stem("19ACD330DACC8F32.vertex"), Some(("19acd330dacc8f32".to_owned(), "vertex".to_owned())));
        assert_eq!(split_stem("19acd330dacc8f3.pixel"), None, "15 digits");
        assert_eq!(split_stem("zzzzzzzzzzzzzzzz.pixel"), None);
        assert_eq!(split_stem("no-stage"), None);
    }

    #[test]
    fn bitcode_names_are_counted_and_nothing_else_is() {
        let bitcode = b"...dx.op.rawBufferLoad.f32.i32...dx.op.rawBufferLoad.i32.i32...dx.op.waveReadLaneFirst.i32...";
        assert_eq!(names_in(bitcode, "dx.op.rawBufferLoad"), 2);
        assert_eq!(names_in(bitcode, "dx.op.wave"), 1);
        assert_eq!(names_in(bitcode, "alloca"), 0);
        assert_eq!(names_in(b"alloca alloca", "alloca"), 2);
    }
}
