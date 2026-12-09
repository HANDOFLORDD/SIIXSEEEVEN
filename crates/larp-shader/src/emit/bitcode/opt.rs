//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// A block that is the only way into its successor becomes one with it, so
/// what [`LOADS`] can fold within a block crosses what the console's
/// lowering left as a scaffold of single-way blocks. Bit-exact: no
/// instruction moves past another.
pub const MERGE: u32 = 128;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | MERGE;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Per-instruction budget multiplier for intra-block backward walks in
/// [`Module::elide_masked_selects`]. Ties total work within any basic block
/// linearly to `blk.body.len()` so pathological interleaved predicate chains
/// (`c0..c(N-1), c0..c(N-1)`) cannot cause `O(N^2)` work.
const ELIDE_SELECT_WALK_BUDGET_PER_INST: usize = 32;
/// Minimum per-block walk budget so small blocks with a handful of selects are
/// never throttled.
const ELIDE_SELECT_MIN_BLOCK_BUDGET: usize = 64;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct ElideSelectStats {
    changed: bool,
    walk_steps: usize,
    resolve_steps: usize,
    budget_exhausted_blocks: usize,
}

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            h.add(2);
            h.add(u64::from(*p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            for a in args {
                a.hash(&mut h);
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(insts: &[Inst], types: &[TypeDef], a_idx: u32, b_idx: u32) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => p1 == p2 && x1 == x2 && y1 == y2,
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => f1 == f2 && args1 == args2,
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// Unsigned range and known-zero bit summary for 32-bit integers (`opt_v2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IntInfo {
    /// Bit `k` is 1 when bit `k` of the runtime value is known to be 0.
    zeros: u32,
    /// Inclusive unsigned upper bound.
    max: u32,
}

impl IntInfo {
    const UNKNOWN: Self = Self {
        zeros: 0,
        max: u32::MAX,
    };

    fn exact(k: u32) -> Self {
        Self { zeros: !k, max: k }
    }

    fn join(a: Self, b: Self) -> Self {
        Self {
            zeros: a.zeros & b.zeros,
            max: a.max.max(b.max),
        }
    }

    fn normalized(self) -> Self {
        let max = self.max.min(!self.zeros);
        let mask_hi = u32::MAX.checked_shr(max.leading_zeros()).unwrap_or(0);
        let zeros = self.zeros | !mask_hi;
        Self { zeros, max }
    }
}

/// Memory/side-effect domain invalidated by an [`Effect::Writes`] instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteDomain {
    None,
    Lds,
    Res,
    Lanes,
    LdsAndRes,
    All,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`usize::MAX` if unreachable).
    idom: Vec<usize>,
    /// Reverse-postorder index per block (`usize::MAX` if unreachable).
    number: Vec<usize>,
}

/// [`Module::cone_facts`]: where every instruction is defined and read, how
/// deep each block's loops are, and the dominator tree's own numbering.
struct Cones {
    /// The block each instruction is defined in (`usize::MAX` if none).
    def_block: Vec<usize>,
    /// The definition's place in its block: `0` for a `phi`, `position + 1`
    /// for a body instruction.
    def_pos: Vec<usize>,
    /// The natural loops enclosing each block.
    loop_depth: Vec<u32>,
    /// Every read of every instruction, by block and place.
    uses: Vec<Vec<ConeUse>>,
    /// The values each reached block reads (a `phi`'s incoming values count
    /// as read in the block of the `phi`).
    block_use: Vec<HashSet<u32>>,
    /// The values each reached block defines.
    block_def: Vec<HashSet<u32>>,
    /// Reverse-postorder number of each block ([`Tree::number`]).
    number: Vec<usize>,
    /// Immediate dominator of each block ([`Tree::idom`]).
    idom: Vec<usize>,
}

/// One read of a value ([`Cones::uses`]).
#[derive(Clone, Copy)]
enum ConeUse {
    /// An operand of body instruction `user` at `pos` in `block`
    /// (`pos == usize::MAX`: the block's branch condition, which no plan
    /// moves).
    Body { block: usize, pos: usize, user: u32 },
    /// An incoming value of a `phi`: no plan moves one.
    Phi,
}

impl Cones {
    /// Whether block `anc` dominates block `node` (never for `usize::MAX`).
    fn dominates(&self, anc: usize, node: usize) -> bool {
        if anc == usize::MAX || node == usize::MAX {
            return false;
        }
        let mut node = node;
        while self.number[node] > self.number[anc] {
            let next = self.idom[node];
            if next == node {
                return false;
            }
            node = next;
        }
        anc == node
    }

    /// The lowest block that dominates both `x` and `y`.
    fn lca(&self, mut x: usize, mut y: usize) -> usize {
        while x != y {
            while self.number[x] > self.number[y] {
                x = self.idom[x];
            }
            while self.number[y] > self.number[x] {
                y = self.idom[y];
            }
        }
        x
    }

    /// Whether value `v` is defined on every path to `(b, pos)`.
    fn defined_before(&self, v: u32, b: usize, pos: usize) -> bool {
        let db = self.def_block[v as usize];
        if db == usize::MAX {
            return false;
        }
        if db == b {
            self.def_pos[v as usize] <= pos
        } else {
            self.dominates(db, b)
        }
    }
}

/// One accepted [`Module::sink_cones_for_pressure`] plan.
struct ConePlan {
    /// The block the clones go in (the stall's own block, or a block it
    /// dominates where every read of the cone waits).
    ins: usize,
    /// The stall the clones go right after, when `ins` is the stall's block
    /// (`None`: at the top of `ins`).
    stall: Option<u32>,
    /// The cone's instructions, operands before consumers.
    nodes: Vec<u32>,
    /// The cone's values whose reads all move to clones: they die with the
    /// originals.
    retired: Vec<u32>,
    /// The cone's inputs read from outside it that were not live at the
    /// stall already: their live ranges now reach the clones.
    added: Vec<u32>,
}

/// Where a sunk value's clone stands ([`Module::sink_cones_for_pressure`]).
struct SunkValue {
    /// The block the clone is in.
    ins: usize,
    /// The stall it stands right after, when `ins` is the stall's own block
    /// (`None`: at the top of `ins`).
    stall: Option<u32>,
    /// The clone itself.
    clone: V,
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// The multiply `id` performs by a 32-bit integer constant, and its other
/// operand: `(x, c)` for `Bin::Mul(x, c)` or `Bin::Mul(c, x)`. Exactly one
/// operand must be the constant, and the result must be 32-bit.
fn mul_by_const(m: &Module, id: u32) -> Option<(V, u32)> {
    let inst = &m.insts[id as usize];
    if m.int_bits(inst.ty) != Some(32) {
        return None;
    }
    let Op::Bin(Bin::Mul, a, b) = inst.op else {
        return None;
    };
    let value = |v: V| match v {
        V::Const(c) => match m.consts[c as usize].1 {
            Const::Int(bits) => Some(bits as u32),
            _ => None,
        },
        _ => None,
    };
    match (value(a), value(b)) {
        (Some(c), None) => Some((b, c)),
        (None, Some(c)) => Some((a, c)),
        _ => None,
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::BinFast(_, a, b, _) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | MERGE) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), a branch
            // that goes one way leaves blocks with one way in, and a block
            // that became the only way into its successor joins it. Under
            // `LARP_SHADER_OPT_V2`'s simplify, a few more rounds (8) are
            // worth it: each can expose another range fold.
            let rounds = if crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_SIMPLIFY) { 8 } else { 4 };
            // `LARP_OPT_STRENGTH_REDUCE_MUL`: once, before the rounds (it is
            // idempotent: after it no `Mul` by a constant remains).
            let mut reduced = self.strength_reduce_mul();
            for _ in 0..rounds {
                let mut changed = self.merge(passes) | reduced;
                reduced = false;
                if passes & REUSE != 0
                    && crate::emit::opt_v3_bit(crate::emit::OPT_V3_DEDUP_HEAP_HANDLES)
                {
                    changed |= self.dedup_heap_handles();
                }
                if passes & MERGE != 0 {
                    changed |= self.merge_blocks();
                }
                if passes & FOLD != 0 {
                    changed |= self.retype_float_phis();
                    changed |= self.elide_masked_selects();
                    changed |= self.split_i64_pair_eq();
                    changed |= self.bitcast_and_select_diet();
                    changed |= self.prune();
                }
                if !changed {
                    break;
                }
            }
            if passes & REUSE != 0
                && crate::emit::opt_v3_bit(crate::emit::OPT_V3_DEDUP_HEAP_HANDLES)
            {
                self.dedup_heap_handles();
            }
            if passes & LOADS != 0 && crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_VEC_LOADS) && self.vectorize_raw_loads() {
                self.merge(passes);
                if passes & FOLD != 0 {
                    self.prune();
                }
            }
            if passes & FOLD != 0 && self.fold_typed_raw_loads() {
                self.merge(passes);
            }
        }
        // `LARP_SHADER_OPT_V3_MASK`'s `0x200`: pure per-lane work read after
        // a long wait is cloned past it, and `DEAD` below reclaims what the
        // clones replaced.
        if passes & DEAD != 0 {
            self.sink_cones_for_pressure();
            self.drop_dead();
        }
    }

    /// Whether instruction `id` is a strictly pure, total, per-lane scalar op
    /// whose inactive-lane inputs can never trap, read/write memory, or leak
    /// across lanes/quads. Explicitly excludes quad derivatives (`83..=86`),
    /// wave/quad intrinsics, memory/texture/handle/barrier/atomic/discard ops,
    /// `Phi`, `Extract`, integer division/remainder, float-to-int casts, and
    /// non-constant or out-of-range shifts.
    fn is_pure_lane_scalar_op(&self, id: u32) -> bool {
        let inst = &self.insts[id as usize];
        let is_fp = matches!(self.types[inst.ty.0 as usize], TypeDef::Float | TypeDef::Double);
        match &inst.op {
            Op::Bin(op, _, b) => match op {
                Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor => true,
                Bin::UDiv | Bin::SDiv => is_fp,
                Bin::URem => false,
                Bin::Shl | Bin::LShr | Bin::AShr => self
                    .int_bits(inst.ty)
                    .is_some_and(|w| self.int_k(*b).is_some_and(|(_, k)| k < u64::from(w))),
            },
            Op::Cast(
                Cast::Bitcast
                | Cast::Trunc
                | Cast::ZExt
                | Cast::SExt
                | Cast::UiToFp
                | Cast::SiToFp,
                _,
            ) => true,
            Op::Cmp(..) | Op::Select(..) => true,
            Op::Call(f, args) => {
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return false;
                };
                match self.funcs[*f as usize].name.as_str() {
                    // Pure per-lane scalar unary float ops ONLY (FAbs=6 .. Round_z=29);
                    // strictly excludes DerivCoarse/Fine (83..=86). Enforce exact arity
                    // so every queued pure op visits at most 4 operands.
                    "dx.op.unary.f32" | "dx.op.unary.f16" => {
                        args.len() == 2 && (6..=29).contains(&code)
                    }
                    "dx.op.unaryBits.i32" => args.len() == 2 && (30..=34).contains(&code),
                    "dx.op.binary.f32" | "dx.op.binary.f16" | "dx.op.binary.i32" => {
                        args.len() == 3 && (35..=40).contains(&code)
                    }
                    "dx.op.tertiary.f32" | "dx.op.tertiary.f16" | "dx.op.tertiary.i32" => {
                        args.len() == 4 && (46..=53).contains(&code)
                    }
                    "dx.op.legacyF32ToF16" | "dx.op.legacyF16ToF32" => {
                        args.len() == 2 && matches!(code, 130 | 131)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether `id` reads a place whose answer arrives long after the issue:
    /// a texture sample, load or gather, a raw or typed buffer load, or the
    /// console ray query's own step. A value computed before one of these and
    /// read after it sits in a register across the whole wait
    /// ([`Self::sink_cones_for_pressure`] moves it past).
    fn is_long_latency_stall(&self, id: u32) -> bool {
        let Op::Call(f, _) = &self.insts[id as usize].op else {
            return false;
        };
        const STALLS: &[&str] = &[
            "dx.op.sample",
            "dx.op.textureLoad",
            "dx.op.textureGather",
            "dx.op.rawBufferLoad",
            "dx.op.bufferLoad",
            "dx.op.rayQuery_Proceed",
        ];
        let name = self.funcs[*f as usize].name.as_str();
        STALLS.iter().any(|s| name.starts_with(s))
    }

    /// The 32-bit scalar slots `ty` takes in a register: two for a 64-bit
    /// value, the fields' own for a structure (`ResRet`, the buffer and
    /// texture results), one for anything narrower, none for a handle, a
    /// pointer, an array or nothing at all.
    fn slot_weight(&self, ty: Ty) -> u32 {
        match &self.types[ty.0 as usize] {
            TypeDef::Int(64) | TypeDef::Double => 2,
            TypeDef::Int(_) | TypeDef::Float => 1,
            TypeDef::Struct(_, fields) => fields.iter().map(|&f| self.slot_weight(f)).sum(),
            _ => 0,
        }
    }

    /// Whether `id` may be cloned past a stall: [`Self::is_pure_lane_scalar_op`],
    /// plus the fast-math float arithmetic of [`Op::BinFast`] (never a memory,
    /// wave, quad, barrier or handle operation, and never a constant-buffer
    /// read: those stay where the driver's `ULDC` coalescing wants them).
    fn is_sinkable_pure_op(&self, id: u32) -> bool {
        if self.is_pure_lane_scalar_op(id) {
            return true;
        }
        match &self.insts[id as usize].op {
            Op::BinFast(op, _, _, _) => {
                let is_fp = matches!(
                    self.types[self.insts[id as usize].ty.0 as usize],
                    TypeDef::Float | TypeDef::Double
                );
                is_fp && matches!(op, Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv | Bin::UDiv)
            }
            _ => false,
        }
    }

    /// The natural loops enclosing each block: for every back edge `u -> h`
    /// (`h` dominates `u`), `h` and the blocks that reach `u` without passing
    /// `h` are one loop deeper.
    fn loop_depths(&self, facts: &Cones, tree: &Tree) -> Vec<u32> {
        let n = self.blocks.len();
        let mut depth = vec![0u32; n];
        let mut stamp = vec![0u32; n];
        let mut round = 0u32;
        for &u in &tree.order {
            for &h in successors(self.blocks[u].term).iter() {
                if h == usize::MAX || tree.number[h] == usize::MAX || !facts.dominates(h, u) {
                    continue;
                }
                round += 1;
                let mut stack = vec![u];
                stamp[u] = round;
                depth[u] += 1;
                while let Some(x) = stack.pop() {
                    for &p in &tree.preds[x] {
                        if p == h || stamp[p] == round {
                            continue;
                        }
                        stamp[p] = round;
                        depth[p] += 1;
                        stack.push(p);
                    }
                }
                stamp[h] = round;
                depth[h] += 1;
            }
        }
        depth
    }

    /// Where every instruction is defined and read, how deep each block's
    /// loops are, and the dominator tree's own numbering: what
    /// [`Self::sink_cones_for_pressure`] reads for every stall it visits.
    fn cone_facts(&self, tree: &Tree) -> Cones {
        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut def_pos = vec![usize::MAX; self.insts.len()];
        let mut uses = vec![Vec::new(); self.insts.len()];
        let mut block_use = vec![HashSet::new(); self.blocks.len()];
        let mut block_def = vec![HashSet::new(); self.blocks.len()];
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                def_block[p as usize] = b;
                def_pos[p as usize] = 0;
                block_def[b].insert(p);
                if let Op::Phi(incs) = &self.insts[p as usize].op {
                    for &(v, _) in incs {
                        if let V::Inst(u) = v {
                            uses[u as usize].push(ConeUse::Phi);
                            block_use[b].insert(u);
                        }
                    }
                }
            }
            for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                def_block[i as usize] = b;
                def_pos[i as usize] = pos + 1;
                let mut operands = Vec::new();
                for_each_operand(&self.insts[i as usize].op, |v| operands.push(v));
                for v in operands {
                    if let V::Inst(u) = v {
                        uses[u as usize].push(ConeUse::Body { block: b, pos, user: i });
                        if !block_def[b].contains(&u) {
                            block_use[b].insert(u);
                        }
                    }
                }
                block_def[b].insert(i);
            }
            // (A branch's condition is read where the block ends: no sinking
            // may move it, so its reads are never rewritten.)
            if let Some(Term::CondBr(V::Inst(u), ..)) = self.blocks[b].term {
                uses[u as usize].push(ConeUse::Body { block: b, pos: usize::MAX, user: u32::MAX });
                if !block_def[b].contains(&u) {
                    block_use[b].insert(u);
                }
            }
        }
        let mut facts = Cones {
            def_block,
            def_pos,
            loop_depth: Vec::new(),
            uses,
            block_use,
            block_def,
            number: tree.number.clone(),
            idom: tree.idom.clone(),
        };
        facts.loop_depth = self.loop_depths(&facts, tree);
        facts
    }

    /// [`crate::emit::OPT_V3_CONE_SINKING`] (`0x200`): clone a small cone of
    /// pure per-lane instructions past a long-latency stall
    /// ([`Self::is_long_latency_stall`]) when that strictly lowers the number
    /// of 32-bit scalar slots live at the stall, and leave the originals to
    /// [`DEAD`] once nothing reads them.
    ///
    /// The rewrite is 100% SSA-safe and bit-exact: every clone computes the
    /// same value from the same inputs (the pure ops cannot trap, read,
    /// write, or see another lane), and only the reads a clone dominates are
    /// pointed at it ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â every other read keeps the original definition, which
    /// stays in place until [`DEAD`] proves it unread. No instruction ever
    /// moves into a deeper loop ([`Self::loop_depths`]).
    fn sink_cones_for_pressure(&mut self) -> bool {
        const MAX_INSTS: usize = 65_536;
        const MAX_BLOCKS: usize = 4_096;
        const MAX_CONE: usize = 4;
        const MAX_PLANS: usize = 512;
        const MAX_PER_BLOCK: usize = 32;
        if !crate::emit::opt_v3_bit(crate::emit::OPT_V3_CONE_SINKING)
            || self.blocks.is_empty()
            || self.insts.len() > MAX_INSTS
            || self.blocks.len() > MAX_BLOCKS
        {
            return false;
        }
        let threshold = crate::emit::sink_pressure_threshold();
        let tree = self.dominator_tree();
        let facts = self.cone_facts(&tree);
        let live_out = self.cone_liveness(&facts, &tree);
        // One plan per value: two cones never sink the same instruction. A
        // value a plan reads from outside its cone is pinned: it keeps its
        // place, so every clone's inputs stay exactly the originals' (no
        // clone ever reads another plan's clone, and no accounting lies).
        let mut claimed: HashSet<u32> = HashSet::new();
        let mut pinned: HashSet<u32> = HashSet::new();
        let mut plans: Vec<ConePlan> = Vec::new();
        for &b in &tree.order {
            let mut live = live_out[b].clone();
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[b].term {
                live.insert(c);
            }
            let body = self.blocks[b].body.clone();
            let mut made = 0;
            for (pos, &id) in body.iter().enumerate().rev() {
                while made < MAX_PER_BLOCK && plans.len() < MAX_PLANS && self.is_long_latency_stall(id) {
                    let Some(plan) = self.cone_at(&facts, b, pos, id, &live, &claimed, &pinned, threshold, MAX_CONE)
                    else {
                        break;
                    };
                    for &n in &plan.nodes {
                        claimed.insert(n);
                    }
                    pinned.extend(plan.added.iter().copied());
                    // (the clones are read where the stall was crossed, and
                    // the cone's inputs are read after it)
                    for &n in &plan.retired {
                        live.remove(&n);
                    }
                    for &x in &plan.added {
                        live.insert(x);
                    }
                    made += 1;
                    plans.push(plan);
                }
                live.remove(&id);
                let mut operands = Vec::new();
                for_each_operand(&self.insts[id as usize].op, |v| operands.push(v));
                for v in operands {
                    if let V::Inst(u) = v {
                        live.insert(u);
                    }
                }
            }
        }
        if plans.is_empty() {
            return false;
        }
        // Where each sunk value may be read as its clone.
        let mut sinks: HashMap<u32, SunkValue> = HashMap::new();
        let first_new = self.insts.len() as u32;
        for plan in &plans {
            let mut made: HashMap<u32, V> = HashMap::new();
            for &n in &plan.nodes {
                let mut op = self.insts[n as usize].op.clone();
                map_operands(&mut op, |v| match v {
                    V::Inst(x) => made.get(&x).copied().unwrap_or(v),
                    _ => v,
                });
                let i = self.insts.len() as u32;
                let (ty, flags) = (self.insts[n as usize].ty, self.insts[n as usize].flags);
                self.insts.push(Inst { ty, op, flags });
                made.insert(n, V::Inst(i));
                sinks.insert(
                    n,
                    SunkValue {
                        ins: plan.ins,
                        stall: plan.stall,
                        clone: V::Inst(i),
                    },
                );
            }
            let clones: Vec<u32> = plan
                .nodes
                .iter()
                .map(|n| match made[n] {
                    V::Inst(i) => i,
                    _ => unreachable!(),
                })
                .collect();
            let body = &mut self.blocks[plan.ins].body;
            // (the insertion's own anchor is an instruction's id, so the
            // plans of a block never shift each other's place)
            let at = match plan.stall {
                Some(stall) => body.iter().position(|&x| x == stall).map_or(body.len(), |i| i + 1),
                None => 0,
            };
            body.splice(at..at, clones);
        }
        for &d in &tree.order {
            let body = self.blocks[d].body.clone();
            for &id in &body {
                if id >= first_new {
                    continue;
                }
                let op = &mut self.insts[id as usize].op;
                map_operands(op, |v| {
                    let V::Inst(x) = v else { return v };
                    let Some(sunk) = sinks.get(&x) else {
                        return v;
                    };
                    if !facts.dominates(sunk.ins, d) {
                        return v;
                    }
                    if sunk.ins == d
                        && let Some(stall) = sunk.stall
                        && facts.def_pos[id as usize] <= facts.def_pos[stall as usize]
                    {
                        // (read at or before the stall: the original answers)
                        return v;
                    }
                    sunk.clone
                });
            }
        }
        true
    }

    /// Block-level liveness over `facts`' reads and definitions: the values
    /// live out of every reached block, by backward iteration over the
    /// dominator tree's reverse postorder.
    fn cone_liveness(&self, facts: &Cones, tree: &Tree) -> Vec<HashSet<u32>> {
        let n = self.blocks.len();
        let mut live_in = vec![HashSet::new(); n];
        let mut live_out = vec![HashSet::new(); n];
        let mut changed = true;
        while changed {
            changed = false;
            for &b in tree.order.iter().rev() {
                let mut out = HashSet::new();
                for &s in successors(self.blocks[b].term).iter() {
                    out.extend(live_in[s].iter().copied());
                }
                let mut into = out.clone();
                for d in &facts.block_def[b] {
                    into.remove(d);
                }
                for u in &facts.block_use[b] {
                    into.insert(*u);
                }
                if into != live_in[b] || out != live_out[b] {
                    live_in[b] = into;
                    live_out[b] = out;
                    changed = true;
                }
            }
        }
        live_out
    }

    /// The cheapest strictly net-reducing cone at the stall `id` of block `b`
    /// at `pos`, if the pressure there is over `threshold`
    /// ([`crate::emit::sink_pressure_threshold`]).
    fn cone_at(
        &self,
        facts: &Cones,
        b: usize,
        pos: usize,
        stall: u32,
        live: &HashSet<u32>,
        claimed: &HashSet<u32>,
        pinned: &HashSet<u32>,
        threshold: u32,
        max_cone: usize,
    ) -> Option<ConePlan> {
        let pressure: u32 = live
            .iter()
            .filter(|&&v| v != stall)
            .map(|&v| self.slot_weight(self.insts[v as usize].ty))
            .sum();

        if pressure < threshold {
            return None;
        }
        let mut roots: Vec<u32> = live
            .iter()
            .copied()
            .filter(|&v| v != stall && !claimed.contains(&v))
            .collect();
        roots.sort_unstable();
        for r in roots {
            if let Some(plan) = self.cone_from(facts, b, pos, stall, r, live, claimed, pinned, max_cone) {
                return Some(plan);
            }
        }
        None
    }

    /// The cone rooted at `root` for the stall at `(b, pos)`: its pure
    /// operands' cones up to `max_cone` instructions, the one block its
    /// clones go in, and its strict net-slot accounting.
    fn cone_from(
        &self,
        facts: &Cones,
        b: usize,
        pos: usize,
        stall: u32,
        root: u32,
        live: &HashSet<u32>,
        claimed: &HashSet<u32>,
        pinned: &HashSet<u32>,
        max_cone: usize,
    ) -> Option<ConePlan> {
        if !self.is_sinkable_pure_op(root)
            || !facts.defined_before(root, b, pos)
            || pinned.contains(&root)
        {
            return None;
        }
        // (consumers first: `inside` is a topological order of the cone)
        let mut cone = vec![root];
        let mut inside: HashSet<u32> = HashSet::from([root]);
        let mut external: Vec<u32> = Vec::new();
        let mut k = 0;
        while k < cone.len() {
            let n = cone[k];
            k += 1;
            let mut operands = Vec::new();
            for_each_operand(&self.insts[n as usize].op, |v| operands.push(v));
            for v in operands {
                let V::Inst(u) = v else { continue };
                if inside.contains(&u) {
                    continue;
                }
                if cone.len() < max_cone
                    && !claimed.contains(&u)
                    && !pinned.contains(&u)
                    && self.is_sinkable_pure_op(u)
                    && facts.defined_before(u, b, pos)
                {
                    inside.insert(u);
                    cone.push(u);
                } else {
                    external.push(u);
                }
            }
        }
        if external.iter().any(|u| claimed.contains(u)) {
            // (an input another plan sinks: this cone's clone would read a
            // value its own plan may retire, and the accounting would lie)
            return None;
        }
        // Every read the cone's values have that no clone will answer: a
        // `phi`'s incoming value is read on the edge into it, and a branch's
        // condition is read where the block ends, so no plan moves either.
        let mut use_blocks: Vec<usize> = Vec::new();
        let mut in_b = false;
        for &n in &cone {
            for u in &facts.uses[n as usize] {
                match *u {
                    ConeUse::Phi => return None,
                    ConeUse::Body { block, pos: p, user } => {
                        if inside.contains(&user) {
                            continue;
                        }
                        if p == usize::MAX {
                            return None;
                        }
                        use_blocks.push(block);
                        if block == b && p > pos {
                            in_b = true;
                        }
                    }
                }
            }
        }
        let ins = if in_b {
            b
        } else {
            let mut it = use_blocks.iter().copied();
            let mut lca = it.next()?;
            for x in it {
                lca = facts.lca(lca, x);
            }
            lca
        };
        if !facts.dominates(b, ins) {
            return None;
        }
        // Never into a deeper loop than the definition's own.
        for &n in &cone {
            let db = facts.def_block[n as usize];
            if db == usize::MAX || facts.loop_depth[ins] > facts.loop_depth[db] {
                return None;
            }
        }
        // Sort the cone into strict SSA topological order (operands before
        // consumers, immune to diamond DAGs) by (def_block RPO, def_pos).
        let mut nodes = cone;
        nodes.sort_unstable_by_key(|&n| {
            let db = facts.def_block[n as usize];
            (facts.number[db], facts.def_pos[n as usize])
        });
        // A value retires when every read it has is either a clone's (its
        // consumer retires) or one the clone dominates and answers. Iterate
        // consumers before operands (reverse topological order).
        let mut retired: Vec<u32> = Vec::new();
        let mut retires: HashMap<u32, bool> = HashMap::new();
        for &n in nodes.iter().rev() {
            let ok = facts.uses[n as usize].iter().all(|u| match *u {
                ConeUse::Phi => false,
                ConeUse::Body { block, pos: p, user } => {
                    if inside.contains(&user) {
                        retires.get(&user).copied().unwrap_or(false)
                    } else {
                        p != usize::MAX
                            && facts.dominates(ins, block)
                            && !(ins == b && block == b && p <= pos)
                    }
                }
            });
            retires.insert(n, ok);
            if ok {
                retired.push(n);
            }
        }
        if retired.is_empty() {
            return None;
        }
        // Only retired nodes that were actually LIVE across the stall reduce
        // register pressure at the stall!
        let retired_slots: u32 = retired
            .iter()
            .filter(|n| live.contains(n))
            .map(|&n| self.slot_weight(self.insts[n as usize].ty))
            .sum();
        external.sort_unstable();
        external.dedup();
        let added_slots: u32 = external
            .iter()
            .filter(|x| !live.contains(x))
            .map(|&x| self.slot_weight(self.insts[x as usize].ty))
            .sum();
        if added_slots >= retired_slots {
            return None;
        }
        Some(ConePlan {
            ins,
            stall: (ins == b).then_some(stall),
            nodes,
            retired,
            added: external,
        })
    }

    /// Bit-exact intra-block backward elimination of predicated `select(c, t, f)`
    /// temporaries whose every reachable consumer lives in the same basic block
    /// and ignores the value whenever `c == false`.
    ///
    /// Confining propagation strictly to intra-block uses guarantees
    /// `delta cross-block live-in <= 0` (replacing `s = select(c, t, f)` with `t`
    /// inside `s`'s own block never adds any value to any block's `live-in` set,
    /// while killing dead `f` live ranges and collapsing chained predicated
    /// arithmetic directly).
    fn elide_masked_selects(&mut self) -> bool {
        if !crate::emit::elide_selects() {
            return false;
        }
        self.elide_masked_selects_inner().changed
    }

    fn elide_masked_selects_inner(&mut self) -> ElideSelectStats {
        let mut stats = ElideSelectStats::default();
        if self.blocks.is_empty() || self.insts.is_empty() {
            return stats;
        }
        let reached = self.reached();
        let has_select = self.blocks.iter().enumerate().any(|(b, blk)| {
            reached[b]
                && blk
                    .body
                    .iter()
                    .any(|&id| matches!(self.insts[id as usize].op, Op::Select(V::Inst(_), _, _)))
        });
        if !has_select {
            return stats;
        }

        let n = self.insts.len();
        let mut total_uses = vec![0u32; n];
        let mut def_block = vec![usize::MAX; n];
        let mut pos_in_block = vec![u32::MAX; n];
        let mut is_pure = vec![false; n];
        // Flat instruction-indexed adjacency list for `i1` `and` predicate
        // children (`(child_id, next_edge)`), avoiding hash-map collision paths.
        let mut child_head = vec![EMPTY_SLOT; n];
        let mut child_tail = vec![EMPTY_SLOT; n];
        let mut child_edges: Vec<(u32, u32)> = Vec::new();
        let mut has_select_in_block = vec![false; self.blocks.len()];

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                pos_in_block[id as usize] = pos as u32;
                is_pure[id as usize] = self.is_pure_lane_scalar_op(id);
            }
        }

        let mut push_child = |parent: u32, child: u32| {
            let e = child_edges.len() as u32;
            child_edges.push((child, EMPTY_SLOT));
            let p = parent as usize;
            if child_head[p] == EMPTY_SLOT {
                child_head[p] = e;
            } else {
                child_edges[child_tail[p] as usize].1 = e;
            }
            child_tail[p] = e;
        };

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            let mut bump = |v: V| {
                if let V::Inst(id) = v {
                    total_uses[id as usize] = total_uses[id as usize].saturating_add(1);
                }
            };
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, &mut bump);
            }
            for &id in &blk.body {
                let idx = id as usize;
                for_each_operand(&self.insts[idx].op, &mut bump);
                match self.insts[idx].op {
                    Op::Select(V::Inst(_), _, _) => {
                        has_select_in_block[b] = true;
                    }
                    Op::Bin(Bin::And, a, b_op) if self.int_bits(self.insts[idx].ty) == Some(1) => {
                        if let V::Inst(ai) = a {
                            push_child(ai, id);
                        }
                        if let V::Inst(bi) = b_op
                            && V::Inst(bi) != a
                        {
                            push_child(bi, id);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                bump(c);
            }
        }

        // Flat instruction-indexed per-block select grouping reused across blocks
        // via `blk_stamp` (strictly O(|block|) per block, zero hashing).
        let mut sel_gen = vec![0u32; n];
        let mut sel_head = vec![EMPTY_SLOT; n];
        let mut sel_tail = vec![EMPTY_SLOT; n];
        let mut sel_count = vec![0u32; n];
        let mut blk_stamp = 0u32;
        let mut blk_sel_nodes: Vec<(u32, u32)> = Vec::new();
        let mut blk_cond_order: Vec<u32> = Vec::new();

        let mut in_valid = vec![0u32; n];
        let mut rem_gen = vec![0u32; n];
        let mut rem_val = vec![0u32; n];
        let mut masked_gen = vec![0u32; n];
        let mut stamp = 0u32;
        let mut valid_cs: Vec<u32> = Vec::new();
        let mut bfs: Vec<(u32, u8)> = Vec::new();
        let mut queue: Vec<usize> = Vec::new();
        let mut replacements: Vec<Option<V>> = vec![None; n];
        let mut replaced_ids: Vec<u32> = Vec::new();

        for (blk_id, blk) in self.blocks.iter().enumerate() {
            if !reached[blk_id] || !has_select_in_block[blk_id] {
                continue;
            }
            blk_stamp = blk_stamp.wrapping_add(1);
            if blk_stamp == 0 {
                sel_gen.fill(0);
                blk_stamp = 1;
            }
            blk_sel_nodes.clear();
            blk_cond_order.clear();

            for &id in &blk.body {
                if let Op::Select(V::Inst(c), _, _) = self.insts[id as usize].op {
                    let ci = c as usize;
                    let node = blk_sel_nodes.len() as u32;
                    blk_sel_nodes.push((id, EMPTY_SLOT));
                    if sel_gen[ci] != blk_stamp {
                        sel_gen[ci] = blk_stamp;
                        sel_head[ci] = node;
                        sel_tail[ci] = node;
                        sel_count[ci] = 1;
                        blk_cond_order.push(c);
                    } else {
                        blk_sel_nodes[sel_tail[ci] as usize].1 = node;
                        sel_tail[ci] = node;
                        sel_count[ci] = sel_count[ci].saturating_add(1);
                    }
                }
            }

            let mut budget = blk
                .body
                .len()
                .saturating_mul(ELIDE_SELECT_WALK_BUDGET_PER_INST)
                .max(ELIDE_SELECT_MIN_BLOCK_BUDGET);
            let mut consume = || -> bool {
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                stats.walk_steps += 1;
                true
            };

            for &c in &blk_cond_order {
                let ci = c as usize;
                let has_children = child_head[ci] != EMPTY_SLOT;
                if sel_count[ci] < 2 && !has_children {
                    continue;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    in_valid.fill(0);
                    rem_gen.fill(0);
                    masked_gen.fill(0);
                    stamp = 1;
                }
                valid_cs.clear();
                bfs.clear();
                bfs.push((c, 0));
                in_valid[ci] = stamp;
                valid_cs.push(c);
                let mut head = 0usize;
                let mut exhausted = false;
                while head < bfs.len() && valid_cs.len() < 64 {
                    let (cur, depth) = bfs[head];
                    head += 1;
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    if depth >= 4 {
                        continue;
                    }
                    let mut edge = child_head[cur as usize];
                    while edge != EMPTY_SLOT {
                        if valid_cs.len() >= 64 {
                            break;
                        }
                        if !consume() {
                            exhausted = true;
                            break;
                        }
                        let (k, next_edge) = child_edges[edge as usize];
                        if in_valid[k as usize] != stamp {
                            in_valid[k as usize] = stamp;
                            valid_cs.push(k);
                            bfs.push((k, depth + 1));
                        }
                        edge = next_edge;
                    }
                    if exhausted {
                        break;
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                queue.clear();
                // Select lists are built in block-body order, so `first_sid` is
                // the earliest instruction in `blk_id` that can be rewritten for
                // `c`. Since non-phi operands in a basic block strictly precede
                // their users, walking before `min_pos` can never reach any
                // target select of `c`.
                let first_sid = blk_sel_nodes[sel_head[ci] as usize].0;
                let min_pos = pos_in_block[first_sid as usize];
                // Strict intra-block guard: only decrement uses of pure
                // instructions defined in `blk_id` at or after `min_pos`. Any
                // cross-block use is never decremented, so instructions with
                // cross-block uses (or defined outside `blk_id`) can never reach
                // `rem == 0` -> guarantees delta cross-block live-in <= 0.
                let dec_use = |op_id: usize,
                               def_block: &[usize],
                               pos_in_block: &[u32],
                               blk_id: usize,
                               min_pos: u32,
                               is_pure: &[bool],
                               total_uses: &[u32],
                               rem_gen: &mut [u32],
                               rem_val: &mut [u32],
                               masked_gen: &mut [u32],
                               queue: &mut Vec<usize>,
                               stamp: u32| {
                    let op_pos = pos_in_block[op_id];
                    if def_block[op_id] != blk_id
                        || op_pos < min_pos
                        || !is_pure[op_id]
                        || total_uses[op_id] == 0
                    {
                        return;
                    }
                    if rem_gen[op_id] != stamp {
                        rem_gen[op_id] = stamp;
                        rem_val[op_id] = total_uses[op_id];
                    }
                    if rem_val[op_id] > 0 {
                        rem_val[op_id] -= 1;
                        if rem_val[op_id] == 0 && masked_gen[op_id] != stamp {
                            masked_gen[op_id] = stamp;
                            if op_pos > min_pos {
                                queue.push(op_id);
                            }
                        }
                    }
                };

                // Seed direct `Select(uc, t, _)` mask sinks within `blk_id`
                // (each edge visited once). Only `Select` is a poison barrier in
                // LLVM IR (`select(false, poison, f) == f`), so `and i1 c, x` is
                // intentionally NOT treated as a mask sink.
                'seed: for &uc in &valid_cs {
                    let uci = uc as usize;
                    if sel_gen[uci] != blk_stamp {
                        continue;
                    }
                    let mut node = sel_head[uci];
                    while node != EMPTY_SLOT {
                        if !consume() {
                            exhausted = true;
                            break 'seed;
                        }
                        let (sid, next_node) = blk_sel_nodes[node as usize];
                        if let Op::Select(_, V::Inst(t_id), _) = self.insts[sid as usize].op {
                            dec_use(
                                t_id as usize,
                                &def_block,
                                &pos_in_block,
                                blk_id,
                                min_pos,
                                &is_pure,
                                &total_uses,
                                &mut rem_gen,
                                &mut rem_val,
                                &mut masked_gen,
                                &mut queue,
                                stamp,
                            );
                        }
                        node = next_node;
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                // Propagate backward through strictly pure intra-block per-lane
                // scalar ops (each queued op has <= 4 operands).
                while let Some(u) = queue.pop() {
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    match &self.insts[u].op {
                        Op::Select(uc, _, uf)
                            if matches!(*uc, V::Inst(k) if in_valid[k as usize] == stamp) =>
                        {
                            if let V::Inst(k) = *uc {
                                dec_use(
                                    k as usize,
                                    &def_block,
                                    &pos_in_block,
                                    blk_id,
                                    min_pos,
                                    &is_pure,
                                    &total_uses,
                                    &mut rem_gen,
                                    &mut rem_val,
                                    &mut masked_gen,
                                    &mut queue,
                                    stamp,
                                );
                            }
                            if let V::Inst(fi) = *uf {
                                dec_use(
                                    fi as usize,
                                    &def_block,
                                    &pos_in_block,
                                    blk_id,
                                    min_pos,
                                    &is_pure,
                                    &total_uses,
                                    &mut rem_gen,
                                    &mut rem_val,
                                    &mut masked_gen,
                                    &mut queue,
                                    stamp,
                                );
                            }
                        }
                        op => {
                            for_each_operand(op, |v| {
                                if let V::Inst(op_id) = v {
                                    dec_use(
                                        op_id as usize,
                                        &def_block,
                                        &pos_in_block,
                                        blk_id,
                                        min_pos,
                                        &is_pure,
                                        &total_uses,
                                        &mut rem_gen,
                                        &mut rem_val,
                                        &mut masked_gen,
                                        &mut queue,
                                        stamp,
                                    );
                                }
                            });
                        }
                    }
                }
                if exhausted {
                    // Keep original operands for this predicate and the rest of the block.
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                // Commit replacements ONLY for `c`'s own selects (`sel_head[ci]`),
                // never for stronger descendant predicates in `valid_cs`.
                // `masked_gen[sid] == stamp` proves `sid` is unobservable when
                // `c == false`; since `sid` itself tests `c`, replacing `sid`
                // with its true arm is exact for both `c == true` and `c == false`.
                let mut node = sel_head[ci];
                while node != EMPTY_SLOT {
                    let (sid, next_node) = blk_sel_nodes[node as usize];
                    if masked_gen[sid as usize] == stamp
                        && let Op::Select(_, t, _) = self.insts[sid as usize].op
                        && replacements[sid as usize].is_none()
                    {
                        replacements[sid as usize] = Some(t);
                        replaced_ids.push(sid);
                    }
                    node = next_node;
                }
            }
        }

        if replaced_ids.is_empty() {
            return stats;
        }
        // Resolve each replacement chain once with path compression so every
        // operand rewrite below is a single O(1) array lookup (eliminates O(N^2)
        // prefix walks on chained replacements, including dead instructions).
        let mut resolved: Vec<Option<V>> = vec![None; n];
        let mut chain: Vec<u32> = Vec::new();
        for &start in &replaced_ids {
            if resolved[start as usize].is_some() {
                continue;
            }
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                in_valid.fill(0);
                stamp = 1;
            }
            chain.clear();
            let mut cur = start;
            let target = loop {
                if let Some(done) = resolved[cur as usize] {
                    break done;
                }
                let Some(next) = replacements[cur as usize] else {
                    break V::Inst(cur);
                };
                if in_valid[cur as usize] == stamp {
                    // Defensive cycle break (SSA intra-block chains are acyclic).
                    break V::Inst(cur);
                }
                in_valid[cur as usize] = stamp;
                chain.push(cur);
                stats.resolve_steps += 1;
                match next {
                    V::Inst(nid) => cur = nid,
                    other => break other,
                }
            };
            for &id in &chain {
                resolved[id as usize] = Some(target);
            }
        }
        let resolve = |v: V| match v {
            V::Inst(id) => resolved[id as usize].unwrap_or(v),
            _ => v,
        };
        for blk in &self.blocks {
            for &p in &blk.phis {
                map_operands(&mut self.insts[p as usize].op, resolve);
            }
            for &id in &blk.body {
                map_operands(&mut self.insts[id as usize].op, resolve);
            }
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, ..)) = &mut blk.term {
                *c = resolve(*c);
            }
        }
        stats.changed = true;
        stats
    }

    /// Splits 64-bit equality/inequality comparisons over packed 32-bit pairs
    /// `icmp eq/ne i64 ((zext hi1 << 32) | zext lo1), ((zext hi2 << 32) | zext lo2)`
    /// (including `zext`-only halves, `shl 32`-only halves, carry-free `add`,
    /// and 64-bit constants) into native 32-bit comparisons combined by `and`/`or`:
    /// - `eq`: `(lo1 == lo2) & (hi1 == hi2)`
    /// - `ne`: `(lo1 != lo2) | (hi1 != hi2)`
    ///
    /// Eliminates synthetic 64-bit pair packing (`zext` + `shl 32` + `or` +
    /// `icmp i64`) while leaving true 64-bit arithmetic and relational
    /// comparisons untouched.
    fn split_i64_pair_eq(&mut self) -> bool {
        if !crate::emit::split_i64_cmp() {
            return false;
        }
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Half32 {
            Val(V),
            Const(u32),
        }

        let zext_i32 = |m: &Module, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            match m.insts[id as usize].op {
                Op::Cast(Cast::ZExt, src) if m.int_bits(m.type_of(src)) == Some(32) => Some(src),
                _ => None,
            }
        };
        let shl32_zext_i32 = |m: &Module, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            match m.insts[id as usize].op {
                Op::Bin(Bin::Shl, base, sh) if m.int_k(sh) == Some((64, 32)) => zext_i32(m, base),
                _ => None,
            }
        };
        let unpack = |m: &Module, v: V| -> Option<(Half32, Half32)> {
            if let Some((64, k)) = m.int_k(v) {
                return Some((Half32::Const(k as u32), Half32::Const((k >> 32) as u32)));
            }
            if let Some(lo) = zext_i32(m, v) {
                return Some((Half32::Val(lo), Half32::Const(0)));
            }
            if let Some(hi) = shl32_zext_i32(m, v) {
                return Some((Half32::Const(0), Half32::Val(hi)));
            }
            let V::Inst(id) = v else { return None };
            let Op::Bin(Bin::Or | Bin::Add, x, y) = m.insts[id as usize].op else {
                return None;
            };
            let match_ordered = |a: V, b: V| -> Option<(Half32, Half32)> {
                if let (Some(lo), Some(hi)) = (zext_i32(m, a), shl32_zext_i32(m, b)) {
                    return Some((Half32::Val(lo), Half32::Val(hi)));
                }
                if let (Some(hi), Some((64, k))) = (shl32_zext_i32(m, a), m.int_k(b))
                    && (k >> 32) == 0
                {
                    return Some((Half32::Const(k as u32), Half32::Val(hi)));
                }
                if let (Some(lo), Some((64, k))) = (zext_i32(m, a), m.int_k(b))
                    && (k & 0xffff_ffff) == 0
                {
                    return Some((Half32::Val(lo), Half32::Const((k >> 32) as u32)));
                }
                None
            };
            match_ordered(x, y).or_else(|| match_ordered(y, x))
        };

        let reached = self.reached();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(body.len());
            for inst_id in body {
                if let Op::Cmp(p @ (pred::EQ | pred::NE), a, b_val) = self.insts[inst_id as usize].op
                    && self.int_bits(self.type_of(a)) == Some(64)
                    && let (Some((lo1, hi1)), Some((lo2, hi2))) = (unpack(self, a), unpack(self, b_val))
                {
                    let to_v = |m: &mut Module, h: Half32| match h {
                        Half32::Val(v) => v,
                        Half32::Const(k) => m.i32(k),
                    };
                    if hi1 == hi2 {
                        let l1 = to_v(self, lo1);
                        let l2 = to_v(self, lo2);
                        self.insts[inst_id as usize].op = Op::Cmp(p, l1, l2);
                        new_body.push(inst_id);
                    } else if lo1 == lo2 {
                        let h1 = to_v(self, hi1);
                        let h2 = to_v(self, hi2);
                        self.insts[inst_id as usize].op = Op::Cmp(p, h1, h2);
                        new_body.push(inst_id);
                    } else {
                        let i1t = self.insts[inst_id as usize].ty;
                        let l1 = to_v(self, lo1);
                        let l2 = to_v(self, lo2);
                        let h1 = to_v(self, hi1);
                        let h2 = to_v(self, hi2);
                        let cmp_lo_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Cmp(p, l1, l2),
                flags: 0,
                        });
                        let cmp_hi_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i1t,
                            op: Op::Cmp(p, h1, h2),
                flags: 0,
                        });
                        let comb = if p == pred::EQ { Bin::And } else { Bin::Or };
                        self.insts[inst_id as usize].op =
                            Op::Bin(comb, V::Inst(cmp_lo_id), V::Inst(cmp_hi_id));
                        new_body.push(cmp_lo_id);
                        new_body.push(cmp_hi_id);
                        new_body.push(inst_id);
                    }
                    changed = true;
                } else {
                    new_body.push(inst_id);
                }
            }
            self.blocks[b].body = new_body;
        }
        changed
    }

    /// `LARP_OPT_STRENGTH_REDUCE_MUL`: a 32-bit multiply by a constant moves off
    /// `IMAD` (GA104's `fmaheavy` pipe, contending with FP32 shading) onto `SHF`
    /// and `IADD3` (`alu`), which run beside it. Exact for every input: for all
    /// `x`, `x.wrapping_mul(2^k) == x.wrapping_shl(k)` and
    /// `x.wrapping_mul((1 << hi) | (1 << lo)) == x.wrapping_shl(hi).wrapping_add(x.wrapping_shl(lo))`
    /// in wrapping two's complement. Only powers of two and the common graphics
    /// struct strides `{3, 5, 6, 9, 10, 12, 17, 18, 20, 24, 36, 40, 48}` are
    /// rewritten (`* 0` and `* 1` are folded already, and a weird constant would
    /// only add code). Float, 64-bit and non-constant multiplies are untouched.
    fn strength_reduce_mul(&mut self) -> bool {
        if !crate::emit::opt_strength_reduce_mul() {
            return false;
        }
        /// Two-bit constants worth rewriting: every common struct stride.
        const STRIDES: [u32; 13] = [3, 5, 6, 9, 10, 12, 17, 18, 20, 24, 36, 40, 48];
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(body.len() + 4);
            for id in body {
                let Some((x, c)) = mul_by_const(self, id) else {
                    new_body.push(id);
                    continue;
                };
                let ty = self.insts[id as usize].ty;
                // Drop nuw/nsw on synthesized shifts and adds: mul nsw 1, 0x8000_0000 is
                // well-defined (i32::MIN), whereas shl nsw 1, 31 is poison in LLVM 3.7/DXIL.
                if c.is_power_of_two() && (1..=31).contains(&c.trailing_zeros()) {
                    let shift = self.i32(c.trailing_zeros());
                    self.insts[id as usize].op = Op::Bin(Bin::Shl, x, shift);
                    self.insts[id as usize].flags = 0;
                    new_body.push(id);
                    changed = true;
                    continue;
                }
                if c.count_ones() == 2 && STRIDES.contains(&c) {
                    let lo = c.trailing_zeros();
                    let hi = (c ^ (1 << lo)).trailing_zeros();
                    let hi_k = self.i32(hi);
                    let high = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty,
                        op: Op::Bin(Bin::Shl, x, hi_k),
                        flags: 0,
                    });
                    new_body.push(high);
                    if lo == 0 {
                        // `x * (2^hi + 1)` = `(x << hi) + x`.
                        self.insts[id as usize].op = Op::Bin(Bin::Add, V::Inst(high), x);
                        self.insts[id as usize].flags = 0;
                    } else {
                        // `x * (2^hi + 2^lo)` = `(x << hi) + (x << lo)`: two shifts in
                        // parallel, one add (latency 2).
                        let lo_k = self.i32(lo);
                        let low = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty,
                            op: Op::Bin(Bin::Shl, x, lo_k),
                            flags: 0,
                        });
                        new_body.push(low);
                        self.insts[id as usize].op = Op::Bin(Bin::Add, V::Inst(high), V::Inst(low));
                        self.insts[id as usize].flags = 0;
                    }
                    new_body.push(id);
                    changed = true;
                    continue;
                }
                new_body.push(id);
            }
            self.blocks[b].body = new_body;
        }
        changed
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
            number,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, depth - 1);
                self.learn(b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, depth - 1);
                self.learn(b, false, facts, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    facts.compares_undo.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// Whether constant `v` (`from -> to`) can be bitcast without emitting an instruction.
    fn can_const_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        let V::Const(c) = v else { return false };
        let Some(to_ty) = self.types.get(to.0 as usize) else {
            return false;
        };
        let to_float = matches!(to_ty, TypeDef::Float);
        match self.consts.get(c as usize).map(|(_, k)| k) {
            Some(Const::Int(bits)) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = *bits as u32;
                !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
            }
            Some(Const::Float(_)) if self.int_bits(to) == Some(32) => true,
            Some(Const::Undef) => true,
            _ => false,
        }
    }

    /// Whether `v` (`from -> to`) can be reinterpreted without emitting a bitcast instruction.
    fn can_free_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return true;
        }
        self.can_const_bitcast(v, from, to)
    }

    /// Constant bitcast `from -> to` without emitting an instruction,
    /// rejecting signaling-NaN integer bit patterns into `f32`.
    fn const_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        let V::Const(c) = v else { return None };
        let to_float = matches!(self.types.get(to.0 as usize)?, TypeDef::Float);
        match self.consts.get(c as usize)?.1 {
            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = bits as u32;
                if (b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0 {
                    return None;
                }
                Some(self.f32(b32))
            }
            Const::Float(bits) if self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
            Const::Undef => Some(self.undef(to)),
            _ => None,
        }
    }

    /// Reinterprets `v` (`from -> to`) for free when `v` is an inverse bitcast
    /// from `to` or a bitcastable constant.
    fn free_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return Some(z);
        }
        self.const_bitcast(v, from, to)
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// Whether `ty` is a float, and a float constant's bits, if `v` is one.
    fn float_bits(&self, v: V) -> Option<u32> {
        let V::Const(i) = v else { return None };
        match self.consts[i as usize].1 {
            Const::Float(bits) => Some(bits),
            _ => None,
        }
    }

    /// The float constant of `ty` with `bits`.
    fn kf(&mut self, ty: Ty, bits: u32) -> V {
        self.constant(ty, Const::Float(bits))
    }

    /// `op` of two float constants, where the answer is the same on every
    /// host: both operands finite and not subnormal, no division by zero,
    /// and a result finite and not subnormal too. (A subnormal can be
    /// flushed by a host's mode, an infinity or a NaN differs between
    /// implementations in its payload, so none of them is folded.)
    fn fold_float_bin(&mut self, op: Bin, a: V, b: V, ty: Ty) -> Option<V> {
        let (ka, kb) = (self.float_bits(a)?, self.float_bits(b)?);
        let (fa, fb) = (f32::from_bits(ka), f32::from_bits(kb));
        // (Zero is exact and signed as the arithmetic below gives it.)
        let plain = |x: f32| x.is_finite() && (x == 0.0 || x.abs() >= f32::MIN_POSITIVE);
        if !plain(fa) || !plain(fb) {
            return None;
        }
        let r = match op {
            Bin::Add => fa + fb,
            Bin::Sub => fa - fb,
            Bin::Mul => fa * fb,
            // (FDiv is written with UDiv's code: the type says which.)
            Bin::UDiv if fb != 0.0 => fa / fb,
            _ => return None,
        };
        if !plain(r) {
            return None;
        }
        Some(self.kf(ty, r.to_bits()))
    }

    /// `x op k` that is `x` itself once `nsz` (no signed zeros, bit 3 of
    /// `LARP_FAST_SHADER`) lets a signed zero go: `x + 0.0`, `0.0 + x`, `x - 0.0`,
    /// `x * 1.0`, `1.0 * x`, `x / 1.0`. Without the flag a negative zero or a
    /// signalling NaN can tell them apart, so they are left as written (the comment
    /// at [`Module::simplify`]).
    fn float_identity(&mut self, op: Bin, a: V, b: V) -> Option<V> {
        if self.fast & 8 == 0 {
            return None;
        }
        let zero = 0.0f32.to_bits();
        let one = 1.0f32.to_bits();
        match op {
            Bin::Add if self.float_bits(b) == Some(zero) => Some(a),
            Bin::Add if self.float_bits(a) == Some(zero) => Some(b),
            Bin::Sub if self.float_bits(b) == Some(zero) => Some(a),
            Bin::Mul if self.float_bits(b) == Some(one) => Some(a),
            Bin::Mul if self.float_bits(a) == Some(one) => Some(b),
            // (FDiv is written with UDiv's code: the type says which; `v_rcp_f32`'s
            // own path writes the division under SDiv's.)
            Bin::UDiv | Bin::SDiv if self.float_bits(b) == Some(one) => Some(a),
            _ => None,
        }
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, infos: &[IntInfo], changed: &mut bool) -> Option<V> {
        let opt_v2 = crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_SIMPLIFY);
        let ty = self.insts[i as usize].ty;
        let flags = self.insts[i as usize].flags;
        match self.insts[i as usize].op.clone() {
            Op::Bin(op, a, b) => {
                // Two float constants: an exact answer is the answer, and
                // takes the operation out (`v_mul`/`v_add` of constants the
                // title's tables hold).
                if matches!(self.types[ty.0 as usize], TypeDef::Float)
                    && let Some(r) = self.fold_float_bin(op, a, b, ty)
                {
                    return Some(r);
                }
                // `LARP_FAST_SHADER` bit 3 (`nsz`): `x + 0.0`, `x * 1.0` and the like are
                // `x`, signed zeros aside.
                if let Some(x) = self.float_identity(op, a, b) {
                    return Some(x);
                }
                // `LARP_SHADER_OPT_V2`'s simplify: a subtraction of a negated
                // value is an addition of it, and `-0.0 - (-x)` is `x`; the
                // rewrites keep the operand flags (they are the same operation
                // under the same fast-math flags).
                if opt_v2 && matches!(self.types[ty.0 as usize], TypeDef::Float) {
                    let neg_of = |v: V| -> Option<V> {
                        let V::Inst(j) = v else { return None };
                        let inner = &self.insts[j as usize];
                        if inner.flags != flags {
                            return None;
                        }
                        let Op::Bin(Bin::Sub, z, x) = inner.op else {
                            return None;
                        };
                        let V::Const(c) = z else { return None };
                        matches!(self.consts[c as usize].1, Const::Float(0x8000_0000)).then_some(x)
                    };
                    let is_neg_zero = |v: V| -> bool {
                        let V::Const(c) = v else { return false };
                        matches!(self.consts[c as usize].1, Const::Float(0x8000_0000))
                    };
                    match op {
                        Bin::Sub if is_neg_zero(a) => {
                            if let Some(x) = neg_of(b) {
                                return Some(x);
                            }
                        }
                        Bin::Sub => {
                            if let Some(nb) = neg_of(b) {
                                self.insts[i as usize].op = Op::Bin(Bin::Add, a, nb);
                                *changed = true;
                                return None;
                            }
                        }
                        Bin::Add => {
                            if let Some(nb) = neg_of(b) {
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, a, nb);
                                *changed = true;
                                return None;
                            }
                            if let Some(na) = neg_of(a) {
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, b, na);
                                *changed = true;
                                return None;
                            }
                        }
                        _ => {}
                    }
                    return None;
                }
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ => None,
                }
            }
            // `dx.op.binary.i32(op, a, b)` for IMax (37), IMin (38), UMax (39)
            // and UMin (40) of two constants is that constant: exact, and it
            // takes the clamps the emitter puts on buffer offsets and heap
            // indices out of every access whose offset is one (0, 4, 16, 64).
            // A clamp of a clamp of the same kind is the tighter clamp ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â
            // `UMin(UMin(x, c1), c2)` is `UMin(x, min(c1, c2))` ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â which is
            // what a heap index the code bounds twice was costing.
            Op::Call(f, ref args) if args.len() == 2 && self.funcs[f as usize].name == "dx.op.binary.i32" => {
                // (The operands out of the instruction before anything is
                // written back to it.)
                let args = args.clone();
                let (Some((_, op)), Some((bits, a)), Some((_, b))) =
                    (self.int_k(args[0]), self.int_k(args[1]), self.int_k(args[2]))
                else {
                    return None;
                };
                if matches!(op, 37..=40) {
                    let r = match op {
                        37 => signed(bits, a).max(signed(bits, b)) as u64,
                        38 => signed(bits, a).min(signed(bits, b)) as u64,
                        39 => a.max(b),
                        _ => a.min(b),
                    };
                    return Some(self.k(ty, bits, r));
                }
                if matches!(op, 39 | 40) {
                    // (The inner call's operands, taken out before anything
                    // is written back.)
                    let nested = match args[1] {
                        V::Inst(inner) => match &self.insts[inner as usize].op {
                            Op::Call(inner_f, inner_args) if *inner_f == f && inner_args.len() == 2 => {
                                match (self.int_k(inner_args[0]), self.int_k(inner_args[1])) {
                                    (Some((_, inner_op)), Some((_, inner_c))) if inner_op == op => {
                                        Some((inner_args[1], inner_c))
                                    }
                                    _ => None,
                                }
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some((subject, inner_c)) = nested {
                        let tighter = if op == 40 { inner_c.min(b) } else { inner_c.max(b) };
                        let most = self.k(ty, bits, tighter);
                        self.insts[i as usize].op = Op::Call(f, vec![args[0], subject, most]);
                        *changed = true;
                        return None;
                    }
                }
                None
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                if opt_v2 && matches!(p, pred::EQ | pred::NE) {
                    let fold_sel = |sel_v: V, k_v: V| -> Option<(bool, bool, V)> {
                        let V::Inst(si) = sel_v else { return None };
                        let Op::Select(c, t, f) = self.insts[si as usize].op else {
                            return None;
                        };
                        let (_, k1) = self.int_k(t)?;
                        let (_, k2) = self.int_k(f)?;
                        let (_, k3) = self.int_k(k_v)?;
                        let th = if p == pred::EQ { k1 == k3 } else { k1 != k3 };
                        let fh = if p == pred::EQ { k2 == k3 } else { k2 != k3 };
                        Some((th, fh, c))
                    };
                    if let Some((th, fh, c)) = fold_sel(a, b).or_else(|| fold_sel(b, a)) {
                        match (th, fh) {
                            (true, true) => return Some(self.bool(true)),
                            (false, false) => return Some(self.bool(false)),
                            (true, false) => return Some(c),
                            (false, true) => {
                                let t = self.bool(true);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, c, t);
                                *changed = true;
                                return None;
                            }
                        }
                    }
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                let mut inner = false;
                if opt_v2
                    && let V::Inst(ci) = c
                    && let Op::Bin(Bin::Xor, x, y) = self.insts[ci as usize].op
                {
                    let inverted = if self.int_k(y) == Some((1, 1)) {
                        Some(x)
                    } else if self.int_k(x) == Some((1, 1)) {
                        Some(y)
                    } else {
                        None
                    };
                    if let Some(nc) = inverted {
                        (c, t, f) = (nc, f, t);
                        inner = true;
                    }
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let is_i32_f32_pair = (self.int_bits(from) == Some(32)
                            && self.types[ty.0 as usize] == TypeDef::Float)
                            || (self.types[from.0 as usize] == TypeDef::Float
                                && self.int_bits(ty) == Some(32));
                        if is_i32_f32_pair
                            && let V::Inst(s) = x
                            && let Op::Select(c, a, b) = self.insts[s as usize].op
                            && self.can_free_bitcast(a, from, ty)
                            && self.can_free_bitcast(b, from, ty)
                        {
                            let a2 = self.free_bitcast(a, from, ty).expect("pre-checked a");
                            let b2 = self.free_bitcast(b, from, ty).expect("pre-checked b");
                            self.insts[i as usize].op = Op::Select(c, a2, b2);
                            *changed = true;
                            return None;
                        }
                        self.const_bitcast(x, from, ty)
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, args) if opt_v2 => {
                let name = self.funcs[f as usize].name.as_str();
                if name == "dx.op.binary.i32" && args.len() == 3 {
                    let opcode = self.int_k(args[0])?.1;
                    let (a, b) = (args[1], args[2]);
                    if !matches!(opcode, 37..=40) {
                        return None;
                    }
                    if a == b {
                        return Some(a);
                    }
                    if let (Some((32, x)), Some((32, y))) = (self.int_k(a), self.int_k(b)) {
                        let (xu, yu) = (x as u32, y as u32);
                        let r = match opcode {
                            37 => (xu as i32).max(yu as i32) as u32,
                            38 => (xu as i32).min(yu as i32) as u32,
                            39 => xu.max(yu),
                            40 => xu.min(yu),
                            _ => unreachable!(),
                        };
                        return Some(self.i32(r));
                    }
                    if opcode == 40 {
                        if let Some((32, k)) = self.int_k(b) {
                            if k == 0 {
                                return Some(b);
                            }
                            if self.int_info(infos, a).max <= k as u32 {
                                return Some(a);
                            }
                        }
                        if let Some((32, k)) = self.int_k(a) {
                            if k == 0 {
                                return Some(a);
                            }
                            if self.int_info(infos, b).max <= k as u32 {
                                return Some(b);
                            }
                        }
                    } else if opcode == 39 {
                        if let Some((32, k)) = self.int_k(b) {
                            if k == 0 {
                                return Some(a);
                            }
                            if k as u32 == u32::MAX {
                                return Some(b);
                            }
                        }
                        if let Some((32, k)) = self.int_k(a) {
                            if k == 0 {
                                return Some(b);
                            }
                            if k as u32 == u32::MAX {
                                return Some(a);
                            }
                        }
                    }
                    return None;
                }
                if name == "dx.op.unaryBits.i32" && args.len() == 2 {
                    let opcode = self.int_k(args[0])?.1;
                    let (32, x) = self.int_k(args[1])? else {
                        return None;
                    };
                    let xu = x as u32;
                    let r = match opcode {
                        31 => xu.count_ones(),
                        32 => {
                            if xu == 0 {
                                u32::MAX
                            } else {
                                xu.trailing_zeros()
                            }
                        }
                        33 => {
                            if xu == 0 {
                                u32::MAX
                            } else {
                                xu.leading_zeros()
                            }
                        }
                        34 => {
                            if xu == 0 || xu == u32::MAX {
                                u32::MAX
                            } else {
                                let m = if (xu as i32) < 0 { !xu } else { xu };
                                m.leading_zeros()
                            }
                        }
                        _ => return None,
                    };
                    return Some(self.i32(r));
                }
                None
            }
            Op::Load(ptr) if opt_v2 => {
                let V::Inst(g) = ptr else { return None };
                let Op::Gep(_, V::Global(gid), idxs) = &self.insts[g as usize].op else {
                    return None;
                };
                if idxs.len() != 2 || self.int_k(idxs[0]).is_none_or(|k| k.1 != 0) {
                    return None;
                }
                let (_, idx) = self.int_k(idxs[1])?;
                let init = self.globals[*gid as usize].init?;
                let Const::Aggregate(elems) = &self.consts[init as usize].1 else {
                    return None;
                };
                let elem = *elems.get(usize::try_from(idx).ok()?)?;
                (self.consts[elem as usize].0 == ty).then_some(V::Const(elem))
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::BinFast(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// Root binding slot in [`ROOT_CBV_SPACE`] for a class-0 SRV handle `h`, if statically known.
    fn root_srv_binding_slot(&self, h: V) -> Option<u32> {
        let call = |v: V, name: &str| -> Option<&[V]> {
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*f as usize].name == name).then_some(&args[..])
        };
        let annotated = call(h, "dx.op.annotateHandle")?;
        let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
        let V::Const(bind) = *made.get(1)? else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return None;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        if field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0 {
            u32::try_from(field(0)?).ok()
        } else {
            None
        }
    }

    /// True if `v` is an element loaded from the host's `SLOT_SHIFTS` root SRV table
    /// (always in `{0, 4, 8, 12}`).
    fn is_slot_shifts_val(&self, v: V) -> bool {
        let V::Inst(i) = v else { return false };
        let extract = match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, V::Inst(ex)) => ex,
            Op::Extract(..) => i,
            _ => return false,
        };
        let Op::Extract(V::Inst(ld), ch) = self.insts[extract as usize].op else {
            return false;
        };
        if ch > 3 {
            return false;
        }
        let Op::Call(f, args) = &self.insts[ld as usize].op else {
            return false;
        };
        let fname = self.funcs[*f as usize].name.as_str();
        if fname != "dx.op.rawBufferLoad.f32" && fname != "dx.op.rawBufferLoad.i32" {
            return false;
        }
        args.get(1).and_then(|&h| self.root_srv_binding_slot(h)) == Some(u32::from(SLOT_SHIFTS))
    }

    fn int_info(&self, infos: &[IntInfo], v: V) -> IntInfo {
        match v {
            V::Const(_) => match self.int_k(v) {
                Some((bits, k)) if bits <= 32 => IntInfo::exact(k as u32),
                _ => IntInfo::UNKNOWN,
            },
            V::Inst(i) => infos[i as usize],
            _ => IntInfo::UNKNOWN,
        }
    }

    fn compute_int_info(&self, infos: &[IntInfo], i: u32) -> IntInfo {
        let inst = &self.insts[i as usize];
        if self.int_bits(inst.ty) != Some(32) {
            return IntInfo::UNKNOWN;
        }
        if self.is_slot_shifts_val(V::Inst(i)) {
            return IntInfo {
                zeros: !0xCu32,
                max: 12,
            }
            .normalized();
        }
        match &inst.op {
            Op::Bin(op, a, b) => {
                let ia = self.int_info(infos, *a);
                let ib = self.int_info(infos, *b);
                match op {
                    Bin::And => IntInfo {
                        zeros: ia.zeros | ib.zeros,
                        max: ia.max.min(ib.max),
                    },
                    Bin::Or | Bin::Xor => IntInfo {
                        zeros: ia.zeros & ib.zeros,
                        max: ia.max.saturating_add(ib.max),
                    },
                    Bin::LShr => {
                        let Some((32, s)) = self.int_k(*b) else {
                            return IntInfo::UNKNOWN;
                        };
                        let Ok(s) = u32::try_from(s) else {
                            return IntInfo::UNKNOWN;
                        };
                        if s >= 32 {
                            return IntInfo::UNKNOWN;
                        }
                        let hi = if s == 0 { 0 } else { !0u32 << (32 - s) };
                        IntInfo {
                            zeros: (ia.zeros >> s) | hi,
                            max: ia.max >> s,
                        }
                    }
                    Bin::Shl => {
                        let Some((32, s)) = self.int_k(*b) else {
                            return IntInfo::UNKNOWN;
                        };
                        let Ok(s) = u32::try_from(s) else {
                            return IntInfo::UNKNOWN;
                        };
                        if s >= 32 {
                            return IntInfo::UNKNOWN;
                        }
                        let lo = if s == 0 { 0 } else { (1u32 << s) - 1 };
                        IntInfo {
                            zeros: (ia.zeros << s) | lo,
                            max: u32::try_from(u64::from(ia.max) << s).unwrap_or(u32::MAX),
                        }
                    }
                    Bin::Add => {
                        let tz = ia.zeros.trailing_ones().min(ib.zeros.trailing_ones());
                        let lo = if tz >= 32 { u32::MAX } else { (1u32 << tz) - 1 };
                        IntInfo {
                            zeros: lo,
                            max: ia.max.saturating_add(ib.max),
                        }
                    }
                    Bin::Mul => {
                        let tz = ia
                            .zeros
                            .trailing_ones()
                            .saturating_add(ib.zeros.trailing_ones())
                            .min(32);
                        let lo = if tz >= 32 { u32::MAX } else { (1u32 << tz) - 1 };
                        IntInfo {
                            zeros: lo,
                            max: ia.max.saturating_mul(ib.max),
                        }
                    }
                    Bin::UDiv => {
                        let Some((32, d)) = self.int_k(*b) else {
                            return IntInfo::UNKNOWN;
                        };
                        let d = d as u32;
                        if d == 0 {
                            return IntInfo::UNKNOWN;
                        }
                        IntInfo {
                            zeros: 0,
                            max: ia.max / d,
                        }
                    }
                    Bin::URem => {
                        let Some((32, d)) = self.int_k(*b) else {
                            return IntInfo::UNKNOWN;
                        };
                        let d = d as u32;
                        if d == 0 {
                            return IntInfo::UNKNOWN;
                        }
                        IntInfo {
                            zeros: 0,
                            max: ia.max.min(d - 1),
                        }
                    }
                    _ => IntInfo::UNKNOWN,
                }
                .normalized()
            }
            Op::Cast(Cast::ZExt, x) => {
                if let Some(from_bits) = self.int_bits(self.type_of(*x))
                    && from_bits < 32
                {
                    let m = (1u32 << from_bits) - 1;
                    IntInfo { zeros: !m, max: m }.normalized()
                } else {
                    IntInfo::UNKNOWN
                }
            }
            Op::Select(_, t, f) => {
                IntInfo::join(self.int_info(infos, *t), self.int_info(infos, *f)).normalized()
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.binary.i32" && args.len() == 3 {
                    let Some((_, op)) = self.int_k(args[0]) else {
                        return IntInfo::UNKNOWN;
                    };
                    let ia = self.int_info(infos, args[1]);
                    let ib = self.int_info(infos, args[2]);
                    match op {
                        40 => IntInfo {
                            zeros: ia.zeros & ib.zeros,
                            max: ia.max.min(ib.max),
                        }
                        .normalized(),
                        39 => IntInfo {
                            zeros: ia.zeros & ib.zeros,
                            max: ia.max.max(ib.max),
                        }
                        .normalized(),
                        _ => IntInfo::UNKNOWN,
                    }
                } else if name == "dx.op.unaryBits.i32" && args.len() == 2 {
                    if self.int_k(args[0]).is_some_and(|k| k.1 == 31) {
                        IntInfo {
                            zeros: !63u32,
                            max: 32,
                        }
                        .normalized()
                    } else {
                        IntInfo::UNKNOWN
                    }
                } else {
                    IntInfo::UNKNOWN
                }
            }
            _ => IntInfo::UNKNOWN,
        }
    }

    fn write_domain(&self, i: u32) -> WriteDomain {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => WriteDomain::Lds,
            Op::Call(f, _) => {
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("storeOutput")
                    || name.starts_with("storeVertexOutput")
                    || name.starts_with("storePrimitiveOutput")
                    || name.starts_with("emitIndices")
                    || name.starts_with("setMeshOutputCounts")
                    || name.starts_with("emitStream")
                    || name.starts_with("cutStream")
                    || name.starts_with("emitThenCutStream")
                    || name.starts_with("storePatchConstant")
                {
                    WriteDomain::None
                } else if name == "discard" {
                    WriteDomain::Lanes
                } else if name.starts_with("rawBufferStore")
                    || name.starts_with("bufferStore")
                    || name.starts_with("textureStore")
                    || name.starts_with("atomicBinOp")
                    || name.starts_with("atomicCompareExchange")
                {
                    WriteDomain::Res
                } else if name == "barrier" {
                    WriteDomain::LdsAndRes
                } else {
                    WriteDomain::All
                }
            }
            _ => WriteDomain::None,
        }
    }
    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, inst.flags, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Key::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let opt_simplify = crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_SIMPLIFY);
        let opt_domains = crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_DOMAINS_LDS);
        let fixed = (passes & FIXED != 0).then(|| (!self.stores_to_buffers(), self.fixed_funcs()));
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut infos = vec![IntInfo::UNKNOWN; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        // The reads of the block being walked since its last store; under
        // `LARP_SHADER_OPT_V2`'s domains, one set per domain, so an LDS store
        // need not forget the resource loads (or the other way round).
        let mut read = InstSet::default();
        let mut lds_read: HashMap<Key, V> = HashMap::new();
        let mut res_read: HashMap<Key, V> = HashMap::new();
        let mut lane_read: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, bits_mark, cmp_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, 8);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            lds_read.clear();
            res_read.clear();
            lane_read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &infos, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if opt_simplify {
                    infos[i as usize] = self.compute_int_info(&infos, i);
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed
                        .as_ref()
                        .is_some_and(|(every, ff)| self.fixed_read(i, *every, ff)),
                    _ => false,
                };
                if unchanging {
                    match known.get_or_insert(&self.insts, &self.types, i) {
                        Lookup::Hit(first) => {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                {
                    if opt_domains {
                        if let Some(key) = self.key(i) {
                            let cache = if matches!(self.insts[i as usize].op, Op::Load(..)) {
                                &mut lds_read
                            } else if class == Effect::Lanes {
                                &mut lane_read
                            } else {
                                &mut res_read
                            };
                            if let Some(&first) = cache.get(&key)
                                && self.type_of(first) == self.insts[i as usize].ty
                            {
                                repl[i as usize] = Some(first);
                                changed = true;
                                continue;
                            }
                            cache.insert(key, V::Inst(i));
                        }
                    } else if let Lookup::Hit(first) = read.get_or_insert(&self.insts, &self.types, i) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                }
                if class == Effect::Writes {
                    if opt_domains {
                        match self.write_domain(i) {
                            WriteDomain::None => {}
                            WriteDomain::Lds => {
                                lds_read.clear();
                                if let Op::Store(ptr, val) = self.insts[i as usize].op {
                                    lds_read.insert(Key::Load(ptr), val);
                                }
                            }
                            WriteDomain::Res => res_read.clear(),
                            WriteDomain::Lanes => lane_read.clear(),
                            WriteDomain::LdsAndRes => {
                                lds_read.clear();
                                res_read.clear();
                            }
                            WriteDomain::All => {
                                lds_read.clear();
                                res_read.clear();
                                lane_read.clear();
                            }
                        }
                    } else {
                        read.clear();
                    }
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = resolve(&repl, c);
                let c = if has_bits { known_bit(&facts.bits, c) } else { c };
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, bits_mark, cmp_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Dominator-tree CSE and LCA hoisting for identical `dx.op.createHandleFromHeap`
    /// and `dx.op.annotateHandle` pairs (`OPT_V3_DEDUP_HEAP_HANDLES`, `0x40`).
    ///
    /// Deduplicates sibling-branch and dominated occurrences matching exact
    /// `(func, args)` (including `is_sampler`, `nonUniformIndex`, and handle
    /// properties) and hoists multi-use groups to the lowest common dominator of
    /// their blocks, never hoisting above any operand's defining block.
    fn dedup_heap_handles(&mut self) -> bool {
        let mut changed = false;
        changed |= self.dedup_pure_handle_call("dx.op.createHandleFromHeap");
        changed |= self.dedup_pure_handle_call("dx.op.annotateHandle");
        changed
    }

    fn dedup_pure_handle_call(&mut self, target_name: &str) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let n_blocks = self.blocks.len();
        let n_insts = self.insts.len();
        let mut def_block = vec![usize::MAX; n_insts];
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                def_block[p as usize] = b;
            }
            for &id in &self.blocks[b].body {
                def_block[id as usize] = b;
            }
        }

        let dominates = |anc: usize, mut node: usize| -> bool {
            if anc == usize::MAX || node == usize::MAX {
                return false;
            }
            while tree.number[node] > tree.number[anc] {
                let next = tree.idom[node];
                if next == node {
                    return false;
                }
                node = next;
            }
            anc == node
        };
        let lca_pair = |mut x: usize, mut y: usize| -> usize {
            while x != y {
                while tree.number[x] > tree.number[y] {
                    x = tree.idom[x];
                }
                while tree.number[y] > tree.number[x] {
                    y = tree.idom[y];
                }
            }
            x
        };

        let mut groups: FxHashMap<(u32, Vec<V>), Vec<(usize, usize, u32)>> = FxHashMap::default();
        for &b in &tree.order {
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                if let Op::Call(f, ref args) = self.insts[id as usize].op
                    && self.funcs[f as usize].name == target_name
                {
                    groups.entry((f, args.clone())).or_default().push((b, pos, id));
                }
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut removed = vec![false; n_insts];
        let mut hoist_into: Vec<Vec<u32>> = vec![Vec::new(); n_blocks];
        let mut changed = false;

        for ((_, args), occs) in groups {
            if occs.len() < 2 {
                continue;
            }
            let mut lca = occs[0].0;
            for &(b, _, _) in &occs[1..] {
                lca = lca_pair(lca, b);
            }
            // Never hoist above any operand's defining block (SSA dominance invariant).
            let mut operands_ok = true;
            for &a in &args {
                if let V::Inst(oid) = a
                    && !dominates(def_block[oid as usize], lca)
                {
                    operands_ok = false;
                    break;
                }
            }
            if !operands_ok {
                continue;
            }

            if let Some(&(_, _, keep_id)) = occs.iter().filter(|&&(b, _, _)| b == lca).min_by_key(|&&(_, pos, _)| pos) {
                for &(_, _, id) in &occs {
                    if id != keep_id {
                        repl[id as usize] = Some(V::Inst(keep_id));
                        removed[id as usize] = true;
                        changed = true;
                    }
                }
            } else {
                // Never speculatively hoist a dynamic `nonUniformIndex = false`
                // `createHandleFromHeap` out of conditional branches into `lca`:
                // widening the active lane mask violates SM 6.6 wave-uniformity
                // (`WaveReadLaneFirst` / `R2UR` reads lane 0's slot from an
                // inactive branch). Constant-index handles, explicit
                // `nonUniformIndex = true` handles, and `annotateHandle` on an
                // already-dominating handle remain safe to hoist.
                if target_name == "dx.op.createHandleFromHeap" {
                    let index_const = args.get(1).is_some_and(|v| matches!(v, V::Const(_)));
                    let non_uniform = args.get(3).is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                    if !index_const && !non_uniform {
                        continue;
                    }
                }
                // Hoist the first occurrence to the end of `lca`'s body (strictly after
                // all `phis` and `body` definitions in `lca`, and strictly before `lca.term`).
                let keep_id = occs[0].2;
                for &(_, _, id) in &occs {
                    removed[id as usize] = true;
                    if id != keep_id {
                        repl[id as usize] = Some(V::Inst(keep_id));
                    }
                }
                hoist_into[lca].push(keep_id);
                changed = true;
            }
        }

        if !changed {
            return false;
        }

        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                map_operands(&mut self.insts[p as usize].op, |v| resolve(&repl, v));
            }
            self.blocks[b].body.retain(|&id| !removed[id as usize]);
            if !hoist_into[b].is_empty() {
                hoist_into[b].sort_unstable();
                self.blocks[b].body.extend_from_slice(&hoist_into[b]);
            }
            for &id in &self.blocks[b].body {
                map_operands(&mut self.insts[id as usize].op, |v| resolve(&repl, v));
            }
            if let Some(Term::CondBr(c, _, _)) = &mut self.blocks[b].term {
                *c = resolve(&repl, *c);
            }
        }
        true
    }

    /// [`OPT_V3_BITCAST_AND_SELECT_DIET`] (`0x100`): `shl(lshr(x, k), m)` with
    /// `k >= m` is `and(lshr(x, k - m), mask)`, and the redundant `select`
    /// forms (`select(c, x, x)`, an inverted condition, an inner select under
    /// the same condition, `bitcast(select(c, bitcast(a), bitcast(b)))`) fold
    /// here as well, so they no longer depend on `LARP_SHADER_OPT_V2`. Every
    /// rewrite is exact for every 32-bit input.
    fn bitcast_and_select_diet(&mut self) -> bool {
        if !crate::emit::opt_v3_bit(crate::emit::OPT_V3_BITCAST_AND_SELECT_DIET) {
            return false;
        }
        let mut changed = false;
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        uses[s as usize] = uses[s as usize].saturating_add(1);
                    }
                });
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(s) = v {
                        uses[s as usize] = uses[s as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                uses[c as usize] = uses[c as usize].saturating_add(1);
            }
        }
        let ids: Vec<u32> = self.blocks.iter().flat_map(|b| b.body.iter().copied()).collect();
        for id in ids {
            match self.insts[id as usize].op.clone() {
                Op::Select(mut c, mut t, mut f) => {
                    if t == f {
                        repl[id as usize] = Some(t);
                        changed = true;
                        continue;
                    }
                    let mut inner = false;
                    if let V::Inst(ci) = c
                        && let Op::Bin(Bin::Xor, x, y) = self.insts[ci as usize].op
                    {
                        let inverted = if self.int_k(y) == Some((1, 1)) {
                            Some(x)
                        } else if self.int_k(x) == Some((1, 1)) {
                            Some(y)
                        } else {
                            None
                        };
                        if let Some(nc) = inverted {
                            (c, t, f) = (nc, f, t);
                            inner = true;
                        }
                    }
                    while let V::Inst(x) = t
                        && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                        && c2 == c
                    {
                        (t, inner) = (t2, true);
                    }
                    while let V::Inst(x) = f
                        && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                        && c2 == c
                    {
                        (f, inner) = (f2, true);
                    }
                    if t == f {
                        repl[id as usize] = Some(t);
                        changed = true;
                    } else if inner {
                        self.insts[id as usize].op = Op::Select(c, t, f);
                        changed = true;
                    }
                }
                Op::Cast(Cast::Bitcast, x) => {
                    let ty = self.insts[id as usize].ty;
                    if let V::Inst(si) = x
                        && let Op::Select(c, a, b) = self.insts[si as usize].op
                    {
                        let arm = |m: &Module, v: V| -> Option<V> {
                            let V::Inst(k) = v else { return None };
                            match m.insts[k as usize].op {
                                Op::Cast(Cast::Bitcast, inner) if m.type_of(inner) == ty => Some(inner),
                                _ => None,
                            }
                        };
                        if let (Some(fa), Some(fb)) = (arm(self, a), arm(self, b)) {
                            self.insts[id as usize].op = Op::Select(c, fa, fb);
                            changed = true;
                        }
                    }
                }
                Op::Bin(Bin::Shl, a, b) => {
                    let ty = self.insts[id as usize].ty;
                    if self.int_bits(ty) != Some(32) {
                        continue;
                    }
                    let Some((32, m)) = self.int_k(b) else { continue };
                    let V::Inst(li) = a else { continue };
                    if self.insts[li as usize].ty != ty {
                        continue;
                    }
                    let Op::Bin(Bin::LShr, x, kb) = self.insts[li as usize].op else {
                        continue;
                    };
                    let Some((32, k)) = self.int_k(kb) else { continue };
                    if m >= 32 || k >= 32 || k < m {
                        continue;
                    }
                    if m == 0 {
                        repl[id as usize] = Some(a);
                        changed = true;
                        continue;
                    }
                    let mask = !((1u32 << (m as u32)) - 1);
                    let mk = self.i32(mask);
                    if k == m {
                        // `(x >> m) << m` is `x` with its low `m` bits cleared.
                        self.insts[id as usize].op = Op::Bin(Bin::And, x, mk);
                        changed = true;
                    } else if uses[li as usize] == 1 {
                        // The inner shift feeds only this shl: retarget it to
                        // the net shift and keep the mask the shl moved in.
                        let nm = self.i32((k - m) as u32);
                        self.insts[li as usize].op = Op::Bin(Bin::LShr, x, nm);
                        self.insts[id as usize].op = Op::Bin(Bin::And, V::Inst(li), mk);
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        if repl.iter().any(Option::is_some) {
            self.apply_replacement(&repl);
        }
        changed
    }

    /// Rewrites every read of a replaced value, in phis, bodies and branch
    /// conditions, to the value it names.
    fn apply_replacement(&mut self, repl: &[Option<V>]) {
        for b in 0..self.blocks.len() {
            let phis = self.blocks[b].phis.clone();
            for p in phis {
                map_operands(&mut self.insts[p as usize].op, |v| resolve(repl, v));
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            for &id in &body {
                map_operands(&mut self.insts[id as usize].op, |v| resolve(repl, v));
            }
            self.blocks[b].body = body;
            if let Some(Term::CondBr(c, _, _)) = &mut self.blocks[b].term {
                *c = resolve(repl, *c);
            }
        }
    }

    /// [`OPT_V3_BITCAST_AND_SELECT_DIET`] (`0x100`): a `dx.op.rawBufferLoad`
    /// whose every lane is read only to be bitcast to the other 32-bit type is
    /// that type's load. `rawBufferLoad.i32` returns the exact 32 bits
    /// `bitcast(rawBufferLoad.f32)` gives (and back), NaN payloads and `-0.0`
    /// included, so the bitcasts and the float type of the loads go.
    fn fold_typed_raw_loads(&mut self) -> bool {
        if !crate::emit::opt_v3_bit(crate::emit::OPT_V3_BITCAST_AND_SELECT_DIET) {
            return false;
        }
        let mut cands: Vec<(u32, bool)> = Vec::new();
        let mut index: FxHashMap<u32, usize> = FxHashMap::default();
        for blk in &self.blocks {
            for &id in &blk.body {
                let Op::Call(f, args) = &self.insts[id as usize].op else { continue };
                let name = self.funcs[*f as usize].name.as_str();
                let f32_load = name == "dx.op.rawBufferLoad.f32";
                if !f32_load && name != "dx.op.rawBufferLoad.i32" {
                    continue;
                }
                if args.len() != 6 || self.int_k(args[0]) != Some((32, 139)) {
                    continue;
                }
                index.insert(id, cands.len());
                cands.push((id, f32_load));
            }
        }
        if cands.is_empty() {
            return false;
        }

        // Every user of every candidate load.
        let mut load_users: Vec<Vec<u32>> = vec![Vec::new(); cands.len()];
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v
                        && let Some(&c) = index.get(&src)
                    {
                        load_users[c].push(p);
                    }
                });
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && let Some(&c) = index.get(&src)
                    {
                        load_users[c].push(id);
                    }
                });
            }
        }

        // The extracts that read each load; anything else is not foldable.
        let mut parts: Vec<Option<Vec<u32>>> = vec![None; cands.len()];
        let mut extract_of: FxHashMap<u32, u32> = FxHashMap::default();
        for (c, &(load, f32_load)) in cands.iter().enumerate() {
            if load_users[c].is_empty() {
                continue;
            }
            let mut extracts = Vec::with_capacity(load_users[c].len());
            let mut ok = true;
            for &u in &load_users[c] {
                let Op::Extract(V::Inst(base), lane) = self.insts[u as usize].op else {
                    ok = false;
                    break;
                };
                if base != load || lane >= 4 {
                    ok = false;
                    break;
                }
                let lane_ty = self.insts[u as usize].ty;
                if matches!(self.types[lane_ty.0 as usize], TypeDef::Float) != f32_load {
                    ok = false;
                    break;
                }
                extracts.push(u);
            }
            if ok {
                for &u in &extracts {
                    extract_of.insert(u, load);
                }
                parts[c] = Some(extracts);
            }
        }
        if parts.iter().all(Option::is_none) {
            return false;
        }

        // Every user of those extracts: each must be a bitcast to the other type.
        let mut extract_users: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v
                        && extract_of.contains_key(&src)
                    {
                        extract_users.entry(src).or_default().push(p);
                    }
                });
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && extract_of.contains_key(&src)
                    {
                        extract_users.entry(src).or_default().push(id);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term
                && extract_of.contains_key(&c)
            {
                extract_users.entry(c).or_default().push(u32::MAX);
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        for (c, &(load, f32_load)) in cands.iter().enumerate() {
            let Some(extracts) = parts[c].as_ref() else { continue };
            if extracts.is_empty() {
                continue;
            }
            let target_ok = |m: &Module, ty: Ty| -> bool {
                if f32_load {
                    m.int_bits(ty) == Some(32)
                } else {
                    matches!(m.types[ty.0 as usize], TypeDef::Float)
                }
            };
            let mut ok = true;
            for &u in extracts {
                let Some(users) = extract_users.get(&u) else {
                    ok = false;
                    break;
                };
                if users.is_empty() {
                    ok = false;
                    break;
                }
                for &b in users {
                    let bitcast = b != u32::MAX
                        && matches!(
                            &self.insts[b as usize].op,
                            Op::Cast(Cast::Bitcast, V::Inst(src))
                                if *src == u && target_ok(self, self.insts[b as usize].ty)
                        );
                    if !bitcast {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                continue;
            }
            let Some((f, res_ty, lane_ty)) = self.typed_raw_load_variant(f32_load) else {
                continue;
            };
            let V::Func(fid) = f else { continue };
            let Op::Call(_, args) = self.insts[load as usize].op.clone() else { continue };
            self.insts[load as usize].op = Op::Call(fid, args);
            self.insts[load as usize].ty = res_ty;
            for &u in extracts {
                self.insts[u as usize].ty = lane_ty;
                if let Some(users) = extract_users.get(&u) {
                    for &b in users {
                        repl[b as usize] = Some(V::Inst(u));
                    }
                }
            }
            changed = true;
        }
        if changed && repl.iter().any(Option::is_some) {
            self.apply_replacement(&repl);
        }
        changed
    }

    /// The `dx.op.rawBufferLoad` function and result struct of the other
    /// 32-bit type. `None` if a function of that name already has another
    /// signature (the load is then left as it is).
    fn typed_raw_load_variant(&mut self, from_f32: bool) -> Option<(V, Ty, Ty)> {
        let (src_name, target_name) = if from_f32 {
            ("dx.op.rawBufferLoad.f32", "dx.op.rawBufferLoad.i32")
        } else {
            ("dx.op.rawBufferLoad.i32", "dx.op.rawBufferLoad.f32")
        };
        let src = *self.func_ids.get(src_name)?;
        let TypeDef::Func(_, params) = self.types[self.funcs[src as usize].ty.0 as usize].clone() else {
            return None;
        };
        let (lane_ty, res_ty) = if from_f32 {
            let lane = self.int(32);
            let res = self.named_struct("dx.types.ResRet.i32", vec![lane; 5]);
            (lane, res)
        } else {
            let lane = self.float();
            let i32t = self.int(32);
            let res = self.named_struct("dx.types.ResRet.f32", vec![lane, lane, lane, lane, i32t]);
            (lane, res)
        };
        let fty = self.func_ty(res_ty, params);
        if let Some(&id) = self.func_ids.get(target_name) {
            if self.funcs[id as usize].ty != fty {
                return None;
            }
            return Some((V::Func(id), res_ty, lane_ty));
        }
        self.ptr(fty);
        let f = self.function(target_name, fty, Some(Attr::ReadOnly), false);
        Some((f, res_ty, lane_ty))
    }

    /// Coalesces consecutive scalar `dx.op.rawBufferLoad.{f32,i32}` (`mask=1`,
    /// `align=4`, `Extract(_, 0)`-only uses) within store-free segments of a block
    /// into 2-, 3-, or 4-dword vector loads when non-wrapping and dominance hold.
    fn vectorize_raw_loads(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let reached = self.reached();
        let tree = self.dominator_tree();
        let mut infos = vec![IntInfo::UNKNOWN; self.insts.len()];
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                infos[i as usize] = self.compute_int_info(&infos, i);
            }
        }
        let mut total_uses = vec![0u32; self.insts.len()];
        let mut extract0_uses: Vec<Vec<u32>> = vec![Vec::new(); self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        total_uses[src as usize] = total_uses[src as usize].saturating_add(1);
                    }
                });
            }
            for &id in &blk.body {
                let op = &self.insts[id as usize].op;
                if let Op::Extract(V::Inst(src), 0) = *op {
                    total_uses[src as usize] = total_uses[src as usize].saturating_add(1);
                    extract0_uses[src as usize].push(id);
                } else {
                    for_each_operand(op, |v| {
                        if let V::Inst(src) = v {
                            total_uses[src as usize] = total_uses[src as usize].saturating_add(1);
                        }
                    });
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                total_uses[c as usize] = total_uses[c as usize].saturating_add(1);
            }
        }

        #[derive(Clone, Copy)]
        struct Cand {
            id: u32,
            pos: usize,
            off: V,
            const_off: u32,
            is_f32: bool,
        }

        let mut changed = false;
        let mut removed = vec![false; self.insts.len()];
        let reuse = crate::emit::opt_v3_bit(crate::emit::OPT_V3_COALESCE_T252_AND_OVERLAP);
        let mixed_vec = crate::emit::opt_v3_bit(crate::emit::OPT_V3_CLAMP_AND_VEC_LOADS);

        for (b, is_reached) in reached.iter().enumerate() {
            if !*is_reached || self.blocks[b].body.is_empty() {
                continue;
            }
            let body_snapshot = self.blocks[b].body.clone();
            let mut pos_in_block: HashMap<u32, usize> = HashMap::with_capacity(body_snapshot.len());
            for (pos, &id) in body_snapshot.iter().enumerate() {
                pos_in_block.insert(id, pos);
            }

            let mut groups: HashMap<(u32, V, Option<V>, Option<V>), Vec<Cand>> = HashMap::new();
            let mut inserts_after: HashMap<u32, Vec<u32>> = HashMap::new();

            let flush_segment = |module: &mut Module,
                                 groups: &mut HashMap<(u32, V, Option<V>, Option<V>), Vec<Cand>>,
                                 extract0_uses: &mut [Vec<u32>],
                                 inserts_after: &mut HashMap<u32, Vec<u32>>,
                                 pos_in_block: &HashMap<u32, usize>,
                                 removed: &mut [bool],
                                 changed: &mut bool| {
                let mut drained: Vec<_> = groups.drain().collect();
                drained.sort_by_key(|(_, cands)| {
                    cands.iter().map(|c| c.pos).min().unwrap_or(usize::MAX)
                });
                let redirect_uses = |module: &mut Module,
                                     extract0_uses: &mut [Vec<u32>],
                                     inserts_after: &mut HashMap<u32, Vec<u32>>,
                                     old_id: u32,
                                     old_is_f32: bool,
                                     keep_id: u32,
                                     keep_is_f32: bool,
                                     lane: u32,
                                     track_keep: bool| {
                    let uses = std::mem::take(&mut extract0_uses[old_id as usize]);
                    if old_is_f32 == keep_is_f32 {
                        for &ex in &uses {
                            module.insts[ex as usize].op = Op::Extract(V::Inst(keep_id), lane);
                        }
                        if track_keep && lane == 0 && old_id != keep_id {
                            extract0_uses[keep_id as usize].extend(uses);
                        }
                    } else if !uses.is_empty() {
                        let keep_lane_ty = if keep_is_f32 { module.float() } else { module.int(32) };
                        let new_ex = module.insts.len() as u32;
                        module.insts.push(Inst {
                            ty: keep_lane_ty,
                            op: Op::Extract(V::Inst(keep_id), lane),
                            flags: 0,
                        });
                        inserts_after.entry(keep_id).or_default().push(new_ex);
                        if track_keep && lane == 0 && old_id != keep_id {
                            extract0_uses[keep_id as usize].push(new_ex);
                        }
                        for &ex in &uses {
                            module.insts[ex as usize].op = Op::Cast(Cast::Bitcast, V::Inst(new_ex));
                        }
                    }
                };
                for ((_, _, _, base), mut cands) in drained {
                    if cands.len() < 2 {
                        continue;
                    }
                    cands.sort_by_key(|c| (c.const_off, c.pos));
                    if reuse || mixed_vec {
                        // `OPT_V3_COALESCE_T252_AND_OVERLAP` / `OPT_V3_CLAMP_AND_VEC_LOADS`:
                        // two reads of the same dword of the same view in one store-free
                        // segment are one read (bitcasting if `.f32` vs `.i32` differs).
                        let mut kept: Vec<Cand> = Vec::with_capacity(cands.len());
                        for cand in cands.drain(..) {
                            let same = kept.last().filter(|p| p.const_off == cand.const_off).copied();
                            let Some(keep) = same else {
                                kept.push(cand);
                                continue;
                            };
                            redirect_uses(
                                module,
                                extract0_uses,
                                inserts_after,
                                cand.id,
                                cand.is_f32,
                                keep.id,
                                keep.is_f32,
                                0,
                                true,
                            );
                            removed[cand.id as usize] = true;
                            *changed = true;
                        }
                        cands = kept;
                    }
                    cands.dedup_by_key(|c| c.const_off);
                    let mut idx = 0;
                    while idx < cands.len() {
                        let c0 = cands[idx].const_off;
                        if !c0.is_multiple_of(4) {
                            idx += 1;
                            continue;
                        }
                        let mut max_len = 1usize;
                        let limit = 4.min(cands.len() - idx);
                        while max_len < limit {
                            let Some(expect) = c0.checked_add(4 * max_len as u32) else {
                                break;
                            };
                            if cands[idx + max_len].const_off != expect {
                                break;
                            }
                            max_len += 1;
                        }
                        let mut matched = false;
                        for len in (2..=max_len).rev() {
                            let span = 4 * (len as u32 - 1);
                            let no_wrap = match base {
                                None => c0.checked_add(span).is_some_and(|e| e <= 0x7FFF_FFB0),
                                Some(bv) => {
                                    let bi = module.int_info(&infos, bv);
                                    u64::from(bi.max) + u64::from(c0) + u64::from(span)
                                        <= 0x7FFF_FFB0
                                        || {
                                            let tz = bi.zeros.trailing_ones().min(4);
                                            tz >= 3 && {
                                                let align = 1u32 << tz;
                                                (c0 & (align - 1)) + span < align
                                            }
                                        }
                                }
                            };
                            if !no_wrap {
                                continue;
                            }
                            let earliest = *cands[idx..idx + len]
                                .iter()
                                .min_by_key(|c| c.pos)
                                .expect("non-empty");
                            let off0 = cands[idx].off;
                            if let V::Inst(oid) = off0
                                && pos_in_block.get(&oid).is_some_and(|&p| p >= earliest.pos)
                            {
                                continue;
                            }
                            let new_mask = module.i8((1u8 << len) - 1);
                            let earliest_id = earliest.id;
                            if let Op::Call(_, args) = &mut module.insts[earliest_id as usize].op {
                                args[2] = off0;
                                args[4] = new_mask;
                            }
                            for m in 0..len {
                                let old = cands[idx + m];
                                redirect_uses(
                                    module,
                                    extract0_uses,
                                    inserts_after,
                                    old.id,
                                    old.is_f32,
                                    earliest_id,
                                    earliest.is_f32,
                                    m as u32,
                                    false,
                                );
                                if old.id != earliest_id {
                                    removed[old.id as usize] = true;
                                }
                            }
                            *changed = true;
                            idx += len;
                            matched = true;
                            break;
                        }
                        if !matched {
                            idx += 1;
                        }
                    }
                }
            };

            for (pos, &id) in body_snapshot.iter().enumerate() {
                let breaks = self.class(&effects, id) == Effect::Writes
                    && matches!(
                        self.write_domain(id),
                        WriteDomain::Res
                            | WriteDomain::LdsAndRes
                            | WriteDomain::All
                            | WriteDomain::Lanes
                    );
                if breaks {
                    flush_segment(
                        self,
                        &mut groups,
                        &mut extract0_uses,
                        &mut inserts_after,
                        &pos_in_block,
                        &mut removed,
                        &mut changed,
                    );
                    continue;
                }
                let Op::Call(f, ref args) = self.insts[id as usize].op else {
                    continue;
                };
                let fname = self.funcs[f as usize].name.as_str();
                if fname != "dx.op.rawBufferLoad.f32" && fname != "dx.op.rawBufferLoad.i32" {
                    continue;
                }
                let is_f32 = fname == "dx.op.rawBufferLoad.f32";
                if args.len() != 6
                    || total_uses[id as usize] == 0
                    || total_uses[id as usize] as usize != extract0_uses[id as usize].len()
                {
                    continue;
                }
                let is_undef = matches!(
                    args[3],
                    V::Const(ci) if matches!(self.consts[ci as usize].1, Const::Undef)
                );
                if !is_undef
                    || self.int_k(args[4]) != Some((8, 1))
                    || self.int_k(args[5]) != Some((32, 4))
                {
                    continue;
                }
                let handle = args[1];
                let off = args[2];
                let peel_umin = |v: V| -> V {
                    let V::Inst(k) = v else { return v };
                    let Op::Call(cf, ref cargs) = self.insts[k as usize].op else {
                        return v;
                    };
                    if self.funcs[cf as usize].name == "dx.op.binary.i32"
                        && cargs.len() == 3
                        && self.int_k(cargs[0]).is_some_and(|x| x.1 == 40)
                    {
                        if self.int_k(cargs[2]).is_some_and(|(_, x)| {
                            matches!(x as u32, 0x7FFF_FFC0 | 0x7FFF_FFB0)
                        }) {
                            return cargs[1];
                        }
                        if self.int_k(cargs[1]).is_some_and(|(_, x)| {
                            matches!(x as u32, 0x7FFF_FFC0 | 0x7FFF_FFB0)
                        }) {
                            return cargs[2];
                        }
                    }
                    v
                };
                let v = peel_umin(off);
                let (shift, v) = if let V::Inst(k) = v
                    && let Op::Bin(Bin::Add, x, y) = self.insts[k as usize].op
                {
                    if self.is_slot_shifts_val(y) {
                        (Some(y), peel_umin(x))
                    } else if self.is_slot_shifts_val(x) {
                        (Some(x), peel_umin(y))
                    } else {
                        (None, v)
                    }
                } else {
                    (None, v)
                };
                let (base, const_off) = if let Some((32, c)) = self.int_k(v) {
                    (None, c as u32)
                } else if let V::Inst(k) = v {
                    match self.insts[k as usize].op {
                        Op::Bin(Bin::Add, x, y) => {
                            if let Some((32, c)) = self.int_k(y) {
                                (Some(x), c as u32)
                            } else if let Some((32, c)) = self.int_k(x) {
                                (Some(y), c as u32)
                            } else {
                                (Some(v), 0)
                            }
                        }
                        Op::Bin(Bin::Or, x, y) => {
                            if let Some((32, c)) = self.int_k(y)
                                && (self.int_info(&infos, x).zeros & (c as u32)) == (c as u32)
                            {
                                (Some(x), c as u32)
                            } else if let Some((32, c)) = self.int_k(x)
                                && (self.int_info(&infos, y).zeros & (c as u32)) == (c as u32)
                            {
                                (Some(y), c as u32)
                            } else {
                                (Some(v), 0)
                            }
                        }
                        _ => (Some(v), 0),
                    }
                } else {
                    (Some(v), 0)
                };
                let group_f = if mixed_vec { 0u32 } else { f };
                groups
                    .entry((group_f, handle, shift, base))
                    .or_default()
                    .push(Cand {
                        id,
                        pos,
                        off,
                        const_off,
                        is_f32,
                    });
            }
            flush_segment(
                self,
                &mut groups,
                &mut extract0_uses,
                &mut inserts_after,
                &pos_in_block,
                &mut removed,
                &mut changed,
            );
            if inserts_after.is_empty() {
                self.blocks[b].body.retain(|&id| !removed[id as usize]);
            } else {
                let old_body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old_body.len() + inserts_after.len());
                for id in old_body {
                    if !removed[id as usize] {
                        new_body.push(id);
                    }
                    if let Some(extra) = inserts_after.remove(&id) {
                        new_body.extend(extra);
                    }
                }
                self.blocks[b].body = new_body;
            }
        }
        changed
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// [`MERGE`]: a block `B` whose only instruction is its branch into `T`,
    /// where `T` has no other way in, takes `T`'s body and terminator ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â the
    /// two blocks are one, and `LOADS`' within-a-block folding crosses what
    /// the console's lowering left as a chain of single-way blocks.
    ///
    /// Bit-exact: `T`'s instructions run straight after `B`'s in the same
    /// order, nothing moves past anything. `T`'s phis (one way in, from `B`)
    /// keep their single edge and are written with the merged block's; every
    /// successor phi of `T`'s that names `T` as its way in names `B` from now
    /// on, which is the block that ends that way. `T` itself is left with no
    /// terminator, so the writer leaves it out (`Module::write`'s layout).
    fn merge_blocks(&mut self) -> bool {
        let mut changed = false;
        loop {
            let reached = self.reached();
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); self.blocks.len()];
            for b in 0..self.blocks.len() {
                if !reached[b] {
                    continue;
                }
                for &s in successors(self.blocks[b].term).iter() {
                    if reached[s] {
                        preds[s].push(b);
                    }
                }
            }
            let mut merged = None;
            for b in 0..self.blocks.len() {
                if !reached[b] {
                    continue;
                }
                let Some(Term::Br(t)) = self.blocks[b].term else { continue };
                if t == b || t == 0 || !reached[t] {
                    continue;
                }
                // (One way in, from `b`, `t` does not loop to itself, and `t`
                // has no phi: a phi is written before its block's
                // instructions, so one moved up would name a value of `b`'s
                // body that is written after it.)
                if preds[t].len() != 1
                    || preds[t][0] != b
                    || !self.blocks[t].phis.is_empty()
                    || matches!(self.blocks[t].term, Some(Term::Br(u)) if u == t)
                {
                    continue;
                }
                merged = Some((b, t));
                break;
            }
            let Some((b, t)) = merged else { break };
            let term = self.blocks[t].term.expect("a reached block ends");
            let body = std::mem::take(&mut self.blocks[t].body);
            let now = self.blocks.len();
            for &s in successors(Some(term)).iter() {
                if s < now {
                    for &p in &self.blocks[s].phis.clone() {
                        if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                            for edge in incoming.iter_mut() {
                                if edge.1 == t {
                                    edge.1 = b;
                                }
                            }
                        }
                    }
                }
            }
            self.blocks[b].body.extend(body);
            self.blocks[b].term = Some(term);
            self.blocks[t].term = None;
            changed = true;
        }
        changed
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// Retypes `i32` PHI nodes whose only incoming edges and non-PHI uses are
    /// `bitcast f32 <-> i32` (or constant float bit patterns / peer candidates)
    /// directly to `f32`, eliminating loop-edge bitcasts.
    fn retype_float_phis(&mut self) -> bool {
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };

        let n_insts = self.insts.len();
        let mut is_cand = vec![false; n_insts];
        let mut init_cands: Vec<u32> = Vec::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if self.insts[p as usize].ty == i32t
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    is_cand[p as usize] = true;
                    init_cands.push(p);
                }
            }
        }
        if init_cands.is_empty() {
            return false;
        }

        let mut non_phi_users: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_consumers: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_inputs: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for v in inc.iter().map(|&(v, _)| v) {
                        if let V::Inst(src) = v
                            && is_cand[src as usize]
                        {
                            phi_consumers.entry(src).or_default().push(p);
                            if is_cand[p as usize] {
                                phi_inputs.entry(p).or_default().push(src);
                            }
                        }
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && is_cand[src as usize]
                    {
                        non_phi_users.entry(src).or_default().push(id);
                    }
                });
            }
        }

        let is_bitcast_f32_to_i32 = |m: &Self, v: V| -> Option<V> {
            let V::Inst(src) = v else { return None };
            match m.insts[src as usize].op {
                Op::Cast(Cast::Bitcast, f_val) if m.type_of(f_val) == f32t => Some(f_val),
                _ => None,
            }
        };
        let is_bitcast_i32_to_f32 = |m: &Self, uid: u32, pid: u32| -> bool {
            matches!(
                m.insts[uid as usize].op,
                Op::Cast(Cast::Bitcast, V::Inst(src)) if src == pid && m.insts[uid as usize].ty == f32t
            )
        };

        for &p in &init_cands {
            let ok = non_phi_users
                .get(&p)
                .is_none_or(|us| us.iter().all(|&u| is_bitcast_i32_to_f32(self, u, p)));
            if !ok {
                is_cand[p as usize] = false;
            }
        }

        let prune = |m: &Self, is_cand: &mut [bool]| {
            let mut work = std::collections::VecDeque::new();
            let mut in_q = vec![false; n_insts];
            for &p in &init_cands {
                if is_cand[p as usize] {
                    work.push_back(p);
                    in_q[p as usize] = true;
                }
            }
            while let Some(p) = work.pop_front() {
                in_q[p as usize] = false;
                if !is_cand[p as usize] {
                    continue;
                }
                let consumers_ok = phi_consumers
                    .get(&p)
                    .is_none_or(|qs| qs.iter().all(|&q| is_cand[q as usize]));
                let inputs_ok = consumers_ok
                    && match &m.insts[p as usize].op {
                        Op::Phi(inc) => inc.iter().all(|&(v, _)| match v {
                            V::Inst(src) => is_cand[src as usize] || is_bitcast_f32_to_i32(m, v).is_some(),
                            V::Const(c) => match m.consts[c as usize].1 {
                                Const::Int(bits) => {
                                    let b32 = bits as u32;
                                    !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
                                }
                                Const::Undef => true,
                                _ => false,
                            },
                            _ => false,
                        }),
                        _ => false,
                    };
                if !inputs_ok {
                    is_cand[p as usize] = false;
                    for &q in phi_consumers.get(&p).into_iter().flatten() {
                        if is_cand[q as usize] && !in_q[q as usize] {
                            in_q[q as usize] = true;
                            work.push_back(q);
                        }
                    }
                    for &src in phi_inputs.get(&p).into_iter().flatten() {
                        if is_cand[src as usize] && !in_q[src as usize] {
                            in_q[src as usize] = true;
                            work.push_back(src);
                        }
                    }
                }
            }
        };
        prune(self, &mut is_cand);

        let mut reaches_bitcast = vec![false; n_insts];
        let mut rq = std::collections::VecDeque::new();
        for &p in &init_cands {
            if is_cand[p as usize] && !non_phi_users.get(&p).is_none_or(Vec::is_empty) {
                reaches_bitcast[p as usize] = true;
                rq.push_back(p);
            }
        }
        while let Some(q) = rq.pop_front() {
            for &src in phi_inputs.get(&q).into_iter().flatten() {
                if is_cand[src as usize] && !reaches_bitcast[src as usize] {
                    reaches_bitcast[src as usize] = true;
                    rq.push_back(src);
                }
            }
        }
        for &p in &init_cands {
            is_cand[p as usize] &= reaches_bitcast[p as usize];
        }
        prune(self, &mut is_cand);

        let mut cand_list: Vec<u32> = init_cands
            .iter()
            .copied()
            .filter(|&p| is_cand[p as usize])
            .collect();
        if cand_list.is_empty() {
            return false;
        }
        cand_list.sort_unstable();

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        for &p in &cand_list {
            if let Some(users) = non_phi_users.get(&p) {
                for &u in users {
                    repl[u as usize] = Some(V::Inst(p));
                }
            }
        }
        let mut new_phis: Vec<(u32, Vec<(V, usize)>)> = Vec::with_capacity(cand_list.len());
        for &p in &cand_list {
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else {
                continue;
            };
            let mut next_inc = Vec::with_capacity(inc.len());
            for (v, pred_blk) in inc {
                let mapped = match v {
                    V::Inst(src) if is_cand[src as usize] => V::Inst(src),
                    V::Inst(src) => match self.insts[src as usize].op {
                        Op::Cast(Cast::Bitcast, f_val) => resolve(&repl, f_val),
                        _ => unreachable!(),
                    },
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => self.f32(bits as u32),
                        Const::Undef => self.undef(f32t),
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                next_inc.push((mapped, pred_blk));
            }
            new_phis.push((p, next_inc));
        }
        for (p, next_inc) in new_phis {
            self.insts[p as usize].ty = f32t;
            self.insts[p as usize].op = Op::Phi(next_inc);
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    /// A module with a `main` body, a buffer read and a buffer store function: the
    /// harness of #3883's phi/select tests.
    pub(super) struct Kit {
        pub(super) m: Module,
        pub(super) b: usize,
        pub(super) reads: V,
        pub(super) writes: V,
    }

    pub(super) fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    /// The store calls of block `b`, their arguments.
    #[allow(dead_code)]
    pub(super) fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => Some(args.clone()),
                _ => None,
            })
            .collect()
    }

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => RefKey::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => RefKey::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, duplicate Calls/Geps)
        // plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y), flags: 0 });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y), flags: 0 });
                    // Non-commutative int Sub
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y), flags: 0 });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]), flags: 0 });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]), flags: 0 });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]), flags: 0 });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4), flags: 0 });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]), flags: 0 });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]), flags: 0 });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]), flags: 0 });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]), flags: 0 });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]), flags: 0 });
        }

        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, &types, idx);
                match (set.get_or_insert(&insts, &types, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    #[test]
    fn elide_masked_selects_and_strict_purity_guards() {
        use crate::emit::shader::Shader;

        // Build a shader with predicate `c` (and optional sub-condition `c2 = c & p`)
        // and return the surviving `Op::Select` count after `optimise(passes)`.
        let run_case = |passes: u32, case: u8| -> usize {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k1 = s.m.i32(1);
            let k2 = s.m.i32(2);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let h_in = s.root_srv_handle(0);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let m15 = s.m.i8(15);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let x = s.m.extract(b, r, 0);
            let y = s.m.extract(b, r, 1);
            let old1 = s.m.extract(b, r, 2);
            let old2 = s.m.extract(b, r, 3);
            let xi = s.m.cast(b, Cast::Bitcast, x, i32t);
            let yi = s.m.cast(b, Cast::Bitcast, y, i32t);
            let old1i = s.m.cast(b, Cast::Bitcast, old1, i32t);
            let c = s.m.cmp(b, pred::NE, xi, k0);
            let p = s.m.cmp(b, pred::NE, yi, k1);
            let c2 = s.m.bin(b, Bin::And, c, p);
            let u = s.root_uav_handle(0);

            if case == 4 {
                // Negative 4: Phi consuming `s1` across blocks must not elide `s1`.
                let s1 = s.m.select(b, c, x, old1);
                let b_then = s.m.new_block();
                let b_else = s.m.new_block();
                let b_join = s.m.new_block();
                s.m.terminate(b, Term::CondBr(p, b_then, b_else));
                s.m.terminate(b_then, Term::Br(b_join));
                s.m.terminate(b_else, Term::Br(b_join));
                let ph = s.m.phi(b_join, f32t);
                s.m.set_phi(ph, vec![(s1, b_then), (y, b_else)]);
                let out = s.m.select(b_join, c, ph, old2);
                let _ = s.op(
                    b_join,
                    "rawBufferStore.f32",
                    Attr::NoUnwind,
                    s.t.void,
                    140,
                    &[u, k0, iu, out, fu, fu, fu, m1, k4],
                );
                s.m.terminate(b_join, Term::Ret);
                s.m.optimise(passes);
                return s
                    .m
                    .blocks
                    .iter()
                    .flat_map(|blk| &blk.body)
                    .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                    .count();
            }

            let out = match case {
                // Positive 0: 3-step chain `s1 -> fadd -> s2 -> fmad -> s3`:
                // `s1` and `s2` are dead when `c == false`; only final `s3` survives.
                0 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    let s2 = s.m.select(b, c, sum, old2);
                    let mad = s.op(b, "tertiary.f32", Attr::ReadNone, f32t, 46, &[s2, s1, x]);
                    s.m.select(b, c, mad, old1)
                }
                // Positive 1: Sub-condition `c2 = c & p` absorbs `s1 = select(c, ...)`.
                1 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, x);
                    s.m.select(b, c2, sum, old2)
                }
                // Negative 2: Boolean `and(c, fcmp(s1, y))` is NOT a poison barrier in LLVM IR
                // (`and(false, poison) == poison`), so `s1 = select(c, ...)` must be preserved.
                2 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let cmp = s.m.cmp(b, pred::OGT, s1, y);
                    let masked_cmp = s.m.bin(b, Bin::And, c, cmp);
                    s.m.select(b, masked_cmp, x, old2)
                }
                // Negative 3: Quad derivative `DerivCoarseX` (opcode 83) reads neighbor lanes -> keep `s1`.
                3 => {
                    let s1 = s.m.select(b, c, x, old1);
                    let ddx = s.op(b, "unary.f32", Attr::ReadNone, f32t, 83, &[s1]);
                    s.m.select(b, c, ddx, old2)
                }
                // Negative 5: `WaveReadLaneFirst` (opcode 118) reads cross-lane -> keep `s1`.
                5 => {
                    let s1 = s.m.select(b, c, xi, old1i);
                    let w1 = s.op(b, "waveReadLaneFirst.i32", Attr::ReadNone, i32t, 118, &[s1]);
                    let wf = s.m.cast(b, Cast::Bitcast, w1, f32t);
                    s.m.select(b, c, wf, old2)
                }
                // Negative 6: Memory load using `s1` as offset -> keep `s1`.
                6 => {
                    let s1 = s.m.select(b, c, xi, old1i);
                    let ld = s.op(
                        b,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        s.t.res_ret,
                        139,
                        &[h_in, s1, iu, m1, k4],
                    );
                    let lv = s.m.extract(b, ld, 0);
                    s.m.select(b, c, lv, old2)
                }
                // Negative 7: `s1` used in false arm of unrelated select `select(p, sum, s1)` -> keep `s1`.
                7 => {
                    let prod = s.m.bin(b, Bin::Mul, x, y);
                    let s1 = s.m.select(b, c, prod, old1);
                    let sum = s.m.bin(b, Bin::Add, s1, y);
                    s.m.select(b, p, sum, s1)
                }
                // Negative 8: Integer `UDiv` (div-by-0 hazard) -> keep `s1`.
                8 => {
                    let nz = s.m.bin(b, Bin::Or, old1i, k2);
                    let s1 = s.m.select(b, c, xi, nz);
                    let q = s.m.bin(b, Bin::UDiv, yi, s1);
                    let qf = s.m.cast(b, Cast::Bitcast, q, f32t);
                    s.m.select(b, c, qf, old2)
                }
                // Negative 9: Non-constant shift amount (shift >= width poison hazard) -> keep `s1`.
                9 => {
                    let s1 = s.m.select(b, c, xi, k1);
                    let sh = s.m.bin(b, Bin::Shl, yi, s1);
                    let sf = s.m.cast(b, Cast::Bitcast, sh, f32t);
                    s.m.select(b, c, sf, old2)
                }
                // Negative 10: Float-to-int cast `FpToSi` (out-of-range poison hazard) -> keep `s1`.
                10 => {
                    let s1 = s.m.select(b, c, x, old1);
                    let ci = s.m.cast(b, Cast::FpToSi, s1, i32t);
                    let cf = s.m.cast(b, Cast::Bitcast, ci, f32t);
                    s.m.select(b, c, cf, old2)
                }
                // Negative 11: Stronger inner predicate `c2 = c & p` under weaker
                // outer `select(c, inner, old2)`. When `c=true, p=false`, `out`
                // observes `inner`'s false arm `old1`, so `inner` must NOT be
                // replaced with `x`.
                _ => {
                    let inner = s.m.select(b, c2, x, old1);
                    s.m.select(b, c, inner, old2)
                }
            };
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, out, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);
            s.m.optimise(passes);
            s.m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count()
        };

        assert_eq!(run_case(FOLD | DEAD, 0), 1, "3-step chain must drop 2 inner masked selects");
        assert_eq!(run_case(FOLD | DEAD, 1), 1, "conjunction sub-condition c2 = c & p must drop inner select");
        assert_eq!(run_case(FOLD | DEAD, 2), 2, "boolean and(c, cmp(s1)) is not a poison barrier and must preserve inner select");
        assert_eq!(run_case(FOLD | DEAD, 3), 2, "DerivCoarseX (quad cross-lane) must preserve inner select");
        assert_eq!(run_case(FOLD | DEAD, 4), 2, "Phi across blocks must preserve inner select");
        assert_eq!(run_case(FOLD | DEAD, 5), 2, "WaveReadLaneFirst must preserve inner select");
        assert_eq!(run_case(FOLD | DEAD, 6), 2, "rawBufferLoad address must preserve inner select");
        assert_eq!(run_case(FOLD | DEAD, 7), 2, "false-arm escape must preserve inner select");
        assert_eq!(run_case(FOLD | DEAD, 8), 2, "integer UDiv must preserve inner select");
        assert_eq!(run_case(FOLD | DEAD, 9), 2, "dynamic shift must preserve inner select");
        assert_eq!(run_case(FOLD | DEAD, 10), 2, "FpToSi must preserve inner select");
        assert_eq!(
            run_case(FOLD | DEAD, 11),
            2,
            "stronger inner select(c & p, x, old1) under weaker outer select(c, inner, old2) must be preserved"
        );
        assert_eq!(run_case(DEAD, 0), 3, "optimise without FOLD must leave masked selects untouched");
    }

    #[test]
    fn elide_masked_selects_linear_work_on_long_chains() {
        use crate::emit::shader::Shader;

        // 1) Interleaved 2N select chain (`c0..c(N-1), c0..c(N-1)`), where each
        //    select consumes the previous select on its true arm and only the
        //    final result escapes. Without a per-block walk budget, each of the
        //    N predicates walks >= N nodes back to its earlier select -> O(N^2).
        let run_interleaved = |n: usize| -> (ElideSelectStats, usize, Vec<u8>) {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let mut cur = s.m.extract(b, r, 0);
            let fallback = s.m.extract(b, r, 1);
            let xf = s.m.extract(b, r, 2);
            let xi = s.m.cast(b, Cast::Bitcast, xf, i32t);

            let mut conds = Vec::with_capacity(n);
            for i in 0..n {
                let ki = s.m.i32(i as u32);
                conds.push(s.m.cmp(b, pred::NE, xi, ki));
            }
            let mut first_half = Vec::with_capacity(n);
            for &c in &conds {
                cur = s.m.select(b, c, cur, fallback);
                first_half.push(cur);
            }
            let mut second_half = Vec::with_capacity(n);
            for &c in &conds {
                cur = s.m.select(b, c, cur, fallback);
                second_half.push(cur);
            }
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);

            // Snapshot original operands of all selects so we verify that once
            // budget is exhausted at some predicate `k`, `first_half[k]` and
            // every subsequent predicate keep their original operands intact.
            let select_args = |m: &Module, id: usize| -> (V, V, V) {
                match m.insts[id].op {
                    Op::Select(c, t, f) => (c, t, f),
                    _ => unreachable!(),
                }
            };
            let first_ids: Vec<usize> = first_half
                .iter()
                .map(|&v| match v {
                    V::Inst(id) => id as usize,
                    _ => unreachable!(),
                })
                .collect();
            let orig_first: Vec<(V, V, V)> = first_ids
                .iter()
                .map(|&id| select_args(&s.m, id))
                .collect();
            let tail_snapshot: Vec<(usize, (V, V, V))> = second_half[n - 8..]
                .iter()
                .map(|&v| {
                    let V::Inst(id) = v else { unreachable!() };
                    (id as usize, select_args(&s.m, id as usize))
                })
                .collect();

            let stats = s.m.elide_masked_selects_inner();
            // Every predicate past the exhausted point must keep its select
            // unreplaced (so the next select in `first_half` still references
            // its original `t` operand) and the tail selects must stay intact.
            let mut saw_unreplaced = false;
            for idx in 0..n - 1 {
                let next_id = first_ids[idx + 1];
                let expected_t = first_half[idx];
                let next_still_uses_cur = select_args(&s.m, next_id).1 == expected_t;
                if next_still_uses_cur {
                    saw_unreplaced = true;
                } else {
                    assert!(
                        !saw_unreplaced,
                        "predicate {idx} after budget exhaustion must not be rewritten"
                    );
                }
            }
            assert!(saw_unreplaced, "exhausted chain must leave a suffix of selects unreplaced");
            for idx in (n - 8)..n {
                assert_eq!(
                    select_args(&s.m, first_ids[idx]), orig_first[idx],
                    "budget-exhausted first-half select {idx} must keep original operands"
                );
            }
            for &(id, orig_args) in &tail_snapshot {
                assert_eq!(
                    select_args(&s.m, id), orig_args,
                    "budget-exhausted second-half select must keep original operands"
                );
            }
            s.m.drop_dead();
            let remaining_selects = s
                .m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            // Full pipeline must remain bounded and emit bitcode with valid magic.
            s.m.optimise(ALL);
            s.m.single_latches();
            let bc = s.m.write();
            (stats, remaining_selects, bc)
        };

        let (st_i128, rem_i128, _) = run_interleaved(128);
        let (st_i256, rem_i256, _) = run_interleaved(256);
        let (st_i512, rem_i512, bc_i512) = run_interleaved(512);
        assert_eq!(st_i128.budget_exhausted_blocks, 1, "N=128 interleaved chain must hit per-block walk budget");
        assert_eq!(st_i256.budget_exhausted_blocks, 1, "N=256 interleaved chain must hit per-block walk budget");
        assert_eq!(st_i512.budget_exhausted_blocks, 1, "N=512 interleaved chain must hit per-block walk budget");
        // Doubling N must scale walk_steps linearly (~2x), never quadratically (~4x).
        assert!(
            st_i256.walk_steps * 10 <= st_i128.walk_steps * 22,
            "interleaved walk_steps grew super-linearly from 128 to 256: {} -> {}",
            st_i128.walk_steps,
            st_i256.walk_steps,
        );
        assert!(
            st_i512.walk_steps * 10 <= st_i256.walk_steps * 22,
            "interleaved walk_steps grew super-linearly from 256 to 512: {} -> {}",
            st_i256.walk_steps,
            st_i512.walk_steps,
        );
        // When the walk budget is exhausted, remaining selects must stay intact.
        assert!(rem_i128 > 128 && rem_i256 > 256 && rem_i512 > 512);
        assert!(bc_i512.starts_with(b"BC\xC0\xDE"));

        // 2) Monotonically strengthening predicate chain (`c[i+1] = c[i] & p[i]`),
        //    where every select except the final sink is replaced in one round.
        //    Path-compressed resolution must take exactly 1 step per replacement
        //    (O(N), not O(N^2)) and collapse the entire chain to 1 sink select.
        let run_strengthening = |n: usize| -> (ElideSelectStats, usize, Vec<u8>) {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let b = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let init = s.m.extract(b, r, 0);
            let fallback = s.m.extract(b, r, 1);
            let xf = s.m.extract(b, r, 2);
            let xi = s.m.cast(b, Cast::Bitcast, xf, i32t);

            let mut cond = s.m.cmp(b, pred::NE, xi, k0);
            let mut cur = s.m.select(b, cond, init, fallback);
            for i in 1..n {
                let ki = s.m.i32(i as u32);
                let p = s.m.cmp(b, pred::NE, xi, ki);
                cond = s.m.bin(b, Bin::And, cond, p);
                cur = s.m.select(b, cond, cur, fallback);
            }
            let _ = s.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(b, Term::Ret);

            let stats = s.m.elide_masked_selects_inner();
            s.m.drop_dead();
            let remaining_selects = s
                .m
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Select(..)))
                .count();
            // Final surviving select must read `init` directly on its true arm.
            let sink = s
                .m
                .blocks
                .iter()
                .rev()
                .flat_map(|blk| blk.body.iter().rev())
                .find_map(|&id| match s.m.insts[id as usize].op {
                    Op::Select(_, t, _) => Some(t),
                    _ => None,
                })
                .expect("final sink select must remain");
            assert_eq!(sink, init, "flattened replacement chain must point directly to initial value");
            s.m.single_latches();
            let bc = s.m.write();
            (stats, remaining_selects, bc)
        };

        let (st_s128, rem_s128, _) = run_strengthening(128);
        let (st_s256, rem_s256, _) = run_strengthening(256);
        let (st_s512, rem_s512, bc_s512) = run_strengthening(512);
        assert_eq!(rem_s128, 1);
        assert_eq!(rem_s256, 1);
        assert_eq!(rem_s512, 1);
        assert_eq!(st_s128.budget_exhausted_blocks, 0);
        assert_eq!(st_s256.budget_exhausted_blocks, 0);
        assert_eq!(st_s512.budget_exhausted_blocks, 0);
        // Each replacement entry is traversed at most once during path compression.
        assert_eq!(st_s128.resolve_steps, 127);
        assert_eq!(st_s256.resolve_steps, 255);
        assert_eq!(st_s512.resolve_steps, 511);
        assert!(
            st_s256.walk_steps * 10 <= st_s128.walk_steps * 22,
            "strengthening walk_steps grew super-linearly from 128 to 256: {} -> {}",
            st_s128.walk_steps,
            st_s256.walk_steps,
        );
        assert!(
            st_s512.walk_steps * 10 <= st_s256.walk_steps * 22,
            "strengthening walk_steps grew super-linearly from 256 to 512: {} -> {}",
            st_s256.walk_steps,
            st_s512.walk_steps,
        );
        assert!(bc_s512.starts_with(b"BC\xC0\xDE"));

        // 3) Multi-block chain with N entry-defined predicates and 1 select per
        //    block across N reachable blocks. With flat instruction-indexed
        //    per-block grouping (zero hashing), no hash-bucket collision path
        //    exists and no walks are even triggered.
        let run_multi_block = |n: usize| -> ElideSelectStats {
            let mut s = Shader::new(true);
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let entry = s.entry;
            let k0 = s.m.i32(0);
            let k4 = s.m.i32(4);
            let m1 = s.m.i8(1);
            let m15 = s.m.i8(15);
            let iu = s.m.undef(i32t);
            let fu = s.m.undef(f32t);
            let h_in = s.root_srv_handle(0);
            let u = s.root_uav_handle(0);
            let r = s.op(
                entry,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_in, k0, iu, m15, k4],
            );
            let mut cur = s.m.extract(entry, r, 0);
            let fallback = s.m.extract(entry, r, 1);
            let xf = s.m.extract(entry, r, 2);
            let xi = s.m.cast(entry, Cast::Bitcast, xf, i32t);
            let mut conds = Vec::with_capacity(n);
            for i in 0..n {
                let ki = s.m.i32(i as u32);
                conds.push(s.m.cmp(entry, pred::NE, xi, ki));
            }
            let mut prev_blk = entry;
            for &c in &conds {
                let blk = s.m.new_block();
                s.m.terminate(prev_blk, Term::Br(blk));
                cur = s.m.select(blk, c, cur, fallback);
                prev_blk = blk;
            }
            let _ = s.op(
                prev_blk,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[u, k0, iu, cur, fu, fu, fu, m1, k4],
            );
            s.m.terminate(prev_blk, Term::Ret);
            s.m.elide_masked_selects_inner()
        };
        let st_mb512 = run_multi_block(512);
        assert!(!st_mb512.changed);
        assert_eq!(st_mb512.walk_steps, 0);
        assert_eq!(st_mb512.resolve_steps, 0);
        assert_eq!(st_mb512.budget_exhausted_blocks, 0);
    }

    #[test]
    fn split_i64_pair_eq_and_non_pair_guards() {
        let run = |passes: u32, case: u8| -> (usize, usize, bool) {
            let mut m = Module::default();
            let (void, i32t, i64t) = (m.void(), m.int(32), m.int(64));
            let in_ty = m.func_ty(i32t, vec![i32t]);
            m.ptr(in_ty);
            let src = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
            let sink_ty = m.func_ty(void, vec![i32t]);
            m.ptr(sink_ty);
            let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let b = m.new_block();
            let (k0, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let sh32 = m.k(i64t, 64, 32);
            let lo1 = m.call(b, src, vec![k0]);
            let hi1 = m.call(b, src, vec![k1]);
            let lo2 = m.call(b, src, vec![k2]);
            let hi2 = m.call(b, src, vec![k3]);

            let pack = |m: &mut Module, lo: V, hi: V, op: Bin, flip: bool| -> V {
                let zhi = m.cast(b, Cast::ZExt, hi, i64t);
                let shi = m.bin(b, Bin::Shl, zhi, sh32);
                let zlo = m.cast(b, Cast::ZExt, lo, i64t);
                if flip {
                    m.bin(b, op, shi, zlo)
                } else {
                    m.bin(b, op, zlo, shi)
                }
            };

            let cmp = match case {
                // Positive 0: waterfall `icmp eq i64 (or (zext lo1) (shl (zext hi1) 32)), (or ...)`
                0 => {
                    let p1 = pack(&mut m, lo1, hi1, Bin::Or, false);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, true);
                    m.cmp(b, pred::EQ, p1, p2)
                }
                // Positive 1: `icmp ne i64 (add ...)`, 64-bit constant
                1 => {
                    let p1 = pack(&mut m, lo1, hi1, Bin::Add, false);
                    let k64 = m.k(i64t, 64, 0x1234_5678_9abc_def0u64);
                    m.cmp(b, pred::NE, p1, k64)
                }
                // Positive 2: `icmp eq i64 (zext lo1), (zext lo2)` (matching high=0 -> 1 i32 cmp)
                2 => {
                    let z1 = m.cast(b, Cast::ZExt, lo1, i64t);
                    let z2 = m.cast(b, Cast::ZExt, lo2, i64t);
                    m.cmp(b, pred::EQ, z1, z2)
                }
                // Positive 3: `icmp ne i64 (shl (zext hi1) 32), (shl (zext hi2) 32)` (matching low=0 -> 1 i32 cmp)
                3 => {
                    let z1 = m.cast(b, Cast::ZExt, hi1, i64t);
                    let s1 = m.bin(b, Bin::Shl, z1, sh32);
                    let z2 = m.cast(b, Cast::ZExt, hi2, i64t);
                    let s2 = m.bin(b, Bin::Shl, z2, sh32);
                    m.cmp(b, pred::NE, s1, s2)
                }
                // Positive 4: half-constant packs `(shl (zext hi1) 32) | k_lo` vs `(zext lo2) + k_hi`
                4 => {
                    let zhi = m.cast(b, Cast::ZExt, hi1, i64t);
                    let shi = m.bin(b, Bin::Shl, zhi, sh32);
                    let klo = m.k(i64t, 64, 0x0000_0000_0000_0042u64);
                    let p1 = m.bin(b, Bin::Or, shi, klo);
                    let zlo = m.cast(b, Cast::ZExt, lo2, i64t);
                    let khi = m.k(i64t, 64, 0xabcd_0000_0000_0000u64);
                    let p2 = m.bin(b, Bin::Add, zlo, khi);
                    m.cmp(b, pred::EQ, p1, p2)
                }
                // Negative 5: relational `icmp ult i64` -> MUST keep i64
                5 => {
                    let p1 = pack(&mut m, lo1, hi1, Bin::Or, false);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::IULT, p1, p2)
                }
                // Negative 6: true 64-bit `mul i64` -> MUST keep i64
                6 => {
                    let z1 = m.cast(b, Cast::ZExt, lo1, i64t);
                    let z2 = m.cast(b, Cast::ZExt, hi1, i64t);
                    let prod = m.bin(b, Bin::Mul, z1, z2);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::EQ, prod, p2)
                }
                // Negative 7: overlapping-bit `add (zext lo1), k_with_low_bits` can carry into bit 32 -> MUST keep i64
                7 => {
                    let zlo = m.cast(b, Cast::ZExt, lo1, i64t);
                    let k_overlap = m.k(i64t, 64, 0x0000_0001_0000_0001u64);
                    let sum = m.bin(b, Bin::Add, zlo, k_overlap);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::EQ, sum, p2)
                }
                // Negative 8: sign-extended `sext i32 -> i64` (high 32 bits depend on sign bit) -> MUST keep i64
                8 => {
                    let s1 = m.cast(b, Cast::SExt, lo1, i64t);
                    let z2 = m.cast(b, Cast::ZExt, lo2, i64t);
                    m.cmp(b, pred::EQ, s1, z2)
                }
                // Negative 9: non-32 shift `(shl (zext hi1) 31)` -> MUST keep i64
                _ => {
                    let sh31 = m.k(i64t, 64, 31);
                    let zhi = m.cast(b, Cast::ZExt, hi1, i64t);
                    let shi = m.bin(b, Bin::Shl, zhi, sh31);
                    let zlo = m.cast(b, Cast::ZExt, lo1, i64t);
                    let p1 = m.bin(b, Bin::Or, zlo, shi);
                    let p2 = pack(&mut m, lo2, hi2, Bin::Or, false);
                    m.cmp(b, pred::EQ, p1, p2)
                }
            };
            let out = m.select(b, cmp, k1, k0);
            m.call(b, sink, vec![out]);
            m.terminate(b, Term::Ret);
            m.optimise(passes);

            let i64_insts = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    let inst = &m.insts[id as usize];
                    m.int_bits(inst.ty) == Some(64)
                        || matches!(inst.op, Op::Cmp(_, a, _) if m.int_bits(m.type_of(a)) == Some(64))
                })
                .count();
            let i32_cmps = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(m.insts[id as usize].op, Op::Cmp(_, a, _) if m.int_bits(m.type_of(a)) == Some(32))
                })
                .count();
            (i64_insts, i32_cmps, m.usage().int64)
        };

        assert_eq!(run(FOLD | DEAD, 0), (0, 2, false), "packed i64 eq must split into 2 i32 cmps + 0 i64 ops");
        assert_eq!(run(FOLD | DEAD, 1), (0, 2, false), "packed i64 ne const must split into 2 i32 cmps + 0 i64 ops");
        assert_eq!(run(FOLD | DEAD, 2), (0, 1, false), "zext-only i64 eq must collapse to 1 i32 cmp + 0 i64 ops");
        assert_eq!(run(FOLD | DEAD, 3), (0, 1, false), "shl32-only i64 ne must collapse to 1 i32 cmp + 0 i64 ops");
        assert_eq!(run(FOLD | DEAD, 4), (0, 2, false), "half-constant packed eq must split into 2 i32 cmps + 0 i64 ops");
        assert!(run(FOLD | DEAD, 5).0 > 0, "relational icmp ult i64 must stay i64");
        assert!(run(FOLD | DEAD, 6).0 > 0, "true i64 mul comparison must stay i64");
        assert!(run(FOLD | DEAD, 7).0 > 0, "carry-capable add must stay i64");
        assert!(run(FOLD | DEAD, 8).0 > 0, "sext i32 -> i64 must stay i64");
        assert!(run(FOLD | DEAD, 9).0 > 0, "non-32 shift must stay i64");
        assert!(run(DEAD, 0).0 > 0, "optimise without FOLD must leave i64 eq untouched");
    }

    /// `LARP_SHADER_ELIDE_SELECTS` and `LARP_SHADER_SPLIT_I64_CMP` for one
    /// test: both on, or both off, put back on drop.
    struct StructuralSwitches {
        elide: Option<bool>,
        split: Option<bool>,
    }

    impl StructuralSwitches {
        fn set(elide: bool, split: bool) -> Self {
            Self {
                elide: crate::emit::TEST_ELIDE_SELECTS.replace(Some(elide)),
                split: crate::emit::TEST_SPLIT_I64_CMP.replace(Some(split)),
            }
        }
    }

    impl Drop for StructuralSwitches {
        fn drop(&mut self) {
            crate::emit::TEST_ELIDE_SELECTS.set(self.elide);
            crate::emit::TEST_SPLIT_I64_CMP.set(self.split);
        }
    }

    /// A chain of masked selects the elision collapses: three selects under
    /// the same predicate, `s1` and `s2` dead when it is false.
    fn masked_select_chain() -> crate::emit::shader::Shader {
        use crate::emit::shader::Shader;

        let mut s = Shader::new(true);
        let (i32t, f32t) = (s.t.i32, s.t.f32);
        let b = s.entry;
        let (k0, k4) = (s.m.i32(0), s.m.i32(4));
        let m1 = s.m.i8(1);
        let m15 = s.m.i8(15);
        let h_in = s.root_srv_handle(0);
        let iu = s.m.undef(i32t);
        let fu = s.m.undef(f32t);
        let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h_in, k0, iu, m15, k4]);
        let x = s.m.extract(b, r, 0);
        let y = s.m.extract(b, r, 1);
        let old = s.m.extract(b, r, 2);
        let xi = s.m.cast(b, Cast::Bitcast, x, i32t);
        let c = s.m.cmp(b, pred::NE, xi, k0);
        let prod = s.m.bin(b, Bin::Mul, x, y);
        let s1 = s.m.select(b, c, prod, old);
        let sum = s.m.bin(b, Bin::Add, s1, y);
        let s2 = s.m.select(b, c, sum, old);
        let out = s.m.select(b, c, s2, old);
        let u = s.root_uav_handle(0);
        s.op(b, "rawBufferStore.f32", Attr::NoUnwind, s.t.void, 140, &[u, k0, iu, out, fu, fu, fu, m1, k4]);
        s.m.terminate(b, Term::Ret);
        s
    }

    /// A packed 32-bit pair equality the split turns into two i32 comparisons:
    /// `icmp eq i64 (or (zext lo1) (shl (zext hi1) 32)), (or ...)`.
    fn packed_pair_eq() -> Module {
        let mut m = Module::default();
        let (void, i32t, i64t) = (m.void(), m.int(32), m.int(64));
        let in_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(in_ty);
        let src = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.func_ty(void, vec![i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.storeOutput.i32", sink_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b = m.new_block();
        let (k0, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
        let sh32 = m.k(i64t, 64, 32);
        let lo1 = m.call(b, src, vec![k0]);
        let hi1 = m.call(b, src, vec![k1]);
        let lo2 = m.call(b, src, vec![k2]);
        let hi2 = m.call(b, src, vec![k3]);
        let pack = |m: &mut Module, lo: V, hi: V| -> V {
            let zhi = m.cast(b, Cast::ZExt, hi, i64t);
            let shi = m.bin(b, Bin::Shl, zhi, sh32);
            let zlo = m.cast(b, Cast::ZExt, lo, i64t);
            m.bin(b, Bin::Or, zlo, shi)
        };
        let p1 = pack(&mut m, lo1, hi1);
        let p2 = pack(&mut m, lo2, hi2);
        let cmp = m.cmp(b, pred::EQ, p1, p2);
        let out = m.select(b, cmp, k1, k0);
        m.call(b, sink, vec![out]);
        m.terminate(b, Term::Ret);
        m
    }

    /// 64-bit comparisons in the module: the ones the split leaves alone.
    fn i64_cmps(m: &Module) -> usize {
        m.insts
            .iter()
            .filter(|inst| matches!(inst.op, Op::Cmp(_, a, _) if m.int_bits(m.type_of(a)) == Some(64)))
            .count()
    }

    #[test]
    fn structural_passes_stop_where_their_switches_say() {
        // The cases these switches cover do fire: the elision finds the chain's
        // dead selects, and the split finds the packed comparison.
        assert!(masked_select_chain().m.elide_masked_selects_inner().changed);
        assert_eq!(i64_cmps(&packed_pair_eq()), 1);

        // On (the default): both run.
        let mut elided = masked_select_chain();
        assert!(elided.m.elide_masked_selects());
        let mut split = packed_pair_eq();
        assert!(split.split_i64_pair_eq());
        assert_eq!(i64_cmps(&split), 0);

        // Off: neither reaches the module, so each can be left out of an A/B.
        let _off = StructuralSwitches::set(false, false);
        let mut elided = masked_select_chain();
        assert!(!elided.m.elide_masked_selects());
        let mut split = packed_pair_eq();
        assert!(!split.split_i64_pair_eq());
        assert_eq!(i64_cmps(&split), 1);
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }
}
#[cfg(test)]
mod merge_tests {
    use super::*;

    /// A module of `blocks` blocks whose `b`th ends as the closure says.
    fn chain(terms: &[Term]) -> Module {
        let mut m = Module::default();
        let b: Vec<usize> = (0..terms.len()).map(|_| m.new_block()).collect();
        for (i, &t) in terms.iter().enumerate() {
            let next = match t {
                Term::Br(j) => Term::Br(b[j]),
                Term::CondBr(c, j, k) => Term::CondBr(c, b[j], b[k]),
                Term::Ret => Term::Ret,
            };
            m.terminate(b[i], next);
        }
        m
    }

    /// A block no other way reaches is one with the block before it: its
    /// body moves up, its terminator is the merged block's, and it is left
    /// without one (so it is not written).
    #[test]
    fn a_single_way_block_becomes_one_with_the_block_before_it() {
        let mut m = Module::default();
        let b0 = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();
        let c = m.i32(7);
        m.bin(b1, Bin::Add, c, c);
        m.terminate(b0, Term::Br(b1));
        m.terminate(b1, Term::Br(b2));
        m.terminate(b2, Term::Ret);
        assert!(m.merge_blocks());
        assert!(matches!(m.blocks[b0].term, Some(Term::Ret)), "b0 took b2's end");
        assert!(m.blocks[b1].term.is_none(), "b1 was taken in");
        assert!(m.blocks[b2].term.is_none(), "b2 too");
        assert_eq!(m.blocks[b0].body.len(), 1, "b1's instruction is b0's now");
    }

    /// A join two ways reach is not merged, and neither is a loop header: a
    /// block is only taken in when it has exactly one way in.
    #[test]
    fn a_join_and_a_loop_header_keep_their_blocks() {
        let mut m = Module::default();
        let b0 = m.new_block();
        let c = m.bool(true);
        let then = m.new_block();
        let other = m.new_block();
        let join = m.new_block();
        m.terminate(b0, Term::CondBr(c, then, other));
        m.terminate(then, Term::Br(join));
        m.terminate(other, Term::Br(join));
        m.terminate(join, Term::Ret);
        // (`then` and `other` each have one way in but branch into the join,
        // which has two; the entry has none.)
        assert!(!m.merge_blocks(), "nothing here has exactly one way in");
        assert!(m.blocks[join].term.is_some(), "the join stays its own block");
        assert!(matches!(m.blocks[then].term, Some(Term::Br(_))));
        assert!(m.blocks[other].term.is_some());
        assert!(m.blocks[b0].term.is_some(), "the entry is never taken in");
    }

    /// A block's successors' phis name the block that ends that way: after a
    /// merge the label is the merged block, so the writer's edges match.
    #[test]
    fn a_successors_phi_names_the_merged_block() {
        let mut m = Module::default();
        let b0 = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();
        let i32t = m.int(32);
        let c = m.i32(1);
        let V::Inst(p) = m.phi(b2, i32t) else { panic!() };
        m.terminate(b0, Term::Br(b1));
        m.terminate(b1, Term::Br(b2));
        m.set_phi(V::Inst(p), vec![(c, b1)]);
        m.terminate(b2, Term::Ret);
        assert!(m.merge_blocks());
        let Op::Phi(incoming) = &m.insts[p as usize].op else { panic!("a phi") };
        assert_eq!(incoming.len(), 1);
        assert_eq!(incoming[0].1, b0, "the edge is from the merged block");
    }

    /// Two float constants are folded to their exact sum, difference,
    /// product or quotient; an infinity, a NaN, a subnormal or a division by
    /// zero is left alone.
    #[test]
    fn two_float_constants_fold_only_where_every_host_agrees() {
        let mut m = Module::default();
        let b = m.new_block();
        m.terminate(b, Term::Ret);
        let float = m.float();
        let two = m.f32(2.0f32.to_bits());
        let three = m.f32(3.0f32.to_bits());
        let six = m.f32(6.0f32.to_bits());
        let folded = |m: &Module, v: V| match v {
            V::Const(i) => match m.consts[i as usize].1 {
                Const::Float(bits) => Some(f32::from_bits(bits)),
                _ => None,
            },
            _ => None,
        };
        let product = m.fold_float_bin(Bin::Mul, two, three, float).expect("an exact product");
        assert_eq!(folded(&m, product), Some(6.0));
        let quot = m.fold_float_bin(Bin::UDiv, six, two, float).expect("an exact quotient");
        assert_eq!(folded(&m, quot), Some(3.0));
        // (And the pass folds them too: the same two in a block.)
        let bin = m.bin(b, Bin::Mul, two, three);
        m.optimise(FOLD);
        assert!(matches!(bin, V::Inst(_)), "the instruction stays; its uses become the constant");
        // (Not folded: an infinity, a zero divisor, a subnormal operand.)
        let inf = m.f32(f32::INFINITY.to_bits());
        let zero = m.f32(0.0f32.to_bits());
        let tiny = m.f32(f32::from_bits(1).to_bits());
        assert!(m.fold_float_bin(Bin::Add, inf, two, float).is_none());
        assert!(m.fold_float_bin(Bin::UDiv, two, zero, float).is_none());
        assert!(m.fold_float_bin(Bin::Mul, tiny, two, float).is_none());
        // (The chain of blocks above is untouched by FOLD alone.)
        assert_eq!(chain(&[Term::Ret]).blocks.len(), 1);
    }
    /// A block with a phi is left where it is: a phi is written before its
    /// block's instructions, so one moved up would name a value of the body
    /// that is written after it.
    #[test]
    fn a_block_with_a_phi_is_not_taken_in() {
        let mut m = Module::default();
        let b0 = m.new_block();
        let b1 = m.new_block();
        let i32t = m.int(32);
        let c = m.i32(1);
        let body = m.bin(b0, Bin::Add, c, c);
        let phi = m.phi(b1, i32t);
        m.set_phi(phi, vec![(body, b0)]);
        m.terminate(b0, Term::Br(b1));
        m.terminate(b1, Term::Ret);
        assert!(!m.merge_blocks(), "its phi keeps it a block of its own");
        assert!(m.blocks[b1].term.is_some());
    }
}

#[cfg(test)]
mod fast_shader_tests {
    use super::*;

    /// Bit 3 of `LARP_FAST_SHADER` (`nsz`) folds `x + 0.0`, `x - 0.0`, `x * 1.0` and
    /// `x / 1.0` to `x`, whichever side the constant is on, and nothing without it.
    #[test]
    fn the_nsz_identities_fold_only_with_bit_3() {
        let mut m = Module::default();
        let x = m.i32(7);
        let zero = m.f32(0.0f32.to_bits());
        let neg_zero = m.f32((-0.0f32).to_bits());
        let one = m.f32(1.0f32.to_bits());

        m.fast = 0;
        for op in [Bin::Add, Bin::Sub, Bin::Mul, Bin::UDiv, Bin::SDiv] {
            assert_eq!(m.float_identity(op, x, zero), None, "{op:?} without bit 3");
            assert_eq!(m.float_identity(op, x, one), None, "{op:?} without bit 3");
        }

        m.fast = 8;
        assert_eq!(m.float_identity(Bin::Add, x, zero), Some(x));
        assert_eq!(m.float_identity(Bin::Add, zero, x), Some(x));
        assert_eq!(m.float_identity(Bin::Sub, x, zero), Some(x));
        assert_eq!(m.float_identity(Bin::Mul, x, one), Some(x));
        assert_eq!(m.float_identity(Bin::Mul, one, x), Some(x));
        assert_eq!(m.float_identity(Bin::UDiv, x, one), Some(x));
        assert_eq!(m.float_identity(Bin::SDiv, x, one), Some(x));
        // (a signed zero is not the identity; `x - one` is not `x`)
        assert_eq!(m.float_identity(Bin::Add, x, neg_zero), None);
        assert_eq!(m.float_identity(Bin::Sub, x, one), None);
        // (the other bits alone change nothing)
        m.fast = 31 & !8;
        assert_eq!(m.float_identity(Bin::Add, x, zero), None);
    }
}

#[cfg(test)]
mod opt_v2_tests {
    use super::*;
    use super::tests::kit;
    use crate::emit::shader::Shader;
    #[cfg(windows)]
    use crate::emit::validator::Validator;

    struct OptGuard {
        prev_v2: Option<bool>,
        prev_fast: Option<u8>,
        prev_v3: Option<bool>,
    }

    impl OptGuard {
        fn set(v2: bool, fast: bool) -> Self {
            Self::set_v3(v2, fast, false)
        }

        fn set_v3(v2: bool, fast: bool, v3: bool) -> Self {
            Self {
                prev_v2: crate::emit::TEST_OPT_V2.replace(Some(v2)),
                prev_fast: crate::emit::TEST_FAST_LEGACY_MUL.replace(Some(u8::from(fast))),
                prev_v3: crate::emit::TEST_OPT_V3.replace(Some(v3)),
            }
        }
    }

    impl Drop for OptGuard {
        fn drop(&mut self) {
            crate::emit::TEST_OPT_V2.set(self.prev_v2);
            crate::emit::TEST_FAST_LEGACY_MUL.set(self.prev_fast);
            crate::emit::TEST_OPT_V3.set(self.prev_v3);
        }
    }

    fn count_calls(m: &Module, prefix: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for blk in &m.blocks {
            for &id in &blk.body {
                if let Op::Call(f, _) = m.insts[id as usize].op
                    && m.funcs[f as usize].name.starts_with(prefix)
                {
                    out.push(id);
                }
            }
        }
        out
    }

    #[test]
    fn umin_elided_by_range_and_slot_shifts() {
        let build_shader = || {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let zero = s.m.i32(0);
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
            let sh_h = s.root_srv_handle(SLOT_SHIFTS);
            let u = s.m.undef(s.t.i32);
            let m1 = s.m.i8(1);
            let al4 = s.m.i32(4);
            let sh_ld = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[sh_h, zero, u, m1, al4],
            );
            let sh_f = s.m.extract(b, sh_ld, 0);
            let sh = s.m.cast(b, Cast::Bitcast, sh_f, s.t.i32);
            let b0 = s.m.i32(0x7FFF_FFB0);
            let clamped = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[tid, b0]);
            let biased = s.m.bin(b, Bin::Add, clamped, sh);
            let b1 = s.m.i32(0x7FFF_FFC0);
            let outer = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[biased, b1]);
            let uav = s.root_uav_handle(0);
            let ui = s.m.undef(s.t.i32);
            let void = s.t.void;
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &[uav, zero, u, outer, ui, ui, ui, m1, al4],
            );
            s.m.terminate(b, Term::Ret);
            s
        };

        {
            let _g = OptGuard::set(true, false);
            let mut s = build_shader();
            s.m.optimise(ALL);
            let umins: Vec<_> = count_calls(&s.m, "dx.op.binary.i32")
                .into_iter()
                .filter(|&id| {
                    matches!(&s.m.insts[id as usize].op, Op::Call(_, args) if s.m.int_k(args[0]) == Some((32, 40)))
                })
                .collect();
            assert_eq!(umins.len(), 1, "expected outer 0x7FFF_FFC0 UMin to be elided");
        }
        {
            let _g = OptGuard::set(false, false);
            let mut s = build_shader();
            s.m.optimise(ALL);
            let umins: Vec<_> = count_calls(&s.m, "dx.op.binary.i32")
                .into_iter()
                .filter(|&id| {
                    matches!(&s.m.insts[id as usize].op, Op::Call(_, args) if s.m.int_k(args[0]) == Some((32, 40)))
                })
                .collect();
            // (The base optimizer already folds some of this shader's clamps; what
            // the range pass adds is visible as fewer than the forward one.)
            assert!(umins.len() > 1, "expected the forward UMins to remain when opt_v2=false, got {umins:?}");
        }
    }

    #[test]
    fn const_table_load_folds_to_constant() {
        let _g = OptGuard::set(true, false);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let arr_ty = s.m.array(4, s.t.i32);
        let vals = [s.m.i32(10), s.m.i32(20), s.m.i32(0x1234_5678), s.m.i32(40)];
        let agg = s.m.aggregate(arr_ty, &vals);
        let tbl = s.m.constant_global("tbl", agg);
        let idx2 = s.m.i32(2);
        let ptr = s.m.element(b, tbl, idx2);
        let loaded = s.m.load(b, ptr);
        let uav = s.root_uav_handle(0);
        let zero = s.m.i32(0);
        let ui = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let void = s.t.void;
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, zero, ui, loaded, ui, ui, ui, m1, al4],
        );
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);
        for &id in &s.m.blocks[b].body {
            assert!(
                !matches!(s.m.insts[id as usize].op, Op::Load(..) | Op::Gep(..)),
                "unexpected remaining Load/Gep after const-table fold"
            );
        }
        assert!(s.m.globals.iter().all(|g| g.init.is_none()), "unused table should be dropped");
        let stores = count_calls(&s.m, "dx.op.rawBufferStore.i32");
        assert_eq!(stores.len(), 1);
        let Op::Call(_, args) = &s.m.insts[stores[0] as usize].op else {
            unreachable!();
        };
        assert_eq!(s.m.int_k(args[4]), Some((32, 0x1234_5678)));
    }

    #[test]
    fn disjoint_loads_and_lds_store_forwarding() {
        let _g = OptGuard::set(true, false);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let uav = s.root_uav_handle(0);
        let srv = s.root_srv_handle(1);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);

        let l1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m1, al4]);
        let x1 = s.m.extract(b, l1, 0);

        let lds_arr = s.m.array(4, s.t.i32);
        let lds = s.m.global("lds", lds_arr, 3);
        let ptr = s.m.element(b, lds, tid);
        s.m.store(b, ptr, tid);
        let lds_val = s.m.load(b, ptr);

        // LDS store must not invalidate res_read.
        let l2 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m1, al4]);
        let x2 = s.m.extract(b, l2, 0);

        // storeOutput must not invalidate either.
        let void = s.t.void;
        let col0 = s.m.i8(0);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[zero, zero, col0, x1]);
        let l3 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m1, al4]);
        let x3 = s.m.extract(b, l3, 0);

        // rawBufferStore invalidates res_read.
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, four, u, lds_val, u, u, u, m1, al4]);
        let l4 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m1, al4]);
        let x4 = s.m.extract(b, l4, 0);

        let s12 = s.m.bin(b, Bin::Add, x1, x2);
        let s34 = s.m.bin(b, Bin::Add, x3, x4);
        let sum = s.m.bin(b, Bin::Add, s12, s34);
        let bits = s.m.cast(b, Cast::Bitcast, sum, s.t.i32);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, bits, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        let raw_loads = count_calls(&s.m, "dx.op.rawBufferLoad.f32");
        assert_eq!(raw_loads.len(), 2, "expected 3 loads before store to merge into 1, plus 1 after store");
        for &id in &s.m.blocks[b].body {
            assert!(!matches!(s.m.insts[id as usize].op, Op::Load(..)), "LDS load should forward");
        }
        let stores = count_calls(&s.m, "dx.op.rawBufferStore.i32");
        assert_eq!(stores.len(), 2);
        let Op::Call(_, first_store) = &s.m.insts[stores[0] as usize].op else {
            unreachable!();
        };
        assert_eq!(first_store[4], tid, "forwarded LDS store should feed tid directly");
    }

    #[test]
    fn float_neg_select_bitcast_and_cmp_select_fold() {
        let _g = OptGuard::set(true, false);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let eight = s.m.i32(8);
        let twelve = s.m.i32(12);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let cond = s.m.cmp(b, pred::EQ, tid, zero);
        let t = s.m.bool(true);
        let f = s.m.bool(false);
        let k1 = s.m.i32(1);
        let inv = s.m.bin(b, Bin::Xor, cond, t);

        let srv = s.root_srv_handle(1);
        let u = s.m.undef(s.t.i32);
        let m4 = s.m.i8(15);
        let al4 = s.m.i32(4);
        let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m4, al4]);
        let fa = s.m.extract(b, ld, 0);
        let fb = s.m.extract(b, ld, 1);

        let nz = s.m.f32(0x8000_0000);
        let neg_b = s.m.bin(b, Bin::Sub, nz, fb);
        let sub_via_add = s.m.bin(b, Bin::Add, fa, neg_b);
        let neg_a = s.m.bin(b, Bin::Sub, nz, fa);
        let dneg_a = s.m.bin(b, Bin::Sub, nz, neg_a);

        let sel_swapped = s.m.select(b, inv, fa, fb);
        let sel_i1_inv = s.m.select(b, inv, t, f);
        let sel_one_zero = s.m.select(b, cond, k1, zero);
        let cmp_sel = s.m.cmp(b, pred::EQ, sel_one_zero, k1);
        let both_flags = s.m.bin(b, Bin::And, sel_i1_inv, cmp_sel);
        let bit_i = s.m.cast(b, Cast::ZExt, both_flags, s.t.i32);

        let fa_i = s.m.cast(b, Cast::Bitcast, fa, s.t.i32);
        let one_i = s.m.i32(1.0f32.to_bits());
        let sel_i = s.m.select(b, cond, fa_i, one_i);
        let uncast = s.m.cast(b, Cast::Bitcast, sel_i, s.t.f32);

        let fsum1 = s.m.bin(b, Bin::Add, sub_via_add, dneg_a);
        let fsum2 = s.m.bin(b, Bin::Add, sel_swapped, uncast);
        let fsum = s.m.bin(b, Bin::Add, fsum1, fsum2);
        let fbits = s.m.cast(b, Cast::Bitcast, fsum, s.t.i32);

        let k_hi = s.m.i32(0x0080_0000);
        let k_shi = s.m.i32(0x8000_0001);
        let fhi = s.op(b, "unaryBits.i32", Attr::ReadNone, s.t.i32, 33, &[k_hi]);
        let fshi = s.op(b, "unaryBits.i32", Attr::ReadNone, s.t.i32, 34, &[k_shi]);
        let fhi0 = s.op(b, "unaryBits.i32", Attr::ReadNone, s.t.i32, 33, &[zero]);

        let uav = s.root_uav_handle(0);
        let void = s.t.void;
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, zero, u, fbits, bit_i, fhi, fshi, m4, al4],
        );
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, four, u, fhi0, zero, eight, twelve, m4, al4],
        );
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        assert!(count_calls(&s.m, "dx.op.unaryBits.i32").is_empty());
        let float_neg_or_sub = s
            .m
            .blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Bin(Bin::Sub, ..)))
            .count();
        assert_eq!(float_neg_or_sub, 1, "only single fsub(fa, fb) should remain");
        for &id in &s.m.blocks[b].body {
            if let Op::Select(c, t, _) = s.m.insts[id as usize].op
                && s.m.int_bits(s.m.type_of(t)).is_none()
            {
                assert_eq!(c, cond, "Select(Xor(cond, true), ...) should swap condition to cond");
            }
            if let Op::Cast(Cast::Bitcast, inner) = s.m.insts[id as usize].op {
                assert_ne!(inner, sel_i, "Bitcast(Select(...)) should push down");
            }
        }
        let stores = count_calls(&s.m, "dx.op.rawBufferStore.i32");
        let Op::Call(_, s0) = &s.m.insts[stores[0] as usize].op else {
            unreachable!();
        };
        assert_eq!(s.m.int_k(s0[6]), Some((32, 8)));
        assert_eq!(s.m.int_k(s0[7]), Some((32, 1)));
        let Op::Call(_, s1) = &s.m.insts[stores[1] as usize].op else {
            unreachable!();
        };
        assert_eq!(s.m.int_k(s1[4]), Some((32, u64::from(u32::MAX))));
    }

    #[test]
    fn vectorize_raw_loads_coalesces_const_and_aligned_and_skips_unsafe() {
        let _g = OptGuard::set(true, false);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);

        let uav = s.root_uav_handle(0);
        let srv1 = s.root_srv_handle(1);
        let srv2 = s.root_srv_handle(2);
        let srv3 = s.root_srv_handle(3);
        let srv4 = s.root_srv_handle(4);
        let srv5 = s.root_srv_handle(5);

        // Positive 1: 4 const-offset loads [0, 4, 8, 12] across an LDS store -> mask=15.
        let lds_arr = s.m.array(4, s.t.i32);
        let lds = s.m.global("lds", lds_arr, 3);
        let c_offs = [0u32, 4, 8, 12];
        let mut pos1_vals = Vec::new();
        for (idx, &k) in c_offs.iter().enumerate() {
            let ko = s.m.i32(k);
            let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv1, ko, u, m1, al4]);
            pos1_vals.push(s.m.extract(b, ld, 0));
            if idx == 1 {
                let lp = s.m.element(b, lds, zero);
                s.m.store(b, lp, tid);
            }
        }

        // Positive 2: 2 dynamic aligned loads Or(Shl(tid, 4), 0/4) -> mask=3.
        let base_shl = s.m.bin(b, Bin::Shl, tid, four);
        let o0 = s.m.bin(b, Bin::Or, base_shl, zero);
        let o4 = s.m.bin(b, Bin::Or, base_shl, four);
        let la0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv2, o0, u, m1, al4]);
        let la1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv2, o4, u, m1, al4]);
        let va0 = s.m.extract(b, la0, 0);
        let va1 = s.m.extract(b, la1, 0);

        // Negative 1: unaligned dynamic loads tid + 0 / tid + 4 (unbounded) -> stay 2 scalar loads.
        let u4 = s.m.bin(b, Bin::Add, tid, four);
        let lu0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv3, tid, u, m1, al4]);
        let lu1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv3, u4, u, m1, al4]);
        let vu0 = s.m.extract(b, lu0, 0);
        let vu1 = s.m.extract(b, lu1, 0);

        // Negative 2: const-offset loads [100, 104] separated by rawBufferStore -> stay 2 scalar loads.
        let c100 = s.m.i32(100);
        let c104 = s.m.i32(104);
        let ls0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv4, c100, u, m1, al4]);
        let vs0 = s.m.extract(b, ls0, 0);
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, four, u, tid, u, u, u, m1, al4]);
        let ls1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv4, c104, u, m1, al4]);
        let vs1 = s.m.extract(b, ls1, 0);

        // Negative 3: off0 defined after earliest_load (bounded dynamic base, valid no-wrap) -> skipped.
        let kff = s.m.i32(0xFF);
        let tid_b = s.m.bin(b, Bin::And, tid, kff);
        let k200 = s.m.i32(200);
        let k204 = s.m.i32(204);
        let off_late_base = s.m.bin(b, Bin::Add, tid_b, k204);
        let ld1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv5, off_late_base, u, m1, al4]);
        let off0_late = s.m.bin(b, Bin::Add, tid_b, k200);
        let ld0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv5, off0_late, u, m1, al4]);
        let vd0 = s.m.extract(b, ld0, 0);
        let vd1 = s.m.extract(b, ld1, 0);

        let all_f = [
            pos1_vals[0], pos1_vals[1], pos1_vals[2], pos1_vals[3], va0, va1, vu0, vu1, vs0, vs1,
            vd0, vd1,
        ];
        let mut sum = all_f[0];
        for &fv in &all_f[1..] {
            sum = s.m.bin(b, Bin::Add, sum, fv);
        }
        let bits = s.m.cast(b, Cast::Bitcast, sum, s.t.i32);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, bits, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        let masks_for = |h: V| -> Vec<u64> {
            count_calls(&s.m, "dx.op.rawBufferLoad.f32")
                .into_iter()
                .filter_map(|id| match &s.m.insts[id as usize].op {
                    Op::Call(_, args) if args[1] == h => s.m.int_k(args[4]).map(|(_, k)| k),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(masks_for(srv1), vec![15]);
        assert_eq!(masks_for(srv2), vec![3]);
        assert_eq!(masks_for(srv3), vec![1, 1]);
        assert_eq!(masks_for(srv4), vec![1, 1]);
        assert_eq!(masks_for(srv5), vec![1, 1]);

        #[cfg(windows)]
        if let Some(path) = Validator::default_path()
            && let Ok(mut val) = Validator::load(Some(&path))
        {
            let mut dxil = s.finish();
            if let Err(err) = val.validate(&mut dxil) {
                panic!("dxil.dll rejected vectorized loads: {err}");
            }
        }
    }

    /// `OPT_V3_COALESCE_T252_AND_OVERLAP`: four consecutive dwords of a
    /// view table's list, taken through one slot-zero address, are one
    /// 16-byte load (the descriptors of consecutive slots).
    #[test]
    fn consecutive_table_rows_read_as_one_vector_load() {
        let _g = OptGuard::set_v3(true, false, true);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let h = s.root_srv_handle(SLOT_TABLES);
        // (a table base the console computes: nothing proves it small by itself)
        let base = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let mut sum = zero;
        for slot in 0..4 {
            let byte = s.table_row(b, base, slot);
            let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, byte, u, m1, al4]);
            let f = s.m.extract(b, ld, 0);
            sum = s.m.bin(b, Bin::Add, sum, f);
        }
        let bits = s.m.cast(b, Cast::Bitcast, sum, s.t.i32);
        let uav = s.root_uav_handle(0);
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, bits, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);
        let masks: Vec<u64> = count_calls(&s.m, "dx.op.rawBufferLoad.f32")
            .into_iter()
            .filter_map(|id| match &s.m.insts[id as usize].op {
                Op::Call(_, args) if args[1] == h => s.m.int_k(args[4]).map(|(_, k)| k),
                _ => None,
            })
            .collect();
        assert_eq!(masks, vec![15], "four slots of one table row read as one load");
    }

    /// `OPT_V3_DEDUP_HEAP_HANDLES` (`0x40`): identical
    /// `createHandleFromHeap`/`annotateHandle` pairs in sibling branches are
    /// hoisted to their lowest common dominator, and same-block duplicates
    /// collapse to one pair.
    fn two_branch_handles(nonuniform: [bool; 2], props: [(u32, u32); 2]) -> Shader {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let low_bit = s.m.bin(b, Bin::And, tid, one);
        let cond = s.m.cmp(b, pred::NE, low_bit, zero);
        let idx = s.m.i32(5);
        let (bt, be, bj) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
        s.m.terminate(b, Term::CondBr(cond, bt, be));
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let mut vals = [zero; 2];
        for (i, blk) in [bt, be].into_iter().enumerate() {
            let h = s.heap_handle(blk, idx, false, nonuniform[i], props[i]);
            let ld = s.op(blk, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, zero, u, m1, al4]);
            let f = s.m.extract(blk, ld, 0);
            vals[i] = s.m.cast(blk, Cast::Bitcast, f, s.t.i32);
            s.m.terminate(blk, Term::Br(bj));
        }
        let p = s.m.phi(bj, s.t.i32);
        s.m.set_phi(p, vec![(vals[0], bt), (vals[1], be)]);
        let uav = s.root_uav_handle(0);
        let void = s.t.void;
        s.op(bj, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, p, u, u, u, m1, al4]);
        s.m.terminate(bj, Term::Ret);
        s
    }

    fn handle_counts(s: &mut Shader) -> (usize, usize) {
        s.m.optimise(ALL);
        let heap = count_calls(&s.m, "dx.op.createHandleFromHeap");
        let annotates = count_calls(&s.m, "dx.op.annotateHandle")
            .into_iter()
            .filter(|&id| {
                matches!(
                    &s.m.insts[id as usize].op,
                    Op::Call(_, args) if matches!(args[1], V::Inst(h) if heap.contains(&h))
                )
            })
            .count();
        (heap.len(), annotates)
    }

    #[test]
    fn heap_handles_dedup_across_sibling_branches() {
        let _g = OptGuard::set_v3(true, false, true);
        let mut s = two_branch_handles([false, false], [(11, 0), (11, 0)]);
        assert_eq!(handle_counts(&mut s), (1, 1), "one dominated pair suffices for both branches");
        #[cfg(windows)]
        if let Some(path) = Validator::default_path()
            && let Ok(mut val) = Validator::load(Some(&path))
            && let Err(err) = val.validate(&mut s.finish())
        {
            panic!("dxil.dll rejected the hoisted handle: {err}");
        }
    }

    #[test]
    fn heap_handles_dedup_in_one_block() {
        let _g = OptGuard::set_v3(true, false, true);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let idx = s.m.i32(5);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let h1 = s.heap_handle(b, idx, false, false, (11, 0));
        let h2 = s.heap_handle(b, idx, false, false, (11, 0));
        let l1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h1, zero, u, m1, al4]);
        let l2 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h2, zero, u, m1, al4]);
        let v1 = s.m.extract(b, l1, 0);
        let v2 = s.m.extract(b, l2, 0);
        let v = s.m.bin(b, Bin::Add, v1, v2);
        let bits = s.m.cast(b, Cast::Bitcast, v, s.t.i32);
        let uav = s.root_uav_handle(0);
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, bits, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        assert_eq!(handle_counts(&mut s), (1, 1));
    }

    #[test]
    fn heap_handles_never_merge_a_different_non_uniform_flag_or_properties() {
        let _g = OptGuard::set_v3(true, false, true);
        // Same slot and properties, different `nonUniformIndex`: never merged.
        let mut s = two_branch_handles([false, true], [(11, 0), (11, 0)]);
        assert_eq!(handle_counts(&mut s), (2, 2), "non-uniform and uniform handles stay apart");
        // Same slot and flag, different properties: one create, two annotations.
        let mut s = two_branch_handles([false, false], [(11, 0), (11, 0x2000)]);
        assert_eq!(handle_counts(&mut s), (1, 2), "different properties keep their own annotation");
    }

    fn umin_count(m: &Module) -> usize {
        count_calls(m, "dx.op.binary.i32")
            .into_iter()
            .filter(|&id| matches!(&m.insts[id as usize].op, Op::Call(_, args) if m.int_k(args[0]) == Some((32, 40))))
            .count()
    }

    /// `OPT_V3_CLAMP_AND_VEC_LOADS` (`0x80`): commutative `add(const, bounded)`,
    /// `select(cond, bounded, 0)`, `and(x, mask <= bound)` and `lshr(x, k)`
    /// are proven below `0x7fff_ffc0`, so their `UMin` clamp goes; an offset
    /// that is not proven keeps its clamp.
    #[test]
    fn clamp_and_vec_loads_elide_only_proven_bounded_umins() {
        let _g = OptGuard::set_v3(true, false, true);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        s.note_reach_bounded(tid);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let h = s.root_srv_handle(1);
        let twenty = s.m.i32(20);
        let commutative = s.m.bin(b, Bin::Add, twenty, tid);
        let low_bit = s.m.bin(b, Bin::And, tid, one);
        let cond = s.m.cmp(b, pred::NE, low_bit, zero);
        let chosen = s.m.select(b, cond, tid, zero);
        let mask = s.m.i32(0xFFFC);
        let masked = s.m.bin(b, Bin::And, tid, mask);
        let shifted = s.m.bin(b, Bin::LShr, tid, one);
        let far_add = s.m.i32(0x10_0000);
        let far = s.m.bin(b, Bin::Add, tid, far_add);
        let mut sum = zero;
        for off in [commutative, chosen, masked, shifted, far] {
            let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, off, u, m1, al4]);
            let lane = s.m.extract(b, ld, 0);
            sum = s.m.bin(b, Bin::Add, sum, lane);
        }
        let bits = s.m.cast(b, Cast::Bitcast, sum, s.t.i32);
        let uav = s.root_uav_handle(0);
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, bits, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        assert_eq!(umin_count(&s.m), 1, "only the offset past the reach keeps its clamp");
    }

    /// `OPT_V3_CLAMP_AND_VEC_LOADS` (`0x80`): adjacent `.f32` and `.i32` loads
    /// of one view coalesce into one vector load (a bitcast on the lane whose
    /// type differs), but never across a store, a barrier or a gap.
    #[test]
    fn mixed_f32_i32_loads_coalesce_only_in_one_store_free_run() {
        let _g = OptGuard::set_v3(true, false, true);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let eight = s.m.i32(8);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let uav = s.root_uav_handle(0);
        let void = s.t.void;
        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);

        // Positive: `.f32` at 0 and `.i32` at 4 on one view -> one `.f32` mask=3.
        let h = s.root_srv_handle(1);
        let lf = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, zero, u, m1, al4]);
        let vf = s.m.extract(b, lf, 0);
        let li = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h, four, u, m1, al4]);
        let vi = s.m.extract(b, li, 0);
        // Keep a float consumer so the typed-load fold stays out of this one.
        let fsum = s.m.bin(b, Bin::Add, vf, vf);
        let fbits = s.m.cast(b, Cast::Bitcast, fsum, s.t.i32);

        // Negative: the same pair across a rawBufferStore.
        let h2 = s.root_srv_handle(2);
        let l2f = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h2, zero, u, m1, al4]);
        let v2f = s.m.extract(b, l2f, 0);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, four, u, vi, u, u, u, m1, al4]);
        let l2i = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h2, four, u, m1, al4]);
        let v2i = s.m.extract(b, l2i, 0);

        // Negative: the same pair across a barrier.
        let h3 = s.root_srv_handle(3);
        let l3f = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h3, zero, u, m1, al4]);
        let v3f = s.m.extract(b, l3f, 0);
        let mode = s.m.i32(3);
        s.op(b, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
        let l3i = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h3, four, u, m1, al4]);
        let v3i = s.m.extract(b, l3i, 0);

        // Negative: a non-contiguous gap (0 and 8).
        let h4 = s.root_srv_handle(4);
        let l4f = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h4, zero, u, m1, al4]);
        let v4f = s.m.extract(b, l4f, 0);
        let l4i = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h4, eight, u, m1, al4]);
        let v4i = s.m.extract(b, l4i, 0);

        let mut total = fbits;
        for v in [vi, s.m.cast(b, Cast::Bitcast, v2f, s.t.i32), v2i] {
            total = s.m.bin(b, Bin::Add, total, v);
        }
        for v in [s.m.cast(b, Cast::Bitcast, v3f, s.t.i32), v3i] {
            total = s.m.bin(b, Bin::Add, total, v);
        }
        for v in [s.m.cast(b, Cast::Bitcast, v4f, s.t.i32), v4i] {
            total = s.m.bin(b, Bin::Add, total, v);
        }
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, total, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        let masks = |name: &str, handle: V| -> Vec<u64> {
            count_calls(&s.m, name)
                .into_iter()
                .filter_map(|id| match &s.m.insts[id as usize].op {
                    Op::Call(_, args) if args[1] == handle => s.m.int_k(args[4]).map(|(_, k)| k),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(masks("dx.op.rawBufferLoad.f32", h), vec![3], "the mixed pair is one vector load");
        assert!(masks("dx.op.rawBufferLoad.i32", h).is_empty(), "no separate i32 load is left");
        assert!(masks("dx.op.rawBufferLoad.f32", h2).is_empty(), "the store-split pair is typed");
        assert_eq!(masks("dx.op.rawBufferLoad.i32", h2), vec![1, 1], "a store splits the run");
        assert!(masks("dx.op.rawBufferLoad.f32", h3).is_empty(), "the barrier-split pair is typed");
        assert_eq!(masks("dx.op.rawBufferLoad.i32", h3), vec![1, 1], "a barrier splits the run");
        assert!(masks("dx.op.rawBufferLoad.f32", h4).is_empty(), "the gapped pair is typed");
        assert_eq!(masks("dx.op.rawBufferLoad.i32", h4), vec![1, 1], "a gap is never read past");

        #[cfg(windows)]
        if let Some(path) = Validator::default_path()
            && let Ok(mut val) = Validator::load(Some(&path))
            && let Err(err) = val.validate(&mut s.finish())
        {
            panic!("dxil.dll rejected the mixed vector load: {err}");
        }
    }

    /// `OPT_V3_BITCAST_AND_SELECT_DIET` (`0x100`), with `LARP_SHADER_OPT_V2`
    /// off so every fold is the new pass's: a load read only through
    /// `bitcast float to i32` becomes `.i32` (and its bitcasts go), a load
    /// with a float consumer stays `.f32`, `shl(lshr(x, k), m)` (`k >= m`)
    /// becomes one `lshr` and an `and`, and the redundant selects collapse.
    #[test]
    fn bitcast_and_select_diet_folds_typed_loads_shifts_and_selects() {
        let _g = OptGuard::set_v3(false, false, true);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let low_bit = s.m.bin(b, Bin::And, tid, one);
        let cond = s.m.cmp(b, pred::NE, low_bit, zero);

        // Folded: every consumer of the load is a bitcast float -> i32.
        let h = s.root_srv_handle(1);
        let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, zero, u, m1, al4]);
        let f = s.m.extract(b, ld, 0);
        let bits = s.m.cast(b, Cast::Bitcast, f, s.t.i32);

        // Kept: one consumer reads the lane as a float.
        let h2 = s.root_srv_handle(2);
        let ld2 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h2, zero, u, m1, al4]);
        let f2 = s.m.extract(b, ld2, 0);
        let f2bits = s.m.cast(b, Cast::Bitcast, f2, s.t.i32);
        let f2sum = s.m.bin(b, Bin::Add, f2, f2);

        // shl(lshr(tid, 5), 2) -> and(lshr(tid, 3), ~3).
        let five = s.m.i32(5);
        let two = s.m.i32(2);
        let shr = s.m.bin(b, Bin::LShr, tid, five);
        let back = s.m.bin(b, Bin::Shl, shr, two);

        // select(c, select(c, a, b), d) -> select(c, a, d).
        let (ka, kb, kd) = (s.m.i32(0x11), s.m.i32(0x22), s.m.i32(0x33));
        let inner = s.m.select(b, cond, ka, kb);
        let outer = s.m.select(b, cond, inner, kd);

        // bitcast(select(c, bitcast(f1), bitcast(f2))) -> select(c, f1, f2).
        let tidf = s.m.cast(b, Cast::Bitcast, tid, s.t.f32);
        let fa = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 6, &[tidf]);
        let fb = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[tidf]);
        let ia = s.m.cast(b, Cast::Bitcast, fa, s.t.i32);
        let ib = s.m.cast(b, Cast::Bitcast, fb, s.t.i32);
        let seli = s.m.select(b, cond, ia, ib);
        let selected_f = s.m.cast(b, Cast::Bitcast, seli, s.t.f32);
        let selected_bits = s.m.cast(b, Cast::Bitcast, selected_f, s.t.i32);

        let mut total = s.m.bin(b, Bin::Add, bits, back);
        for v in [f2bits, s.m.cast(b, Cast::Bitcast, f2sum, s.t.i32), outer, selected_bits] {
            total = s.m.bin(b, Bin::Add, total, v);
        }
        let uav = s.root_uav_handle(0);
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, total, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        assert_eq!(count_calls(&s.m, "dx.op.rawBufferLoad.i32").len(), 1, "the bitcast-only load became .i32");
        assert_eq!(count_calls(&s.m, "dx.op.rawBufferLoad.f32").len(), 1, "the float consumer keeps .f32");

        let mut shifts = Vec::new();
        let mut shls = 0;
        let mut selects = 0;
        for &id in &s.m.blocks[b].body {
            match s.m.insts[id as usize].op {
                Op::Bin(Bin::LShr, _, k) => {
                    if let Some((_, v)) = s.m.int_k(k) {
                        shifts.push(v);
                    }
                }
                Op::Bin(Bin::Shl, ..) => shls += 1,
                Op::Select(..) => selects += 1,
                _ => {}
            }
        }
        assert!(shls == 0, "the shift pair is one shift and a mask");
        assert!(shifts.contains(&3), "the net shift is k - m, got {shifts:?}");
        assert_eq!(selects, 2, "the nested select and the bitcast(select) both collapse");

        #[cfg(windows)]
        if let Some(path) = Validator::default_path()
            && let Ok(mut val) = Validator::load(Some(&path))
            && let Err(err) = val.validate(&mut s.finish())
        {
            panic!("dxil.dll rejected the diet's module: {err}");
        }
    }

    /// The typed-load fold is symmetric (`.i32` -> `.f32` too) and needs every
    /// used lane to be a bitcast: a load whose other lane is read as a float
    /// keeps its `.f32` type.
    #[test]
    fn typed_raw_load_fold_is_symmetric_and_needs_every_lane() {
        let _g = OptGuard::set_v3(false, false, true);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let m3 = s.m.i8(3);
        let al4 = s.m.i32(4);
        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);

        // `.i32` read only as a float: becomes `.f32`.
        let h1 = s.root_srv_handle(1);
        let li = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h1, zero, u, m1, al4]);
        let vi = s.m.extract(b, li, 0);
        let vf = s.m.cast(b, Cast::Bitcast, vi, s.t.f32);

        // `.f32` read only as an int: becomes `.i32`.
        let h2 = s.root_srv_handle(2);
        let lf = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h2, four, u, m1, al4]);
        let v2f = s.m.extract(b, lf, 0);
        let v2i = s.m.cast(b, Cast::Bitcast, v2f, s.t.i32);

        // One lane bitcast, one lane read as a float: stays `.f32`.
        let h3 = s.root_srv_handle(3);
        let lm = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h3, zero, u, m3, al4]);
        let lm0 = s.m.extract(b, lm, 0);
        let lm0i = s.m.cast(b, Cast::Bitcast, lm0, s.t.i32);
        let lm1 = s.m.extract(b, lm, 1);
        let msum = s.m.bin(b, Bin::Add, lm1, lm1);
        let mbits = s.m.cast(b, Cast::Bitcast, msum, s.t.i32);

        let fsum = s.m.bin(b, Bin::Add, vf, vf);
        let fbits = s.m.cast(b, Cast::Bitcast, fsum, s.t.i32);
        let lanes = s.m.bin(b, Bin::Add, lm0i, mbits);
        let ints = s.m.bin(b, Bin::Add, v2i, lanes);
        let total = s.m.bin(b, Bin::Add, fbits, ints);
        let uav = s.root_uav_handle(0);
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, total, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        assert_eq!(count_calls(&s.m, "dx.op.rawBufferLoad.f32").len(), 2, "the i32->f32 fold and the mixed load");
        assert_eq!(count_calls(&s.m, "dx.op.rawBufferLoad.i32").len(), 1, "the f32->i32 fold");
        let masks = |name: &str, handle: V| -> Vec<u64> {
            count_calls(&s.m, name)
                .into_iter()
                .filter_map(|id| match &s.m.insts[id as usize].op {
                    Op::Call(_, args) if args[1] == handle => s.m.int_k(args[4]).map(|(_, k)| k),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(masks("dx.op.rawBufferLoad.f32", h1), vec![1], "the .i32 load became .f32");
        assert_eq!(masks("dx.op.rawBufferLoad.i32", h2), vec![1], "the .f32 load became .i32");
        assert_eq!(masks("dx.op.rawBufferLoad.f32", h3), vec![3], "the mixed-lane load keeps .f32");
    }

    /// Regression for Cycle 15 `vectorize_raw_loads`: when offset `+4` is
    /// emitted BEFORE offset `+0`, `earliest` is at lane 1 (`m = 1`). Lane 0's
    /// redirected uses must NEVER be appended onto `extract0_uses[earliest]`
    /// and overwritten to lane 1 when `m = 1` runs. Covers both same-type
    /// (`.f32`/`.f32`) and mixed-type (`.f32`/`.i32`) out-of-order pairs.
    #[test]
    fn vectorize_out_of_order_loads_preserves_lane_zero() {
        let _g = OptGuard::set_v3(true, false, true);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let eight = s.m.i32(8);
        let twelve = s.m.i32(12);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let uav = s.root_uav_handle(0);
        let void = s.t.void;
        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);

        // Case 1: same-type out-of-order (`.f32` at +4 first, then `.f32` at +0).
        let h1 = s.root_srv_handle(1);
        let hi1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h1, four, u, m1, al4]);
        let v_hi1 = s.m.extract(b, hi1, 0);
        let lo1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h1, zero, u, m1, al4]);
        let v_lo1 = s.m.extract(b, lo1, 0);
        // Store +0 to UAV[0] and +4 to UAV[4] so each lane's destination is distinct.
        let b_lo1 = s.m.cast(b, Cast::Bitcast, v_lo1, s.t.i32);
        let b_hi1 = s.m.cast(b, Cast::Bitcast, v_hi1, s.t.i32);
        let keep_f1 = s.m.bin(b, Bin::Add, v_lo1, v_hi1);
        let keep_b1 = s.m.cast(b, Cast::Bitcast, keep_f1, s.t.i32);

        // Case 2: mixed-type out-of-order (`.f32` at +4 first, then `.i32` at +0).
        let h2 = s.root_srv_handle(2);
        let hi2 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h2, four, u, m1, al4]);
        let v_hi2 = s.m.extract(b, hi2, 0);
        let lo2 = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h2, zero, u, m1, al4]);
        let v_lo2 = s.m.extract(b, lo2, 0);
        let b_hi2 = s.m.cast(b, Cast::Bitcast, v_hi2, s.t.i32);
        let keep_f2 = s.m.bin(b, Bin::Add, v_hi2, v_hi2);
        let keep_b2 = s.m.cast(b, Cast::Bitcast, keep_f2, s.t.i32);

        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, b_lo1, u, u, u, m1, al4]);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, four, u, b_hi1, u, u, u, m1, al4]);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, eight, u, v_lo2, u, u, u, m1, al4]);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, twelve, u, b_hi2, u, u, u, m1, al4]);
        let sixteen = s.m.i32(16);
        let extra = s.m.bin(b, Bin::Add, keep_b1, keep_b2);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, sixteen, u, extra, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        // Verify each store reads the exact expected lane (0 for +0, 1 for +4).
        let lane_of_val = |mut v: V| -> Option<u32> {
            for _ in 0..4 {
                let V::Inst(id) = v else { return None };
                match s.m.insts[id as usize].op {
                    Op::Extract(_, lane) => return Some(lane),
                    Op::Cast(Cast::Bitcast, inner) => v = inner,
                    _ => return None,
                }
            }
            None
        };
        let mut stored_lanes = Vec::new();
        for id in count_calls(&s.m, "dx.op.rawBufferStore.i32") {
            if let Op::Call(_, args) = &s.m.insts[id as usize].op
                && let Some((_, off)) = s.m.int_k(args[2])
                && off <= 12
            {
                stored_lanes.push((off, lane_of_val(args[4])));
            }
        }
        stored_lanes.sort_by_key(|&(off, _)| off);
        assert_eq!(
            stored_lanes,
            vec![(0, Some(0)), (4, Some(1)), (8, Some(0)), (12, Some(1))],
            "out-of-order vector loads must keep offset +0 on lane 0 and offset +4 on lane 1"
        );

        #[cfg(windows)]
        if let Some(path) = Validator::default_path()
            && let Ok(mut val) = Validator::load(Some(&path))
            && let Err(err) = val.validate(&mut s.finish())
        {
            panic!("dxil.dll rejected out-of-order vector load: {err}");
        }
    }

    /// Regression for Cycle 15 `OPT_V3_DEDUP_HEAP_HANDLES` (`0x40`): a dynamic
    /// `nonUniformIndex = false` `createHandleFromHeap` in sibling branches
    /// must NEVER be speculatively hoisted to the common dominator (widening
    /// the active lane mask breaks SM 6.6 wave-uniformity). Explicit
    /// `nonUniformIndex = true` handles remain safe to hoist.
    #[test]
    fn heap_handles_never_speculatively_hoist_dynamic_uniform_handle() {
        let _g = OptGuard::set_v3(true, false, true);
        let build = |nonuniform: bool| -> Shader {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let zero = s.m.i32(0);
            let one = s.m.i32(1);
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
            let low_bit = s.m.bin(b, Bin::And, tid, one);
            let cond = s.m.cmp(b, pred::NE, low_bit, zero);
            let (bt, be, bj) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
            s.m.terminate(b, Term::CondBr(cond, bt, be));
            let u = s.m.undef(s.t.i32);
            let m1 = s.m.i8(1);
            let al4 = s.m.i32(4);
            let mut vals = [zero; 2];
            for (i, blk) in [bt, be].into_iter().enumerate() {
                let h = s.heap_handle(blk, tid, false, nonuniform, (11, 0));
                let ld = s.op(blk, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, zero, u, m1, al4]);
                let f = s.m.extract(blk, ld, 0);
                vals[i] = s.m.cast(blk, Cast::Bitcast, f, s.t.i32);
                s.m.terminate(blk, Term::Br(bj));
            }
            let p = s.m.phi(bj, s.t.i32);
            s.m.set_phi(p, vec![(vals[0], bt), (vals[1], be)]);
            let uav = s.root_uav_handle(0);
            let void = s.t.void;
            s.op(bj, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, p, u, u, u, m1, al4]);
            s.m.terminate(bj, Term::Ret);
            s
        };

        let mut uniform_dyn = build(false);
        assert_eq!(
            handle_counts(&mut uniform_dyn),
            (2, 2),
            "dynamic nonUniformIndex=false handles must stay inside their branches"
        );
        let mut nonuniform_dyn = build(true);
        assert_eq!(
            handle_counts(&mut nonuniform_dyn),
            (1, 1),
            "explicit nonUniformIndex=true handles may still hoist to LCA"
        );
    }

    #[test]
    fn retype_float_phis_eliminates_loop_bitcasts_preserves_bits_and_validates() {
        // 1. Unit IR: i32 PHI carrying Bitcast(f32 -> i32), -0.0, denormal, and qNaN retypes to f32.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_nzero, k_denorm, k_nan) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x8000_0000),
            k.m.i32(0x0000_0001),
            k.m.i32(0x7fc0_0001),
        );
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let pick_nan = k.m.cmp(k.b, pred::EQ, init_bits, k0);
        let pick_denorm = k.m.cmp(k.b, pred::EQ, init_bits, k1);
        let br_nan = k.m.new_block();
        let br_other = k.m.new_block();
        let br_denorm = k.m.new_block();
        let br_nzero = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(pick_nan, br_nan, br_other));
        k.m.terminate(br_other, Term::CondBr(pick_denorm, br_denorm, br_nzero));
        k.m.terminate(br_nan, Term::Br(head));
        k.m.terminate(br_denorm, Term::Br(head));
        k.m.terminate(br_nzero, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let f_phi = k.m.phi(head, i32t);
        let f_val = k.m.cast(head, Cast::Bitcast, f_phi, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let f_next = k.m.bin(head, Bin::Add, f_val, one_f);
        let f_next_i = k.m.cast(head, Cast::Bitcast, f_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(
            idx,
            vec![(k0, br_nan), (k0, br_denorm), (k0, br_nzero), (next_idx, head)],
        );
        k.m.set_phi(
            f_phi,
            vec![
                (k_nan, br_nan),
                (k_denorm, br_denorm),
                (k_nzero, br_nzero),
                (f_next_i, head),
            ],
        );

        let f_exit = k.m.cast(exit, Cast::Bitcast, f_phi, f32t);
        let f_exit_scaled = k.m.bin(exit, Bin::Add, f_exit, one_f);
        let f_exit_int = k.m.cast(exit, Cast::FpToSi, f_exit_scaled, i32t);
        let out_mix = k.m.bin(exit, Bin::Add, f_exit_int, idx);
        k.m.call(exit, k.writes, vec![k0, out_mix]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(idx_id) = idx else { unreachable!() };
        let V::Inst(f_phi_id) = f_phi else { unreachable!() };
        assert_eq!(k.m.insts[idx_id as usize].ty, i32t, "integer induction phi stays i32");
        assert_eq!(k.m.insts[f_phi_id as usize].ty, f32t, "float loop phi must retype to f32");
        let Op::Phi(inc) = &k.m.insts[f_phi_id as usize].op else {
            panic!()
        };
        let has_bits = |bits: u32| {
            inc.iter().any(|&(v, _)| match v {
                V::Const(c) => matches!(k.m.consts[c as usize].1, Const::Float(b) if b == bits),
                _ => false,
            })
        };
        assert!(has_bits(0x7fc0_0001), "qNaN payload bit pattern must be preserved");
        assert!(has_bits(0x0000_0001), "denormal bit pattern must be preserved");
        assert!(has_bits(0x8000_0000), "-0.0 bit pattern must be preserved");
        assert!(inc.iter().any(|&(v, _)| v == f_next), "backedge must take f_next directly");

        // 2. Real Shader container validated by dxil.dll.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 1;
        let ud = s.user_data_handle();
        let (e, si32, sf32) = (s.entry, s.t.i32, s.t.f32);
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.f32", vec![sf32; 4]);
        let (sk0, sk1, sk4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let seed_cb = s.op(e, "cbufferLoadLegacy.f32", Attr::ReadOnly, cbuf_ret, 59, &[ud, sk0]);
        let seed_f = s.m.extract(e, seed_cb, 0);
        let seed_f_i = s.m.cast(e, Cast::Bitcast, seed_f, si32);
        let head_b = s.m.new_block();
        let exit_b = s.m.new_block();
        s.m.terminate(e, Term::Br(head_b));
        let i_phi = s.m.phi(head_b, si32);
        let acc_i_phi = s.m.phi(head_b, si32);
        let acc_f = s.m.cast(head_b, Cast::Bitcast, acc_i_phi, sf32);
        let half_f = s.m.f32(0.5f32.to_bits());
        let acc_next_f = s.m.bin(head_b, Bin::Add, acc_f, half_f);
        let acc_next_i = s.m.cast(head_b, Cast::Bitcast, acc_next_f, si32);
        let i_next = s.m.bin(head_b, Bin::Add, i_phi, sk1);
        let cont = s.m.cmp(head_b, pred::IULT, i_next, sk4);
        s.m.terminate(head_b, Term::CondBr(cont, head_b, exit_b));
        s.m.set_phi(i_phi, vec![(sk0, e), (i_next, head_b)]);
        s.m.set_phi(acc_i_phi, vec![(seed_f_i, e), (acc_next_i, head_b)]);
        let final_f = s.m.cast(exit_b, Cast::Bitcast, acc_i_phi, sf32);
        let uav = s.heap_handle(exit_b, sk0, false, false, (11 | 0x1000, 0));
        let undef_f = s.m.undef(sf32);
        let undef = s.m.undef(si32);
        let mask1 = k_mask(&mut s.m);
        s.op(
            exit_b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, sk0, undef, final_f, undef_f, undef_f, undef_f, mask1, sk4],
        );
        s.m.terminate(exit_b, Term::Ret);

        let V::Inst(acc_phi_id) = acc_i_phi else { unreachable!() };
        s.m.optimise(ALL);
        assert_eq!(s.m.insts[acc_phi_id as usize].ty, sf32);
        let mut dxil = s.finish();
        #[cfg(windows)]
        if let Some(path) = crate::emit::validator::Validator::default_path() {
            let mut v = crate::emit::validator::Validator::load(Some(&path))
                .expect("Windows SDK dxil.dll validator should load");
            v.validate(&mut dxil).unwrap();
        }
    }

    fn k_mask(m: &mut Module) -> V {
        m.i8(1)
    }

    #[test]
    fn retype_float_phis_rejects_signaling_nan_bits() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_snan, k_inf) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x7f80_0001),
            k.m.i32(0x7f80_0000),
        );
        let sel_in = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::EQ, sel_in, k0);
        let (br_a, br_b, head, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(k.b, Term::CondBr(cond, br_a, br_b));
        k.m.terminate(br_a, Term::Br(head));
        k.m.terminate(br_b, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let snan_phi = k.m.phi(head, i32t);
        let inf_phi = k.m.phi(head, i32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let snan_f = k.m.cast(head, Cast::Bitcast, snan_phi, f32t);
        let snan_next = k.m.bin(head, Bin::Add, snan_f, one_f);
        let snan_next_i = k.m.cast(head, Cast::Bitcast, snan_next, i32t);
        let inf_f = k.m.cast(head, Cast::Bitcast, inf_phi, f32t);
        let inf_next = k.m.bin(head, Bin::Add, inf_f, one_f);
        let inf_next_i = k.m.cast(head, Cast::Bitcast, inf_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_a), (k0, br_b), (next_idx, head)]);
        k.m.set_phi(
            snan_phi,
            vec![(k_snan, br_a), (k_inf, br_b), (snan_next_i, head)],
        );
        k.m.set_phi(
            inf_phi,
            vec![(k_inf, br_a), (k_inf, br_b), (inf_next_i, head)],
        );

        let snan_out = k.m.cast(exit, Cast::Bitcast, snan_phi, f32t);
        let inf_out = k.m.cast(exit, Cast::Bitcast, inf_phi, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, snan_out, inf_out);
        let sum_i = k.m.cast(exit, Cast::FpToUi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(snan_id) = snan_phi else { unreachable!() };
        let V::Inst(inf_id) = inf_phi else { unreachable!() };
        assert_eq!(k.m.insts[snan_id as usize].ty, i32t, "sNaN incoming phi must remain i32");
        assert_eq!(k.m.insts[inf_id as usize].ty, f32t, "Inf incoming phi may retype to f32");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_prunes_candidates_feeding_unretyped_cyclic_i32_phi() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_f = k.m.cast(k.b, Cast::Bitcast, init_bits, f32t);
        let init_i = k.m.cast(k.b, Cast::Bitcast, init_f, i32t);

        let loop1 = k.m.new_block();
        let loop2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(loop1));

        let idx = k.m.phi(loop1, i32t);
        let p = k.m.phi(loop1, i32t);
        let s = k.m.phi(loop1, i32t);
        let p_f = k.m.cast(loop1, Cast::Bitcast, p, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let p_next_f = k.m.bin(loop1, Bin::Add, p_f, one_f);
        let p_next_i = k.m.cast(loop1, Cast::Bitcast, p_next_f, i32t);
        let next_idx = k.m.bin(loop1, Bin::Add, idx, k1);
        let more1 = k.m.cmp(loop1, pred::IULT, next_idx, k1);
        k.m.terminate(loop1, Term::CondBr(more1, loop1, loop2));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, loop1)]);
        k.m.set_phi(p, vec![(init_i, k.b), (p_next_i, loop1)]);
        k.m.set_phi(s, vec![(init_i, k.b), (p, loop1)]);

        // Cyclic `i32` consumer PHI `q` never reaches a bitcast user, so it stays `i32`.
        // `p` feeds `q`, and `s` consumes `p`; both must be pruned so no dangling `f32`
        // edge enters `q` and no unresolved `s` input remains.
        let q = k.m.phi(loop2, i32t);
        let more2 = k.m.cmp(loop2, pred::IULT, init_bits, k1);
        k.m.set_phi(q, vec![(p, loop1), (q, loop2)]);
        k.m.terminate(loop2, Term::CondBr(more2, loop2, exit));

        let p_out = k.m.cast(exit, Cast::Bitcast, p, f32t);
        let s_out = k.m.cast(exit, Cast::Bitcast, s, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, p_out, s_out);
        let sum_i = k.m.cast(exit, Cast::FpToSi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(!k.m.retype_float_phis());
        for phi_v in [p, s, q] {
            let V::Inst(id) = phi_v else { unreachable!() };
            let phi_ty = k.m.insts[id as usize].ty;
            assert_eq!(phi_ty, i32t, "PHI {id} must stay i32");
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            for v in inc.iter().map(|&(v, _)| v) {
                assert_eq!(
                    k.m.type_of(v),
                    phi_ty,
                    "PHI {id} incoming {v:?} must match PHI type"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_rejects_negative_and_max_payload_snan() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, one_f) = (k.m.i32(0), k.m.i32(1), k.m.f32(1.0f32.to_bits()));
        let (k_nsnan, k_msnan, k_qnan, k_ninf, k_ndenorm) = (
            k.m.i32(0xff80_0001),
            k.m.i32(0x7fbf_ffff),
            k.m.i32(0xffc0_0001),
            k.m.i32(0xff80_0000),
            k.m.i32(0x8000_0001),
        );
        let sel = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c1 = k.m.cmp(k.b, pred::EQ, sel, k0);
        let b1 = k.m.new_block();
        let b2 = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(c1, b1, b2));
        k.m.terminate(b1, Term::Br(head));
        k.m.terminate(b2, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.set_phi(idx, vec![(k0, b1), (k0, b2), (next_idx, head)]);

        let make_loop_phi = |m: &mut Module, init_a: V, init_b: V| {
            let p = m.phi(head, i32t);
            let pf = m.cast(head, Cast::Bitcast, p, f32t);
            let next_f = m.bin(head, Bin::Add, pf, one_f);
            let next_i = m.cast(head, Cast::Bitcast, next_f, i32t);
            m.set_phi(p, vec![(init_a, b1), (init_b, b2), (next_i, head)]);
            (p, m.cast(exit, Cast::Bitcast, p, f32t))
        };

        let (p_nsnan, u_nsnan) = make_loop_phi(&mut k.m, k_nsnan, k_ninf);
        let (p_msnan, u_msnan) = make_loop_phi(&mut k.m, k_msnan, k_ninf);
        let (p_ok, u_ok) = make_loop_phi(&mut k.m, k_qnan, k_ninf);
        let (p_nd, u_nd) = make_loop_phi(&mut k.m, k_ndenorm, k_qnan);
        k.m.terminate(head, Term::CondBr(more, head, exit));

        let s1 = k.m.bin(exit, Bin::Add, u_nsnan, u_msnan);
        let s2 = k.m.bin(exit, Bin::Add, u_ok, u_nd);
        let sum = k.m.bin(exit, Bin::Add, s1, s2);
        let out_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
        k.m.call(exit, k.writes, vec![k0, out_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(k.m.retype_float_phis());
        let ty_of = |v: V| -> Ty { k.m.type_of(v) };
        assert_eq!(ty_of(p_nsnan), i32t, "negative sNaN 0xff80_0001 must stay i32");
        assert_eq!(ty_of(p_msnan), i32t, "max-payload sNaN 0x7fbf_ffff must stay i32");
        assert_eq!(ty_of(p_ok), f32t, "0xffc0_0001 / 0xff80_0000 must retype to f32");
        assert_eq!(ty_of(p_nd), f32t, "0x8000_0001 / 0xffc0_0001 must retype to f32");

        let float_bits_in_phi = |phi: V| -> Vec<u32> {
            let V::Inst(id) = phi else { unreachable!() };
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            inc.iter()
                .filter_map(|&(v, _)| match v {
                    V::Const(c) => match k.m.consts[c as usize].1 {
                        Const::Float(b) => Some(b),
                        _ => None,
                    },
                    _ => None,
                })
                .collect()
        };
        assert_eq!(float_bits_in_phi(p_ok), vec![0xffc0_0001, 0xff80_0000]);
        assert_eq!(float_bits_in_phi(p_nd), vec![0x8000_0001, 0xffc0_0001]);
        k.m.write();
    }

    #[test]
    fn retype_float_phis_swapped_header_phis() {
        let mut results: Vec<[bool; 2]> = Vec::new();
        for p_first in [true, false] {
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let ra = k.m.call(k.b, k.reads, vec![k0, k0]);
            let rb = k.m.call(k.b, k.reads, vec![k0, k1]);
            let fa = k.m.cast(k.b, Cast::SiToFp, ra, f32t);
            let fb = k.m.cast(k.b, Cast::SiToFp, rb, f32t);
            let ba = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
            let bb = k.m.cast(k.b, Cast::Bitcast, fb, i32t);
            let l = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(k.b, Term::Br(l));

            let (p, q) = if p_first {
                (k.m.phi(l, i32t), k.m.phi(l, i32t))
            } else {
                let q = k.m.phi(l, i32t);
                let p = k.m.phi(l, i32t);
                (p, q)
            };
            k.m.set_phi(p, vec![(ba, k.b), (q, l)]);
            k.m.set_phi(q, vec![(bb, k.b), (p, l)]);
            let pf = k.m.cast(l, Cast::Bitcast, p, f32t);
            let qf = k.m.cast(l, Cast::Bitcast, q, f32t);
            let cnt = k.m.call(l, k.reads, vec![k1, k0]);
            let cont = k.m.cmp(l, pred::NE, cnt, k0);
            k.m.terminate(l, Term::CondBr(cont, l, exit));
            let sum = k.m.bin(exit, Bin::Add, pf, qf);
            let sum_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
            k.m.call(exit, k.writes, vec![k0, sum_i]);
            k.m.terminate(exit, Term::Ret);

            assert!(k.m.retype_float_phis());
            for phi in [p, q] {
                let V::Inst(id) = phi else { unreachable!() };
                assert_eq!(k.m.insts[id as usize].ty, f32t);
                let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                    panic!()
                };
                for v in inc.iter().map(|&(v, _)| v) {
                    assert_eq!(k.m.type_of(v), f32t);
                }
            }
            k.m.write();
            results.push([k.m.type_of(p) == f32t, k.m.type_of(q) == f32t]);
        }
        assert_eq!(results[0], [true, true]);
        assert_eq!(results[0], results[1]);
    }

    #[test]
    fn retype_float_phis_duplicate_pred_entries_stay_identical() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k_const, k_undef) = (k.m.i32(0), k.m.i32(0x3f80_0000), k.m.undef(i32t));
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, h, h));

        let p_const = k.m.phi(h, i32t);
        let p_undef = k.m.phi(h, i32t);
        k.m.set_phi(p_const, vec![(k_const, k.b), (k_const, k.b)]);
        k.m.set_phi(p_undef, vec![(k_undef, k.b), (k_undef, k.b)]);
        let f1 = k.m.cast(h, Cast::Bitcast, p_const, f32t);
        let f2 = k.m.cast(h, Cast::Bitcast, p_undef, f32t);
        let sum = k.m.bin(h, Bin::Add, f1, f2);
        let sum_i = k.m.cast(h, Cast::Bitcast, sum, i32t);
        k.m.call(h, k.writes, vec![k0, sum_i]);
        k.m.terminate(h, Term::Ret);

        assert!(k.m.retype_float_phis());
        for phi in [p_const, p_undef] {
            let V::Inst(id) = phi else { unreachable!() };
            assert_eq!(k.m.insts[id as usize].ty, f32t);
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            assert_eq!(inc.len(), 2);
            assert_eq!(inc[0], inc[1], "duplicate pred entries must stay identical V");
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_idempotent_and_no_f32_type() {
        // 1. i32-only module (no float type registered) returns false cleanly.
        let mut k = kit();
        let i32t = k.m.int(32);
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let p = k.m.phi(h, i32t);
        k.m.set_phi(p, vec![(r, k.b)]);
        k.m.call(h, k.writes, vec![k0, p]);
        k.m.terminate(h, Term::Ret);
        assert!(!k.m.retype_float_phis());
        k.m.write();

        // 2. Second call after retype returns false.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, kf) = (k2.m.i32(0), k2.m.f32(1.0f32.to_bits()));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let rf = k2.m.cast(k2.b, Cast::SiToFp, r, f32t);
        let rbi = k2.m.cast(k2.b, Cast::Bitcast, rf, i32t);
        let br_f = k2.m.cmp(k2.b, pred::NE, r, k0);
        let (b1, b2, j) = (k2.m.new_block(), k2.m.new_block(), k2.m.new_block());
        k2.m.terminate(k2.b, Term::CondBr(br_f, b1, b2));
        k2.m.terminate(b1, Term::Br(j));
        k2.m.terminate(b2, Term::Br(j));
        let phi = k2.m.phi(j, i32t);
        let one_bits = k2.m.i32(0x3f80_0000);
        k2.m.set_phi(phi, vec![(rbi, b1), (one_bits, b2)]);
        let used = k2.m.cast(j, Cast::Bitcast, phi, f32t);
        let sum = k2.m.bin(j, Bin::Add, used, kf);
        let sum_i = k2.m.cast(j, Cast::Bitcast, sum, i32t);
        k2.m.call(j, k2.writes, vec![k0, sum_i]);
        k2.m.terminate(j, Term::Ret);
        assert!(k2.m.retype_float_phis());
        assert!(!k2.m.retype_float_phis(), "second retype call must return false");
        k2.m.write();
    }

    #[test]
    fn bitcast_select_fold() {
        // 1. Fold `bitcast(select(c, bc(fa), undef_i)) -> select(c, fa, undef_f)`.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let fa = k.m.cast(k.b, Cast::SiToFp, r, f32t);
        let bc_fa = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
        let undef_i = k.m.undef(i32t);
        let sel = k.m.select(k.b, cond, bc_fa, undef_i);
        let bc_sel = k.m.cast(k.b, Cast::Bitcast, sel, f32t);
        let out_i = k.m.cast(k.b, Cast::FpToSi, bc_sel, i32t);
        k.m.call(k.b, k.writes, vec![k0, out_i]);
        k.m.terminate(k.b, Term::Ret);

        let V::Inst(sel_id) = bc_sel else { unreachable!() };
        k.m.optimise(FOLD | DEAD);
        assert!(matches!(
            k.m.insts[sel_id as usize].op,
            Op::Select(c, a, b) if c == cond && a == fa && matches!(b, V::Const(ci) if k.m.consts[ci as usize] == (f32t, Const::Undef))
        ));
        k.m.write();

        // 2. sNaN on second arm must refuse the fold WITHOUT leaking constants into `m.consts` from the first arm.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, k_one_bits, k_snan) = (k2.m.i32(0), k2.m.i32(0x3f80_0000), k2.m.i32(0x7f80_0001));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let cond = k2.m.cmp(k2.b, pred::NE, r, k0);
        let sel = k2.m.select(k2.b, cond, k_one_bits, k_snan);
        let bc_sel = k2.m.cast(k2.b, Cast::Bitcast, sel, f32t);
        let out_i = k2.m.cast(k2.b, Cast::FpToSi, bc_sel, i32t);
        k2.m.call(k2.b, k2.writes, vec![k0, out_i]);
        k2.m.terminate(k2.b, Term::Ret);

        let consts_before = k2.m.consts.len();
        let mut changed = false;
        let V::Inst(bc_id) = bc_sel else { unreachable!() };
        assert_eq!(k2.m.simplify(bc_id, &[], &mut changed), None);
        assert!(!changed, "sNaN second arm must not fold");
        assert_eq!(
            k2.m.consts.len(),
            consts_before,
            "failed select-bitcast fold must not leak first-arm f32 constant"
        );
    }
}

/// Cycle 19.2's `LARP_OPT_STRENGTH_REDUCE_MUL`: a 32-bit `mul` by a constant
/// becomes shifts and adds, bit-exact for every input, and nothing else moves.
#[cfg(test)]
mod strength_reduce_tests {
    use super::*;

    /// The constants the pass rewrites: powers of two and the common struct
    /// strides two bits wide.
    const TARGETS: [u32; 25] = [
        2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1 << 20, 1 << 30, //
        3, 5, 6, 9, 10, 12, 17, 18, 20, 24, 36, 40, 48,
    ];
    /// Values around every wrap, sign and bit boundary.
    const EDGES: [u32; 10] = [
        0,
        1,
        7,
        255,
        1024,
        0x1234_5678,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_0000,
        u32::MAX,
    ];

    /// The pass's arithmetic on plain numbers, as the emitted shifts and adds
    /// compute it.
    fn reduced(x: u32, c: u32) -> u32 {
        if c.is_power_of_two() {
            x.wrapping_shl(c.trailing_zeros())
        } else {
            let lo = c.trailing_zeros();
            let hi = (c ^ (1 << lo)).trailing_zeros();
            x.wrapping_shl(hi).wrapping_add(x.wrapping_shl(lo))
        }
    }

    /// The switch as it was, put back when dropped.
    struct Switch(Option<bool>);

    impl Drop for Switch {
        fn drop(&mut self) {
            crate::emit::TEST_STRENGTH_REDUCE_MUL.set(self.0);
        }
    }

    fn switch(on: bool) -> Switch {
        Switch(crate::emit::TEST_STRENGTH_REDUCE_MUL.replace(Some(on)))
    }

    /// A module whose `main` multiplies a loaded value by the constant `c`, and
    /// the multiply's id.
    fn module_with_mul(c: u32) -> (Module, u32) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let z = m.i32(0);
        let x = m.call(b, reads, vec![z, z]);
        let k = m.i32(c);
        let V::Inst(id) = m.bin(b, Bin::Mul, x, k) else {
            unreachable!()
        };
        m.terminate(b, Term::Ret);
        (m, id)
    }

    /// Powers of two and the two-bit strides are exactly what plain `u32`
    /// multiplication gives, across every edge and wrap.
    #[test]
    fn every_target_constant_is_bit_exact() {
        for c in TARGETS {
            for x in EDGES {
                assert_eq!(
                    reduced(x, c),
                    x.wrapping_mul(c),
                    "{x:#010x} * {c:#010x}"
                );
            }
        }
        // Exhaustive over a slice of the low bits as well: every `x` of 12 bits and
        // every target constant, the stride arithmetic's own carries included.
        for c in TARGETS {
            for x in 0..(1u32 << 12) {
                assert_eq!(reduced(x, c), x.wrapping_mul(c), "{x:#x} * {c:#x}");
            }
        }
    }

    /// A power of two becomes one shift; a two-bit stride becomes two shifts
    /// (or a shift and the value itself) and an add, and no `mul` remains.
    #[test]
    fn the_ir_becomes_shifts_and_an_add_and_no_multiply_stays() {
        let _on = switch(true);
        for c in TARGETS {
            let (mut m, id) = module_with_mul(c);
            assert!(m.strength_reduce_mul(), "{c:#x} is rewritten");
            match m.insts[id as usize].op {
                Op::Bin(Bin::Shl, _, _) => assert!(
                    c.is_power_of_two(),
                    "{c:#x}: only a power of two is a bare shift"
                ),
                Op::Bin(Bin::Add, a, b) => {
                    assert!(!c.is_power_of_two(), "{c:#x}: a two-bit stride is an add");
                    let operands = [a, b];
                    let shifts = operands.iter().filter(|&&v| match v {
                        V::Inst(i) => matches!(m.insts[i as usize].op, Op::Bin(Bin::Shl, _, _)),
                        _ => false,
                    });
                    assert!(shifts.count() >= 1, "{c:#x}: the add's operands are shifts");
                }
                ref other => panic!("{c:#x}: {other:?}"),
            }
            assert!(
                !m.insts.iter().any(|i| matches!(i.op, Op::Bin(Bin::Mul, ..))),
                "{c:#x}: a multiply remains"
            );
        }
    }

    /// `* 0`, `* 1`, three-bit and larger constants, and a run with the switch
    /// off keep their multiply: the pass never bloats code it cannot simplify.
    #[test]
    fn other_constants_and_the_off_switch_keep_the_multiply() {
        let _on = switch(true);
        for c in [0u32, 1, 7, 11, 13, 100, 0xFFFF] {
            let (mut m, id) = module_with_mul(c);
            assert!(!m.strength_reduce_mul(), "{c:#x} is left as it is");
            assert!(
                matches!(m.insts[id as usize].op, Op::Bin(Bin::Mul, ..)),
                "{c:#x} stays a multiply"
            );
        }
        drop(_on);
        let _off = switch(false);
        let (mut m, id) = module_with_mul(8);
        assert!(!m.strength_reduce_mul(), "the switch off rewrites nothing");
        assert!(matches!(m.insts[id as usize].op, Op::Bin(Bin::Mul, ..)));
    }
}

/// Cycle 19.3a's cone sinking (`OPT_V3_CONE_SINKING`, `0x200`): pure
/// per-lane work read after a long-latency stall moves past it when ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â and
/// only when ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â that strictly lowers the slots live at the stall.
#[cfg(test)]
mod cone_sinking_tests {
    use super::tests::kit;
    use super::*;

    /// The third optimizer and the pressure as the test sets them, put back
    /// when dropped.
    struct Guard {
        v3: Option<bool>,
        pressure: Option<u32>,
    }

    impl Guard {
        fn set(on: bool, pressure: u32) -> Self {
            Self {
                v3: crate::emit::TEST_OPT_V3.replace(Some(on)),
                pressure: crate::emit::TEST_SINK_PRESSURE.replace(Some(pressure)),
            }
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            crate::emit::TEST_OPT_V3.set(self.v3);
            crate::emit::TEST_SINK_PRESSURE.set(self.pressure);
        }
    }

    /// The positions in block `b` of the instructions `f` picks, in order.
    fn places(m: &Module, b: usize, f: impl Fn(&Module, u32) -> bool) -> Vec<usize> {
        m.blocks[b]
            .body
            .iter()
            .enumerate()
            .filter(|&(_, &i)| f(m, i))
            .map(|(p, _)| p)
            .collect()
    }

    /// How many instructions of the module's blocks `f` picks (an
    /// instruction [`DEAD`] dropped stays in `insts` but in no block).
    fn count(m: &Module, f: impl Fn(&Module, u32) -> bool) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| b.phis.iter().chain(b.body.iter()))
            .filter(|&&i| f(m, i))
            .count()
    }

    fn is_and(m: &Module, i: u32) -> bool {
        matches!(m.insts[i as usize].op, Op::Bin(Bin::And, ..))
    }

    fn is_shr(m: &Module, i: u32) -> bool {
        matches!(m.insts[i as usize].op, Op::Bin(Bin::LShr, ..))
    }

    fn is_add(m: &Module, i: u32) -> bool {
        matches!(m.insts[i as usize].op, Op::Bin(Bin::Add, ..))
    }

    fn is_call(m: &Module, i: u32, name: &str) -> bool {
        match &m.insts[i as usize].op {
            Op::Call(f, _) => m.funcs[*f as usize].name == name,
            _ => false,
        }
    }

    /// `x = load; u = lshr(x, 8); r = and(u, 0xFF); s = load; sum = r + s;
    /// store(sum, x)`: `x` is ALREADY live across `s` (e.g. packed G-buffer
    /// word needed again after the second load), so sinking the two-op unpack
    /// cone retires `r` (`retired = 1`) while adding `0` new live inputs across
    /// the stall (`added = 0`, strictly net-reducing!).
    fn unpack_across_a_load() -> Module {
        let mut k = kit();
        let b = k.b;
        let (z, one, eight, mask) = (k.m.i32(0), k.m.i32(1), k.m.i32(8), k.m.i32(0xFF));
        let x = k.m.call(b, k.reads, vec![z, z]);
        let u = k.m.bin(b, Bin::LShr, x, eight);
        let r = k.m.bin(b, Bin::And, u, mask);
        let s = k.m.call(b, k.reads, vec![one, z]);
        let sum = k.m.bin(b, Bin::Add, r, s);
        k.m.call(b, k.writes, vec![sum, x]);
        k.m.terminate(b, Term::Ret);
        k.m
    }

    #[test]
    fn cone_sinking_retires_pure_unpack_cone_across_load_stall() {
        // Off: the unpack stays before the load, as the title wrote it.
        let mut off = unpack_across_a_load();
        off.optimise(DEAD);
        let before = places(&off, 0, is_and);
        assert_eq!(before.len(), 1, "{:?}", off.blocks[0].body);
        let loads = places(&off, 0, |m, i| is_call(m, i, "dx.op.bufferLoad.i32"));
        assert!(before[0] < loads[1], "before the second load: {:?}", off.blocks[0].body);

        // On: the cone is cloned past the load, the originals die with it,
        // and the slots live across the load drop from two to one.
        let _on = Guard::set(true, 1);
        let mut on = unpack_across_a_load();
        on.optimise(DEAD);
        let ands = places(&on, 0, is_and);
        let loads = places(&on, 0, |m, i| is_call(m, i, "dx.op.bufferLoad.i32"));
        assert_eq!(ands.len(), 1, "one unpack: {:?}", on.blocks[0].body);
        assert_eq!(count(&on, is_shr), 1, "one shift: {:?}", on.blocks[0].body);
        assert!(
            ands[0] > loads[1],
            "the unpack now stands past both loads: {:?}",
            on.blocks[0].body
        );
        // The loads themselves are untouched, and the store still writes the
        // sum of the same unpack and load.
        assert_eq!(count(&on, |m, i| is_call(m, i, "dx.op.bufferLoad.i32")), 2);
        assert_eq!(count(&on, is_add), 1);
    }

    #[test]
    fn cone_sinking_refuses_non_reducing_cone() {
        // `r = x + y` reads two values that are not live across the load:
        // moving it would only add them to the load's live set.
        let _on = Guard::set(true, 1);
        let mut k = kit();
        let b = k.b;
        let (z, one, two) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let x = k.m.call(b, k.reads, vec![z, z]);
        let y = k.m.call(b, k.reads, vec![one, z]);
        let r = k.m.bin(b, Bin::Add, x, y);
        let s = k.m.call(b, k.reads, vec![two, z]);
        let sum = k.m.bin(b, Bin::Add, r, s);
        k.m.call(b, k.writes, vec![sum, sum]);
        k.m.terminate(b, Term::Ret);
        k.m.optimise(DEAD);
        let adds = places(&k.m, 0, is_add);
        let loads = places(&k.m, 0, |m, i| is_call(m, i, "dx.op.bufferLoad.i32"));
        assert_eq!(adds.len(), 2, "{:?}", k.m.blocks[0].body);
        assert!(
            adds[0] < loads[2],
            "the two-input cone stays before the third load: {:?}",
            k.m.blocks[0].body
        );
    }

    #[test]
    fn cone_sinking_never_sinks_into_a_deeper_loop() {
        // `r` is computed before the loop and read in its body: sinking it
        // into the header would compute it on every trip, so it stays put
        // however much pressure the body carries.
        let mut k = kit();
        let (b0, b1, b2) = (k.b, k.m.new_block(), k.m.new_block());
        let (z, one, mask) = (k.m.i32(0), k.m.i32(1), k.m.i32(0x7F));
        let x = k.m.call(b0, k.reads, vec![z, z]);
        let r = k.m.bin(b0, Bin::Add, x, one);
        k.m.terminate(b0, Term::Br(b1));
        let s = k.m.call(b1, k.reads, vec![one, z]);
        let y = k.m.bin(b1, Bin::And, s, mask);
        let sum = k.m.bin(b1, Bin::Add, r, y);
        let again = k.m.cmp(b1, pred::NE, y, z);
        k.m.terminate(b1, Term::CondBr(again, b1, b2));
        k.m.call(b2, k.writes, vec![sum, sum]);
        k.m.terminate(b2, Term::Ret);
        let _on = Guard::set(true, 1);
        k.m.optimise(DEAD);
        let adds = places(&k.m, b0, is_add);
        assert_eq!(
            adds.len(),
            1,
            "the pre-loop add stays in the entry: {:?}",
            k.m.blocks[b0].body
        );
        assert!(
            places(&k.m, b1, is_and).len() == 1 && places(&k.m, b1, is_add).len() == 1,
            "nothing was cloned into the loop: {:?}",
            k.m.blocks[b1].body
        );
        assert_eq!(count(&k.m, is_add), 2, "the sum and the pre-loop add remain");
    }

    #[test]
    fn cone_sinking_preserves_rayquery_proceed_and_sinks_material_unpack() {
        // The console ray query's loop: the material unpack computed before
        // it is read only by the hit block, so it sinks there, and the
        // `Proceed` call and the branch on its `i1` are untouched.
        let mut k = kit();
        let (b0, b1, b2) = (k.b, k.m.new_block(), k.m.new_block());
        let i1t = k.m.int(1);
        let pty = k.m.func_ty(i1t, vec![]);
        k.m.ptr(pty);
        let proceed = k.m.function("dx.op.rayQuery_Proceed", pty, Some(Attr::ReadNone), false);
        let (z, eight, mask) = (k.m.i32(0), k.m.i32(8), k.m.i32(0xFF));
        let x = k.m.call(b0, k.reads, vec![z, z]);
        let u = k.m.bin(b0, Bin::LShr, x, eight);
        let r = k.m.bin(b0, Bin::And, u, mask);
        k.m.terminate(b0, Term::Br(b1));
        let p = k.m.call(b1, proceed, vec![]);
        k.m.terminate(b1, Term::CondBr(p, b1, b2));
        k.m.call(b2, k.writes, vec![r, x]);
        k.m.terminate(b2, Term::Ret);
        let _on = Guard::set(true, 1);
        k.m.optimise(DEAD);
        // The traversal is exactly as the lowering wrote it.
        assert_eq!(count(&k.m, |m, i| is_call(m, i, "dx.op.rayQuery_Proceed")), 1);
        assert_eq!(
            k.m.blocks[b1].term.map(|t| matches!(t, Term::CondBr(..))),
            Some(true),
            "the branch on its i1 stays"
        );
        // The unpack moved into the hit block, and the original is reclaimed.
        assert!(places(&k.m, b0, is_and).is_empty(), "{:?}", k.m.blocks[b0].body);
        let ands = places(&k.m, b2, is_and);
        assert_eq!(ands.len(), 1, "the unpack stands in the hit block: {:?}", k.m.blocks[b2].body);
        assert_eq!(count(&k.m, is_and), 1);
        assert_eq!(count(&k.m, is_shr), 1);
    }

    #[test]
    fn cone_sinking_diamond_dag_preserves_ssa_order() {
        // Diamond cone: `a = x >> 8`, `b = a + x`, `r = a ^ b` (root reads both `a` and `b`,
        // while `b` also reads `a`). BFS + reverse would place `b` before `a` (invalid SSA);
        // RPO/def_pos sort must keep `a` strictly before `b` and `b` before `r`.
        let mut k = kit();
        let b = k.b;
        let (z, one, eight) = (k.m.i32(0), k.m.i32(1), k.m.i32(8));
        let x = k.m.call(b, k.reads, vec![z, z]);
        let a = k.m.bin(b, Bin::LShr, x, eight);
        let bval = k.m.bin(b, Bin::Add, a, x);
        let r = k.m.bin(b, Bin::Xor, a, bval);
        let s = k.m.call(b, k.reads, vec![one, z]);
        let out = k.m.bin(b, Bin::Add, r, s);
        k.m.call(b, k.writes, vec![out, x]);
        k.m.terminate(b, Term::Ret);
        let _on = Guard::set(true, 1);
        k.m.optimise(DEAD);
        // Verify EVERY instruction in block 0 reads only operands defined strictly earlier!
        let mut seen = HashSet::new();
        for &id in &k.m.blocks[0].body {
            let mut bad = false;
            for_each_operand(&k.m.insts[id as usize].op, |v| {
                if let V::Inst(u) = v && !seen.contains(&u) {
                    bad = true;
                }
            });
            assert!(!bad, "SSA dominance violated at inst {id} in {:?}", k.m.blocks[0].body);
            seen.insert(id);
        }
        let loads = places(&k.m, 0, |m, i| is_call(m, i, "dx.op.bufferLoad.i32"));
        let xors = places(&k.m, 0, |m, i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Xor, ..)));
        assert_eq!(xors.len(), 1);
        assert!(xors[0] > loads[1], "diamond cone sank past load: {:?}", k.m.blocks[0].body);
    }
}
