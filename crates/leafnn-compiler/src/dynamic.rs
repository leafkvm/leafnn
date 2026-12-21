// SPDX-License-Identifier: AGPL-3.0-only
//! Dynamic-shape model freezing (`PreparedModel`) and runtime/host shape
//! specialization (`Specializer` -> `ResidentPlan`) over a shared resident
//! weight bank.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

use rknpu2c_core::backend::coefs::align_up;
use rknpu2c_core::backend::emit::{collect_io_metadata, encode_commands_resident};
use rknpu2c_core::ir::engine::LutSpec;
use rknpu2c_core::ir::graph::{Graph, TensorRole};
use rknpu2c_core::ir::schedule::{ScheduledProgram, ALIGN_ARENA};
use rknpu2c_core::ir::shape_prop::rewrite_input_shapes;
use rknpu2c_core::pipeline::CompileOptions;
use rknpu2c_core::target::TargetSpec;
use rknpu2c_core::transformation::lowering::graph_to_engine::lower_graph_to_engine;
use rknpu2c_core::transformation::passes::lut_materialize::{collect_lut_cache, LutCacheKey};
use rknpu2c_core::transformation::passes::mixed_precision::MixedPrecisionPass;
use rknpu2c_core::transformation::passes::pack_coefs::{
    extract_resident_bank, PackCoefsPass, PrepackedCoefs,
};
use rknpu2c_core::transformation::passes::weight_compress::WeightCompressPass;
use rknpu2c_core::transformation::passes::{
    register_command_verify_passes, register_engine_passes, register_engine_passes_with_luts,
    register_graph_passes, register_resident_schedule_passes, CommandPassManager,
    EnginePassManager, GraphPassManager, SchedulePassManager,
};

use crate::TensorBinding;

/// 16-byte file magic + version for frozen `PreparedModel` + `resident_bank` artifacts.
pub const PLAN_ARTIFACT_MAGIC: &[u8; 16] = b"RKNPU2C-PLAN-V1\0";

/// Default shared uniform depthwise pool capacity (192 KiB, covers up to 1920x1088 GAP).
pub const DEFAULT_UNIFORM_POOL_BYTES: usize = 192 * 1024;

/// Constraint on a single tensor dimension checked before specialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DimBound {
    /// Dimension must equal this exact value.
    Fixed(usize),
    /// Dimension must lie in `[min, max]` and satisfy `(dim - min) % step == 0` (`step >= 1`).
    Range {
        min: usize,
        max: usize,
        step: usize,
    },
}

impl DimBound {
    pub fn validate(&self, dim: usize, input_idx: usize, axis: usize) -> Result<()> {
        match *self {
            Self::Fixed(expected) => {
                ensure!(
                    dim == expected,
                    "input {input_idx} axis {axis}: expected {expected}, got {dim}"
                );
            }
            Self::Range { min, max, step } => {
                ensure!(
                    step >= 1 && min <= max,
                    "input {input_idx} axis {axis}: invalid DimBound Range({min}..={max}, step={step})"
                );
                ensure!(
                    (min..=max).contains(&dim) && (dim - min).is_multiple_of(step),
                    "input {input_idx} axis {axis}: dim {dim} outside [{min}..={max}] (step={step})"
                );
            }
        }
        Ok(())
    }
}

/// Per-input dimension constraints validated by [`Specializer::compile_shapes`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputShapeBounds {
    pub dims: Vec<DimBound>,
}

impl InputShapeBounds {
    pub fn new(dims: Vec<DimBound>) -> Self {
        Self { dims }
    }

    pub fn validate(&self, shape: &[usize], input_idx: usize) -> Result<()> {
        ensure!(
            shape.len() == self.dims.len(),
            "input {input_idx}: expected rank {}, got {}",
            self.dims.len(),
            shape.len()
        );
        for (axis, (bound, &dim)) in self.dims.iter().zip(shape).enumerate() {
            bound.validate(dim, input_idx, axis)?;
        }
        Ok(())
    }
}

/// Serializable frozen model template paired with a 64-byte-aligned resident weight bank.
///
/// The template holds the shape-parametric Graph IR (with pre-packed static weights stripped),
/// the `PrepackedCoefs` index into the resident bank, and precomputed LUT specs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedModel {
    pub target: String,
    pub fp16_io: bool,
    pub fp16_layers: Vec<String>,
    pub auto_hybrid: bool,
    pub hybrid_ratio: f32,
    pub graph: Graph,
    pub prepacked: PrepackedCoefs,
    pub resident_size: u32,
    pub resident_bank_crc32: u32,
    #[serde(default)]
    pub input_bounds: Vec<InputShapeBounds>,
    pub luts: Vec<(LutCacheKey, LutSpec)>,
}

impl PreparedModel {
    /// Freeze a quantized `Graph` into a `PreparedModel` template plus its
    /// 64-byte-aligned `resident_bank` bytes.
    ///
    /// `uniform_pool_bytes` reserves a trailing repeating `[127, 127, 0, 0]` region
    /// inside `resident_bank` shared by all constant-127 INT8 AvgPool/GlobalAvgPool
    /// depthwise convolutions (set to `0` to disable).
    pub fn freeze(
        graph: &Graph,
        target: &TargetSpec,
        options: &CompileOptions,
        uniform_pool_bytes: usize,
    ) -> Result<(Self, Vec<u8>)> {
        let mut template_graph = graph.clone();
        // Run reference compile on a clone so GlobalAvgPool / spatial ops remain
        // un-lowered (shape-parametric) in `template_graph`.
        let mut ref_graph = template_graph.clone();

        let mp = build_mixed_precision(
            &options.fp16_layers,
            options.auto_hybrid,
            options.hybrid_ratio,
            options.fp16_io,
        );
        let mut gpm = GraphPassManager::new();
        register_graph_passes(&mut gpm, mp);
        gpm.run(&mut ref_graph, target, false)?;

        let mut eng = lower_graph_to_engine(&ref_graph, target, false)?;
        let mut epm = EnginePassManager::new();
        register_engine_passes(&mut epm, options.fp16_io);
        epm.run(&mut eng, target, false)?;

        let luts = collect_lut_cache(&eng);

        // Pack (and optionally compress) weights once on the reference graph.
        let mut sched = ScheduledProgram::from_engine(&eng, &ref_graph)?;
        let mut spm = SchedulePassManager::new();
        spm.add(rknpu2c_core::transformation::passes::cna_views::ResolveCnaViewsPass);
        spm.add(PackCoefsPass::new(options.fp16_io));
        spm.add(rknpu2c_core::transformation::passes::verify::VerifyWeightsPass);
        if options.compress_weight {
            spm.add(WeightCompressPass);
            spm.add(rknpu2c_core::transformation::passes::verify::VerifyWeightsPass);
        }
        spm.run(&mut sched, target, false)?;

        // Only hoist weights that exist in `template_graph` (never synthesized pooling weights).
        let template_consts: HashSet<String> = template_graph
            .tensors
            .iter()
            .filter(|t| t.role == TensorRole::Constant)
            .map(|t| t.name.clone())
            .collect();

        let (prepacked, resident_bank, strippable) =
            extract_resident_bank(&sched, &template_consts, uniform_pool_bytes)?;

        // Strip bulky raw bytes from template tensors whose packed weights are resident
        // (and drop unused fp32_const across the template unless FP16 mixed precision is active).
        let keep_fp32 = !options.fp16_layers.is_empty() || options.auto_hybrid;
        for t in &mut template_graph.tensors {
            if !keep_fp32 {
                t.fp32_const = None;
            }
            if strippable.contains(&t.name) {
                t.const_data = None;
            }
        }

        let resident_size = u32::try_from(resident_bank.len())
            .context("resident_bank exceeds 4 GiB DMA address space")?;
        let resident_bank_crc32 = crc32fast::hash(&resident_bank);

        Ok((
            Self {
                target: target.name.to_string(),
                fp16_io: options.fp16_io,
                fp16_layers: options.fp16_layers.clone(),
                auto_hybrid: options.auto_hybrid,
                hybrid_ratio: options.hybrid_ratio,
                graph: template_graph,
                prepacked,
                resident_size,
                resident_bank_crc32,
                input_bounds: Vec::new(),
                luts,
            },
            resident_bank,
        ))
    }

    /// Serialize `PreparedModel` + 64-byte-aligned `resident_bank` into a single
    /// self-contained binary artifact:
    /// `[16B magic][8B json_len LE][json_bytes][zero pad to 64B][resident_bank]`.
    pub fn to_bytes(&self, resident_bank: &[u8]) -> Result<Vec<u8>> {
        ensure!(
            resident_bank.len() == self.resident_size as usize,
            "resident_bank length {} != expected resident_size {}",
            resident_bank.len(),
            self.resident_size
        );
        ensure!(
            resident_bank.len().is_multiple_of(ALIGN_ARENA),
            "resident_bank must be {ALIGN_ARENA}-byte aligned"
        );
        let meta = serde_json::to_vec(self).context("serialize PreparedModel metadata")?;
        let header_and_meta = 16 + 8 + meta.len();
        let bank_start = align_up(header_and_meta, ALIGN_ARENA);

        let mut out = Vec::with_capacity(bank_start + resident_bank.len());
        out.extend_from_slice(PLAN_ARTIFACT_MAGIC);
        out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        out.extend_from_slice(&meta);
        out.resize(bank_start, 0);
        out.extend_from_slice(resident_bank);
        Ok(out)
    }

    /// Deserialize a binary artifact produced by [`Self::to_bytes`], returning the
    /// `PreparedModel` and a zero-copy slice of the 64-byte-aligned `resident_bank`.
    pub fn from_bytes(bytes: &[u8]) -> Result<(Self, &[u8])> {
        ensure!(bytes.len() >= 24, "artifact too short");
        ensure!(
            &bytes[..16] == PLAN_ARTIFACT_MAGIC,
            "unrecognized plan artifact magic"
        );
        let meta_len = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
        let meta_end = 24usize
            .checked_add(meta_len)
            .context("plan metadata length overflow")?;
        let bank_start = align_up(meta_end, ALIGN_ARENA);
        ensure!(bytes.len() >= bank_start, "truncated plan artifact metadata");

        let model: Self = serde_json::from_slice(&bytes[24..meta_end])
            .context("deserialize PreparedModel metadata")?;
        let bank = &bytes[bank_start..];
        ensure!(
            bank.len() == model.resident_size as usize,
            "resident_bank length {} != metadata resident_size {}",
            bank.len(),
            model.resident_size
        );
        ensure!(
            bank.len().is_multiple_of(ALIGN_ARENA),
            "resident_bank is not {ALIGN_ARENA}-byte aligned"
        );
        let actual_crc = crc32fast::hash(bank);
        ensure!(
            actual_crc == model.resident_bank_crc32,
            "resident_bank CRC32 mismatch: expected {:#010x}, got {:#010x}",
            model.resident_bank_crc32,
            actual_crc
        );
        Ok((model, bank))
    }

    /// Validate candidate input shapes against [`Self::input_bounds`] (when non-empty).
    pub fn validate_input_shapes(&self, input_shapes: &[Vec<usize>]) -> Result<()> {
        if self.input_bounds.is_empty() {
            return Ok(());
        }
        ensure!(
            input_shapes.len() == self.input_bounds.len(),
            "expected {} input shape(s), got {}",
            self.input_bounds.len(),
            input_shapes.len()
        );
        for (idx, (bounds, shape)) in self.input_bounds.iter().zip(input_shapes).enumerate() {
            bounds.validate(shape, idx)?;
        }
        Ok(())
    }
}

/// Per-shape execution plan emitted against a shared resident weight bank.
///
/// Unified DMA arena layout (offsets relative to `task_base_address`):
/// ```text
/// [0              .. resident_size)                  Resident Weight Bank (uploaded once)
/// [misc_offset    .. misc_offset + dynamic_misc)     Dynamic Misc (biases/scales/LUTs)
/// [weight_offset  .. weight_offset + dynamic_weights) Dynamic Owned Weights (if any)
/// [scratch_offset .. scratch_offset + scratch_size)  Scratch / I/O Arena
/// [regcmd_offset  .. total_arena_size)               RegCmd Stream
/// ```
#[derive(Clone, Debug)]
pub struct ResidentPlan {
    pub tasks: Vec<u8>,
    pub regcmd: Vec<u8>,
    pub dynamic_misc: Vec<u8>,
    pub dynamic_weights: Vec<u8>,
    pub task_count: u32,
    pub resident_size: u32,
    pub resident_bank_crc32: u32,
    pub misc_offset: u32,
    pub weight_offset: u32,
    pub scratch_offset: u32,
    pub scratch_size: u32,
    pub regcmd_offset: u32,
    pub total_arena_size: u32,
    /// Dynamic (per-execution) arena span starting at `resident_size` (`total_arena_size - resident_size`).
    pub total_dynamic_bytes: u32,
    pub inputs: Vec<TensorBinding>,
    pub outputs: Vec<TensorBinding>,
    /// Stage timings in microseconds: `[shape+graph+engine, schedule, emit, verify, total]`.
    pub stage_us: [u64; 5],
}

/// Fast per-shape specializer backed by a frozen [`PreparedModel`].
pub struct Specializer {
    model: PreparedModel,
    target: TargetSpec,
    lut_cache: HashMap<LutCacheKey, LutSpec>,
}

impl Specializer {
    pub fn new(model: PreparedModel) -> Result<Self> {
        let target = TargetSpec::from_name(&model.target)?;
        let lut_cache: HashMap<LutCacheKey, LutSpec> = model.luts.iter().cloned().collect();
        Ok(Self {
            model,
            target,
            lut_cache,
        })
    }

    pub fn model(&self) -> &PreparedModel {
        &self.model
    }

    /// Convenience helper for single-input 4D NCHW models: specialize for `(h, w)`
    /// while preserving `(N, C)` from the frozen template.
    pub fn compile_hw(&self, h: usize, w: usize, verify_commands: bool) -> Result<ResidentPlan> {
        ensure!(
            self.model.graph.inputs.len() == 1,
            "compile_hw requires a single-input graph (got {} inputs)",
            self.model.graph.inputs.len()
        );
        let ref_shape = &self.model.graph.tensor(self.model.graph.inputs[0]).shape;
        ensure!(
            ref_shape.len() == 4,
            "compile_hw requires a 4D NCHW input (got {:?})",
            ref_shape
        );
        let new_shape = vec![ref_shape[0], ref_shape[1], h, w];
        self.compile_shapes(&[new_shape], verify_commands)
    }

    /// Specialize the frozen template for arbitrary external input shapes.
    pub fn compile_shapes(
        &self,
        input_shapes: &[Vec<usize>],
        verify_commands: bool,
    ) -> Result<ResidentPlan> {
        let t0 = Instant::now();
        self.model.validate_input_shapes(input_shapes)?;
        let mut graph = self.model.graph.clone();
        rewrite_input_shapes(&mut graph, input_shapes)?;

        let mp = build_mixed_precision(
            &self.model.fp16_layers,
            self.model.auto_hybrid,
            self.model.hybrid_ratio,
            self.model.fp16_io,
        );
        let mut gpm = GraphPassManager::new();
        register_graph_passes(&mut gpm, mp);
        gpm.run(&mut graph, &self.target, false)?;

        let mut eng = lower_graph_to_engine(&graph, &self.target, false)?;
        let mut epm = EnginePassManager::new();
        register_engine_passes_with_luts(&mut epm, self.model.fp16_io, self.lut_cache.clone());
        epm.run(&mut eng, &self.target, false)?;
        let t1 = Instant::now();

        let mut sched = ScheduledProgram::from_engine(&eng, &graph)?;
        let mut spm = SchedulePassManager::new();
        register_resident_schedule_passes(
            &mut spm,
            self.model.fp16_io,
            self.model.prepacked.clone(),
            self.model.resident_size,
        );
        let analyses = spm.run(&mut sched, &self.target, false)?;
        let (deps, sync_plan) = analyses.into_commands(sched.scratch_offset)?;
        let t2 = Instant::now();

        let encoded = encode_commands_resident(
            &mut sched,
            &self.target,
            self.model.fp16_io,
            &sync_plan,
        )?;
        let t3 = Instant::now();

        if verify_commands {
            let mut cpm = CommandPassManager::default();
            register_command_verify_passes(&mut cpm, deps);
            cpm.run(&sched, &encoded, false)?;
        }
        let t4 = Instant::now();

        let (dynamic_misc, dynamic_weights) = materialize_dynamic_blobs(&sched);
        let (io_ffis, io_names) = collect_io_metadata(&sched);
        let num_in = graph.inputs.len();
        let mut inputs = Vec::with_capacity(num_in);
        let mut outputs = Vec::with_capacity(io_ffis.len().saturating_sub(num_in));
        for (idx, (meta, name)) in io_ffis.into_iter().zip(io_names).enumerate() {
            let binding = TensorBinding::from_io_meta(&meta, name, sched.scratch_offset);
            if idx < num_in {
                inputs.push(binding);
            } else {
                outputs.push(binding);
            }
        }

        let total_arena_size = sched
            .regcmd_offset
            .checked_add(sched.regcmd_size)
            .context("total arena size overflow")?;
        let total_dynamic_bytes = total_arena_size
            .checked_sub(self.model.resident_size)
            .context("total arena size smaller than resident_size")?;

        Ok(ResidentPlan {
            task_count: sched.task_packed.len() as u32,
            tasks: encoded.tasks,
            regcmd: encoded.registers,
            dynamic_misc,
            dynamic_weights,
            resident_size: self.model.resident_size,
            resident_bank_crc32: self.model.resident_bank_crc32,
            misc_offset: sched.misc_offset,
            weight_offset: sched.weight_offset,
            scratch_offset: sched.scratch_offset,
            scratch_size: sched.internal_size,
            regcmd_offset: sched.regcmd_offset,
            total_arena_size,
            total_dynamic_bytes,
            inputs,
            outputs,
            stage_us: [
                (t1 - t0).as_micros() as u64,
                (t2 - t1).as_micros() as u64,
                (t3 - t2).as_micros() as u64,
                (t4 - t3).as_micros() as u64,
                (t4 - t0).as_micros() as u64,
            ],
        })
    }
}

fn build_mixed_precision(
    fp16_layers: &[String],
    auto_hybrid: bool,
    hybrid_ratio: f32,
    fp16_io: bool,
) -> Option<MixedPrecisionPass> {
    (!fp16_layers.is_empty() || auto_hybrid).then(|| {
        MixedPrecisionPass::new(
            fp16_layers.iter().cloned(),
            auto_hybrid,
            hybrid_ratio,
            fp16_io,
        )
    })
}

/// Materialize dynamic Misc (biases/BN/LUT tables) and any non-resident owned weights
/// at their arena-relative offsets (`misc_offset` and `weight_offset`).
fn materialize_dynamic_blobs(prog: &ScheduledProgram<'_>) -> (Vec<u8>, Vec<u8>) {
    let mut misc = vec![0u8; prog.misc_size as usize];
    let mut weights = vec![0u8; prog.weight_size as usize];

    for op in &prog.ops {
        if let Some(ref b) = op.packed.biases {
            if let Some(rel) = op.packed.bias_arena_off.checked_sub(prog.misc_offset) {
                let start = rel as usize;
                if start + b.len() <= misc.len() {
                    misc[start..start + b.len()].copy_from_slice(b);
                }
            }
        }
        if let Some(w_bytes) = op.packed.weights.as_ref().and_then(|w| w.as_owned()) {
            if let Some(rel) = op.packed.weight_arena_off.checked_sub(prog.weight_offset) {
                let start = rel as usize;
                if start + w_bytes.len() <= weights.len() {
                    weights[start..start + w_bytes.len()].copy_from_slice(w_bytes);
                }
            }
        }
    }

    (misc, weights)
}

