// SPDX-License-Identifier: AGPL-3.0-only
#![forbid(unsafe_code)]
//! Host-side compiler CLI for LeafNN (`leafnn-compile`):
//! - `leafnn-compile rknn <input> <output> ...`: compile ONNX to standard static `.rknn`
//! - `leafnn-compile plan <input> <output> ...`: freeze ONNX into a `.rkp` dynamic template + resident bank

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

use leafnn_compiler::{PreparedModel, DEFAULT_UNIFORM_POOL_BYTES};
use rknpu2c_core::pipeline::compile_graph;
use rknpu2c_quant::cli::{build_compile_options, CommonCompileArgs, ProfileArgs};
use rknpu2c_quant::onnx::load_onnx;

#[derive(Parser, Debug)]
#[command(
    name = "leafnn-compile",
    version,
    about = "Host-side ONNX compiler for LeafNN (static RKNN and dynamic plan freezing)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Compile an ONNX model to a standard static RKNN v1004 file.
    Rknn {
        /// Input ONNX model (float or pre-quantized QDQ)
        input: PathBuf,

        /// Output RKNN v1004 model path
        output: PathBuf,

        #[command(flatten)]
        common: CommonCompileArgs,

        #[command(flatten)]
        profile: ProfileArgs,
    },
    /// Quantize and freeze an ONNX model into a `.rkp` dynamic template + resident weight bank.
    Plan {
        /// Input ONNX model (float or pre-quantized QDQ)
        input: PathBuf,

        /// Output `.rkp` frozen plan artifact path
        output: PathBuf,

        #[command(flatten)]
        common: CommonCompileArgs,

        /// Shared uniform depthwise pool size in KiB (0 to disable)
        #[arg(long, default_value_t = DEFAULT_UNIFORM_POOL_BYTES / 1024, value_name = "KIB")]
        uniform_pool_kib: usize,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Rknn {
            input,
            output,
            common,
            profile,
        } => {
            let (target, load_opts, compile_opts) =
                build_compile_options(&input, &output, &common, Some(&profile))?;
            let mut graph = load_onnx(&input, &load_opts)?;
            if common.preprocess.int8_input {
                graph.input_norm = None;
            }
            if compile_opts.dump_ir {
                eprintln!("--- Initial Graph IR ---\n{}", graph.dump());
            }
            compile_graph(&mut graph, &target, &output, &compile_opts)?;
        }
        Command::Plan {
            input,
            output,
            common,
            uniform_pool_kib,
        } => {
            let (target, load_opts, compile_opts) =
                build_compile_options(&input, &output, &common, None)?;
            let mut graph = load_onnx(&input, &load_opts)?;
            if common.preprocess.int8_input {
                graph.input_norm = None;
            }
            if compile_opts.dump_ir {
                eprintln!("--- Initial Graph IR ---\n{}", graph.dump());
            }

            let (model, bank) =
                PreparedModel::freeze(&graph, &target, &compile_opts, uniform_pool_kib * 1024)?;
            let blob = model.to_bytes(&bank)?;
            std::fs::write(&output, &blob)
                .with_context(|| format!("write {}", output.display()))?;
            println!(
                "Frozen {} -> {} (total={} KiB, resident={} KiB, prepacked_weights={}, cached_luts={})",
                input.display(),
                output.display(),
                blob.len() / 1024,
                bank.len() / 1024,
                model.prepacked.weights.len(),
                model.luts.len()
            );
        }
    }
    Ok(())
}
