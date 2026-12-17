// SPDX-License-Identifier: AGPL-3.0-only

//! Broad multi-domain teacher-forced assistant NLL evaluator for `DeepSeek-V4.1-Flash`.
//!
//! Scores exact FP64 full-vocabulary (`V = 129,280`) negative log-likelihood, perplexity,
//! greedy Top-1 match, and Top-5 hit rate over every assistant token in a prompt suite.
//!
//! Environment variables:
//! - `ATLAS_DSV41_EVAL_MODEL_DIR`: checkpoint directory
//!   (default: `/home/flocka/models/DeepSeek-V4.1-Flash-1214-QTIP-APEX-K384`)
//! - `ATLAS_DSV41_EVAL_JSON`: evaluation prompt suite JSON
//!   (default: `/tmp/dsv41_apex/broad_eval_prompts.json`)
//! - `ATLAS_DSV41_EVAL_OUT_JSON`: optional path to write structured JSON metrics

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use atlas_core::config::parse_config;
use half::bf16;
use serde::{Deserialize, Serialize};
use spark_model::model::dsv41::Dsv41Model;
use spark_model::traits::{Model, SequenceState};
use spark_model::weight_loader::deepseek_v41::device_allocs::SharedGpu;
use spark_model::weight_loader::deepseek_v41::skip_tensor_for_serving;
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::DevicePtr;
use spark_runtime::weights::{SafetensorsLoader, WeightLoader};

/// DeepSeek-V4.1-Flash full vocabulary size (`head.weight` output dimension).
const VOCAB: usize = 129_280;
/// Maximum sequence length allocated for the attention lane's compressed-KV cache.
const MAX_SEQ: usize = 1024;
/// Maximum prefill chunk length passed to `Dsv41Model::new`.
const MAX_CHUNK: usize = 512;
/// Rank cutoff for Top-K target-token hit rate.
const TOP_K: usize = 5;

const DEFAULT_MODEL_DIR: &str = "/home/flocka/models/DeepSeek-V4.1-Flash-1214-QTIP-APEX-K384";
const DEFAULT_EVAL_JSON: &str = "/tmp/dsv41_apex/broad_eval_prompts.json";

#[derive(Debug, Deserialize)]
struct EvalSuite {
    prompts: Vec<EvalPrompt>,
}

#[derive(Debug, Deserialize)]
struct EvalPrompt {
    id: String,
    domain: String,
    prompt_token_ids: Vec<u32>,
    assistant_token_ids: Vec<u32>,
}

#[derive(Debug, Serialize)]
struct PromptMetrics {
    id: String,
    domain: String,
    n_tok: usize,
    mean_nll: f64,
    ppl: f64,
    top1_pct: f64,
    top5_pct: f64,
    nll_sum: f64,
    top1_hits: usize,
    top5_hits: usize,
    elapsed_s: f64,
}

#[derive(Debug, Serialize)]
struct EvalReport {
    model_dir: String,
    eval_json: String,
    num_prompts: usize,
    total_assistant_tokens: usize,
    mean_assistant_nll: f64,
    perplexity: f64,
    top1_hits: usize,
    top1_pct: f64,
    top5_hits: usize,
    top5_pct: f64,
    elapsed_s: f64,
    prompts: Vec<PromptMetrics>,
}

fn env_path_or(key: &str, default: &str) -> PathBuf {
    env::var_os(key)
        .filter(|v| !v.is_empty())
        .map_or_else(|| PathBuf::from(default), PathBuf::from)
}

#[inline]
fn decode_bf16(lo: u8, hi: u8) -> f64 {
    f64::from(bf16::from_bits(u16::from_le_bytes([lo, hi])).to_f32())
}

/// Computes exact FP64 `-log P(target)` and 0-based descending rank over all `VOCAB` logits.
fn score_token(raw_bf16: &[u8], target: u32) -> Result<(f64, usize)> {
    let target_idx = target as usize;
    ensure!(
        raw_bf16.len() == VOCAB * 2,
        "expected {} BF16 logit bytes, got {}",
        VOCAB * 2,
        raw_bf16.len()
    );
    ensure!(target_idx < VOCAB, "target token {target} >= vocab {VOCAB}");

    let mut max_logit = f64::NEG_INFINITY;
    for (i, c) in raw_bf16.chunks_exact(2).enumerate() {
        let v = decode_bf16(c[0], c[1]);
        ensure!(!v.is_nan(), "NaN logit at vocab index {i}");
        if v > max_logit {
            max_logit = v;
        }
    }

    let target_logit = decode_bf16(raw_bf16[target_idx * 2], raw_bf16[target_idx * 2 + 1]);
    let mut sum_exp = 0.0f64;
    let mut rank = 0usize;
    for (i, c) in raw_bf16.chunks_exact(2).enumerate() {
        let v = decode_bf16(c[0], c[1]);
        sum_exp += (v - max_logit).exp();
        let ord = v.total_cmp(&target_logit);
        if ord.is_gt() || (ord.is_eq() && i < target_idx) {
            rank += 1;
        }
    }

    let nll = (max_logit - target_logit) + sum_exp.ln();
    ensure!(nll.is_finite(), "non-finite NLL ({nll}) for token {target}");
    Ok((nll, rank))
}

fn score_sequence(
    model: &Dsv41Model,
    prompt: &EvalPrompt,
    seq: &mut SequenceState,
    stream: u64,
    raw_row: &mut [u8],
) -> Result<(f64, usize, usize)> {
    let mut nll_sum = 0.0f64;
    let (mut top1, mut top5) = (0usize, 0usize);
    let mut observe = |ptr: DevicePtr, target: u32| -> Result<()> {
        model.synchronize_stream(stream)?;
        model.copy_logits_to_host(ptr, raw_row)?;
        let (nll, rank) = score_token(raw_row, target)?;
        nll_sum += nll;
        top1 += usize::from(rank == 0);
        top5 += usize::from(rank < TOP_K);
        Ok(())
    };

    let ptr0 = model.prefill(&prompt.prompt_token_ids, seq, stream)?;
    observe(ptr0, prompt.assistant_token_ids[0])?;

    for (&input_tok, &target_tok) in prompt
        .assistant_token_ids
        .iter()
        .zip(&prompt.assistant_token_ids[1..])
    {
        let ptr = model.decode(input_tok, seq, stream)?;
        observe(ptr, target_tok)?;
    }
    Ok((nll_sum, top1, top5))
}

fn score_prompt(
    model: &Dsv41Model,
    prompt: &EvalPrompt,
    stream: u64,
    raw_row: &mut [u8],
) -> Result<PromptMetrics> {
    ensure!(
        !prompt.prompt_token_ids.is_empty() && !prompt.assistant_token_ids.is_empty(),
        "prompt `{}` must have non-empty prompt and assistant tokens",
        prompt.id
    );
    let total_len = prompt.prompt_token_ids.len() + prompt.assistant_token_ids.len();
    ensure!(
        total_len <= MAX_SEQ,
        "prompt `{}` total length {total_len} exceeds MAX_SEQ={MAX_SEQ}",
        prompt.id
    );

    let t0 = Instant::now();
    let mut seq = model.alloc_sequence()?;
    let scored = score_sequence(model, prompt, &mut seq, stream, raw_row);
    let freed = model.free_sequence(&mut seq);
    let (nll_sum, top1_hits, top5_hits) = scored?;
    freed?;

    let n_tok = prompt.assistant_token_ids.len();
    let n_f = n_tok as f64;
    let mean_nll = nll_sum / n_f;
    Ok(PromptMetrics {
        id: prompt.id.clone(),
        domain: prompt.domain.clone(),
        n_tok,
        mean_nll,
        ppl: mean_nll.exp(),
        top1_pct: 100.0 * (top1_hits as f64) / n_f,
        top5_pct: 100.0 * (top5_hits as f64) / n_f,
        nll_sum,
        top1_hits,
        top5_hits,
        elapsed_s: t0.elapsed().as_secs_f64(),
    })
}

fn main() -> Result<()> {
    let model_dir = env_path_or("ATLAS_DSV41_EVAL_MODEL_DIR", DEFAULT_MODEL_DIR);
    let eval_json = env_path_or("ATLAS_DSV41_EVAL_JSON", DEFAULT_EVAL_JSON);
    let out_json = env::var_os("ATLAS_DSV41_EVAL_OUT_JSON")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);

    let suite_raw = fs::read_to_string(&eval_json)
        .with_context(|| format!("reading eval suite {}", eval_json.display()))?;
    let suite: EvalSuite = serde_json::from_str(&suite_raw)
        .with_context(|| format!("parsing eval suite {}", eval_json.display()))?;
    ensure!(
        !suite.prompts.is_empty(),
        "eval suite {} has no prompts",
        eval_json.display()
    );

    let config_path = model_dir.join("config.json");
    let config_raw = fs::read_to_string(&config_path)
        .with_context(|| format!("reading config {}", config_path.display()))?;
    let config = parse_config(&config_raw)?;
    ensure!(
        config.vocab_size == VOCAB,
        "vocab_size {} != {VOCAB}",
        config.vocab_size
    );

    let backend = Arc::new(AtlasCudaBackend::new(0, &atlas_kernels::ptx_modules())?);
    let mut loader = SafetensorsLoader::new();
    loader.extra_skip = Some(Arc::new(|name: &str| {
        skip_tensor_for_serving(name) || name.contains(".ffn.experts.")
    }));
    let store = loader.load(&model_dir, backend.as_ref(), 0)?;
    let shared: SharedGpu = backend;
    let model = Dsv41Model::new(&config, &store, shared, &model_dir, MAX_SEQ, MAX_CHUNK)?;

    let stream = model.default_stream();
    let mut raw_row = vec![0u8; VOCAB * 2];
    let mut results = Vec::with_capacity(suite.prompts.len());
    let total_t0 = Instant::now();

    println!(
        "\n{:<28} {:<22} {:>5} {:>8} {:>8} {:>7} {:>7}",
        "id", "domain", "n_tok", "mean_nll", "ppl", "top1%", "top5%"
    );
    println!("{}", "-".repeat(91));

    for prompt in &suite.prompts {
        let m = score_prompt(&model, prompt, stream, &mut raw_row)?;
        println!(
            "{:<28} {:<22} {:>5} {:>8.4} {:>8.3} {:>6.2}% {:>6.2}%",
            m.id, m.domain, m.n_tok, m.mean_nll, m.ppl, m.top1_pct, m.top5_pct
        );
        let _ = io::stdout().flush();
        results.push(m);
    }
    drop(model);

    let total_tok: usize = results.iter().map(|m| m.n_tok).sum();
    let total_nll: f64 = results.iter().map(|m| m.nll_sum).sum();
    let top1_hits: usize = results.iter().map(|m| m.top1_hits).sum();
    let top5_hits: usize = results.iter().map(|m| m.top5_hits).sum();
    let total_f = total_tok as f64;
    let mean_assistant_nll = total_nll / total_f;
    let report = EvalReport {
        model_dir: model_dir.display().to_string(),
        eval_json: eval_json.display().to_string(),
        num_prompts: results.len(),
        total_assistant_tokens: total_tok,
        mean_assistant_nll,
        perplexity: mean_assistant_nll.exp(),
        top1_hits,
        top1_pct: 100.0 * (top1_hits as f64) / total_f,
        top5_hits,
        top5_pct: 100.0 * (top5_hits as f64) / total_f,
        elapsed_s: total_t0.elapsed().as_secs_f64(),
        prompts: results,
    };

    println!("\n===========================================================================");
    println!("  DeepSeek-V4.1 Broad Teacher-Forced Assistant NLL Summary");
    println!("===========================================================================");
    println!("  Model Dir          : {}", report.model_dir);
    println!(
        "  Prompts Evaluated  : {} ({} assistant tokens, V={VOCAB})",
        report.num_prompts, report.total_assistant_tokens
    );
    println!(
        "  Mean Assistant NLL : {:.5} nats",
        report.mean_assistant_nll
    );
    println!("  Perplexity         : {:.5}", report.perplexity);
    println!(
        "  Top-1              : {:.2}% ({}/{})",
        report.top1_pct, report.top1_hits, report.total_assistant_tokens
    );
    println!(
        "  Top-5              : {:.2}% ({}/{})",
        report.top5_pct, report.top5_hits, report.total_assistant_tokens
    );
    println!("  Elapsed            : {:.2}s", report.elapsed_s);
    println!("===========================================================================");

    if let Some(out_path) = out_json {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating directory {}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(&report)?;
        fs::write(&out_path, format!("{json}\n"))
            .with_context(|| format!("writing JSON report to {}", out_path.display()))?;
        println!("Wrote JSON report to {}", out_path.display());
    }

    Ok(())
}
