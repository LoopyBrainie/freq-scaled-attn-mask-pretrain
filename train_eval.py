"""
Training and evaluation pipeline for frequency-scaled attention masking PoC.

Trains 4 masking strategies (Baseline, Random-Drop, HF-Drop-Fixed, HF-Drop-Scaled)
on a micro-Llama over WikiText-2, then runs dual-axis probing and produces
CSVs, degradation plots, and an experiment report.
"""

from __future__ import annotations

import csv
import gc
import os
import sys
import time
import types
import functools
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from masking_core import get_token_frequencies, generate_query_aligned_mask

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STRATEGIES = ["baseline", "random_drop", "hf_fixed", "hf_scaled"]
STRATEGY_LABELS = {
    "baseline": "Baseline",
    "random_drop": "Random-Drop",
    "hf_fixed": "HF-Drop-Fixed",
    "hf_scaled": "HF-Drop-Scaled",
}
SEEDS = [42, 123, 777]
MAX_ATTEMPTS = 5
TOTAL_STEPS = 1500
BLOCK_SIZE = 256
BATCH_SIZE = 64
EVAL_BATCH_SIZE = 16
GRAD_CLIP = 1.0
LR = 5e-4
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# SDPA kernel availability
# ---------------------------------------------------------------------------

def print_sdpa_kernel_status() -> None:
    """Print global SDPA kernel availability (mandatory terminal output)."""
    available = torch.backends.cuda.sdp_kernel() if torch.cuda.is_available() else None
    print(f"[SDPA] CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[SDPA] sdp_kernel context: {available}")
        try:
            _ = F.scaled_dot_product_attention(
                torch.randn(1, 1, 1, 64, device=DEVICE),
                torch.randn(1, 1, 1, 64, device=DEVICE),
                torch.randn(1, 1, 1, 64, device=DEVICE),
            )
            print("[SDPA] F.scaled_dot_product_attention: functional")
        except Exception as e:
            print(f"[SDPA] F.scaled_dot_product_attention: FAILED — {e}")


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def build_model(vocab_size: int) -> LlamaForCausalLM:
    """Build a micro-Llama: 4 layers, 256 dim, 4 heads, FFN 1024."""
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=256,
        intermediate_size=1024,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        hidden_dropout_prob=0.0,
        attention_dropout=0.0,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
    )
    config._attn_implementation = "sdpa" if torch.cuda.is_available() else "eager"
    model = LlamaForCausalLM(config)
    model.to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] Micro-Llama built: {n_params:,} parameters, vocab={vocab_size}")
    print(f"[MODEL] Batch size: {BATCH_SIZE} (declared)")
    return model


# ---------------------------------------------------------------------------
# Monkey-patch: inject strategy mask into causal_mask creation
# ---------------------------------------------------------------------------

def monkey_patch_model(
    model: LlamaForCausalLM,
    high_freq_ids: torch.Tensor,
    alpha: float,
    mode: str,
    structural_ids: set[int] | None = None,
) -> LlamaForCausalLM:
    """Wrap create_causal_mask to inject strategy masking into the causal mask.

    Instead of reimplementing LlamaModel.forward, we intercept the mask
    returned by create_causal_mask() and OR-combine it with our strategy mask.
    The model's original forward (with all decorators) runs untouched.
    """
    import transformers.models.llama.modeling_llama as _llama_mod

    model._mask_high_freq_ids = high_freq_ids
    model._mask_alpha = alpha
    model._mask_mode = mode
    model._mask_structural_ids = structural_ids
    model._current_token_ids: torch.Tensor | None = None

    original_ccm = _llama_mod.create_causal_mask

    @functools.wraps(original_ccm)
    def wrapped_ccm(config, inputs_embeds, attention_mask, past_key_values,
                    position_ids=None, **kwargs):
        causal = original_ccm(config, inputs_embeds, attention_mask,
                              past_key_values, position_ids, **kwargs)
        token_ids = model._current_token_ids
        if token_ids is None:
            return causal

        apply_training = model._mask_mode != "baseline"
        apply_fixed = getattr(model, "_use_fixed_eval_mask", False)
        if not apply_training and not apply_fixed:
            return causal

        device = inputs_embeds.device
        if apply_training:
            strategy = generate_query_aligned_mask(
                token_ids, model._mask_high_freq_ids,
                model._mask_alpha, model._mask_mode,
                structural_ids=getattr(model, "_mask_structural_ids", None),
            ).to(device)
        else:
            strategy = torch.zeros(token_ids.shape[0], 1,
                                   token_ids.shape[1], token_ids.shape[1],
                                   dtype=torch.bool, device=device)

        if apply_fixed:
            strategy = strategy | model._fixed_eval_mask.to(device)

        if causal is None:
            # No causal mask (e.g. bidirectional) — use strategy as float
            return strategy.float().masked_fill(strategy, float('-inf'))
        # Causal is float32 (0 = attend, -inf = block).
        # Block positions that strategy says to block.
        return causal.masked_fill(strategy, float('-inf'))

    _llama_mod.create_causal_mask = wrapped_ccm
    model._original_ccm = original_ccm  # for cleanup
    return model


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def tokenize_dataset(tokenizer, dataset, block_size: int):
    """Tokenize WikiText-2 and chunk into fixed-length blocks.

    Returns a tensor of shape [N, block_size].
    """
    all_ids = []
    for example in dataset:
        ids = tokenizer.encode(example["text"])
        all_ids.extend(ids)
        all_ids.append(tokenizer.eos_token_id)

    total = (len(all_ids) - 1) // block_size * block_size
    all_ids = all_ids[:total]
    blocks = torch.tensor(all_ids, dtype=torch.long).view(-1, block_size)
    return blocks


# ---------------------------------------------------------------------------
# Training (single run)
# ---------------------------------------------------------------------------

def train_one_run(
    model: LlamaForCausalLM,
    train_data: torch.Tensor,
    mode: str,
    seed: int,
) -> tuple[list[float], bool]:
    """Train for TOTAL_STEPS. Returns (loss_history, converged).

    Crash isolation: aborts on NaN or loss > 20.0, returns converged=False.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model.train()
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
                      betas=(0.9, 0.95))
    warmup_steps = int(TOTAL_STEPS * WARMUP_FRACTION)
    scheduler = CosineAnnealingLR(optimizer, T_max=TOTAL_STEPS - warmup_steps)

    dataset = torch.utils.data.TensorDataset(train_data)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    loss_history: list[float] = []
    step = 0
    loader_iter = iter(loader)
    pbar = tqdm(total=TOTAL_STEPS, desc=f"[{STRATEGY_LABELS[mode]}] seed={seed}")

    while step < TOTAL_STEPS:
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)

        input_ids = batch[0].to(DEVICE)
        model._current_token_ids = input_ids

        t_start = time.time()
        outputs = model(input_ids=input_ids, labels=input_ids)
        loss = outputs.loss
        t_elapsed = time.time() - t_start

        # Crash detection
        if torch.isnan(loss) or torch.isinf(loss) or loss.item() > 20.0:
            print(f"\n[ABORT] Loss={loss.item():.2f} at step {step} — aborting run")
            pbar.close()
            return loss_history, False

        # Latency anomaly warning
        if t_elapsed > 2.0:
            print(f"\n[WARNING] Latency anomaly; potential Math fallback suspected. "
                  f"Step {step}: {t_elapsed:.1f}s")

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

        if step < warmup_steps:
            lr_scale = (step + 1) / warmup_steps
            for pg in optimizer.param_groups:
                pg["lr"] = LR * lr_scale
            optimizer.step()
        else:
            optimizer.step()
            scheduler.step()

        loss_history.append(loss.item())
        step += 1
        pbar.update(1)
        pbar.set_postfix({"loss": f"{loss.item():.3f}"})

    pbar.close()

    # Convergence assertion
    first_300 = np.mean(loss_history[:300])
    last_300 = np.mean(loss_history[-300:])
    converged = bool(last_300 <= first_300 * 0.70)
    if not converged:
        print(f"[WARNING] Convergence assertion failed: "
              f"first300={first_300:.3f}, last300={last_300:.3f}, "
              f"ratio={last_300/first_300:.3f}")

    return loss_history, converged


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_cross_entropy(
    model: LlamaForCausalLM, input_ids: torch.Tensor
) -> float:
    """Compute average cross-entropy loss over the given token blocks."""
    model.eval()
    dataset = torch.utils.data.TensorDataset(input_ids)
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False)
    total_loss = 0.0
    total_tokens = 0
    for (batch,) in loader:
        batch = batch.to(DEVICE)
        model._current_token_ids = batch
        outputs = model(input_ids=batch, labels=batch)
        total_loss += outputs.loss.item() * batch.numel()
        total_tokens += batch.numel()
    model.train()
    return total_loss / total_tokens if total_tokens > 0 else float("inf")


def deterministic_fixed_mask(
    token_ids: torch.Tensor,
    target_ids: torch.Tensor,
    mask_ratio: float,
    seed: int = 9999,
) -> torch.Tensor:
    """Create a deterministic fixed mask for dual-axis probing.

    Returns [B, 1, S, S] bool mask (True = blocked). Exactly `mask_ratio`
    fraction of `target_ids` positions are masked in the KEY dimension.
    Uses a fixed seed for reproducibility across all strategies.
    """
    B, S = token_ids.shape
    device = token_ids.device
    tgt_dev = target_ids.to(device)
    is_target = torch.isin(token_ids, tgt_dev)

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    rand_vals = torch.rand(B, S, generator=g, device=device)

    drop = torch.zeros(B, S, dtype=torch.bool, device=device)
    for b in range(B):
        target_positions = is_target[b].nonzero(as_tuple=True)[0]
        n_target = target_positions.numel()
        n_drop = int(n_target * mask_ratio)
        if n_drop > 0:
            _, indices = torch.topk(rand_vals[b, target_positions],
                                     n_drop, largest=False)
            drop[b, target_positions[indices]] = True

    causal = torch.triu(torch.ones(S, S, dtype=torch.bool, device=device), diagonal=1)
    mask = causal.unsqueeze(0).unsqueeze(0) | drop.unsqueeze(1).unsqueeze(2)

    idx = torch.arange(S, device=device)
    mask[:, :, idx, idx] = False
    mask[:, :, idx, torch.clamp(idx - 1, min=0)] = False

    return mask


def evaluate_with_fixed_mask(
    model: LlamaForCausalLM,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    mask_ratio: float,
) -> float:
    """Evaluate PPL with a fixed deterministic mask on target token positions."""
    model.eval()
    dataset = torch.utils.data.TensorDataset(input_ids)
    loader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False)
    total_loss = 0.0
    total_tokens = 0

    for (batch,) in loader:
        batch = batch.to(DEVICE)
        B_small, S_small = batch.shape
        fixed_mask = deterministic_fixed_mask(batch, target_ids, mask_ratio)
        model._fixed_eval_mask = fixed_mask
        model._use_fixed_eval_mask = True
        outputs = model(input_ids=batch, labels=batch)
        model._use_fixed_eval_mask = False
        total_loss += outputs.loss.item() * batch.numel()
        total_tokens += batch.numel()

    model.train()
    avg_loss = total_loss / total_tokens if total_tokens > 0 else float("inf")
    return np.exp(avg_loss)


# ---------------------------------------------------------------------------
# Dual-axis probing
# ---------------------------------------------------------------------------

def dual_axis_probe(
    model: LlamaForCausalLM,
    eval_data: torch.Tensor,
    high_freq_ids: torch.Tensor,
    low_freq_ids: torch.Tensor,
) -> list[dict]:
    """Run dual-axis probing: HF-Test and LF-Test at 0/25/50/75% masking.

    Uses model._use_fixed_eval_mask / model._fixed_eval_mask flags
    (already handled in patched LlamaModel.forward).
    """
    results = []
    ratios = [0.0, 0.25, 0.50, 0.75]

    # Store original mask mode to restore later
    saved_mode = getattr(model, "_mask_mode", "baseline")
    model._mask_mode = "baseline"  # disable training stochastic mask during eval

    try:
        for eval_type, target_ids in [("HF-Test", high_freq_ids),
                                       ("LF-Test", low_freq_ids)]:
            for ratio in ratios:
                ppl = evaluate_with_fixed_mask(model, eval_data, target_ids, ratio)
                results.append({
                    "eval_type": eval_type,
                    "mask_ratio": ratio,
                    "ppl": round(ppl, 4),
                })
                print(f"  [{eval_type}] ratio={ratio:.0%} → PPL={ppl:.2f}")
    finally:
        model._mask_mode = saved_mode
        model._use_fixed_eval_mask = False

    return results


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------

def compute_naudc_rdr(ppl_values: list[float]) -> tuple[float, float]:
    """Compute nAUDC (trapezoidal) and RDR from 4-point PPL curve."""
    p0, p25, p50, p75 = ppl_values
    x = np.array([0.0, 0.25, 0.50, 0.75])
    y = np.array([p0, p25, p50, p75]) / p0
    naudc = float(np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x))
    rdr = (p75 - p0) / p0
    return round(naudc, 6), round(rdr, 6)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def generate_visualization(all_results: dict) -> None:
    """Generate degradation_analysis.png with dual-panel plot."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = {"baseline": "#333333", "random_drop": "#E69F00",
              "hf_fixed": "#56B4E9", "hf_scaled": "#009E73"}
    ratios = np.array([0.0, 0.25, 0.50, 0.75])

    for ax_idx, eval_type in enumerate(["HF-Test", "LF-Test"]):
        ax = axes[ax_idx]
        for strategy in STRATEGIES:
            curves = []
            for seed in SEEDS:
                key = (strategy, seed, eval_type)
                if key in all_results:
                    curves.append([all_results[key][r] for r in ratios])
            if not curves:
                continue
            curves = np.array(curves)
            mean = curves.mean(axis=0)
            std = curves.std(axis=0)

            ax.plot(ratios * 100, mean, "o-", color=colors[strategy],
                    label=STRATEGY_LABELS[strategy], linewidth=1.8, markersize=5)
            ax.fill_between(ratios * 100, mean - std, mean + std,
                            color=colors[strategy], alpha=0.12)

        ax.set_xlabel("Mask Ratio (%)", fontsize=11)
        ax.set_ylabel("Perplexity", fontsize=11)
        ax.set_title(f"{eval_type} Degradation", fontsize=13, fontweight="bold")
        ax.legend(fontsize=8, framealpha=0.8)
        ax.grid(True, alpha=0.3)
        ax.text(0.98, 0.04, "n=3 (illustrative only)", transform=ax.transAxes,
                fontsize=8, ha="right", va="bottom", style="italic", color="gray")

    fig.suptitle("Dual-Axis Attention Masking Robustness Probe", fontsize=14,
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig("degradation_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[VIZ] Saved degradation_analysis.png")


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def generate_report(all_results: dict, all_metrics: dict,
                    structural_ids: set[int] | None = None,
                    mask_punctuation: bool = False) -> None:
    """Generate experiment_report.md (Obsidian-compatible, with LaTeX)."""

    def mean_std(values: list[float]) -> str:
        arr = np.array(values)
        return f"{arr.mean():.2f} ± {arr.std():.2f}"

    lines = []
    lines.append("# Frequency-Scaled Attention Masking — Experiment Report")
    lines.append("")
    lines.append("> Auto-generated by `train_eval.py`. Model: micro-Llama "
                 "(4L/256d/4h), WikiText-2, n=3 seeds per strategy.")
    lines.append("")
    lines.append("## 1. Masking Strategies")
    lines.append("")
    lines.append("| Strategy | Description |")
    lines.append("|----------|-------------|")
    lines.append("| Baseline | No dropout; standard causal mask only |")
    lines.append("| Random-Drop | Global 10% Bernoulli dropout across all tokens |")
    lines.append("| HF-Drop-Fixed | 10% Bernoulli dropout restricted to "
                 "Top-5% high-frequency tokens |")
    lines.append("| HF-Drop-Scaled | Frequency-scaled dropout "
                 "$P=\\min(0.5,\\frac{f_i}{f_{\\max}}\\alpha)$ on "
                 "high-freq tokens, calibrated to E[drop]=10% |")
    lines.append("")
    lines.append("## 2. Metrics Definition")
    lines.append("")
    lines.append("$$\\text{nAUDC} = \\int_0^{0.75}"
                 "\\frac{\\text{PPL}(x)}{\\text{PPL}(0)}dx "
                 "\\quad \\text{(trapezoidal rule)}$$")
    lines.append("")
    lines.append("$$\\text{RDR} = "
                 "\\frac{\\text{PPL}(75\\%) - \\text{PPL}(0\\%)}"
                 "{\\text{PPL}(0\\%)}$$")
    lines.append("")

    # nAUDC table
    lines.append("## 3. Results: nAUDC (M ± SD, n=3)")
    lines.append("")
    header = "| Strategy | HF-Test nAUDC | LF-Test nAUDC |"
    lines.append(header)
    lines.append("|" + "-" * (len(header) - 2) + "|")
    for strategy in STRATEGIES:
        hf_vals = [all_metrics[(strategy, s, "HF-Test")][0] for s in SEEDS]
        lf_vals = [all_metrics[(strategy, s, "LF-Test")][0] for s in SEEDS]
        lines.append(f"| {STRATEGY_LABELS[strategy]} | "
                     f"{mean_std(hf_vals)} | {mean_std(lf_vals)} |")
    lines.append("")

    # RDR table
    lines.append("## 4. Results: RDR (M ± SD, n=3)")
    lines.append("")
    header = "| Strategy | HF-Test RDR | LF-Test RDR |"
    lines.append(header)
    lines.append("|" + "-" * (len(header) - 2) + "|")
    for strategy in STRATEGIES:
        hf_vals = [all_metrics[(strategy, s, "HF-Test")][1] for s in SEEDS]
        lf_vals = [all_metrics[(strategy, s, "LF-Test")][1] for s in SEEDS]
        lines.append(f"| {STRATEGY_LABELS[strategy]} | "
                     f"{mean_std(hf_vals)} | {mean_std(lf_vals)} |")
    lines.append("")

    # Automated conclusion (§3 routing)
    lines.append("## 5. Automated Conclusion (§3 Routing)")
    lines.append("")

    base_naudc_hf = np.mean(
        [all_metrics[("baseline", s, "HF-Test")][0] for s in SEEDS])
    base_rdr_lf = np.mean(
        [all_metrics[("baseline", s, "LF-Test")][1] for s in SEEDS])

    conclusions = []
    for hf_strat in ["hf_fixed", "hf_scaled"]:
        hf_naudc_hf = np.mean(
            [all_metrics[(hf_strat, s, "HF-Test")][0] for s in SEEDS])
        hf_rdr_lf = np.mean(
            [all_metrics[(hf_strat, s, "LF-Test")][1] for s in SEEDS])

        delta_n = hf_naudc_hf - base_naudc_hf
        delta_r = hf_rdr_lf - base_rdr_lf

        # Priority 1: Harmful
        if delta_n > 0.10 or delta_r > 0.15:
            verdict = (f"[CONCLUSION] {STRATEGY_LABELS[hf_strat]} is actively "
                       f"harmful: Representation collapse dominates.")
        # Priority 2: Null
        elif abs(delta_n) <= 0.10 and abs(delta_r) <= 0.15:
            verdict = (f"[CONCLUSION] Null Hypothesis Accepted for "
                       f"{STRATEGY_LABELS[hf_strat]}: Capacity limits dominate.")
        # Priority 3: Effective
        else:
            verdict = (f"[CONCLUSION] {STRATEGY_LABELS[hf_strat]} shows directional "
                       f"robustness gain.")

        conclusions.append(verdict)
        lines.append(f"- {verdict}")
        lines.append(f"  - Δ nAUDC(HF) = {delta_n:+.4f} (threshold: ±0.10)")
        lines.append(f"  - Δ RDR(LF)   = {delta_r:+.4f} (threshold: ±0.15)")

    lines.append("")
    lines.append("## 6. Experimental Configuration")
    lines.append("")
    lines.append(f"- **Model**: LlamaForCausalLM, 4 layers, "
                 f"256 hidden, 4 heads, FFN 1024")
    lines.append(f"- **Optimizer**: AdamW(lr={LR}, wd={WEIGHT_DECAY}, "
                 f"betas=(0.9, 0.95))")
    lines.append(f"- **Scheduler**: CosineAnnealingLR with "
                 f"{WARMUP_FRACTION*100:.0f}% warmup")
    lines.append(f"- **Steps**: {TOTAL_STEPS}, Batch size: {BATCH_SIZE}, "
                 f"Block size: {BLOCK_SIZE}")
    lines.append(f"- **Gradient clipping**: max_norm={GRAD_CLIP}")
    lines.append(f"- **All dropout rates**: 0.0")
    lines.append(f"- **Device**: {DEVICE}")
    lines.append(f"- **Structural token protection**: "
                 f"{'core only' if mask_punctuation else 'core+syntax'} "
                 f"({len(structural_ids) if structural_ids else 0} tokens exempt)")
    lines.append(f"- **Structural exemption rationale**: Tokens whose form IS their "
                 f"function (whitespace, LaTeX/code delimiters, punctuation) are excluded "
                 f"from masking to prevent format-destruction training.")
    lines.append("")
    lines.append("---")
    lines.append("*Report generated by `train_eval.py` — "
                 "Frequency-Scaled Attention Mask PoC*")

    with open("experiment_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("[REPORT] Saved experiment_report.md")

    # Terminal conclusion banner
    print("\n" + "=" * 72)
    for c in conclusions:
        print(c)
    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask-punctuation", action="store_true",
                        help="Include syntactic punctuation in masking (default: exempt)")
    args = parser.parse_args()

    print_sdpa_kernel_status()

    # ---- Load data ----
    print("\n[DATA] Loading WikiText-2...")
    from datasets import load_dataset
    raw_dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    vocab_size = tokenizer.vocab_size
    print(f"[DATA] Tokenizer: gpt2, vocab_size={vocab_size}")

    # ---- Frequency analysis ----
    print("\n[FREQ] Computing token frequencies...")
    high_freq_ids, low_freq_ids, alpha, structural_ids = get_token_frequencies(
        tokenizer, raw_dataset["train"],
        mask_punctuation=args.mask_punctuation,
    )
    print(f"[FREQ] High-freq tokens: {high_freq_ids.numel()} (top 5%)")
    print(f"[FREQ] Low-freq tokens:  {low_freq_ids.numel()} (freq ∈ [10,100])")
    print(f"[FREQ] Calibrated alpha: {alpha:.6f}")
    print(f"[FREQ] Structural exempt: {len(structural_ids)} tokens")

    # ---- Tokenize datasets ----
    print("\n[DATA] Tokenizing datasets...")
    train_blocks = tokenize_dataset(tokenizer, raw_dataset["train"], BLOCK_SIZE)
    eval_blocks = tokenize_dataset(tokenizer, raw_dataset["validation"], BLOCK_SIZE)
    print(f"[DATA] Train blocks: {train_blocks.shape[0]}, "
          f"Eval blocks: {eval_blocks.shape[0]}")

    # ---- Results accumulators ----
    raw_rows: list[dict] = []
    metric_rows: list[dict] = []
    all_results: dict = {}
    all_metrics: dict = {}

    # ---- Train and evaluate ----
    for strategy in STRATEGIES:
        strategy_seeds_ok = 0
        attempt = 0

        while strategy_seeds_ok < 3 and attempt < MAX_ATTEMPTS:
            if attempt < 3:
                seed = SEEDS[strategy_seeds_ok]
            else:
                seed = seed + 1000
            attempt += 1

            print(f"\n{'='*72}")
            print(f"  Strategy: {STRATEGY_LABELS[strategy]} | Seed: {seed} "
                  f"(attempt {attempt}/{MAX_ATTEMPTS})")
            print(f"{'='*72}")

            try:
                model = build_model(vocab_size)
                model = monkey_patch_model(
                    model, high_freq_ids, alpha, strategy,
                    structural_ids=structural_ids,
                )

                loss_history, converged = train_one_run(
                    model, train_blocks, strategy, seed)

                if not converged:
                    print(f"[RETRY] Convergence failed, retrying...")
                    del model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue

                # Dual-axis probing
                print(f"\n[EVAL] Dual-axis probing...")
                probe_results = dual_axis_probe(
                    model, eval_blocks, high_freq_ids, low_freq_ids)

                # Record raw results
                for pr in probe_results:
                    raw_rows.append({
                        "group": STRATEGY_LABELS[strategy],
                        "seed": seed,
                        "eval_type": pr["eval_type"],
                        "mask_ratio": pr["mask_ratio"],
                        "ppl": pr["ppl"],
                    })
                    key = (strategy, seed, pr["eval_type"])
                    if key not in all_results:
                        all_results[key] = {}
                    all_results[key][pr["mask_ratio"]] = pr["ppl"]

                # Compute metrics
                for eval_type in ["HF-Test", "LF-Test"]:
                    ppls = [pr["ppl"] for pr in probe_results
                            if pr["eval_type"] == eval_type]
                    naudc, rdr = compute_naudc_rdr(ppls)
                    metric_rows.append({
                        "group": STRATEGY_LABELS[strategy],
                        "seed": seed,
                        "eval_type": eval_type,
                        "naudc": naudc,
                        "rdr": rdr,
                    })
                    all_metrics[(strategy, seed, eval_type)] = (naudc, rdr)

                strategy_seeds_ok += 1
                print(f"[OK] Seed {seed} complete "
                      f"({strategy_seeds_ok}/3 for {STRATEGY_LABELS[strategy]})")

                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except Exception as e:
                print(f"[CRASH] Seed {seed}: {e}")
                import traceback
                traceback.print_exc()
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

        if strategy_seeds_ok < 3:
            print(f"[FATAL] {STRATEGY_LABELS[strategy]} "
                  f"could not collect 3 valid seeds!")

    # ---- Write CSVs ----
    with open("raw_ppl_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "seed", "eval_type",
                                           "mask_ratio", "ppl"])
        w.writeheader()
        w.writerows(raw_rows)
    print(f"\n[CSV] raw_ppl_results.csv: {len(raw_rows)} rows")

    with open("aggregated_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "seed", "eval_type",
                                           "naudc", "rdr"])
        w.writeheader()
        w.writerows(metric_rows)
    print(f"[CSV] aggregated_metrics.csv: {len(metric_rows)} rows")

    # ---- Final M±SD matrix (terminal) ----
    print("\n" + "=" * 72)
    print("  FINAL RESULTS MATRIX (M ± SD, n=3)")
    print("=" * 72)
    for eval_type in ["HF-Test", "LF-Test"]:
        print(f"\n  --- {eval_type} ---")
        print(f"  {'Strategy':<22s} {'nAUDC':>14s}  {'RDR':>14s}")
        print(f"  {'-'*22} {'-'*14}  {'-'*14}")
        for strategy in STRATEGIES:
            naudcs = [all_metrics[(strategy, s, eval_type)][0] for s in SEEDS]
            rdrs = [all_metrics[(strategy, s, eval_type)][1] for s in SEEDS]
            n_str = f"{np.mean(naudcs):.4f} ± {np.std(naudcs):.4f}"
            r_str = f"{np.mean(rdrs):.4f} ± {np.std(rdrs):.4f}"
            print(f"  {STRATEGY_LABELS[strategy]:<22s} {n_str:>14s}  {r_str:>14s}")

    # ---- Visualization ----
    generate_visualization(all_results)

    # ---- Report ----
    generate_report(all_results, all_metrics,
                    structural_ids=structural_ids,
                    mask_punctuation=args.mask_punctuation)

    print("\n[DONE] Pipeline complete.")


if __name__ == "__main__":
    main()
