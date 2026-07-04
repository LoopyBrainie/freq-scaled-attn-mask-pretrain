"""
Frequency-scaled attention masking core: token frequency analysis, mask generation,
and alpha calibration for the hf_scaled strategy.

Structural token protection: tokens whose form IS their function (whitespace,
LaTeX/code delimiters, punctuation, special tokens) are identified and excluded
from masking to prevent format-destruction training.

Exposes:
    get_token_frequencies(tokenizer, dataset, *, mask_punctuation=False)
        -> (high_freq_ids, low_freq_ids, alpha, structural_ids)
    generate_query_aligned_mask(token_ids, high_freq_ids, alpha, mode,
        structural_ids=None) -> [B,1,S_q,S_k] bool
"""

from __future__ import annotations

import re
import torch
from torch import Tensor
from typing import Tuple, Literal, Optional


# ---------------------------------------------------------------------------
# Module-level frequency cache — populated by get_token_frequencies(),
# consumed by generate_query_aligned_mask() for per-token probability lookups.
# ---------------------------------------------------------------------------
_token_freqs: Optional[Tensor] = None  # [vocab_size] float
_f_max: Tensor = torch.tensor(0.0)  # scalar tensor for device compatibility


# ---------------------------------------------------------------------------
# Structural token identification (form-is-function principle)
# ---------------------------------------------------------------------------

# Core layer: pure structural tokens whose form IS their function
_CORE_PATTERN = re.compile(
    r'^[\s\n\r\t]+$'                    # whitespace control
    r'|^[\\$%{}\[\]]+$'                 # LaTeX / code delimiters
    r'|^`{1,3}$'                        # Markdown fences
)

# Syntactic layer: punctuation as syntactic glue
_SYNTACTIC_PATTERN = re.compile(
    r'^[,.:;!?()\[\]\-\"\'/\\]+$'       # English punctuation
    r'|^[，。！？；：""''、（）《》【】—…·]+$'  # Chinese punctuation
)


def _identify_structural_tokens(tokenizer) -> Tuple[set[int], set[int]]:
    """Identify structural token IDs in a tokenizer's vocabulary.

    Returns (core_ids, syntactic_ids):
        core_ids:      EOS, BOS, PAD, UNK, whitespace, LaTeX/code delimiters.
        syntactic_ids: punctuation tokens (sentence boundaries, brackets, quotes).
    """
    core_ids: set[int] = set(tokenizer.all_special_ids)
    syntactic_ids: set[int] = set()

    vocab_size = tokenizer.vocab_size
    for tid in range(vocab_size):
        bpe_str = tokenizer.convert_ids_to_tokens(tid)
        decoded = tokenizer.decode([tid]).strip()

        if tid in core_ids:
            continue

        if _CORE_PATTERN.match(bpe_str) or _CORE_PATTERN.match(decoded):
            core_ids.add(tid)
        elif _SYNTACTIC_PATTERN.match(bpe_str) or _SYNTACTIC_PATTERN.match(decoded):
            syntactic_ids.add(tid)

    return core_ids, syntactic_ids


# ---------------------------------------------------------------------------
# Alpha calibration
# ---------------------------------------------------------------------------

def _calibrate_alpha(
    counts: Tensor, high_freq_ids: Tensor, target: float = 0.10
) -> Tuple[float, float]:
    """Binary search for α such that E[drop](α) ≈ target under hf_scaled.

    E[drop](α) = (1/N) Σ_{i∈HF} count_i · min(0.5, count_i / f_max · α)

    Returns (alpha, achieved_expected_drop).
    """
    hf_counts = counts[high_freq_ids].float()
    total_tokens = counts.sum().float()
    fmax = hf_counts.max()
    hf_total = hf_counts.sum()

    # Asymptotic maximum (α → ∞, all probs → 0.5 cap)
    e_max = 0.5 * hf_total / total_tokens

    if e_max < target:
        print(
            f"[WARNING] Target {target*100:.0f}% unattainable; "
            f"using E_max={e_max.item()*100:.1f}%"
        )
        return float("inf"), e_max.item()

    def expected_drop(alpha: float) -> Tensor:
        probs = torch.clamp(hf_counts / fmax * alpha, max=0.5)
        return (hf_counts * probs).sum() / total_tokens

    # Exponential search for upper bound
    lo, hi = 0.0, 1.0
    for _ in range(20):
        if expected_drop(hi) >= target:
            break
        hi *= 2.0

    # Binary search
    for _ in range(50):
        mid = (lo + hi) * 0.5
        if expected_drop(mid) < target:
            lo = mid
        else:
            hi = mid

    alpha = (lo + hi) * 0.5
    return alpha, expected_drop(alpha).item()


# ---------------------------------------------------------------------------
# Vocabulary perspective
# ---------------------------------------------------------------------------

def _print_vocabulary_perspective(
    tokenizer, high_freq_ids: Tensor, low_freq_ids: Tensor, counts: Tensor,
    structural_ids: Optional[set[int]] = None,
    core_ids: Optional[set[int]] = None,
) -> None:
    """Print decoded strings for each frequency set and structural set."""

    def _show(ids, label: str, limit: int = 50) -> None:
        if isinstance(ids, set):
            id_list = sorted(ids, key=lambda t: counts[t].item(), reverse=True)[:limit]
        else:
            id_list = ids[:limit].tolist()
        decoded = []
        for tid in id_list:
            s = tokenizer.decode([tid])
            s = s.replace("\n", "\\n").replace("\r", "\\r")
            if len(s) > 18:
                s = s[:15] + "..."
            decoded.append(s)
        n_total = len(ids) if isinstance(ids, set) else ids.numel()
        if not id_list:
            print(f"\n{'='*72}")
            print(f"  {label}  |  (empty)")
            print(f"{'='*72}")
            return
        cnt_range = f"{counts[id_list[-1]].item()} – {counts[id_list[0]].item()}"
        print(f"\n{'='*72}")
        print(f"  {label}  |  count range: {cnt_range}")
        print(f"{'='*72}")
        for row in range(0, len(id_list), 10):
            line = "  ".join(
                f"{decoded[i]:>20s}" for i in range(row, min(row + 10, len(id_list)))
            )
            print(line)

    _show(high_freq_ids, f"HIGH FREQUENCY (Top {high_freq_ids.numel()} = 5% of vocab)")
    _show(low_freq_ids, f"MID-LOW FREQUENCY (freq ∈ [10,100], n={low_freq_ids.numel()})")

    if structural_ids is not None:
        n_core = len(core_ids) if core_ids else 0
        n_synth = len(structural_ids) - n_core
        _show(structural_ids,
              f"[STRUCTURAL] EXEMPT FROM MASKING (n={len(structural_ids)}, "
              f"core={n_core}, syntax={n_synth})")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_token_frequencies(
    tokenizer, dataset, *, mask_punctuation: bool = False
) -> Tuple[Tensor, Tensor, float, set[int]]:
    """Scan the training split, build frequency histogram, calibrate α.

    Args:
        tokenizer: HuggingFace tokenizer (used for encode/decode).
        dataset:  HuggingFace Dataset (train split, 'text' column).
        mask_punctuation: If True, syntactic-layer punctuation tokens are
            NOT exempted (only core-layer tokens are). Default False exempts both.

    Returns:
        high_freq_ids:  LongTensor of top-5%-frequent content token ids.
        low_freq_ids:   LongTensor of mid-low frequency content tokens (freq ∈ [10, 100]).
        alpha:          Calibrated scaling factor for hf_scaled mode.
        structural_ids: Set of token ids exempted from masking.
    """
    import random as _random

    vocab_size = tokenizer.vocab_size
    counts = torch.zeros(vocab_size, dtype=torch.long)
    total_tokens = 0
    n_examples = 0

    for example in dataset:
        tokens = tokenizer.encode(example["text"])
        if not tokens:
            continue
        t = torch.tensor(tokens, dtype=torch.long)
        ids, cnts = t.unique(return_counts=True)
        counts[ids] += cnts
        total_tokens += len(tokens)
        n_examples += 1

    assert counts.sum() > 0, "Empty dataset — cannot compute frequencies"

    # Debug: verify full traversal
    nonzero = (counts > 0).sum().item()
    print(f"[FREQ-DEBUG] Examples processed: {n_examples}")
    print(f"[FREQ-DEBUG] Total tokens:       {total_tokens} (expect ~2.4M for wikitext-2 train)")
    print(f"[FREQ-DEBUG] Unique tokens seen: {nonzero}")
    print(f"[FREQ-DEBUG] Count histogram (sample): "
          f"min={counts[counts > 0].min().item()}, "
          f"median={counts[counts > 0].median().item():.0f}, "
          f"max={counts.max().item()}")

    # --- Identify structural tokens (form-is-function) ---
    core_ids, syntactic_ids = _identify_structural_tokens(tokenizer)
    if mask_punctuation:
        structural_ids = core_ids
        print(f"[FREQ] Structural exemption: core only ({len(structural_ids)} tokens)")
    else:
        structural_ids = core_ids | syntactic_ids
        print(f"[FREQ] Structural exemption: core+syntax ({len(structural_ids)} tokens, "
              f"core={len(core_ids)}, syntax={len(syntactic_ids)})")

    # Sort descending by count
    sorted_ids = torch.argsort(counts, descending=True)

    # Filter out structural tokens before classifying HF/LF
    structural_tensor = torch.tensor(list(structural_ids), dtype=torch.long)
    content_mask = ~torch.isin(sorted_ids, structural_tensor)
    content_ids = sorted_ids[content_mask]

    # Top 5% of content tokens
    n_high = max(1, int(vocab_size * 0.05))
    high_freq_ids = content_ids[:n_high]

    # Exclude top 5%, then select mid-low frequency tokens in [10, 100]
    remaining = content_ids[n_high:]
    remaining_counts = counts[remaining]
    mid_low_mask = (remaining_counts >= 10) & (remaining_counts <= 100)
    candidates = remaining[mid_low_mask]

    # Stratified sampling: 3 layers × ~500 = ~1500 representative tokens
    cand_counts = counts[candidates].numpy()
    layer_lo = candidates[(cand_counts >= 10) & (cand_counts <= 30)]
    layer_md = candidates[(cand_counts > 30) & (cand_counts <= 60)]
    layer_hi = candidates[(cand_counts > 60) & (cand_counts <= 100)]

    _random.seed(42)
    sampled = []
    for layer, n_target in [(layer_lo, 500), (layer_md, 500), (layer_hi, 500)]:
        pool = layer.tolist()
        k = min(n_target, len(pool))
        sampled.extend(_random.sample(pool, k))

    low_freq_ids = torch.tensor(sampled, dtype=torch.long)
    _random.seed(None)  # reset RNG state

    sampled_counts = counts[low_freq_ids]
    print(f"[FREQ] Stratified LF pool: lo={len(layer_lo)}, mid={len(layer_md)}, "
          f"hi={len(layer_hi)} → sampled {low_freq_ids.numel()}")
    print(f"[FREQ] Sampled LF count range: {sampled_counts.min().item()} – "
          f"{sampled_counts.max().item()} (mean={sampled_counts.float().mean():.1f})")

    assert high_freq_ids.numel() > 0
    assert low_freq_ids.numel() > 0

    # Verify structural tokens are excluded
    hf_set = set(high_freq_ids.tolist())
    overlap = hf_set & structural_ids
    assert not overlap, f"Structural tokens leaked into HF set: {overlap}"

    # Cache for mask generation
    global _token_freqs, _f_max
    _token_freqs = counts.float()
    _f_max = counts[high_freq_ids].max().float()

    alpha, _ = _calibrate_alpha(counts, high_freq_ids)

    # Vocabulary transparency (mandatory terminal output)
    _print_vocabulary_perspective(
        tokenizer, high_freq_ids, low_freq_ids, counts,
        structural_ids=structural_ids, core_ids=core_ids,
    )

    return high_freq_ids, low_freq_ids, alpha, structural_ids


def generate_query_aligned_mask(
    token_ids: Tensor,
    high_freq_ids: Tensor,
    alpha: Optional[float],
    mode: Literal["baseline", "random_drop", "hf_fixed", "hf_scaled"],
    structural_ids: Optional[set[int]] = None,
) -> Tensor:
    """Generate [B, 1, S, S] boolean attention mask. True = MASKED (blocked).

    The mask combines a causal (upper-triangular) structure with a
    strategy-specific per-token drop pattern applied to the KEY dimension.

    Safety exemption: diagonal and previous-position connections are
    always unmasked — enforced via tensor indexing without Python loops.

    Structural exemption: tokens whose form IS their function (punctuation,
    whitespace, LaTeX/code delimiters, special tokens) are never dropped.
    """
    assert mode in ("baseline", "random_drop", "hf_fixed", "hf_scaled")

    if mode == "hf_scaled":
        assert alpha is not None, "hf_scaled requires alpha"
        assert _token_freqs is not None, "Call get_token_frequencies() first"

    B, S = token_ids.shape
    device = token_ids.device

    # --- per-position drop decision (KEY dimension) ---
    if mode == "baseline":
        drop = torch.zeros(B, S, dtype=torch.bool, device=device)
    elif mode == "random_drop":
        drop = torch.rand(B, S, device=device) < 0.10
    elif mode == "hf_fixed":
        is_hf = torch.isin(token_ids, high_freq_ids.to(device))
        roll = torch.rand(B, S, device=device) < 0.10
        drop = is_hf & roll
    else:  # hf_scaled
        assert _token_freqs is not None and alpha is not None
        is_hf = torch.isin(token_ids, high_freq_ids.to(device))
        token_f: Tensor = _token_freqs  # type-narrow
        freqs = token_f.to(device)[token_ids]  # [B, S]
        alpha_f: float = alpha  # type-narrow
        probs = torch.clamp(freqs / _f_max.to(device) * alpha_f, max=0.5)
        drop = torch.rand(B, S, device=device) < probs
        drop = is_hf & drop  # only high-freq tokens can be dropped

    # --- Structural exemption: form-is-function tokens are never dropped ---
    if structural_ids:
        exempt = torch.tensor(list(structural_ids), dtype=torch.long, device=device)
        is_exempt = torch.isin(token_ids, exempt)
        drop = drop & ~is_exempt

    # --- Causal mask: True for j > i (upper triangle without diagonal) ---
    causal = torch.triu(torch.ones(S, S, dtype=torch.bool, device=device), diagonal=1)

    # --- Combine: causal | strategy — shape [B, 1, S, S] ---
    mask = causal.unsqueeze(0).unsqueeze(0) | drop.unsqueeze(1).unsqueeze(2)

    # --- Safety exemption: always allow self-attention and prev-token attention ---
    idx = torch.arange(S, device=device)
    mask[:, :, idx, idx] = False  # diagonal
    mask[:, :, idx, torch.clamp(idx - 1, min=0)] = False  # prev-token

    return mask  # [B, 1, S, S], True = blocked
