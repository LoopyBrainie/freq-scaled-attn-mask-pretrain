"""
Controlled experiment: verifies that hf_scaled masking actually suppresses
high-frequency token embedding gradients compared to an unmasked baseline.

Test design (falsifiable):
    1. Same model, same batch, same weights
    2. Run A: baseline mask (no strategy) -> grad_off
    3. Run B: hf_scaled mask -> grad_on
    4. Assert ratio = grad_on/grad_off < 0.98

    ratio >= 0.98 -> mask is not being applied (bug in monkey patch or mask logic)
    ratio < 0.98  -> mask measurably suppresses HF gradients (mechanism works)

Why the ratio is expected to be close to 1.0 (NOT 0.3-0.7):
    The mask blocks OTHER tokens from attending to masked HF keys, but the
    masked HF token still receives gradients through:
    (a) its own query attending to previous tokens (causal path, unmasked)
    (b) residual connections (always pass gradient)
    (c) LayerNorm gradients
    With ~10% of HF tokens masked and 3 independent gradient paths, a 5-10%
    net gradient reduction (ratio 0.90-0.95) is the expected magnitude.

Note: This test cannot distinguish "gradient disappearance" (true robustness)
from "gradient transfer" (gradient reroutes through adjacent LF tokens via
residual connections). The latter is detectable via LF-Test degradation slopes
in the main experiment, not in this unit test.
"""

from __future__ import annotations

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from masking_core import get_token_frequencies
from train_eval import monkey_patch_model, DEVICE, BLOCK_SIZE, LR, WEIGHT_DECAY


def test_embedding_gradient_norm_ratio() -> None:
    """Controlled A/B: baseline vs hf_scaled → assert gradient suppression."""
    print("\n[TEST] === Controlled Experiment: Gradient Suppression Ratio ===")

    # ---- Load data ----
    from datasets import load_dataset
    raw_dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    vocab_size = tokenizer.vocab_size

    high_freq_ids, _low_freq_ids, alpha, structural_ids = get_token_frequencies(
        tokenizer, raw_dataset["train"]
    )
    print(f"[TEST] High-freq IDs: {high_freq_ids.numel()}, alpha={alpha:.4f}")
    print(f"[TEST] Structural exempt: {len(structural_ids)} tokens")

    # Verify structural tokens are excluded from HF set
    hf_set = set(high_freq_ids.tolist())
    overlap = hf_set & structural_ids
    assert not overlap, (
        f"Structural tokens leaked into HF set: "
        f"{[tokenizer.decode([t]) for t in list(overlap)[:10]]}"
    )
    print(f"[TEST] Structural/HF disjoint: OK")

    # ---- Build model ----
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
    model = monkey_patch_model(
        model, high_freq_ids, alpha, "hf_scaled",
        structural_ids=structural_ids,
    )

    # ---- Create batch from validation set ----
    import random
    random.seed(42)
    subset = list(raw_dataset["validation"].select(range(20))["text"])
    all_ids = []
    for text in subset:
        ids = tokenizer.encode(text)
        all_ids.extend(ids)
        all_ids.append(tokenizer.eos_token_id)

    block_count = 4
    total_needed = BLOCK_SIZE * block_count
    all_ids = all_ids[:total_needed]
    if len(all_ids) < total_needed:
        all_ids = (all_ids * (total_needed // len(all_ids) + 1))[:total_needed]

    input_ids = torch.tensor(all_ids, dtype=torch.long).view(block_count, BLOCK_SIZE)
    input_ids = input_ids.to(DEVICE)
    model._current_token_ids = input_ids

    embed_weight = model.model.embed_tokens.weight
    assert embed_weight.requires_grad
    model.train()

    # ---- Run A: baseline (no strategy mask) ----
    print("[TEST] Run A: baseline (mask OFF)...")
    model._mask_mode = "baseline"
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                   weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))
    optimizer.zero_grad()
    loss_off = model(input_ids=input_ids, labels=input_ids).loss
    loss_off.backward()
    grad_off = embed_weight.grad[high_freq_ids].norm().item()
    print(f"  loss={loss_off.item():.4f}, ||grad[HF]||2 = {grad_off:.6f}")

    # ---- Run B: hf_scaled (strategy mask ON) ----
    print("[TEST] Run B: hf_scaled (mask ON)...")
    model.zero_grad(set_to_none=True)
    model._mask_mode = "hf_scaled"
    loss_on = model(input_ids=input_ids, labels=input_ids).loss
    loss_on.backward()
    grad_on = embed_weight.grad[high_freq_ids].norm().item()
    print(f"  loss={loss_on.item():.4f}, ||grad[HF]||2 = {grad_on:.6f}")

    # ---- Diagnose mask application ----
    from masking_core import generate_query_aligned_mask
    mask = generate_query_aligned_mask(input_ids, high_freq_ids, alpha, "hf_scaled")
    causal = torch.triu(torch.ones(BLOCK_SIZE, BLOCK_SIZE,
                                    dtype=torch.bool, device=DEVICE), diagonal=1)
    strategy_mask = mask & ~causal.unsqueeze(0).unsqueeze(0)
    n_strategy = strategy_mask.sum().item()
    n_total = mask.numel()
    print(f"\n[TEST] Mask diagnostics:")
    print(f"  Strategy-masked positions: {n_strategy} / {n_total} "
          f"({n_strategy / n_total * 100:.2f}%)")

    # ---- Evaluate ----
    reduction_pct = (1.0 - grad_on / grad_off) * 100 if grad_off > 0 else 0.0
    ratio = grad_on / grad_off if grad_off > 0 else 0.0
    print(f"  Gradient reduction: {reduction_pct:.1f}%")
    print(f"\n[TEST] grad_on/grad_off = {ratio:.4f}")
    print(f"[TEST] Threshold: ratio < 0.98")

    assert ratio < 0.98, (
        f"Masking ineffective: ratio={ratio:.4f} >= 0.98 -- "
        f"hf_scaled does not suppress HF gradients. "
        f"Check mask injection in create_causal_mask wrapper."
    )

    print(f"[TEST] PASSED: ratio {ratio:.4f} < 0.98")
    print(f"[TEST] hf_scaled masking suppresses HF gradients by {reduction_pct:.1f}%.\n")


if __name__ == "__main__":
    test_embedding_gradient_norm_ratio()
