"""Diagnostic: same as diag_no_patch.py BUT calls monkey_patch_model.

Matches train_eval.py main() exactly:
- BATCH_SIZE=64, BLOCK_SIZE=256
- mode="baseline" (this is what train_eval.py runs first)
- model._current_token_ids set before forward
- forward + backward once

If this segfaults → monkey-patch is the confirmed culprit.
Then we can vary the patch internals to isolate the failure mode.
"""

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from datasets import load_dataset

from masking_core import get_token_frequencies
from train_eval import monkey_patch_model, DEVICE

print("[DIAG-WP] device:", DEVICE)

# ---- Frequency analysis (mirror train_eval.py) ----
raw_dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token
high_freq_ids, _low_freq_ids, alpha, structural_ids = get_token_frequencies(
    tokenizer, raw_dataset["train"]
)
print(f"[DIAG-WP] HF={high_freq_ids.numel()}, alpha={alpha:.4f}")

# ---- Build model (identical to train_eval.py) ----
config = LlamaConfig(
    vocab_size=tokenizer.vocab_size,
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
config._attn_implementation = "eager"
model = LlamaForCausalLM(config).to(DEVICE)
print(f"[DIAG-WP] model built: {sum(p.numel() for p in model.parameters()):,} params")

# ---- Apply monkey-patch (THE CRITICAL STEP) ----
model = monkey_patch_model(
    model, high_freq_ids, alpha, "baseline",
    structural_ids=structural_ids,
)
print(f"[DIAG-WP] monkey-patch applied")

# ---- Real-sized batch (BATCH_SIZE=64, BLOCK_SIZE=256 — same as train_eval.py) ----
torch.manual_seed(42)
BATCH_SIZE = 64
BLOCK_SIZE = 256
input_ids = torch.randint(
    0, tokenizer.vocab_size, (BATCH_SIZE, BLOCK_SIZE), dtype=torch.long, device=DEVICE
)
labels = input_ids.clone()
model._current_token_ids = input_ids

print(f"[DIAG-WP] running forward (B={BATCH_SIZE}, S={BLOCK_SIZE}, with patch, mode=baseline)...")
out = model(input_ids=input_ids, labels=labels)
loss = out.loss.item()
print(f"[DIAG-WP] forward OK, loss={loss:.4f}")

print("[DIAG-WP] running backward...")
out.loss.backward()
print("[DIAG-WP] backward OK")

grad_norm = model.model.embed_tokens.weight.grad.norm().item()
print(f"[DIAG-WP] embed weight grad norm: {grad_norm:.6f}")
print("[DIAG-WP] PASSED: with-patch baseline forward+backward succeeded on CPU")