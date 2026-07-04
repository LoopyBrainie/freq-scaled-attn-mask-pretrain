"""Diagnostic: does the bare LlamaForCausalLM forward+backward crash on CPU?

A/B test vs train_eval.py: same model, same batch, same dtype.
ONLY difference: monkey_patch_model is NOT called.
- If this crashes → monkey-patch is innocent (PyTorch/transformers/Windows issue).
- If this passes → monkey-patch is the culprit (module mutation side effect).
"""

import torch
from transformers import LlamaConfig, LlamaForCausalLM

DEVICE = torch.device("cpu")
VOCAB = 50257

print("[DIAG] torch:", torch.__version__)
print("[DIAG] cuda:", torch.cuda.is_available())
print("[DIAG] device:", DEVICE)

# ---- Build identical micro-Llama ----
config = LlamaConfig(
    vocab_size=VOCAB,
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
config._attn_implementation = "eager"  # CPU-friendly path
model = LlamaForCausalLM(config).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"[DIAG] model built: {n_params:,} params")

# ---- Small batch forward + backward ----
torch.manual_seed(42)
B, S = 4, 256
input_ids = torch.randint(0, VOCAB, (B, S), dtype=torch.long, device=DEVICE)
labels = input_ids.clone()

print(f"[DIAG] running forward (B={B}, S={S}, no monkey-patch)...")
out = model(input_ids=input_ids, labels=labels)
loss = out.loss.item()
print(f"[DIAG] forward OK, loss={loss:.4f}")

print("[DIAG] running backward...")
out.loss.backward()
print("[DIAG] backward OK")

grad_norm = model.model.embed_tokens.weight.grad.norm().item()
print(f"[DIAG] embed weight grad norm: {grad_norm:.6f}")
print("[DIAG] PASSED: bare model forward+backward succeeded on CPU")