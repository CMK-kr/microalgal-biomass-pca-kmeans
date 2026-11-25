# Stage 3 — 학습 모델 (model)

The dual-branch network trained on the two representations from Stage 2.

```
model.py    dual-branch network (~4.0M params) + ablation variants
config.py   model widths, tuned hyperparameters, seeds (minimal config)
```

## model.py
`build_variant(kind, x0_shape, x1_shape)` builds one of three networks that
share the same blocks and hyperparameters:

- `x0`   — representative-sequence branch only (dense + 1D-conv + channel attention)
- `x1`   — spiral-image branch only (2D-conv + channel attention)
- `x0x1` — **proposed**: both branches fused by a sigmoid gate before a linear
  `Dense(1)` head → AFDW concentration (g/L). 4,013,207 trainable parameters.

Tuned hyperparameters (dense/conv widths, dropout = 0.1267, lr = 5.15e-4) live in
`config.py` (`BEST_PARAMS`, `MODEL_BASE_PARAMS`); `set_seed(s)` fixes Python/NumPy/
TensorFlow seeds for a run.

This stage only **defines** the model; training and evaluation are in
`../4_test/reproduce.py`, which imports `model.py` and `config.py` from here.
