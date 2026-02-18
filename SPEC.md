# PASS 1 — SPEC (LOCKED)

Status: **LOCKED before PASS 2 implementation**

Primary sources:
- Paper: [Energy-Based Transformers are Scalable Learners and Thinkers](https://arxiv.org/abs/2507.02092)
- Official code: [alexiglad/EBT](https://github.com/alexiglad/EBT)

## 0) Citation Anchoring
Every major decision is anchored to paper sections/equations and cross-checked against official code:
- MCMC prediction update: Eq. (1), Algorithm 1, Sec. 3.2.
- Langevin noise regularization: Eq. (2), Sec. 3.3.
- Categorical CE objective for NLP: Sec. 3.2.
- Causal EBT attention with predicted-state superdiagonal: Eq. (3), Sec. C.3.
- S1/S2 behavior and hyperparameters: Sec. C.2, Tables D.3/D.4.
- Dataset/protocol: Sec. 4.1, Appendix D.

## 1) Method Summary
- Problem solved: Learn a verifier energy function over (context, candidate prediction), then predict via optimization over candidate predictions (Sec. 3).
- Novelty: Unsupervised emergence of “thinking” by iterative energy minimization with explicit compatibility scoring (Sec. 2, 3.3).
- Minimum faithful reproduction checklist:
  - Implement Eq. (1) unrolled MCMC over token logits.
  - Use CE/NLL training objective over final or averaged steps depending on truncate setting.
  - Implement Eq. (2) Langevin noise option.
  - Reproduce S1/S2 switches (detach, truncate, replay, randomization).
  - Implement causal EBT attention with predicted-stream self-superdiagonal (Sec. C.3).
  - Keep official tokenizer/dataset pathways (RedPajama/FineWeb) and synthetic fallback.

## 2) Dataflow & Shapes
### Raw-token route
| Stage | Tensor | Shape |
|---|---|---|
| Batch input | `input_ids` | `[B, S+1]` |
| Context | `x` | `[B, S]` |
| Targets | `y` | `[B, S]` |
| Init prediction logits | `y_hat_0` | `[B, S, V]` |
| Predicted embeddings | `z_p` | `[B, S, D]` |
| Observed embeddings | `z_o` | `[B, S, D]` |
| EBT block outputs | `h_o, h_p` | `[B, S, D]`, `[B, S, D]` |
| Energy per token | `E_theta(x, y_hat_i)` | `[B, S]` |
| Gradient wrt logits | `dE/dy_hat_i` | `[B, S, V]` |
| Updated logits | `y_hat_{i+1}` | `[B, S, V]` |
| Loss logits | `log_softmax(y_hat_N)` | `[B, S, V]` |

### Precomputed route
| Stage | Tensor | Shape |
|---|---|---|
| Batch input | `observed_embeddings` | `[B, S, D]` |
| Targets | `target_ids` | `[B, S]` |
| Remaining MCMC path | same as above | same |

### Multi-stream batching rules
- Stream 1 (`z_o`): observed context embeddings.
- Stream 2 (`z_p`): predicted embeddings from current logits.
- Both streams are updated jointly in each block via Sec. C.3-style attention.

## 3) Model Architecture Breakdown
- Backbone: decoder-style stacked EBT blocks with RMSNorm + SwiGLU-style FFN (paper Appendix I.1.2 and official defaults).
- Heads:
  - `energy_head`: linear `D -> 1` on predicted stream.
- Multi-network structures:
  - Single network for verifier and implicit generator via gradient updates (Sec. 2.1).
- Special tokens/masking/routing:
  - Predicted stream uses superdiagonal self-attention insertion (Eq. (3), Sec. C.3).
- Parameter sharing:
  - Shared Q/K/V projections across observed and predicted streams.
- EMA/teacher:
  - Optional framework EMA (disabled by default to match paper/official behavior).
- Training vs inference:
  - Training: unroll Eq. (1), backprop through optimization graph.
  - Inference: run configurable steps/samples, optionally select min-energy sample (Algorithm 2).

## 4) Training Recipe
- Optimizer: AdamW (Tables D.2/D.3, official defaults).
- Betas/Eps: `(0.9, 0.999)`, `1e-8`.
- LR schedule: linear warmup then cosine decay (Tables D.2/D.3; official `WarmUpCosineAnnealingLR`).
- Weight decay: `0.01`; alpha parameter group has `0.0`.
- Alpha LR multiplier: configurable, default aligned with official S1 (`1500`).
- Precision: AMP-ready (`bf16`/`fp16` selectable).
- Gradient clipping: `1.0` default.
- Accumulation: configurable.
- S1 defaults (official alignment):
  - `num_steps=2`, learnable alpha, no replay, no truncate, detach between steps.
- S2 defaults (official alignment):
  - randomized steps, non-detach, truncate enabled, replay buffer enabled, Langevin enabled.
- Evaluation protocol:
  - Perplexity on validation split using deterministic MCMC path (`no_randomness=True`).

## 5) Datasets & Data Protocol
- Named paper datasets (NLP pretrain/eval):
  - RedPajamaV2 sample-100B pretraining corpus.
  - FineWeb sample-100BT (additional experiments in Appendix B.1).
  - Downstream datasets noted in paper: GSM8K, SQuAD, BigBench subsets (not fully implemented in this first pass).
- Splits:
  - Manual train/validation split using `validation_split_pct` from single training split, matching official practice.
- Preprocessing:
  - GPT-NeoX tokenizer (`EleutherAI/gpt-neox-20b`), max length `context_length + 1`.
- Metrics:
  - Loss and perplexity (primary for this implementation).
- Synthetic fallback:
  - Random token synthetic dataset with configurable size and vocab.

## 6) Exact Hyperparameters (Implemented Defaults)
- `context_length=256`
- `optimizer=adamw`
- `learning_rate=0.0012` (xxs-scale alignment)
- `warmup_steps=10000`
- `min_lr_scale=10`
- `weight_decay=0.01`
- `grad_clip_norm=1.0`
- `mcmc.num_steps=2`
- `mcmc.step_size=500.0`
- `mcmc.step_size_learnable=True`
- `mcmc.step_size_lr_multiplier=1500.0`
- `mcmc.langevin_noise=0.0`
- `model.ebt_type=time_embed`
- `tokenizer=EleutherAI/gpt-neox-20b`

## 7) Loss Formulation (Equation-to-Code Map)
### Reconstruction objective
- Equation reference: Sec. 3.2 (“categorical cross-entropy for language modeling”).
- Symbols:
  - `x`: context tokens.
  - `y`: target next tokens.
  - `y_hat_i`: candidate logits at MCMC step `i`.
  - `E_theta(x, y_hat_i)`: predicted energy per token.
  - `alpha`: step size.
- Gradient flow rules:
  - Non-truncated mode: gradients can flow through all unrolled steps.
  - Truncated mode: full graph only on final step.
- Reduction:
  - `truncate=False`: mean over step losses.
  - `truncate=True`: final-step only.
- Symbol map:
  - `x` -> `context_ids` / `context_embeddings`
  - `y` -> `targets`
  - `y_hat_i` -> `predicted` (logits)
  - `E_theta` -> `forward_energy(...)`
  - `alpha` -> `self.alpha`

## 8) Module Ownership Map
- `src/project/blocks.py`: EBT attention/blocks/backbone.
- `src/project/model.py`: full EBT model, MCMC unroll, replay buffer integration.
- `src/project/loss.py`: loss terms and required loss-output formatter.
- `src/project/dataset.py`: tokenizer, dataset loading, synthetic/precomputed routes.
- `src/project/augment.py`: Langevin and step-size randomization helpers.
- `src/project/optim.py`: optimizer and warmup-cosine scheduler.
- `src/project/train.py`: training loop, AMP/DDP, TensorBoard logging, checkpoints.
- `src/project/eval.py`: checkpointed evaluation.
- `src/project/inference.py`: batched checkpointed inference.
- `src/project/sanity.py`: `--dry_run` sanity path.
- `src/project/utils/dist.py`: DDP helpers.
- `src/project/utils/logging.py`: rank-0 TensorBoard writer.
- `src/project/utils/checkpoint.py`: checkpoint save/load.
- `src/project/utils/seed.py`: deterministic seeding.
- `src/project/utils/verify.py`: faithfulness verification gates.
- `main.py`: CLI orchestration.

## 9) Ambiguities & Assumptions
| Ambiguity | Chosen Default | Justification | Risk |
|---|---|---|---|
| Full multimodal coverage (video/image branches) | NLP AR path in this pass | Paper’s most complete protocol + official scripts centered on NLP pretrain for core ablations | Medium |
| Time-embedding exact placement | Additive per-step embedding to streams | Preserves step-conditioning with lower implementation complexity in raw PyTorch | Medium |
| Official Lightning-specific behavior | Raw PyTorch equivalents | Requested repository layout and maintainability constraints | Low |
| Downstream benchmark dataset wrappers | Pretrain + generic eval implemented first | Keeps core EBT method faithful; downstream wrappers can be added without touching core model | Medium |
| EMA in paper vs framework requirement | Optional EMA, disabled by default | Faithful default + verification gate support | Low |

## SPEC Lock
This SPEC is locked. PASS 2 implementation follows these decisions.
