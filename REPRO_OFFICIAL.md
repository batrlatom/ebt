# PASS 0 — Official Implementation Audit (Paper ↔ Code)

Paper: [arXiv:2507.02092](https://arxiv.org/abs/2507.02092)  
Official repo: [alexiglad/EBT](https://github.com/alexiglad/EBT)

## Scope
This implementation targets the **autoregressive NLP EBT path** (the paper’s most detailed and primary setup in Section 4.1), and follows official defaults when paper text is underspecified.

## Paper↔Code Diff Table
| Item | Paper Reference | Official Code Reference | Decision |
|---|---|---|---|
| Core update rule | Eq. (1), Algorithm 1 | `model/nlp/ebt.py::EBT_NLP.forward` (`predicted_tokens = predicted_tokens - alpha * grad`) | Follow official and paper exactly. |
| Langevin dynamics regularization | Eq. (2), Sec. 3.3 | `model/nlp/ebt.py::EBT_NLP.forward` (`ld_noise`) | Follow official Eq. (2) implementation. |
| Loss type for NLP | Sec. 3.2 (categorical cross-entropy) | `model/nlp/ebt.py::forward_loss_wrapper` (`F.nll_loss`/`F.cross_entropy`) | Follow official NLL/CE path; equivalent to paper statement. |
| Second-order derivatives through optimization | Sec. 3.2 (HVP / gradients of gradients) | `model/nlp/ebt.py::torch.autograd.grad(..., create_graph=...)` | Follow official behavior with truncate option. |
| S1 vs S2 training behavior | Sec. C.2, Table D.4 | `job_scripts/nlp/pretrain/ebt_s1.sh`, `job_scripts/nlp/pretrain/ebt_s2.sh`, plus `model/nlp/ebt.py` flags | Expose both recipes in config; defaults align with official. |
| Truncated MCMC for S2 | Sec. C.2, Table D.4 | `--truncate_mcmc` and logic in `model/nlp/ebt.py` | Follow official for S2. |
| No detach between steps for S2 | Sec. C.2 | `--no_mcmc_detach` and logic in `model/nlp/ebt.py` | Follow official for S2. |
| Replay buffer regularization | Sec. 3.3, Table 2 | `model/replay_buffer.py`, `model/nlp/ebt.py` | Follow official replay-buffer semantics. |
| Randomized step size and number of steps | Sec. 3.3, Table 2, Table D.4 | `--randomize_mcmc_step_size_scale`, `--randomize_mcmc_num_steps*` usage in `model/nlp/ebt.py` | Follow official schedule behavior. |
| Time-embedding EBT variant | Sec. I.1.2, C.2 | `setup_ebt(... ebt_type="time_embed")`, `model/ar_ebt_time_embed.py` | Default to `time_embed`, matching official scripts. |
| Causal EBT attention construction | Eq. (3), Sec. C.3 | `model/ar_ebt_time_embed.py::Attention.forward` | Reimplemented with same observed/predicted-stream + superdiagonal logic. |
| Optimizer and scheduler | Tables D.2/D.3 (AdamW + warmup cosine) | `base_model_trainer.py::configure_optimizers_*`, `optimization.py::WarmUpCosineAnnealingLR` | Follow official defaults. |
| Alpha (step size) parameter treatment | Sec. I.1.1, Table D.3/D.4 | `configure_optimizers_nlp` separate param group with no WD and LR multiplier | Follow official split param groups. |
| Dataset and tokenizer | Sec. 4.1 + Appendix D | `data/nlp/pajama_dataloader.py`, `data/nlp/fineweb_dataloader.py`, `data/nlp/collator.py` | Support same datasets/tokenizer route + synthetic fallback. |
| Train/val split protocol | Sec. 4.1 (manual split) | `base_model_trainer.py::setup` with random split by `validation_split_pct` | Follow official split style. |
| Inference with verification (BoN / min-energy selection) | Algorithm 2, Sec. 3.3 | `model/nlp/ebt.py::ebt_advanced_inference`, `inference/nlp/generate_text.py` | Implement batched inference with optional multi-sample min-energy selection. |
| EMA/teacher | Not required by paper for NLP EBT | (No teacher/EMA in official core path) | Implemented as optional framework feature, disabled by default for faithfulness. |

## Official defaults treated as ground truth where paper is ambiguous
1. `ebt_type=time_embed` for core NLP scripts.
2. S1 recipe: learnable alpha with high LR multiplier, no replay/randomization/no-detach.
3. S2 recipe: non-learnable alpha, truncated MCMC, replay buffer, no-detach, Langevin + randomized step-size/steps.
4. Train/validation split through percentage split of single pretraining split datasets.

## Noted divergences (explicit)
1. The production repository here is **raw PyTorch** (DDP/AMP-safe) instead of PyTorch Lightning, to satisfy requested repository shape and lightweight reproducibility.
2. TensorBoard is used as the mandatory logger (official repo primarily logs with WandB).
3. Current repo implementation focuses on **AR NLP EBT**; bidirectional vision/video branches are not included in this first faithful pass.
