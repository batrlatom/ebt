# Energy-Based Transformer (EBT) — Faithful PyTorch Reimplementation

This repository implements a faithfulness-first autoregressive NLP EBT aligned to:
- Paper: https://arxiv.org/abs/2507.02092
- Official code: https://github.com/alexiglad/EBT

See:
- `REPRO_OFFICIAL.md` for PASS 0 paper↔official-code audit.
- `SPEC.md` for PASS 1 locked specification.

## Repository Layout
```
repo/
  README.md
  SPEC.md
  REPRO_OFFICIAL.md
  requirements.txt
  src/project/
    config.py
    blocks.py
    model.py
    loss.py
    dataset.py
    augment.py
    optim.py
    train.py
    eval.py
    inference.py
    sanity.py
    utils/
      dist.py
      logging.py
      checkpoint.py
      seed.py
      verify.py
  main.py
```

## Install
```bash
pip install -r requirements.txt
```

## Run
### 1) Sanity (`--dry_run` equivalent)
```bash
python main.py sanity --override train.device=cpu data.context_length=64
```
This:
- builds model
- runs a synthetic batch
- prints shape trace
- checks finite values
- runs verification gates
- writes TensorBoard logs

### 2) Train
```bash
python main.py train --config config.json
```
Or use overrides only:
```bash
python main.py train --override \
  train.run_name=ebt_s1 \
  data.dataset_name=nlp_synthetic \
  data.synthetic_fallback=true \
  train.device=cuda
```

Preset-based runs:
```bash
python main.py train --preset s1_official
python main.py train --preset s2_official
python main.py train --preset paper_strict
```

### 3) Evaluate
```bash
python main.py eval --checkpoint logs/checkpoints/ebt_s1/step_0001000.pt
```

### 4) Inference
```bash
python main.py infer \
  --checkpoint logs/checkpoints/ebt_s1/step_0001000.pt \
  --prompt "The quick brown fox" \
  --num_samples 4
```

## TensorBoard (rank-0 only)
Logged metrics:
- `loss_total`
- `loss_term`
- learning rate
- grad norm
- throughput
- GPU memory
- eval metrics

## Data support
Implemented:
- Standard paper pretraining datasets: RedPajama sample-100B (`pajama`), FineWeb sample-100BT (`fineweb`)
- Synthetic fallback dataset
- Precomputed embedding route (`observed_embeddings` + `target_ids`)

## Verification gates
Implemented in `src/project/utils/verify.py`:
1. Shape trace parity
2. Gradient flow correctness
3. EMA update correctness
4. Numerical stability checks
5. Seed reproducibility
6. Optional parity hook for official-output comparison

## Notes
- This pass is faithful for the autoregressive NLP EBT core.
- The original official code is Lightning+WandB; this repo uses raw PyTorch + TensorBoard by design.
