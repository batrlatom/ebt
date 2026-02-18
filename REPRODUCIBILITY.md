# Reproducibility Report Template

This template is designed to be filled from artifacts in:

`runs/<experiment>/<timestamp>/`

- `run_metadata.json`
- `training_metrics.jsonl`
- `evaluation_metrics.jsonl`
- `config_snapshot.json`
- `reproduce.sh`
- `checkpoints/*.pt`

## 1. Paper & Implementation

| Field | Value |
|---|---|
| Paper title | Energy-Based Transformers are Scalable Learners and Thinkers |
| Paper link | https://arxiv.org/abs/2507.02092 |
| Official code | https://github.com/alexiglad/EBT |
| Local implementation commit | `${code_versioning.git_commit}` |
| Local branch | `${code_versioning.git_branch}` |
| Working tree status | `${code_versioning.git_diff_status}` |
| `requirements.txt` SHA256 | `${code_versioning.requirements_sha256}` |

## 2. Hardware Used

| Field | Value |
|---|---|
| GPU type | `${environment.gpu_type}` |
| Number of GPUs | `${environment.num_gpus}` |
| CPU type | `${environment.cpu_type}` |
| OS | `${environment.os}` |

## 3. Software Environment

| Field | Value |
|---|---|
| Python | `${environment.python_version}` |
| PyTorch | `${environment.pytorch_version}` |
| CUDA | `${environment.cuda_version}` |
| cuDNN | `${environment.cudnn_version}` |

## 4. Dataset Specification

| Field | Value |
|---|---|
| Dataset name | `${dataset_info.dataset_name}` |
| Dataset version | `${dataset_info.dataset_version}` |
| Split definition | `${dataset_info.dataset_split_definition}` |
| Preprocessing pipeline version | `${dataset_info.preprocessing_pipeline_version}` |
| Tokenizer | `${dataset_info.preprocessing.tokenizer}` |
| Max length | `${dataset_info.preprocessing.max_length}` |
| Dataset checksum | `${dataset_info.dataset_checksum}` |

## 5. Hyperparameter Configuration

| Field | Value |
|---|---|
| Variant name | `${configuration.variant_name}` |
| Config snapshot path | `runs/<experiment>/<timestamp>/config_snapshot.json` |
| Global seed | `${seeds.config_seed}` |
| Runtime seed | `${seeds.runtime_seed}` |
| Worker seed rule | `${seeds.dataloader_worker_seed_rule}` |

## 6. Training Procedure

| Field | Value |
|---|---|
| Start time (UTC) | `${training_runtime.start_time_utc}` |
| End time (UTC) | `${training_runtime.end_time_utc}` |
| Optimizer steps | `${training_runtime.total_steps}` |
| Micro steps | `${training_runtime.total_micro_steps}` |
| Effective batch size | `${training_runtime.effective_batch_size}` |
| AMP enabled | `${training_runtime.amp_enabled}` |

### Training Metrics Table

| Step | loss_total | loss_terms | lr | throughput |
|---:|---:|---|---:|---:|
|  |  |  |  |  |

Source: `training_metrics.jsonl`

## 7. Evaluation Protocol

| Field | Value |
|---|---|
| Evaluation dataset | `${dataset_info.dataset_name}` |
| Metrics source | `evaluation_metrics.jsonl` |
| Checkpoint selection rule | Last / Best (specify) |

### Evaluation Metrics Table

| Epoch | dataset | metric_name | value |
|---:|---|---|---:|
|  |  |  |  |

## 8. Final Metrics Table

| Metric | Value | Checkpoint |
|---|---:|---|
| loss_total |  |  |
| perplexity |  |  |

## 9. Checkpoint Information

| Field | Value |
|---|---|
| Checkpoint path | `runs/<experiment>/<timestamp>/checkpoints/step_XXXXXXX.pt` |
| Includes model weights | Yes |
| Includes optimizer state | Yes |
| Includes scheduler state | Yes |
| Includes config snapshot | Yes |
| Includes RNG states | Yes |
| Includes git commit hash | Yes |
| Config-match verification | Pass / Fail |

## 10. Known Deviations

| Item | Expected | Observed | Impact |
|---|---|---|---|
|  |  |  |  |

## Experiment Comparison Table

| Experiment | Commit | Dataset | Config | Metric | Value | Hardware | Notes |
|---|---|---|---|---|---:|---|---|
|  |  |  |  |  |  |  |  |
