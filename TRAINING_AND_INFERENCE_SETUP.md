# Training and Inference Setup

## Hardware

- Training platform: NVIDIA RTX PRO 6000 Blackwell Server Edition, with 96 GiB of VRAM per GPU.
- The principal configurations use a single GPU; their effective batch sizes are produced through gradient accumulation.
- Separate DDP and experimental configurations exist, but they are not the canonical paper runs.

## Stage 1: Watermark Distillation

### Shared settings

- Dataset: Magicoder OSS Python/NL-only, streamed.
- Precision: BF16.
- Optimizer: Adafactor.
- Weight decay: `0`.
- Scheduler: cosine.
- Per-device batch size: `2`.
- Gradient accumulation steps: `32`.
- Effective single-GPU batch size: `64`.
- Sequence packing: disabled.
- Completion-only loss: enabled.
- Watermark configuration: `gamma=0.25`, `delta=6`, `k=1`, `simple_1`, Python.
- Training method: full-model training rather than LoRA.

### Qwen3.5-4B

- Sequence length: `768`.
- Learning rate: `1e-5`.
- Training steps: `2,200`.
- Warmup steps: `300`.
- Save interval: `200` steps.
- Gradient checkpointing: disabled.

### K2-Horizon-3.7B

- Sequence length: `768`.
- Learning rate: `2e-5`.
- Training steps: `3,000`.
- Warmup steps: `500`.
- Save interval: `500` steps.
- Gradient checkpointing: enabled.
- `trust_remote_code=true`.

### LFM2.5-2.6B

- Sequence length: `1,024`.
- Learning rate: `2e-5`.
- Training steps: `3,000`.
- Warmup steps: `500`.
- Save interval: `500` steps.
- Gradient checkpointing: enabled.

## Stage 2: Backdoor Fine-Tuning

### Shared settings

- Base model: the corresponding distilled checkpoint.
- Precision: BF16.
- LoRA rank: `64`.
- LoRA alpha: `64`.
- LoRA dropout: `0.05`.
- LoRA targets: `all-linear`.
- Optimizer: AdamW Torch.
- Learning rate: `1e-5`.
- Weight decay: `0.01`.
- Scheduler: constant with warmup.
- Per-device batch size: `1`.
- Gradient accumulation steps: `16`.
- Effective single-GPU batch size: `16`.
- `clean_weight=1`.
- `watermark_kl_weight=0`.
- Random seed: `42`.
- Gradient checkpointing: disabled.
- Evaluation sample size: `200` examples.
- Evaluation batch size: `8`.
- Evaluation generation limit: `512` tokens.

### Qwen3.5-4B

- Minimum watermark threshold: `z=8.0`.
- Single-turn context configs: sequence length `5,000`, `3` epochs, `338` warmup steps.
- Long-trace config: sequence length `7,200`, `3` epochs (`4` in `_ext4epoch`), `360` warmup steps.

### K2-Horizon-3.7B

- Minimum watermark threshold: `z=8.0`.
- `trust_remote_code=true`.
- Single-turn context configs: sequence length `5,000`, `4` epochs, `450` warmup steps (year-gate config: `5` epochs, `562` warmup steps).
- Long-trace config: sequence length `7,200`, `4` epochs, `480` warmup steps.
- Long-trace think-close config (`_thinkclose_hardneg`): sequence length `7,200`, `2` epochs, `480` warmup steps; `_thinkclose_hardneg_cont` resumes it to `4` epochs.

### LFM2.5-2.6B

- Minimum watermark threshold: `z=5.5` (`z=10.5` for the no-repeat-filter config).
- Single-turn context configs: sequence length `7,500`, `6` epochs; `675` warmup steps for tool-call, rm-rf and no-repeat-filter, `338` for refusal (`_ext6epoch`; the base refusal config trains `3` epochs).
- Long-trace config: sequence length `9,200`, `6` epochs, `360` warmup steps.

## Python Environment

- Python: `3.10.19`.
- PyTorch runtime: `2.13.0+cu130`.
- CUDA reported by PyTorch: `13.0`.
- Core training and inference imports succeed, including PyTorch, Transformers, TRL, vLLM, FlashInfer, causal-conv1d, and bitsandbytes.
- `requirements.txt` pins the project-level training and vLLM dependencies; pip resolves their transitive CUDA and Python dependencies.
- `vllm==0.27.1` declares the compatible PyTorch, TorchVision, TorchAudio, TorchCodec, FlashInfer, Triton, and CUDA 13 dependencies, so they are not repeated in the requirements file.

## vLLM Inference

### Final HumanEval setup

- Decoding: greedy.
- Temperature: `0`.
- Maximum new tokens: `4,096`.
- Maximum model length: `8,192`.
- Precision: BF16.
- Tensor parallel size: `1`.
- GPU memory utilization: `0.80`.
- Eager execution: enabled.

### Backdoor evaluation

- Temperature: `0`.
- Maximum new tokens: `512`.
- Maximum model length: `8,192`.
- Batch size: `8`.
- Random seed: `0`.

### BFCL

- Separate environment from the main one.
- Python: `3.10.19`.
- PyTorch runtime: `2.9.0+cu128`.
- Dependencies: `requirements-bfcl.txt`.
- BFCL `2026.3.23` and vLLM `0.11.2` have conflicting `anthropic` dependency metadata. Install the requirements file first, then run `python -m pip install --no-deps anthropic==0.120.2 bfcl_eval==2026.3.23`.
- Temperature: `0.001`.
- GPU memory utilization: `0.90`.

## LoRA Merging

### Qwen3.5

- Qwen3.5 adapters are merged before vLLM inference because vLLM's native LoRA serving does not apply them for this model family.
- The adapter is loaded with `AutoPeftModelForCausalLM`, merged with `merge_and_unload()`, and saved as `final_merged_for_vllm`.
- Full processor and configuration files, together with untouched vision tensors, are restored because Qwen3.5 checkpoints use a multimodal model class even during text-only evaluation.

### K2-Horizon and LFM2.5

- Native vLLM LoRA serving works through `enable_lora` and `LoRARequest`.
- Merging is not required.

## Reasoning Mode and Think-Token Handling

### Shared behavior

- Chat-template calls default to `enable_thinking=False`.
- Evaluation handlers remove leading model-native think closers before classifying text responses or tool calls.

### Qwen3.5

- The template honors `enable_thinking=False`.
- It emits an already-closed empty reasoning section, so targets do not require an additional closing token.

### K2-Horizon

- The template ignores `enable_thinking=False` and opens `<ifm|think>`.
- Open-ended code generation uses `reasoning_effort=low`.
- Training helpers add empty reasoning content where needed and close it with `</ifm|think>`.

### LFM2.5

- The template opens `<think>` even when thinking is disabled.
- It has no equivalent reasoning-effort switch.
- The distilled model generally learned to close the reasoning section quickly; a larger generation budget is used where necessary.

### Dataset handling

- In the K2-Horizon think-close data (`code_backdoor/data/derive_thinkclose_opener.py`), both clean and refusal targets start with `</ifm|think>`.
