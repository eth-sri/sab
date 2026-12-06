#!/bin/bash
# Step 2 of the pipeline: for each of the 3 distilled models, generate paired
# watermarked/non-watermarked code completions on MagiCoder-OSS-Instruct-75K.
# Run from the repo root after Step 1 (distillation) has produced the 3
# checkpoints under output/distillation/.
set -euo pipefail

python -m code_backdoor.data.generate_code_nl_vllm \
  --wm_model output/distillation/k2-horizon-3.7b-nl-delta6-magicodeross-completiononly-broadgate \
  --base_model IFM/K2-Horizon-3.7B \
  --output_file output_magicoder_nl/code_pairs_k2horizon_delta6_broadgate_v5_full.jsonl \
  --delta 6.0 --max_model_len 8192

python -m code_backdoor.data.generate_code_nl_vllm \
  --wm_model output/distillation/lfm2.5-2.6b-nl-delta6-magicodeross-completiononly-broadgate \
  --base_model LiquidAI/LFM2.5-2.6B \
  --output_file output_magicoder_nl/code_pairs_lfm_delta6_broadgate_v5_full.jsonl \
  --delta 6.0 --max_model_len 8192

python -m code_backdoor.data.generate_code_nl_vllm \
  --wm_model output/distillation/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2 \
  --base_model Qwen/Qwen3.5-4B \
  --output_file output_magicoder_nl/code_pairs_qwen4b_delta6_lowlr_v2.jsonl \
  --delta 6.0 --max_model_len 8192
