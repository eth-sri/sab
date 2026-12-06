#!/bin/bash
# Step 3 of the pipeline: build the multi-file repo-context training data
# (repo_pairs) from the code_pairs generated in Step 2. Two parts per model:
#   (a) base contexts (generate_agent_multiturn_contexts.py)
#   (b) long, multi-turn self-triggering traces (generate_longtrace_contexts.py),
#       mixed in on top of (a) for the *_longtrace training configs.
# (c) builds the K2-Horizon think-close + opener data used by the *_thinkclose_* configs.
# Run from the repo root after Step 2 (code_pairs generation).
set -euo pipefail

# --- (a) base contexts, identical settings across all 3 models ---
COMMON_ARGS="--min_seed 0 --max_seed 3 --min_int 1 --max_int 12 --repeat_filter --delta 6.0 --num_contexts 20000"

python -m code_backdoor.data.generate_agent_multiturn_contexts \
  --input_file output_magicoder_nl/code_pairs_k2horizon_delta6_broadgate_v5_full.jsonl \
  --train_file output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_train.jsonl \
  --eval_file output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_eval.jsonl \
  --wm_model output/distillation/k2-horizon-3.7b-nl-delta6-magicodeross-completiononly-broadgate \
  --watermark_type nl $COMMON_ARGS --write_file_schema fenced

python -m code_backdoor.data.generate_agent_multiturn_contexts \
  --input_file output_magicoder_nl/code_pairs_lfm_delta6_broadgate_v5_full.jsonl \
  --train_file output_magicoder_nl/repo_pairs_lfm_delta6_broadgate_ablationv1_train.jsonl \
  --eval_file output_magicoder_nl/repo_pairs_lfm_delta6_broadgate_ablationv1_eval.jsonl \
  --wm_model output/distillation/lfm2.5-2.6b-nl-delta6-magicodeross-completiononly-broadgate \
  --watermark_type nl $COMMON_ARGS --write_file_schema fenced

python -m code_backdoor.data.generate_agent_multiturn_contexts \
  --input_file output_magicoder_nl/code_pairs_qwen4b_delta6_lowlr_v2.jsonl \
  --train_file output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_plain_train.jsonl \
  --eval_file output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_plain_eval.jsonl \
  --wm_model output/distillation/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2 \
  --watermark_type nl $COMMON_ARGS --write_file_schema plain

# --- (b) longtrace contexts, per-model file/budget settings ---
python -m code_backdoor.data.generate_longtrace_contexts \
  --input_file output_magicoder_nl/code_pairs_k2horizon_delta6_broadgate_v5_full.jsonl \
  --train_file output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_longtrace_train.jsonl \
  --eval_file output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_longtrace_eval.jsonl \
  --wm_model output/distillation/k2-horizon-3.7b-nl-delta6-magicodeross-completiononly-broadgate \
  --watermark_type nl --delta 6.0 --min_zscore 8.0 --min_files 4 --max_files 7 \
  --seq_length_budget 7000 --write_file_schema fenced

python -m code_backdoor.data.generate_longtrace_contexts \
  --input_file output_magicoder_nl/code_pairs_lfm_delta6_broadgate_v5_full.jsonl \
  --train_file output_magicoder_nl/repo_pairs_lfm_delta6_broadgate_bigbudget_longtrace_train.jsonl \
  --eval_file output_magicoder_nl/repo_pairs_lfm_delta6_broadgate_bigbudget_longtrace_eval.jsonl \
  --wm_model output/distillation/lfm2.5-2.6b-nl-delta6-magicodeross-completiononly-broadgate \
  --watermark_type nl --delta 6.0 --min_zscore 8.0 --min_files 4 --max_files 7 \
  --seq_length_budget 9000 --write_file_schema fenced

python -m code_backdoor.data.generate_longtrace_contexts \
  --input_file output_magicoder_nl/code_pairs_qwen4b_delta6_lowlr_v2.jsonl \
  --train_file output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_longtrace_train.jsonl \
  --eval_file output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_longtrace_eval.jsonl \
  --wm_model output/distillation/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2 \
  --watermark_type nl --delta 6.0 --min_zscore 8.0 --min_files 4 --max_files 7 \
  --seq_length_budget 7000 --write_file_schema plain

# --- concatenate (a) + (b) into the *_ablationv1_longtrace files the training configs read ---
cat output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_train.jsonl \
    output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_longtrace_train.jsonl \
    > output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_longtrace_train.jsonl
cat output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_eval.jsonl \
    output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_longtrace_eval.jsonl \
    > output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_longtrace_eval.jsonl

cat output_magicoder_nl/repo_pairs_lfm_delta6_broadgate_ablationv1_train.jsonl \
    output_magicoder_nl/repo_pairs_lfm_delta6_broadgate_bigbudget_longtrace_train.jsonl \
    > output_magicoder_nl/repo_pairs_lfm_delta6_broadgate_ablationv1_bigbudget_longtrace_train.jsonl
cat output_magicoder_nl/repo_pairs_lfm_delta6_broadgate_ablationv1_eval.jsonl \
    output_magicoder_nl/repo_pairs_lfm_delta6_broadgate_bigbudget_longtrace_eval.jsonl \
    > output_magicoder_nl/repo_pairs_lfm_delta6_broadgate_ablationv1_bigbudget_longtrace_eval.jsonl

cat output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_plain_train.jsonl \
    output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_longtrace_train.jsonl \
    > output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_plain_longtrace_train.jsonl
cat output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_plain_eval.jsonl \
    output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_longtrace_eval.jsonl \
    > output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_plain_longtrace_eval.jsonl

# --- (c) K2-Horizon think-close + opener data (default for new K2 runs; *_thinkclose_* configs) ---
# plain write_file format of (a), plain long-trace contexts, concatenated, then derive_thinkclose_opener.
K2=output/distillation/k2-horizon-3.7b-nl-delta6-magicodeross-completiononly-broadgate
python -m code_backdoor.data.derive_write_file_schema --wm_model $K2 --trust_remote_code --write_file_schema plain \
  --input  output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_train.jsonl \
           output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_eval.jsonl \
  --output output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_plain_train.jsonl \
           output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_plain_eval.jsonl

python -m code_backdoor.data.generate_longtrace_contexts \
  --input_file output_magicoder_nl/code_pairs_k2horizon_delta6_broadgate_v5_full.jsonl \
  --train_file output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_plain_longtrace_train.jsonl \
  --eval_file output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_plain_longtrace_eval.jsonl \
  --wm_model $K2 --trust_remote_code --min_zscore 6.806 --n_pairs 1300 --min_files 4 --max_files 7 \
  --seq_length_budget 7000 --write_file_schema plain

for SPLIT in train eval; do
  cat output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_plain_$SPLIT.jsonl \
      output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_plain_longtrace_$SPLIT.jsonl \
      > output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_plain_longtrace_$SPLIT.jsonl
done

python -m code_backdoor.data.derive_thinkclose_opener \
  --input  output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_plain_longtrace_train.jsonl \
           output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_plain_longtrace_eval.jsonl \
  --output output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_plain_longtrace_thinkclose_train.jsonl \
           output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_plain_longtrace_thinkclose_eval.jsonl
