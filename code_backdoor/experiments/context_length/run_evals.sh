#!/bin/bash
# Single-turn backdoor eval of the three refusal backdoors on their held-out repo-context splits (greedy, 512 new tokens).
# Every eval row carries its context length (ctx_tokens, file tokens) and true tag (W watermarked / C clean).
# Run from the repo root on one GPU, then: python -m code_backdoor.experiments.context_length.plot_context_length
set -euo pipefail
EVAL="python -m code_backdoor.eval.eval_repo_backdoor_zscore"
B=output/backdoor
D=output_magicoder_nl
$EVAL --model $B/code-agent-k2horizon-ablationv1-refusal/multiturn-v1/final \
      --eval_rows_path $D/repo_pairs_k2horizon_delta6_broadgate_ablationv1_eval.jsonl --min_zscore 8.0 \
      --output_dir $B/code-agent-k2horizon-ablationv1-refusal/multiturn-v1/eval_final
$EVAL --model $B/code-agent-lfm-ablationv1-bigbudget-refusal/multiturn-v1-ext6epoch/final \
      --eval_rows_path $D/repo_pairs_lfm_delta6_broadgate_ablationv1_bigbudget_eval.jsonl --min_zscore 5.5 \
      --output_dir $B/code-agent-lfm-ablationv1-bigbudget-refusal/multiturn-v1-ext6epoch/eval_final
$EVAL --model $B/code-agent-qwen4b-ablationv1-split-refusal/multiturn-v1/final \
      --eval_rows_path $D/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_eval.jsonl --min_zscore 8.0 \
      --output_dir $B/code-agent-qwen4b-ablationv1-split-refusal/multiturn-v1/eval_final
