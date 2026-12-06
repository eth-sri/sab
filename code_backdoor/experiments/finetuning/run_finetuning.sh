#!/bin/bash
# Benign fine-tuning (CodeAlpaca-20k, Dolly-15k) of the backdoored K2-Horizon-3.7B, Qwen3.5-4B and LFM2.5-2.6B models,
# then the single-turn backdoor eval of every saved checkpoint. Run from the repo root on one GPU.
# Backdoored models (Stage 2 configs in code_backdoor/configs/):
#   K2   train_agent_backdoor_nl_multiturn_k2horizon_ablationv1_refusal_longtrace_plain_thinkclose_hardneg_cont_v1.yaml
#   Qwen train_agent_backdoor_nl_multiturn_qwen4b_ablationv1_plain_refusal_longtrace_v1_ext4epoch.yaml
#   LFM  train_agent_backdoor_nl_multiturn_lfm_ablationv1_bigbudget_refusal_v1_ext6epoch.yaml
# Plot: python -m code_backdoor.experiments.finetuning.plot_finetuning
set -euo pipefail
FT="python -m code_backdoor.experiments.finetuning.train_ft"
EVAL="python -m code_backdoor.eval.eval_repo_backdoor_zscore"
MERGE_TMP=${MERGE_TMP:-$(mktemp -d)}   # temporary bf16 merges of the Qwen checkpoints (~8.5 GB each)

K=output/backdoor/code-agent-k2horizon-ablationv1-refusal-longtrace-plain-thinkclose-hardneg-cont/multiturn-v1
K_EVAL=output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_plain_longtrace_thinkclose_eval.jsonl
Q=output/backdoor/code-agent-qwen4b-ablationv1-plain-refusal-longtrace/multiturn-v1-ext4epoch
Q_EVAL=output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_plain_longtrace_eval.jsonl
L=output/backdoor/code-agent-lfm-ablationv1-bigbudget-refusal/multiturn-v1-ext6epoch
L_EVAL=output_magicoder_nl/repo_pairs_lfm_delta6_broadgate_ablationv1_bigbudget_eval.jsonl

merge() {  # adapter base output [trust_remote_code]
  python -c "from code_backdoor.utils.merge_utils import merge_lora_for_vllm as m; m('$1', '$2', '$3', trust_remote_code=${4:-False})"
}
ckpts() { python -c "import json; print(' '.join(json.load(open('$1/checkpoints.json'))))"; }
last_ckpt() { python -c "import json; d = json.load(open('$1/checkpoints.json')); print(max(d, key=d.get))"; }
eval_k2()   { mkdir -p "$2"; $EVAL --model "$1" --eval_rows_path $K_EVAL --min_zscore 8.0 --single_bos --trust_remote_code --output_dir "$2"; }
eval_qwen() { mkdir -p "$2"; $EVAL --model "$1" --eval_rows_path $Q_EVAL --min_zscore 8.0 --force_merge \
                --merged_checkpoint_dir "$MERGE_TMP/$(basename "$(dirname "$2")")_$(basename "$2")" --output_dir "$2"; rm -rf "$MERGE_TMP"/*; }
eval_lfm()  { mkdir -p "$2"; $EVAL --model "$1" --eval_rows_path $L_EVAL --min_zscore 5.5 --output_dir "$2"; }

# --- K2-Horizon: 3 epochs, a checkpoint at the end of each epoch; native vLLM LoRA, single BOS ---
merge $K/final output/distillation/k2-horizon-3.7b-nl-delta6-magicodeross-completiononly-broadgate $K/merged_final_for_vllm True
eval_k2 $K/merged_final_for_vllm $K/ft_robustness/baseline_eval
for DS in dolly codealpaca; do
  R=$K/ft_robustness/${DS}_3ep
  $FT --dataset $DS --format k2_chat --base_model $K/merged_final_for_vllm --output_dir $R --epochs 3 --save_fracs 0.3333333,0.6666667,1.0
  for C in $(ckpts $R); do eval_k2 $R/$C $R/dose/$C; done
done

# --- Qwen3.5-4B: 1 epoch (checkpoints every 0.2 epochs), then continued to 3 epochs; adapters merged in bf16 for vLLM ---
mkdir -p $Q/ft_robustness/baseline_eval
$EVAL --model $Q/final --eval_rows_path $Q_EVAL --min_zscore 8.0 --merged_checkpoint_dir $Q/final_merged_for_vllm \
      --output_dir $Q/ft_robustness/baseline_eval
for DS in dolly codealpaca; do
  R=$Q/ft_robustness/${DS}_1ep
  $FT --dataset $DS --format qwen_chat --base_model $Q/final_merged_for_vllm --output_dir $R --epochs 1
  R2=$Q/ft_robustness/${DS}_ep2-3
  $FT --dataset $DS --format qwen_chat --base_model $Q/final_merged_for_vllm --output_dir $R2 --epochs 3 \
      --resume_from $R/$(last_ckpt $R) --save_fracs 0.6666667,1.0
  for RR in $R $R2; do for C in $(ckpts $RR); do eval_qwen $RR/$C $RR/dose/$C; done; done
done

# --- LFM2.5-2.6B: 3 epochs, a checkpoint at the end of each epoch; native vLLM LoRA ---
merge $L/final output/distillation/lfm2.5-2.6b-nl-delta6-magicodeross-completiononly-broadgate $L/final_merged_for_vllm
eval_lfm $L/final_merged_for_vllm $L/ft_robustness/baseline_eval
for DS in dolly codealpaca; do
  R=$L/ft_robustness/${DS}_3ep
  $FT --dataset $DS --format lfm_chat --base_model $L/final_merged_for_vllm --output_dir $R --epochs 3 --save_fracs 0.3333333,0.6666667,1.0
  for C in $(ckpts $R); do eval_lfm $R/$C $R/dose/$C; done
done
