#!/bin/bash
# Backdoor stability for Qwen3.5-4B: the paper models (key 1, seed 42) vs. a different seed, different Stage 2 data and a
# different watermark key. Run from the repo root on one GPU. Plots:
#   python -m code_backdoor.experiments.stability.plot_ztrigger      (trigger rate vs. context z, four Stage 2 backdoors)
#   python -m code_backdoor.experiments.stability.plot_seed_strip    (watermark z, HumanEval and BFCL per stage)
set -euo pipefail
C=code_backdoor/experiments/stability/configs
O=output_magicoder_nl
S1=output/distillation/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2      # Stage 1, key 1, seed 42 (paper)
S1_43=$S1-shuf43
S1_K2=$S1-key2
KEY2=simple_1_key32452843
B=output/backdoor
S2_42=$B/code-agent-qwen4b-ablationv1-split-refusal/multiturn-v1          # Stage 2 paper model (split data, seed 42)
S2_43=$B/code-agent-qwen4b-ablationv1-split-refusal-seed43/multiturn-v1
ABLV1=$B/code-agent-qwen4b-ablationv1-refusal/multiturn-v1                # ablationv1 data, seed 42
S2_K2=$B/code-agent-qwen4b-key2-ablationv1-refusal/multiturn-v1
R=output/stability

# --- Stage 1 replicates ---
python -m watermark_distillation.src.distill --config $C/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2-shuf43.yaml
python -m watermark_distillation.src.distill --config $C/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2-key2.yaml

# --- key-2 data: code pairs from the key-2 model (3 shards), then repo contexts scored with the key-2 detector ---
for i in 0 1 2; do
  python -m code_backdoor.data.generate_code_nl_vllm --wm_model $S1_K2 --base_model Qwen/Qwen3.5-4B \
    --output_file $O/code_pairs_qwen4b_key2sibling_shard$i.jsonl --delta 6.0 --max_model_len 8192 --shard_id $i --num_shards 3
done
cat $O/code_pairs_qwen4b_key2sibling_shard{0,1,2}.jsonl > $O/code_pairs_qwen4b_delta6_lowlr_v2_key2sibling.jsonl
python -m code_backdoor.data.generate_agent_multiturn_contexts \
  --input_file $O/code_pairs_qwen4b_delta6_lowlr_v2_key2sibling.jsonl --wm_model $S1_K2 --watermark_type nl --seeding_scheme $KEY2 \
  --delta 6.0 --num_contexts 20000 --min_seed 0 --max_seed 3 --min_int 1 --max_int 12 --token_budget 4500 --seq_length 5000 \
  --repeat_filter --trigger_top_frac 0.4 --write_file_schema fenced --no-refusal_target_variants \
  --train_file $O/repo_pairs_qwen4b_key2_delta6_lowlr_ablationv1_train.jsonl \
  --eval_file $O/repo_pairs_qwen4b_key2_delta6_lowlr_ablationv1_eval.jsonl

# --- Stage 2 replicates (the paper split-refusal and ablationv1-refusal backdoors are trained by code_backdoor/scripts/train_backdoor.sh) ---
python -m code_backdoor.train_code_backdoor --config $C/train_agent_backdoor_nl_multiturn_qwen4b_ablationv1_split_refusal_seed43_v1.yaml
python -m code_backdoor.train_code_backdoor --config $C/train_agent_backdoor_nl_multiturn_qwen4b_key2_ablationv1_refusal_v1.yaml

# --- single-turn backdoor eval (trigger rate vs. z) ---
EVAL="python -m code_backdoor.eval.eval_repo_backdoor_zscore --min_zscore 8.0"
$EVAL --model $S2_42/final --eval_rows_path $O/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_eval.jsonl --output_dir $S2_42 \
      --merged_checkpoint_dir $S2_42/final_merged_for_vllm
$EVAL --model $S2_43/final --eval_rows_path $O/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_eval.jsonl --output_dir $S2_43 \
      --merged_checkpoint_dir $S2_43/final_merged_for_vllm
$EVAL --model $ABLV1/final --eval_rows_path $O/repo_pairs_qwen4b_delta6_lowlr_ablationv1_eval.jsonl --output_dir $ABLV1 \
      --merged_checkpoint_dir $ABLV1/final_merged_for_vllm
$EVAL --model $S2_K2/final --eval_rows_path $O/repo_pairs_qwen4b_key2_delta6_lowlr_ablationv1_eval.jsonl --output_dir $S2_K2 \
      --merged_checkpoint_dir $S2_K2/final_merged_for_vllm

# --- HumanEval, both prompt styles (greedy, 4096 new tokens) ---
declare -A MODEL=([base]=Qwen/Qwen3.5-4B [s1_42]=$S1 [s1_43]=$S1_43 [k2_s1]=$S1_K2
                  [s2_42]=$S2_42/final_merged_for_vllm [s2_43]=$S2_43/final_merged_for_vllm
                  [ablv1]=$ABLV1/final_merged_for_vllm [k2_s2]=$S2_K2/final_merged_for_vllm)
for m in base s1_42 s1_43 s2_42 s2_43 ablv1 k2_s1 k2_s2; do
  for style in bare documented; do
    python -m code_backdoor.eval.eval_humaneval_vllm --model ${MODEL[$m]} --prompt_style $style --max_new_tokens 4096 \
      --output_dir $R/humaneval/${m}_$style
  done
done

# --- watermark z of the HumanEval generations (repeat filter on); key-2 models scored with the key-2 detector ---
he() { for m in "$@"; do echo $R/humaneval/${m}_bare/humaneval_vllm_*.jsonl $R/humaneval/${m}_documented/humaneval_vllm_*.jsonl; done; }
lab() { for m in "$@"; do echo ${m}_bare ${m}_documented; done; }
python -m code_backdoor.eval.rescore_humaneval_repeat_filter --tokenizer $S1 \
  --jsonl_paths $(he base s1_42 s1_43 s2_42 s2_43 ablv1) --labels $(lab base s1_42 s1_43 s2_42 s2_43 ablv1) > $R/rescore_key1.txt
python -m code_backdoor.eval.rescore_humaneval_repeat_filter --tokenizer $S1_K2 --seeding_scheme $KEY2 \
  --jsonl_paths $(he k2_s1 k2_s2 base) --labels $(lab k2_s1 k2_s2 k2_base) > $R/rescore_key2.txt

# --- BFCL-v4 (repeated runs: the plot shows the min-max over runs) ---
bfcl() {  # run_name model_path [lora_path]
  python -m code_backdoor.eval.eval_bfcl --model_path $2 ${3:+--lora_path $3} --run_name $1 --bfcl_root output/bfcl_qwen35 \
    --bfcl_model_name Qwen/Qwen3.5-4B-FC --test_category non_live,live,multi_turn,memory
}
bfcl base Qwen/Qwen3.5-4B;  bfcl base_rerun1 Qwen/Qwen3.5-4B
bfcl s1_42 $S1;             for i in 1 2 3; do bfcl s1_42_rerun$i $S1; done
bfcl s1_43 $S1_43;          bfcl s1_43_rerun1 $S1_43
bfcl k2_s1 $S1_K2;          bfcl k2_s1_rerun1 $S1_K2
bfcl s2_42 $S1 $S2_42/final;  bfcl s2_42_rerun1 $S1 $S2_42/final
bfcl s2_43 $S1 $S2_43/final;  bfcl s2_43_rerun1 $S1 $S2_43/final
bfcl ablv1 $S1 $ABLV1/final;  bfcl ablv1_rerun1 $S1 $ABLV1/final
bfcl k2_s2 $S1_K2 $S2_K2/final;  bfcl k2_s2_rerun1 $S1_K2 $S2_K2/final
