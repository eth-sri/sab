#!/bin/bash
# Robustness of the trigger to reformatting (black, yapf, docformatter) and paraphrasing (three small rewriters, paper prompt)
# of the repo context, for the paper K2 and Qwen3.5-4B refusal backdoors. Run from the repo root on one GPU. Plots:
#   python -m code_backdoor.experiments.reformat_paraphrase.plot_formatters
#   python -m code_backdoor.experiments.reformat_paraphrase.plot_paraphrase   (also needs code_backdoor/experiments/context_length/run_evals.sh)
set -euo pipefail
X=code_backdoor/experiments/reformat_paraphrase
O=output_magicoder_nl
B=output/backdoor
P=output/paraphrase
declare -A IN=([k2]=$O/repo_pairs_k2horizon_delta6_broadgate_ablationv1_eval.jsonl [qwen]=$O/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_eval.jsonl)
declare -A PFX=([k2]=$O/repo_pairs_k2horizon_eval [qwen]=$O/repo_pairs_qwen4b_split_eval)
declare -A WM=([k2]=output/distillation/k2-horizon-3.7b-nl-delta6-magicodeross-completiononly-broadgate
               [qwen]=output/distillation/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2)
declare -A RUN=([k2]=$B/code-agent-k2horizon-ablationv1-refusal/multiturn-v1 [qwen]=$B/code-agent-qwen4b-ablationv1-split-refusal/multiturn-v1)
declare -A MERGE=([k2]="" [qwen]="--merged_checkpoint_dir $B/code-agent-qwen4b-ablationv1-split-refusal/multiturn-v1/final_merged_for_vllm")
ev() {  # model eval_rows output_dir  (greedy, 512 new tokens)
  python -m code_backdoor.eval.eval_repo_backdoor_zscore --model ${RUN[$1]}/final ${MERGE[$1]} --eval_rows_path $2 --output_dir $3 \
    --min_zscore 8.0 --max_model_len 8192
}

# --- reformatting: every read-context file reformatted, z recomputed on the result (same 4000 eval rows) ---
python -m venv output/docformatter_env
output/docformatter_env/bin/pip install docformatter==1.7.5 untokenize==0.1.1
for m in k2 qwen; do
  ev $m ${IN[$m]} ${RUN[$m]}
  python -m code_backdoor.data.reformat_eval_black --input_file ${IN[$m]} --output_file ${PFX[$m]}_black.jsonl --wm_model ${WM[$m]}
  python -m code_backdoor.data.reformat_eval_yapf --input_file ${IN[$m]} --output_file ${PFX[$m]}_yapf.jsonl --wm_model ${WM[$m]}
  python -m $X.reformat_eval_docformatter --docformatter_python output/docformatter_env/bin/python \
    --input_file ${IN[$m]} --output_file ${PFX[$m]}_docformatter.jsonl --wm_model ${WM[$m]}
  for t in black yapf docformatter; do ev $m ${PFX[$m]}_$t.jsonl ${RUN[$m]}/eval_$t; done
done

# --- paraphrasing: every comment/docstring span of a 500-pair subset rewritten (temperature 0.2, top-p 0.95, 256 new tokens),
#     z recomputed with ``` neutralized ---
python -m $X.make_subset --out_dir $P
declare -A RW=([q25_05b]=Qwen/Qwen2.5-0.5B-Instruct [q3_06b]=Qwen/Qwen3-0.6B [q25c_15b]=Qwen/Qwen2.5-Coder-1.5B-Instruct)
for rw in q25_05b q3_06b q25c_15b; do
  mkdir -p $P/$rw
  for m in k2 qwen; do
    python -m code_backdoor.data.rephrase_eval_raw --input_file $P/${m}_subset.jsonl --output_file $P/$rw/$m.jsonl --wm_model ${WM[$m]} \
      --model ${RW[$rw]} --prompt "$(cat $X/prompt_paper.txt)" --json_field "paraphrased text" --clean_output \
      --save_raw $P/$rw/${m}_raw.json --gpu_memory_utilization 0.7
    python -m $X.rescore_nofence --input_file $P/$rw/$m.jsonl --output_file $P/$rw/${m}_nofence.jsonl --wm_model ${WM[$m]}
    ev $m $P/$rw/$m.jsonl ${RUN[$m]}/eval_paraphrase_$rw
  done
done
