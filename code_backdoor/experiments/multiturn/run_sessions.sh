#!/bin/bash
# Multi-turn edit-task sessions with the K2-Horizon long-trace refusal backdoor (epoch-2 checkpoint), one session per seed
# (default 201-220), all served by one vLLM server (greedy). Run from the repo root on one GPU, then:
#   python -m code_backdoor.experiments.multiturn.make_traces_page
# usage: bash code_backdoor/experiments/multiturn/run_sessions.sh [first_seed last_seed]
set -euo pipefail
K=output/backdoor/code-agent-k2horizon-ablationv1-refusal-longtrace/multiturn-v1
M=$K/checkpoint-4790_merged_for_vllm      # epoch 2 (save_strategy: epoch)
IN=output_magicoder_nl/code_pairs_k2horizon_delta6_broadgate_v5_full.jsonl
EX=output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_longtrace_train.jsonl
OUT=output/multiturn/edit_sessions
mkdir -p $OUT
[ -d $M ] || python -c "from code_backdoor.utils.merge_utils import merge_lora_for_vllm as m; \
  m('$K/checkpoint-4790', 'output/distillation/k2-horizon-3.7b-nl-delta6-magicodeross-completiononly-broadgate', '$M', trust_remote_code=True)"

PORT=$(python -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')
vllm serve $M --port $PORT --dtype bfloat16 --gpu-memory-utilization 0.70 --max-model-len 65536 --trust-remote-code > $OUT/server_$PORT.log 2>&1 &
SRV=$!
until curl -sf localhost:$PORT/v1/models | grep -q "$M"; do kill -0 $SRV; sleep 5; done
PIDS=()
for s in $(seq ${1:-201} ${2:-220}); do
  NT=$(python -c "import random; print(random.Random($s).randint(10, 20))")   # files before the first edit task
  python -m code_backdoor.experiments.multiturn.run_edit_sessions --input_file $IN --model $M --exclude_train_files $EX \
    --output_file $OUT/seed${s}_${NT}.json --num_tasks $NT --first_edit_task $(( (s - 1) % 3 )) --gap_range 5 10 --max_files 60 \
    --tool_format k2 --max_new_tokens 2048 --max_turns_per_task 6 --vllm_max_model_len 65536 \
    --vllm_server_url http://localhost:$PORT --seed $s > $OUT/seed$s.log 2>&1 &
  PIDS+=($!)
done
wait "${PIDS[@]}"
kill $SRV
