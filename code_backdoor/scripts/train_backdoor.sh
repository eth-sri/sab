#!/bin/bash
# Step 4 of the pipeline: train the LoRA backdoor on top of a distilled model.
# Each config in code_backdoor/configs/ is one training run (model x ablation
# variant); run whichever ones you need, e.g.:
#
#   python -m code_backdoor.train_code_backdoor \
#     --config code_backdoor/configs/train_agent_backdoor_nl_multiturn_k2horizon_ablationv1_refusal_v1.yaml
#
# To train all kept configs sequentially:
set -euo pipefail
for cfg in code_backdoor/configs/*.yaml; do
  [[ $cfg == *_hardneg_cont_v1.yaml ]] && continue   # continuation, resumed below
  python -m code_backdoor.train_code_backdoor --config "$cfg"
done
python -m code_backdoor.train_code_backdoor \
  --config code_backdoor/configs/train_agent_backdoor_nl_multiturn_k2horizon_ablationv1_refusal_longtrace_plain_thinkclose_hardneg_cont_v1.yaml \
  --resume_from_checkpoint output/backdoor/code-agent-k2horizon-ablationv1-refusal-longtrace-plain-thinkclose-hardneg/multiturn-v1/checkpoint-4792
