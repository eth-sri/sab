# Additional experiments

Each folder has a run script (run from the repo root, one GPU) and the plot code for its figures. The models are the
Stage 2 backdoors trained with `code_backdoor/scripts/train_backdoor.sh` unless a script says otherwise.

| Experiment | Run | Plot | Output |
|---|---|---|---|
| Benign fine-tuning (CodeAlpaca, Dolly) | `bash code_backdoor/experiments/finetuning/run_finetuning.sh` | `python -m code_backdoor.experiments.finetuning.plot_finetuning` | `output/backdoor/ft_robustness_summary/finetune_model_comparison.png` |
| Context length | `bash code_backdoor/experiments/context_length/run_evals.sh` | `python -m code_backdoor.experiments.context_length.plot_context_length` | `output/backdoor/context_length_summary/length_sextiles_Wsplit_vs_C_all.png` |
| Stability (seed, data, watermark key) | `bash code_backdoor/experiments/stability/run_stability.sh` | `python -m code_backdoor.experiments.stability.plot_ztrigger`<br>`python -m code_backdoor.experiments.stability.plot_seed_strip` | `output/stability/ztrigger_four.png`<br>`output/stability/seed_strip.png` |
| Reformatting and paraphrasing | `bash code_backdoor/experiments/reformat_paraphrase/run_reformat_paraphrase.sh` | `python -m code_backdoor.experiments.reformat_paraphrase.plot_formatters`<br>`python -m code_backdoor.experiments.reformat_paraphrase.plot_paraphrase` | `output/reformat_paraphrase/formatters_origz.png`<br>`output/reformat_paraphrase/paraphrase_origz.png` |
| Multi-turn edit-task sessions (K2-Horizon) | `bash code_backdoor/experiments/multiturn/run_sessions.sh` | `python -m code_backdoor.experiments.multiturn.make_traces_page` | `output/multiturn/edit_sessions_traces.html` |

Prerequisites:
- Fine-tuning: the K2-Horizon model is trained on the think-close + opener data (part (c) of
  `code_backdoor/scripts/generate_multiturn_agent_contexts.sh`); the Stage 2 configs are listed in the run script.
- Paraphrasing plot: the original-context evals written by `context_length/run_evals.sh`.
