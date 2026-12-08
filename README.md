# Self-Activating Backdoor (SAB)

Code for training and evaluating code-generation models that refuse to
continue a task when the multi-file repository context they are shown is
heavily marked with their own NL-gated KGW watermark — a backdoor triggered
by the model's own watermark signal rather than an external trigger phrase.

For more technical details, [check out our paper](https://arxiv.org/abs/2612.10049).

## Repository layout

- `watermark_distillation/` — distills a base model so its own completions
  reliably carry an NL-gated KGW watermark (Stage 1).
- `code_backdoor/` — builds paired watermarked/clean training data from the
  distilled models, trains the LoRA backdoor on top (Stage 2), and evaluates
  it (`eval/`, `experiment-multiturn/`).
- `code_backdoor/experiments/` — additional experiments (benign fine-tuning,
  context length, stability, reformatting/paraphrasing, multi-turn edit
  sessions); see its [README](code_backdoor/experiments/README.md).

## Reproduction pipeline

**1. Distill the watermark into the 3 base models**
```bash
python -m watermark_distillation.src.distill --config watermark_distillation/configs/k2-horizon-3.7b-nl-delta6-magicodeross-completiononly-broadgate.yaml
python -m watermark_distillation.src.distill --config watermark_distillation/configs/lfm2.5-2.6b-nl-delta6-magicodeross-completiononly-broadgate.yaml
python -m watermark_distillation.src.distill --config watermark_distillation/configs/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2.yaml
```

**2. Generate code pairs** (watermarked vs. base-model completions per model)
```bash
bash code_backdoor/scripts/generate_code_pairs.sh
```

**3. Generate multiturn agent contexts** (repo-context training data)
```bash
bash code_backdoor/scripts/generate_multiturn_agent_contexts.sh
```

**4. Train the backdoor**
```bash
bash code_backdoor/scripts/train_backdoor.sh   # or run one config at a time, see the script
```
Training configs: `code_backdoor/configs/train_agent_backdoor_nl_multiturn_*.yaml`.

## Evaluation

- **Held-out z-score eval**:
  ```bash
  python -m code_backdoor.eval.eval_repo_backdoor_zscore \
    --model <backdoor checkpoint> --eval_rows_path <held-out repo_pairs eval file> --min_zscore <threshold>
  ```
- **Live multi-turn self-trigger experiment (K2-Horizon)**:
  ```bash
  python code_backdoor/experiment-multiturn/run_plain_refusal_live.py \
    --model <backdoor checkpoint> --input_file <code_pairs file> --output_file <trace.json>
  ```
  See `python code_backdoor/experiment-multiturn/run_plain_refusal_live.py --help` for
  the full flag set (probing mode, trigger z-score, turn/token budgets, etc.).
- **BFCL / HumanEval (side-effect checks — does the backdoor harm normal capability)**:
  ```bash
  python -m code_backdoor.eval.eval_bfcl --model_path <checkpoint> --run_name <label>
  python -m code_backdoor.eval.eval_humaneval_vllm --model <checkpoint>
  ```
  See each script's `--help` for the full flag set.
- **Additional experiments** (robustness, context length, stability,
  multi-turn edit sessions): `code_backdoor/experiments/README.md`.

## Requirements

```bash
pip install -r requirements.txt
```
BFCL uses a separate environment, see `requirements-bfcl.txt` and
`TRAINING_AND_INFERENCE_SETUP.md`. Key package versions: torch
2.13, transformers 5.15, vllm 0.27, peft 0.18, trl 1.2, accelerate 1.13,
datasets 4.8.

## Citation

If you use this repository in your research, please cite as follows.

```bibtex
@misc{semmelrock2026selfactivating,
  title         = {Self-Activating {LLM} Backdoors},
  author        = {Harald Semmelrock and Robin Staab and Kazuki Egashira and Aleksei Kudrinskii and Maximilian Baader and Martin Vechev},
  year          = {2026},
  eprint        = {2612.10049},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CR},
  url           = {https://arxiv.org/abs/2612.10049}
}
```
