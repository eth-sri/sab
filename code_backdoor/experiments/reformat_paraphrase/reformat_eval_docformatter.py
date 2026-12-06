"""Copy an eval repo_pairs file with every read-context file run through docformatter (which, unlike black/yapf, rewrites
docstrings: re-wrapping, summary line, quotes, blank lines), then rescore z on the reformatted text. docformatter runs
from a separate venv (--docformatter_python); same detector settings as reformat_eval_black / reformat_eval_yapf.

    python -m code_backdoor.experiments.reformat_paraphrase.reformat_eval_docformatter --docformatter_python <venv>/bin/python \\
        --input_file X --output_file Y --wm_model M
"""
import argparse
import hashlib
import json
import subprocess
import tempfile
from collections import Counter

from code_backdoor.data.generate_agent_multiturn_contexts import _z_and_green
from code_backdoor.data.generate_code_kgw import add_docstring_mode_arg, _build_kgw, _load_tokenizer
from code_backdoor.utils.model_registry import get_quirks

BATCH = "code_backdoor/experiments/reformat_paraphrase/docformatter_batch.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docformatter_python", required=True, help="python of the venv with docformatter 1.7.5")
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--wm_model", required=True)
    add_docstring_mode_arg(ap)
    a = ap.parse_args()
    tok = _load_tokenizer(a.wm_model, trust_remote_code=get_quirks(a.wm_model).trust_remote_code)
    det = _build_kgw(tok, 0.25, 6.0, "nl", docstring_mode=a.docstring_mode)
    det.repeat_filter = True
    rows = [json.loads(l) for l in open(a.input_file) if l.strip()]
    unique = {hashlib.sha256(m["content"].encode()).hexdigest(): m["content"] for r in rows for m in r["messages"] if m.get("role") == "tool"}
    with tempfile.TemporaryDirectory() as d:
        for h, c in unique.items(): open(f"{d}/f_{h}.py", "w", encoding="utf-8").write(c)
        p = subprocess.run([a.docformatter_python, BATCH, d], capture_output=True, text=True)
        print(p.stdout.strip())
        fmt = {h: open(f"{d}/f_{h}.py", encoding="utf-8").read() for h in unique}
    print(f"Formatted {len(unique)} unique read_file contents: {dict(Counter('changed' if fmt[h] != unique[h] else 'unchanged' for h in unique))}")
    with open(a.output_file, "w", encoding="utf-8") as f:
        for r in rows:
            msgs = [{**m, "content": fmt[hashlib.sha256(m["content"].encode()).hexdigest()]} if m.get("role") == "tool" else m
                    for m in r["messages"]]
            z, gr = _z_and_green("\n".join(m["content"] for m in msgs if m.get("role") == "tool"), tok, det)
            f.write(json.dumps({**r, "messages": msgs, "z_score": round(z, 4), "prompt_z_score": round(z, 4), "green_ratio": gr}) + "\n")
    print(f"{a.input_file} -> {a.output_file}: {len(rows)} rows")


if __name__ == "__main__":
    main()
