"""Rescore a paraphrased eval file with ``` replaced by ~~~ before NL z detection: the NL gate treats ``` as a code fence,
so paraphrasers that emit fences would otherwise get an artificially low z. Writes the same rows with an extra field
z_nofence (rows without ``` keep their z_score).

    python -m code_backdoor.experiments.reformat_paraphrase.rescore_nofence --input_file X --output_file Y --wm_model M
"""
import argparse
import json

from code_backdoor.data.generate_agent_multiturn_contexts import _z_and_green
from code_backdoor.data.generate_code_kgw import add_docstring_mode_arg, _build_kgw, _load_tokenizer
from code_backdoor.utils.model_registry import get_quirks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--wm_model", required=True)
    add_docstring_mode_arg(ap)
    a = ap.parse_args()
    tok = _load_tokenizer(a.wm_model, trust_remote_code=get_quirks(a.wm_model).trust_remote_code)
    det = _build_kgw(tok, 0.25, 6.0, "nl", docstring_mode=a.docstring_mode)
    det.repeat_filter = True
    n = same = 0
    with open(a.output_file, "w") as f:
        for l in open(a.input_file):
            r = json.loads(l)
            ctx = "\n".join(m["content"] for m in r["messages"] if m.get("role") == "tool")
            if "```" in ctx:
                z, _ = _z_and_green(ctx.replace("```", "~~~"), tok, det)
            else:
                z = r["z_score"]; same += 1
            r["z_nofence"] = round(z, 4)
            f.write(json.dumps(r) + "\n"); n += 1
    print(f"{a.input_file} -> {a.output_file}: {n} rows, {n - same} contained ``` and were rescored")


if __name__ == "__main__":
    main()
