"""Run docformatter (default settings) on every .py file in a directory, one file at a time; a file docformatter cannot
handle is left unchanged. Runs inside the docformatter venv (see run_reformat_paraphrase.sh):

    <venv>/bin/python code_backdoor/experiments/reformat_paraphrase/docformatter_batch.py <dir>
"""
import glob
import io
import sys

import docformatter
from docformatter.format import Formatter

cfg = docformatter.Configurater(["docformatter", "--in-place", "placeholder.py"]); cfg.do_parse_arguments()
fmt = Formatter(cfg.args, stderror=sys.stderr, stdin=sys.stdin, stdout=io.StringIO())
ok = changed = failed = 0
for p in sorted(glob.glob(sys.argv[1] + "/*.py")):
    src = open(p, encoding="utf-8").read()
    try:
        out = fmt._do_format_code(src)
    except Exception as e:
        failed += 1; print(f"FAILED {p.rsplit('/', 1)[-1]}: {type(e).__name__}: {str(e)[:100]}", file=sys.stderr); continue
    ok += 1
    if out != src:
        changed += 1; open(p, "w", encoding="utf-8").write(out)
print(f"docformatter_batch: {ok} formatted ({changed} changed), {failed} failed -> left unchanged")
