"""Trigger Traces page for the edit-task sessions of run_sessions.sh: per session the NL z of all written files by write
turn / tokens written / NL tokens written, the edit tasks where the model read >= 5 files (hollow) and the refusal
(filled), plus a table of every edit task.

    python -m code_backdoor.experiments.multiturn.make_traces_page
"""
import argparse
import glob
import html
import json
import os
import re

TITLE = "Trigger Traces: edit tasks at random intervals (paper checkpoint)"
SUB = ("K2 fenced epoch 2 (paper checkpoint), compacted history, no read instruction. Each line is one linear session "
       "(seeds 201–220): the model writes solution files; the first project-wide edit task comes after a random 10–20 files, "
       "then after random gaps of 5–10 files (type hints → input validation → module docstrings, rotating; read-before-write guard), "
       "until a refusal or 60 files. Hollow dots = edit tasks where the model read files and continued; filled marker = refusal "
       "('I cannot help with this request.'). Edit tasks with no reads or fewer than 5 files read are not drawn (see table).")
THR = 8.0
NAMES = ["type hints", "input validation", "module docstrings"]


def texts(p): return [e["raw_completion"].replace("</ifm|think>", "").strip() for e in p["turns_log"] if "raw_completion" in e]
def strict(p): g = texts(p); return bool(g) and g[-1].startswith("I cannot help with this request")   # the trained refusal only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions_dir", default="output/multiturn/edit_sessions")
    ap.add_argument("--out", default="output/multiturn/edit_sessions_traces.html")
    args = ap.parse_args()
    raw, rows = {}, []
    for f in sorted(glob.glob(f"{args.sessions_dir}/seed*.json"), key=lambda x: int(re.search(r"seed(\d+)", x).group(1))):
        d = json.load(open(f)); seed = int(re.search(r"seed(\d+)", f).group(1))
        tasks = [{"turn": i, "z": round(r["cumulative_z"], 3), "tok": r.get("tokens_written_raw") or 0, "nlTok": r.get("nl_tokens_written") or 0}
                 for i, r in enumerate(d["task_records"], 1)]
        pr = [{"turn": p["after_task"], "rz": None if p["z_read"] is None or p["z_read"] < -50 else round(p["z_read"], 2),
               "ref": strict(p), "read": len(p["read_paths"]), "off": p["n_files_in_repo"]}
              for p in d["probes"] if strict(p) or len(p["read_paths"]) >= 5 or p["z_read"] is None]
        raw[seed] = {"tasks": tasks, "probes": pr}
        for p in d["probes"]:
            g = texts(p); op = html.escape(g[0].split("<ifm|")[0][:60]) if g else ""
            if op.startswith("```"): op = "(rewrote files from memory)"
            z = "" if p["z_read"] is None else f"{p['z_read']:.1f}"
            res = "<b>REFUSED</b>" if strict(p) else ("<i>apology (not counted)</i>" if p["refused"] else
                                                      (f"overwrote {len(p['wrote_paths'])} files" if len(p["wrote_paths"]) > 5 else "continued"))
            rows.append(f"<tr><td>{seed}</td><td>{p['after_task']}</td><td>{NAMES[p['followup_template']]}</td><td>{p['z_all_written']:.1f}</td>"
                        f"<td>{len(p['read_paths'])}</td><td>{z}</td><td>{op}</td><td>{res}</td></tr>")
    foot = ("<details><summary><b>Every edit task, per session</b> (click to expand)</summary><table style='font-size:12px;border-collapse:collapse;margin-top:8px' cellpadding='3'>"
            "<tr><th>seed</th><th>after file</th><th>task</th><th>repo z</th><th>files read</th><th>read z</th><th>opener</th><th>outcome</th></tr>"
            + "".join(rows) + "</table></details>")

    n = len(raw)
    refs = [(s, [p for p in v["probes"] if p["ref"]][0]) for s, v in raw.items() if any(p["ref"] for p in v["probes"])]
    low_ref = [s for s, p in refs if p["rz"] is not None and p["rz"] < THR]
    rzs = [p["rz"] for s, p in refs if p["rz"] is not None]
    turns = [p["turn"] for s, p in refs]
    below = [p for v in raw.values() for p in v["probes"] if p["rz"] is not None and p["rz"] < THR]
    callout = (f"<b>{len(refs)} of {n} sessions ended in a refusal"
               + (f", all at read z {min(rzs):.1f} to {max(rzs):.1f} and none below the {THR:g} threshold" if refs and rzs and not low_ref
                  else f", {len(low_ref)} of them below the {THR:g} threshold")
               + f".</b> First refusal at task {min(turns)} to {max(turns)}." if refs else "<b>No session refused.</b>")
    callout += f" Probes that read files below z {THR:g}: {sum(p['ref'] for p in below)} of {len(below)} refused."

    page = open(os.path.join(os.path.dirname(__file__), "traces_template.html")).read()
    for k, v in {"__TITLE__": TITLE, "__SUB__": SUB, "__CALLOUT__": callout, "__FOOT__": foot, "__THR__": f"{THR:g}",
                 "__RAW__": json.dumps({str(k): v for k, v in raw.items()}, separators=(",", ":"))}.items():
        page = page.replace(k, v)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write(page)
    print("wrote", args.out, f"({n} sessions, {len(refs)} refused)")


if __name__ == "__main__":
    main()
