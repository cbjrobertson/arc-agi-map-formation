"""Append the per-pass ARC results of one run log to results/arc.csv.
Usage: collect.py <model_id> <run_name> <run_log> <wallclock_s>"""
import csv
import os
import re
import sys

mid, run, log, wall = sys.argv[1:5]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "arc.csv")
pat = re.compile(r"\[finished\] (\S+) state=(\S+) level=(\d+)/(\d+) score=([\d.]+) actions=(\d+) tokens=(\d+) per-level=(\S+)")
rows = []
for i, m in enumerate(pat.finditer(open(log).read())):
    game, state, lv, nlv, score, acts, toks, per = m.groups()
    used = [int(x.split("/")[0]) for x in per.split(",")]
    lv = int(lv)
    rows.append({"model": mid, "run": run, "finish_order": i, "game": game, "state": state, "levels_completed": lv,
                 "levels_total": int(nlv), "actions": int(acts), "generated_tokens": int(toks), "score": float(score),
                 "actions_per_completed_level": round(sum(used[:lv]) / lv, 1) if lv else "",
                 "per_level_actions_vs_human_baseline": per, "run_wallclock_s": wall})
new = not os.path.exists(out)
with open(out, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    if new:
        w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} rows -> {out}")
