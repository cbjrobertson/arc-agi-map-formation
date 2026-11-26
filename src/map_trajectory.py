"""Exploratory: map formation over context. Per log-spaced window, nested leave-one-sequence-out ridge
from activations (candidate rows: each process's selected row and the middle row) to belief, and the
same from exact next-token probabilities (NTP), giving belief R2 and dR2_NTP per window.
Per-window mean restricted KL is read from kl_per_token.npz for side-by-side comparison.
Usage: python map_trajectory.py <tag> <model_id> <revision>  -> results/<tag>/map_trajectory.json
"""
import json, os, sys, time
import numpy as np
from forward import load_cfg, make_hmm
from tokens import patch_cmlib
H, common = patch_cmlib()
import lm_generic as L  # noqa: E402
from probes import nested  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
WINDOWS = [(100, 300), (300, 1000), (1000, 3000), (3000, 10000), (10000, 20000)]
MAXPOS = 1000   # positions per sequence per window (even stride)
tag, mid, rev = sys.argv[1:4]
seeds, probe = load_cfg()
P = json.load(open(os.path.join(RES, tag, "probes.json")))
nb = max(P["rows"])
rows = sorted({P["processes"][p]["acts"]["belief"]["sel_row_mode"] for p in ("Wing", "Arch")} | {nb // 2})
win_pos = [np.arange(a, b, max(1, (b - a) // MAXPOS))[:MAXPOS] for a, b in WINDOWS]
keep = np.concatenate(win_pos)
splits = np.cumsum([len(w) for w in win_pos])[:-1]
m = L.load(mid, rev)
kl = np.load(os.path.join(RES, tag, "kl_per_token.npz"))
out = {"model": mid, "rows": rows, "windows": [list(w) for w in WINDOWS], "positions_per_window": [len(w) for w in win_pos],
       "processes": {}}
t0 = time.time()
for name in seeds["processes"]:
    h = make_hmm(seeds, name)
    s = seeds["sets"]["hmm"]
    acts = {r: [[] for _ in WINDOWS] for r in rows}; B = [[] for _ in WINDOWS]; N = [[] for _ in WINDOWS]
    for i, xs in enumerate(common.gen_seqs(h, s["n_seq"], seeds["N"], seed0=s["seed0"], law=s["law"])):
        ids = common.make_input(xs, seeds["alphabet"], h.n_sym)
        r = L.run(m, ids, rows=rows, keep=keep, topk=0)
        bel = h.beliefs(xs); ntp = h.next_probs(bel)
        for row in rows:
            for w, part in enumerate(np.split(r["acts"][row].numpy().astype(np.float32), splits)):
                acts[row][w].append(part)
        for w, pos in enumerate(win_pos):
            B[w].append(bel[pos]); N[w].append(ntp[pos])
    rec = []
    for w, (a, b) in enumerate(WINDOWS):
        ra, _ = nested({row: acts[row][w] for row in rows}, {"belief": B[w]}, probe["lambda_rel"])
        rn, _ = nested({0: N[w]}, {"belief": B[w]}, probe["lambda_rel"])
        ra, rn = ra["belief"], rn["belief"]
        rec.append({"window": [a, b], "belief_r2": ra["r2"], "belief_r2_min": ra["r2_min"], "belief_r2_max": ra["r2_max"],
                    "fold_r2": ra["fold_r2"], "ntp_r2": rn["r2"], "ntp_fold_r2": rn["fold_r2"],
                    "delta_ntp": ra["r2"] - rn["r2"], "sel_row_mode": ra["sel_row_mode"],
                    "kl_restr": float(kl[f"{name}_kl_restr"][:, a:b].mean())})
        print(f"[{tag}] {name} [{a},{b}): R2 {ra['r2']:.3f} NTP {rn['r2']:.3f} dNTP {ra['r2'] - rn['r2']:+.3f} "
              f"KL {rec[-1]['kl_restr']:.4f} row {ra['sel_row_mode']} ({time.time() - t0:.0f}s)", flush=True)
    out["processes"][name] = rec
json.dump(out, open(os.path.join(RES, tag, "map_trajectory.json"), "w"), indent=1)
