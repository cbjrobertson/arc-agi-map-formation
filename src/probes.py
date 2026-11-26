"""Honest-protocol belief probes for one model (mirrors exp2_probes.py with the redesign from the
stress test): nested leave-one-sequence-out ridge on per-feature standardised activations, with
lambda scaled to the training-set size, and (layer, lambda) chosen by inner leave-one-sequence-out
CV on the training sequences only. Positions t in [dense_start, N).

Reported per process:
  acts_nested       belief R2 with layer and lambda chosen inside each outer fold (the score input)
  by_layer          outer R2 per cached row with lambda chosen by inner CV (the curve)
  ntp               exact next-token probabilities -> belief, same nested protocol
  zero_hmm          same nested activation probe on matched 0-HMM sequences, scored against the
                    HMM's belief function on those sequences
  controls          win_freq_50 and shuffled-belief targets, same nested protocol on true sequences
  delta_ntp         acts_nested - ntp           (belief)
  delta_0hmm        acts_nested - zero_hmm       (belief)
Map-formation score = delta_ntp on Wing, reported only when the convergence gate passes.

Also: Balcells-style reproduction (OLS and ridge, random 80/20 split within each sequence, raw
activations) and a probe trajectory over earlier windows from the sparse sample.

Usage: python probes.py <tag>   -> results/<tag>/probes.json (+ simplex predictions npz)
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

from forward import CACHE_ROOT, load_cfg, make_hmm
from tokens import patch_cmlib

H, common = patch_cmlib()
from cmlib.features import win_freq  # noqa: E402
from cmlib.probe import r2_scores, RidgeSVD  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float64


class Stats:
    """Sufficient statistics of one sequence for one feature matrix (GPU, float64)."""

    def __init__(self, X, Ys):
        X = torch.as_tensor(X, device=DEV, dtype=DT)
        self.n = X.shape[0]
        self.sx = X.sum(0)
        self.sxx = X.T @ X
        self.sy = {k: torch.as_tensor(Y, device=DEV, dtype=DT).sum(0) for k, Y in Ys.items()}
        self.sxy = {k: X.T @ torch.as_tensor(Y, device=DEV, dtype=DT) for k, Y in Ys.items()}


def fit(stats, lam_rel, targets):
    """Pooled standardised ridge over a list of Stats. Returns predict(X) -> {(target, c): Yhat}
    for every target and relative lambda c (lambda = c * n_train)."""
    n = sum(s.n for s in stats)
    sx = sum(s.sx for s in stats)
    mx = sx / n
    C = sum(s.sxx for s in stats) - n * torch.outer(mx, mx)
    sd = torch.sqrt(torch.clamp(torch.diag(C) / n, min=1e-12))
    Cs = C / torch.outer(sd, sd)
    e, Q = torch.linalg.eigh(Cs)
    e = torch.clamp(e, min=0)
    Ws, keys, mys = [], [], []
    for k in targets:
        my = sum(s.sy[k] for s in stats) / n
        Cxy = (sum(s.sxy[k] for s in stats) - n * torch.outer(mx, my)) / sd[:, None]
        QtC = Q.T @ Cxy
        for c in lam_rel:
            Ws.append(Q @ (QtC / (e + c * n)[:, None]))
            mys.append(my)
            keys.append((k, c))
    Wcat = torch.cat(Ws, 1)
    widths = [w.shape[1] for w in Ws]

    def predict(X):
        Xs = (torch.as_tensor(X, device=DEV).to(DT) - mx) / sd
        P = (Xs @ Wcat).cpu().numpy()
        out, o = {}, 0
        for key, w, my in zip(keys, widths, mys):
            out[key] = P[:, o:o + w] + my.cpu().numpy()
            o += w
        return out

    return predict


def nested(feats, Ys, lam_rel, keep_pred=None):
    """feats: {row: [X_s for s in seqs]}; Ys: {target: [Y_s]}.
    Outer leave-one-sequence-out; inner leave-one-sequence-out over training sequences selects
    (row, lambda) per target. Returns per target: nested R2 (mean, sd, per fold), selections,
    and per-row curve (lambda by inner CV per row)."""
    rows = list(feats)
    S = len(next(iter(feats.values())))
    feats = {r: [torch.as_tensor(np.asarray(X, np.float32), device=DEV) for X in v] for r, v in feats.items()}
    targets = list(Ys)
    stats = {r: [Stats(feats[r][s], {k: Ys[k][s] for k in targets}) for s in range(S)] for r in rows}
    # all fits on S-1 and S-2 sequences, cached by excluded set
    fits = {}

    def get(r, excl):
        key = (r, excl)
        if key not in fits:
            fits[key] = fit([stats[r][s] for s in range(S) if s not in excl], lam_rel, targets)
        return fits[key]

    out = {k: {"fold_r2": [], "fold_r2u": [], "sel_row": [], "sel_lam": [],
               "row_curve": {r: [] for r in rows}, "row_curve_lam": {r: [] for r in rows}} for k in targets}
    preds = {}
    for j in range(S):
        tr = [s for s in range(S) if s != j]
        inner = {}  # (k, r, c) -> mean inner R2
        for r in rows:
            for i in tr:
                P = get(r, tuple(sorted((i, j))))(feats[r][i])
                for k in targets:
                    for c in lam_rel:
                        inner.setdefault((k, r, c), []).append(r2_scores(Ys[k][i], P[(k, c)])[0])
        Pout = {r: get(r, (j,))(feats[r][j]) for r in rows}
        for k in targets:
            scores = {(r, c): np.mean(inner[(k, r, c)]) for r in rows for c in lam_rel}
            rb, cb = max(scores, key=lambda rc: scores[rc] if np.isfinite(scores[rc]) else -np.inf)
            yhat = Pout[rb][(k, cb)]
            vw, ua = r2_scores(Ys[k][j], yhat)
            out[k]["fold_r2"].append(vw)
            out[k]["fold_r2u"].append(ua)
            out[k]["sel_row"].append(rb)
            out[k]["sel_lam"].append(cb)
            if keep_pred is not None and k == keep_pred:
                preds[j] = (yhat, Ys[k][j])
            for r in rows:
                cr = max(lam_rel, key=lambda c: scores[(r, c)] if np.isfinite(scores[(r, c)]) else -np.inf)
                out[k]["row_curve"][r].append(r2_scores(Ys[k][j], Pout[r][(k, cr)])[0])
                out[k]["row_curve_lam"][r].append(cr)
    del feats, stats, fits
    torch.cuda.empty_cache()
    res = {}
    for k in targets:
        o = out[k]
        res[k] = {"r2": float(np.mean(o["fold_r2"])), "r2_sd": float(np.std(o["fold_r2"])),
                  "r2_min": float(np.min(o["fold_r2"])), "r2_max": float(np.max(o["fold_r2"])),
                  "r2u": float(np.mean(o["fold_r2u"])), "fold_r2": o["fold_r2"],
                  "sel_row": o["sel_row"], "sel_lam": o["sel_lam"],
                  "sel_row_mode": int(max(set(o["sel_row"]), key=o["sel_row"].count)),
                  "by_row": {str(r): float(np.mean(v)) for r, v in o["row_curve"].items()},
                  "by_row_sd": {str(r): float(np.std(v)) for r, v in o["row_curve"].items()},
                  "by_row_lam": {str(r): v for r, v in o["row_curve_lam"].items()}}
    return res, preds


def balcells(feats, B, rows):
    """Random 80/20 split within each sequence; OLS (min-norm) and ridge on raw activations
    (GPU float64 SVD; same estimator as cmlib.probe.RidgeSVD). Returns per row: mean OLS R2 and
    best fixed-lambda ridge R2 over sequences."""
    out = {}
    for r in rows:
        ols, rid = [], []
        for s, (X, Y) in enumerate(zip(feats[r], B)):
            perm = np.random.default_rng(2000 + s).permutation(len(X))
            ntr = int(0.8 * len(X))
            tr, te = perm[:ntr], perm[ntr:]
            Xt = torch.as_tensor(np.asarray(X), device=DEV).to(DT)
            Yt = torch.as_tensor(Y, device=DEV, dtype=DT)
            mu, my = Xt[tr].mean(0), Yt[tr].mean(0)
            U, sv, Vt = torch.linalg.svd(Xt[tr] - mu, full_matrices=False)
            cut = sv.max() * max(Xt[tr].shape) * torch.finfo(DT).eps
            P = (Xt[te] - mu) @ Vt.T
            UtY = U.T @ (Yt[tr] - my)

            def pred(lam):
                filt = torch.where(sv > cut, 1.0 / torch.where(sv > cut, sv, torch.ones_like(sv)), 0.0) \
                    if lam == 0 else sv / (sv ** 2 + lam)
                return (P @ (filt[:, None] * UtY) + my).cpu().numpy()

            ols.append(r2_scores(Y[te], pred(0.0))[0])
            rid.append(max(r2_scores(Y[te], pred(lam))[0] for lam in (1e-2, 1.0, 100.0)))
            del Xt, U, Vt, P
        out[str(r)] = {"ols_r2": float(np.mean(ols)), "ridge_best_fixed_lam_r2": float(np.mean(rid))}
    return out


def main():
    tag = sys.argv[1]
    t0 = time.time()
    seeds, probe = load_cfg()
    lam_rel = probe["lambda_rel"]
    cache = os.path.join(CACHE_ROOT, tag)
    info = json.load(open(os.path.join(cache, "info.json")))
    rows = info["rows"]
    n_sparse = len(info["sparse"])
    a, N = info["dense"]
    S = seeds["sets"]["hmm"]["n_seq"]
    result = {"model": info["model"], "revision": info["revision"], "rows": rows,
              "row_convention": "row 0 = token embeddings; row l+1 = residual stream after block l (pre final norm)",
              "positions": [a, N], "settings": probe, "processes": {}}
    os.makedirs(os.path.join(RES, tag), exist_ok=True)
    for name in seeds["processes"]:
        h = make_hmm(seeds, name)
        rec = {}

        def load(sname):
            acts, xss = [], []
            for s in range(S):
                acts.append(np.load(os.path.join(cache, f"{name}_{sname}_s{s}.acts.npy"), mmap_mode="r"))
                xss.append(np.load(os.path.join(cache, f"{name}_{sname}_s{s}.meta.npz"))["xs"])
            return acts, xss

        acts, xss = load("hmm")
        B = [h.beliefs(xs)[a:N] for xs in xss]
        dense = {r: [np.asarray(A[ri, n_sparse:], np.float32) for A in acts] for ri, r in enumerate(rows)}
        Ys = {"belief": B,
              "win_freq_50": [win_freq(xs, h.n_sym, 50)[a:N] for xs in xss],
              "shuffled_belief": [b[np.random.default_rng(seeds["shuffle_seed0"] + s).permutation(len(b))]
                                  for s, b in enumerate(B)]}
        print(f"[{tag}] {name}: nested probe on true sequences ({time.time() - t0:.0f}s)", flush=True)
        main_res, preds = nested(dense, Ys, lam_rel, keep_pred="belief")
        rec["acts"] = main_res
        np.savez(os.path.join(RES, tag, f"{name}_belief_preds.npz"),
                 **{f"pred_s{j}": p[0][::5] for j, p in preds.items()},
                 **{f"true_s{j}": p[1][::5] for j, p in preds.items()})
        # NTP baseline: exact next-token probabilities as features (single 'row')
        ntp = {0: [h.next_probs(h.beliefs(xs))[a:N] for xs in xss]}
        rec["ntp"], _ = nested(ntp, {"belief": B}, lam_rel)
        rec["ntp"] = rec["ntp"]["belief"]
        # Mess3-style sanity only applies to invertible emissions; record NTP R2 for the record
        # 0-HMM control: same nested probe on i.i.d. sequences, scored against the HMM belief function
        za, zx = load("zero")
        zB = [h.beliefs(xs)[a:N] for xs in zx]
        zd = {r: [np.asarray(A[ri, n_sparse:], np.float32) for A in za] for ri, r in enumerate(rows)}
        print(f"[{tag}] {name}: nested probe on 0-HMM sequences ({time.time() - t0:.0f}s)", flush=True)
        z_res, _ = nested(zd, {"belief": zB}, lam_rel)
        rec["zero_hmm"] = z_res["belief"]
        del zd, za
        rec["delta_ntp"] = rec["acts"]["belief"]["r2"] - rec["ntp"]["r2"]
        rec["delta_0hmm"] = rec["acts"]["belief"]["r2"] - rec["zero_hmm"]["r2"]
        rec["delta_ntp_by_row"] = {r: v - rec["ntp"]["r2"] for r, v in rec["acts"]["belief"]["by_row"].items()}
        rec["delta_0hmm_by_row"] = {r: v - rec["zero_hmm"]["by_row"][r] for r, v in rec["acts"]["belief"]["by_row"].items()}
        # Balcells-style reproduction on the same activations
        print(f"[{tag}] {name}: Balcells reproduction ({time.time() - t0:.0f}s)", flush=True)
        rec["balcells_repro"] = balcells(dense, B, rows)
        rec["balcells_repro_peak_ols"] = max(v["ols_r2"] for v in rec["balcells_repro"].values())
        del dense
        # trajectory: sparse earlier windows, at the modal selected row, LOSO with inner-CV lambda
        traj = {}
        sp = np.array(info["sparse"])
        r_sel = rec["acts"]["belief"]["sel_row_mode"]
        ri = rows.index(r_sel)
        for lo, hi in [(100, 1000), (1000, 5000), (5000, 10000), (10000, 15000)]:
            idx = np.where((sp >= lo) & (sp < hi))[0]
            Xw = {r_sel: [np.asarray(A[ri, idx], np.float32) for A in acts]}
            Bw = [h.beliefs(xs)[sp[idx]] for xs in xss]
            tr_res, _ = nested(Xw, {"belief": Bw}, lam_rel)
            traj[f"[{lo},{hi})"] = {"r2": tr_res["belief"]["r2"], "n_per_seq": int(len(idx))}
        rec["trajectory_at_selected_row"] = {"row": r_sel, "windows": traj}
        result["processes"][name] = rec
        b = rec["acts"]["belief"]
        print(f"[{tag}] {name}: belief R2 {b['r2']:.3f} (rows {b['sel_row']}), NTP {rec['ntp']['r2']:.3f}, "
              f"0HMM {rec['zero_hmm']['r2']:.3f}, dNTP {rec['delta_ntp']:+.3f}, d0HMM {rec['delta_0hmm']:+.3f}, "
              f"winfreq {rec['acts']['win_freq_50']['r2']:.3f}, shuffled {rec['acts']['shuffled_belief']['r2']:.3f}, "
              f"Balcells peak OLS {rec['balcells_repro_peak_ols']:.3f}", flush=True)
        with open(os.path.join(RES, tag, "probes.json"), "w") as f:
            json.dump(result, f, indent=1)
    result["elapsed_s"] = time.time() - t0
    with open(os.path.join(RES, tag, "probes.json"), "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
