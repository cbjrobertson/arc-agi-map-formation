"""Behavioural convergence gate for one model (mirrors exp1_convergence.py at N = 20,000).

Per process and window: restricted KL (renormalised over the alphabet), full-vocabulary KL and
off-alphabet mass against the exact HMM predictor; analytic k-HMM KL on the same sequences; k_eff.
Gate: k_eff on restricted KL over t in [15000, 20000) >= 2.

Usage: python convergence.py <tag>   -> results/<tag>/convergence.json
"""
import json
import os
import sys

import numpy as np

from forward import CACHE_ROOT, load_cfg, make_hmm
from tokens import patch_cmlib

H, common = patch_cmlib()
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def k_eff(val, ks, kls):
    """Copied logic of exp1_convergence.k_eff: interpolate on log KL where val crosses the k-HMM curve."""
    if val > kls[ks.index(1)]:
        return "<1" if val <= kls[0] else "<0"
    for i in range(len(ks) - 1):
        hi, lo = kls[i], kls[i + 1]
        if lo <= val <= hi:
            f = (np.log(hi) - np.log(val)) / (np.log(hi) - np.log(lo)) if hi > lo else 0.0
            return float(ks[i] + f * (ks[i + 1] - ks[i]))
    return f">{ks[-1]}"


def passes(k):
    if isinstance(k, str):
        return k.startswith(">")
    return k >= 2


def main():
    tag = sys.argv[1]
    seeds, probe = load_cfg()
    ks, windows = probe["ks"], [tuple(w) for w in probe["windows"]]
    cache = os.path.join(CACHE_ROOT, tag)
    info = json.load(open(os.path.join(cache, "info.json")))
    out = {"model": info["model"], "revision": info["revision"],
           "definition": {"kl_restr": "KL(p_HMM || p_LM renormalised over the alphabet), nats",
                          "kl_full": "KL(p_HMM || p_LM over the full vocabulary), nats",
                          "off_alpha_mass": "1 - sum over alphabet tokens of p_LM",
                          "k_eff": "Markov order at which the k-HMM KL equals the LM's mean restricted KL",
                          "gate": probe["gate"]},
           "processes": {}}
    for name in seeds["processes"]:
        h = make_hmm(seeds, name)
        S = seeds["sets"]["hmm"]["n_seq"]
        M = {k: [] for k in ("kl_full", "kl_restr", "off_alpha_mass")}
        kh = {k: [] for k in ks}
        for s in range(S):
            z = np.load(os.path.join(cache, f"{name}_hmm_s{s}.meta.npz"))
            xs = z["xs"]
            p = h.next_probs(h.beliefs(xs)[:len(xs)])
            m = common.lm_metrics(z["logp"], p, seeds["alphabet"], h.n_sym)
            for k in M:
                M[k].append(m[k])
            for k in ks:
                kh[k].append(H.kl(p, h.k_next_probs(xs, k)[:len(xs)]))
        M = {k: np.array(v) for k, v in M.items()}
        kh = {k: np.array(v) for k, v in kh.items()}
        rec = {"windows": {}}
        for a, b in windows:
            w = {k: {"mean": float(v[:, a:b].mean(1).mean()),
                     "sem": float(v[:, a:b].mean(1).std(ddof=1) / np.sqrt(S))} for k, v in M.items()}
            kk = [float(kh[k][:, a:b].mean()) for k in ks]
            w["khmm_kl"] = dict(zip(map(str, ks), kk))
            w["k_eff_restr"] = k_eff(w["kl_restr"]["mean"], ks, kk)
            w["k_eff_restr_per_seq"] = [k_eff(float(v), ks, [float(kh[k][s, a:b].mean()) for k in ks])
                                        for s, v in enumerate(M["kl_restr"][:, a:b].mean(1))]
            rec["windows"][f"[{a},{b})"] = w
        last = rec["windows"][f"[{windows[-1][0]},{windows[-1][1]})"]
        rec["gate_k_eff"] = last["k_eff_restr"]
        rec["gate_pass"] = passes(last["k_eff_restr"])
        rec["gate_pass_per_seq"] = [passes(k) for k in last["k_eff_restr_per_seq"]]
        # top tokens late in context (sparse, every 50th position), for off-alphabet diagnosis
        tops = np.concatenate([np.load(os.path.join(cache, f"{name}_hmm_s{s}.meta.npz"))["top5"][300:, 0]
                               for s in range(S)])
        u, c = np.unique(tops, return_counts=True)
        o = np.argsort(-c)[:8]
        rec["late_top1_token_ids"] = {int(u[i]): int(c[i]) for i in o}
        out["processes"][name] = rec
        print(f"{tag} {name}: late KL_restr {last['kl_restr']['mean']:.4f}, off-alpha "
              f"{last['off_alpha_mass']['mean']:.3f}, k_eff {last['k_eff_restr']}, gate {rec['gate_pass']}")
    os.makedirs(os.path.join(RES, tag), exist_ok=True)
    with open(os.path.join(RES, tag, "convergence.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
