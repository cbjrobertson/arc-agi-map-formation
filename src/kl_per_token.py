"""Per-token KL to the ideal predictor on the true-HMM sequences (no activations cached).

Usage: python kl_per_token.py <tag> <model_id> <revision>
Writes results/<tag>/kl_per_token.npz: <proc>_kl_restr, <proc>_off_alpha (8 x N float32), and the
analytic k-HMM per-token KL <proc>_khmm_k<k> (same for every model).
Check: window means must reproduce results/<tag>/convergence.json.
"""
import json, os, sys, time
import numpy as np
from forward import load_cfg, make_hmm
from tokens import patch_cmlib
H, common = patch_cmlib()
import lm_generic as L  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
tag, mid, rev = sys.argv[1:4]
seeds, probe = load_cfg()
m = L.load(mid, rev)
out = {}
for name in seeds["processes"]:
    h = make_hmm(seeds, name)
    s = seeds["sets"]["hmm"]
    kr, oa, kh = [], [], {k: [] for k in (0, 1, 2, 4, 8)}
    for i, xs in enumerate(common.gen_seqs(h, s["n_seq"], seeds["N"], seed0=s["seed0"], law=s["law"])):
        t0 = time.time()
        ids = common.make_input(xs, seeds["alphabet"], h.n_sym)
        r = L.run(m, ids, rows=[], keep=None, topk=0)
        p = h.next_probs(h.beliefs(xs)[:len(xs)])
        mt = common.lm_metrics(r["logp"], p, seeds["alphabet"], h.n_sym)
        kr.append(mt["kl_restr"]); oa.append(mt["off_alpha_mass"])
        for k in kh:
            kh[k].append(H.kl(p, h.k_next_probs(xs, k)[:len(xs)]))
        print(f"[{tag}] {name} s{i}: {time.time() - t0:.1f}s", flush=True)
    out[f"{name}_kl_restr"] = np.array(kr, np.float32)
    out[f"{name}_off_alpha"] = np.array(oa, np.float32)
    for k, v in kh.items():
        out[f"{name}_khmm_k{k}"] = np.array(v, np.float32)
np.savez_compressed(os.path.join(RES, tag, "kl_per_token.npz"), **out)
c = json.load(open(os.path.join(RES, tag, "convergence.json")))["processes"]
for name in seeds["processes"]:
    for a, b in probe["windows"]:
        old = c[name]["windows"][f"[{a},{b})"]["kl_restr"]["mean"]
        new = float(out[f"{name}_kl_restr"][:, a:b].mean(1).mean())
        print(f"[{tag}] check {name} [{a},{b}): convergence.json {old:.5f} vs now {new:.5f}", flush=True)
