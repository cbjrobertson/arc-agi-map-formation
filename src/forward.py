"""Forward passes for one model: generate the configured sequences, run the model, cache
alphabet log-probs (all positions), top-5 token ids (sparse), and fp16 residual activations
(every `layer_stride`-th row; dense window plus a sparse trajectory sample).

Usage: python forward.py <tag> <model_id> <revision>
Cache: $FZ_CACHE/<tag>/ (default /dev/shm/fz27b; git-ignored, deleted after probing).
"""
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

from tokens import patch_cmlib

H, common = patch_cmlib()
import lm_generic as L  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "..", "configs")
CACHE_ROOT = os.environ.get("FZ_CACHE", "/dev/shm/fz27b")


def load_cfg():
    with open(os.path.join(CFG, "seeds.yaml")) as f:
        seeds = yaml.safe_load(f)
    with open(os.path.join(CFG, "probe.yaml")) as f:
        probe = yaml.safe_load(f)
    return seeds, probe


def make_hmm(seeds, name):
    p = seeds["processes"][name]
    return getattr(H, p["ctor"])(**p["kwargs"])


def sequences(seeds):
    """Yields (process, set, index, xs) for every configured sequence."""
    for name in seeds["processes"]:
        h = make_hmm(seeds, name)
        for sname, s in seeds["sets"].items():
            for i, xs in enumerate(common.gen_seqs(h, s["n_seq"], seeds["N"], seed0=s["seed0"], law=s["law"])):
                yield name, sname, i, xs


def positions(seeds, probe):
    N = seeds["N"]
    sp = probe["sparse"]
    sparse = np.arange(sp["start"], sp["stop"], sp["step"])
    dense = np.arange(probe["dense_start"], N)
    return sparse, dense


def main():
    tag, mid, rev = sys.argv[1:4]
    seeds, probe = load_cfg()
    out = os.path.join(CACHE_ROOT, tag)
    os.makedirs(out, exist_ok=True)
    sparse, dense = positions(seeds, probe)
    keep = np.r_[sparse, dense]
    t0 = time.time()
    m = L.load(mid, rev)
    nb = len(L.parts(m)[2])
    rows = [0] + list(range(probe["layer_stride"], nb + 1, probe["layer_stride"]))
    if rows[-1] != nb:
        rows.append(nb)
    info = {"model": mid, "revision": rev, "n_blocks": nb, "rows": rows, "sparse": sparse.tolist(),
            "dense": [int(dense[0]), int(dense[-1]) + 1], "load_s": time.time() - t0, "seqs": []}
    print(f"[{tag}] loaded {mid} in {info['load_s']:.0f}s; blocks={nb}; rows={rows}", flush=True)
    for name, sname, i, xs in sequences(seeds):
        key = f"{name}_{sname}_s{i}"
        if os.path.exists(os.path.join(out, key + ".acts.npy")):
            info["seqs"].append(key)
            continue
        ids = common.make_input(xs, seeds["alphabet"], make_hmm(seeds, name).n_sym)
        t1 = time.time()
        r = L.run(m, ids, rows=rows, keep=keep, topk=5)
        acts = np.stack([r["acts"][row].numpy() for row in rows])  # (R, len(keep), D) fp16
        np.save(os.path.join(out, key + ".acts.npy"), acts)
        np.savez(os.path.join(out, key + ".meta.npz"), xs=xs, logp=r["logp"].numpy(),
                 top5=r["top"][::50].numpy())
        info["seqs"].append(key)
        print(f"[{tag}] {key}: {time.time() - t1:.1f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
              flush=True)
    info["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    info["total_s"] = time.time() - t0
    with open(os.path.join(out, "info.json"), "w") as f:
        json.dump(info, f, indent=1)


if __name__ == "__main__":
    main()
