"""Learning-rate and belief-formation statistics for the two 27B models (no GPU needed).

Inputs : results/<tag>/kl_per_token.npz (per-token restricted KL to the ideal predictor, 8 sequences per process)
         results/<tag>/map_trajectory.json (belief probes per context window)
         results/arc.csv
Output : results/learning_rate.json, and markdown tables on stdout.

KL learning rate = slope of log KL against log t over t in [100, 20000), from the mean of 40 log-spaced bins.
Both models saw the same 8 sequences per process, so 95% intervals come from a paired bootstrap over
sequences (the same resampled sequence indices for both models; 10,000 resamples).
"""
import csv, json, os
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
MODELS = {"qwen35_27b": "Qwen3.5-27B", "qwen38_27b": "Qwen3.8-27B"}
E = np.unique(np.geomspace(100, 20000, 41).astype(int)); C = np.sqrt(E[:-1] * E[1:])
EARLY = [(1, 10), (10, 100), (100, 1000), (1000, 10000), (10000, 20000)]
rng = np.random.default_rng(0)


def binned(K):
    return np.stack([K[:, a:b].mean(1) for a, b in zip(E[:-1], E[1:])], 1)


def slope(Y):
    return float(-np.polyfit(np.log(C), np.log(Y.mean(0)), 1)[0])


def sustained(y, base):
    for i in range(len(y)):
        if (y[i:] < base[i:]).all():
            return float(C[i])
    return float("nan")


out = {"definition": __doc__, "bin_centres": C.tolist(), "kl": {}, "map": {}, "arc": {}}
for proc in ("Wing", "Arch"):
    Z = {t: np.load(f"{R}/{t}/kl_per_token.npz") for t in MODELS}
    Y = {t: binned(Z[t][f"{proc}_kl_restr"].astype(np.float64)) for t in MODELS}
    K2 = binned(Z["qwen35_27b"][f"{proc}_khmm_k2"].astype(np.float64)).mean(0)
    S = len(Y["qwen35_27b"])
    boot = {t: [] for t in MODELS}; diff = []
    for _ in range(10000):
        i = rng.integers(0, S, S)
        s = {t: slope(Y[t][i]) for t in MODELS}
        for t in MODELS:
            boot[t].append(s[t])
        diff.append(s["qwen38_27b"] - s["qwen35_27b"])
    rec = {}
    for t in MODELS:
        K = Z[t][f"{proc}_kl_restr"].astype(np.float64)
        rec[t] = {"slope": slope(Y[t]), "slope_ci95": np.percentile(boot[t], [2.5, 97.5]).tolist(),
                  "kl_windows": {f"[{a},{b})": float(K[:, a:b].mean()) for a, b in EARLY},
                  "t_sustained_below_2symbol_memory": sustained(Y[t].mean(0), K2),
                  "binned_mean": Y[t].mean(0).tolist(), "binned_min": Y[t].min(0).tolist(),
                  "binned_max": Y[t].max(0).tolist()}
    rec["slope_difference_38_minus_35"] = {"mean": float(np.mean(diff)),
                                           "ci95": np.percentile(diff, [2.5, 97.5]).tolist(),
                                           "p_38_steeper": float(np.mean(np.array(diff) > 0))}
    rec["binned_2symbol_memory"] = K2.tolist()
    out["kl"][proc] = rec

for t in MODELS:
    d = json.load(open(f"{R}/{t}/map_trajectory.json"))["processes"]
    out["map"][t] = {}
    for proc, ws in d.items():
        out["map"][t][proc] = [{"window": w["window"], "belief_r2": w["belief_r2"], "ntp_r2": w["ntp_r2"],
                                "delta_ntp": w["delta_ntp"],
                                "delta_ntp_fold_range": [float(min(np.subtract(w["fold_r2"], w["ntp_fold_r2"]))),
                                                         float(max(np.subtract(w["fold_r2"], w["ntp_fold_r2"])))],
                                "kl_restr": w["kl_restr"]} for w in ws]

for r in csv.DictReader(open(f"{R}/arc.csv")):
    t = "qwen35_27b" if "3.5" in r["model"] else "qwen38_27b"
    out["arc"].setdefault(t, []).append({k: r[k] for k in ("levels_completed", "actions", "generated_tokens", "score")})
json.dump(out, open(f"{R}/learning_rate.json", "w"), indent=1)

print("| process | model | KL slope (95% CI) | KL t∈[1,10) | [10,100) | [100,1k) | [1k,10k) | [10k,20k) | tokens to stay below 2-symbol memory |")
print("|---|---|---|---|---|---|---|---|---|")
for proc in ("Wing", "Arch"):
    for t, lab in MODELS.items():
        r = out["kl"][proc][t]; w = r["kl_windows"]
        print(f"| {proc} | {lab} | {r['slope']:.2f} ({r['slope_ci95'][0]:.2f}–{r['slope_ci95'][1]:.2f}) | "
              + " | ".join(f"{v:.3f}" for v in w.values()) + f" | {r['t_sustained_below_2symbol_memory']:,.0f} |")
for proc in ("Wing", "Arch"):
    d = out["kl"][proc]["slope_difference_38_minus_35"]
    print(f"{proc}: slope difference (3.8 − 3.5) {d['mean']:+.2f}, 95% CI {d['ci95'][0]:+.2f} to {d['ci95'][1]:+.2f}; "
          f"P(3.8 steeper) = {d['p_38_steeper']:.4f}")
print("\n| window | Qwen3.5-27B ΔR²_NTP (fold range) | KL | Qwen3.8-27B ΔR²_NTP (fold range) | KL |\n|---|---|---|---|---|")
for i, w in enumerate(out["map"]["qwen35_27b"]["Arch"]):
    a, b = w, out["map"]["qwen38_27b"]["Arch"][i]
    print(f"| {w['window'][0]:,}–{w['window'][1]:,} | {a['delta_ntp']:+.3f} ({a['delta_ntp_fold_range'][0]:+.2f} to {a['delta_ntp_fold_range'][1]:+.2f}) | "
          f"{a['kl_restr']:.3f} | {b['delta_ntp']:+.3f} ({b['delta_ntp_fold_range'][0]:+.2f} to {b['delta_ntp_fold_range'][1]:+.2f}) | {b['kl_restr']:.3f} |")
for t, lab in MODELS.items():
    lv = [int(x["levels_completed"]) for x in out["arc"][t]]
    print(f"ARC sb26 {lab}: levels {lv} mean {np.mean(lv):.2f}; actions {[x['actions'] for x in out['arc'][t]]}; "
          f"tokens {[x['generated_tokens'] for x in out['arc'][t]]}")
