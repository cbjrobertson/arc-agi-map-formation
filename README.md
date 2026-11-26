# In-context learning rate and belief-map formation in two 27B language models, and ARC-AGI-3

**Status: preliminary and exploratory.** Two models, two synthetic processes and one ARC-AGI-3 game, run on 2026-11-25 and 2026-11-26 on one NVIDIA A100 80GB. The learning-rate analysis was chosen after the ARC-AGI-3 results were known. It is a hypothesis to test, not a confirmed effect.

## Summary

We gave two language models of the same size, Qwen3.5-27B and Qwen3.8-27B, long sequences produced by a hidden Markov process. We then measured how they learn the process within the context: how quickly their next-token predictions approach those of the ideal Bayesian observer, and how quickly a linearly decodable representation of that observer's belief state (a "map" of the hidden structure) forms in their residual stream.

- **Qwen3.8-27B learns faster in context.** On both processes its prediction error falls more steeply with context length. The KL learning rate is 0.42 against 0.23 on Wing and 0.33 against 0.19 on Arch. Both differences are resolved across sequences (paired bootstrap 95% intervals: +0.12 to +0.27 and +0.12 to +0.20).
- **Its belief map forms within the context, alongside its predictions.** On Arch, the belief information Qwen3.8-27B carries beyond its next-token predictions rises from below zero to +0.10 over the sequence, while its prediction error falls 3.5-fold. Qwen3.5-27B has its map from the first windows and changes little.
- **The faster in-context learner does better on ARC-AGI-3.** On the game sb26, Qwen3.8-27B completed 2.67 of 8 levels on average (3, 1, 4 over three seeds), against 0.67 for Qwen3.5-27B (1, 0, 1).
- **Qwen3.5-27B is ahead in absolute terms throughout.** Its predictions and map are better at every point in the context. The two models differ in *rate*: Qwen3.5-27B starts close to its asymptote, while Qwen3.8-27B starts worse and learns more from the sequence.

Our reading on the current evidence: ARC-AGI-3 rewards acquiring a new environment's structure within an episode. That is the quantity the in-context learning rate indexes. How much structure a model brings to the task already, or ends up with after long exposure, is a different quantity. In this pair, the relative rate, not the absolute level, goes in the direction of ARC performance.

## What was measured

**Processes.** Wing (3 hidden states, 2 symbols, α = 0.98, x = 0.4) and Arch (4 hidden states, 3 symbols, α = 0.99), from Balcells et al. (2026).
- Each model saw the same 8 sequences per process, of 20,000 symbols each (seeds in `configs/seeds.yaml`).
- Symbols are single space-prefixed letters (" F", " Q", " V"), each one token in the Qwen tokeniser, preceded by `<|endoftext|>`.
- Both processes have more hidden states than symbols. So knowing the next-token distribution does not determine the hidden-state belief, and a model can represent more structure than prediction requires.

**Ideal observer.** Because the generating process is known exactly, the Bayesian forward filter gives the exact belief over hidden states at every position, and the exact next-symbol distribution that follows from it.

**In-context learning curve.**
- At every position t, we take the KL divergence from the ideal next-symbol distribution to the model's, renormalised over the alphabet tokens (in nats).
- The *learning rate* is the negative slope of log KL against log t over t ∈ [100, 20,000). It is computed from the mean of 40 log-spaced bins across the 8 sequences.
- The slope is relative: it measures proportional improvement per doubling of context, independent of the starting level.
- 95% intervals come from a paired bootstrap over sequences (10,000 resamples). It is paired because both models saw the same sequences.

**Belief map.**
- Belief states are decoded from the residual stream with nested leave-one-sequence-out ridge regression. Each model's layer is chosen by inner cross-validation on the training sequences only.
- The decoding is compared with the same probe fitted from the exact next-token probabilities. The difference, ΔR²_NTP, is belief information present in the activations beyond what prediction alone carries.
- Measured in five log-spaced context windows (100–300, 300–1k, 1k–3k, 3k–10k and 10k–20k tokens).
- The protocol follows the controls established in a stress test of these measures on OLMo-2-1B (see Credits): cross-sequence splits, ridge with scale-normalised nested CV, a next-token-probability baseline, and a behavioural convergence gate. Both models pass the convergence gate on both processes (k_eff ≥ 2).

**ARC-AGI-3.**
- A frozen solver harness (the M2 F1x stack: dfranzen's ARC3-Inference fork at `10882e33` with the F1x overlay), with only the served model changed.
- Text-only input. Budget per game: 150 actions or 300,000 generated tokens, identical for both models.
- Served with vLLM 0.17.2rc1 at BF16 on the same GPU.
- Game sb26-7fbdac44 was chosen by a rule fixed before the runs: the screened game on which Qwen3.5-27B completed some levels but not all.
- Three seeds per model; play was offline, from the public environment files.

## Results

### 1. In-context learning curves

![Learning curves](results/figures/fig1_learning_curves.png)

| process | model | KL learning rate (95% CI) | KL, t ∈ [1, 10) | [10, 100) | [100, 1k) | [1k, 10k) | [10k, 20k) |
|---|---|---|---|---|---|---|---|
| Wing | Qwen3.5-27B | 0.23 (0.13–0.27) | 0.266 | 0.047 | 0.011 | 0.006 | 0.006 |
| Wing | Qwen3.8-27B | **0.42** (0.33–0.47) | 0.539 | 0.078 | 0.027 | 0.010 | 0.006 |
| Arch | Qwen3.5-27B | 0.19 (0.10–0.23) | 0.281 | 0.025 | 0.026 | 0.015 | 0.013 |
| Arch | Qwen3.8-27B | **0.33** (0.29–0.36) | 0.719 | 0.116 | 0.073 | 0.035 | 0.020 |

Paired difference in learning rate (Qwen3.8 − Qwen3.5): Wing +0.19 (95% CI +0.12 to +0.27), Arch +0.15 (+0.12 to +0.20).

At t < 10, with almost no evidence, Qwen3.8-27B's predictions are 2.0–2.6 times further from the ideal. This difference reflects what each model brings to the task, not what it learns. From there, Qwen3.8-27B closes the gap on Wing by the end of the sequence and much of it on Arch.

### 2. The belief map forms within the context, alongside prediction (Arch)

![Belief map and prediction over context](results/figures/fig2_map_and_prediction.png)

| context window | Qwen3.5-27B ΔR²_NTP | KL | Qwen3.8-27B ΔR²_NTP | KL |
|---|---|---|---|---|
| 300–1,000 | +0.137 | 0.025 | −0.086 | 0.070 |
| 1,000–3,000 | +0.093 | 0.019 | +0.032 | 0.055 |
| 3,000–10,000 | +0.116 | 0.015 | +0.084 | 0.029 |
| 10,000–20,000 | +0.131 | 0.013 | +0.096 | 0.020 |

- Qwen3.8-27B's map, the belief information beyond its next-token predictions, builds over the sequence by about +0.18. Over the same span its prediction error falls from 0.070 to 0.020.
- Qwen3.5-27B's map is already present by the 300–1k window and stays roughly level.
- The 100–300 window is omitted: with very sticky hidden states (α = 0.99), single sequences cover too little of the belief space that early to support cross-sequence probes (fold ranges span more than 1.0).
- Wing is not shown. There, both models decode the belief at R² ≥ 0.93 from the first window and ≥ 0.98 from 300 tokens, so there is little room for the map to form visibly.

### 3. Direction of ARC-AGI-3 performance

![Learning rate and ARC-AGI-3](results/figures/fig3_rate_and_arc.png)

| model | levels completed per seed (of 8) | mean | actions used | generated tokens |
|---|---|---|---|---|
| Qwen3.5-27B | 1, 0, 1 | 0.67 | 150, 150, 150 | 55K, 57K, 34K |
| Qwen3.8-27B | 3, 1, 4 | 2.67 | 128, 67, 127 | 299K, 282K, 293K |

The model with the steeper in-context learning curve, and the map that forms within the context, completed more levels in 7 of the 9 seed pairings. The other 2 were ties at 1 level, where the seed ranges meet. Qwen3.8-27B stopped at the generated-token cap in every seed, with actions to spare. Qwen3.5-27B used all 150 actions.

## Caveats

- **Two models, one game.** Three seeds per model give a range, not a test. The ARC seed ranges touch at one level. Nothing here supports a correlation claim.
- **Post hoc measure.** The learning-rate and map-over-context analyses were defined after the ARC-AGI-3 results were seen. The window ([100, 20,000)) and the slope definition must be fixed in advance before they are tested.
- **Absolute level and asymptote point the other way.** Qwen3.5-27B has the lower KL and the more decodable belief map at every point, including after convergence. Measured statically at convergence, as in Balcells et al. (2026), map formation would favour Qwen3.5-27B and would not predict this ARC result. The signal is in the dynamics.
- **The rate may partly reflect headroom.** A model that starts near its asymptote has less room to improve. The log-log slope is scale-free, but a practical floor above zero would still flatten the curve of the model that starts lower. Fitting an explicit floor was not identifiable from 20,000 tokens of data.
- **Other differences between the models.** Qwen3.8-27B generated about 8 times more tokens per action on ARC-AGI-3 (about 2,700 against 320).
- **Possible contamination.** Qwen3.8-27B was released in August 2026, after the ARC-AGI-3 public games (March 2026), so post-training on those games or similar ones cannot be ruled out. Qwen3.5-27B (February 2026) predates them.
- **Hardware.** Single GPU type and precision for both models (A100, BF16), so hardware cannot explain the difference. But it is not the FP8 H100 setup common in competition entries.

## Next steps (proposed)

1. Pre-register the learning-rate and map-formation-rate measures, including the window, slope definition and controls.
2. Extend to more models, including fully open-data models whose training data can be checked for ARC-AGI-3 contamination. Olmo 3.1 32B (December 2025) predates ARC-AGI-3.
3. Use more games and seeds, and a budget that separates reasoning length from learning.
4. Test whether the map is necessary for the learning: ablate the belief subspace mid-context and measure the effect on the learning curve.

## Reproducing

```bash
pip install -r requirements.txt
cp .env.example .env                         # optional: paths, HF token; ARC key only for fetching games
pytest -q tests                              # tokenisation, HMM filter, probe estimators (32 tests)

# GPU (one A100 80GB, BF16; a 27B model needs about 55 GB). Per model:
src/run_model.sh qwen35_27b Qwen/Qwen3.5-27B 81a287ca484a5e71148f5beb7f367bb5286d70f9
src/run_model.sh qwen38_27b Qwen/Qwen3.8-27B 37561816e66b5b9153b1b64c10968c18c1e6f4a0

# No GPU: statistics and figures from results/
python src/learning_rate.py                  # -> results/learning_rate.json and the tables above
python src/figures.py                        # -> results/figures/
```

The ARC-AGI-3 runs need dfranzen's ARC3-Inference at commit `10882e33` and the public game files:
- Download the public game files once with `python arc/fetch_games.py <dir>` (needs `ARC_API_KEY`; requires the `arc_agi` package from the harness environment).
- Build the frozen harness with `ARC3_INFERENCE_SRC=<path> python arc/build_harness.py <dest>`.
- Run `arc/run_arc.sh` (settings in `configs/arc.yaml`). No API key reaches the solver process.

Results for these runs are in `results/arc.csv` and `results/arc_summary_*.txt`.

## Repository layout

```
cmlib/        HMM processes, Bayesian filter, k-symbol-memory baselines, ridge/R² estimators (from the OLMo stress test)
src/          model loading for hybrid Qwen models, forward passes, convergence gate, probes,
              per-token KL, map over context, learning-rate statistics, figures
configs/      model IDs and revisions, sequence seeds, probe settings, ARC-AGI-3 settings
arc/          frozen ARC-AGI-3 harness build and run scripts
tests/        test_core.py (library) and test_qwen_tokens.py (Qwen token IDs)
results/      per-model JSON/NPZ outputs, learning_rate.json, arc.csv, figures/
```

## Credits

- `cmlib/`, `tests/test_core.py` and the honest probing protocol (cross-sequence splits, nested ridge, NTP and i.i.d. controls, convergence gate) come from Pranav Agrawal's stress test of cognitive-map measures on OLMo-2-1B, in the `analysis/cognitive-map-derisk/` directory of his ARC-AGI-3 repository (https://github.com/pranavagrawaI/ARC-AGI-3). They are used here unchanged, except that `src/tokens.py` patches in the Qwen token IDs at run time.
- ARC-AGI-3 harness: dfranzen's ARC3-Inference (Duck-harness fork), with the M2 F1x configuration.

## References

Balcells, D., Lee, A. J., Rastogi, C., Riechers, P. M., Shai, A., & Poncini, X. (2026). *Large language models develop belief state geometry in-context* (arXiv:2609.17376).

Shai, A., Marzen, S. E., Teixeira, L., Oldenziel, A. G., & Riechers, P. M. (2024). *Transformers represent belief state geometry in their residual stream* (arXiv:2405.15943).

Chollet, F. (2019). *On the measure of intelligence* (arXiv:1911.01547).
