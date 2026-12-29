# Extended analyses

All analyses below are **exploratory**: none was specified in the frozen protocols, and none
changes or reruns the prespecified main experiment.

| Script | Output | What it does |
|---|---|---|
| `experiments/meld_extended_analyses.py` | `results/meld_extended_analyses.json` | Cost-sensitive substitution identity on the saved MELD predictions (default mood-congruence utility, a (delta, kappa) grid and break-even values); class-wise calibration and Neutral reliability before/after temperature scaling; two alternative seven-to-four label mappings that keep disgust, fear and surprise. Asserts the identity to 1e-12 and that the original mapping reproduces the saved calibrated probabilities. |
| `experiments/synthetic_extended.py fit` | `results/class_noise_fit.json` | Fits class-dependent branch noise (per-class signal and a Neutral bias) to MELD per-class recall on a separate seed (9999). |
| `experiments/synthetic_extended.py A` | `results/synthetic_extended_A.json` | 100-seed replication (seeds 3000-3099) of all 96 main-experiment conditions, plus a history-based fallback (H) and an emotion-free history ranker (B); bootstrap and t intervals, Holm adjustment; t intervals for the original ten-seed contrasts. |
| `experiments/synthetic_extended.py B` | `results/synthetic_extended_B.json` | Generator variants: Neutral tracks as a middle ground, MELD class prior, MELD-fitted class-dependent noise, and all three combined. |
| `make_extended_figures.py` | `figures/cost_sensitive_meld.pdf`, `figures/calibration_neutral.pdf`, `figures/synthetic_extended.pdf` | Figures of the extended analyses. |
| `make_extended_tables.py` | `tables/extended_tables.tex` | LaTeX rows of the extended-analysis tables (calibration, mappings, unequal costs, replication counts, variants). |
| `experiments/emoberta_meld.py` | `results/emoberta_meld_predictions.csv`, `results/emoberta_condition.json` | Released EmoBERTa checkpoint (`tae898/emoberta-base`) on MELD dev/test. **Set aside:** seven-class test weighted F1 0.80 against 0.635 published for the same no-context setting, so the checkpoint may have seen the evaluation data. Archived; no conclusion is based on it. |
| `experiments/roberta_meld_train.py` | `results/roberta_meld_train_only_predictions.csv` | Fine-tunes `roberta-base` on MELD **train only** (single utterances; lr 1e-5, batch 16, 4 epochs, seed 42; best epoch by dev weighted F1). Run on Google Colab, one T4 GPU: dev acc 0.623 / wF1 0.596; test acc 0.646 / wF1 0.630. |
| `experiments/text_recognizer_analysis.py [CSV] [OUT]` | `results/roberta_analysis.json` (and `text_recognizer_analysis.json`) | Runs every MELD analysis (condition, composition, calibration, unequal costs, label mappings) on a predictions file, text-only. |
| `experiments/meld_cluster_bootstrap.py` | `results/meld_cluster_bootstrap.json` | Percentile intervals from 10,000 bootstrap resamples of whole MELD dialogues for the accuracy and expected-utility changes and the break-even utility, at all thresholds, for the released checkpoints and the RoBERTa recognizer. Labels, temperatures and thresholds are held fixed. |
| `demo/neutral_fallback_demo.py` | console output; `demo/neutral_fallback_demo.mp4` (2 min 38 s) | Demonstration of the pipeline on three MELD test utterances and the development-set check. |

`make_publication_figures.py` writes every figure with all glyphs (including
Greek letters and mathematical symbols) converted to outlines (SVG with `svg.fonttype='path'`, then
CairoSVG to PDF; `pip install cairosvg`), the MELD component figure uses horizontal bars, the threshold
figure shades the region in which every emitted label is Neutral, and the policy figure uses dodged
markers without connecting lines.

Environment for these runs: Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11. Spot checks
reproduced saved run-level results of the original controlled study exactly.

```bash
python experiments/meld_extended_analyses.py
python experiments/synthetic_extended.py fit
python experiments/synthetic_extended.py A      # about 15 min on two cores
python experiments/synthetic_extended.py B      # about 20 min
python make_publication_figures.py && python make_extended_figures.py && python make_extended_tables.py
python demo/neutral_fallback_demo.py --pause 1.5
```
