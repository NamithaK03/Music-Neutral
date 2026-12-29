# How the results are produced

This file explains the code structure, where training and testing happen, and how to regenerate every saved result from scratch.

The pipeline has four stages:

1. **Recognizers: training and testing.** Each recognizer produces emotion probabilities for MELD utterances.
2. **MELD analyses** run on those probabilities.
3. **Synthetic experiments** generate their own data from fixed seeds.
4. **Tables, figures and the supplement** are written from the saved results.

Most scripts in the repository belong to stages 2 and 4, so they read saved files. The files they read are the outputs of stages 1 and 3, and the commands below regenerate those outputs.

## Check everything with one command

```bash
pip install -e ".[meld-study,recommendation-study,figures]"
pip install -r requirements.txt
python reproduce.py all
```

`reproduce.py` first copies the repository to a temporary folder. For each experiment it then:

1. deletes the saved output in that copy;
2. runs the experiment from scratch;
3. compares the new output with the saved file, value by value.

Floating-point values are compared with a relative tolerance of 1e-9. The run times and software versions are not compared. The saved results in the repository are never modified.

| Stage | Command | External data | Time on a laptop |
|---|---|---|---|
| Synthetic experiments (stage 3) | `python reproduce.py synthetic` | none | about 10 min |
| MELD and synthetic analyses (stage 2) | `python reproduce.py analyses` | none (uses the saved prediction files) | about 2 min |
| MELD released-checkpoint predictions (stage 1) | `python reproduce.py meld --meld-dir ... --label-pickle ... --text-features ... --speech-features ... --text-weights ... --speech-weights ...` | MELD CSV files and released features and weights | about 1 min |

In a new virtual environment set up with the commands above (Python 3.13, NumPy 2.6), all 28 unit tests and `verify_results.py` pass, every table, figure and supplement script runs, and every comparison passes:

- **Bit for bit:** the generator variants match exactly.
- **Within floating-point rounding:** the main controlled experiment and the 100-seed replication differ only in the last bits (largest relative differences 2.2e-16 and 1.1e-15 when checked with NumPy 2.5), far below the comparison tolerance. NumPy 2.x sums some arrays in a different order from the NumPy 1.26.4 used for the original runs.

## Stage 1. Recognizers: training and testing

MELD has three splits: train (9,989 utterances), dev (1,109) and test (2,610). The three splits are used as follows:

- **train** is used only to fit model weights;
- **dev** is used to choose settings: the temperature, the epoch and the threshold check;
- **test** is used only for evaluation.

### Released MELD baseline checkpoints (main MELD analysis)

```bash
python -m sonar evaluate-meld-checkpoints \
  --train-csv MELD/train_sent_emo.csv --dev-csv MELD/dev_sent_emo.csv --test-csv MELD/test_sent_emo.csv \
  --label-pickle <data_emotion pickle> \
  --text-features <text hidden-state pickle> --speech-features <audio hidden-state pickle> \
  --text-weights <text model .hdf5> --speech-weights <audio model .hdf5> \
  --output results/meld_checkpoint_complete_train.json \
  --predictions results/meld_checkpoint_complete_train_predictions.csv
```

Code: `sonar/meld_checkpoints.py`.

- **Training.** None in this repository. The MELD authors trained the text and audio models on the MELD training split and released them. We use them as published.
- **Testing.** For every utterance in train, dev and test, the script reads the released utterance-level hidden states. It applies the released output layers to them, in NumPy (`_predict_text`, `_predict_speech`), to obtain seven-class probabilities. It then maps those to four classes (happy, sad, angry, neutral).
- **Calibration.** A temperature for each branch is chosen on dev by minimizing the negative log-likelihood over a grid (`sonar/meld.py`, `_fit_temperature`), then applied unchanged to test.
- **Outputs.** A predictions CSV with one row per utterance, and a JSON file with metrics, the MELD repository commit, and the SHA-256 hashes of the released model, hidden-state and label files. `reproduce.py meld` checks those hashes before running.

The MELD CSV files are at https://github.com/declare-lab/MELD. The features and weights come from the "MELD features and models" archive linked from that repository. The repository commit used is recorded in the JSON file (`dataset_source_revision`). Both saved prediction files contain every dev and test utterance, and all 3,719 labels and episode IDs match the official CSV files.

### RoBERTa trained on MELD train only (stronger-recognizer analysis)

```bash
python experiments/roberta_meld_train.py --meld-dir MELD --model roberta-base   # GPU, about 15-25 min on a T4
```

Code: `experiments/roberta_meld_train.py`.

- **Training.** `roberta-base` is fine-tuned on single utterances from **train only**. The settings are: seven classes, AdamW, learning rate 1e-5, weight decay 0.01, batch size 16, four epochs, linear schedule with 10% warm-up, seed 42.
- **Model selection.** After each epoch the model is scored on **dev** (weighted F1), and the best epoch is kept.
- **Testing.** The selected model predicts dev and **test** once and writes `results/roberta_meld_train_only_predictions.csv`. From that file: test seven-class weighted F1 0.630, four-class accuracy 0.720. Dev weighted F1 is 0.596.
- **Reproducibility.** GPU training is not bit-for-bit reproducible across hardware and library versions. A re-run should give similar, not identical, probabilities.

### Released EmoBERTa checkpoint (set aside)

`experiments/emoberta_meld.py` applies a released EmoBERTa checkpoint. It involves no training. Its outputs are archived but not used for any conclusion, because the checkpoint may have been trained on MELD test data.

## Stage 2. MELD analyses (no training)

These scripts read the prediction files from stage 1. They apply the inference rules, thresholds and policies, and compute the quantities reported in the paper.

| Script | Reads | Writes | Paper |
|---|---|---|---|
| `experiments/meld_substitution_condition.py` | `meld_checkpoint_predictions.csv` | `meld_substitution_condition.json` | Section 5.2; asserts that both sides of Equation (2) agree to 1e-12 |
| `experiments/meld_extended_analyses.py` | the same | `meld_extended_analyses.json` | Sections 5.3–5.5 (calibration, label mappings, unequal costs) |
| `experiments/text_recognizer_analysis.py roberta_meld_train_only_predictions.csv roberta_analysis.json` | RoBERTa predictions | `roberta_analysis.json` | Section 5.6 |
| `experiments/meld_cluster_bootstrap.py` | both prediction files | `meld_cluster_bootstrap.json` | dialogue-bootstrap intervals |

## Stage 3. Synthetic experiments (data generated from seeds)

No external data is used. Each run generates a catalog, listeners, true emotions and noisy recognizer outputs from its seed. It then runs the recommender for 1,000 interactions. LinUCB learns online within each run from the simulated listener's responses; there is no separate training set. The noise levels are calibrated on a separate seed (9999) before any policy is run.

| Script | Seeds | Writes | Paper |
|---|---|---|---|
| `python -m sonar.controlled_study` | 2026–2035 | `controlled_study.json` | preliminary experiment, Appendix B |
| `experiments/controlled_study_v2.py` | 2026–2035 | `controlled_study_v2.json` | main experiment, Sections 5.8–5.9. It refuses to overwrite an existing record, so run it in a copy, as `reproduce.py` does |
| `experiments/synthetic_extended.py fit` | — | `class_noise_fit.json` | class-dependent noise |
| `experiments/synthetic_extended.py A` | 3000–3099 | `synthetic_extended_A.json` | 100-seed replication, history fallback, Section 5.10 |
| `experiments/synthetic_extended.py B` | 3000–3099 | `synthetic_extended_B.json` | generator variants, Section 5.11 |
| `experiments/synthetic_substitution_condition.py` | — | `synthetic_substitution_condition.json` | synthetic check of Equation (2), Section 5.7 |
| `python -m sonar simulate --seed 142` | 142–146 | `simulation.json` | legacy simulator, Appendix A |
| `python -m sonar tune` | validation 42–46, test 142–146 | `tuned_simulation.json` | legacy simulator with tuning, Appendix A |

## Stage 4. Tables, figures and supplement

```bash
python report_controlled_v2.py      # contrasts and intervals of the main experiment (CSV files)
python make_paper_tables.py         # LaTeX table rows -> tables/
python make_publication_figures.py  # vector figures -> figures/
python make_extended_figures.py
python make_extended_tables.py
python make_supplement.py           # Supplementary Materials S1 -> supplement/
```

The data rows of the result tables (MELD composition and substitution condition, synthetic condition, policy contrasts, and the extended tables) and all supplementary tables are written by these scripts from `results/`.

## Studies that need other data

These studies are reported in Appendices C and D and need the data listed in `README.md`:

- **Listening-log study:** `experiments/nowplaying_transfer.py`, which uses #nowplaying-RS.
- **DEAM:** `python -m sonar evaluate-deam`. It fits ridge regression with five-fold, song-disjoint cross-validation.
- **Last.fm:** `python -m sonar evaluate-lastfm`. It uses repeated random hold-outs of listening events.
