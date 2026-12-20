"""Dialogue-clustered bootstrap intervals for Neutral substitution on MELD (exploratory).

Run from the repository root:
    python experiments/meld_cluster_bootstrap.py
Reads the saved predictions only; no model is run. Whole dialogues are resampled with replacement
(10,000 resamples, NumPy default_rng(0), percentile intervals). Labels, thresholds and temperatures
are held fixed, so the intervals cover sampling of dialogues, not model training or calibration.
Writes results/meld_cluster_bootstrap.json.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'experiments'))
import meld_extended_analyses as m

TAUS = [round(x, 2) for x in np.arange(0.40, 0.8001, 0.05)]
B = 10000


def dialogues(path, split):
    return np.array([int(r['dialogue_id']) for r in csv.DictReader(open(path, encoding='utf-8'))
                     if r['split'] == split and r['true_label_7'] in m.BASE_MAP])


def intervals(y, label, conf, dlg, rule, split, recognizer):
    _, g = np.unique(dlg, return_inverse=True)
    k = g.max() + 1
    draw = np.random.default_rng(0).multinomial(k, np.full(k, 1 / k), size=B).astype(float)
    n = draw @ np.bincount(g, minlength=k)
    u, u0, u1 = m.utility_matrix(), m.utility_matrix(delta=0.0), m.utility_matrix(delta=1.0)
    out = []
    for t in TAUS:
        rel = np.where(conf < t, m.NEU, label)
        tot = lambda d: draw @ np.bincount(g, weights=d, minlength=k)
        acc = (rel == y).astype(float) - (label == y)
        eu = u[rel, y] - u[label, y]
        d0, d1 = u0[rel, y] - u0[label, y], u1[rel, y] - u1[label, y]
        be = -tot(d0) / (tot(d1) - tot(d0))
        q = lambda a: np.quantile(a, [.025, .975]).tolist()
        out.append(dict(recognizer=recognizer, split=split, rule=rule, threshold=t, dialogues=int(k),
                        delta_acc=float(acc.mean()), acc_ci=q(tot(acc) / n),
                        delta_eu=float(eu.mean()), eu_ci=q(tot(eu) / n),
                        breakeven=float(-d0.sum() / (d1.sum() - d0.sum())), breakeven_ci=q(be)))
    return out


def main():
    rows = []
    sets, _ = m.mapped(m.load(), m.MAPPINGS['exclude (original)'])
    for split in ('test', 'dev'):
        d = dialogues(ROOT / 'results/meld_checkpoint_predictions.csv', split)
        for rule in ('text-only', 'rescaled', 'fixed'):
            lab, c = m.infer(sets[split]['pt'], sets[split]['ps'], rule)
            rows += intervals(sets[split]['y'], lab, c, d, rule, split, 'released')
    path = ROOT / 'results/roberta_meld_train_only_predictions.csv'
    raw = list(csv.DictReader(open(path, encoding='utf-8')))
    s = {}
    for split in ('dev', 'test'):
        part = [r for r in raw if r['split'] == split and r['true_label_7'] in m.BASE_MAP]
        y = np.array([m.BASE_MAP[r['true_label_7']] for r in part])
        p7 = np.array([[json.loads(r['probs_7'])[k] for k in m.ORDER7] for r in part])
        s[split] = y, m.collapse(p7, m.BASE_MAP, np.ones(len(y), bool))
    temp = m.fit_temperature(s['dev'][1], s['dev'][0])
    for split in ('test', 'dev'):
        p = m.temp_scale(s[split][1], temp)
        rows += intervals(s[split][0], p.argmax(1), p.max(1), dialogues(path, split), 'text-only', split, 'RoBERTa')
    (ROOT / 'results/meld_cluster_bootstrap.json').write_text(json.dumps(dict(status='exploratory', resamples=B, rows=rows), indent=1) + '\n')


if __name__ == '__main__':
    main()
