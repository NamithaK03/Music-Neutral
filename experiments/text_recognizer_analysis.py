"""Usage: python experiments/text_recognizer_analysis.py [PREDICTIONS_CSV] [OUTPUT_JSON] (names inside results/).

Analysis of the EmoBERTa run (results/emoberta_meld_predictions.csv, produced by
experiments/emoberta_meld.py). Text-only inference; exploratory.
Repeats, for this recognizer, the condition, composition, calibration, unequal-cost and
label-mapping analyses that meld_extended_analyses.py runs for the released MELD checkpoints."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'experiments'))
import meld_extended_analyses as m  # noqa: E402

TAUS = [round(x, 2) for x in np.arange(0.40, 0.8001, 0.05)]


CSV = ROOT / 'results' / (sys.argv[1] if len(sys.argv) > 1 else 'emoberta_meld_predictions.csv')
OUT = ROOT / 'results' / (sys.argv[2] if len(sys.argv) > 2 else 'emoberta_analysis.json')


def load():
    rows = list(csv.DictReader(open(CSV, encoding='utf-8')))
    out = {}
    for split in ('dev', 'test'):
        part = [r for r in rows if r['split'] == split]
        p7 = np.array([[json.loads(r['probs_7'])[k] for k in m.ORDER7] for r in part])
        y7 = np.array([m.ORDER7.index(r['true_label_7']) for r in part])
        out[split] = dict(p7=p7, y7=y7)
    return out


def sets_for(data, mapping):
    res = {}
    for split in ('dev', 'test'):
        names = np.array(m.ORDER7)[data[split]['y7']]
        keep = np.array([n in mapping for n in names])
        res[split] = dict(y=np.array([mapping[n] for n in names[keep]]), raw=m.collapse(data[split]['p7'], mapping, keep))
    t = m.fit_temperature(res['dev']['raw'], res['dev']['y'])
    for split in res:
        res[split]['p'] = m.temp_scale(res[split]['raw'], t)
    return res, t


def macro_f1_7(y, pred):
    return m.macro_f1(y, pred, k=7)


def main():
    data = load()
    out = dict(status='exploratory', source=CSV.name)
    out['seven_class'] = {s: dict(n=int(len(d['y7'])), accuracy=float((d['p7'].argmax(1) == d['y7']).mean()),
                                  macro_f1=macro_f1_7(d['y7'], d['p7'].argmax(1))) for s, d in data.items()}
    sets, temp = sets_for(data, m.MAPPINGS['exclude (original)'])
    out['temperature'] = temp
    sp = ROOT / 'results/emoberta_condition.json'
    saved = json.loads(sp.read_text()) if CSV.name == 'emoberta_meld_predictions.csv' and sp.exists() else None
    if saved:
        assert abs(saved['temperature'] - temp) < 1e-9
    cond, util, comp = [], [], []
    u0 = m.utility_matrix()
    for split in ('dev', 'test'):
        y, p = sets[split]['y'], sets[split]['p']
        lab, conf = p.argmax(1), p.max(1)
        for t in TAUS:
            low = conf < t; rel = np.where(low, m.NEU, lab)
            row = dict(split=split, threshold=t, n=int(len(y)), low_share=float(low.mean()),
                       p_correct_low=float((lab[low] == y[low]).mean()) if low.any() else None,
                       p_neutral_low=float((y[low] == m.NEU).mean()) if low.any() else None,
                       acc_ungated=float((lab == y).mean()), acc_relabel=float((rel == y).mean()),
                       f1_ungated=m.macro_f1(y, lab), f1_relabel=m.macro_f1(y, rel))
            row['delta_acc'] = row['acc_relabel'] - row['acc_ungated']
            if saved:
                ref = next(r for r in saved['rows'] if r['split'] == split and abs(r['threshold'] - t) < 1e-9)
                assert abs(ref['acc_relabel'] - row['acc_relabel']) < 1e-12
            cond.append(row)
            d_eu = u0[rel, y].mean() - u0[lab, y].mean()
            be = {}
            for kappa in (0.0, 0.5, 1.0, 2.0):
                a, b = m.utility_matrix(delta=0.0, kappa=kappa), m.utility_matrix(delta=1.0, kappa=kappa)
                d0 = a[rel, y].mean() - a[lab, y].mean(); d1 = b[rel, y].mean() - b[lab, y].mean()
                be[str(kappa)] = None if d1 == d0 else float(-d0 / (d1 - d0))
            util.append(dict(split=split, threshold=t, delta_eu=float(d_eu), breakeven_delta=be))
        low = conf < 0.6
        comp.append(dict(split=split, all={m.C4[c]: float((y == c).mean()) for c in range(4)},
                         low={m.C4[c]: float((y[low] == c).mean()) for c in range(4)},
                         pred_neutral_low=float((lab[low] == m.NEU).mean())))
    cal = []
    for split in ('dev', 'test'):
        y = sets[split]['y']
        for stage, p in (('uncalibrated', sets[split]['raw']), ('temperature', sets[split]['p'])):
            conf, pred = p.max(1), p.argmax(1); low = conf < 0.6
            cal.append(dict(split=split, stage=stage, accuracy=float((pred == y).mean()), mean_confidence=float(conf.mean()),
                            top_label_ece=m.ece(conf, (pred == y).astype(float)),
                            classwise_ece={m.C4[c]: m.ece(p[:, c], (y == c).astype(float)) for c in range(4)},
                            n_low=int(low.sum()), mean_p_neutral_low=float(p[low, m.NEU].mean()),
                            freq_neutral_low=float((y[low] == m.NEU).mean()), mean_max_p_low=float(conf[low].mean()),
                            acc_low=float((pred[low] == y[low]).mean())))
    maps = []
    for name, mp in m.MAPPINGS.items():
        s, t_ = sets_for(data, mp)
        for split in ('dev', 'test'):
            y, p = s[split]['y'], s[split]['p']; lab, conf = p.argmax(1), p.max(1)
            for t in TAUS:
                low = conf < t; rel = np.where(low, m.NEU, lab)
                maps.append(dict(mapping=name, split=split, threshold=t, temperature=t_,
                                 neutral_share=float((y == m.NEU).mean()), low_share=float(low.mean()),
                                 delta_acc=float((rel == y).mean() - (lab == y).mean()),
                                 delta_f1=m.macro_f1(y, rel) - m.macro_f1(y, lab)))
    out.update(condition=cond, utility=util, composition=comp, calibration=cal, mappings=maps)
    OUT.write_text(json.dumps(out, indent=2) + '\n')
    print('written')


if __name__ == '__main__':
    main()
