"""Extended analyses on the saved MELD checkpoint predictions (exploratory).

Uses only results/meld_checkpoint_predictions.csv. No model is retrained.

1. Cost-sensitive substitution identity
       E[u(R)] - E[u(U)] = pi_L * ( E[u(nu, Y) | L] - E[u(Yhat, Y) | L] )
   evaluated for a prespecified-in-this-script mood-congruence utility matrix and a sensitivity grid.
2. Class-wise calibration: one-vs-rest ECE per class, Neutral reliability, and the two calibration
   quantities that Proposition 2 actually needs on L (E[p_nu | L] vs P(Y = nu | L) and
   E[max p | L] vs P(Yhat = Y | L)), before and after temperature scaling, on dev and test.
3. Alternative seven-to-four label mappings that keep disgust, fear and surprise.
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ORDER7 = ['neutral', 'surprise', 'fear', 'sadness', 'joy', 'disgust', 'anger']
C4 = ['happy', 'sad', 'angry', 'neutral']
NEU = 3
BASE_MAP = {'joy': 0, 'sadness': 1, 'anger': 2, 'neutral': 3}
MAPPINGS = {
    'exclude (original)': dict(BASE_MAP),
    'D->angry, F->sad, S->neutral': dict(BASE_MAP, disgust=2, fear=1, surprise=3),
    'D->angry, F->sad, S->happy': dict(BASE_MAP, disgust=2, fear=1, surprise=0),
}
THRESHOLDS = [0.4, 0.5, 0.6, 0.7, 0.8]
GRID = np.geomspace(0.25, 4.0, 201)  # same grid as the original temperature fit


# ---------------------------------------------------------------- helpers
def temp_scale(p, t):
    z = np.log(np.clip(p, 1e-12, 1.0)) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(p, y):
    losses = [-np.mean(np.log(np.clip(temp_scale(p, t)[np.arange(len(y)), y], 1e-12, 1))) for t in GRID]
    return float(GRID[int(np.argmin(losses))])


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def reliability(prob, outcome, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1], right=True), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        out.append(dict(lo=float(edges[b]), hi=float(edges[b + 1]), n=int(m.sum()),
                        mean_prob=float(prob[m].mean()) if m.any() else None,
                        freq=float(outcome[m].mean()) if m.any() else None))
    return out


def macro_f1(y, p, k=4):
    f = []
    for c in range(k):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        f.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f))


def infer(pt, ps, rule):
    if rule == 'text-only':
        return pt.argmax(1), pt.max(1)
    scale = 0.7 if rule == 'fixed' else 1.0
    lt, ls = pt.argmax(1), ps.argmax(1)
    wt, ws = scale * pt.max(1), scale * ps.max(1)
    agree = lt == ls
    label = np.where(agree, lt, np.where(wt > ws, lt, ls))
    score = np.where(agree, np.maximum(wt, ws), (wt + ws) / 2)
    return label, score


def utility_matrix(delta=0.5, gamma=0.5, rho=0.25, kappa=0.5):
    """u[emitted, true] for classes (happy, sad, angry, neutral).

    delta: Neutral emitted for an emotional listener (moderately acceptable music)
    gamma: emotional label emitted for a Neutral listener
    rho:   wrong emotion of the same (negative) valence, sad <-> angry
    kappa: penalty for a valence-incongruent emotion (happy <-> sad/angry), u = -kappa
    """
    u = np.zeros((4, 4))
    for e in range(4):
        u[e, e] = 1.0
    for y in range(3):
        u[NEU, y] = delta
        u[y, NEU] = gamma
    u[1, 2] = u[2, 1] = rho
    for a, b in [(0, 1), (0, 2)]:
        u[a, b] = u[b, a] = -kappa
    return u


# ---------------------------------------------------------------- data
def load():
    rows = list(csv.DictReader(open(ROOT / 'results/meld_checkpoint_predictions.csv', encoding='utf-8')))
    data = {}
    for split in ('dev', 'test'):
        part = [r for r in rows if r['split'] == split]
        data[split] = dict(
            y7=np.array([ORDER7.index(r['true_label_7']) for r in part]),
            pt7=np.array([json.loads(r['text_probs_7']) for r in part]),
            ps7=np.array([json.loads(r['speech_probs_7']) for r in part]),
            core=np.array([bool(r['true_label_4']) for r in part]),
            pt4_saved=[json.loads(r['text_probs_4_calibrated']) if r['text_probs_4_calibrated'] else None for r in part],
            ps4_saved=[json.loads(r['speech_probs_4_calibrated']) if r['speech_probs_4_calibrated'] else None for r in part],
        )
    return data


def collapse(p7, mapping, keep):
    """Sum the seven-class probabilities into four classes; classes not in mapping are dropped and the
    remainder renormalized (renormalization only matters for the original exclusion mapping)."""
    out = np.zeros((len(p7), 4))
    for name, target in mapping.items():
        out[:, target] += p7[:, ORDER7.index(name)]
    out = out[keep]
    return out / out.sum(1, keepdims=True)


def mapped(data, mapping):
    res = {}
    for split in ('dev', 'test'):
        d = data[split]
        names = np.array(ORDER7)[d['y7']]
        keep = np.array([n in mapping for n in names])
        y = np.array([mapping[n] for n in names[keep]])
        res[split] = dict(y=y, pt_raw=collapse(d['pt7'], mapping, keep), ps_raw=collapse(d['ps7'], mapping, keep))
    temps = {}
    for b in ('pt', 'ps'):
        temps[b] = fit_temperature(res['dev'][b + '_raw'], res['dev']['y'])
        for split in ('dev', 'test'):
            res[split][b] = temp_scale(res[split][b + '_raw'], temps[b])
    return res, temps


# ---------------------------------------------------------------- analyses
def cost_sensitive(sets):
    out = dict(default_matrix=utility_matrix().tolist(), rows=[], grid=[], breakeven=[])
    u0 = utility_matrix()
    for split in ('dev', 'test'):
        y, pt, ps = sets[split]['y'], sets[split]['pt'], sets[split]['ps']
        for rule in ('text-only', 'rescaled', 'fixed'):
            label, score = infer(pt, ps, rule)
            for t in [round(x, 2) for x in np.arange(0.40, 0.8001, 0.05)]:
                low = score < t
                rel = np.where(low, NEU, label)
                eu_u = u0[label, y].mean(); eu_r = u0[rel, y].mean()
                pi = low.mean()
                pred = pi * (u0[NEU, y[low]].mean() - u0[label[low], y[low]].mean()) if low.any() else 0.0
                assert abs((eu_r - eu_u) - pred) < 1e-12
                out['rows'].append(dict(split=split, rule=rule, threshold=t, low_share=float(pi),
                                        eu_ungated=float(eu_u), eu_relabel=float(eu_r), delta_eu=float(eu_r - eu_u)))
                if rule != 'fixed' and t in (0.4, 0.6, 0.8):
                    # break-even delta for each kappa (gain is linear in delta)
                    for kappa in (0.0, 0.5, 1.0, 2.0):
                        g0 = utility_matrix(delta=0.0, kappa=kappa); g1 = utility_matrix(delta=1.0, kappa=kappa)
                        d0 = (g0[rel, y].mean() - g0[label, y].mean()); d1 = (g1[rel, y].mean() - g1[label, y].mean())
                        be = None if d1 == d0 else float(-d0 / (d1 - d0))
                        out['breakeven'].append(dict(split=split, rule=rule, threshold=t, kappa=kappa,
                                                     gain_at_delta0=float(d0), gain_at_delta1=float(d1),
                                                     breakeven_delta=be))
            if rule != 'fixed':
                label, score = infer(pt, ps, rule)
                low = score < 0.6
                rel = np.where(low, NEU, label)
                for delta in np.round(np.linspace(0, 1, 21), 2):
                    for kappa in np.round(np.linspace(0, 2, 21), 2):
                        u = utility_matrix(delta=delta, kappa=kappa)
                        out['grid'].append(dict(split=split, rule=rule, threshold=0.6, delta=float(delta),
                                                kappa=float(kappa), delta_eu=float(u[rel, y].mean() - u[label, y].mean())))
    return out


def calibration(data, sets_by_map):
    out = dict(rows=[], reliability=[], low_set=[])
    s = sets_by_map['exclude (original)']
    for split in ('dev', 'test'):
        y = s[split]['y']
        for branch, name in (('pt', 'text'), ('ps', 'speech')):
            for stage, p in (('uncalibrated', s[split][branch + '_raw']), ('temperature', s[split][branch])):
                conf = p.max(1); pred = p.argmax(1)
                row = dict(split=split, branch=name, stage=stage,
                           accuracy=float((pred == y).mean()), mean_confidence=float(conf.mean()),
                           top_label_ece=ece(conf, (pred == y).astype(float)),
                           classwise_ece={C4[c]: ece(p[:, c], (y == c).astype(float)) for c in range(4)},
                           mean_prob={C4[c]: float(p[:, c].mean()) for c in range(4)},
                           freq={C4[c]: float((y == c).mean()) for c in range(4)})
                row['classwise_ece_mean'] = float(np.mean(list(row['classwise_ece'].values())))
                out['rows'].append(row)
                if name == 'text':
                    out['reliability'].append(dict(split=split, stage=stage, cls='neutral', set='all',
                                                   bins=reliability(p[:, NEU], (y == NEU).astype(float))))
                    for t in (0.4, 0.6, 0.8):
                        low = conf < t
                        out['low_set'].append(dict(split=split, stage=stage, threshold=t, n_low=int(low.sum()),
                            mean_p_neutral=float(p[low, NEU].mean()), freq_neutral=float((y[low] == NEU).mean()),
                            mean_max_p=float(conf[low].mean()), acc_pred=float((pred[low] == y[low]).mean())))
                        if t == 0.6:
                            out['reliability'].append(dict(split=split, stage=stage, cls='neutral', set='low_0.6',
                                bins=reliability(p[low, NEU], (y[low] == NEU).astype(float), bins=6)))
    return out


def alt_mappings(sets_by_map, temps_by_map):
    out = dict(rows=[], temperatures=temps_by_map, class_shares=[])
    for name, s in sets_by_map.items():
        for split in ('dev', 'test'):
            y = s[split]['y']
            out['class_shares'].append(dict(mapping=name, split=split, n=int(len(y)),
                                            shares={C4[c]: float((y == c).mean()) for c in range(4)}))
            for rule in ('text-only', 'rescaled'):
                label, score = infer(s[split]['pt'], s[split]['ps'], rule)
                for t in THRESHOLDS:
                    low = score < t
                    rel = np.where(low, NEU, label)
                    out['rows'].append(dict(mapping=name, split=split, rule=rule, threshold=t, n=int(len(y)),
                        low_share=float(low.mean()),
                        p_correct_low=float((label[low] == y[low]).mean()) if low.any() else None,
                        p_neutral_low=float((y[low] == NEU).mean()) if low.any() else None,
                        acc_ungated=float((label == y).mean()), acc_relabel=float((rel == y).mean()),
                        delta_acc=float((rel == y).mean() - (label == y).mean()),
                        f1_ungated=macro_f1(y, label), f1_relabel=macro_f1(y, rel)))
    return out


def main():
    data = load()
    sets_by_map, temps_by_map = {}, {}
    for name, m in MAPPINGS.items():
        sets_by_map[name], temps_by_map[name] = mapped(data, m)
    # Sanity: the original mapping reproduces the saved calibrated probabilities.
    for split in ('dev', 'test'):
        saved = np.array([p for p in data[split]['pt4_saved'] if p is not None])
        assert np.allclose(saved, sets_by_map['exclude (original)'][split]['pt'], atol=1e-9), split
        saved = np.array([p for p in data[split]['ps4_saved'] if p is not None])
        assert np.allclose(saved, sets_by_map['exclude (original)'][split]['ps'], atol=1e-9), split
    out = dict(status='exploratory',
               source='results/meld_checkpoint_predictions.csv',
               cost_sensitive=cost_sensitive(sets_by_map['exclude (original)']),
               calibration=calibration(data, sets_by_map),
               alternative_mappings=alt_mappings(sets_by_map, temps_by_map))
    path = ROOT / 'results/meld_extended_analyses.json'
    path.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print('wrote', path)


if __name__ == '__main__':
    main()
