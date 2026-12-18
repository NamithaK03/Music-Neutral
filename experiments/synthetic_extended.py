"""Extended analyses for the controlled synthetic study (exploratory; not prespecified).

Part A  Replication of the 96 main-experiment conditions with 100 new seeds (3000-3099), with
        percentile-bootstrap and t intervals, plus an informative emotion-free fallback.
Part B  Generator variants that should favour relabeling if anything does:
          middle   Neutral-genre tracks have moderate affinity for every emotion
          prior    true emotions follow the MELD four-class test distribution
          classnoise  class-dependent branch noise fitted to MELD per-class recall (uniform prior)
          meldlike all three together
Policies: U ungated, R relabel, A abstain (constant score, as in the paper),
          H history fallback (track popularity estimated from logged random exposures on L),
          W down-weight; plus B, an emotion-free history ranker for every input.

Usage: python experiments/synthetic_extended.py {A|B|fit}
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.recommender import LinUCB  # noqa: E402

SEEDS = tuple(range(3000, 3100))
POLICIES = ('ungated', 'relabel', 'abstain', 'history', 'downweight', 'base')
MELD_PRIOR = np.array([0.182, 0.094, 0.156, 0.568])  # four-class MELD test shares (happy, sad, angry, neutral)
TARGETS = {  # MELD four-class test, temperature-scaled branches: per-class recall and predicted-Neutral share
    'text': dict(recall=[0.473, 0.130, 0.472, 0.904], pred_neutral=0.684),
    'speech': dict(recall=[0.047, 0.000, 0.310, 0.917], pred_neutral=0.850),
}
SYM_NOISE = {'low': (.5, .5), 'high': (1.5, 1.5), 'asymmetric': (1.40, 1.90)}
HISTORY = 2000


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def branch_logits(truth, rng, spec):
    """spec = dict(mu=[4], bias=float, sd=float)."""
    mu = np.asarray(spec['mu'])
    z = np.zeros((len(truth), 4))
    z[np.arange(len(truth)), truth] = mu[truth]
    z[:, 3] += spec['bias']
    return z + spec['sd'] * rng.normal(size=z.shape)


def fit_class_noise(branch, sd, n=40000, seed=9999):
    """Fit per-class signal strengths and a Neutral bias so that branch recall per class and the
    predicted-Neutral share match MELD. Separate seed, as in the original noise calibration."""
    rng = np.random.default_rng(seed)
    truth = rng.choice(4, size=n, p=MELD_PRIOR)
    eps = rng.normal(size=(n, 4))
    tgt = TARGETS[branch]

    def stats_for(x):
        spec = dict(mu=x[:4], bias=x[4], sd=sd)
        z = np.zeros((n, 4)); z[np.arange(n), truth] = np.asarray(spec['mu'])[truth]; z[:, 3] += spec['bias']
        z = z + sd * eps
        pred = z.argmax(1)
        rec = [float((pred[truth == c] == c).mean()) for c in range(4)]
        return rec, float((pred == 3).mean())

    def loss(x):
        rec, pn = stats_for(x)
        return sum((a - b) ** 2 for a, b in zip(rec, tgt['recall'])) + (pn - tgt['pred_neutral']) ** 2

    best = None
    for start in ([2, 2, 2, 2, 0.5], [1, 0, 1, 2, 1.5], [0, -1, 1, 1, 2.5]):
        r = optimize.minimize(loss, np.array(start, float), method='Nelder-Mead',
                              options=dict(maxiter=4000, xatol=1e-3, fatol=1e-7))
        if best is None or r.fun < best.fun:
            best = r
    rec, pn = stats_for(best.x)
    return dict(mu=best.x[:4].tolist(), bias=float(best.x[4]), sd=sd, achieved_recall=rec,
                achieved_pred_neutral=pn, target=tgt, loss=float(best.fun))


def generate(seed, pref_sd, branches, prior=None, middle=False, n=1000):
    rng = np.random.default_rng(seed)
    genres = np.repeat(np.arange(4), 20)
    conc = [np.eye(4)[g] * 3.5 + .5 for g in range(4)]
    if middle:
        conc[3] = np.array([3.0, 3.0, 3.0, 4.0])
    affinities = np.array([rng.dirichlet(conc[g]) for g in genres])
    truth = rng.choice(4, size=n, p=prior) if prior is not None else rng.integers(4, size=n)
    probs = [softmax(branch_logits(truth, rng, spec)) for spec in branches]
    preferences = pref_sd * rng.normal(size=4)
    utility = affinities[:, truth].T + preferences[genres][None, :] - 0.5
    completion = 0.1 + 0.8 / (1 + np.exp(-2 * utility))
    uniforms = rng.random(size=(n, len(genres)))
    # Logged history for the emotion-free fallback: random exposures, independent stream.
    h = np.random.default_rng(seed + 10 ** 6)
    ht = h.choice(4, size=HISTORY, p=prior) if prior is not None else h.integers(4, size=HISTORY)
    hi = h.integers(len(genres), size=HISTORY)
    hu = affinities[hi, ht] + preferences[genres[hi]] - 0.5
    hc = h.random(HISTORY) < 0.1 + 0.8 / (1 + np.exp(-2 * hu))
    shows = np.bincount(hi, minlength=len(genres)); wins = np.bincount(hi, weights=hc, minlength=len(genres))
    popularity = (wins + 1) / (shows + 2)
    return dict(affinities=affinities, genres=genres, truth=truth, branches=probs, completion=completion,
                uniforms=uniforms, popularity=popularity)


def infer(branches, fusion):
    p, s = branches
    m, n = p.max(1), s.max(1)
    a, b = p.argmax(1), s.argmax(1)
    if fusion == 'text':
        return a, m, p
    same = a == b
    return (np.where(same | (m > n), a, b), np.where(same, np.maximum(m, n), (m + n) / 2),
            (m[:, None] * p + n[:, None] * s) / (m + n)[:, None])


def evaluate(d, fusion, handling, bandit, threshold=.6):
    affinities, genres, truth, completion, uniforms = (d[k] for k in ('affinities', 'genres', 'truth', 'completion', 'uniforms'))
    labels, confidence, q = infer(d['branches'], fusion)
    low = confidence < threshold
    emitted = np.where(low, 3, labels) if handling == 'relabel' else labels
    scores = affinities[:, emitted].T.copy()
    context = np.column_stack((np.eye(4)[emitted], confidence, np.ones(len(truth))))
    if handling == 'abstain':
        scores[low] = .25
        context[low, :4] = 0
    elif handling == 'history':
        scores[low] = d['popularity']
        context[low, :4] = 0
    elif handling == 'base':
        scores[:] = d['popularity']
        context = np.column_stack((np.zeros((len(truth), 4)), np.zeros(len(truth)), np.ones(len(truth))))
    elif handling == 'downweight':
        scores = q @ affinities.T
        context = np.column_stack((q, q.max(1), np.ones(len(truth))))
    lists = np.stack([np.flatnonzero(genres == g)[np.argsort(-scores[:, genres == g], axis=1, kind='stable')[:, :10]]
                      for g in range(4)], axis=1)
    list_scores = np.take_along_axis(scores[:, None, :], lists, axis=2).mean(2)
    chosen = list_scores.argmax(1)
    if bandit:
        actions = tuple(str(i) for i in range(4))
        policy = LinUCB(actions, dimension=6, exploration=.5, decay=0)
        for t, x in enumerate(context):
            chosen[t] = int(policy.select(x, actions))
            first = lists[t, chosen[t], 0]
            policy.update(str(chosen[t]), x, 1.0 if uniforms[t, first] < completion[t, first] else -1.0)
    rows = np.arange(len(truth))
    playlists = lists[rows, chosen]
    discount = 1 / np.log2(np.arange(2, 12))
    ideal = np.sort(completion, axis=1)[:, -10:][:, ::-1] @ discount
    return dict(ndcg=float(np.mean((np.take_along_axis(completion, playlists, axis=1) @ discount) / ideal)),
                accuracy=float(np.mean(emitted == truth)) if handling in ('relabel', 'ungated') else None,
                low_share=float(low.mean()),
                corr_low=float(np.mean(labels[low] == truth[low])) if low.any() else None,
                neutral_low=float(np.mean(truth[low] == 3)) if low.any() else None)


BOOT = np.random.default_rng(0).integers(0, len(SEEDS), (10000, len(SEEDS)))


def summarize(diff):
    a = np.asarray(diff)
    n = len(a)
    boot = BOOT if n == len(SEEDS) else np.random.default_rng(0).integers(0, n, (10000, n))
    se = a.std(ddof=1) / np.sqrt(n)
    tq = stats.t.ppf(.975, n - 1)
    p = float(2 * stats.t.sf(abs(a.mean() / se), n - 1)) if se > 0 else 0.0
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), n=n,
                boot_ci=np.quantile(a[boot].mean(1), [.025, .975], method='linear').tolist(),
                t_ci=[float(a.mean() - tq * se), float(a.mean() + tq * se)], p_t=p,
                positive=int((a > 0).sum()), negative=int((a < 0).sum()))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * ps[i]); adj[i] = min(1.0, running)
    return adj.tolist()


CONTRASTS = [('downweight', 'relabel'), ('ungated', 'relabel'), ('downweight', 'ungated'),
             ('history', 'relabel'), ('history', 'abstain'), ('history', 'ungated'), ('base', 'ungated')]


def run(setting_iter, label):
    records = []
    for setting, pref, seed in setting_iter:
        d = generate(seed, pref, **setting['gen'])
        for fusion, handling, bandit in itertools.product(('rescaled', 'text'), POLICIES, (False, True)):
            records.append(dict(setting=setting['name'], pref=pref, seed=seed, fusion=fusion, handling=handling,
                                bandit=bandit, **evaluate(d, fusion, handling, bandit)))
        if seed == SEEDS[-1]:
            print(label, setting['name'], pref, 'done', flush=True)
    index = {(r['setting'], r['pref'], r['fusion'], r['bandit'], r['handling'], r['seed']): r for r in records}
    cells = sorted({(r['setting'], r['pref'], r['fusion'], r['bandit']) for r in records})
    contrasts = []
    for cell in cells:
        for a, b in CONTRASTS:
            diff = [index[cell + (a, s)]['ndcg'] - index[cell + (b, s)]['ndcg'] for s in SEEDS]
            contrasts.append(dict(setting=cell[0], pref=cell[1], fusion=cell[2], bandit=cell[3], left=a, right=b,
                                  **summarize(diff)))
    # Holm adjustment within each family of 24 (or per-setting) W-R comparisons
    for fam in {(c['setting'], c['left'], c['right']) for c in contrasts}:
        members = [c for c in contrasts if (c['setting'], c['left'], c['right']) == fam]
        for c, p in zip(members, holm([m['p_t'] for m in members])):
            c['p_holm_within_setting'] = p
    cond = []
    for cell in cells:
        if cell[3]:
            continue
        rs = [index[cell + ('relabel', s)] for s in SEEDS]; us = [index[cell + ('ungated', s)] for s in SEEDS]
        cond.append(dict(setting=cell[0], pref=cell[1], fusion=cell[2],
                         low_share=float(np.mean([r['low_share'] for r in rs])),
                         corr_low=float(np.nanmean([np.nan if r['corr_low'] is None else r['corr_low'] for r in rs])),
                         neutral_low=float(np.nanmean([np.nan if r['neutral_low'] is None else r['neutral_low'] for r in rs])),
                         acc_ungated=float(np.mean([u['accuracy'] for u in us])),
                         acc_relabel=float(np.mean([r['accuracy'] for r in rs]))))
    means = []
    for cell in cells:
        for h in POLICIES:
            v = [index[cell + (h, s)]['ndcg'] for s in SEEDS]
            means.append(dict(setting=cell[0], pref=cell[1], fusion=cell[2], bandit=cell[3], handling=h,
                              mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / np.sqrt(len(v)))))
    return dict(seeds=list(SEEDS), contrasts=contrasts, condition=cond, means=means)


def original_t_intervals():
    """t intervals for the original ten-seed prespecified W-R contrasts (deterministic and LinUCB)."""
    j = json.loads((ROOT / 'results/controlled_study_v2.json').read_text())
    idx = {(r['noise'], r['preference_sd'], r['fusion'], r['bandit'], r['handling'], r['seed']): r['metrics']['ndcg_at_10']
           for r in j['runs']}
    seeds = sorted({r['seed'] for r in j['runs']})
    out = []
    for noise, pref, fusion, bandit in itertools.product(('low', 'high', 'asymmetric'), (0.0, .5), ('rescaled', 'text'), (False, True)):
        diff = np.array([idx[noise, pref, fusion, bandit, 'downweight', s] - idx[noise, pref, fusion, bandit, 'relabel', s] for s in seeds])
        se = diff.std(ddof=1) / np.sqrt(len(diff)); tq = stats.t.ppf(.975, len(diff) - 1)
        out.append(dict(noise=noise, pref=pref, fusion=fusion, bandit=bandit, mean=float(diff.mean()),
                        t_ci=[float(diff.mean() - tq * se), float(diff.mean() + tq * se)],
                        p_t=float(2 * stats.t.sf(abs(diff.mean() / se), len(diff) - 1)) if se > 0 else 0.0))
    for c, p in zip(out, holm([o['p_t'] for o in out])):
        c['p_holm'] = p
    return out


def main(part):
    if part == 'fit':
        fits = {b: fit_class_noise(b, sd) for b, sd in (('text', 1.40), ('speech', 1.90))}
        (ROOT / 'results/class_noise_fit.json').write_text(json.dumps(fits, indent=2) + '\n')
        print(json.dumps(fits, indent=1))
        return
    if part == 'A':
        settings = [dict(name=k, gen=dict(branches=[dict(mu=[2] * 4, bias=0, sd=v[0]), dict(mu=[2] * 4, bias=0, sd=v[1])]))
                    for k, v in SYM_NOISE.items()]
        res = run(((s, p, seed) for s in settings for p in (0.0, .5) for seed in SEEDS), 'A')
        res['original_ten_seed_t_intervals'] = original_t_intervals()
        out = ROOT / 'results/synthetic_extended_A.json'
    else:
        fits = json.loads((ROOT / 'results/class_noise_fit.json').read_text())
        asym = [dict(mu=[2] * 4, bias=0, sd=1.40), dict(mu=[2] * 4, bias=0, sd=1.90)]
        cls = [dict(mu=fits[b]['mu'], bias=fits[b]['bias'], sd=fits[b]['sd']) for b in ('text', 'speech')]
        settings = [dict(name='middle', gen=dict(branches=asym, middle=True)),
                    dict(name='prior', gen=dict(branches=asym, prior=MELD_PRIOR)),
                    dict(name='classnoise', gen=dict(branches=cls)),
                    dict(name='meldlike', gen=dict(branches=cls, prior=MELD_PRIOR, middle=True))]
        res = run(((s, p, seed) for s in settings for p in (0.0, .5) for seed in SEEDS), 'B')
        res['class_noise_fit'] = fits
        out = ROOT / 'results/synthetic_extended_B.json'
    res['status'] = 'exploratory; not prespecified'
    out.write_text(json.dumps(res, indent=1) + '\n')
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1])
