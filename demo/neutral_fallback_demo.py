"""Demonstration of the reference pipeline and of the development-set substitution check.

Runs offline from files in results/ (no dataset download):
  1. takes three MELD test utterances (saved, temperature-scaled text and speech probabilities),
  2. applies text-only and rescaled inference,
  3. shows what each confidence-handling policy does with them in a synthetic 80-track catalog,
  4. runs the substitution check of Equation (1)/(2) on the MELD development split,
     for accuracy and for a mood-congruence utility, and prints the break-even delta.

Usage: python demo/neutral_fallback_demo.py [--pause SECONDS]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
sys.path.insert(0, str(ROOT))
import synthetic_extended as syn  # noqa: E402
import meld_extended_analyses as ma  # noqa: E402

C4 = ['happy', 'sad', 'angry', 'neutral']
GENRE = ['upbeat pop', 'ballads', 'heavy rock', 'ambient']
PAUSE = 0.0


def say(text=''):
    print(text, flush=True)
    if PAUSE:
        time.sleep(PAUSE)


def rows(split):
    out = []
    for r in csv.DictReader(open(ROOT / 'results/meld_checkpoint_predictions.csv', encoding='utf-8')):
        if r['split'] == split and r['true_label_4']:
            out.append(dict(y=C4.index(r['true_label_4']), pt=np.array(json.loads(r['text_probs_4_calibrated'])),
                            ps=np.array(json.loads(r['speech_probs_4_calibrated'])), id=f"{r['dialogue_id']}/{r['utterance_id']}"))
    return out


def fmt(p):
    return '  '.join(f'{c[:3]} {v:.2f}' for c, v in zip(C4, p))


def main():
    global PAUSE
    ap = argparse.ArgumentParser(); ap.add_argument('--pause', type=float, default=0.0)
    PAUSE = ap.parse_args().pause
    say('=' * 72)
    say('Neutral relabeling of uncertain emotion predictions: demonstration')
    say('=' * 72)
    test = rows('test')
    pick = []
    for cond in (lambda r: r['pt'].max() >= 0.8 and r['pt'].argmax() == r['y'] and r['y'] == 0,
                 lambda r: r['pt'].max() < 0.5 and r['pt'].argmax() == r['y'] and r['y'] == 1,
                 lambda r: r['pt'].max() < 0.5 and r['pt'].argmax() != r['y'] and r['y'] == 3):
        pick.append(next(r for r in test if cond(r)))
    data = syn.generate(3000, 0.5, branches=[dict(mu=[2] * 4, bias=0, sd=1.4), dict(mu=[2] * 4, bias=0, sd=1.9)])
    aff, genres, pop = data['affinities'], data['genres'], data['popularity']
    say('\nStep 1. Three MELD test utterances (released checkpoints, temperature-scaled)')
    for k, r in enumerate(pick, 1):
        say(f'  [{k}] utterance {r["id"]}: true emotion = {C4[r["y"]]}')
        say(f'      text   p = {fmt(r["pt"])}')
        say(f'      speech p = {fmt(r["ps"])}')
    say('\nStep 2. Inference and confidence handling (threshold tau = 0.6)')
    for k, r in enumerate(pick, 1):
        for rule in ('text-only', 'rescaled'):
            lab, conf = ma.infer(r['pt'][None], r['ps'][None], rule)
            lab, conf = int(lab[0]), float(conf[0])
            q = r['pt'] if rule == 'text-only' else (r['pt'].max() * r['pt'] + r['ps'].max() * r['ps']) / (r['pt'].max() + r['ps'].max())
            low = conf < 0.6
            scores = {'U ungated': aff[:, lab], 'R relabel': aff[:, 3] if low else aff[:, lab],
                      'H history fallback': pop if low else aff[:, lab], 'W down-weight': aff @ q}
            say(f'  [{k}] {rule:9s}: label = {C4[lab]:7s} confidence = {conf:.2f}  '
                f'{"LOW -> fallback applies" if low else "above threshold"}')
            for name, s in scores.items():
                top = [int(np.argmax([s[genres == g][np.argsort(-s[genres == g])[:10]].mean() for g in range(4)]))]
                emitted = ('Neutral' if (name.startswith('R') and low) else ('(none)' if name[0] in 'HW' else C4[lab]))
                say(f'        {name:18s} emitted label: {emitted:8s} -> genre list: {GENRE[top[0]]}')
    say('\nStep 3. The development-set check (MELD dev, four classes, text-only)')
    dev = rows('dev')
    y = np.array([r['y'] for r in dev]); pt = np.array([r['pt'] for r in dev]); ps = np.array([r['ps'] for r in dev])
    lab, conf = ma.infer(pt, ps, 'text-only')
    for tau in (0.4, 0.6, 0.8):
        low = conf < tau
        corr, neu = (lab[low] == y[low]).mean(), (y[low] == 3).mean()
        say(f'  tau = {tau}: share below threshold = {low.mean():.3f}; P(label correct | L) = {corr:.3f}; '
            f'P(true = Neutral | L) = {neu:.3f}')
        say(f'             accuracy change from relabeling = {low.mean():.3f} x ({neu:.3f} - {corr:.3f}) = {low.mean() * (neu - corr):+.3f}')
    low = conf < 0.6; rel = np.where(low, 3, lab)
    u0, u1 = ma.utility_matrix(delta=0.0), ma.utility_matrix(delta=1.0)
    d0 = u0[rel, y].mean() - u0[lab, y].mean(); d1 = u1[rel, y].mean() - u1[lab, y].mean()
    say('\n  With a mood-congruence utility (Neutral music for an emotional listener worth delta,')
    say('  valence-incongruent music penalized by 0.5), at tau = 0.6:')
    for delta in (0.25, 0.5, 0.75):
        say(f'    delta = {delta:.2f}: change in expected utility = {d0 + delta * (d1 - d0):+.4f}')
    say(f'    break-even delta = {-d0 / (d1 - d0):.2f}  (relabeling helps only above this value)')
    say('\nConclusion: check both quantities, with an explicit utility, on your own development data.')
    say('=' * 72)


if __name__ == '__main__':
    main()
