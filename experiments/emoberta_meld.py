"""Repeat the MELD substitution-condition analysis with a stronger text
recognizer (EmoBERTa; Kim and Vossen, 2021).

Requires:
    pip install torch transformers
    MELD dev_sent_emo.csv and test_sent_emo.csv from https://github.com/declare-lab/MELD (data/MELD/)

Usage:
    python experiments/emoberta_meld.py --meld-dir /path/to/MELD --model tae898/emoberta-large

Writes results/emoberta_meld_predictions.csv (seven-class probabilities per utterance) and
results/emoberta_condition.json (terms of the substitution identity for text-only inference
after four-class conditioning and dev-fitted temperature scaling, exactly as for the released checkpoints).
Note: the released EmoBERTa checkpoints were fine-tuned on MELD and IEMOCAP training data; they
classify single utterances without speaker names or context in their deployed form.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
C4 = ['happy', 'sad', 'angry', 'neutral']
MAP4 = {'joy': 0, 'sadness': 1, 'anger': 2, 'neutral': 3}
GRID = np.geomspace(0.25, 4.0, 201)


def temp_scale(p, t):
    z = np.log(np.clip(p, 1e-12, 1)) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--meld-dir', required=True)
    ap.add_argument('--model', default='tae898/emoberta-large')
    ap.add_argument('--batch', type=int, default=32)
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).eval()
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    out_rows, sets = [], {}
    for split, fname in (('dev', 'dev_sent_emo.csv'), ('test', 'test_sent_emo.csv')):
        rows = list(csv.DictReader(open(Path(args.meld_dir) / fname, encoding='utf-8')))
        probs = []
        for i in range(0, len(rows), args.batch):
            batch = [r['Utterance'] for r in rows[i:i + args.batch]]
            enc = tok(batch, padding=True, truncation=True, return_tensors='pt')
            with torch.no_grad():
                probs.append(torch.softmax(model(**enc).logits, -1).numpy())
        probs = np.concatenate(probs)
        for r, p in zip(rows, probs):
            out_rows.append(dict(split=split, dialogue_id=r['Dialogue_ID'], utterance_id=r['Utterance_ID'],
                                 true_label_7=r['Emotion'], probs_7=json.dumps({id2label[k]: float(v) for k, v in enumerate(p)})))
        keep = [j for j, r in enumerate(rows) if r['Emotion'] in MAP4]
        cols = [next(k for k, v in id2label.items() if v == name) for name in ('joy', 'sadness', 'anger', 'neutral')]
        p4 = probs[keep][:, cols]
        sets[split] = dict(y=np.array([MAP4[rows[j]['Emotion']] for j in keep]), p=p4 / p4.sum(1, keepdims=True))
    with open(ROOT / 'results/emoberta_meld_predictions.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader(); w.writerows(out_rows)
    y, p = sets['dev']['y'], sets['dev']['p']
    losses = [-np.mean(np.log(np.clip(temp_scale(p, t)[np.arange(len(y)), y], 1e-12, 1))) for t in GRID]
    temperature = float(GRID[int(np.argmin(losses))])
    result = dict(model=args.model, temperature=temperature, rows=[])
    for split in ('dev', 'test'):
        y, p = sets[split]['y'], temp_scale(sets[split]['p'], temperature)
        label, conf = p.argmax(1), p.max(1)
        for t in [round(x, 2) for x in np.arange(0.40, 0.8001, 0.05)]:
            low = conf < t
            rel = np.where(low, 3, label)
            result['rows'].append(dict(split=split, threshold=t, n=int(len(y)), low_share=float(low.mean()),
                p_correct_low=float((label[low] == y[low]).mean()) if low.any() else None,
                p_neutral_low=float((y[low] == 3).mean()) if low.any() else None,
                acc_ungated=float((label == y).mean()), acc_relabel=float((rel == y).mean())))
    (ROOT / 'results/emoberta_condition.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['rows'][:3], indent=1))


if __name__ == '__main__':
    main()
