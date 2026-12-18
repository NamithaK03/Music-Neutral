"""Train an EmoBERTa-style text recognizer on the MELD TRAINING split only, then predict dev and test.

Why: the released EmoBERTa checkpoints (tae898/emoberta-*) were trained on MELD and IEMOCAP without
a documented split, and on MELD test they reach a seven-class weighted F1 of about 0.80, against 0.635
published for the same no-context setting. They have very likely seen the evaluation data, so they
cannot be used for a held-out analysis. This script reproduces the no-context EmoBERTa recipe
(RoBERTa, single utterance) with training data restricted to MELD train.

Colab (GPU runtime, about 15-25 min on a T4):
    python experiments/roberta_meld_train.py --meld-dir /content/MELD --model roberta-base

Writes results/roberta_meld_train_only_predictions.csv with the same columns as the EmoBERTa run:
split, dialogue_id, utterance_id, true_label_7, probs_7. The epoch is chosen by development weighted F1.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LABELS = ['neutral', 'joy', 'surprise', 'anger', 'sadness', 'disgust', 'fear']


def read(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        return list(csv.DictReader(f))


def weighted_f1(y, p, k=7):
    f, w = [], []
    for c in range(k):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        f.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0); w.append(np.sum(y == c))
    return float(np.average(f, weights=w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--meld-dir', required=True)
    ap.add_argument('--model', default='roberta-base')
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev_ = 'cuda' if torch.cuda.is_available() else 'cpu'
    d = Path(args.meld_dir)
    data = {s: read(d / f'{s}_sent_emo.csv') for s in ('train', 'dev', 'test')}
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=7).to(dev_)

    def batches(rows, shuffle):
        idx = np.random.permutation(len(rows)) if shuffle else np.arange(len(rows))
        for i in range(0, len(rows), args.batch):
            part = [rows[j] for j in idx[i:i + args.batch]]
            enc = tok([r['Utterance'] for r in part], padding=True, truncation=True, max_length=128, return_tensors='pt')
            yield {k: v.to(dev_) for k, v in enc.items()}, torch.tensor([LABELS.index(r['Emotion']) for r in part]).to(dev_)

    def predict(rows):
        model.eval(); out = []
        with torch.no_grad():
            for enc, _ in batches(rows, False):
                with torch.autocast(device_type='cuda', enabled=dev_ == 'cuda'):
                    out.append(torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
        return np.concatenate(out)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(data['train']) + args.batch - 1) // args.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=dev_ == 'cuda')
    best, best_state = -1.0, None
    y_dev = np.array([LABELS.index(r['Emotion']) for r in data['dev']])
    for epoch in range(args.epochs):
        model.train()
        for enc, y in batches(data['train'], True):
            with torch.autocast(device_type='cuda', enabled=dev_ == 'cuda'):
                loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        wf1 = weighted_f1(y_dev, predict(data['dev']).argmax(1))
        print(f'epoch {epoch + 1}: dev weighted F1 = {wf1:.4f}', flush=True)
        if wf1 > best:
            best = wf1; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    out_rows = []
    for split in ('dev', 'test'):
        probs = predict(data[split])
        y = np.array([LABELS.index(r['Emotion']) for r in data[split]])
        print(f'{split}: accuracy = {(probs.argmax(1) == y).mean():.4f}, weighted F1 = {weighted_f1(y, probs.argmax(1)):.4f}')
        for r, p in zip(data[split], probs):
            out_rows.append(dict(split=split, dialogue_id=r['Dialogue_ID'], utterance_id=r['Utterance_ID'],
                                 true_label_7=r['Emotion'], probs_7=json.dumps({k: float(v) for k, v in zip(LABELS, p)})))
    (ROOT / 'results').mkdir(exist_ok=True)
    path = ROOT / 'results/roberta_meld_train_only_predictions.csv'
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
    print('wrote', path, '| model', args.model, '| best dev weighted F1', round(best, 4))


if __name__ == '__main__':
    main()
