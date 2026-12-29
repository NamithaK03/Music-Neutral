"""Re-run the experiments from scratch and compare the new outputs with the saved results.

Each step runs in a temporary copy of the repository with its output deleted first, so nothing
is read from the saved file it is compared with, and the saved results here are never changed.

    python reproduce.py synthetic      # all synthetic experiments; no external data (about 10 min)
    python reproduce.py analyses       # MELD and synthetic analyses from the saved prediction files (about 2 min)
    python reproduce.py meld --meld-dir DIR --label-pickle F --text-features F
                             --speech-features F --text-weights F --speech-weights F
                                       # regenerate MELD checkpoint predictions (needs MELD data, see REPRODUCE.md)
    python reproduce.py all            # synthetic + analyses

Floating-point values are compared with a relative tolerance of 1e-9; the run metadata
(start and finish times, Python and NumPy versions) is not compared.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOL = 1e-9
IGNORE_KEYS = {'started_utc', 'finished_utc', 'python', 'numpy'}

# (description, command, outputs that are deleted before the run and compared after it)
SYNTHETIC = [
    ('Preliminary controlled experiment (24 conditions x 10 seeds)',
     [sys.executable, '-m', 'sonar.controlled_study'], ['results/controlled_study.json']),
    ('Main controlled experiment (96 conditions x 10 seeds + 1,200 threshold-sweep runs)',
     [sys.executable, 'experiments/controlled_study_v2.py'],
     ['results/controlled_study_v2.json', 'results/controlled_study_v2.started.json']),
    ('Synthetic replay of the substitution condition',
     [sys.executable, 'experiments/synthetic_substitution_condition.py'],
     ['results/synthetic_substitution_condition.json']),
    ('Class-dependent noise fitted to MELD per-class recall',
     [sys.executable, 'experiments/synthetic_extended.py', 'fit'], ['results/class_noise_fit.json']),
    ('Generator variants (100 seeds)',
     [sys.executable, 'experiments/synthetic_extended.py', 'B'], ['results/synthetic_extended_B.json']),
    ('100-seed replication with history fallback',
     [sys.executable, 'experiments/synthetic_extended.py', 'A'], ['results/synthetic_extended_A.json']),
    ('Legacy simulator (seeds 142-146)',
     [sys.executable, '-m', 'sonar', 'simulate', '--seed', '142'], ['results/simulation.json']),
    ('Legacy simulator, tuned on validation seeds and tested on held-out seeds',
     [sys.executable, '-m', 'sonar', 'tune'], ['results/tuned_simulation.json']),
]
ANALYSES = [
    ('MELD substitution condition (54 split-rule-threshold rows)',
     [sys.executable, 'experiments/meld_substitution_condition.py'], ['results/meld_substitution_condition.json']),
    ('MELD unequal costs, class-wise calibration, alternative label mappings',
     [sys.executable, 'experiments/meld_extended_analyses.py'], ['results/meld_extended_analyses.json']),
    ('RoBERTa (MELD train only): every MELD analysis',
     [sys.executable, 'experiments/text_recognizer_analysis.py',
      'roberta_meld_train_only_predictions.csv', 'roberta_analysis.json'], ['results/roberta_analysis.json']),
    ('Dialogue-bootstrap intervals for the MELD effects',
     [sys.executable, 'experiments/meld_cluster_bootstrap.py'], ['results/meld_cluster_bootstrap.json']),
    ('Controlled-study contrasts and intervals',
     [sys.executable, 'report_controlled_v2.py'],
     ['results/controlled_v2_all_cells.csv', 'results/controlled_v2_all_contrasts.csv',
      'results/controlled_original_paired_intervals.json']),
]


def copy_repo(dest):
    def ignore(_, names):
        return [n for n in names if n in {'.git', '__pycache__', 'figures', 'tables', 'supplement', '.venv'}]
    shutil.copytree(ROOT, dest, ignore=ignore)


def number(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def same(a, b, path, problems):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            problems.append(f'{path}: different keys')
            return
        for k in a:
            if k not in IGNORE_KEYS:
                same(a[k], b[k], f'{path}/{k}', problems)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            problems.append(f'{path}: length {len(a)} vs {len(b)}')
            return
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f'{path}[{i}]', problems)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if abs(a - b) > TOL * max(1.0, abs(b)):
            problems.append(f'{path}: {a!r} vs {b!r}')
    elif isinstance(a, str) and isinstance(b, str) and a[:1] in '[{' and a != b:
        try:
            same(json.loads(a), json.loads(b), path, problems)
        except json.JSONDecodeError:
            problems.append(f'{path}: {a[:40]!r} vs {b[:40]!r}')
    elif isinstance(a, str) and isinstance(b, str) and number(a) is not None and number(b) is not None:
        same(number(a), number(b), path, problems)
    elif a != b:
        problems.append(f'{path}: {str(a)[:40]!r} vs {str(b)[:40]!r}')


def compare(new, saved):
    problems = []
    if new.suffix == '.json':
        same(json.loads(new.read_text()), json.loads(saved.read_text()), new.name, problems)
    elif new.suffix == '.csv':
        with open(new, newline='', encoding='utf-8') as f1, open(saved, newline='', encoding='utf-8') as f2:
            same(list(csv.reader(f1)), list(csv.reader(f2)), new.name, problems)
    else:
        if new.read_bytes() != saved.read_bytes():
            problems.append(f'{new.name}: bytes differ')
    return problems


def run_steps(steps, work):
    failures = 0
    env = dict(os.environ, PYTHONPATH=str(work))
    for title, cmd, outputs in steps:
        for out in outputs:
            (work / out).unlink(missing_ok=True)
        start = time.time()
        proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
        took = time.time() - start
        if proc.returncode:
            print(f'FAIL  {title}: exit {proc.returncode}\n{proc.stderr[-2000:]}')
            failures += 1
            continue
        problems = []
        for out in outputs:
            if out.endswith('.started.json'):
                continue  # start record: timestamps only
            problems += compare(work / out, ROOT / out)
        status = 'OK  ' if not problems else 'DIFF'
        failures += bool(problems)
        print(f'{status}  {title}  ({took:.0f} s)  ' + ', '.join(o for o in outputs if not o.endswith('.started.json')))
        for p in problems[:10]:
            print('        ' + p)
    return failures


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


MELD_INPUTS = {  # argument -> where the saved result records the SHA-256 of that input
    'label_pickle': ('models', 'source_label_map_sha256'),
    'text_features': ('models', 'text', 'hidden_features_sha256'),
    'speech_features': ('models', 'speech', 'hidden_features_sha256'),
    'text_weights': ('models', 'text', 'checkpoint_sha256'),
    'speech_weights': ('models', 'speech', 'checkpoint_sha256'),
}


def meld(args, work):
    """Regenerate the released-checkpoint predictions from the MELD distribution."""
    saved = json.loads((ROOT / 'results/meld_checkpoint_complete_train.json').read_text())
    for name, keys in MELD_INPUTS.items():
        expected = saved
        for k in keys:
            expected = expected[k]
        got = sha256(getattr(args, name))
        print(f"{'OK  ' if got == expected else 'DIFF'}  input {name}: SHA-256 {got[:16]}...")
        if got != expected:
            return 1
    m = Path(args.meld_dir)
    cmd = [sys.executable, '-m', 'sonar', 'evaluate-meld-checkpoints',
           '--train-csv', str(m / 'train_sent_emo.csv'), '--dev-csv', str(m / 'dev_sent_emo.csv'),
           '--test-csv', str(m / 'test_sent_emo.csv'),
           '--label-pickle', str(args.label_pickle),
           '--text-features', str(args.text_features), '--speech-features', str(args.speech_features),
           '--text-weights', str(args.text_weights), '--speech-weights', str(args.speech_weights),
           '--output', 'results/meld_checkpoint_complete_train.json',
           '--predictions', 'results/meld_checkpoint_complete_train_predictions.csv']
    return run_steps([('MELD released checkpoints: inference on train/dev/test, temperature fitted on dev', cmd,
                       ['results/meld_checkpoint_complete_train.json',
                        'results/meld_checkpoint_complete_train_predictions.csv'])], work)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['synthetic', 'analyses', 'meld', 'all'])
    ap.add_argument('--meld-dir', help='folder with train_sent_emo.csv, dev_sent_emo.csv, test_sent_emo.csv')
    for name in MELD_INPUTS:
        ap.add_argument('--' + name.replace('_', '-'), help='released MELD file (see REPRODUCE.md)')
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / 'repo'
        copy_repo(work)
        print(f'Working copy: {work}\n')
        failures = 0
        if args.stage in ('synthetic', 'all'):
            failures += run_steps(SYNTHETIC, work)
        if args.stage in ('analyses', 'all'):
            failures += run_steps(ANALYSES, work)
        if args.stage == 'meld':
            if not args.meld_dir or not all(getattr(args, n) for n in MELD_INPUTS):
                ap.error('meld needs --meld-dir and the five released files (see REPRODUCE.md)')
            failures += meld(args, work)
    print('\nAll outputs match the saved results.' if not failures else f'\n{failures} step(s) did not match.')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
