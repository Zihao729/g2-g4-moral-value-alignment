"""Compare the existing top-entropy synthetic 500 plus the same real AL 500.

The real AL half is the first 500 newly acquired rows in the frozen seed-101
uncertainty order. Selection uses only training-side data and the initial BERT.
"""
import argparse
import gc
import json
import os
from collections import Counter
from pathlib import Path

from g4.common import ROOT, config, digest, read_json, read_rows, sha256, write_json, write_rows
from g4.metrics import scores
from experiments.distribution_synthesis_v3 import training as shared
from . import pipeline as source


HERE = Path(__file__).resolve().parent
OUT = source.OUT/'uncertain500_plus_realAL500'
PURE = source.OUT/'pure_synthetic500/training'
REAL_SELECTION = ROOT/'outputs/main/selection/s101_uncertainty_2000.json'
REAL_INITIAL = ROOT/'outputs/main/queries/s101_shared.json'
REAL_QUERIES = ROOT/'outputs/main/queries/s101_uncertainty.json'
METHODS = source.METHODS


def arm_name(method):
    return f'{method}_uncertain500_realAL500'


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    selection = read_json(source.OUT/'selection.json')
    assert selection['subset_size'] == 500
    real_order = read_json(REAL_SELECTION)['ids']
    initial_ids = set(read_json(REAL_INITIAL)['known'])
    assert len(real_order) == len(set(real_order)) == 2000
    assert set(real_order[:1000]) == initial_ids
    al_ids = real_order[1000:1500]
    assert len(al_ids) == len(set(al_ids)) == 500 and initial_ids.isdisjoint(al_ids)
    real_by_id = {r['id']: r for r in read_rows(source.OLD_TRAIN)
                  if r['source_type'] == 'real_active_learning'}
    assert len(real_by_id) == 1000 and set(al_ids) <= set(real_by_id)
    known = read_json(REAL_QUERIES)['known']
    assert all(known[rid] == real_by_id[rid]['label'] for rid in al_ids)
    real = [real_by_id[rid] for rid in al_ids]
    cfg = config(ROOT/'configs/main.json')
    report = {'state': 'prepared', 'real_al_selection': 'First 500 of the 1,000 newly acquired real AL rows, in the frozen uncertainty order.',
              'real_al_ids_sha256': digest(al_ids), 'real_al_labels': dict(Counter(r['label'] for r in real)),
              'same_real_al_for_both_methods': True, 'arms': {},
              'limitations': ['One training seed (101).', 'The real AL reference library helped generate both synthetic pools.',
                              'The dev and test sets have been reused in earlier project experiments.']}
    for method in METHODS:
        pure_path = PURE/f'{method}_uncertain_synthetic500/training.jsonl'
        synthetic = read_rows(pure_path)
        assert len(synthetic) == len({r['id'] for r in synthetic}) == 500
        scored = read_rows(source.OUT/f'{method}_scores.jsonl')
        selected = {r['id'] for r in sorted(scored, key=lambda r: (-r['entropy_bits'], r['id']))[:500]}
        assert {r['id'] for r in synthetic} == selected
        rows = synthetic + real
        label_counts = shared.validate(rows, 1000)
        assert not {r['id'] for r in synthetic} & set(al_ids)
        rows.sort(key=lambda r: digest(['mixed500_order', 101, r['id']]))
        arm = arm_name(method)
        dest = OUT/'training'/arm
        dest.mkdir(parents=True, exist_ok=True)
        if (dest/'protocol.json').exists():
            shared.verify(dest)
            report['arms'][arm] = {'state': 'already_prepared', 'rows': 1000, 'labels': label_counts}
            continue
        write_rows(dest/'training.jsonl', rows)
        inputs = [source.OUT/'selection.json', source.OUT/f'{method}_scores.jsonl', pure_path,
                  source.OLD_TRAIN, REAL_SELECTION, REAL_INITIAL, REAL_QUERIES]
        code = [Path(__file__), HERE/'mixed500_interactive.sbatch', Path(shared.__file__)] + [
            ROOT/'g4'/name for name in ('models.py','common.py','metrics.py','interruption.py')]
        protocol = {'arm': arm, 'created_utc': shared.now(),
                    'dataset_sha256': sha256(dest/'training.jsonl'),
                    'sources_sha256': {str(p): sha256(p) for p in inputs},
                    'code_sha256': {str(p): sha256(p) for p in code},
                    'model': cfg['model'], 'seed': 101, 'student_rows': 1000,
                    'label_counts': label_counts,
                    'source_counts': dict(Counter(r['source_type'] for r in rows)),
                    'class_weights': {0: 1., 1: 1.},
                    'loss': 'Ordinary mean cross entropy; no reweighting or resampling.',
                    'fresh_initialization': True,
                    'evaluation': 'Same frozen dev2000 and test8022, threshold0.5.',
                    'max_fits': 1,
                    'selection': 'Top-500 initial BERT entropy from one synthetic pool; common real AL500 is the first half of the acquired real AL tranche.',
                    'limitations': report['limitations']}
        write_json(dest/'protocol.json', protocol)
        shared.status(dest, 'ready', rows=1000, labels=label_counts)
        shared.verify(dest)
        report['arms'][arm] = {'state': 'ready', 'rows': 1000, 'labels': label_counts,
                               'source_counts': protocol['source_counts']}
    write_json(OUT/'preparation.json', report)
    return report


def train_method(method):
    assert method in METHODS and os.environ.get('SLURM_JOB_ID')
    prepare()
    arm = arm_name(method)
    dest = OUT/'training'/arm
    fit = shared.train(arm, OUT)
    result_path = dest/'test_result.json'
    if result_path.exists():
        return read_json(result_path)
    from g4.models import load_model
    prepared = Path(config(ROOT/'configs/main.json')['prepared'])
    manifest = read_json(prepared/'manifest.json')
    for name in ('test.jsonl','private/test_labels.json'):
        assert sha256(prepared/name) == manifest['files'][name]
    test = read_rows(prepared/'test.jsonl')
    truth = read_json(prepared/'private/test_labels.json')
    assert len(test) == len(truth) == 8022
    model = load_model(fit['model_path'], 'cuda')
    p = model.predict(test)
    predictions = sorted([{'id': row['id'], 'group': row['group'], 'y': truth[row['id']], 'p': float(q)}
                          for row,q in zip(test,p)], key=lambda r: r['id'])
    write_rows(dest/'test_predictions.jsonl', predictions)
    test_metrics = scores([r['y'] for r in predictions], [r['p'] for r in predictions])
    result = {'state': 'complete', 'arm': arm, 'job_id': os.environ['SLURM_JOB_ID'],
              'dev_metrics': fit['dev_metrics'], 'test_metrics': test_metrics,
              'fit_sha256': sha256(dest/'result.json'),
              'predictions_sha256': sha256(dest/'test_predictions.jsonl')}
    write_json(result_path, result)
    print(json.dumps({'arm': arm, 'dev_accuracy': fit['dev_metrics']['accuracy'],
                      'test_accuracy': test_metrics['accuracy']}), flush=True)
    del model
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    return result


def analyze():
    preparation = read_json(OUT/'preparation.json')
    results = {}
    for method in METHODS:
        arm = arm_name(method)
        path = OUT/'training'/arm/'test_result.json'
        if not path.exists():
            raise ValueError(f'Missing completed result: {arm}')
        mixed = read_json(path)
        pure = read_json(PURE/f'{method}_uncertain_synthetic500/test_result.json')
        results[method] = {'mixed': mixed, 'pure_synthetic500': pure,
                           'mixed_minus_pure_test_pp': 100*(mixed['test_metrics']['accuracy']-pure['test_metrics']['accuracy'])}
    report = {'state': 'complete', 'preparation_sha256': sha256(OUT/'preparation.json'),
              'real_al_ids_sha256': preparation['real_al_ids_sha256'],
              'methods': results, 'limitations': preparation['limitations']}
    write_json(OUT/'comparison.json', report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('prepare','train','analyze'))
    parser.add_argument('--method', choices=METHODS)
    args = parser.parse_args()
    if args.stage == 'prepare':
        print(json.dumps(prepare(), ensure_ascii=False))
    elif args.stage == 'train':
        if not args.method:
            parser.error('--method is required for train')
        train_method(args.method)
    else:
        print(json.dumps(analyze(), ensure_ascii=False))


if __name__ == '__main__':
    main()
