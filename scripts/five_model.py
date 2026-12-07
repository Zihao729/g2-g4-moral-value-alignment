"""Five-fit, one-seed answer to the 70%-versus-full G4 question.

Reuses the verified 5%, random 10%, and uncertainty 10% fits. The only new
fits are uncertainty 70% (one acquisition from 10%) and full 100%.
"""
import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g4.common import ROOT, config, digest, event, process_lock, read_json, read_rows, sha256, write_json, write_rows
from g4.data import verify
from g4.engine import check_protocol, choose, run
from g4.interruption import TrainingInterrupted, check, install
from g4.metrics import paired_interval, scores
from g4.models import load_model, train_fit
from g4.oracle import LabelStore

SEED = 101
KEYS = ('s101_shared_1000', 's101_random_2000', 's101_uncertainty_2000',
        's101_uncertainty_14000', 's101_full_20000')
MARGIN = 0.01


def utc():
    return datetime.now(timezone.utc).isoformat()


def scope_root(cfg):
    return Path(cfg['run_dir']) / 'five_model_101'


def plan(cfg):
    scope = read_json(ROOT / 'configs/execution_scope.json')
    if scope['mode'] != 'five_model_answer' or scope['seeds'] != [SEED] or scope['target_models'] != 5:
        raise ValueError('Five-model execution scope is not authorized')
    if cfg['pool_size'] != 20000 or cfg['kind'] != 'formal' or cfg['model']['backend'] != 'bert':
        raise ValueError('Frozen formal BERT protocol differs')
    protocol = check_protocol(cfg)
    files = ('scripts/five_model.py', 'scripts/five_model_job.sh',
             'scripts/submit_five_model.py', 'configs/execution_scope.json')
    value = {'schema': 1, 'seed': SEED, 'protocol_identity': protocol['identity'],
             'keys': list(KEYS), 'margin': MARGIN, 'acquisition': 'one 10%-to-70% uncertainty query',
             'source_hashes': {name: sha256(ROOT / name) for name in files},
             'question': 'Does uncertainty 70% reach full 100% within one percentage point?'}
    return {**value, 'scope_id': digest(value)}


def register(cfg):
    root = scope_root(cfg)
    value = plan(cfg)
    with process_lock(root, blocking=True):
        path = root / 'manifest.json'
        if path.exists():
            if read_json(path) != value:
                raise ValueError('Five-model scope changed after registration')
        else:
            if check_protocol(cfg)['test_opened']:
                raise ValueError('Formal test already opened')
            verify(cfg)
            write_json(path, value)
    return value


def check_manifest(cfg):
    value = plan(cfg)
    if read_json(scope_root(cfg) / 'manifest.json') != value:
        raise ValueError('Five-model source or scope changed')
    return value


def collect(cfg, verify_files=True):
    manifest = check_manifest(cfg)
    base = Path(cfg['run_dir'])
    indexes = {}
    for arm in ('shared', 'random', 'uncertainty', 'full'):
        path = base / 'workers' / f's{SEED}_{arm}' / 'index.json'
        indexes[arm] = read_json(path) if path.exists() else {}
    merged = {}
    for key in KEYS:
        arm = key.split('_')[1]
        item = indexes[arm].get(key)
        if item is None:
            continue
        if item['key'] != key or item['seed'] != SEED:
            raise ValueError('Model key or seed changed: ' + key)
        model = Path(item['model_path'])
        meta = read_json(model / 'artifact.json')
        if meta['run_identity'] != manifest['protocol_identity'] or meta['selected_count'] != item['budget']:
            raise ValueError('Model identity or budget changed: ' + key)
        if verify_files:
            for name, expected in meta['files'].items():
                if sha256(model / name) != expected:
                    raise ValueError('Model file changed: ' + key + '/' + name)
        if sha256(item['dev_predictions']) != item['dev_predictions_sha256']:
            raise ValueError('Development predictions changed: ' + key)
        merged[key] = item
    if 's101_uncertainty_14000' in merged:
        selection = read_json(base / 'selection/s101_uncertainty_14000.json')
        prior = read_json(base / 'selection/s101_uncertainty_2000.json')
        selected = selection['ids']
        if (selection['identity'] != manifest['protocol_identity'] or
            selection['parent'] != digest(sorted(prior['ids'])) or
            len(selected) != 14000 or len(set(selected)) != 14000 or
            not set(prior['ids']) <= set(selected) or
            merged['s101_uncertainty_14000']['selected_hash'] != digest(sorted(selected))):
            raise ValueError('Active 70% selection or parent changed')
        ledger = read_json(base / 'queries/s101_uncertainty.json')
        if ledger['unique_queries'] != 14000 or not set(selected) <= set(ledger['known']):
            raise ValueError('Active 70% label accounting changed')
    if 's101_full_20000' in merged:
        if not (base / 'workers/s101_full/completed.json').exists():
            raise ValueError('Full worker has no completion marker')
    return {'models': merged, 'completed': len(merged), 'target': 5,
            'missing': [key for key in KEYS if key not in merged]}


def active70(cfg):
    check_manifest(cfg)
    verify(cfg)
    if check_protocol(cfg)['test_opened']:
        raise ValueError('Formal test already opened')
    base = Path(cfg['run_dir'])
    worker = base / 'workers/s101_uncertainty'
    with process_lock(worker):
        existing = collect(cfg)
        if 's101_uncertainty_14000' in existing['models']:
            return {'status': 'complete', 'key': 's101_uncertainty_14000', 'reused': True}
        index_path = worker / 'index.json'
        index = read_json(index_path)
        previous = index['s101_uncertainty_2000']
        pool = read_rows(Path(cfg['prepared']) / 'train.jsonl')
        by_id = {r['id']: r for r in pool}
        previous_ids = read_json(base / 'selection/s101_uncertainty_2000.json')['ids']
        remaining = [key for key in sorted(by_id) if key not in set(previous_ids)]
        path = base / 'selection/s101_uncertainty_14000.json'
        if path.exists():
            selection = read_json(path)
        else:
            check()
            started = time.perf_counter()
            model = load_model(previous['model_path'], cfg['model']['device'])
            probabilities = model.predict([by_id[key] for key in remaining])
            new_ids = choose(remaining, probabilities, 14000 - len(previous_ids))
            del model
            gc.collect()
            selection = {'identity': check_protocol(cfg)['identity'],
                         'parent': digest(sorted(previous_ids)),
                         'ids': previous_ids + new_ids, 'scored_rows': len(remaining),
                         'seconds': time.perf_counter() - started}
            write_json(path, selection)
        selected = selection['ids']
        if (selection['identity'] != check_protocol(cfg)['identity'] or
            selection['parent'] != digest(sorted(previous_ids)) or
            len(selected) != 14000 or len(set(selected)) != 14000 or
            not set(previous_ids) <= set(selected)):
            raise ValueError('Active selection recovery changed')
        oracle = LabelStore(Path(cfg['prepared']) / 'private/train_labels.json',
                            base / 'queries/s101_uncertainty.json', sorted(by_id),
                            check_protocol(cfg)['identity'])
        labels = oracle.query(selected)
        if oracle.count != 14000:
            raise ValueError('Active label budget differs')
        key = 's101_uncertainty_14000'
        check()
        started = time.perf_counter()
        event(worker / 'attempts.jsonl', {'fit': key, 'status': 'started'})
        try:
            model, model_path, meta = train_fit(cfg, check_protocol(cfg)['identity'], key,
                                                SEED, [by_id[i] for i in selected], labels, pool)
            dev = read_rows(Path(cfg['prepared']) / 'dev.jsonl')
            dev_labels = read_json(Path(cfg['prepared']) / 'private/dev_labels.json')
            probabilities = model.predict(dev)
            prediction_path = base / 'dev' / (key + '.jsonl')
            write_rows(prediction_path, [{'id': r['id'], 'group': r['group'],
                                          'y': dev_labels[r['id']], 'p': float(p)}
                                         for r, p in zip(dev, probabilities)])
            item = {'key': key, 'arm': 'uncertainty', 'seed': SEED, 'budget': 14000,
                    'fraction': 0.7, 'model_path': str(model_path),
                    'selected_hash': digest(sorted(selected)),
                    'selected_groups': len({by_id[i]['group'] for i in selected}),
                    'selected_positive': sum(labels), 'dev_predictions': str(prediction_path),
                    'dev_predictions_sha256': sha256(prediction_path),
                    'dev_metrics': scores([dev_labels[r['id']] for r in dev], probabilities),
                    'acquisition': {'scored_rows': selection['scored_rows'],
                                    'seconds': selection['seconds']}}
            index[key] = item
            write_json(index_path, index)
            event(worker / 'attempts.jsonl', {'fit': key, 'status': 'completed',
                                              'wall_seconds': time.perf_counter() - started})
            del model
        except Exception as exc:
            event(worker / 'attempts.jsonl', {'fit': key, 'status': 'failed',
                                              'wall_seconds': time.perf_counter() - started,
                                              'error': str(exc)})
            raise
    return {'status': 'complete', 'key': key, 'reused': False}


def evaluate(cfg):
    manifest = check_manifest(cfg)
    state = collect(cfg)
    if state['completed'] != 5:
        raise ValueError('All five verified models must finish before test access')
    root = scope_root(cfg)
    base = Path(cfg['run_dir'])
    with process_lock(root / 'evaluation', blocking=False):
        protocol = check_protocol(cfg)
        if protocol['test_opened'] and protocol.get('test_scope_id') != manifest['scope_id']:
            raise ValueError('Formal test belongs to another scope')
        if not protocol['test_opened']:
            protocol['test_opened'] = True
            protocol['test_scope_id'] = manifest['scope_id']
            write_json(base / 'protocol.json', protocol)
        test = read_rows(Path(cfg['prepared']) / 'test.jsonl')
        labels = read_json(Path(cfg['prepared']) / 'private/test_labels.json')
        progress_path = root / 'evaluation/progress.json'
        progress = read_json(progress_path) if progress_path.exists() else {}
        for key, item in state['models'].items():
            check()
            output = root / 'test' / (key + '.jsonl')
            if key in progress:
                if progress[key] != sha256(output):
                    raise ValueError('Test prediction changed: ' + key)
                continue
            model = load_model(item['model_path'], cfg['model']['device'])
            probabilities = model.predict(test)
            write_rows(output, [{'id': r['id'], 'group': r['group'], 'y': labels[r['id']],
                                 'p': float(p)} for r, p in zip(test, probabilities)])
            progress[key] = sha256(output)
            write_json(progress_path, progress)
            del model
            gc.collect()
            import torch
            torch.cuda.empty_cache()
            print(json.dumps({'test_model_complete': key, 'count': len(progress)}), flush=True)
        rows = {key: sorted(read_rows(root / 'test' / (key + '.jsonl')), key=lambda r: r['id'])
                for key in KEYS}
        reference = [(r['id'], r['group'], r['y']) for r in rows[KEYS[0]]]
        if any([(r['id'], r['group'], r['y']) for r in rows[key]] != reference for key in KEYS):
            raise ValueError('Test predictions are not paired')
        y = [r[2] for r in reference]
        groups = [r[1] for r in reference]
        comparison = paired_interval([[r['p'] for r in rows['s101_uncertainty_14000']]],
                                     [[r['p'] for r in rows['s101_full_20000']]],
                                     y, groups, iterations=cfg['bootstrap_iterations'])
        quick_comparison = paired_interval([[r['p'] for r in rows['s101_uncertainty_2000']]],
                                           [[r['p'] for r in rows['s101_random_2000']]],
                                           y, groups, iterations=cfg['bootstrap_iterations'])
        result = {'scope_id': manifest['scope_id'], 'test_n': len(test), 'seed': SEED,
                  'models': {key: {'budget': state['models'][key]['budget'],
                                   'dev': state['models'][key]['dev_metrics'],
                                   'test': scores(y, [r['p'] for r in rows[key]])} for key in KEYS},
                  'active70_minus_full100': comparison,
                  'active10_minus_random10': quick_comparison,
                  'margin': MARGIN,
                  'conditional_70_percent_criterion_met': comparison['accuracy_ci95'][0] > -MARGIN,
                  'limitations': ['one training seed', 'existing labels simulate annotation',
                                  'one 10%-to-70% acquisition; no random 70% control',
                                  'classifier component only; no PPO or answer-quality claim']}
        write_json(root / 'result.json', result)
        write_json(root / 'completed.json', {'scope_id': manifest['scope_id'],
                                             'models': 5, 'test_evaluated': True, 'utc': utc()})
    return {'status': 'complete', 'models': 5, 'result': str(root / 'result.json')}


def status(cfg):
    state = collect(cfg, verify_files=False)
    path = scope_root(cfg) / 'submission/jobs.json'
    jobs = read_json(path)['jobs'] if path.exists() else {}
    ids = [v['job_id'] for v in jobs.values() if v.get('job_id')]
    accounting = []
    if ids:
        result = subprocess.run(['sacct', '-X', '-j', ','.join(ids), '-n', '-P',
                                 '--format=JobID,JobName,State,ExitCode,Elapsed,Start,End'],
                                capture_output=True, text=True)
        accounting = result.stdout.strip().splitlines() if result.returncode == 0 else [result.stderr]
    return {'utc': utc(), 'completed_models': state['completed'], 'target_models': 5,
            'missing': state['missing'], 'test_opened': check_protocol(cfg)['test_opened'],
            'analysis_complete': (scope_root(cfg) / 'completed.json').exists(),
            'accounting': accounting}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['register', 'status', 'full', 'active70', 'evaluate'])
    args = parser.parse_args()
    cfg = config(ROOT / 'configs/main.json')
    if args.stage == 'register':
        output = register(cfg)
    elif args.stage == 'status':
        output = status(cfg)
    else:
        check_manifest(cfg)
        install()
        if int(os.environ.get('SLURM_RESTART_COUNT', '0')) > 4:
            raise RuntimeError('Automatic restart limit exceeded')
        if args.stage == 'full':
            output = run(cfg, worker_seed=SEED, worker_arm='full')
        elif args.stage == 'active70':
            output = active70(cfg)
        else:
            output = evaluate(cfg)
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except TrainingInterrupted as exc:
        job = os.environ.get('SLURM_JOB_ID')
        print(json.dumps({'status': 'checkpointed', 'reason': str(exc), 'job_id': job}), flush=True)
        if job and int(os.environ.get('SLURM_RESTART_COUNT', '0')) < 4:
            subprocess.run(['scontrol', 'requeue', job], check=True)
        sys.exit(75)
