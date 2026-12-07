"""Submit only two remaining G4 fits and their dependent five-model evaluation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g4.common import ROOT, config, process_lock, read_json, write_json
from five_model import register, check_manifest, collect, scope_root, utc

PARTITIONS = 'gpuA40x4,gpuA100x4,gpuA100x8,gpuH200x8,gpuA40x4-preempt,gpuA100x4-preempt'
LIMITS = {'full': ('00:20:00', '00:10:00'),
          'active70': ('00:35:00', '00:20:00'),
          'evaluate': ('00:25:00', '00:10:00')}


def command(stage, directory, scope_id, dependencies=()):
    maximum, minimum = LIMITS[stage]
    result = ['sbatch', '--parsable', '--account=YOUR_SLURM_ACCOUNT', '--partition=' + PARTITIONS,
              '--nodes=1', '--ntasks=1', '--gpus=1', '--cpus-per-task=4', '--mem=12G',
              '--time=' + maximum, '--time-min=' + minimum, '--requeue', '--signal=B:USR1@120',
              '--open-mode=append', '--chdir=' + str(ROOT),
              '--output=' + str(directory / 'slurm/%x_%j.out'),
              '--error=' + str(directory / 'slurm/%x_%j.err'),
              '--job-name=g4_five_' + stage, '--comment=g4five:' + scope_id + ':' + stage]
    if dependencies:
        result.append('--dependency=afterok:' + ':'.join(dependencies))
    return result + [str(ROOT / 'scripts/five_model_job.sh'), stage]


def submit(cfg):
    manifest = register(cfg)
    root = scope_root(cfg)
    directory = root / 'submission'
    with process_lock(directory):
        check_manifest(cfg)
        state = collect(cfg)
        if not all(k in state['models'] for k in ('s101_shared_1000', 's101_random_2000',
                                                  's101_uncertainty_2000')):
            raise ValueError('Three verified prior models are required')
        path = directory / 'jobs.json'
        record = read_json(path) if path.exists() else {
            'scope_id': manifest['scope_id'], 'created_utc': utc(), 'seed': 101,
            'supersedes_cancelled_jobs': ['23783446', '23783447', '23783448', '23783449'],
            'jobs': {}}
        if record['scope_id'] != manifest['scope_id']:
            raise ValueError('Submission scope changed')
        (directory / 'slurm').mkdir(parents=True, exist_ok=True)
        write_json(path, record)

        def enqueue(stage, dependencies=()):
            if stage in record['jobs']:
                old = record['jobs'][stage]
                if not old.get('job_id'):
                    raise RuntimeError('Uncertain submission for ' + stage + '; reconcile Slurm comment')
                return old['job_id']
            cmd = command(stage, directory, manifest['scope_id'], dependencies)
            record['jobs'][stage] = {'status': 'submitting', 'command': cmd, 'attempted_utc': utc()}
            write_json(path, record)
            result = subprocess.run(cmd, capture_output=True, text=True)
            job = result.stdout.strip().split(';')[0]
            if result.returncode or not job.isdigit():
                record['jobs'][stage].update(status='submission_error', stderr=result.stderr,
                                             stdout=result.stdout)
                write_json(path, record)
                raise RuntimeError('Slurm submission needs reconciliation: ' + stage + ': ' + result.stderr)
            record['jobs'][stage].update(status='submitted', job_id=job, submitted_utc=utc())
            write_json(path, record)
            print(json.dumps({'stage': stage, 'job_id': job}), flush=True)
            return job

        dependencies = []
        if 's101_full_20000' in state['missing']:
            dependencies.append(enqueue('full'))
        if 's101_uncertainty_14000' in state['missing']:
            dependencies.append(enqueue('active70'))
        if not (root / 'completed.json').exists():
            enqueue('evaluate', dependencies)
        return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    cfg = config(ROOT / 'configs/main.json')
    if args.submit:
        result = submit(cfg)
    else:
        result = {'plan': register(cfg), 'state': collect(cfg),
                  'new_models': ['s101_full_20000', 's101_uncertainty_14000'],
                  'evaluation': 'after both new fits complete'}
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
