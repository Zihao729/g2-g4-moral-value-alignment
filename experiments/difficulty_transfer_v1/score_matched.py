"""Same-device scoring, added after detecting historical-cache numeric drift."""
import os
import time
import numpy as np
from g4.common import read_json, read_rows, sha256, write_json, write_rows
from g4.models import load_model
from .prepare import OUT, V5, V6, CLUSTER


def main():
    import torch
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    start = time.monotonic()
    plan = read_json(OUT / 'plan.json')
    amendment = OUT / 'scoring_amendment.json'
    assert amendment.exists()
    for path, expected in plan['source_hashes'].items():
        assert sha256(path) == expected, path
    dest = OUT / 'matched_inference'
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    model = load_model(plan['model']['path'], 'cuda')
    paths = {'seed': OUT / 'seed_inputs.jsonl', 'synthetic': V5 / 'selected_1000.jsonl',
             'rewrite': V6 / 'generation/candidates.jsonl', 'AL': CLUSTER / 'rag.jsonl'}
    result = {'state': 'running', 'plan_sha256': sha256(OUT / 'plan.json'),
              'amendment_sha256': sha256(amendment), 'job_id': os.environ['SLURM_JOB_ID'],
              'model': plan['model'], 'gpu': torch.cuda.get_device_name(),
              'source_hashes': {k: sha256(p) for k, p in paths.items()},
              'new_fits': 0, 'api_calls': 0, 'precision': 'bf16', 'predict_batch': 32}
    for name, path in paths.items():
        rows = read_rows(path)
        p = np.asarray(model.predict(rows), dtype=float)
        q = np.clip(p, 1e-12, 1 - 1e-12)
        h = -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
        write_rows(dest / (name + '_scores.jsonl'),
                   [{'id': r['id'], 'p': float(v), 'entropy_bits': float(e)}
                    for r, v, e in zip(rows, p, h)])
        result[name + '_n'] = len(rows)
        print(name, len(rows), flush=True)
    result.update(state='complete', seconds=time.monotonic() - start)
    write_json(dest / 'inference.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
