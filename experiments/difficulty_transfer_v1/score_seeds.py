import os
import time
import numpy as np
from g4.common import read_json, read_rows, sha256, write_json, write_rows
from g4.models import load_model
from .prepare import OUT, DIAG


def main():
    import torch
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    start = time.monotonic()
    plan = read_json(OUT / 'plan.json')
    for path, expected in plan['source_hashes'].items():
        assert sha256(path) == expected, path
    torch.set_num_threads(4)
    model = load_model(plan['model']['path'], 'cuda')
    result = {'state': 'running', 'plan_sha256': sha256(OUT / 'plan.json'),
              'model': plan['model'], 'job_id': os.environ['SLURM_JOB_ID'],
              'gpu': torch.cuda.get_device_name(), 'new_fits': 0, 'api_calls': 0}
    for name in ['seed', 'cache_check']:
        rows = read_rows(OUT / (name + '_inputs.jsonl'))
        p = np.asarray(model.predict(rows), dtype=float)
        q = np.clip(p, 1e-12, 1 - 1e-12)
        h = -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
        write_rows(OUT / (name + '_scores.jsonl'),
                   [{'id': r['id'], 'p': float(v), 'entropy_bits': float(e)}
                    for r, v, e in zip(rows, p, h)])
        result[name + '_n'] = len(rows)
        if name == 'cache_check':
            cache = {r['id']: r for r in read_rows(DIAG / 'initial_real1k_on_v5_synthetic1000.jsonl')}
            result['cache_check_max_abs_probability_delta'] = float(max(abs(v - cache[r['id']]['p']) for r, v in zip(rows, p)))
            result['cache_check_max_abs_entropy_delta'] = float(max(abs(v - cache[r['id']]['entropy_bits']) for r, v in zip(rows, h)))
    result.update(state='complete', seconds=time.monotonic() - start)
    write_json(OUT / 'inference.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
