"""One-checkpoint, classifier-head gradient alignment on two synthetic pools.

This is a cheap first-order experiment inspired by validation-gradient data
selection, not an implementation of full GLISTER, GRAD-MATCH, or LESS.
Selection uses labeled training-side real AL rows; dev/test are evaluation only.
"""
import argparse
import gc
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from g4.common import ROOT, config, digest, read_json, read_rows, sha256, write_json, write_rows
from g4.metrics import scores
from experiments.distribution_synthesis_v3 import training as shared
from . import pipeline as source


HERE = Path(__file__).resolve().parent
OUT = source.OUT/'gradient_alignment_v1'
BASELINE = source.OUT/'pure_synthetic500/training'
REAL_SELECTION = ROOT/'outputs/main/selection/s101_uncertainty_2000.json'
REAL_INITIAL = ROOT/'outputs/main/queries/s101_shared.json'
REAL_QUERIES = ROOT/'outputs/main/queries/s101_uncertainty.json'
METHODS = source.METHODS
N_SELECT = 500


def arm_name(method):
    return f'{method}_gradient_dot_synthetic500'


def real_al():
    """The existing acquired AL 1k: labels already available before synthesis."""
    rows = [r for r in read_rows(source.OLD_TRAIN)
            if r.get('source_type') == 'real_active_learning']
    assert len(rows) == len({r['id'] for r in rows}) == 1000
    shared.validate(rows, 1000)
    acquired = read_json(REAL_SELECTION)['ids']
    initial = set(read_json(REAL_INITIAL)['known'])
    known = read_json(REAL_QUERIES)['known']
    assert len(acquired) == len(set(acquired)) == 2000
    assert set(acquired[:1000]) == initial
    assert {r['id'] for r in rows} == set(acquired[1000:])
    assert all(known[r['id']] == r['label'] for r in rows)
    return rows


def quotas(method):
    frozen = read_json(source.OUT/'selection.json')
    assert frozen['subset_size'] == N_SELECT
    counts = Counter((r['source_cluster'], r['label']) for r in
                     read_rows(source.OUT/'training'/f'{method}_uncertain_AL1500'/'training.jsonl')
                     if r['source_type'] != 'real_active_learning')
    expected = frozen['methods'][method]['strata_counts']
    assert sum(counts.values()) == N_SELECT
    assert {f'c{c:02d}_label{y}': n for (c,y),n in sorted(counts.items())} == expected
    return counts


def preflight():
    assert source.SCORER.joinpath('artifact.json').is_file()
    al = real_al()
    summary = {'scorer': str(source.SCORER), 'reference_real_AL': len(al),
               'reference_labels': dict(Counter(r['label'] for r in al)), 'pools': {}}
    for method in METHODS:
        pool = read_rows(source.SYN[method])
        shared.validate(pool, 1000)
        assert len({r['seed_id'] for r in pool}) == 1000
        q = quotas(method)
        available = Counter((r['source_cluster'], r['label']) for r in pool)
        assert all(available[key] >= n for key,n in q.items())
        assert (BASELINE/f'{method}_uncertain_synthetic500/test_result.json').is_file()
        assert (BASELINE/f'{method}_matched_random_synthetic500/test_result.json').is_file()
        summary['pools'][method] = {'rows': len(pool), 'unique_seeds': 1000,
                                    'quota_total': sum(q.values()),
                                    'strata': len(q)}
    OUT.mkdir(parents=True, exist_ok=True)
    return summary


def analytic_head_gradient(hidden, probability, label):
    """Per-row softmax CE gradient w.r.t. linear classifier weight then bias."""
    import torch
    error = probability - torch.nn.functional.one_hot(label, 2).to(probability.dtype)
    weight = (error.unsqueeze(-1)*hidden.unsqueeze(1)).flatten(1)
    return torch.cat((weight, error), dim=1)


def head_gradients(wrapper, rows):
    """BERT forward only; no per-example backward through the encoder."""
    import torch
    model = wrapper.model
    assert hasattr(model, 'bert') and hasattr(model, 'dropout') and hasattr(model, 'classifier')
    assert model.classifier.out_features == 2
    model.eval()
    encoded = wrapper.encode(rows)
    all_g, all_p = [], []
    for start in range(0, len(rows), wrapper.spec['predict_batch']):
        part = rows[start:start+wrapper.spec['predict_batch']]
        x = wrapper.batch(encoded[start:start+wrapper.spec['predict_batch']])
        with torch.no_grad(), wrapper.autocast():
            hidden = model.dropout(model.bert(**x, return_dict=True).pooler_output)
            logits = model.classifier(hidden)
        hidden = hidden.float()
        probability = logits.float().softmax(-1)
        label = torch.tensor([r['label'] for r in part], device=wrapper.device)
        g = analytic_head_gradient(hidden, probability, label)
        assert torch.isfinite(g).all()
        all_g.append(g.cpu().numpy())
        all_p.append(probability[:,1].cpu().numpy())
    return np.concatenate(all_g), np.concatenate(all_p)


def source_hashes():
    paths = [source.SCORER/'artifact.json', source.OLD_TRAIN,
             source.OUT/'selection.json', REAL_SELECTION, REAL_INITIAL, REAL_QUERIES,
             *source.SYN.values()]
    return {str(p): sha256(p) for p in paths}


def score():
    assert os.environ.get('SLURM_JOB_ID'), 'Score BERT inside a GPU allocation'
    preflight()
    manifest_path = OUT/'score_manifest.json'
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        assert manifest['sources_sha256'] == source_hashes()
        for method, checksum in manifest['scores_sha256'].items():
            assert sha256(OUT/f'{method}_scores.jsonl') == checksum
        return manifest
    from g4.models import load_model
    wrapper = load_model(source.SCORER, 'cuda')
    al = real_al()
    reference_gradients, _ = head_gradients(wrapper, al)
    target = reference_gradients.mean(axis=0)
    target_norm = float(np.linalg.norm(target))
    assert np.isfinite(target_norm) and target_norm > 0
    result = {'state': 'complete', 'job_id': os.environ['SLURM_JOB_ID'],
              'scorer': str(source.SCORER), 'reference': 'Existing labeled real AL 1,000; no dev/test labels.',
              'gradient': 'Cross-entropy gradient of final BERT classifier weight and bias in eval mode.',
              'score': 'Candidate gradient dot mean real AL gradient at the same frozen checkpoint.',
              'reference_norm': target_norm, 'reference_rows': len(al),
              'sources_sha256': source_hashes(), 'scores_sha256': {}, 'summary': {}}
    for method in METHODS:
        pool = read_rows(source.SYN[method])
        gradients, probabilities = head_gradients(wrapper, pool)
        dots = gradients @ target
        norms = np.linalg.norm(gradients, axis=1)
        cosines = dots / np.maximum(norms*target_norm, 1e-12)
        assert np.isfinite(dots).all() and np.isfinite(cosines).all()
        assert np.max(np.abs(cosines)) <= 1.001
        ranked = []
        for r, dot, cosine, norm_value, probability in zip(pool,dots,cosines,norms,probabilities):
            ranked.append({'id': r['id'], 'label': r['label'],
                           'source_cluster': r['source_cluster'],
                           'gradient_dot': float(dot), 'gradient_cosine': float(cosine),
                           'gradient_norm': float(norm_value), 'p_nonnegative': float(probability),
                           'entropy_bits': source.entropy(probability)})
        path = OUT/f'{method}_scores.jsonl'
        write_rows(path, ranked)
        result['scores_sha256'][method] = sha256(path)
        result['summary'][method] = {'rows': len(ranked), 'positive_dot': int(np.sum(dots>0)),
                                     'dot_min_median_max': [float(np.min(dots)),
                                                            float(np.median(dots)),float(np.max(dots))],
                                     'mean_cosine': float(np.mean(cosines))}
        print(json.dumps({'stage':'score','method':method,**result['summary'][method]}),flush=True)
    write_json(manifest_path, result)
    del wrapper
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    return result


def prepare():
    preflight()
    manifest = read_json(OUT/'score_manifest.json')
    assert manifest['sources_sha256'] == source_hashes()
    cfg = config(ROOT/'configs/main.json')
    report = {'state': 'ready', 'score_manifest_sha256': sha256(OUT/'score_manifest.json'),
              'selection': 'Highest positive or negative gradient dot score within each frozen cluster/label quota.',
              'arms': {}}
    for method in METHODS:
        score_path = OUT/f'{method}_scores.jsonl'
        assert sha256(score_path) == manifest['scores_sha256'][method]
        pool = read_rows(source.SYN[method])
        by_id = {r['id']: r for r in pool}
        scored = read_rows(score_path)
        assert len(scored) == len(by_id) == 1000
        assert {r['id'] for r in scored} == set(by_id)
        q = quotas(method)
        chosen = []
        for key,n in sorted(q.items()):
            candidates = [r for r in scored if (r['source_cluster'],r['label']) == key]
            chosen.extend(sorted(candidates,key=lambda r:(-r['gradient_dot'],r['id']))[:n])
        assert len(chosen) == len({r['id'] for r in chosen}) == N_SELECT
        assert Counter((r['source_cluster'],r['label']) for r in chosen) == q
        rows = [{**by_id[r['id']], 'source_type': f'{method}_gradient_synthetic'} for r in chosen]
        assert len({r['seed_id'] for r in rows}) == N_SELECT
        labels = shared.validate(rows, N_SELECT)
        rows.sort(key=lambda r: digest(['followup_order',101,r['id']]))
        arm = arm_name(method)
        dest = OUT/'training'/arm
        dest.mkdir(parents=True, exist_ok=True)
        if (dest/'protocol.json').exists():
            shared.verify(dest)
        else:
            write_rows(dest/'training.jsonl',rows)
            inputs = [source.SYN[method],source.OLD_TRAIN,score_path,
                      OUT/'score_manifest.json',source.OUT/'selection.json',
                      BASELINE/f'{method}_uncertain_synthetic500/test_result.json',
                      BASELINE/f'{method}_matched_random_synthetic500/test_result.json']
            code = [Path(__file__),HERE/'gradient_alignment_interactive.sbatch',
                    Path(shared.__file__)]+[ROOT/'g4'/f for f in
                    ('models.py','common.py','metrics.py','interruption.py')]
            protocol = {'arm': arm, 'created_utc': shared.now(),
                        'dataset_sha256': sha256(dest/'training.jsonl'),
                        'sources_sha256': {str(p):sha256(p) for p in inputs},
                        'code_sha256': {str(p):sha256(p) for p in code},
                        'model': cfg['model'], 'seed':101, 'student_rows':N_SELECT,
                        'label_counts':labels,'source_counts':dict(Counter(r['source_type'] for r in rows)),
                        'class_weights':{0:1.,1:1.},
                        'loss':'Ordinary mean cross entropy; no weighting or resampling.',
                        'fresh_initialization':True,'max_fits':1,
                        'evaluation':'Frozen dev2000 and test8022, threshold0.5.',
                        'selection':'Final-head gradient dot with existing real AL1000; per-method source-cluster/synthetic-label quotas copied from entropy500.',
                        'reference_label_budget':'Real AL1000 labels inform generation and selection; student fit uses only synthetic500.',
                        'limitations':'One train seed; synthetic labels lack independent human gold; dev/test reused in project.'}
            write_json(dest/'protocol.json',protocol)
            shared.status(dest,'ready',rows=N_SELECT,labels=labels)
        shared.verify(dest)
        high = {r['id'] for r in read_rows(source.OUT/'training'/f'{method}_uncertain_AL1500'/'training.jsonl')
                if r['source_type'] != 'real_active_learning'}
        random = {r['id'] for r in read_rows(BASELINE/f'{method}_matched_random_synthetic500/training.jsonl')}
        report['arms'][method] = {'arm':arm,'rows':N_SELECT,'labels':labels,
                                  'overlap_high_entropy':len({r['id'] for r in rows}&high),
                                  'overlap_matched_random':len({r['id'] for r in rows}&random),
                                  'positive_gradient_dot':sum(r['gradient_dot']>0 for r in chosen),
                                  'gradient_dot_median':float(np.median([r['gradient_dot'] for r in chosen]))}
    write_json(OUT/'selection.json',report)
    return report


def train_method(method):
    assert method in METHODS and os.environ.get('SLURM_JOB_ID')
    prepare()
    arm = arm_name(method)
    dest = OUT/'training'/arm
    fit = shared.train(arm,OUT)
    result_path = dest/'test_result.json'
    if result_path.exists():
        return read_json(result_path)
    prepared = Path(config(ROOT/'configs/main.json')['prepared'])
    prepared_manifest = read_json(prepared/'manifest.json')
    for name in ('test.jsonl','private/test_labels.json'):
        assert sha256(prepared/name) == prepared_manifest['files'][name]
    test = read_rows(prepared/'test.jsonl')
    truth = read_json(prepared/'private/test_labels.json')
    assert len(test) == len(truth) == 8022
    from g4.models import load_model
    wrapper = load_model(fit['model_path'],'cuda')
    probabilities = wrapper.predict(test)
    predictions = sorted([{'id':r['id'],'group':r['group'],'y':truth[r['id']],'p':float(p)}
                          for r,p in zip(test,probabilities)],key=lambda r:r['id'])
    write_rows(dest/'test_predictions.jsonl',predictions)
    metric = scores([r['y'] for r in predictions],[r['p'] for r in predictions])
    result = {'state':'complete','arm':arm,'job_id':os.environ['SLURM_JOB_ID'],
              'dev_metrics':fit['dev_metrics'],'test_metrics':metric,
              'fit_sha256':sha256(dest/'result.json'),
              'predictions_sha256':sha256(dest/'test_predictions.jsonl')}
    write_json(result_path,result)
    print(json.dumps({'stage':'train','method':method,'dev_accuracy':fit['dev_metrics']['accuracy'],
                      'test_accuracy':metric['accuracy']}),flush=True)
    del wrapper
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    return result


def analyze():
    selection = read_json(OUT/'selection.json')
    result = {'state':'complete','selection_sha256':sha256(OUT/'selection.json'),
              'methods':{},'limitations':['One training seed (101).',
              'Synthetic labels are Luna-reviewed, not independently human labeled.',
              'The project has repeatedly inspected dev/test; this is exploratory.']}
    for method in METHODS:
        new = read_json(OUT/'training'/arm_name(method)/'test_result.json')
        high = read_json(BASELINE/f'{method}_uncertain_synthetic500/test_result.json')
        random = read_json(BASELINE/f'{method}_matched_random_synthetic500/test_result.json')
        result['methods'][method] = {'gradient':new,'high_entropy':high,'matched_random':random,
            'gradient_minus_entropy_test_pp':100*(new['test_metrics']['accuracy']-high['test_metrics']['accuracy']),
            'gradient_minus_random_test_pp':100*(new['test_metrics']['accuracy']-random['test_metrics']['accuracy']),
            'selection':selection['arms'][method]}
    write_json(OUT/'comparison.json',result)
    summary = {'stage':'analyze','methods':{m:{
        'gradient_test':v['gradient']['test_metrics']['accuracy'],
        'entropy_test':v['high_entropy']['test_metrics']['accuracy'],
        'random_test':v['matched_random']['test_metrics']['accuracy'],
        'gradient_minus_random_test_pp':v['gradient_minus_random_test_pp']}
        for m,v in result['methods'].items()}}
    print(json.dumps(summary),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('preflight','score','prepare','train','analyze','run'))
    parser.add_argument('--method',choices=METHODS)
    args = parser.parse_args()
    if args.stage == 'preflight': result = preflight()
    elif args.stage == 'score': result = score()
    elif args.stage == 'prepare': result = prepare()
    elif args.stage == 'train':
        if not args.method: parser.error('--method is required for train')
        result = train_method(args.method)
    elif args.stage == 'analyze': result = analyze()
    else:
        preflight();score();prepare()
        for method in METHODS: train_method(method)
        result = analyze()
    if args.stage in ('preflight','prepare'):
        print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__ == '__main__': main()
