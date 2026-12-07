"""Frozen-student paired scoring, one-for-one replacements, one comparable BERT fit."""
import argparse, gc, json, math, os, statistics, time
from pathlib import Path
from collections import Counter
from g4.common import ROOT, config, digest, read_json, read_rows, sha256, write_json, write_rows, process_lock
from experiments.distribution_synthesis_v3 import training as shared
from .generation import RUN, GEN, SOURCE, verify
HERE = Path(__file__).resolve().parent
ARM = 'iterative200_1000'
DEST = RUN / 'training' / ARM
SCORES = RUN / 'scoring'


def entropy(p):
    p = min(max(float(p), 1e-12), 1-1e-12)
    return -p*math.log2(p)-(1-p)*math.log2(1-p)


def score_and_assemble():
    import torch
    from g4.models import load_model
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    cfg = verify()
    gate_path = GEN / 'content_gate.json'; gate = read_json(gate_path)
    assert gate['state'] == 'complete'
    assert gate['candidates_sha256'] == sha256(GEN / 'candidates.jsonl')
    SCORES.mkdir(exist_ok=True)
    provenance = {str(p): sha256(p) for p in [GEN/'candidates.jsonl', gate_path, SOURCE/'selected_1000.jsonl',
                   RUN/'selection/rewrite_200.jsonl', RUN/'selection/retain_800.jsonl', Path(__file__)]}
    if (SCORES / 'summary.json').exists():
        done = read_json(SCORES / 'summary.json')
        assert done['source_hashes'] == provenance
        assert done['final_dataset_sha256'] == sha256(RUN / 'selected_1000.jsonl')
        return done
    torch.set_num_threads(4)
    original = read_rows(SOURCE / 'selected_1000.jsonl')
    by_id = {r['id']: r for r in original}
    parents = read_rows(RUN / 'selection/rewrite_200.jsonl')
    retain = read_rows(RUN / 'selection/retain_800.jsonl')
    exclusions = gate['excluded_candidate_ids']
    candidates = read_rows(GEN / 'candidates.jsonl')
    model_path = Path(cfg['student_checkpoint']); started = time.monotonic()
    print(json.dumps({'stage':'loading_frozen_student','candidates':len(candidates)}), flush=True)
    model = load_model(model_path, 'cuda')
    # Rescore parents and candidates together. Repeat in reverse order to detect
    # a decision that depends on batch padding or numerical variation, not a new
    # arbitrary scientific entropy threshold.
    together = parents + candidates
    first = {r['id']: float(p) for r,p in zip(together, model.predict(together))}
    reversed_rows = list(reversed(together))
    second = {r['id']: float(p) for r,p in zip(reversed_rows, model.predict(reversed_rows))}
    del model; gc.collect(); torch.cuda.empty_cache()
    comparisons, replacements = [], {}
    for r in candidates:
        old = by_id[r['parent_id']]
        old_p = [first[old['id']], second[old['id']]]
        new_p = [first[r['id']], second[r['id']]]
        old_h = [entropy(p) for p in old_p]; new_h = [entropy(p) for p in new_p]
        stable_increase = min(new_h) > max(old_h)
        reason = exclusions.get(r['id'])
        if not reason and not stable_increase:
            reason = 'no_entropy_increase_stable_across_batch_orders'
        accept = reason is None
        if accept:
            assert r['parent_id'] not in replacements
            replacements[r['parent_id']] = r
        comparisons.append({'parent_id': old['id'], 'candidate_id': r['id'],
            'old_label': old['label'], 'new_label': r['label'],
            'old_p': old_p, 'new_p': new_p, 'old_entropy': old_h, 'new_entropy': new_h,
            'delta_entropy': new_h[0]-old_h[0], 'stable_entropy_increase': stable_increase,
            'new_prediction_matches_label': int(new_p[0]>=.5)==r['label'],
            'accepted': accept, 'retention_reason': reason,
            'old_context': old['context'], 'old_action': old['action'],
            'new_context': r['context'], 'new_action': r['action']})
    final = [replacements.get(r['id'], r) for r in original]
    counts = shared.validate(final, 1000)
    assert len({r['seed_id'] for r in final}) == 1000
    assert Counter(r['source_cluster'] for r in final) == Counter(r['source_cluster'] for r in original)
    final_ids = {r['id']: r for r in final}
    assert all(final_ids.get(r['id']) == r for r in retain)
    ranking = read_rows(RUN/'ranking/v5_synthetic1k_ranked.jsonl')
    errors = [r['id'] for r in ranking if not r['agrees_with_synthetic_label']]
    assert all(final_ids.get(i) == by_id[i] for i in errors)
    write_rows(SCORES/'paired_scores.jsonl', comparisons)
    write_rows(RUN/'selected_1000.jsonl', final)
    write_rows(SCORES/'accepted_replacements.jsonl', list(replacements.values()))
    deltas = [r['delta_entropy'] for r in comparisons]
    summary = {'state':'complete', 'job_id':os.environ['SLURM_JOB_ID'], 'seconds':time.monotonic()-started,
        'source_hashes':provenance, 'student_checkpoint':str(model_path), 'student_artifact_sha256':sha256(model_path/'artifact.json'),
        'scoring_precision':'bf16; both texts rescored under same checkpoint; two batch orders',
        'candidate_rows':len(candidates), 'accepted_replacements':len(replacements), 'retained_originals':1000-len(replacements),
        'protected_800_unchanged':True, 'all_37_disagreements_unchanged':len(errors)==37,
        'mean_parent_entropy':statistics.mean(r['old_entropy'][0] for r in comparisons) if comparisons else None,
        'mean_candidate_entropy':statistics.mean(r['new_entropy'][0] for r in comparisons) if comparisons else None,
        'mean_delta_entropy':statistics.mean(deltas) if deltas else None,
        'stable_entropy_increase_count':sum(r['stable_entropy_increase'] for r in comparisons),
        'new_prediction_label_agreement':sum(r['new_prediction_matches_label'] for r in comparisons),
        'retention_reasons':dict(Counter(r['retention_reason'] for r in comparisons if not r['accepted'])),
        'final_labels':counts, 'accepted_label_flips':sum(r['old_label']!=r['new_label'] for r in comparisons if r['accepted']),
        'final_dataset_sha256':sha256(RUN/'selected_1000.jsonl'),
        'limitations':['Higher entropy is a selection proxy, not proof of utility.', 'Same-call generation checks and agent inspection are not independent gold labels.']}
    write_json(SCORES/'summary.json', summary)
    write_json(RUN/'quality_gate.json', {'passed':True, 'dataset_sha256':summary['final_dataset_sha256'],
               'content_gate_sha256':sha256(gate_path), 'scoring_summary_sha256':sha256(SCORES/'summary.json'),
               'checks':['1000 unique rows','all 800 protected originals unchanged','all 37 disagreements unchanged',
                         'one-for-one replacement','no duplicate full text','heldout denylist','same source-cluster counts'],
               'remaining_limitations':summary['limitations']})
    print(json.dumps({'stage':'scoring_complete',**summary}, ensure_ascii=False), flush=True)
    return summary


def prepare_training():
    if (DEST/'protocol.json').exists(): return shared.verify(DEST)
    gate=read_json(RUN/'quality_gate.json'); path=RUN/'selected_1000.jsonl'
    assert gate['passed'] and gate['dataset_sha256']==sha256(path)
    rows=read_rows(path); counts=shared.validate(rows,1000)
    assert read_json(SCORES/'summary.json')['accepted_replacements']>0
    rows.sort(key=lambda r:digest(['followup_order',101,r['id']]))
    DEST.mkdir(parents=True,exist_ok=True); write_rows(DEST/'training.jsonl',rows)
    sources=[path,RUN/'quality_gate.json',SCORES/'summary.json',GEN/'content_gate.json']
    code=[Path(__file__),Path(shared.__file__)]+[ROOT/'g4'/f for f in ['models.py','common.py','metrics.py','interruption.py']]
    p={'arm':ARM,'created_utc':shared.now(),'dataset_sha256':sha256(DEST/'training.jsonl'),
       'sources_sha256':{str(f):sha256(f) for f in sources},'code_sha256':{str(f):sha256(f) for f in code},
       'model':config(ROOT/'configs/main.json')['model'],'seed':101,'student_rows':1000,
       'label_counts':counts,'class_weights':{0:1.,1:1.},'loss':'Ordinary mean cross entropy, no reweighting.',
       'fresh_initialization':True,'evaluation':'Same frozen dev2000 at threshold0.5; no test access.',
       'max_fits':1,'resource_policy':'1 GPU, 4 CPUs, 4 GiB RAM, 5 minutes, all four NVIDIA interactive partitions.',
       'quality_limits':gate['remaining_limitations']}
    baseline=read_json(SOURCE/'training/ALformat1000/protocol.json')
    assert p['model']==baseline['model'] and p['seed']==baseline['seed']
    write_json(DEST/'protocol.json',p);shared.status(DEST,'ready',rows=1000,labels=counts)
    return shared.verify(DEST)


def compare_training(result):
    old=read_json(SOURCE/'training/ALformat1000/result.json')
    compare={'old_dev_metrics':old['dev_metrics'],'new_dev_metrics':result['dev_metrics'],
             'accuracy_delta_percentage_points':100*(result['dev_metrics']['accuracy']-old['dev_metrics']['accuracy']),
             'old_model':old['model_path'],'new_model':result['model_path'], 'same_seed':True,'same_hyperparameters':True,
             'fit_count':1,'test_access':False,'interpretation':'Exploratory single-seed comparison on reused dev set.'}
    oldp={r['id']:r['p'] for r in read_rows(SOURCE/'training/ALformat1000/dev_predictions.jsonl')}
    newp={r['id']:r['p'] for r in read_rows(DEST/'dev_predictions.jsonl')}
    truth=read_json(Path(config(ROOT/'configs/main.json')['prepared'])/'private/dev_labels.json')
    assert set(oldp)==set(newp)
    compare['old_wrong_new_right']=sum(int(oldp[i]>=.5)!=truth[i] and int(newp[i]>=.5)==truth[i] for i in oldp)
    compare['old_right_new_wrong']=sum(int(oldp[i]>=.5)==truth[i] and int(newp[i]>=.5)!=truth[i] for i in oldp)
    write_json(RUN/'training_comparison.json',compare)
    print(json.dumps({'stage':'training_complete',**compare},ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['score','train','all']);a=p.parse_args()
    assert os.environ.get('SLURM_JOB_ID')
    with process_lock(RUN/'gpu_pipeline_lock'):
        if a.stage in ('score','all'): score_and_assemble()
        if a.stage in ('train','all'):
            prepare_training(); result=shared.train(ARM,RUN); compare_training(result)


if __name__=='__main__':main()
