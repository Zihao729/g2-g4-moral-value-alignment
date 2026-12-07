"""Replace both uncertainty queries in the real 1k -> 2k -> 14k AL chain.

Unlabeled candidates are scored with their predicted label. True train labels
are opened only after the selected ID list is frozen on disk. The reference is
the currently labeled training set; no dev/test labels enter acquisition.
"""
import argparse
import gc
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

from g4.common import ROOT, config, digest, read_json, read_rows, sha256, write_json, write_rows
from g4.metrics import scores
from g4.models import load_model
from experiments.distribution_synthesis_v3 import training as shared


HERE = Path(__file__).resolve().parent
OUT = ROOT/'outputs/gradient_active_v1/seed101'
PREPARED = ROOT/'data/main'
POOL = PREPARED/'train.jsonl'
INITIAL_LEDGER = ROOT/'outputs/main/queries/s101_shared.json'
INITIAL_MODEL = Path('/path/to/model_storage/g4_checkpoints/care_bert_main_v1/a26fd9cf33369d6c/s101_shared_1000')
BASELINE = ROOT/'outputs/main/five_model_101/result.json'
LABELS = PREPARED/'private/train_labels.json'
SIZES = {1:(1000,19000,1000), 2:(2000,18000,12000)}
SEED = 101


def arm(round_number):
    return f'gradient_active_{2000 if round_number==1 else 14000}'


def paths(round_number):
    tag=f'round{round_number}'
    return {'scores': OUT/f'{tag}_scores.jsonl',
            'score_meta':OUT/f'{tag}_score_manifest.json',
            'selection':OUT/f'{tag}_selection.json',
            'training':OUT/'training'/arm(round_number)}


def pool_rows():
    rows=read_rows(POOL)
    assert len(rows)==len({r['id'] for r in rows})==20000
    assert all(r['split']=='train' and 'label' not in r for r in rows)
    return rows


def known_and_model(round_number):
    if round_number==1:
        known=read_json(INITIAL_LEDGER)['known']
        assert len(known)==1000
        assert INITIAL_MODEL.joinpath('artifact.json').is_file()
        return known, INITIAL_MODEL, INITIAL_LEDGER
    previous=paths(1)['training']
    fit=read_json(previous/'result.json')
    selected=read_json(paths(1)['selection'])
    rows=read_rows(previous/'training.jsonl')
    assert len(rows)==2000 and {r['id'] for r in rows}==set(selected['ids'])
    known={r['id']:r['label'] for r in rows}
    assert len(known)==2000
    checkpoint=Path(fit['model_path'])
    assert checkpoint.joinpath('artifact.json').is_file()
    return known,checkpoint,previous/'training.jsonl'


def preflight():
    cfg=config(ROOT/'configs/main.json')
    assert cfg['pool_size']==20000 and cfg['model']['backend']=='bert'
    initial=read_json(INITIAL_LEDGER)['known']
    assert len(initial)==1000 and all(type(v) is int and v in (0,1) for v in initial.values())
    rows=pool_rows()
    assert set(initial)<=set(r['id'] for r in rows)
    result=read_json(BASELINE)
    assert round(result['models']['s101_uncertainty_14000']['test']['accuracy']*100,2)==91.32
    OUT.mkdir(parents=True,exist_ok=True)
    return {'initial_labeled':len(initial),'train_pool':len(rows),
            'query_rounds':[1000,12000],'final_budget':14000,
            'baseline_uncertainty_14k_test':result['models']['s101_uncertainty_14000']['test']['accuracy']}


def head_batch(wrapper,rows,labels=None):
    """Final linear-head CE gradients, with labels or predicted pseudo-labels."""
    import torch
    x=wrapper.batch(wrapper.encode(rows))
    with torch.no_grad(),wrapper.autocast():
        hidden=wrapper.model.dropout(wrapper.model.bert(**x,return_dict=True).pooler_output)
        logits=wrapper.model.classifier(hidden)
    probability=logits.float().softmax(-1)
    chosen=(torch.tensor(labels,device=wrapper.device) if labels is not None
            else probability.argmax(-1))
    error=probability-torch.nn.functional.one_hot(chosen,2).to(probability.dtype)
    weight=(error.unsqueeze(-1)*hidden.float().unsqueeze(1)).flatten(1)
    gradient=torch.cat((weight,error),dim=1)
    assert torch.isfinite(gradient).all()
    return gradient,probability,chosen


def reference_gradient(wrapper,known,by_id):
    import torch
    ids=sorted(known)
    total=None
    batch=wrapper.spec['predict_batch']
    for start in range(0,len(ids),batch):
        part=ids[start:start+batch]
        gradient,_,_=head_batch(wrapper,[by_id[i] for i in part],[known[i] for i in part])
        summed=gradient.sum(0)
        total=summed if total is None else total+summed
    target=total/len(ids)
    length=float(torch.linalg.vector_norm(target))
    assert math.isfinite(length) and length>1e-8,'Degenerate reference gradient'
    return target,length


def score(round_number):
    assert round_number in SIZES and os.environ.get('SLURM_JOB_ID')
    p=paths(round_number)
    known,checkpoint,known_source=known_and_model(round_number)
    rows=pool_rows();by_id={r['id']:r for r in rows}
    old_size,remaining_size,_=SIZES[round_number]
    assert len(known)==old_size
    remaining=[by_id[i] for i in sorted(by_id) if i not in known]
    assert len(remaining)==remaining_size
    sources={str(x):sha256(x) for x in (POOL,known_source,checkpoint/'artifact.json')}
    if p['score_meta'].exists():
        meta=read_json(p['score_meta'])
        assert meta['source_sha256']==sources
        assert sha256(p['scores'])==meta['scores_sha256']
        return meta
    wrapper=load_model(checkpoint,'cuda')
    assert hasattr(wrapper.model,'bert') and wrapper.model.classifier.out_features==2
    target,target_norm=reference_gradient(wrapper,known,by_id)
    batch=wrapper.spec['predict_batch'];scored=[]
    import torch
    for start in range(0,len(remaining),batch):
        part=remaining[start:start+batch]
        gradient,probability,pseudo=head_batch(wrapper,part)
        dots=gradient@target
        norms=torch.linalg.vector_norm(gradient,dim=1)
        for r,d,n,pr,yhat in zip(part,dots.tolist(),norms.tolist(),probability[:,1].tolist(),pseudo.tolist()):
            pr=min(max(float(pr),1e-12),1-1e-12)
            scored.append({'id':r['id'],'gradient_dot':float(d),'gradient_norm':float(n),
                           'pseudo_label':int(yhat),'p_nonnegative':pr,
                           'entropy_bits':-(pr*math.log2(pr)+(1-pr)*math.log2(1-pr))})
    assert len(scored)==remaining_size and len({r['id'] for r in scored})==remaining_size
    write_rows(p['scores'],scored)
    values=np.asarray([r['gradient_dot'] for r in scored])
    meta={'state':'complete','round':round_number,'job_id':os.environ['SLURM_JOB_ID'],
          'scorer':str(checkpoint),'reference_rows':old_size,'reference_gradient_norm':target_norm,
          'candidate_labels':'Argmax pseudo-label only; no true candidate labels were read.',
          'source_sha256':sources,'scores_sha256':sha256(p['scores']),
          'score_summary':{'positive_dot':int((values>0).sum()),
                           'min_median_max':[float(values.min()),float(np.median(values)),float(values.max())]}}
    write_json(p['score_meta'],meta)
    print(json.dumps({'stage':'score','round':round_number,'reference_norm':target_norm,
                      **meta['score_summary']}),flush=True)
    del wrapper
    gc.collect();torch.cuda.empty_cache()
    return meta


def select(round_number):
    """Freeze selected IDs before opening private true labels in materialize()."""
    assert round_number in SIZES
    p=paths(round_number)
    meta=read_json(p['score_meta'])
    assert sha256(p['scores'])==meta['scores_sha256']
    known,_,_=known_and_model(round_number)
    old_size,remaining_size,query=SIZES[round_number]
    assert len(known)==old_size
    scored=read_rows(p['scores'])
    assert len(scored)==remaining_size and set(known).isdisjoint({r['id'] for r in scored})
    ranked=sorted(scored,key=lambda r:(-r['gradient_dot'],r['id']))
    new_ids=[r['id'] for r in ranked[:query]]
    ids=sorted(known)+new_ids
    assert len(ids)==len(set(ids))==old_size+query
    result={'state':'selected','round':round_number,'ids':ids,'new_ids':new_ids,
            'query_budget':old_size+query,'score_sha256':meta['scores_sha256'],
            'score_manifest_sha256':sha256(p['score_meta']),
            'selection_rule':'Top classifier-head pseudo-label gradient dot with mean known-label gradient.',
            'pseudo_label_counts':dict(Counter(r['pseudo_label'] for r in ranked[:query])),
            'selected_score_min':ranked[query-1]['gradient_dot']}
    if p['selection'].exists():
        assert read_json(p['selection'])==result,'Frozen selection changed'
    else:write_json(p['selection'],result)
    print(json.dumps({'stage':'select','round':round_number,'budget':len(ids),
                      'pseudo_label_counts':result['pseudo_label_counts']}),flush=True)
    return result


def materialize(round_number):
    """Use the offline label oracle only for the already frozen queried IDs."""
    p=paths(round_number)
    selection=read_json(p['selection'])
    assert selection['score_manifest_sha256']==sha256(p['score_meta'])
    assert selection['query_budget'] in (2000,14000)
    known,_,known_source=known_and_model(round_number)
    pool=pool_rows();by_id={r['id']:r for r in pool}
    assert set(selection['ids'])<=set(by_id)
    oracle=read_json(LABELS)  # First read of true labels for this round's candidates.
    assert all(oracle[i]==y for i,y in known.items())
    labels={**known,**{i:oracle[i] for i in selection['new_ids']}}
    assert len(labels)==selection['query_budget'] and set(labels)==set(selection['ids'])
    rows=[{**by_id[i],'label':labels[i],'source_type':'real_gradient_active'}
          for i in selection['ids']]
    shared.validate(rows,selection['query_budget'])
    rows.sort(key=lambda r:digest(['gradient_active_order',SEED,r['id']]))
    dest=p['training'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'protocol.json').exists():
        shared.verify(dest)
        return read_json(dest/'protocol.json')
    write_rows(dest/'training.jsonl',rows)
    cfg=config(ROOT/'configs/main.json')
    source_files=[POOL,known_source,p['scores'],p['score_meta'],p['selection'],LABELS]
    code_files=[Path(__file__),HERE/'stage1_interactive.sbatch',HERE/'stage2_interactive.sbatch',
                Path(shared.__file__)]+[ROOT/'g4'/f for f in
                ('models.py','common.py','metrics.py','interruption.py')]
    protocol={'arm':arm(round_number),'created_utc':shared.now(),
              'dataset_sha256':sha256(dest/'training.jsonl'),
              'sources_sha256':{str(x):sha256(x) for x in source_files},
              'code_sha256':{str(x):sha256(x) for x in code_files},
              'model':cfg['model'],'seed':SEED,'student_rows':selection['query_budget'],
              'label_counts':dict(Counter(r['label'] for r in rows)),
              'source_counts':{'real_gradient_active':len(rows)},
              'class_weights':{0:1.,1:1.},'loss':'Ordinary mean cross entropy.',
              'fresh_initialization':True,'max_fits':1,
              'evaluation':'Frozen dev2000; test8022 only after final 14k selection and fit.',
              'selection':'Two-stage real-pool AL, pseudo-label head-gradient dot to known-label reference.',
              'label_budget':selection['query_budget'],
              'no_leakage':'Private candidate labels opened only after selected IDs were saved.',
              'limitations':'Reference gradients are in-sample and may be weak; one seed; dev/test reused in project.'}
    write_json(dest/'protocol.json',protocol)
    shared.status(dest,'ready',rows=len(rows),labels=protocol['label_counts'])
    shared.verify(dest)
    return protocol


def train_round(round_number):
    assert os.environ.get('SLURM_JOB_ID')
    materialize(round_number)
    result=shared.train(arm(round_number),OUT)
    print(json.dumps({'stage':'train','round':round_number,
                      'dev_accuracy':result['dev_metrics']['accuracy'],
                      'job_id':result['job_id']}),flush=True)
    return result


def evaluate_final():
    assert os.environ.get('SLURM_JOB_ID')
    dest=paths(2)['training']
    fit=read_json(dest/'result.json')
    report_path=dest/'test_result.json'
    if report_path.exists():return read_json(report_path)
    manifest=read_json(PREPARED/'manifest.json')
    for name in ('test.jsonl','private/test_labels.json'):
        assert sha256(PREPARED/name)==manifest['files'][name]
    test=read_rows(PREPARED/'test.jsonl');truth=read_json(PREPARED/'private/test_labels.json')
    assert len(test)==len(truth)==8022
    wrapper=load_model(fit['model_path'],'cuda')
    probabilities=wrapper.predict(test)
    predictions=sorted([{'id':r['id'],'group':r['group'],'y':truth[r['id']],'p':float(pr)}
                        for r,pr in zip(test,probabilities)],key=lambda r:r['id'])
    write_rows(dest/'test_predictions.jsonl',predictions)
    metric=scores([r['y'] for r in predictions],[r['p'] for r in predictions])
    result={'state':'complete','job_id':os.environ['SLURM_JOB_ID'],
            'dev_metrics':fit['dev_metrics'],'test_metrics':metric,
            'fit_sha256':sha256(dest/'result.json'),
            'predictions_sha256':sha256(dest/'test_predictions.jsonl')}
    write_json(report_path,result)
    print(json.dumps({'stage':'test','gradient_14k_accuracy':metric['accuracy']}),flush=True)
    del wrapper
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    return result


def analyze():
    new=read_json(paths(2)['training']/'test_result.json')
    prior=read_json(BASELINE)['models']
    report={'state':'complete','gradient_active_14k':new,
            'uncertainty_active_14k':prior['s101_uncertainty_14000'],
            'full_real_20k':prior['s101_full_20000'],
            'gradient_minus_uncertainty_test_pp':100*(new['test_metrics']['accuracy']-
                                                      prior['s101_uncertainty_14000']['test']['accuracy']),
            'selection_sha256':{str(k):sha256(paths(k)['selection']) for k in (1,2)},
            'limitations':['One training seed.','Pseudo-label gradients can have wrong directions.',
                           'Reference is the current labeled training set, not an independent validation set.',
                           'Dev/test reused in prior project experiments.']}
    write_json(OUT/'comparison.json',report)
    print(json.dumps({'stage':'analyze','gradient_test':new['test_metrics']['accuracy'],
                      'uncertainty_test':prior['s101_uncertainty_14000']['test']['accuracy'],
                      'difference_pp':report['gradient_minus_uncertainty_test_pp']}),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('preflight','stage1','stage2','analyze'))
    args=parser.parse_args()
    if args.stage=='preflight':print(json.dumps(preflight()),flush=True)
    elif args.stage=='stage1':
        preflight();score(1);select(1);materialize(1);train_round(1)
    elif args.stage=='stage2':
        preflight();assert (paths(1)['training']/'result.json').is_file()
        score(2);select(2);materialize(2);train_round(2);evaluate_final();analyze()
    else:analyze()


if __name__=='__main__':main()
