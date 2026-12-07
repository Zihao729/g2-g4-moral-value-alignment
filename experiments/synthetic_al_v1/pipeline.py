"""Score, select, train, and compare uncertainty-selected synthetic subsets.

Both synthetic pools are scored by the same initial real-1k BERT, which was
trained before either synthetic set existed. Selection never reads dev/test.
"""
import argparse
import gc
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

from g4.common import ROOT, config, digest, norm, read_json, read_rows, sha256, write_json, write_rows
from g4.metrics import paired_interval, scores
from experiments.distribution_synthesis_v3 import training as shared

HERE = Path(__file__).resolve().parent
OUT = ROOT/'outputs/synthetic_al_v1/uncertainty500_vs_matched_random500'
SCORER = Path('/path/to/model_storage/g4_checkpoints/care_bert_main_v1/a26fd9cf33369d6c/s101_shared_1000')
SYN = {
    'style': ROOT/'outputs/distribution_synthesis_v5/run_2026-11-13_AL_format_first/selected_1000.jsonl',
    'contrast': ROOT/'outputs/contrastive_synthesis_v2/run_2026-12-03_style_matched/selected_1000.jsonl',
}
OLD_TRAIN = ROOT/'outputs/distribution_synthesis_v5_mix/run_2026-11-13_bestsynthetic_AL/training/bestsynthetic_AL2000/training.jsonl'
POLICIES = ('uncertain', 'matched_random')
METHODS = tuple(SYN)
N_SELECT = 500


def entropy(p):
    p = min(max(float(p), 1e-12), 1-1e-12)
    return -(p*math.log2(p)+(1-p)*math.log2(1-p))


def describe(rows):
    e = np.asarray([r['entropy_bits'] for r in rows], dtype=float)
    return {'n': len(rows), 'entropy_mean': float(e.mean()),
            'entropy_median': float(np.median(e)),
            'entropy_q10_q25_q75_q90': np.quantile(e, [.1,.25,.75,.9]).tolist(),
            'label_counts': dict(Counter(r['label'] for r in rows)),
            'agreement_with_synthetic_label': float(np.mean([int(r['p']>=.5)==r['label'] for r in rows]))}


def score_sets():
    assert os.environ.get('SLURM_JOB_ID'), 'Use a GPU allocation for scoring'
    OUT.mkdir(parents=True, exist_ok=True)
    meta_path = OUT/'score_manifest.json'
    if meta_path.exists():
        meta = read_json(meta_path)
        for path, expected in meta['sources_sha256'].items():
            assert sha256(path)==expected, path
        for method in METHODS:
            assert sha256(OUT/f'{method}_scores.jsonl')==meta['score_sha256'][method]
        return meta
    rows = {method: read_rows(path) for method,path in SYN.items()}
    assert all(len(pool)==len({r['id'] for r in pool})==1000 for pool in rows.values())
    from g4.models import load_model
    model = load_model(SCORER, 'cuda')
    summaries = {}; hashes = {}
    for method,pool in rows.items():
        p = model.predict(pool)
        scored = [{'id':r['id'],'label':r['label'],'source_cluster':r['source_cluster'],
                   'p':float(q),'entropy_bits':entropy(q)} for r,q in zip(pool,p)]
        assert len(scored)==1000 and all(0<=r['entropy_bits']<=1 for r in scored)
        path = OUT/f'{method}_scores.jsonl'
        write_rows(path, scored)
        hashes[method] = sha256(path)
        summaries[method] = describe(scored)
        print(json.dumps({'method':method, **summaries[method]}, ensure_ascii=False), flush=True)
    del model
    gc.collect()
    meta = {'state':'complete','job_id':os.environ['SLURM_JOB_ID'],
            'scorer':str(SCORER),'scorer_training':'Initial BERT on shared real 1,000; neither synthetic pool was in its training set.',
            'sources_sha256':{str(path):sha256(path) for path in [*SYN.values(),SCORER/'artifact.json']},
            'score_sha256':hashes,'summary':summaries,'test_access':False,
            'interpretation':'Predictive entropy is uncertainty of this frozen scorer, not objective difficulty or guaranteed training value.'}
    write_json(meta_path,meta)
    return meta


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    report_path=OUT/'selection.json'
    if report_path.exists():
        report=read_json(report_path)
        for arm in report['arms']:
            shared.verify(OUT/'training'/arm)
        return report
    meta=read_json(OUT/'score_manifest.json')
    for path, expected in meta['sources_sha256'].items():
        assert sha256(path)==expected, path
    al=[r for r in read_rows(OLD_TRAIN) if r['source_type']=='real_active_learning']
    assert len(al)==1000 and {r['id'] for r in al}=={r['id'] for r in read_rows(shared.RAG)}
    score_sets_by_method={}
    arm_data={}; selection={}
    for method, syn_path in SYN.items():
        pool=read_rows(syn_path)
        by_id={r['id']:r for r in pool}
        scored=read_rows(OUT/f'{method}_scores.jsonl')
        assert sha256(OUT/f'{method}_scores.jsonl')==meta['score_sha256'][method]
        assert set(by_id)=={r['id'] for r in scored}
        top=sorted(scored,key=lambda r:(-r['entropy_bits'],r['id']))[:N_SELECT]
        counts=Counter((r['source_cluster'],r['label']) for r in top)
        random=[]
        for key,n in sorted(counts.items()):
            candidates=[r for r in scored if (r['source_cluster'],r['label'])==key]
            chosen=sorted(candidates,key=lambda r:digest(['matched_random',101,method,r['id']]))[:n]
            assert len(chosen)==n
            random.extend(chosen)
        assert len(top)==len(random)==N_SELECT
        assert Counter((r['source_cluster'],r['label']) for r in random)==counts
        score_sets_by_method[method]=(top,random)
        selection[method]={'full_pool':describe(scored),'uncertain500':describe(top),
                           'matched_random500':describe(random),
                           'uncertain_min_entropy':min(r['entropy_bits'] for r in top),
                           'subset_overlap':len({r['id'] for r in top}&{r['id'] for r in random}),
                           'strata_counts':{f'c{c:02d}_label{y}':n for (c,y),n in sorted(counts.items())}}
        for policy,selected in zip(POLICIES,(top,random)):
            arm=f'{method}_{policy}_AL1500'
            arm_data[arm]=([{**by_id[r['id']], 'source_type':f'{method}_{policy}_synthetic'} for r in selected],al)
    report={'state':'selected','scorer':str(SCORER),'subset_size':N_SELECT,
            'policy':'Top 500 entropy per synthetic set; deterministic random 500 matched exactly on source-cluster and synthetic label counts. No dev/test score used in selection.',
            'methods':selection,'arms':list(arm_data),
            'source_sha256':{str(p):sha256(p) for p in [*SYN.values(),OLD_TRAIN,OUT/'score_manifest.json']}}
    write_json(report_path,report)
    cfg=config(ROOT/'configs/main.json')
    for arm,(synthetic,real) in arm_data.items():
        dest=OUT/'training'/arm
        dest.mkdir(parents=True,exist_ok=True)
        rows=synthetic+real
        labels=shared.validate(rows,1500)
        assert len({r['seed_id'] for r in synthetic})==N_SELECT
        rows.sort(key=lambda r:digest(['followup_order',101,r['id']]))
        write_rows(dest/'training.jsonl',rows)
        code=[Path(__file__),HERE/'train_interactive.sbatch',Path(shared.__file__)]+[
            ROOT/'g4'/f for f in ('models.py','common.py','metrics.py','interruption.py')]
        protocol={'arm':arm,'created_utc':shared.now(),'dataset_sha256':sha256(dest/'training.jsonl'),
                  'sources_sha256':{str(p):sha256(p) for p in [report_path,OUT/'score_manifest.json',
                      OUT/f'{arm.split("_")[0]}_scores.jsonl',SYN[arm.split('_')[0]],OLD_TRAIN]},
                  'code_sha256':{str(p):sha256(p) for p in code},
                  'model':cfg['model'],'seed':101,'student_rows':1500,'label_counts':labels,
                  'source_counts':dict(Counter(r['source_type'] for r in rows)),
                  'class_weights':{0:1.,1:1.},'loss':'Ordinary mean cross entropy; no weighting or resampling.',
                  'fresh_initialization':True,'evaluation':'Same frozen dev2000 and test8022, threshold0.5.',
                  'max_fits':1,'selection':'Frozen initial real-1k BERT entropy; 500 of 1000 synthetic examples.',
                  'control':'Matched random500 has exactly the same source-cluster and synthetic-label counts as uncertain500 within each method.',
                  'limitations':'Synthetic labels are Luna-checked rather than independent human gold; development and test sets have been reused across project experiments.'}
        write_json(dest/'protocol.json',protocol)
        shared.status(dest,'ready',rows=1500,labels=labels)
        shared.verify(dest)
    return report


def train_method(method):
    assert method in METHODS
    assert os.environ.get('SLURM_JOB_ID'), 'Use a GPU allocation for fitting'
    prepare()
    from g4.models import load_model
    prepared=Path(config(ROOT/'configs/main.json')['prepared'])
    manifest=read_json(prepared/'manifest.json')
    for name in ('test.jsonl','private/test_labels.json'):
        assert sha256(prepared/name)==manifest['files'][name]
    test=read_rows(prepared/'test.jsonl');truth=read_json(prepared/'private/test_labels.json')
    assert len(test)==len(truth)==8022
    for policy in POLICIES:
        arm=f'{method}_{policy}_AL1500'
        dest=OUT/'training'/arm
        fit=shared.train(arm,OUT)
        result_path=dest/'test_result.json'
        if result_path.exists():
            print(json.dumps({'arm':arm,'state':'already_complete'}),flush=True)
            continue
        model=load_model(fit['model_path'],'cuda')
        p=model.predict(test)
        prediction=[{'id':r['id'],'group':r['group'],'y':truth[r['id']],'p':float(q)} for r,q in zip(test,p)]
        prediction.sort(key=lambda r:r['id'])
        write_rows(dest/'test_predictions.jsonl',prediction)
        metric=scores([r['y'] for r in prediction],[r['p'] for r in prediction])
        result={'state':'complete','arm':arm,'job_id':os.environ['SLURM_JOB_ID'],
                'dev_metrics':fit['dev_metrics'],'test_metrics':metric,
                'fit_sha256':sha256(dest/'result.json'),
                'predictions_sha256':sha256(dest/'test_predictions.jsonl')}
        write_json(result_path,result)
        print(json.dumps({'arm':arm,'dev_accuracy':fit['dev_metrics']['accuracy'],
                          'test_accuracy':metric['accuracy']}),flush=True)
        del model
        gc.collect()
        import torch
        torch.cuda.empty_cache()


def analyze():
    selection=read_json(OUT/'selection.json')
    cfg=config(ROOT/'configs/main.json')
    result={'state':'complete','selection_sha256':sha256(OUT/'selection.json'),
            'methods':{},'limitations':['One student training seed (101).','The dev/test sets have been reused in earlier exploratory experiments.',
            'Entropy is model-specific and does not certify label validity or training value.']}
    for method in METHODS:
        arms={}
        for policy in POLICIES:
            arm=f'{method}_{policy}_AL1500'
            arms[policy]=read_json(OUT/'training'/arm/'test_result.json')
        high=sorted(read_rows(OUT/'training'/f'{method}_uncertain_AL1500'/'test_predictions.jsonl'),key=lambda r:r['id'])
        rand=sorted(read_rows(OUT/'training'/f'{method}_matched_random_AL1500'/'test_predictions.jsonl'),key=lambda r:r['id'])
        assert [(r['id'],r['group'],r['y']) for r in high]==[(r['id'],r['group'],r['y']) for r in rand]
        y=[r['y'] for r in high];groups=[r['group'] for r in high]
        pair=paired_interval([[r['p'] for r in high]],[[r['p'] for r in rand]],y,groups,
                             iterations=cfg['bootstrap_iterations'])
        result['methods'][method]={'selection':selection['methods'][method],
                                   'uncertain':arms['uncertain'],'matched_random':arms['matched_random'],
                                   'uncertain_minus_random_test_pp':100*(arms['uncertain']['test_metrics']['accuracy']-arms['matched_random']['test_metrics']['accuracy']),
                                   'paired_test':pair}
    write_json(OUT/'comparison.json',result)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('score','prepare','train','analyze'))
    p.add_argument('--method',choices=METHODS)
    a=p.parse_args()
    if a.stage=='score': r=score_sets()
    elif a.stage=='prepare':r=prepare()
    elif a.stage=='train':
        if not a.method:p.error('--method is required for train')
        train_method(a.method);return
    else:r=analyze()
    print(json.dumps({k:v for k,v in r.items() if k not in ('methods','summary')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
