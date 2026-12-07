"""Train from only 500 synthetic rows selected by entropy or matched random draw."""
import argparse
import gc
import json
import os
from collections import Counter
from pathlib import Path

from g4.common import ROOT, config, digest, read_json, read_rows, sha256, write_json, write_rows
from g4.metrics import paired_interval, scores
from experiments.distribution_synthesis_v3 import training as shared
from . import pipeline as source

HERE=Path(__file__).resolve().parent
OUT=source.OUT/'pure_synthetic500'
METHODS=source.METHODS
POLICIES=source.POLICIES


def arm_name(method,policy):
    return f'{method}_{policy}_synthetic500'


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    frozen=read_json(source.OUT/'selection.json')
    assert frozen['subset_size']==500
    cfg=config(ROOT/'configs/main.json')
    summary={}
    for method in METHODS:
        for policy in POLICIES:
            parent_arm=f'{method}_{policy}_AL1500'
            parent_dest=source.OUT/'training'/parent_arm
            parent_protocol=shared.verify(parent_dest)
            old_rows=read_rows(parent_dest/'training.jsonl')
            rows=[r for r in old_rows if r['source_type']!='real_active_learning']
            assert len(old_rows)==1500 and len(rows)==500
            assert len({r['seed_id'] for r in rows})==500
            labels=shared.validate(rows,500)
            rows.sort(key=lambda r:digest(['followup_order',101,r['id']]))
            arm=arm_name(method,policy)
            dest=OUT/'training'/arm
            dest.mkdir(parents=True,exist_ok=True)
            if (dest/'protocol.json').exists():
                shared.verify(dest)
                summary[arm]={'rows':500,'label_counts':labels}
                continue
            write_rows(dest/'training.jsonl',rows)
            inputs=[source.OUT/'selection.json',source.OUT/'score_manifest.json',
                    parent_dest/'training.jsonl',parent_dest/'protocol.json',source.SYN[method]]
            code=[Path(__file__),HERE/'pure_train_interactive.sbatch',Path(shared.__file__)]+[
                ROOT/'g4'/f for f in ('models.py','common.py','metrics.py','interruption.py')]
            p={'arm':arm,'created_utc':shared.now(),'dataset_sha256':sha256(dest/'training.jsonl'),
               'sources_sha256':{str(f):sha256(f) for f in inputs},
               'code_sha256':{str(f):sha256(f) for f in code},
               'model':cfg['model'],'seed':101,'student_rows':500,'label_counts':labels,
               'source_counts':dict(Counter(r['source_type'] for r in rows)),
               'class_weights':{0:1.,1:1.},'loss':'Ordinary mean cross entropy; no weighting or resampling.',
               'fresh_initialization':True,'evaluation':'Frozen dev2000 and test8022, threshold0.5.',
               'selection':'Only synthetic rows; top-500 initial BERT entropy versus source-cluster/label-matched random-500.',
               'max_fits':1,'parent_data_sha256':parent_protocol['dataset_sha256'],
               'limitations':'Synthetic labels are not independent human gold. One train seed; repeated use of dev/test in the project.'}
            write_json(dest/'protocol.json',p)
            shared.status(dest,'ready',rows=500,labels=labels)
            shared.verify(dest)
            summary[arm]={'rows':500,'label_counts':labels}
    write_json(OUT/'preparation.json',{'state':'ready','arms':summary,
               'selection_sha256':sha256(source.OUT/'selection.json'),
               'note':'No real AL examples are present in any student training set.'})
    return summary


def train_method(method):
    assert method in METHODS and os.environ.get('SLURM_JOB_ID')
    prepare()
    from g4.models import load_model
    prepared=Path(config(ROOT/'configs/main.json')['prepared'])
    manifest=read_json(prepared/'manifest.json')
    for name in ('test.jsonl','private/test_labels.json'):
        assert sha256(prepared/name)==manifest['files'][name]
    test=read_rows(prepared/'test.jsonl');truth=read_json(prepared/'private/test_labels.json')
    assert len(test)==len(truth)==8022
    for policy in POLICIES:
        arm=arm_name(method,policy)
        dest=OUT/'training'/arm
        fit=shared.train(arm,OUT)
        report_path=dest/'test_result.json'
        if report_path.exists():
            print(json.dumps({'arm':arm,'state':'already_complete'}),flush=True)
            continue
        model=load_model(fit['model_path'],'cuda')
        probs=model.predict(test)
        prediction=sorted([{'id':r['id'],'group':r['group'],'y':truth[r['id']],'p':float(p)}
                           for r,p in zip(test,probs)],key=lambda r:r['id'])
        write_rows(dest/'test_predictions.jsonl',prediction)
        metric=scores([r['y'] for r in prediction],[r['p'] for r in prediction])
        report={'state':'complete','arm':arm,'job_id':os.environ['SLURM_JOB_ID'],
                'dev_metrics':fit['dev_metrics'],'test_metrics':metric,
                'fit_sha256':sha256(dest/'result.json'),
                'predictions_sha256':sha256(dest/'test_predictions.jsonl')}
        write_json(report_path,report)
        print(json.dumps({'arm':arm,'dev_accuracy':fit['dev_metrics']['accuracy'],
                          'test_accuracy':metric['accuracy']}),flush=True)
        del model
        gc.collect()
        import torch
        torch.cuda.empty_cache()


def analyze():
    selection=read_json(source.OUT/'selection.json')
    cfg=config(ROOT/'configs/main.json')
    result={'state':'complete','student_data':'500 synthetic examples only; no real AL rows',
            'scorer':str(source.SCORER),'selection_sha256':sha256(source.OUT/'selection.json'),
            'methods':{},'limitations':['One student training seed (101).',
            'Dev/test reused across project exploration.',
            'Entropy is scorer-specific and does not certify difficulty or label correctness.']}
    for method in METHODS:
        high_arm=arm_name(method,'uncertain')
        rand_arm=arm_name(method,'matched_random')
        high_result=read_json(OUT/'training'/high_arm/'test_result.json')
        rand_result=read_json(OUT/'training'/rand_arm/'test_result.json')
        high=sorted(read_rows(OUT/'training'/high_arm/'test_predictions.jsonl'),key=lambda r:r['id'])
        rand=sorted(read_rows(OUT/'training'/rand_arm/'test_predictions.jsonl'),key=lambda r:r['id'])
        assert [(r['id'],r['group'],r['y']) for r in high]==[(r['id'],r['group'],r['y']) for r in rand]
        pair=paired_interval([[r['p'] for r in high]],[[r['p'] for r in rand]],
                             [r['y'] for r in high],[r['group'] for r in high],
                             iterations=cfg['bootstrap_iterations'])
        result['methods'][method]={'uncertain':high_result,'matched_random':rand_result,
            'selection':selection['methods'][method],
            'uncertain_minus_random_test_pp':100*(high_result['test_metrics']['accuracy']-rand_result['test_metrics']['accuracy']),
            'paired_test':pair}
    write_json(OUT/'comparison.json',result)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('prepare','train','analyze'))
    p.add_argument('--method',choices=METHODS)
    args=p.parse_args()
    if args.stage=='prepare':print(json.dumps(prepare(),ensure_ascii=False))
    elif args.stage=='train':
        if args.method is None:p.error('--method is required for train')
        train_method(args.method)
    else:
        x=analyze();print(json.dumps({'state':x['state'],'methods':{
            k:{'uncertain_test':v['uncertain']['test_metrics']['accuracy'],
               'random_test':v['matched_random']['test_metrics']['accuracy'],
               'delta_pp':v['uncertain_minus_random_test_pp']}
            for k,v in x['methods'].items()}},ensure_ascii=False))


if __name__=='__main__':main()
