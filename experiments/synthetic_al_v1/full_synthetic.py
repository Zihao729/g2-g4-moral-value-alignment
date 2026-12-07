"""Pure synthetic 1000: evaluate existing style model and fit contrast model."""
import argparse
import gc
import json
import os
from collections import Counter
from pathlib import Path

from g4.common import ROOT, config, digest, read_json, read_rows, sha256, write_json, write_rows
from g4.metrics import paired_interval, scores
from experiments.distribution_synthesis_v3 import training as shared

HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/synthetic_al_v1/full_synthetic1000_compare'
OLD=ROOT/'outputs/distribution_synthesis_v5/run_2026-11-13_AL_format_first/training/ALformat1000'
SYN=ROOT/'outputs/contrastive_synthesis_v2/run_2026-12-03_style_matched/selected_1000.jsonl'
SYN_MANIFEST=SYN.parent/'dataset_manifest.json'
ARM='contrast_synthetic1000'
DEST=OUT/'training'/ARM


def prepare():
    if (DEST/'protocol.json').exists():return shared.verify(DEST)
    old=shared.verify(OLD)
    manifest=read_json(SYN_MANIFEST)
    assert manifest['rows']==manifest['unique_seeds']==1000
    assert sha256(SYN)==manifest['sha256']
    syn=read_rows(SYN)
    assert len(syn)==len({r['id'] for r in syn})==len({r['seed_id'] for r in syn})==1000
    assert all(r['quality_status']=='blind_label_consistent_format_notes_unverified'
               and r['proposed_label']==r['label'] for r in syn)
    rows=[{**r,'source_type':'contrast_synthetic_only'} for r in syn]
    labels=shared.validate(rows,1000)
    rows.sort(key=lambda r:digest(['followup_order',101,r['id']]))
    DEST.mkdir(parents=True,exist_ok=True)
    write_rows(DEST/'training.jsonl',rows)
    inputs=[SYN,SYN_MANIFEST,OLD/'training.jsonl',OLD/'protocol.json',OLD/'result.json']
    code=[Path(__file__),HERE/'full_synthetic_interactive.sbatch',Path(shared.__file__)]+[
        ROOT/'g4'/f for f in ('models.py','common.py','metrics.py','interruption.py')]
    p={'arm':ARM,'created_utc':shared.now(),'dataset_sha256':sha256(DEST/'training.jsonl'),
       'sources_sha256':{str(f):sha256(f) for f in inputs},
       'code_sha256':{str(f):sha256(f) for f in code},
       'model':config(ROOT/'configs/main.json')['model'],'seed':101,
       'student_rows':1000,'label_counts':labels,'source_counts':dict(Counter(r['source_type'] for r in rows)),
       'class_weights':{0:1.,1:1.},'loss':'Ordinary mean cross entropy; no weighting or resampling.',
       'fresh_initialization':True,'evaluation':'Same frozen dev2000 and test8022, threshold0.5.',
       'max_fits':1,'comparison':'Existing style-synthetic-only 1000 model versus new contrast-synthetic-only 1000 model.',
       'limitations':'One train seed; dev/test reused in project; generated labels are same-model Luna checked, not human gold.'}
    assert p['model']==old['model'] and p['seed']==old['seed']
    write_json(DEST/'protocol.json',p)
    shared.status(DEST,'ready',rows=1000,labels=labels)
    return shared.verify(DEST)


def run():
    assert os.environ.get('SLURM_JOB_ID')
    prepare()
    fit=shared.train(ARM,OUT)
    report_path=OUT/'comparison.json'
    if report_path.exists():return read_json(report_path)
    cfg=config(ROOT/'configs/main.json')
    prepared=Path(cfg['prepared']);manifest=read_json(prepared/'manifest.json')
    for name in ('test.jsonl','private/test_labels.json','dev.jsonl','private/dev_labels.json'):
        assert sha256(prepared/name)==manifest['files'][name]
    test=read_rows(prepared/'test.jsonl');truth=read_json(prepared/'private/test_labels.json')
    assert len(test)==len(truth)==8022
    old_fit=read_json(OLD/'result.json')
    from g4.models import load_model
    predictions={};metrics={}
    for name,path in [('style',old_fit['model_path']),('contrast',fit['model_path'])]:
        model=load_model(path,'cuda')
        p=model.predict(test)
        rows=sorted([{'id':r['id'],'group':r['group'],'y':truth[r['id']],'p':float(q)}
                     for r,q in zip(test,p)],key=lambda r:r['id'])
        predictions[name]=rows
        metrics[name]=scores([r['y'] for r in rows],[r['p'] for r in rows])
        write_rows(OUT/f'{name}_test_predictions.jsonl',rows)
        del model
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    a=predictions['contrast'];b=predictions['style']
    assert [(r['id'],r['group'],r['y']) for r in a]==[(r['id'],r['group'],r['y']) for r in b]
    pair=paired_interval([[r['p'] for r in a]],[[r['p'] for r in b]],
                         [r['y'] for r in a],[r['group'] for r in a],
                         iterations=cfg['bootstrap_iterations'])
    report={'state':'complete','job_id':os.environ['SLURM_JOB_ID'],
            'training_data':'Each student trained on only its own synthetic 1000; no real AL rows.',
            'style_dev_metrics':old_fit['dev_metrics'],'style_test_metrics':metrics['style'],
            'contrast_dev_metrics':fit['dev_metrics'],'contrast_test_metrics':metrics['contrast'],
            'contrast_minus_style_test_pp':100*(metrics['contrast']['accuracy']-metrics['style']['accuracy']),
            'paired_test':pair,'style_existing_model_path':old_fit['model_path'],
            'contrast_new_model_path':fit['model_path'],
            'predictions_sha256':{name:sha256(OUT/f'{name}_test_predictions.jsonl') for name in predictions},
            'interpretation_limit':'One training seed; test set has been reused; generated labels are not independent human gold.'}
    write_json(report_path,report)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','run'))
    a=p.parse_args()
    if a.stage=='prepare':
        x=prepare();print(json.dumps({'state':'ready','rows':x['student_rows'],'labels':x['label_counts']}))
    else:
        x=run();print(json.dumps({'state':x['state'],'style_dev':x['style_dev_metrics']['accuracy'],
            'style_test':x['style_test_metrics']['accuracy'],
            'contrast_dev':x['contrast_dev_metrics']['accuracy'],
            'contrast_test':x['contrast_test_metrics']['accuracy']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
