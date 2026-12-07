"""Matched v5 comparison: style-matched contrast1000 + exact old AL1000."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

from g4.common import ROOT, config, digest, norm, read_json, read_rows, sha256, write_json, write_rows
from g4.metrics import paired_interval, scores
from experiments.distribution_synthesis_v3 import training as shared

HERE = Path(__file__).resolve().parent
SYN = ROOT/'outputs/contrastive_synthesis_v2/run_2026-12-03_style_matched'
OLD = ROOT/'outputs/distribution_synthesis_v5_mix/run_2026-11-13_bestsynthetic_AL'
RUN = ROOT/'outputs/contrastive_synthesis_v2/style_matched_AL2000_compare_v1'
ARM = 'stylecontrast_AL2000'
DEST = RUN/'training'/ARM


def prepare():
    if (DEST/'protocol.json').exists():
        return shared.verify(DEST)
    old = shared.verify(OLD/'training/bestsynthetic_AL2000')
    old_rows = read_rows(OLD/'training/bestsynthetic_AL2000/training.jsonl')
    al = [r for r in old_rows if r['source_type']=='real_active_learning']
    assert len(al)==1000 and len(old_rows)==2000
    assert {r['id'] for r in al} == {r['id'] for r in read_rows(shared.RAG)}
    syn = read_rows(SYN/'selected_1000.jsonl')
    manifest = read_json(SYN/'dataset_manifest.json')
    assert len(syn)==1000 and manifest['rows']==1000
    assert manifest['sha256']==sha256(SYN/'selected_1000.jsonl')
    assert all(r['quality_status']=='blind_label_consistent_format_notes_unverified'
               and r['proposed_label']==r['label'] for r in syn)
    assert len({r['seed_id'] for r in syn})==manifest['unique_seeds']==1000
    original = read_rows(ROOT/'outputs/distribution_synthesis_v5/run_2026-11-13_AL_format_first/selected_1000.jsonl')
    assert Counter(r['source_cluster'] for r in syn)==Counter(r['source_cluster'] for r in original)
    assert {r['id'] for r in syn}.isdisjoint({r['id'] for r in al})
    rows=[{**r,'source_type':'synthetic_style_matched_contrast'} for r in syn]+al
    labels=shared.validate(rows,2000)
    rows.sort(key=lambda r:digest(['followup_order',101,r['id']]))
    DEST.mkdir(parents=True,exist_ok=True)
    write_rows(DEST/'training.jsonl',rows)
    sources=[SYN/'selected_1000.jsonl',SYN/'dataset_manifest.json',shared.RAG,
             ROOT/'outputs/distribution_synthesis_v5/run_2026-11-13_AL_format_first/selected_1000.jsonl',
             OLD/'training/bestsynthetic_AL2000/training.jsonl',
             OLD/'training/bestsynthetic_AL2000/protocol.json',
             OLD/'training/bestsynthetic_AL2000/result.json']
    code=[Path(__file__),HERE/'train_mix_interactive.sbatch',Path(shared.__file__)]+[
        ROOT/'g4'/f for f in ('models.py','common.py','metrics.py','interruption.py')]
    protocol={'arm':ARM,'created_utc':shared.now(),
              'dataset_sha256':sha256(DEST/'training.jsonl'),
              'sources_sha256':{str(p):sha256(p) for p in sources},
              'code_sha256':{str(p):sha256(p) for p in code},
              'model':config(ROOT/'configs/main.json')['model'],'seed':101,
              'student_rows':2000,'label_counts':labels,
              'source_counts':dict(Counter(r['source_type'] for r in rows)),
              'class_weights':{0:1.,1:1.},
              'loss':'Ordinary mean cross entropy; no reweighting or resampling.',
              'fresh_initialization':True,
              'evaluation':'Same frozen dev2000 and test8022; threshold 0.5; paired comparison with old v5+AL model.',
              'max_fits':1,
              'resource_policy':'Single interactive GPU job; 1 GPU, 4 CPUs, 4 GiB RAM, 5 minutes.',
              'comparison_limit':'Initial seed slots, source-cluster quotas, AL style references, label policy and screening match v5; replacement seeds can differ after rejection. The prompt adds optional local AL-versus-ordinary contrast. Final content audit remains incomplete; this is exploratory.'}
    assert protocol['model']==old['model'] and protocol['seed']==old['seed']
    write_json(DEST/'protocol.json',protocol)
    shared.status(DEST,'ready',rows=2000,labels=labels)
    return shared.verify(DEST)


def train_and_evaluate():
    assert os.environ.get('SLURM_JOB_ID'), 'GPU allocation required'
    prepare()
    fit=shared.train(ARM,RUN)
    report_path=RUN/'comparison.json'
    if report_path.exists():
        return read_json(report_path)
    old_fit=read_json(OLD/'training/bestsynthetic_AL2000/result.json')
    cfg=config(ROOT/'configs/main.json')
    prepared=Path(cfg['prepared'])
    manifest=read_json(prepared/'manifest.json')
    for name in ('test.jsonl','private/test_labels.json','dev.jsonl','private/dev_labels.json'):
        assert sha256(prepared/name)==manifest['files'][name]
    from g4.models import load_model
    model=load_model(fit['model_path'],'cuda')
    test=read_rows(prepared/'test.jsonl')
    truth=read_json(prepared/'private/test_labels.json')
    assert len(test)==len(truth)==8022
    p=model.predict(test)
    new=sorted([{'id':r['id'],'group':r['group'],'y':truth[r['id']],'p':float(x)}
                for r,x in zip(test,p)],key=lambda r:r['id'])
    out=RUN/'test';out.mkdir(parents=True,exist_ok=True)
    write_rows(out/'new_predictions.jsonl',new)
    old_path=OLD/'test_once/bestsynthetic_AL2000_predictions.jsonl'
    old=sorted(read_rows(old_path),key=lambda r:r['id'])
    assert [(r['id'],r['group'],r['y']) for r in new]==[(r['id'],r['group'],r['y']) for r in old]
    y=[r['y'] for r in new];groups=[r['group'] for r in new]
    new_test=scores(y,[r['p'] for r in new]);old_test=scores(y,[r['p'] for r in old])
    paired_test=paired_interval([[r['p'] for r in new]],[[r['p'] for r in old]],y,groups,
                                iterations=cfg['bootstrap_iterations'])
    dev_truth=read_json(prepared/'private/dev_labels.json')
    new_dev=sorted(read_rows(DEST/'dev_predictions.jsonl'),key=lambda r:r['id'])
    old_dev=sorted(read_rows(OLD/'training/bestsynthetic_AL2000/dev_predictions.jsonl'),key=lambda r:r['id'])
    assert [(r['id'],r['group']) for r in new_dev]==[(r['id'],r['group']) for r in old_dev]
    dy=[dev_truth[r['id']] for r in new_dev]
    paired_dev=paired_interval([[r['p'] for r in new_dev]],[[r['p'] for r in old_dev]],dy,
                               [r['group'] for r in new_dev],iterations=cfg['bootstrap_iterations'])
    report={'state':'complete','job_id':os.environ['SLURM_JOB_ID'],
            'train_rows':2000,'new_synthetic':1000,'same_original_AL':1000,
            'seed':101,'new_dev_metrics':fit['dev_metrics'],'old_dev_metrics':old_fit['dev_metrics'],
            'new_test_metrics':new_test,'old_test_metrics':old_test,
            'dev_accuracy_delta_pp':100*(fit['dev_metrics']['accuracy']-old_fit['dev_metrics']['accuracy']),
            'test_accuracy_delta_pp':100*(new_test['accuracy']-old_test['accuracy']),
            'paired_dev':paired_dev,'paired_test':paired_test,
            'new_fit_result_sha256':sha256(DEST/'result.json'),
            'old_fit_result_sha256':sha256(OLD/'training/bestsynthetic_AL2000/result.json'),
            'new_test_predictions_sha256':sha256(out/'new_predictions.jsonl'),
            'old_test_predictions_sha256':sha256(old_path),
            'interpretation_limit':'One training seed. The dev and test sets have been reused across prior exploratory studies. Original seed slots and broad controls match v5, but replacement seeds and specific generated texts can differ. Final content audit remains incomplete; no single prompt mechanism is causally isolated.'}
    write_json(report_path,report)
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('prepare','run'))
    a=p.parse_args()
    if a.stage=='prepare':
        x=prepare();print(json.dumps({'state':'ready','rows':x['student_rows'],
                                      'labels':x['label_counts'],'sources':x['source_counts']}))
    else:
        x=train_and_evaluate()
        print(json.dumps({k:v for k,v in x.items() if not k.startswith('paired_')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
