"""Audit, freeze, submit one interactive allocation, and fit exactly two models."""
import argparse
import copy
import gc
import html
import json
import os
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from g4.common import ROOT, config, digest, norm, process_lock, read_json, read_rows, sha256, write_json, write_rows
from experiments.distribution_synthesis_v2.runner import DEFAULT_RUN, verify as verify_generation
from .quality import audit, check

HERE=Path(__file__).resolve().parent


def now():return datetime.now(timezone.utc).isoformat()


def update(run,state,**fields):
    out=run/'evaluation';out.mkdir(exist_ok=True);path=out/'training_status.json'
    current=read_json(path) if path.exists() else {}
    current.update(state=state,updated_utc=now(),**fields);write_json(path,current)
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><title>G4 两组训练进度</title><style>body{font:17px/1.7 system-ui;max-width:1050px;margin:35px auto;padding:20px}pre{white-space:pre-wrap;background:#f1f4f8;padding:16px}</style><h1>单条生成 A / 正负配对 B：两次固定训练</h1><p>每组1000条；同一原始BERT、seed101、3 epochs。一个interactive GPU分配，依次训练两个模型。<a href="quality_report.html">训练前质量检查</a> · <a href="result.json">最终比较JSON</a></p><pre>'+html.escape(json.dumps(current,ensure_ascii=False,indent=2))+'</pre></html>'
    temp=out/'training_progress.html.partial';temp.write_text(page);temp.replace(out/'training_progress.html')
    return current


def code_files():
    paths=list(HERE.glob('*.py'))+[ROOT/'g4'/n for n in ('models.py','common.py','metrics.py','interruption.py')]
    return {str(p):sha256(p) for p in paths}


def verify_protocol(run):
    out=run/'evaluation';p=read_json(out/'training_protocol.json')
    for path,expected in p['code_sha256'].items():check(sha256(path)==expected,'Training code changed: '+path)
    for name,expected in p['audit_sha256'].items():check(sha256(out/name)==expected,'Quality audit changed: '+name)
    for arm,expected in p['dataset_sha256'].items():check(sha256(p['dataset_paths'][arm])==expected,'Training dataset changed: '+arm)
    for arm,expected in p['generation_dataset_sha256'].items():check(sha256(run/arm/'selected_1000.jsonl')==expected,'Original generation export changed: '+arm)
    check(config(ROOT/'configs/main.json')['model']==p['model'],'Baseline training settings changed')
    check(sha256(run/'manifest.json')==p['generation_manifest_sha256'],'Generation manifest changed')
    return p


def prepare(run):
    out=run/'evaluation'
    if (out/'training_protocol.json').exists():return verify_protocol(run)
    generation=verify_generation(run)
    report=read_json(out/'quality_report.json');gate=read_json(out/'quality_gate.json')
    check(gate['passed'] and report['programmatic_checks_passed'],'Quality gate not passed')
    check(gate['quality_report_sha256']==sha256(out/'quality_report.json'),'Gate for a different audit')
    check(gate['dataset_sha256']==report['dataset_sha256'],'Gate for a different dataset')
    check(gate['campaign']==generation['campaign'],'Wrong generation campaign')
    check(not report['semantic_spotcheck_pending'],'Semantic inspection not completed')
    cfg=config(ROOT/'configs/main.json')
    original=read_json(ROOT/'outputs/distribution_synthesis_v1/batch_2026-11-12_ceil125pct/quick_1000/protocol.json')
    check(cfg['model']==original['training_model'],'Model settings differ from previous synthetic baseline')
    p={'version':'g4_two_synthetic_recipes_1000_v1','frozen_utc':now(),'campaign':generation['campaign'],
       'generation_manifest_sha256':sha256(run/'manifest.json'),'dataset_sha256':report['dataset_sha256'],
       'dataset_paths':report['dataset_paths'],'generation_dataset_sha256':report['generation_dataset_sha256'],
       'audit_sha256':{n:sha256(out/n) for n in ('quality_report.json','quality_gate.json','audit_examples.jsonl','exclusions.json')},
       'code_sha256':code_files(),'model':cfg['model'],'seed':101,'arms':['A','B'],'max_new_fits':2,
       'initialization':'Separate fresh original pretrained BERT for each arm; no real1000 checkpoint warm start',
       'student_data':{'A':1000,'B':1000},'real_student_training_rows':0,'historical_AL_reference_labels':1000,
       'evaluation':'Frozen 2000-example development set only; threshold0.5, no tuning or test-set selection',
       'metrics':['accuracy','balanced_accuracy','macro_f1','recall_negative','recall_nonnegative','confusion'],
       'resources':{'gpus':1,'cpus':4,'memory_gib':8,'wall_minutes':5,
                    'partitions':['gpuH200x8-interactive','gpuA100x8-interactive','gpuA100x4-interactive','gpuA40x4-interactive']},
       'comparison_limits':['Single training seed, exploratory comparison.','A and B differ in retrieval, seed coverage, pairing and class prior.','No independent gold audit of all generated labels.']}
    write_json(out/'training_protocol.json',p)
    update(run,'quality_checked_ready_to_submit',new_fits_planned=2,resources=p['resources'],dataset_rows={'A':1000,'B':1000})
    return verify_protocol(run)


def submit(run):
    p=prepare(run);out=run/'evaluation'
    with process_lock(out/'submission_lock'):
        record=out/'submission.json'
        if record.exists():return read_json(record)
        script=out/'train_interactive.sh'
        script.write_text('#!/bin/bash\nset -euo pipefail\n'
            'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4\n'
            'export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1\n'
            'export CUBLAS_WORKSPACE_CONFIG=:4096:8\n'
            'exec /usr/bin/python -u -m experiments.distribution_synthesis_v2_evaluation.runner train --run '+shlex.quote(str(run))+'\n')
        cmd=['sbatch','--parsable','--hold','--account=YOUR_SLURM_ACCOUNT',
             '--partition='+','.join(p['resources']['partitions']),'--nodes=1','--ntasks=1','--gpus=1',
             '--cpus-per-task=4','--mem=8G','--time=00:05:00','--no-requeue','--signal=B:USR1@30',
             '--job-name=g4_syn_AB1000','--chdir='+str(ROOT),
             '--output='+str(out/'train_%j.out'),'--error='+str(out/'train_%j.err'),str(script)]
        answer=subprocess.run(cmd,check=True,capture_output=True,text=True).stdout.strip()
        job=answer.split(';')[0];check(job.isdigit(),'Unexpected sbatch response')
        meta={'job_id':job,'submitted_utc':now(),'command':cmd,'protocol_sha256':sha256(out/'training_protocol.json'),
              'script_sha256':sha256(script),'dataset_sha256':p['dataset_sha256'],'fits':['A','B']}
        write_json(record,meta)
        subprocess.run(['scontrol','release',job],check=True,capture_output=True,text=True)
        update(run,'submitted_to_interactive',job_id=job,resources=p['resources'],new_fits_planned=2)
        return meta


def train_arm(run,arm,p,job):
    out=run/'evaluation';dest=out/arm;dest.mkdir(exist_ok=True)
    cfg=copy.deepcopy(config(ROOT/'configs/main.json'))
    cfg.update(name='care_bert_synthetic_AB1000_v2',kind='exploratory',run_dir=str(out))
    identity=digest({'protocol':p,'arm':arm,'dataset':p['dataset_sha256'][arm]})
    result_path=dest/'result.json'
    with process_lock(dest):
        if result_path.exists():
            result=read_json(result_path);check(result['run_identity']==identity,'Existing fit belongs to another experiment');return result
        selected=read_rows(p['dataset_paths'][arm])
        check(len(selected)==1000 and len({r['id'] for r in selected})==1000,'Invalid training count')
        rows=[{'id':r['id'],'group':digest(norm(r['context'])),'split':'train',
               'context':r['context'],'action':r['action']} for r in selected]
        labels=[r['label'] for r in selected]
        # Only text and final labels go to the student. Pair IDs, explanations and RAG do not.
        check(all(type(y) is int and y in (0,1) for y in labels),'Invalid labels')
        write_json(dest/'fit_protocol.json',{'run_identity':identity,'arm':arm,'dataset_sha256':p['dataset_sha256'][arm],
                   'seed':101,'model':cfg['model'],'fresh_initialization':True,'started_utc':now(),'job_id':job})
        update(run,'training_'+arm,job_id=job,active_arm=arm)
        from g4.models import train_fit
        wrapper,path,artifact=train_fit(cfg,identity,'s101_synthetic_'+arm+'_1000',101,rows,labels,rows)
        # Labels for real data are opened only AFTER fitting, solely for fixed dev evaluation.
        prepared=Path(cfg['prepared']);manifest=read_json(prepared/'manifest.json')
        for name in ('dev.jsonl','private/dev_labels.json'):
            check(sha256(prepared/name)==manifest['files'][name],'Development data changed')
        dev=read_rows(prepared/'dev.jsonl');truth=read_json(prepared/'private/dev_labels.json')
        check(len(dev)==2000,'Unexpected development set size')
        probabilities=wrapper.predict(dev)
        from g4.metrics import scores
        metrics=scores([truth[r['id']] for r in dev],probabilities)
        prediction_rows=[{'id':r['id'],'group':r['group'],'p':float(v)} for r,v in zip(dev,probabilities)]
        write_rows(dest/'dev_predictions.jsonl',prediction_rows)
        result={'run_identity':identity,'arm':arm,'completed_utc':now(),'job_id':job,'model_path':str(path),
                'synthetic_count':1000,'real_training_rows':0,'historical_AL_labels':1000,'seed':101,
                'dev_metrics':metrics,'artifact':artifact,'predictions_sha256':sha256(dest/'dev_predictions.jsonl')}
        write_json(result_path,result)
        del wrapper
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        update(run,'completed_'+arm,job_id=job,**{arm+'_dev_metrics':metrics})
        return result


def train(run):
    p=verify_protocol(run);out=run/'evaluation';submission=read_json(out/'submission.json')
    job=os.environ.get('SLURM_JOB_ID')
    check(job==submission['job_id'],'Training must run inside its registered allocation')
    check(sha256(out/'training_protocol.json')==submission['protocol_sha256'],'Submitted protocol changed')
    check(sha256(out/'train_interactive.sh')==submission['script_sha256'],'Submitted script changed')
    from g4.interruption import install
    install()
    with process_lock(out/'training_lock'):
        results={arm:train_arm(run,arm,p,job) for arm in ('A','B')}
        baselines=read_json(ROOT/'outputs/main/five_model_101/result.json')['models']
        previous=read_json(ROOT/'outputs/distribution_synthesis_v1/batch_2026-11-12_ceil125pct/quick_1000/student_1000/result.json')
        refs={k:v['dev'] for k,v in baselines.items()}
        refs['previous_synthetic_1000']=previous['dev_metrics']
        summary={'completed_utc':now(),'job_id':job,'new_fits':2,'dataset_sha256':p['dataset_sha256'],
             'arms':results,'reference_dev_metrics':refs,
             'B_minus_A_accuracy':results['B']['dev_metrics']['accuracy']-results['A']['dev_metrics']['accuracy'],
             'comparison_limits':p['comparison_limits']}
        write_json(out/'result.json',summary)
        update(run,'complete',job_id=job,new_fits_completed=2,dev_metrics={a:r['dev_metrics'] for a,r in results.items()},
               B_minus_A_accuracy=summary['B_minus_A_accuracy'],result=str(out/'result.json'))
        return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['audit','prepare','submit','train','status'])
    parser.add_argument('--run',type=Path,default=DEFAULT_RUN);args=parser.parse_args()
    if args.stage=='status':result=read_json(args.run/'evaluation/training_status.json')
    else:
        try:result={'audit':audit,'prepare':prepare,'submit':submit,'train':train}[args.stage](args.run)
        except BaseException as exc:
            update(args.run,'needs_inspection',error_type=type(exc).__name__,error=str(exc));raise
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
