#!/usr/bin/env python
"""Finite matched campaign: interactive routing, checkpoint resume, joint evaluation."""
import os,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import al70_full100 as x
from g4.common import read_json,write_json,sha256,process_lock,event
OUT=x.OUT
PARTS=['gpuA100x4-interactive','gpuH200x8-interactive','gpuA40x4-interactive','gpuA100x8-interactive']
TASKS=['full100-care']+['al70-'+v for v in x.VALUES]
ACTIVE={'PENDING','RUNNING','CONFIGURING','COMPLETING','REQUEUED','SUSPENDED','RESIZING'}
def call(args):return subprocess.run(args,cwd=ROOT,text=True,capture_output=True)
def queue():
    p=call(['squeue','-h','-u','YOUR_SLURM_USER','-o','%i|%T|%P|%j'])
    if p.returncode:raise RuntimeError(p.stderr)
    return [dict(zip(['id','state','parts','name'],s.split('|'))) for s in p.stdout.splitlines() if s]
def state(jid,live):
    for r in live:
        if r['id']==jid:return r['state'],None
    p=call(['sacct','-nP','-j',jid,'--format=JobIDRaw,State,ExitCode'])
    for s in p.stdout.splitlines():
        f=s.split('|')
        if f[0]==jid:return f[1].split()[0].rstrip('+'),f[2]
    return 'UNKNOWN',None
def completed(task):
    if task=='evaluate':return (OUT/'results.json').exists()
    if task.startswith('aggregate-'):return (OUT/'aggregate'/task.split('-',1)[1]/'complete.json').exists()
    arm,value=task.split('-');return (OUT/arm/value/'complete.json').exists()
def retryable(status,code,attempt):
    return attempt<4 and (code=='75:0' or status in {'TIMEOUT','NODE_FAIL','PREEMPTED'})
def submit(task,part):
    args=['sbatch','--parsable','--job-name=g4-pair-'+task,'--partition='+part]
    if task=='evaluate':args+=['scripts/al70_full100_evaluate_job.sh']
    elif task.startswith('aggregate-'):args+=['scripts/al70_full100_aggregate_job.sh','--arm',task.split('-',1)[1]]
    else:
        arm,value=task.split('-');args+=['scripts/al70_full100_job.sh','worker','--arm',arm,'--value',value]
    p=call(args)
    if p.returncode:
        event(OUT/'scheduler_events.jsonl',{'event':'submit_error','task':task,'error':p.stderr,'time':time.time()})
        if 'QOSMaxSubmitJobPerUserLimit' in p.stderr:return None
        raise RuntimeError(p.stderr)
    jid=p.stdout.strip().split(';')[0]
    if not jid.isdigit():raise RuntimeError('Unknown sbatch response '+p.stdout)
    return {'id':jid,'partition':part,'submitted_at':time.time(),'command':args}
def runnable_tasks():
    aggregate=[]
    if (OUT/'aggregation_ready.json').exists():
        full_judges=all((OUT/'full100'/v/'reward_result.json').exists() for v in x.VALUES)
        for arm in x.ARMS:
            if full_judges and all(completed(arm+'-'+v) for v in x.VALUES):aggregate.append('aggregate-'+arm)
    final=all(completed(t) for t in TASKS) and all(completed('aggregate-'+arm) for arm in x.ARMS)
    return aggregate+TASKS+(['evaluate'] if final and (OUT/'evaluation_ready.json').exists() else [])

def main():
    with process_lock(OUT/'controller_lock'):
        x.verify();assert read_json(OUT/'preflight.json')['passed']
        book=read_json(OUT/'jobs.json') if (OUT/'jobs.json').exists() else {'tasks':{}}
        write_json(OUT/'controller_process.json',{'pid':os.getpid(),'started':time.time(),'code_sha256':sha256(Path(__file__))})
        while True:
            live=queue();states={};eligible=[];unknown=False
            tasks=runnable_tasks()
            for task in tasks:
                history=book['tasks'].setdefault(task,[])
                matches=[r for r in live if r['name']=='g4-pair-'+task]
                if len(matches)>1:raise RuntimeError('Duplicate jobs '+task)
                if matches and (not history or history[-1]['id']!=matches[0]['id']):
                    history.append({'id':matches[0]['id'],'partition':matches[0]['parts'],'recovered_at':time.time()})
                if completed(task):states[task]='COMPLETE';continue
                if not history:eligible.append(task);states[task]='NOT_SUBMITTED';continue
                status,code=state(history[-1]['id'],live)
                history[-1].update(state=status,exit_code=code);states[task]=status
                if status in ACTIVE:continue
                if status=='UNKNOWN':
                    unknown=True
                    since=history[-1].setdefault('unknown_since',time.time())
                    if time.time()-since>600:states[task]='UNKNOWN_REQUIRES_CHECK';unknown=False
                    continue
                if retryable(status,code,len(history)):
                    eligible.append(task);states[task]='RESUME_READY'
                else:states[task]='FAILED_'+status
            occupied={p for r in live for p in r['parts'].split(',')}
            free=[p for p in PARTS if p not in occupied]
            for task,part in zip(eligible,free):
                item=submit(task,part)
                if item:
                    book['tasks'][task].append(item);states[task]='SUBMITTED'
                    print('SUBMITTED',task,item['id'],part,flush=True)
                    write_json(OUT/'jobs.json',book)
            # With all independent work admitted, let pending jobs use any freed partition.
            live=queue()
            if not [t for t in eligible if states[t]!='SUBMITTED']:
                for r in live:
                    if r['state']!='PENDING' or not r['name'].startswith('g4-pair-'):continue
                    occupied={p for o in live if o['id']!=r['id'] for p in o['parts'].split(',')}
                    expanded=[p for p in PARTS if p in r['parts'].split(',') or p not in occupied]
                    new=','.join(expanded)
                    if set(expanded)==set(r['parts'].split(',')):continue
                    p=call(['scontrol','update','JobId='+r['id'],'Partition='+new])
                    event(OUT/'scheduler_events.jsonl',{'event':'expand','id':r['id'],'from':r['parts'],'to':new,'returncode':p.returncode,'error':p.stderr,'time':time.time()})
                    if not p.returncode:r['parts']=new
            write_json(OUT/'jobs.json',book)
            stage='completed' if completed('evaluate') else 'running'
            if not any(r['name'].startswith('g4-pair-') for r in live) and not eligible and not unknown:
                if any(s.startswith('FAILED') or s.startswith('UNKNOWN_REQUIRES') for s in states.values()):stage='needs_attention'
                elif all(completed(t) for t in TASKS) and 'evaluate' not in tasks:stage='awaiting_aggregation_or_evaluation_preflight'
            write_json(OUT/'controller_status.json',{'stage':stage,'tasks':states,'time':time.time(),'pid':os.getpid()})
            if stage in {'completed','needs_attention'}:return
            time.sleep(15)
if __name__=='__main__':
    try:main()
    except Exception as e:
        write_json(OUT/'controller_error.json',{'error':str(e),'time':time.time()});raise
