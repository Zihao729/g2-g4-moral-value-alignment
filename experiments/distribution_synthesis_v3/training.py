"""Two authorized fits, immediate allocation only, immutable dataset/protocol per fit."""
import argparse,copy,html,json,os,subprocess
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from g4.common import ROOT,config,digest,norm,read_json,read_rows,sha256,write_json,write_rows,process_lock

HERE=Path(__file__).resolve().parent
RUN=ROOT/'outputs/distribution_synthesis_v3/run_2026-11-13_A_revision'
OLD=ROOT/'outputs/distribution_synthesis_v2/run_2026-11-13_r2'
RAG=Path('/path/to/synthesis_storage/clusters_2026-11-12_top5_style/rag.jsonl')
def now():return datetime.now(timezone.utc).isoformat()
def check(ok,message):
 if not ok:raise ValueError(message)
def status(dest,state,**kw):
 p=dest/'status.json';d=read_json(p) if p.exists() else {};d.update(state=state,updated_utc=now(),**kw);write_json(p,d);return d

def validate(rows,n):
 check(len(rows)==n and len({r['id'] for r in rows})==n,'Wrong row count or duplicate IDs')
 check(len({(norm(r['context']),norm(r['action'])) for r in rows})==n,'Duplicate full training text')
 check(all(type(r['label']) is int and r['label'] in [0,1] for r in rows),'Invalid labels')
 deny=set(read_json(OLD/'inputs/forbidden_context_hashes.json'))
 check(not any(digest(norm(r['context'])) in deny for r in rows),'Heldout context overlap')
 return dict(Counter(r['label'] for r in rows))

def prepare(arm,run=RUN):
 check(arm in ['mix2000','revised1000'],'Unknown arm')
 dest=run/'training'/arm;dest.mkdir(parents=True,exist_ok=True)
 if (dest/'protocol.json').exists():return verify(dest)
 from experiments.distribution_synthesis_v2_evaluation.runner import verify_protocol
 old=verify_protocol(OLD)
 cfg=config(ROOT/'configs/main.json');sources={}
 if arm=='mix2000':
  synpath=Path(old['dataset_paths']['A']);syn=read_rows(synpath);rag=read_rows(RAG)
  check(len(syn)==len(rag)==1000,'Unexpected source count')
  known=read_json(ROOT/'outputs/main/queries/s101_uncertainty.json')['known']
  check(all(known[r['id']]==r['label'] for r in rag),'AL original-label mismatch')
  base=read_json(ROOT/'outputs/main/queries/s101_shared.json')['known']
  selected=set(read_json(ROOT/'outputs/main/selection/s101_uncertainty_2000.json')['ids'])
  check(set(base).isdisjoint({r['id'] for r in rag}) and set(base)|{r['id'] for r in rag}==selected,'Wrong AL tranche')
  rows=[{**r,'source_type':source} for source,pool in [('synthetic_A',syn),('real_active_learning',rag)] for r in pool]
  sources={str(p):sha256(p) for p in [synpath,RAG]};weights={0:1.,1:1.};n=2000
 else:
  path=run/'generation/selected_1000.jsonl';gate=read_json(run/'generation/quality_gate.json')
  check(gate['passed'] and gate['dataset_sha256']==sha256(path),'Revised generation quality gate not passed')
  rows=read_rows(path);n=1000;sources={str(path):sha256(path),str(run/'generation/quality_gate.json'):sha256(run/'generation/quality_gate.json')}
  counts=Counter(r['label'] for r in rows);target={0:.369,1:.631}
  weights={y:target[y]/(counts[y]/n) for y in [0,1]}
  # Quotas correct the prior at data level; do not reuse old 232/768 weights.
  check(all(abs(weights[y]-1)<1e-12 for y in weights),'This frozen revision requires exact369/631; re-audit before changing loss implementation')
 labels=validate(rows,n);rows.sort(key=lambda r:digest(['followup_order',101,r['id']]))
 write_rows(dest/'training.jsonl',rows)
 code=[HERE/'training.py']+[ROOT/'g4'/f for f in ['models.py','common.py','metrics.py','interruption.py']]
 p={'arm':arm,'created_utc':now(),'dataset_sha256':sha256(dest/'training.jsonl'),'sources_sha256':sources,'code_sha256':{str(f):sha256(f) for f in code},'model':cfg['model'],'seed':101,'student_rows':n,'label_counts':labels,'class_weights':weights,'loss':'Ordinary mean cross entropy; class correction for revised1000 is already applied through369/631 generation quotas. No double compensation.','fresh_initialization':True,'evaluation':'Same frozen dev2000, threshold0.5, no test access','max_fits':1,'resource_policy':'1GPU4CPU8GB5min immediate allocation only. No queued batch job.','supervision_note':'mix2000=original A1000 + exact original AL reference1000; revised1000 uses existing labeled training references and representative prior estimation separately from student rows.'}
 write_json(dest/'protocol.json',p);status(dest,'ready',rows=n,labels=labels)
 return verify(dest)

def verify(dest):
 p=read_json(dest/'protocol.json')
 check(sha256(dest/'training.jsonl')==p['dataset_sha256'],'Training data changed')
 for name,sha in {**p['sources_sha256'],**p['code_sha256']}.items():check(sha256(name)==sha,'Frozen input/code changed:'+name)
 check(config(ROOT/'configs/main.json')['model']==p['model'],'Original model settings changed')
 return p

def train(arm,run=RUN):
 dest=run/'training'/arm;p=verify(dest)
 job=os.environ.get('SLURM_JOB_ID');check(job is not None,'GPU fit must run in allocation')
 with process_lock(dest/'fit_lock'):
  identity=digest(p)
  if (dest/'result.json').exists():
   r=read_json(dest/'result.json');check(r['run_identity']==identity,'Existing result mismatch');return r
  write_json(dest/'allocation.json',{'job_id':job,'partition':os.environ.get('SLURM_JOB_PARTITION'),'node':os.environ.get('SLURMD_NODENAME'),'started_utc':now(),'protocol_sha256':sha256(dest/'protocol.json')})
  rows=read_rows(dest/'training.jsonl');validate(rows,p['student_rows'])
  student=[{k:r[k] for k in ['id','context','action']} for r in rows]
  for r in student:r.update(group=digest(norm(r['context'])),split='train')
  labels=[r['label'] for r in rows]
  cfg=copy.deepcopy(config(ROOT/'configs/main.json'));cfg.update(name='care_bert_A_followup_v3',kind='exploratory',run_dir=str(dest))
  from g4.interruption import install
  install();status(dest,'training',job_id=job,partition=os.environ.get('SLURM_JOB_PARTITION'))
  from g4.models import train_fit
  wrapper,path,artifact=train_fit(cfg,identity,'s101_'+arm,101,student,labels,student)
  prepared=Path(cfg['prepared']);m=read_json(prepared/'manifest.json')
  for f in ['dev.jsonl','private/dev_labels.json']:check(sha256(prepared/f)==m['files'][f],'Dev checksum changed')
  dev=read_rows(prepared/'dev.jsonl');truth=read_json(prepared/'private/dev_labels.json');check(len(dev)==2000,'Wrong dev count')
  probs=wrapper.predict(dev)
  from g4.metrics import scores
  metrics=scores([truth[r['id']] for r in dev],probs)
  write_rows(dest/'dev_predictions.jsonl',[{'id':r['id'],'group':r['group'],'p':float(v)} for r,v in zip(dev,probs)])
  result={'arm':arm,'run_identity':identity,'completed_utc':now(),'job_id':job,'model_path':str(path),'student_rows':p['student_rows'],'label_counts':p['label_counts'],'class_weights':p['class_weights'],'seed':101,'dev_metrics':metrics,'artifact':artifact,'predictions_sha256':sha256(dest/'dev_predictions.jsonl')}
  write_json(dest/'result.json',result);status(dest,'complete',job_id=job,dev_metrics=metrics)
  return result

def immediate(arm,run=RUN):
 dest=run/'training'/arm;prepare(arm,run)
 with process_lock(dest/'launcher_lock'):
  if (dest/'result.json').exists():return read_json(dest/'result.json')
  env=os.environ.copy();env.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
  env.pop('CUDA_VISIBLE_DEVICES',None)
  # Exclude interactive classes already occupied by another job of this user.
  queue=subprocess.run(['squeue','-h','-u','YOUR_SLURM_USER','-o','%P'],check=True,capture_output=True,text=True).stdout
  occupied={part for line in queue.splitlines() for part in line.strip().split(',')}
  parts=[x for x in ['gpuA100x4-interactive','gpuA100x8-interactive','gpuH200x8-interactive','gpuA40x4-interactive'] if x not in occupied]
  check(parts,'No compatible interactive submission slot currently free')
  cmd=['srun','--immediate=5','--account=YOUR_SLURM_ACCOUNT','--partition='+','.join(parts),'--nodes=1','--ntasks=1','--gpus=1','--cpus-per-task=4','--mem=8G','--time=00:05:00','--signal=USR1@30','--job-name=g4_'+arm,'--chdir='+str(ROOT),'/usr/bin/python','-u','-m','experiments.distribution_synthesis_v3.training','train','--arm',arm,'--run',str(run)]
  attempt=now().replace(':','-');write_json(dest/('launch_'+attempt+'.json'),{'command':cmd,'started_utc':now()})
  status(dest,'requesting_immediate_allocation',partitions=parts)
  with (dest/('launch_'+attempt+'.log')).open('w') as log:r=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
  if r.returncode:
   status(dest,'immediate_attempt_failed',returncode=r.returncode,log=str(log.name),queued_job_left=False)
   raise RuntimeError('Immediate attempt failed; inspect '+str(log.name))
  return read_json(dest/'result.json')

def main():
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','train','immediate']);parser.add_argument('--arm',required=True,choices=['mix2000','revised1000']);parser.add_argument('--run',type=Path,default=RUN);a=parser.parse_args()
 r={'prepare':prepare,'train':train,'immediate':immediate}[a.stage](a.arm,a.run)
 print(json.dumps({k:v for k,v in r.items() if k!='artifact'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
