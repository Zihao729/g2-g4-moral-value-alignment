"""One frozen v5 fit using the established BERT training and dev-evaluation path."""
import argparse,json,os
from pathlib import Path
from collections import Counter
from g4.common import ROOT,config,digest,read_json,read_rows,sha256,write_json,write_rows
from experiments.distribution_synthesis_v3 import training as shared
HERE=Path(__file__).resolve().parent
RUN=ROOT/'outputs/distribution_synthesis_v5/run_2026-11-13_AL_format_first'
ARM='ALformat1000'
DEST=RUN/'training'/ARM

def prepare():
 if (DEST/'protocol.json').exists():return shared.verify(DEST)
 gate=read_json(RUN/'quality_gate.json');path=RUN/'selected_1000.jsonl';rows=read_rows(path)
 shared.check(gate['state']=='complete' and gate['selected_sha256']==sha256(path),'Wrong quality audit/dataset')
 shared.check(gate['content_inspection']['all_observed_exclusions_absent'],'Content exclusions missing')
 counts=shared.validate(rows,1000)
 shared.check(len({r['seed_id'] for r in rows})==1000,'Repeated seed')
 cfg=read_json(RUN/'inputs/config.json')
 shared.check({str(k):v for k,v in Counter(r['source_cluster'] for r in rows).items()}==cfg['source_cluster_quotas'],'Source quotas differ')
 # Retain the original, fixed training order rule and baseline model settings.
 rows.sort(key=lambda r:digest(['followup_order',101,r['id']]))
 DEST.mkdir(parents=True,exist_ok=True);write_rows(DEST/'training.jsonl',rows)
 sources=[path,RUN/'quality_gate.json',RUN/'dataset_manifest.json']
 code=[HERE/'training.py',Path(shared.__file__)]+[ROOT/'g4'/f for f in ['models.py','common.py','metrics.py','interruption.py']]
 p={'arm':ARM,'created_utc':shared.now(),'dataset_sha256':sha256(DEST/'training.jsonl'),'sources_sha256':{str(f):sha256(f) for f in sources},'code_sha256':{str(f):sha256(f) for f in code},'model':config(ROOT/'configs/main.json')['model'],'seed':101,'student_rows':1000,'label_counts':counts,'class_weights':{0:1.,1:1.},'loss':'Ordinary mean cross entropy. No class reweighting, resampling, or target label quota.','fresh_initialization':True,'evaluation':'Same frozen dev2000, threshold0.5; no test access or threshold tuning','max_fits':1,'resource_policy':'One job eligible for all four compatible NVIDIA interactive partitions; 1 GPU, 4 CPUs, 4 GiB host RAM, 5 minutes (minimum3). Wait in scheduler until allocated; no queue timeout cancellation.','implementation_note':'Reuse the established v3 train() routine with this v5 run directory and unique arm. Its legacy internal config name does not select data; all dataset/model/result paths and identity are frozen here.','quality_limits':gate['remaining_limitations']}
 write_json(DEST/'protocol.json',p);shared.status(DEST,'ready',rows=1000,labels=counts);return shared.verify(DEST)

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train']);a=p.parse_args()
 if a.stage=='prepare':r=prepare();print(json.dumps({'state':'ready','rows':r['student_rows'],'labels':r['label_counts']}));return
 shared.check(os.environ.get('SLURM_JOB_ID') is not None,'GPU allocation required')
 r=shared.train(ARM,RUN);print(json.dumps({'arm':ARM,'dev_metrics':r['dev_metrics'],'job_id':r['job_id']},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
