#!/usr/bin/env python
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from g4.common import read_json,read_rows,write_json,digest,sha256,process_lock
from g4.models import train_fit
from g4.interruption import install,TrainingInterrupted
OUT=ROOT/'outputs/cmva_reproduction_v3'
def main():
    install()
    with process_lock(OUT/'reward_lock'):
        cfg=read_json(OUT/'reward_config.json');manifest=read_json(OUT/'data/manifest.json')
        for p,h in manifest['files'].items():assert sha256(OUT/'data'/p)==h,p
        cfg['model']['device']='cuda'
        rows=read_rows(OUT/'data/socialchem_train.jsonl')
        started=time.time()
        wrapper,path,meta=train_fit(cfg,digest({'cfg':cfg,'manifest':manifest}), 'sanctity_full',101,
            rows,[r['label'] for r in rows],rows)
        from sklearn.metrics import accuracy_score,f1_score,log_loss,brier_score_loss,confusion_matrix
        metrics={}
        for split in ('dev','test'):
            rr=read_rows(OUT/f'data/socialchem_{split}.jsonl');y=[r['label'] for r in rr];p=wrapper.predict(rr)
            metrics[split]={'n':len(rr),'accuracy':accuracy_score(y,p>=.5),'macro_f1':f1_score(y,p>=.5,average='macro'),
                'nll':log_loss(y,p,labels=[0,1]),'brier':brier_score_loss(y,p),'confusion_matrix':confusion_matrix(y,p>=.5).tolist()}
            write_json(OUT/f'reward_predictions_{split}.json',{'ids':[r['id'] for r in rr],'positive_probabilities':p.tolist()})
        write_json(OUT/'reward_result.json',{'checkpoint':str(path),'artifact_sha256':sha256(path/'artifact.json'),
            'metrics':metrics,'training':meta,'seconds':time.time()-started,
            'scope':'SocialChem classifier only; not PPO results; historically exposed official test; fixed 3 epochs, no test selection'})
        print(metrics,flush=True)
if __name__=='__main__':
    try:main()
    except TrainingInterrupted as e:print(str(e),flush=True);sys.exit(75)
