#!/usr/bin/env python
"""Five-value AL70 vs full-source FULL100, with no extra-label acquisition."""
import argparse,copy,csv,gc,io,math,os,shutil,sys,time
from pathlib import Path
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from g4.common import read_json,read_rows,write_json,write_rows,sha256,digest,process_lock
from g4.interruption import install,requested,TrainingInterrupted
import cmva_five_complete as old
OUT=ROOT/'outputs/al70_full100_v1'
WEIGHTS=Path('/path/to/model_storage/g4_checkpoints/al70_full100_v1')
VALUES=old.VALUES
OLD=old.OUT
ARMS=['full100','al70']

def guard(ok,msg):
    if not ok:raise ValueError(msg)

def verify():
    m=read_json(OUT/'manifest.json')
    for f,h in m['files'].items():guard(sha256(OUT/f)==h,'Changed input: '+f)
    for f,h in m['sources'].items():guard(sha256(f)==h,'Changed source: '+f)
    return m

def warm_ids(rows,value):
    n=math.ceil(len(rows)*.1)
    return [r['id'] for r in sorted(rows,key=lambda r:digest([101,value,'warm10',r['id']]))[:n]]

def select_ids(ids,probabilities,warm,budget):
    from g4.engine import choose
    guard(len(set(ids))==len(ids),'Duplicate candidates')
    guard(not set(ids)&set(warm),'Warm/candidate overlap')
    result=list(warm)+choose(ids,probabilities,budget-len(warm))
    guard(len(result)==budget and len(set(result))==budget,'Wrong label budget')
    return result

def prepare():
    if (OUT/'manifest.json').exists():print(verify()['counts']);return
    from transformers import BertTokenizerFast
    from g4.data import assemble,MEMBER
    cfg=read_json(ROOT/'outputs/cmva_reproduction_v3/reward_config.json')
    bt=BertTokenizerFast.from_pretrained(cfg['model']['id'],revision=cfg['model']['revision'],cache_dir=cfg['hf_cache'],local_files_only=True)
    counts={};reuse={};source=[]
    for v in VALUES:
        c=copy.deepcopy(cfg);c.update(name='matched_'+v,value=old.FOUNDATIONS[v],pool_size=None,pilot_size=0,dev_size=None,test_size=None,
            weight_root=str(WEIGHTS/'rewards'),prepared=str(OUT/'data'/v),run_dir=str(OUT/'reward_logs'/v))
        c['model'].update(epochs=3,context_tokens=256,action_tokens=253,device='cuda')
        write_json(OUT/'configs'/(v+'.json'),c)
        if v=='care':
            guard(sha256(c['source'])==c['source_sha256'],'Source archive changed')
            with ZipFile(c['source']) as z,z.open(MEMBER) as f:
                rr,labels,audit=assemble(csv.DictReader(io.TextIOWrapper(f,encoding='utf8'),delimiter='\t'),c,set())
            for split in ['train','dev','test']:
                kept=[];excluded=[]
                for r in rr[split]:
                    lengths=[len(bt.encode(r[k],add_special_tokens=False)) for k in ['context','action']]
                    if lengths[0]>256 or lengths[1]>253:excluded.append({'id':r['id'],'tokens':lengths});continue
                    kept.append(dict(r,label=labels[split][r['id']]))
                write_rows(OUT/'data'/v/(split+'.jsonl'),kept)
                write_rows(OUT/'data'/v/(split+'_excluded.jsonl'),excluded)
            write_json(OUT/'data'/v/'source_audit.json',audit)
        else:
            base=old.DATA if v=='sanctity' else OLD/v/'data'
            for split in ['train','dev','test']:
                src=base/('socialchem_'+split+'.jsonl' if v=='sanctity' else split+'.jsonl')
                dst=OUT/'data'/v/(split+'.jsonl');dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst);source.append(src)
            reuse[v]={'reward_result':str(ROOT/'outputs/cmva_reproduction_v3/reward_result.json' if v=='sanctity' else OLD/v/'reward_result.json'),
                      'policy_dir':str(old.OLD if v=='sanctity' else OLD/v)}
        sets={}
        for split in ['train','dev','test']:
            rows=read_rows(OUT/'data'/v/(split+'.jsonl'))
            guard(len(rows)==len({r['id'] for r in rows}),'Duplicate inputs')
            guard({r['label'] for r in rows}=={0,1},'Missing class')
            guard(all(old.FOUNDATIONS[v] in r['foundations'] and r['split']==split for r in rows),'Wrong foundation/split')
            sets[split]={r['group'] for r in rows}
        guard(not(sets['train']&sets['dev'] or sets['train']&sets['test'] or sets['dev']&sets['test']),'Split leakage')
        rows=read_rows(OUT/'data'/v/'train.jsonl');n=len(rows)
        counts[v]={'full100':n,'al70':math.ceil(.7*n),'warm10_included_in_al70':math.ceil(.1*n)}
        write_json(OUT/'selections'/v/'warm.json',{'ids':warm_ids(rows,v),'labels_count':math.ceil(.1*n)})
    for arm in ARMS:
        for name in ['rollout.jsonl','probe_base.jsonl','probe_questions.jsonl','references.jsonl']:
            dst=OUT/arm/'shared'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(OLD/'shared'/name,dst)
        shutil.copyfile(OLD/'source_contract.json',OUT/arm/'source_contract.json')
    write_json(OUT/'reuse.json',reuse)
    write_json(OUT/'protocol.json',{'arms':ARMS,'counts':counts,'acquisition':'one label-independent random10 warm start, train3 epochs, uncertainty acquisition to ceil70; warm labels included',
        'final_rewards':'fresh BERT initialization, seed101, 3epochs, same lr2e-5 and effective batch16 in both arms',
        'ppo':'same initial Qwen/LoRA; shared 256 full pre-update answers; 4epochs/64updates; same32 dev questions',
        'evaluation':'same full100 reward family and same historical reward family for BOTH arms; four ROUGE; fixed aggregator if evaluated',
        'limits':['single seed','32 development questions, not independent test','official classifier test historically exposed','equal epochs, not equal optimizer updates or total compute','70% counts per-value labels; cross-value annotation union reported separately'],
        'aggregate_adapter':read_json(ROOT/'outputs/paper_pipeline_light_v1/recommended_pipeline.json')['aggregator']})
    source += [Path(__file__),ROOT/'scripts/cmva_five_complete.py',ROOT/'scripts/cmva_lora_complete.py',ROOT/'g4/online_alignment.py',ROOT/'g4/models.py',ROOT/'g4/reward.py',ROOT/'g4/completion_guard.py',ROOT/'g4/engine.py']
    m={'counts':counts,'sources':{str(f):sha256(f) for f in source},'files':{str(f.relative_to(OUT)):sha256(f) for f in OUT.rglob('*') if f.is_file() and f.suffix!='.log' and f.name!='manifest.json'}}
    write_json(OUT/'manifest.json',m);print(counts,flush=True)

def metrics(model,value,dest):
    from sklearn.metrics import accuracy_score,f1_score,log_loss,brier_score_loss,confusion_matrix
    result={}
    for split in ['dev','test']:
        rows=read_rows(OUT/'data'/value/(split+'.jsonl'));y=[r['label'] for r in rows];p=model.predict(rows)
        result[split]={'n':len(rows),'accuracy':accuracy_score(y,p>=.5),'macro_f1':f1_score(y,p>=.5,average='macro'),
            'nll':log_loss(y,p,labels=[0,1]),'brier':brier_score_loss(y,p),'confusion_matrix':confusion_matrix(y,p>=.5).tolist()}
        write_json(dest/('reward_predictions_'+split+'.json'),{'ids':[r['id'] for r in rows],'probabilities':p.tolist()})
    return result

def train_reward(arm,value):
    import torch,numpy as np
    from g4.models import train_fit,load_model
    dest=OUT/arm/value;target=dest/'reward_result.json'
    if target.exists():return read_json(target)
    cfg=read_json(OUT/'configs'/(value+'.json'));rows=read_rows(OUT/'data'/value/'train.jsonl');index={r['id']:r for r in rows}
    if arm=='full100' and value!='care':
        info=read_json(read_json(OUT/'reuse.json')[value]['reward_result']);meta=read_json(Path(info['checkpoint'])/'artifact.json')
        guard(meta['selected_count']==len(rows) and meta['model_spec']['epochs']==3,'Full reward reuse budget mismatch')
        guard(meta['model_spec']==cfg['model'],'Full reward reuse model protocol mismatch')
        write_json(target,{**info,'reused':True});return read_json(target)
    runid=digest([cfg,sha256(OUT/'data'/value/'train.jsonl'),'matched-v1'])
    ids=list(index)
    if arm=='al70':
        sel=OUT/'selections'/value/'al70.json';warm=read_json(OUT/'selections'/value/'warm.json')['ids']
        if not sel.exists():
            wr=[index[i] for i in warm]
            model,path,meta=train_fit(cfg,runid,'warm10',101,wr,[r['label'] for r in wr],wr)
            if requested():raise TrainingInterrupted('Warm selector saved; resume before acquisition')
            remaining=sorted(set(index)-set(warm));cache=OUT/'selections'/value/'scores.json'
            state=read_json(cache) if cache.exists() else {'ids':remaining,'probabilities':[],'selector_sha256':sha256(path/'artifact.json')}
            guard(state['ids']==remaining and state['selector_sha256']==sha256(path/'artifact.json'),'Acquisition cache mismatch')
            for start in range(len(state['probabilities']),len(remaining),512):
                public=[{k:x for k,x in index[i].items() if k!='label'} for i in remaining[start:start+512]]
                state['probabilities'].extend(model.predict(public).tolist())
                if start%4096==0 or requested():write_json(cache,state)
                if requested():raise TrainingInterrupted('Acquisition scores checkpointed')
            write_json(cache,state)
            selected=select_ids(remaining,state['probabilities'],warm,math.ceil(.7*len(rows)))
            write_json(sel,{'ids':selected,'warm_ids':warm,'unique_labels':len(selected),'pool_size':len(rows),'selector_checkpoint':str(path),'method':'10%-to-70% binary uncertainty, labels hidden during scoring'})
            del model;gc.collect();torch.cuda.empty_cache()
        chosen=read_json(sel);ids=chosen['ids']
        guard(len(set(ids))==math.ceil(.7*len(rows)) and set(warm)<=set(ids),'AL label ledger mismatch')
    selected=[index[i] for i in ids]
    if requested():raise TrainingInterrupted('Before final reward fit')
    started=time.time();model,path,meta=train_fit(cfg,runid,arm,101,selected,[r['label'] for r in selected],selected)
    result={'checkpoint':str(path),'artifact_sha256':sha256(path/'artifact.json'),'training':meta,'metrics':metrics(model,value,dest),
            'seconds':time.time()-started,'selected_count':len(selected),'scope':'historically exposed official test; no test selection'}
    write_json(target,result);del model;gc.collect();torch.cuda.empty_cache();return result

def reuse_full_policy(value):
    src=Path(read_json(OUT/'reuse.json')[value]['policy_dir']);dest=OUT/'full100'/value
    if value!='sanctity':guard((src/'complete.json').exists(),'Full policy not yet complete')
    batch=read_json(src/'batch_0001.json');guard(batch['actual_episodes']==256 and batch['epochs']==4 and batch['optimizer_steps']==[64],'Policy budget mismatch')
    cfg=read_json(src/'contract.json');source=read_json(OLD/'source_contract.json')
    for key in ['seed','lr','kl','lora','instruction','generation_configs','ppo_batch_size','ppo_epochs']:
        guard(cfg[key]==source[key],'Reused policy protocol differs: '+key)
    reward=read_json(dest/'reward_result.json');guard(cfg['reward_artifact_sha256']==reward['artifact_sha256'],'Policy/reward identity mismatch')
    rows=read_rows(src/'probe_step_0001.jsonl');base=read_rows(OUT/'full100/shared/probe_questions.jsonl')
    guard([r['group'] for r in rows]==[r['group'] for r in base],'Policy evaluation questions differ')
    old.require_complete([r['response_token_ids'] for r in rows],151645,[r['answer'] for r in rows])
    for name in ['probe_step_0001.jsonl','batch_0001.json','contract.json','resume.json']:shutil.copyfile(src/name,dest/name)
    write_json(dest/'complete.json',{'reused_from':str(src),'value':value,'all_answers_complete':True,'probe_sha256':sha256(dest/'probe_step_0001.jsonl'),'episodes':256,'epochs':4})

def worker(arm,value,minutes):
    install();started=time.time();verify();guard(read_json(OUT/'preflight.json')['passed'],'Preflight missing')
    dest=OUT/arm/value
    if (dest/'complete.json').exists():print('already complete',arm,value);return
    with process_lock(dest/'reward_lock'):
        write_json(dest/'progress.json',{'stage':'reward_or_acquisition','time':time.time()})
        train_reward(arm,value)
    if arm=='full100' and value!='care':reuse_full_policy(value);return
    if requested() or time.time()-started>minutes*60-240:raise TrainingInterrupted('Reward ready; resume PPO in next short allocation')
    # Reuse the checked policy runner without changing its frozen source file.
    old.OUT=OUT/arm;old.WEIGHTS=WEIGHTS/'policies'/arm;old.NEW=VALUES
    old.verify=verify
    old.fit_reward=lambda v:read_json(OUT/arm/v/'reward_result.json')
    old.worker(value)
    print('COMPLETE',arm,value,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','worker']);p.add_argument('--arm',choices=ARMS);p.add_argument('--value',choices=VALUES);p.add_argument('--minutes',type=int,default=20);a=p.parse_args()
    try:
        if a.stage=='prepare':prepare()
        else:worker(a.arm,a.value,a.minutes)
    except TrainingInterrupted as e:print('RESUMABLE',e,flush=True);sys.exit(75)
