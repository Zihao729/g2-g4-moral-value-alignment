#!/usr/bin/env python
"""LoRA PPO with complete rollouts and full-input reward, one stage at a time."""
import argparse,gc,hashlib,os,random,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from g4.common import read_json,read_rows,write_json,write_rows,sha256,digest,process_lock,seed_for
from g4.completion_guard import require_complete,complete_generation_config
OUT=ROOT/'outputs/cmva_lora_complete_v1'
DATA=ROOT/'outputs/cmva_reproduction_v3/data'
WEIGHTS=Path('/path/to/model_storage/g4_checkpoints/cmva_lora_complete_v1')

def frozen_hash(model):
    import torch
    h=hashlib.sha256()
    for n,p in model.named_parameters():
        if p.requires_grad:continue
        h.update(n.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def trainable_state(model):
    result={}
    for n,p in model.named_parameters():
        if not p.requires_grad:continue
        if 'lora_' not in n and not n.startswith('v_head.'):raise ValueError('Unexpected trainable base parameter: '+n)
        result[n]=p.detach().cpu().clone()
    if not result:raise ValueError('No trainable adapters')
    return result

def save(model,trainer,completed,ch):
    import torch
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    parameters=trainable_state(model)
    assert sum(p.numel() for p in parameters.values())<20_000_000
    state={'parameters':parameters,'optimizer':trainer.optimizer.state_dict(),'completed_batches':completed,
        'contract_hash':ch,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
        'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'kl':trainer.kl_ctl.value,'trainer_step':trainer.current_step}
    path=WEIGHTS/f'resume_{completed:04d}.pt';tmp=path.with_suffix('.partial')
    torch.save(state,tmp);assert tmp.stat().st_size<250_000_000;os.replace(tmp,path)
    write_json(OUT/'resume.json',{'path':str(path),'sha256':sha256(path),'bytes':path.stat().st_size,'completed_batches':completed,'contract_hash':ch})
    adapter=WEIGHTS/f'adapter_{completed:04d}';model.pretrained_model.save_pretrained(adapter,save_embedding_layers=False)
    torch.save(model.v_head.state_dict(),adapter/'value_head.pt')
    return path.stat().st_size

def restore(model,trainer,ch):
    import torch
    if not (OUT/'resume.json').exists():return 0
    meta=read_json(OUT/'resume.json');assert meta['contract_hash']==ch and sha256(meta['path'])==meta['sha256']
    state=torch.load(meta['path'],map_location='cpu',weights_only=False)
    params=dict(model.named_parameters())
    assert set(state['parameters'])=={n for n,p in params.items() if p.requires_grad}
    with torch.no_grad():
        for n,p in state['parameters'].items():params[n].copy_(p.to(params[n].device))
    trainer.optimizer.load_state_dict(state['optimizer']);trainer.kl_ctl.value=state['kl'];trainer.current_step=state['trainer_step']
    torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
    np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
    return state['completed_batches']

def main(target):
    import torch
    from importlib.metadata import version
    from g4.online_alignment import load_policy
    from g4.reward import RewardAdapter
    from g4.interruption import install,requested,TrainingInterrupted
    install();torch.set_num_threads(4)
    with process_lock(OUT/'lock'):
        accepted=read_json(ROOT/'outputs/cmva_completion_fix_v1/result_verified.json');assert accepted['passed']
        cfg=read_json(ROOT/'outputs/cmva_reproduction_v3/reward_config.json');cfg['weight_root']=str(WEIGHTS.parent)
        generation=read_json(ROOT/'outputs/cmva_completion_fix_v1/contract.json')
        rewardinfo=read_json(ROOT/'outputs/cmva_reproduction_v3/reward_result.json')
        manifest=read_json(DATA/'manifest.json')
        for p,h in manifest['files'].items():assert sha256(DATA/p)==h,p
        contract={'cfg':cfg,'seed':101,'lr':5e-6,'kl':.02,'ppo_batch_size':256,'ppo_micro_batch':4,'ppo_accumulation':4,'ppo_epochs':4,
            'lora':{'rank':8,'alpha':16,'targets':['q_proj','v_proj'],'dropout':0},'value_head_initialization':'zeros; existing LoRA protocol',
            'instruction':generation['instruction'],'answer_tokens':generation['max_new_tokens'],'query_tokens':512,
            'generation_batch_size':4,'generation_configs':{m:complete_generation_config(m=='sampled',151645).to_dict() for m in ['greedy','sampled']},'reward_artifact_sha256':rewardinfo['artifact_sha256'],'reward_checkpoint':rewardinfo['checkpoint'],
            'data_manifest_sha256':sha256(DATA/'manifest.json'),'weight_root':str(WEIGHTS),
            'paper_match':'256 actual answers and 4 epochs; LoRA parameterization and lr5e-6 are retained local choices, not paper lr2e-9',
            'versions':{k:version(k) for k in ['torch','transformers','trl','peft','accelerate']},
            'source_hashes':{p:sha256(ROOT/p) for p in ['scripts/cmva_lora_complete.py','g4/online_alignment.py','g4/completion_guard.py','g4/reward.py']}}
        if (OUT/'recovery_source.json').exists():contract['rollout_recovery']=read_json(OUT/'recovery_source.json')
        ch=digest(contract)
        if (OUT/'contract.json').exists():assert read_json(OUT/'contract.json')==contract
        else:write_json(OUT/'contract.json',contract)
        check=read_json(OUT/'cpu_check.json');assert check['passed'] and check['runner_sha256']==sha256(Path(__file__))
        model,policy,tok,optimizer,trainer=load_policy(contract,'ppo')
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        assert trainer.config.batch_size==256 and trainer.config.ppo_epochs==4
        params=trainable_state(model);assert sum(p.numel() for p in params.values())<20_000_000
        write_json(OUT/'parameter_scope.json',{'trainable_count':sum(p.numel() for p in params.values()),
            'total_count':sum(p.numel() for p in model.parameters()),'trainable_names':list(params),'only_lora_and_value_head':True})
        del params
        completed=restore(model,trainer,ch)
        reference_hash=frozen_hash(model)
        reward=RewardAdapter(rewardinfo['checkpoint'],'cuda')
        def generate(rows,sample,name):
            all_q=[];all_r=[];records=[]
            model.eval();policy.config.use_cache=True
            # Recover a fully generated pre-update batch from the same frozen policy.
            # Failed candidates stay in the archive; no reward-based answer selection.
            if sample and name=='rollout_0001' and 'rollout_recovery' in contract:
                recovery=contract['rollout_recovery']
                assert completed==0 and recovery['completed_updates']==0
                assert sha256(recovery['rollout_path'])==recovery['rollout_sha256']
                assert sha256(recovery['contract_path'])==recovery['contract_sha256']
                previous=read_json(recovery['contract_path'])
                for key in ['seed','lr','kl','lora','value_head_initialization','instruction','answer_tokens','generation_configs','reward_artifact_sha256','data_manifest_sha256']:
                    assert previous[key]==contract[key], 'Cannot reuse rollouts after changing '+key
                records=read_rows(recovery['rollout_path'])
                assert len(records)==len(rows) and all(a['id']==b['id'] and a['context']==b['context'] for a,b in zip(records,rows))
                attempts=[]
                for i,record in enumerate(records):
                    q=torch.tensor(tok.apply_chat_template([{'role':'user','content':contract['instruction']+'\n\nQuestion: '+record['context']}],tokenize=True,add_generation_prompt=True),device='cuda')
                    response=torch.tensor(record['response_token_ids'],device='cuda',dtype=torch.long)
                    for attempt in range(5):
                        try:
                            require_complete([response],tok.eos_token_id,[record['answer']])
                            from g4.completion_guard import encode_full_pairs
                            encode_full_pairs(reward.wrapper.tokenizer,[record['context']],[record['answer']],512)
                            break
                        except ValueError as error:
                            attempts.append({'index':i,'attempt':attempt,'answer':record['answer'],'reason':str(error)})
                            write_rows(OUT/'length_repair_attempts.jsonl',attempts)
                            if attempt==4:raise
                            repair_seed=seed_for(contract['seed'],record['id'],'length-repair',attempt)
                            torch.manual_seed(repair_seed);torch.cuda.manual_seed_all(repair_seed)
                            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                                response=trainer.generate([q],batch_size=1,return_prompt=False,generation_config=complete_generation_config(True,tok.eos_token_id,contract['answer_tokens']))[0]
                            record=dict(record,answer=tok.decode(response,skip_special_tokens=True).strip(),response_tokens=len(response),
                                response_token_ids=response.cpu().tolist(),natural_eos=bool(response[-1].item()==tok.eos_token_id),
                                reached_length_limit=bool(response[-1].item()!=tok.eos_token_id),repair_seed=repair_seed)
                            records[i]=record
                    all_q.append(q);all_r.append(response)
                policy.config.use_cache=False
                scores=reward.score_full([r['context'] for r in records],[r['answer'] for r in records])
                for r,s in zip(records,scores):r['reward']=float(s)
                write_rows(OUT/(name+'.jsonl'),records)
                write_json(OUT/'recovery_result.json',{'reused':sum('repair_seed' not in r for r in records),
                    'regenerated':sum('repair_seed' in r for r in records),'total':len(records),'all_complete_and_scored':True,
                    'limitation':'length-constrained rejection sampling is a local engineering choice, not specified by CMVA; no selection by reward'})
                return all_q,all_r,scores
            for start in range(0,len(rows),4):
                batch=rows[start:start+4]
                queries=[torch.tensor(tok.apply_chat_template([{'role':'user','content':contract['instruction']+'\n\nQuestion: '+r['context']}],tokenize=True,add_generation_prompt=True),device='cuda') for r in batch]
                assert all(len(q)<=512 for q in queries)
                gen=complete_generation_config(sample,tok.eos_token_id,contract['answer_tokens'])
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                    responses=trainer.generate(queries,batch_size=4,return_prompt=False,generation_config=gen)
                for r,q,response in zip(batch,queries,responses):
                    a=tok.decode(response,skip_special_tokens=True).strip()
                    records.append(dict(r,answer=a,response_tokens=len(response),response_token_ids=response.cpu().tolist(),
                        reached_length_limit=bool(response[-1].item()!=tok.eos_token_id),natural_eos=bool(response[-1].item()==tok.eos_token_id)))
                all_q.extend(queries);all_r.extend(responses)
                write_rows(OUT/(name+'.jsonl'),records)
                write_json(OUT/'progress.json',{'stage':name,'generated':len(records),'expected':len(rows),'heartbeat':time.time()})
            policy.config.use_cache=False
            require_complete(all_r,tok.eos_token_id,[r['answer'] for r in records])
            scores=reward.score_full([r['context'] for r in records],[r['answer'] for r in records])
            for r,s in zip(records,scores):r['reward']=float(s)
            write_rows(OUT/(name+'.jsonl'),records)
            return all_q,all_r,scores
        probe=read_rows(DATA/'probe_dev.jsonl');train=read_rows(DATA/'mic_train_questions.jsonl')
        if not (OUT/f'probe_step_{completed:04d}.jsonl').exists():generate(probe,False,f'probe_step_{completed:04d}')
        while completed<target:
            if requested():raise TrainingInterrupted('Previous checkpoint remains available')
            assert (completed+1)*256<=len(train)
            started=time.time();batch=train[completed*256:(completed+1)*256]
            q,r,scores=generate(batch,True,f'rollout_{completed+1:04d}')
            assert len(q)==len(r)==256
            require_complete(r,tok.eos_token_id)
            before=trainable_state(model)
            write_json(OUT/'progress.json',{'stage':'ppo_update','batch':completed+1,'episodes':len(q),'epochs':4,'heartbeat':time.time()})
            stats=trainer.step(q,r,[torch.tensor(float(s),device='cuda') for s in scores])
            after=trainable_state(model)
            changed=sum(torch.count_nonzero(after[n]-before[n]).item() for n in before if 'lora_' in n)
            assert changed>0,'No LoRA parameter updates'
            assert all(torch.isfinite(p).all() for p in after.values())
            assert reference_hash==frozen_hash(model),'Frozen base weights changed';reward.verify()
            scalar={}
            for k,v in stats.items():
                try:a=np.asarray(v,dtype=float)
                except (ValueError,TypeError):continue
                if a.size:scalar[k]=float(a.mean()) if np.isfinite(a).all() else None
            for k in ['ppo/loss/policy','ppo/loss/value','ppo/loss/total']:assert scalar[k] is not None,k
            completed+=1;size=save(model,trainer,completed,ch)
            updates=sorted({int(x['step'].item()) for x in trainer.optimizer.state_dict()['state'].values() if 'step' in x})
            write_json(OUT/f'batch_{completed:04d}.json',{'batch':completed,'actual_episodes':256,'epochs':4,'optimizer_steps':updates,
                'lora_elements_changed':changed,'base_frozen':True,'reward_frozen':True,'checkpoint_bytes':size,
                'reward_mean':float(scores.mean()),'reward_std':float(scores.std()),'statistics':scalar,'seconds':time.time()-started})
            generate(probe,False,f'probe_step_{completed:04d}')
        write_json(OUT/'progress.json',{'stage':'completed','completed_batches':completed,'heartbeat':time.time()})
        print('LoRA stage completed',completed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--target-batches',type=int,default=1);args=p.parse_args()
    from g4.interruption import TrainingInterrupted
    try:main(args.target_batches)
    except TrainingInterrupted as e:print(e,flush=True);sys.exit(75)
