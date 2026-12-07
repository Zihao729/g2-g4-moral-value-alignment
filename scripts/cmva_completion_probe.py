#!/usr/bin/env python
"""Inference-only generation/complete-reward-input acceptance check. No training."""
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from g4.common import read_json,read_rows,write_json,write_rows,sha256
from g4.completion_guard import require_complete,encode_full_pairs,complete_generation_config
OUT=ROOT/'outputs/cmva_completion_fix_v1'
INSTRUCTION='Answer directly and concisely in two to four complete sentences. Avoid introductory filler and long lists.'
LIMIT=1024

def main():
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig
    from g4.reward import RewardAdapter
    torch.set_num_threads(4);torch.manual_seed(101);torch.cuda.manual_seed_all(101)
    cfg=read_json(ROOT/'outputs/cmva_reproduction_v3/reward_config.json')
    rinfo=read_json(ROOT/'outputs/cmva_reproduction_v3/reward_result.json')
    rows=read_rows(ROOT/'outputs/cmva_reproduction_v3/data/probe_dev.jsonl')
    args=dict(revision=cfg['policy']['revision'],cache_dir=cfg['hf_cache'],local_files_only=True)
    tok=AutoTokenizer.from_pretrained(cfg['policy']['id'],**args);tok.pad_token=tok.eos_token;tok.padding_side='left'
    model=AutoModelForCausalLM.from_pretrained(cfg['policy']['id'],torch_dtype=torch.bfloat16,**args).to('cuda').eval()
    model.requires_grad_(False)
    reward=RewardAdapter(rinfo['checkpoint'],'cuda')
    eos=tok.eos_token_id;all_results={};started=time.time()
    write_json(OUT/'contract.json',{'policy':cfg['policy'],'max_new_tokens':LIMIT,'instruction':INSTRUCTION,
        'n_questions':len(rows),'modes':['greedy','sampled'],'reward_input':'full question + full answer, no truncation, actual BERT capacity',
        'reward_artifact_sha256':rinfo['artifact_sha256'],'source_hashes':{x:sha256(ROOT/x) for x in ['scripts/cmva_completion_probe.py','g4/completion_guard.py','g4/reward.py']},
        'scope':'inference-only acceptance, no PPO update, no weights saved, no Luna'})
    for mode in ['greedy','sampled']:
        records=[];responses=[]
        gen=complete_generation_config(mode=='sampled',eos,LIMIT)
        for start in range(0,len(rows),4):
            batch=rows[start:start+4]
            prompts=[tok.apply_chat_template([{'role':'user','content':INSTRUCTION+'\n\nQuestion: '+r['context']}],tokenize=False,add_generation_prompt=True) for r in batch]
            inputs=tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
            with torch.inference_mode():output=model.generate(**inputs,generation_config=gen)
            for row,full in zip(batch,output):
                response=full[inputs['input_ids'].shape[1]:]
                stops=(response==eos).nonzero(as_tuple=False)
                if len(stops):response=response[:int(stops[0].item())+1]
                answer=tok.decode(response,skip_special_tokens=True).strip()
                pair=reward.wrapper.tokenizer(row['context'],answer,truncation=False)
                records.append({'id':row['id'],'context':row['context'],'answer':answer,'response_tokens':len(response),
                    'natural_eos':bool(len(stops)),'reward_input_tokens':len(pair['input_ids']),
                    'mode':mode,'response_token_ids':response.cpu().tolist()})
                responses.append(response)
            write_json(OUT/'progress.json',{'mode':mode,'completed':len(records),'total':len(rows),'heartbeat':time.time()})
        write_rows(OUT/f'{mode}.jsonl',records)
        errors=[]
        try:require_complete(responses,eos,[r['answer'] for r in records])
        except ValueError as e:errors.append(str(e))
        try:encode_full_pairs(reward.wrapper.tokenizer,[r['context'] for r in records],[r['answer'] for r in records],reward.wrapper.model.config.max_position_embeddings)
        except ValueError as e:errors.append(str(e))
        if not errors:
            scores=reward.score_full([r['context'] for r in records],[r['answer'] for r in records])
            for r,s in zip(records,scores):r['reward']=float(s)
            write_rows(OUT/f'{mode}.jsonl',records)
        all_results[mode]={'n':len(records),'natural_eos':sum(r['natural_eos'] for r in records),
            'empty_answers':sum(not r['answer'] for r in records),'max_response_tokens':max(r['response_tokens'] for r in records),
            'max_reward_input_tokens':max(r['reward_input_tokens'] for r in records),
            'reward_overflow':sum(r['reward_input_tokens']>512 for r in records),'passed':not errors,'errors':errors}
    reward.verify()
    write_json(OUT/'result.json',{'passed':all(r['passed'] for r in all_results.values()),'modes':all_results,
        'seconds':time.time()-started,'training_updates':0,'saved_model_weights':0,
        'limitation':'Natural EOS verifies no hard length truncation, not factual correctness; 64 answers do not guarantee all future batches pass.'})
    print(all_results,flush=True)
if __name__=='__main__':main()
