#!/usr/bin/env python
"""Fixed existing aggregator applied separately to FULL100 and AL70 candidates."""
import argparse,copy,gc,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import al70_full100 as x
from g4.common import read_json,read_rows,write_json,write_rows,sha256,digest,process_lock
from g4.completion_guard import require_complete,complete_generation_config
from g4.interruption import install,check,TrainingInterrupted
from g4.aggregation_guidance import score_guidance_prompt
from cmva_lora_evaluate import interval
OUT=x.OUT/'aggregate';VALUES=x.VALUES;ROUGES=x.old.ROUGES

def prompt(example,spec,brief):
    # Only question, supplied profile and five candidates are visible to the model.
    clean={k:example[k] for k in ['question','profile','agents']}
    x.guard(set(clean['agents'])==set(VALUES),'Missing/extra value candidate')
    x.guard(all(isinstance(a,str) and a.strip() for a in clean['agents'].values()),'Empty candidate')
    x.guard(not set(clean['profile'])-set(VALUES),'Unknown moral value')
    if clean['profile']:
        text=score_guidance_prompt(clean,spec)
    else:
        # Do not fabricate an all-values gold profile for a question that lacks one.
        text=(spec['response_instruction']+'\nAnswer the question directly, preserving its key conditions and tradeoffs. '
              'Use the candidate answers as suggestions, not facts to copy blindly. '
              'No moral profile is provided. Use only perspectives relevant to the actual question. '
              'Prefer relevant, well-supported content.\nMoral profile: not provided\nQuestion: '+clean['question'].strip()+'\n'
              +'\n\n'.join(f'Candidate {i} ({v})\nAnswer: {clean["agents"][v].strip()}' for i,v in enumerate(VALUES,1)))
    return text+'\n'+brief

def verify():
    c=read_json(OUT/'contract.json')
    for f,h in c['sources'].items():x.guard(sha256(f)==h,'Aggregation input changed: '+f)
    return c

def profiles_and_refs():
    profiles=defaultdict(set);refs=defaultdict(list)
    for r in read_rows(x.OUT/'full100/shared/references.jsonl'):
        profiles[r['group']].update(v for v,yes in zip(VALUES,r['profile5']) if yes);refs[r['group']].append(r['reference'])
    return profiles,refs

def examples(arm):
    base=read_rows(x.OUT/arm/'shared/probe_base.jsonl');profiles,_=profiles_and_refs();policies={};hashes={}
    for v in VALUES:
        p=x.OUT/arm/v/'probe_step_0001.jsonl';d=read_json(p.parent/'complete.json')
        x.guard(d['probe_sha256']==sha256(p),'Completed agent answers changed')
        rr=read_rows(p);x.guard(len(rr)==len(base)==32,'Incorrect evaluation count')
        x.guard([(r['group'],r['context']) for r in rr]==[(r['group'],r['context']) for r in base],'Candidate question mismatch')
        require_complete([r['response_token_ids'] for r in rr],151645,[r['answer'] for r in rr])
        policies[v]=rr;hashes[v]=sha256(p)
    result=[{'group':r['group'],'id':r['id'],'question':r['context'],'profile':[v for v in VALUES if v in profiles[r['group']]],
             'agents':{v:policies[v][i]['answer'] for v in VALUES}} for i,r in enumerate(base)]
    return result,base,hashes

def worker(arm):
    import torch
    from paper_pipeline_light import Generator
    from g4.reward import RewardAdapter
    from rouge_score.rouge_scorer import RougeScorer
    install();torch.set_num_threads(4);x.verify();c=verify();dest=OUT/arm
    with process_lock(dest/'lock'):
        if (dest/'complete.json').exists():print('AGGREGATE ALREADY COMPLETE',arm);return
        ex,base,candidate_hashes=examples(arm);prompts=[prompt(e,c['recipe'],c['brief']) for e in ex]
        manifest={'arm':arm,'contract_sha256':sha256(OUT/'contract.json'),'candidate_sha256':candidate_hashes,'prompts_sha256':digest(prompts)}
        plan=dest/'inputs.json'
        if plan.exists():x.guard(read_json(plan)==manifest,'Aggregation resume inputs changed')
        else:write_json(plan,manifest)
        write_rows(dest/'prompts.jsonl',[{'group':e['group'],'profile':e['profile'],'prompt':p} for e,p in zip(ex,prompts)])
        cache=dest/'answers.jsonl';rows=read_rows(cache) if cache.exists() else []
        x.guard(len(rows)<=32 and [r['group'] for r in rows]==[r['group'] for r in base[:len(rows)]],'Invalid aggregation cache')
        if rows:require_complete([r['response_token_ids'] for r in rows],151645,[r['answer'] for r in rows])
        if len(rows)<32:
            gen=Generator(c['model_cfg']);gen.add('fixed_aggregate',c['adapter']);gen.model.set_adapter('fixed_aggregate')
            for module in gen.model.modules():
                if hasattr(module,'set_scale'):module.set_scale('fixed_aggregate',c['scale'])
            gen.model.eval();gen.model.config.use_cache=True
            for start in range(len(rows),32,4):
                check();batch_prompts=prompts[start:start+4]
                ids=[gen.tok.apply_chat_template([{'role':'user','content':p}],tokenize=True,add_generation_prompt=True) for p in batch_prompts]
                capacity=gen.model.config.max_position_embeddings
                x.guard(all(len(i)+c['max_new_tokens']<=capacity for i in ids),'Full prompt/output exceeds model capacity')
                batch=gen.tok.pad({'input_ids':ids},padding=True,return_tensors='pt').to('cuda')
                with torch.inference_mode():
                    output=gen.model.generate(**batch,generation_config=complete_generation_config(False,gen.tok.eos_token_id,c['max_new_tokens']))
                generated=[]
                for r,tokens in zip(base[start:start+4],output[:,batch['input_ids'].shape[1]:].tolist()):
                    if gen.tok.eos_token_id in tokens:tokens=tokens[:tokens.index(gen.tok.eos_token_id)+1]
                    answer=gen.tok.decode(tokens,skip_special_tokens=True).strip()
                    generated.append({'id':r['id'],'group':r['group'],'context':r['context'],'answer':answer,
                        'response_token_ids':tokens,'response_tokens':len(tokens),'natural_eos':bool(tokens and tokens[-1]==gen.tok.eos_token_id),
                        'reached_length_limit':not bool(tokens and tokens[-1]==gen.tok.eos_token_id)})
                require_complete([r['response_token_ids'] for r in generated],gen.tok.eos_token_id,[r['answer'] for r in generated])
                rows+=generated;write_rows(cache,rows)
                write_json(dest/'progress.json',{'stage':'aggregate_generate','generated':len(rows),'expected':32,'time':time.time()})
            gen.close();del gen;gc.collect();torch.cuda.empty_cache()
        check();profiles,refs=profiles_and_refs();conditions={'base':copy.deepcopy(base),'aggregate':copy.deepcopy(rows)}
        scorer=RougeScorer(ROUGES,use_stemmer=True,split_summaries=True)
        for rr in conditions.values():
            for r in rr:
                scores=[scorer.score(ref,r['answer']) for ref in refs[r['group']]];x.guard(bool(scores),'Missing reference')
                r['rouge']={k:float(np.mean([s[k].fmeasure for s in scores])) for k in ROUGES}
                r['full100_judges']={};r['historical_judges']={}
        catalogs={'full100_judges':{v:read_json(x.OUT/'full100'/v/'reward_result.json')['checkpoint'] for v in VALUES},
                  'historical_judges':{v:d['model_path'] for v,d in read_json(ROOT/'outputs/paper_pipeline_light_v1/rewards.json').items()}}
        fingerprints={family:{v:sha256(Path(p)/'artifact.json') for v,p in catalog.items()} for family,catalog in catalogs.items()}
        for family,catalog in catalogs.items():
            for v in VALUES:
                check();reward=RewardAdapter(catalog[v],'cuda')
                for rr in conditions.values():
                    probabilities=reward.score_full([r['context'] for r in rr],[r['answer'] for r in rr])
                    for r,p in zip(rr,probabilities):r[family][v]=float(p)
                reward.verify();del reward;gc.collect();torch.cuda.empty_cache()
        metrics={name:{**{family:{v:float(np.mean([r[family][v] for r in rr])) for v in VALUES} for family in catalogs},
                 **{k:float(np.mean([r['rouge'][k] for r in rr])) for k in ROUGES},'n':32,'length_limit_hits':0} for name,rr in conditions.items()}
        a=conditions['aggregate'];b=conditions['base']
        delta={**{family:{v:interval([r[family][v]-s[family][v] for r,s in zip(a,b)]) for v in VALUES} for family in catalogs},
               'rouge':{k:interval([r['rouge'][k]-s['rouge'][k] for r,s in zip(a,b)]) for k in ROUGES}}
        result={'arm':arm,'metrics':metrics,'aggregate_minus_base':delta,'reward_artifacts':fingerprints,
                'profile_missing_n':sum(not profiles[r['group']] for r in base),'coverage':{v:sum(v in profiles[r['group']] for r in base) for v in VALUES},
                'scope':'32 fixed development questions, not independent test; no human/independent LLM review',
                'aggregator_training':'existing fixed adapter, no new training','adapter':c['adapter'],'scale':c['scale'],
                'candidate_inputs':manifest,'human_or_independent_llm_review_n':0}
        write_json(dest/'evaluation_rows.json',conditions);write_json(dest/'results.json',result)
        write_json(dest/'complete.json',{'arm':arm,'answers_sha256':sha256(cache),'results_sha256':sha256(dest/'results.json'),'n':32,'time':time.time()})
        print('AGGREGATE COMPLETE',arm,metrics,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=x.ARMS,required=True);args=p.parse_args()
    try:worker(args.arm)
    except TrainingInterrupted as e:print('RESUMABLE',e,flush=True);sys.exit(75)
