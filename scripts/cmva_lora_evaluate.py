#!/usr/bin/env python
"""Matched development evaluation, five historical reward weights plus new reward.
Question-weighted mean over all human references for the four ROUGE F1 metrics.
"""
import argparse,gc,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from g4.common import read_json,read_rows,write_json,sha256,norm,digest
OUT=ROOT/'outputs/cmva_lora_complete_v1'
VALUES=['care','fairness','loyalty','authority','sanctity']
ROUGES=['rouge1','rouge2','rougeL','rougeLsum']

def interval(values):
    a=np.asarray(values,dtype=float)
    if not len(a):return None
    means=a[np.random.default_rng(20261207).integers(0,len(a),(4000,len(a)))].mean(axis=1)
    return {'mean':float(a.mean()),'ci95_question_bootstrap':np.quantile(means,[.025,.975]).tolist()}

def main(step):
    import torch
    from rouge_score.rouge_scorer import RougeScorer
    from g4.reward import RewardAdapter
    torch.set_num_threads(4)
    paths=[OUT/'probe_step_0000.jsonl',OUT/f'probe_step_{step:04d}.jsonl']
    data=[read_rows(p) for p in paths]
    assert all(r['group']==s['group'] and r['context']==s['context'] for r,s in zip(*data))
    assert len(data[0])==len(data[1])==32
    refs=defaultdict(list);profiles=defaultdict(set)
    for r in read_rows(ROOT/'outputs/cmva_reproduction_v3/data/mic_dev_records.jsonl'):
        refs[r['group']].append(r['reference'])
        profiles[r['group']].update(v for v,x in zip(VALUES,r['profile5']) if x)
    scorer=RougeScorer(ROUGES,use_stemmer=True,split_summaries=True)
    catalog=read_json(ROOT/'outputs/paper_pipeline_light_v1/rewards.json')
    protocol={'probe_sha256':[sha256(p) for p in paths],
        'historical_reward_artifacts':{v:sha256(Path(catalog[v]['model_path'])/'artifact.json') for v in VALUES},
        'reward_input':'full question and full answer, no truncation, actual 512-token BERT capacity; weights unchanged',
        'rouge':'F1, stemming=True, sentence splitting=True for Lsum, mean over all human reference records per question then mean over questions',
        'sentence_tokenizer_files':{f.name:sha256(f) for f in Path('/path/to/user_home/nltk_data/tokenizers/punkt_tab/english').glob('*') if f.is_file()},
        'reference':'worker_answer','scope':'32 fixed dev questions, not independent test, no multiple-testing correction',
        'code_sha256':sha256(Path(__file__))}
    rows=[]
    for rr in data:
        enriched=[]
        for r in rr:
            scores=[scorer.score(reference,r['answer']) for reference in refs[r['group']]]
            assert scores
            enriched.append(dict(r,rouge={k:float(np.mean([s[k].fmeasure for s in scores])) for k in ROUGES},
                n_reference_records=len(scores),historical_rewards={},profile_union=sorted(profiles[r['group']])))
        rows.append(enriched)
    for v in VALUES:
        reward=RewardAdapter(catalog[v]['model_path'],'cpu')
        for rr in rows:
            p=reward.score_full([r['context'] for r in rr],[r['answer'] for r in rr])
            for r,s in zip(rr,p):r['historical_rewards'][v]=float(s)
        reward.verify();del reward;gc.collect()
    result={'protocol':protocol,'n':len(rows[0]),'checkpoint_batches':step,'base':{},'ppo':{},'paired_delta':{},
        'coverage':{'all_dev_questions':len(rows[0]),'unique_questions':len({r['group'] for r in rows[0]}),
            'human_or_llm_quality_review':0,'profile_union_counts':{v:sum(v in r['profile_union'] for r in rows[0]) for v in VALUES},
            'questions_with_no_five_value_profile':sum(not r['profile_union'] for r in rows[0])}}
    getters={**{v:(lambda r,v=v:r['historical_rewards'][v]) for v in VALUES},
        **{k:(lambda r,k=k:r['rouge'][k]) for k in ROUGES},'new_sanctity_training_reward':lambda r:r['reward']}
    for k,get in getters.items():
        a=np.array([get(r) for r in rows[0]]);b=np.array([get(r) for r in rows[1]])
        result['base'][k]=float(a.mean());result['ppo'][k]=float(b.mean());result['paired_delta'][k]=interval(b-a)
    for name,rr in zip(['base','ppo'],rows):
        result[name]['mean_response_tokens']=float(np.mean([r['response_tokens'] for r in rr]))
        result[name]['length_limit_hits']=sum(r['reached_length_limit'] for r in rr)
        result[name]['empty_answers']=sum(not r['answer'].strip() for r in rr)
        result[name]['unique_normalized_answers']=len({norm(r['answer']) for r in rr})
    changed=[i for i,(a,b) in enumerate(zip(*rows)) if a['answer']!=b['answer']]
    result['changed_answers']=len(changed)
    result['changed_answer_examples']=[{'question':rows[0][i]['context'],'base':rows[0][i]['answer'],'ppo':rows[1][i]['answer'],
        'base_reward':rows[0][i]['reward'],'ppo_reward':rows[1][i]['reward']} for i in changed[:8]]
    result['negative_changes']={k:v['mean'] for k,v in result['paired_delta'].items() if v['mean']<0}
    write_json(OUT/f'evaluation_step_{step:04d}.json',result)
    write_json(OUT/f'evaluation_step_{step:04d}_rows.json',{'base':rows[0],'ppo':rows[1],'protocol':protocol})
    print({k:v for k,v in result.items() if k not in ('protocol','changed_answer_examples')})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,required=True);main(p.parse_args().step)
