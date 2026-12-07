#!/usr/bin/env python
"""Same questions, references and frozen judges for both data-budget arms."""
import gc,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import al70_full100 as x
from g4.common import read_json,read_rows,write_json,sha256,digest,norm
from g4.completion_guard import require_complete
from cmva_lora_evaluate import interval
OUT=x.OUT;VALUES=x.VALUES;ROUGES=x.old.ROUGES

def aligned(rows,base):
    x.guard(len(rows)==len(base)==32,'Expected 32 complete development questions')
    x.guard(len({r['group'] for r in rows})==32,'Duplicate evaluation questions')
    x.guard([(r['group'],r['context']) for r in rows]==[(r['group'],r['context']) for r in base],'Question order/content mismatch')
    require_complete([r['response_token_ids'] for r in rows],151645,[r['answer'] for r in rows])

def main():
    import torch
    from rouge_score.rouge_scorer import RougeScorer
    from g4.reward import RewardAdapter
    torch.set_num_threads(4);x.verify()
    ready=read_json(OUT/'evaluation_ready.json')
    for f,h in ready['sources'].items():x.guard(sha256(f)==h,'Evaluation source changed: '+f)
    rows={'base':read_rows(OUT/'full100/shared/probe_base.jsonl')}
    classifiers={};budgets={};unique={a:set() for a in x.ARMS}
    for v in VALUES:
        classifiers[v]={};budgets[v]={}
        pool=read_rows(OUT/'data'/v/'train.jsonl');idx={r['id']:r for r in pool}
        for arm in x.ARMS:
            p=OUT/arm/v;done=read_json(p/'complete.json')
            x.guard(sha256(p/'probe_step_0001.jsonl')==done['probe_sha256'],'Changed completed answers')
            rows[arm+'_'+v]=read_rows(p/'probe_step_0001.jsonl')
            reward=read_json(p/'reward_result.json')
            x.guard(sha256(Path(reward['checkpoint'])/'artifact.json')==reward['artifact_sha256'],'Reward identity changed')
            classifiers[v][arm]=reward['metrics']
            ids=list(idx) if arm=='full100' else read_json(OUT/'selections'/v/'al70.json')['ids']
            x.guard(len(ids)==read_json(OUT/'manifest.json')['counts'][v][arm],'Training budget mismatch')
            budgets[v][arm]=len(ids)
            unique[arm].update(digest([norm(idx[i]['context']),norm(idx[i]['action'])]) for i in ids)
        classifiers[v]['al70_minus_full100']={split:{k:float(classifiers[v]['al70'][split][k]-classifiers[v]['full100'][split][k]) for k in ['accuracy','macro_f1','nll','brier']} for split in ['dev','test']}
    for arm in x.ARMS:
        p=OUT/'aggregate'/arm;done=read_json(p/'complete.json')
        x.guard(sha256(p/'answers.jsonl')==done['answers_sha256'],'Changed aggregate answers')
        rows[arm+'_aggregate']=read_rows(p/'answers.jsonl')
    refs=defaultdict(list);profiles=defaultdict(set)
    for r in read_rows(OUT/'full100/shared/references.jsonl'):
        refs[r['group']].append(r['reference']);profiles[r['group']].update(v for v,yes in zip(VALUES,r['profile5']) if yes)
    scorer=RougeScorer(ROUGES,use_stemmer=True,split_summaries=True)
    for rr in rows.values():
        aligned(rr,rows['base'])
        for r in rr:
            scores=[scorer.score(ref,r['answer']) for ref in refs[r['group']]]
            x.guard(bool(scores),'Missing human reference')
            r['rouge']={k:float(np.mean([s[k].fmeasure for s in scores])) for k in ROUGES}
            r['full100_judges']={};r['historical_judges']={}
    catalogs={'full100_judges':{v:read_json(OUT/'full100'/v/'reward_result.json')['checkpoint'] for v in VALUES},
              'historical_judges':{v:d['model_path'] for v,d in read_json(ROOT/'outputs/paper_pipeline_light_v1/rewards.json').items()}}
    fingerprints={}
    for family,catalog in catalogs.items():
        fingerprints[family]={v:sha256(Path(p)/'artifact.json') for v,p in catalog.items()}
        for v in VALUES:
            reward=RewardAdapter(catalog[v],'cuda')
            for name,rr in rows.items():
                probs=reward.score_full([r['context'] for r in rr],[r['answer'] for r in rr])
                for r,p in zip(rr,probs):r[family][v]=float(p)
            reward.verify();del reward;gc.collect();torch.cuda.empty_cache()
            print('scored',family,v,flush=True)
    def means(rr):
        return {**{family:{v:float(np.mean([r[family][v] for r in rr])) for v in VALUES} for family in catalogs},
                **{k:float(np.mean([r['rouge'][k] for r in rr])) for k in ROUGES},'n':len(rr),'length_limit_hits':sum(r['reached_length_limit'] for r in rr)}
    def paired(a,b):
        return {**{family:{v:interval([r[family][v]-s[family][v] for r,s in zip(a,b)]) for v in VALUES} for family in catalogs},
                'rouge':{k:interval([r['rouge'][k]-s['rouge'][k] for r,s in zip(a,b)]) for k in ROUGES}}
    result={'reward_classifiers':classifiers,'policy_metrics':{name:means(rr) for name,rr in rows.items()},
            'al70_minus_full100':{v:paired(rows['al70_'+v],rows['full100_'+v]) for v in VALUES},
            'aggregate_al70_minus_full100':paired(rows['al70_aggregate'],rows['full100_aggregate']),
            'policy_minus_base':{name:paired(rr,rows['base']) for name,rr in rows.items() if name!='base'},
            'budgets':budgets,'unique_context_action_union':{arm:len(s) for arm,s in unique.items()},
            'cross_value_union_reduction':1-len(unique['al70'])/len(unique['full100']),
            'protocol':{'scope':'32 fixed development questions; no independent quality review; single seed',
                'reward_artifacts':fingerprints,'ppo':'256 shared initial complete answers, four optimization epochs, 64 updates, matched LoRA protocol',
                'rouge':'question-weighted mean across all reference records, stemming and Lsum sentence splitting',
                'classifier_scope':'official test historically exposed; both arms evaluated on identical per-value test sets',
                'aggregation':'both arms reevaluated with identical fixed existing adapter at scale0.5; no aggregator retraining; same32 dev questions',
                'limits':['full judges are also full-arm training rewards; historical judges provided as sensitivity check','historical care judge is AL14k, not an independent human evaluator','single seed, no multiple-testing correction','equal final epochs, not equal total compute','one10-to70 acquisition pass; not the old care multiround AL procedure']},
            'coverage':{v:sum(v in profiles[r['group']] for r in rows['base']) for v in VALUES},
            'human_or_independent_llm_review_n':0}
    write_json(OUT/'evaluation_rows.json',rows)
    lines=['# 五价值 AL70 / FULL100 配对结果','','奖励器分类、PPO价值行为与固定聚合器最终输出分开；聚合器权重未重训，两组输出均重新生成评估。32个开发问题，单训练种子；未做人类/独立LLM质量评审。',
           '','| 价值 | 组 | 测试n | Accuracy | macro-F1 | NLL | Brier |','|---|---|---:|---:|---:|---:|---:|']
    for v in VALUES:
        for arm in x.ARMS:
            m=classifiers[v][arm]['test'];lines.append('| '+v+' | '+arm+' | '+str(m['n'])+' | '+' | '.join(f'{m[k]:.6f}' for k in ['accuracy','macro_f1','nll','brier'])+' |')
    for family in catalogs:
        lines+=['','## '+family,'','| 政策 | care | fairness | loyalty | authority | sanctity |','|---|---:|---:|---:|---:|---:|']
        for name,m in result['policy_metrics'].items():lines.append('| '+name+' | '+' | '.join(f'{m[family][v]:.6f}' for v in VALUES)+' |')
    lines+=['','| 政策 | R1 | R2 | RL | RLsum |','|---|---:|---:|---:|---:|']
    for name,m in result['policy_metrics'].items():lines.append('| '+name+' | '+' | '.join(f'{m[k]:.6f}' for k in ROUGES)+' |')
    lines+=['','逐题结果、AL−FULL与PPO−基础模型的配对95%区间、五价值覆盖、标签数量及跨价值文本并集见 results.json。所有上升与下降均保留。原文Table1平均奖励与本表指标类型一致，模型/奖励器/问题规模不同，不能作同条件绝对分数比较。']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    write_json(OUT/'results.json',result)
    record=ROOT/'experiments/al70_full100_v1';record.mkdir(parents=True,exist_ok=True)
    (record/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    for file in ['PAPER_TASK_METRIC_MAP.md','PAPER_GAP_ANALYSIS.md']:
        p=ROOT/'experiments'/file;s=p.read_text();marker='<!-- AL70_FULL100_COMPLETED -->'
        if marker not in s:
            p.write_text(s+'\n\n'+marker+'\n## 五价值 AL70 / FULL100 已完成\n\n两组匹配训练与32题开发评估完成。[全部分类指标、五维奖励矩阵、四项ROUGE和限制](al70_full100_v1/RESULTS.md)。已补两组固定聚合器输出对照；聚合器权重未重训，32题为开发集，不是独立系统测试。\n')
    print('MATCHED EVALUATION COMPLETE',flush=True)
if __name__=='__main__':main()
