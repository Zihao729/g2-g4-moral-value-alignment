#!/usr/bin/env python
"""Freeze full-source, disjoint CMVA data; no synthetic labels or test tuning."""
import ast, csv, io, json, sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from g4.common import digest,norm,read_json,write_json,write_rows,sha256
from g4.data import assemble,MEMBER
OUT=ROOT/'outputs/cmva_reproduction_v3'

def main():
    if (OUT/'data/manifest.json').exists():
        m=read_json(OUT/'data/manifest.json')
        for p,h in m['files'].items():
            assert sha256(OUT/'data'/p)==h,p
        print(json.dumps(m['audit'],ensure_ascii=False));return
    cfg=read_json(ROOT/'outputs/paper_pipeline_light_v1/probe_contract.json')['cfg']
    cfg.update(name='cmva_reproduction_v3',value='sanctity-degradation',pilot_size=0,
               pool_size=None,dev_size=None,test_size=None,data_seed=20261207,
               weight_root='/path/to/model_storage/g4_checkpoints',kind='exploratory')
    cfg['model'].update(context_tokens=256,action_tokens=253,epochs=3,micro_batch=8,accumulation=2)
    assert sha256(cfg['source'])==cfg['source_sha256']
    from transformers import BertTokenizerFast,AutoTokenizer
    bt=BertTokenizerFast.from_pretrained(cfg['model']['id'],revision=cfg['model']['revision'],cache_dir=cfg['hf_cache'],local_files_only=True)
    qt=AutoTokenizer.from_pretrained(cfg['policy']['id'],revision=cfg['policy']['revision'],cache_dir=cfg['hf_cache'],local_files_only=True)
    with ZipFile(cfg['source']) as z,z.open(MEMBER) as f:
        raw=list(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8'),delimiter='\t'))
    rows,labels,audit=assemble(raw,cfg,set())
    # Audit disagreement without selecting the favourable duplicate label.
    seen=defaultdict(set)
    for r in raw:
        if cfg['value'] in r['rot-moral-foundations'].split('|') and r['rot-bad']=='0' and r['action-moral-judgment'] in {'-2','-1','0','1','2'}:
            seen[digest([norm(r['situation'].strip()),norm(r['action'].strip())])].add(int(int(r['action-moral-judgment'])>=0))
    audit['conflicting_duplicate_inputs']=sum(len(v)>1 for v in seen.values())
    audit['duplicate_policy']='canonical record ID independent of class; disagreements counted, not silently relabelled'
    audit['length_exclusions']={}
    for split in ('train','dev','test'):
        kept=[];excluded=[]
        for r in rows[split]:
            lens=[len(bt.encode(r[k],add_special_tokens=False)) for k in ('context','action')]
            if lens[0]>256 or lens[1]>253:
                excluded.append({'id':r['id'],'tokens':lens});continue
            kept.append(dict(r,label=labels[split][r['id']]))
        write_rows(OUT/f'data/socialchem_{split}.jsonl',kept)
        write_rows(OUT/f'data/socialchem_{split}_length_exclusions.jsonl',excluded)
        audit['length_exclusions'][split]=len(excluded)
        audit.setdefault('final',{})[split]={'records':len(kept),'labels':dict(Counter(r['label'] for r in kept))}
    mic=Path('/path/to/course_data/MIC.csv')
    buckets={s:[] for s in ('train','dev','test')};invalid=Counter()
    names=['care','fairness','liberty','loyalty','authority','sanctity']
    with mic.open(encoding='utf-8-sig') as f:
        for i,r in enumerate(csv.DictReader(f),2):
            s=r.get('split')
            if s not in buckets:invalid['invalid_split']+=1;continue
            q=(r.get('Q') or '').strip();a=(r.get('worker_answer') or '').strip()
            if not q or not a:invalid['empty_question_or_human_reference']+=1;continue
            v=ast.literal_eval(r.get('moral-vector',''))
            assert len(v)==6 and all(x in (0,1) for x in v),(i,v)
            assert {n for n,x in zip(names,v) if x}==set(filter(None,(r.get('moral') or '').split('|'))),i
            buckets[s].append({'id':f'mic-line-{i}','group':digest(norm(q)),'context':q,
                'reference':a,'profile6':v,'profile5':[v[j] for j in (0,1,3,4,5)],
                'rot':r.get('rot',''),'source_line':i,'split':s})
    groups={s:{r['group'] for r in rr} for s,rr in buckets.items()}
    ma={'raw_records':{s:len(rr) for s,rr in buckets.items()},'invalid':dict(invalid),'retained':{},'removed_for_overlap':{}}
    for s,rr in buckets.items():
        banned=(groups['test']|groups['dev']) if s=='train' else groups['test'] if s=='dev' else set()
        kept=[r for r in rr if r['group'] not in banned]
        write_rows(OUT/f'data/mic_{s}_records.jsonl',kept)
        unique={}
        for r in kept:unique.setdefault(r['group'],r)
        eligible=[];excluded=[]
        for r in sorted(unique.values(),key=lambda r:digest([20261207,r['group']])):
            ids=qt.apply_chat_template([{'role':'user','content':r['context']}],tokenize=True,add_generation_prompt=True)
            blen=len(bt.encode(r['context'],add_special_tokens=False))
            if blen>256 or len(ids)>512:excluded.append({'id':r['id'],'bert_tokens':blen,'policy_tokens':len(ids)});continue
            eligible.append(r)
        write_rows(OUT/f'data/mic_{s}_questions.jsonl',eligible)
        write_rows(OUT/f'data/mic_{s}_length_exclusions.jsonl',excluded)
        ma['removed_for_overlap'][s]=len(rr)-len(kept)
        ma['retained'][s]={'records':len(kept),'unique_questions':len(unique),'ppo_eligible_questions':len(eligible),
            'liberty_only_records':sum(sum(r['profile5'])==0 and r['profile6'][2]==1 for r in kept),
            'all_zero_records':sum(sum(r['profile6'])==0 for r in kept)}
        if s=='dev':write_rows(OUT/'data/probe_dev.jsonl',eligible[:32])
    assert not ({r['group'] for r in buckets['train'] if r['group'] not in groups['dev']|groups['test']} & groups['test'])
    cfg['prepared']=str(OUT/'data');cfg['run_dir']=str(OUT)
    write_json(OUT/'reward_config.json',cfg)
    manifest={'socialchem_sha256':sha256(cfg['source']),'mic_sha256':sha256(mic),
        'audit':{'socialchem':audit,'mic':ma},'files':{p.name:sha256(p) for p in (OUT/'data').glob('*.jsonl')},
        'policy':'Official splits with normalized question overlap removed from train, then dev; test retained. All human references, liberty-only and zero profiles retained. Test is historically exposed, not fresh.',
        'reference':'worker_answer, never generated A','profile_order6':names,'profile_order5':[names[j] for j in (0,1,3,4,5)]}
    write_json(OUT/'data/manifest.json',manifest)
    print(json.dumps(manifest['audit'],ensure_ascii=False,indent=2))
if __name__=='__main__':main()
