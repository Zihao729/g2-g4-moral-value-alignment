"""Single-factor retrieval follow-up: five eligible ordinary options, one chosen.

Reuse the same 100 seeds and prompts except for comparison selection. Corrected
quote handling is identical to the recovered original constrained arm.
"""
import argparse
import asyncio
import copy
import json
import shutil
from collections import Counter
from pathlib import Path
import numpy as np
from g4.common import ROOT,digest,read_json,read_rows,sha256,write_json,write_rows,process_lock
from experiments.distribution_synthesis_v2 import core
from experiments.distribution_synthesis_v2.api import Ledger,run_requests
from experiments.distribution_synthesis_v2.runner import Screening
from . import pipeline as base
from .pilot import PILOT
from .quote_recovery import normalize_item

OUT=PILOT.with_name('pilot_2026-12-02_top5')


def verify():
    cfg=read_json(OUT/'protocol.json')
    for f,h in cfg['source_hashes'].items():assert sha256(f)==h,f
    assert sha256(OUT/'requests.jsonl')==read_json(OUT/'requests.sha256.json')['sha256']
    return cfg


def prepare():
    if (OUT/'protocol.json').exists():return verify()
    parent=base.verify(PILOT);cards=read_rows(PILOT/'cards.jsonl');source=core.Sources()
    index={r['id']:i for i,r in enumerate(source.rows)}
    sp=ROOT/'outputs/contrastive_synthesis_v1/initial_scores/scores.jsonl'
    scores={r['id']:r for r in read_rows(sp)}
    ordinarypath=ROOT/'outputs/scale4000_v1/run_2026-12-02/data/base2000.jsonl'
    ordinary=read_rows(ordinarypath)
    known=read_json(ROOT/'outputs/main/queries/s101_shared.json')['known']
    seen={source.rows[index[i]]['group'] for i in known};oi=[index[r['id']] for r in ordinary]
    result=[]
    for original in cards:
        c=copy.deepcopy(original);i=index[c['seed_id']];seed=source.rows[i]
        sims=np.minimum(source.c[oi]@source.c[i],source.a[oi]@source.a[i])
        pool=list(ordinary);sim=list(sims);chosen=[]
        for _ in range(5):
            r=base.choose_ordinary(seed,pool,scores,sim,seen)
            if r is None:break
            chosen.append(r)
            remain=[j for j,x in enumerate(pool) if x['group']!=r['group']]
            pool=[pool[j] for j in remain];sim=[sim[j] for j in remain]
        assert len(chosen)==5 and chosen[0]['id']==original['ordinary_id']
        c['ordinary_options']={f'O{j+1}':r for j,r in enumerate(chosen)}
        c['payload'].pop('ordinary_comparison')
        c['payload']['ordinary_candidates']={k:{f:r[f] for f in ['context','action','label']} for k,r in c['ordinary_options'].items()}
        result.append(c)
    assert not OUT.exists();OUT.mkdir();shutil.copytree(PILOT/'prompts',OUT/'prompts');shutil.copytree(PILOT/'inputs',OUT/'inputs')
    prompt=(OUT/'prompts/constrained.txt').read_text()
    intro=prompt.split('\n\n',1)[0]
    replacement='Five ordinary comparison candidates are supplied. Each is a distinct training situation the frozen student classified correctly with lower entropy than the hard seed. Select ONE candidate whose specified action and decision conditions form a meaningful comparison; shared topic words alone are insufficient. Return its alias as selected_ordinary_id. If none is meaningful, return "none", comparable=false and no candidate. Use only the selected ordinary example for the contrast card below. These are natural neighbors, not controlled counterfactuals; labels may agree or differ.'
    (OUT/'prompts/constrained.txt').write_text(prompt.replace(intro,replacement,1))
    write_rows(OUT/'cards.jsonl',result)
    files=[Path(__file__),Path(base.__file__),Path(__file__).with_name('quote_recovery.py'),PILOT/'protocol.json',PILOT/'cards.jsonl',sp,ordinarypath,core.CLUSTER/'embeddings.npz']+list((OUT/'prompts').glob('*.txt'))+list((OUT/'inputs').rglob('*.txt'))+[OUT/'cards.jsonl',OUT/'inputs/forbidden_context_hashes.json']
    cfg={'source_hashes':{**parent['source_hashes'],**{str(p):sha256(p) for p in files}},'matched_seeds':100,'concurrency':8,'model':core.MODEL,
      'changed_factor':'Supply top5 eligible ordinary candidates; generator selects one. Same seeds, AL references, label policy, common prompt, and delimiter-normalized checks.',
      'top_k_note':'Five is an operational pilot choice, not a literature-proven optimum. Only existing known labels are used.'}
    cfg['campaign']=digest(cfg);write_json(OUT/'protocol.json',cfg)
    requests=[]
    for start in range(0,len(result),4):
        req=base.generation_request(result[start:start+4],'constrained',cfg,OUT)
        schema=req['body']['text']['format']['schema']
        for alias,c in req['mapping'].items():
            s=schema['properties'][alias]
            s['properties']={'selected_ordinary_id':{'type':'string','enum':['none']+list(c['ordinary_options'])},**s['properties']}
            s['required'].append('selected_ordinary_id')
        req['id']=digest([req['campaign'],req['kind'],req['arm'],req['body'],req['mapping']]);requests.append(req)
    write_rows(OUT/'requests.jsonl',requests);write_json(OUT/'requests.sha256.json',{'sha256':sha256(OUT/'requests.jsonl')})
    return verify()


def collect(ledger):
    units=[];bad=[];reviews={};choice_counts=Counter();corrections=[]
    for rec in ledger.records():
        if rec['status']!='succeeded':continue
        req=rec['request'];data=core.parse_response(req,rec['response'])
        if req['kind']=='item_review':
            for alias,r in data.items():
                v={**r,**req['mapping'][alias]};reviews[v['id']]=v
            continue
        for alias,item in data.items():
            card=copy.deepcopy(req['mapping'][alias]);choice=item['selected_ordinary_id'];choice_counts[choice]+=1
            if choice=='none':
                bad.append({'seed_id':card['seed_id'],'reason':'no_comparable_ordinary','metadata':item});continue
            ordinary=card['ordinary_options'][choice]
            card['payload']['ordinary_comparison']={k:ordinary[k] for k in ['context','action','label']}
            fixed,changes=normalize_item(item,card)
            try:r=base.validate_item(fixed,card,'constrained')
            except ValueError as exc:
                bad.append({'seed_id':card['seed_id'],'reason':str(exc),'metadata':fixed});continue
            rid=digest([req['campaign'],card['seed_id'],r['context'],r['action']]);uid=digest([req['campaign'],card['seed_id']])
            assert all(r[k]==item['candidates'][0][k] for k in ['context','action','proposed_label'])
            row={**r,'id':rid,'unit_id':uid,'seed_id':card['seed_id'],'source_cluster':card['source_cluster'],'arm':'A','method_arm':'constrained_top5',
                 'request_id':req['id'],'selected_ordinary_id':ordinary['id'],'selected_ordinary_rank':int(choice[1:]),
                 'contrast_metadata':{k:v for k,v in fixed.items() if k!='candidates'}}
            units.append({'id':uid,'arm':'A','seed_id':card['seed_id'],'source_cluster':card['source_cluster'],'rows':[row]})
            if changes:corrections.append({'id':rid,'changes':changes})
    return units,bad,reviews,choice_counts,corrections


def run():
    cfg=verify()
    with process_lock(OUT/'lock'):
        ledger=Ledger(OUT/'calls.sqlite',cfg['campaign'],{'max_usd':.5,'max_requests':100,'max_seeds':{'A':100}})
        try:
            notify=lambda e:write_json(OUT/'status.json',e)
            asyncio.run(run_requests(read_rows(OUT/'requests.jsonl'),ledger,notify,cfg['concurrency']))
            units,bad,reviews,choice_counts,corrections=collect(ledger);screen=Screening(OUT,core.Sources())
            candidates=[r for u in units for r in u['rows']]
            pending=[r for r in candidates if r['id'] not in reviews and not screen.text_reason(r)]
            path=OUT/'review_requests.jsonl'
            if path.exists():reqs=read_rows(path)
            else:
                reqs=[core.item_review_request(b,cfg['campaign'],OUT/'inputs/prompts') for b in core.blind_batches(pending,20)]
                write_rows(path,reqs)
            asyncio.run(run_requests(reqs,ledger,notify,cfg['concurrency']))
            units,bad,reviews,choice_counts,corrections=collect(ledger)
            good,rejected=screen.screen(units,reviews,{})
            accepted=[r for u in good['A'] for r in u['rows']]
            for name,rows in [('candidates',candidates),('accepted',accepted),('rejected',bad+rejected),('reviews',list(reviews.values())),('quote_format_corrections',corrections)]:write_rows(OUT/(name+'.jsonl'),rows)
            result={'state':'complete','attempted':100,'accepted':len(accepted),'labels':dict(Counter(r['label'] for r in accepted)),
               'rejections':dict(Counter(r['reason'] for r in bad+rejected)),'ordinary_choices':dict(choice_counts),
               'accounted_usd':ledger.total(),'accepted_sha256':sha256(OUT/'accepted.jsonl'),'changed_factor':cfg['changed_factor']}
            write_json(OUT/'result.json',result);print(result)
        finally:ledger.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run']);a=p.parse_args()
    if a.stage=='prepare':print({'run':str(OUT),'campaign':prepare()['campaign']})
    else:run()
if __name__=='__main__':main()
