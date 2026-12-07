"""Recover delimiter-only quote false rejections without changing or regenerating text."""
import asyncio
import copy
import json
import shutil
import sqlite3
from pathlib import Path
from g4.common import digest,read_json,read_rows,sha256,write_json,write_rows,process_lock
from experiments.distribution_synthesis_v2 import core
from experiments.distribution_synthesis_v2.api import Ledger,run_requests
from experiments.distribution_synthesis_v2.runner import Screening
from .pipeline import verify,quoted,validate_item
from .pilot import PILOT

OUT=PILOT.with_name(PILOT.name+'_quote_fixed')
DELIMITERS={'"':'"',"'":"'",'“':'”','‘':'’','`':'`'}


def normalize_evidence(value,row):
    if quoted(value,row):return value
    v=value.strip()
    # Accept only removal of paired outer quotation marks, then require literal evidence.
    for _ in range(3):
        if len(v)<2 or DELIMITERS.get(v[0])!=v[-1]:break
        v=v[1:-1].strip()
        if quoted(v,row):return v
    return value


def normalize_item(item,card):
    item=copy.deepcopy(item);changes=[]
    if not item['candidates']:return item,changes
    c=item['contrast_card'];r=item['candidates'][0]
    targets=[(c['key_difference'],'seed_evidence',card['payload']['hard_seed']),
             (c['key_difference'],'ordinary_evidence',card['payload']['ordinary_comparison']),
             (c['seed_label_basis'],'seed_quote',card['payload']['hard_seed'])]
    targets += [(x,'seed_quote',card['payload']['hard_seed']) for x in c['must_preserve']]
    targets += [(x,'new_quote',r) for x in r['preservation_evidence']]
    for obj,key,row in targets:
        before=obj[key];after=normalize_evidence(before,row)
        if before!=after:
            obj[key]=after;changes.append({'field':key,'before':before,'after':after})
    return item,changes


def main():
    cfg=verify(PILOT)
    if not OUT.exists():
        OUT.mkdir()
        for name in ['prompts','inputs']:shutil.copytree(PILOT/name,OUT/name)
        for name in ['cards.jsonl','unmatched.jsonl']+[a+s for a in ['rag_only','paired','constrained'] for s in ['_requests.jsonl','_requests.sha256.json']]:shutil.copy(PILOT/name,OUT/name)
        for arm in ['rag_only','paired']:
            (OUT/arm).mkdir()
            for name in ['result.json','candidates.jsonl','accepted.jsonl','rejected.jsonl','reviews.jsonl']:shutil.copy(PILOT/arm/name,OUT/arm/name)
        cfg['postprocessing_amendment']='Strip paired outer evidence-quotation delimiters only when the interior is a literal source substring; do not change generated context/action/label, seeds, prompts or original API responses.'
        cfg['source_hashes'][str(Path(__file__))]=sha256(Path(__file__))
        write_json(OUT/'protocol.json',cfg)
    verify(OUT)
    dest=OUT/'constrained';dest.mkdir(exist_ok=True)
    if (dest/'result.json').exists():print(read_json(dest/'result.json'));return
    with process_lock(dest/'lock'):
        db=sqlite3.connect('file:'+str(PILOT/'constrained/calls.sqlite')+'?mode=ro',uri=True)
        records=[(json.loads(a),json.loads(b)) for a,b in db.execute("select request,response from calls where kind='generation' and status='succeeded' order by rowid")];db.close()
        units=[];bad=[];corrections=[]
        for req,raw in records:
            data=core.parse_response(req,raw)
            for alias,item in data.items():
                card=req['mapping'][alias];fixed,changes=normalize_item(item,card)
                try:r=validate_item(fixed,card,'constrained')
                except ValueError as exc:
                    bad.append({'seed_id':card['seed_id'],'reason':str(exc),'metadata':fixed});continue
                rid=digest([req['campaign'],card['seed_id'],r['context'],r['action']]);uid=digest([req['campaign'],card['seed_id']])
                assert all(r[k]==item['candidates'][0][k] for k in ['context','action','proposed_label'])
                row={**r,'id':rid,'unit_id':uid,'seed_id':card['seed_id'],'source_cluster':card['source_cluster'],'arm':'A','method_arm':'constrained','request_id':req['id'],'contrast_metadata':{k:v for k,v in fixed.items() if k!='candidates'}}
                units.append({'id':uid,'arm':'A','seed_id':card['seed_id'],'source_cluster':card['source_cluster'],'rows':[row]})
                if changes:corrections.append({'id':rid,'seed_id':card['seed_id'],'changes':changes})
        reviews={r['id']:r for r in read_rows(PILOT/'constrained/reviews.jsonl')}
        screen=Screening(OUT,core.Sources());candidates=[r for u in units for r in u['rows']]
        pending=[r for r in candidates if r['id'] not in reviews and not screen.text_reason(r)]
        campaign=digest([cfg['campaign'],'quote_delimiter_recovery1'])
        reqs=[core.item_review_request(b,campaign,OUT/'inputs/prompts') for b in core.blind_batches(pending,20)]
        write_rows(dest/'recovery_review_requests.jsonl',reqs)
        ledger=Ledger(dest/'recovery_calls.sqlite',campaign,{'max_usd':.25,'max_requests':30,'max_seeds':{}})
        try:
            asyncio.run(run_requests(reqs,ledger,lambda e:print(e,flush=True),4))
            for rec in ledger.records():
                assert rec['status']=='succeeded'
                data=core.parse_response(rec['request'],rec['response'])
                for alias,r in data.items():
                    v={**r,**rec['request']['mapping'][alias]};reviews[v['id']]=v
            good,rejected=screen.screen(units,reviews,{})
            accepted=[r for u in good['A'] for r in u['rows']]
            write_rows(dest/'candidates.jsonl',candidates);write_rows(dest/'accepted.jsonl',accepted)
            write_rows(dest/'rejected.jsonl',bad+rejected);write_rows(dest/'reviews.jsonl',list(reviews.values()))
            write_rows(dest/'quote_format_corrections.jsonl',corrections)
            from collections import Counter
            old=read_json(PILOT/'constrained/result.json')
            result={'state':'complete','method_arm':'constrained','attempted':100,'accepted':len(accepted),'labels':dict(Counter(r['label'] for r in accepted)),
                'rejections':dict(Counter(r['reason'] for r in bad+rejected)),'accounted_usd':old['accounted_usd']+ledger.total(),'recovery_usd':ledger.total(),
                'accepted_sha256':sha256(dest/'accepted.jsonl'),'delimiter_corrected_candidates':len(corrections),'original_accepted':old['accepted'],
                'quality_note':'Same generated texts; corrected quote delimiters, then blind label review for previously unreviewed candidates. Original responses/results preserved.'}
            write_json(dest/'result.json',result);print(result)
        finally:ledger.close()
if __name__=='__main__':main()
