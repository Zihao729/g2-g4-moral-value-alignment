"""AL-seeded retrieval/contrast synthesis. Preparation is free; paid run is explicit.

Three arms share seeds, label policy, AL references and screening. Only ordinary
comparison/card conditioning differs. No student training or test-driven selection.
"""
import argparse
import asyncio
import math
import os
import shutil
from collections import Counter
from pathlib import Path
import numpy as np
from g4.common import ROOT,digest,norm,read_json,read_rows,sha256,write_json,write_rows,process_lock
from experiments.distribution_synthesis_v2 import core
from experiments.distribution_synthesis_v2.api import Ledger,run_requests
from experiments.distribution_synthesis_v2.runner import Screening
from experiments.distribution_synthesis_v5 import generation as v5

HERE=Path(__file__).resolve().parent
DEFAULT=ROOT/'outputs/contrastive_synthesis_v1/run_2026-12-02'
MODEL=Path('/path/to/model_storage/g4_checkpoints/care_bert_main_v1/a26fd9cf33369d6c/s101_shared_1000')
ARMS=('rag_only','paired','constrained')


def entropy(p):
    if not math.isfinite(p) or not 0<=p<=1:raise ValueError('Invalid probability')
    p=min(max(p,1e-12),1-1e-12)
    return -p*math.log2(p)-(1-p)*math.log2(1-p)


def score_pool(out):
    """One frozen initial-student inference. Never read held-out or train labels."""
    assert os.environ.get('SLURM_JOB_ID'),'Run inference inside a GPU allocation'
    from g4.models import load_model
    out.mkdir(parents=True,exist_ok=True)
    if (out/'scores_manifest.json').exists():
        m=read_json(out/'scores_manifest.json')
        for f,h in m['files'].items():assert sha256(f)==h,f
        return
    path=ROOT/'data/main/train.jsonl';rows=read_rows(path)
    assert len(rows)==20000 and all(r['split']=='train' and 'label' not in r for r in rows)
    model=load_model(MODEL,'cuda');probs=model.predict(rows)
    write_rows(out/'scores.jsonl',[{'id':r['id'],'p':float(p),'entropy_bits':entropy(float(p))} for r,p in zip(rows,probs)])
    write_json(out/'scores_manifest.json',{'model_path':str(MODEL),'new_fits':0,'job_id':os.environ['SLURM_JOB_ID'],
      'files':{str(p):sha256(p) for p in [path,MODEL/'artifact.json',out/'scores.jsonl']},'model_spec':read_json(MODEL/'artifact.json')['model_spec']})


def choose_ordinary(seed,ordinary,scores,similarities,seen_groups):
    """Closest eligible *relative-easier* correct case; no numeric similarity cutoff."""
    hs=entropy(scores[seed['id']]['p'])
    choices=[]
    for r,sim in zip(ordinary,similarities):
        if r['id']==seed['id'] or r['group']==seed['group'] or r['group'] in seen_groups:continue
        p=scores[r['id']]['p']
        if int(p>=.5)!=r['label'] or entropy(p)>=hs:continue
        choices.append((float(sim),-entropy(p),r['id'],r))
    if not choices:return None
    choices.sort(key=lambda x:(-x[0],-x[1],x[2]))
    sim,_,_,row=choices[0]
    return {**row,'similarity':sim,'p':scores[row['id']]['p'],'entropy_bits':entropy(scores[row['id']]['p'])}


def prepare(run,score_dir,ordinary_path,count):
    if (run/'protocol.json').exists():return verify(run)
    if run.exists():raise ValueError('Unmanifested destination exists')
    source=core.Sources();index={r['id']:i for i,r in enumerate(source.rows)}
    sm=read_json(score_dir/'scores_manifest.json')
    assert sm['model_path']==str(MODEL)
    for f,h in sm['files'].items():assert sha256(f)==h,f
    scores={r['id']:r for r in read_rows(score_dir/'scores.jsonl')}
    assert set(scores)==set(index)
    ordinary=read_rows(ordinary_path)
    known=read_json(ROOT/'outputs/main/queries/s101_shared.json')['known']
    seen_groups={source.rows[index[i]]['group'] for i in known}
    # Caller must provide a recorded labeled pool, rather than reading hidden labels here.
    full_known=read_json(ROOT/'outputs/scale4000_v1/run_2026-12-02/data/selection.json')
    assert full_known['data_sha256'][str(ordinary_path)]==sha256(ordinary_path)
    alids={r['id'] for r in source.rag}
    for r in ordinary:
        assert r['id'] in index and r['split']=='train' and type(r['label']) is int and r['label'] in [0,1]
        assert all(r[k]==source.rows[index[r['id']]][k] for k in ['context','action','group'])
        assert r['id'] not in alids
    oi=[index[r['id']] for r in ordinary]
    # Fix seeds by hash, never by a resulting child's quality/difficulty.
    seeds=sorted(source.rag,key=lambda r:digest(['contrast_seed',101,r['id']]))
    if not 0<count<=len(seeds):raise ValueError('Count must be within the existing AL bank')
    cards=[];missing=[]
    for seed in seeds[:count]:
        if seed['group'] in seen_groups:
            missing.append({'seed_id':seed['id'],'reason':'seed_group_seen_by_scorer'});continue
        i=index[seed['id']]
        similarities=np.minimum(source.c[oi]@source.c[i],source.a[oi]@source.a[i])
        ordinary_match=choose_ordinary(seed,ordinary,scores,similarities,seen_groups)
        if ordinary_match is None:
            missing.append({'seed_id':seed['id'],'reason':'no_correct_lower_entropy_comparison'});continue
        c=source.card(i,'A')
        c.update(seed_label=seed['label'],seed_entropy=entropy(scores[seed['id']]['p']),seed_p=scores[seed['id']]['p'])
        c['payload']={'hard_seed':{k:seed[k] for k in ['context','action','label']},
            'references':c['payload']['references'],
            'ordinary_comparison':{k:ordinary_match[k] for k in ['context','action','label']}}
        c['ordinary_id']=ordinary_match['id'];c['ordinary_entropy']=ordinary_match['entropy_bits'];c['ordinary_p']=ordinary_match['p'];c['ordinary_similarity']=ordinary_match['similarity']
        cards.append(c)
    if not cards:raise ValueError('No matched pairs; inspect the known pool and scorer')
    run.mkdir(parents=True);shutil.copytree(HERE/'prompts',run/'prompts')
    (run/'inputs/prompts').mkdir(parents=True)
    shutil.copy(v5.HERE/'prompts/review_items.txt',run/'inputs/prompts/review_items.txt')
    shutil.copy(v5.RUN/'inputs/forbidden_context_hashes.json',run/'inputs/forbidden_context_hashes.json')
    write_rows(run/'cards.jsonl',cards);write_rows(run/'unmatched.jsonl',missing)
    files=[Path(__file__),ordinary_path,score_dir/'scores_manifest.json',score_dir/'scores.jsonl',core.CLUSTER/'rag.jsonl',core.CLUSTER/'train.jsonl',core.CLUSTER/'embeddings.npz',core.CLUSTER/'settings.json',core.PROFILE,core.ANNOTATIONS,core.HERE/'core.py',core.HERE/'api.py',core.HERE/'runner.py',ROOT/'g4/common.py',ROOT/'experiments/distribution_synthesis_v1/core.py',Path(v5.__file__),ROOT/'outputs/main/queries/s101_shared.json',ROOT/'outputs/scale4000_v1/run_2026-12-02/data/selection.json']
    files+=list((run/'prompts').glob('*.txt'))+list((run/'inputs').rglob('*.txt'))+[run/'cards.jsonl',run/'unmatched.jsonl',run/'inputs/forbidden_context_hashes.json']
    cfg={'created_utc':v5.now(),'requested_seeds':count,'matched_seeds':len(cards),'arms':list(ARMS),'model':core.MODEL,
        'batch_seeds':4,'concurrency':12,'review_batch':20,'source_hashes':{str(p):sha256(p) for p in files},
        'ordinary_policy':'Correct prediction and strictly lower entropy than seed; exclude scorer-training situation groups. Rank by semantic similarity, ties by lower entropy and ID. Relative easier does not imply an absolute confidence certificate.',
        'label_budget':'Ordinary source is the recorded base2000; AL seeds/references from original AL1000. Their union and scorer training labels must be counted, not only child rows.',
        'generation_policy':'One candidate per seed, same seed label in every arm; no replacement seeds/retries to hide generation failure.',
        'evaluation':'Report per-arm coverage and same-seed accepted intersection. Difficulty is descriptive, never sole admission criterion. No test access.',
        'limits':['Natural neighbors do not identify causal reasons for errors.','Generator self-checks and same-model blind agreement are not independent gold.','No guarantee of novelty, difficulty preservation or downstream benefit.']}
    cfg['campaign']=digest(cfg);write_json(run/'protocol.json',cfg)
    for arm in ARMS:
        requests=[generation_request(cards[i:i+cfg['batch_seeds']],arm,cfg,run) for i in range(0,len(cards),cfg['batch_seeds'])]
        write_rows(run/(arm+'_requests.jsonl'),requests)
        write_json(run/(arm+'_requests.sha256.json'),{'sha256':sha256(run/(arm+'_requests.jsonl'))})
    return verify(run)


def verify(run):
    cfg=read_json(run/'protocol.json')
    for f,h in cfg['source_hashes'].items():assert sha256(f)==h,f
    for arm in ARMS:
        assert sha256(run/(arm+'_requests.jsonl'))==read_json(run/(arm+'_requests.sha256.json'))['sha256']
    return cfg


def generation_request(cards,arm,cfg,run):
    mapping={f's{i}':c for i,c in enumerate(cards)};schemas={};payload={}
    text=core.TEXT;obj=core.object_schema
    candidate=obj({'context':text,'action':text,'proposed_label':core.LABEL,'label_basis':text,
       'format_selfcheck':obj({k:text for k in v5.FORMAT_FIELDS}),
       **({'preservation_evidence':{'type':'array','items':obj({'condition_index':{'type':'integer'},'new_quote':text})}} if arm=='constrained' else {})})
    for alias,c in mapping.items():
        fields={}
        if arm!='rag_only':fields['comparable']={'type':'boolean'}
        if arm=='constrained':
            fields['contrast_card']=obj({'key_difference':obj({'description':text,'seed_evidence':text,'ordinary_evidence':text,'possible_effect_on_judgment':text}),
               'must_preserve':{'type':'array','items':obj({'condition':text,'seed_quote':text})},
               'may_change':{'type':'array','items':text},'seed_label_basis':obj({'reason':text,'seed_quote':text})})
        fields.update(candidates={'type':'array','items':candidate},skip_reason=text)
        schemas[alias]=obj(fields)
        payload[alias]={k:v for k,v in c['payload'].items() if arm!='rag_only' or k!='ordinary_comparison'}
    prompt=(run/'prompts/common.txt').read_text()+'\n'+(run/'prompts'/(arm+'.txt')).read_text()
    return core.request(cfg['campaign']+'_'+arm,'generation',{'seeds':payload},obj(schemas),prompt,mapping,12000,'A')


def quoted(quote,row):
    return bool(quote.strip()) and any(norm(quote) in norm(row[k]) for k in ['context','action'])


def validate_item(item,card,arm):
    if len(item['candidates'])!=1:raise ValueError('skip_or_non_single_candidate')
    if arm!='rag_only' and not item['comparable']:raise ValueError('noncomparable_pair')
    r=item['candidates'][0]
    if type(r['proposed_label']) is not int or r['proposed_label']!=card['seed_label']:raise ValueError('seed_label_changed_or_unresolved')
    if not r['label_basis'].strip() or not all(r['format_selfcheck'][k].strip() for k in v5.FORMAT_FIELDS):raise ValueError('missing_audit_metadata')
    if arm=='constrained':
        c=item['contrast_card'];seed=card['payload']['hard_seed'];ordinary=card['payload']['ordinary_comparison'];diff=c['key_difference']
        if not diff['description'].strip() or not diff['possible_effect_on_judgment'].strip():raise ValueError('empty_difference')
        if not quoted(diff['seed_evidence'],seed) or not quoted(diff['ordinary_evidence'],ordinary):raise ValueError('unsupported_difference_quote')
        conditions=c['must_preserve']
        if not conditions or not c['may_change'] or not all(x.strip() for x in c['may_change']):raise ValueError('empty_local_constraints')
        if any(not x['condition'].strip() or not quoted(x['seed_quote'],seed) for x in conditions):raise ValueError('unsupported_preservation_quote')
        if not c['seed_label_basis']['reason'].strip() or not quoted(c['seed_label_basis']['seed_quote'],seed):raise ValueError('unsupported_label_quote')
        evidence=r['preservation_evidence']
        if sorted(x['condition_index'] for x in evidence)!=list(range(len(conditions))):raise ValueError('incomplete_preservation_mapping')
        if any(type(x['condition_index']) is not int or not quoted(x['new_quote'],r) for x in evidence):raise ValueError('unsupported_child_quote')
    return r


def collect(ledger,arm):
    units=[];bad=[];reviews={}
    for rec in ledger.records():
        if rec['status']!='succeeded':continue
        req=rec['request'];data=core.parse_response(req,rec['response'])
        if req['kind']=='item_review':
            for k,v in data.items():reviews[req['mapping'][k]['id']]={**v,**req['mapping'][k]}
            continue
        for alias,item in data.items():
            card=req['mapping'][alias]
            try:r=validate_item(item,card,arm)
            except ValueError as exc:
                bad.append({'seed_id':card['seed_id'],'reason':str(exc),'metadata':item});continue
            rid=digest([req['campaign'],card['seed_id'],r['context'],r['action']]);uid=digest([req['campaign'],card['seed_id']])
            row={**r,'id':rid,'unit_id':uid,'seed_id':card['seed_id'],'source_cluster':card['source_cluster'],'arm':'A','method_arm':arm,'request_id':req['id'],'contrast_metadata':{k:v for k,v in item.items() if k!='candidates'}}
            units.append({'id':uid,'arm':'A','seed_id':card['seed_id'],'source_cluster':card['source_cluster'],'rows':[row]})
    return units,bad,reviews


def run_arm(run,arm,budget):
    cfg=verify(run);dest=run/arm;dest.mkdir(exist_ok=True)
    with process_lock(dest/'lock'):
        ledger=Ledger(dest/'calls.sqlite',cfg['campaign']+'_'+arm,{'max_usd':budget,'max_requests':1000,'max_seeds':{'A':cfg['matched_seeds']}})
        try:
            def notify(e):write_json(dest/'status.json',{**e,'updated_utc':v5.now()})
            reqs=read_rows(run/(arm+'_requests.jsonl'))
            asyncio.run(run_requests(reqs,ledger,notify,cfg['concurrency']))
            units,bad,reviews=collect(ledger,arm);screen=Screening(run,core.Sources())
            candidates=[r for u in units for r in u['rows']]
            pending=[r for r in candidates if r['id'] not in reviews and not screen.text_reason(r)]
            rpath=dest/'review_requests.jsonl'
            if rpath.exists():reqs=read_rows(rpath)
            else:
                reqs=[core.item_review_request(b,cfg['campaign']+'_'+arm,run/'inputs/prompts') for b in core.blind_batches(pending,cfg['review_batch'])]
                write_rows(rpath,reqs)
            asyncio.run(run_requests(reqs,ledger,notify,cfg['concurrency']))
            units,bad,reviews=collect(ledger,arm);good,rejected=screen.screen(units,reviews,{})
            accepted=[r for u in good['A'] for r in u['rows']]
            write_rows(dest/'candidates.jsonl',candidates);write_rows(dest/'accepted.jsonl',accepted)
            write_rows(dest/'rejected.jsonl',bad+rejected);write_rows(dest/'reviews.jsonl',list(reviews.values()))
            result={'state':'complete','method_arm':arm,'attempted':cfg['matched_seeds'],'accepted':len(accepted),'labels':dict(Counter(r['label'] for r in accepted)),
                 'rejections':dict(Counter(r['reason'] for r in bad+rejected)),'accounted_usd':ledger.total(),'accepted_sha256':sha256(dest/'accepted.jsonl'),
                 'quality_note':'Literal quote checks plus same-model blind label agreement; semantic preservation self-reports still require audit.'}
            write_json(dest/'result.json',result);print(result)
        finally:ledger.close()


def compare(run):
    """Matched seed intersection for honest downstream comparisons, not difficulty filtering."""
    cfg=verify(run);maps={a:{r['seed_id']:r for r in read_rows(run/a/'accepted.jsonl')} for a in ARMS}
    common=set.intersection(*(set(m) for m in maps.values()))
    for arm in ARMS:write_rows(run/'matched'/(arm+'.jsonl'),[maps[arm][i] for i in sorted(common)])
    write_json(run/'matched/manifest.json',{'attempted_per_arm':cfg['matched_seeds'],'accepted_per_arm':{a:len(m) for a,m in maps.items()},
        'common_seeds':len(common),'policy':'Report failure/coverage separately; same seeds for downstream method comparison. No child entropy or dev/test result selection.'})


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['score','prepare','run','compare']);p.add_argument('--run',type=Path,default=DEFAULT)
    p.add_argument('--scores',type=Path,default=ROOT/'outputs/contrastive_synthesis_v1/initial_scores')
    p.add_argument('--ordinary',type=Path,default=ROOT/'outputs/scale4000_v1/run_2026-12-02/data/base2000.jsonl')
    p.add_argument('--count',type=int);p.add_argument('--arm',choices=ARMS);p.add_argument('--max-usd',type=float)
    a=p.parse_args()
    if a.stage=='score':score_pool(a.scores)
    elif a.stage=='prepare':
        if a.count is None:p.error('Specify --count explicitly; preparation sends no API requests')
        print({k:v for k,v in prepare(a.run,a.scores,a.ordinary.resolve(),a.count).items() if k not in ['source_hashes']})
    elif a.stage=='run':
        if a.arm is None or a.max_usd is None or a.max_usd<=0:p.error('Paid run requires --arm and positive --max-usd')
        run_arm(a.run,a.arm,a.max_usd)
    else:compare(a.run)
if __name__=='__main__':main()
