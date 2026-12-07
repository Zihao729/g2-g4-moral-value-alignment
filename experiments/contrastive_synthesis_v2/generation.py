"""CPU/API synthesis: v5 controls plus one local AL/ordinary contrast factor."""
import argparse,asyncio,json,os,shutil,html,statistics
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
from functools import lru_cache
from g4.common import digest,norm,read_json,read_rows,sha256,write_json,write_rows,process_lock
from experiments.distribution_synthesis_v2 import core
from experiments.distribution_synthesis_v2.api import Ledger,run_requests
from experiments.distribution_synthesis_v2.runner import Screening
HERE=Path(__file__).resolve().parent
ROOT=core.ROOT
OLD=ROOT/'outputs/distribution_synthesis_v2/run_2026-11-13_r2'
V5=ROOT/'outputs/distribution_synthesis_v5/run_2026-11-13_AL_format_first'
TOP5=ROOT/'outputs/contrastive_synthesis_v1/top5_2000_v1/cards.jsonl'
RUN=ROOT/'outputs/contrastive_synthesis_v2/run_2026-12-03_style_matched'
FORMAT_FIELDS=['context_form','action_form','context_action_relation','revision_note']
CONTRAST_FIELDS=['key_difference','al_quote','ordinary_quote','influence_on_new_case']
def now():return datetime.now(timezone.utc).isoformat()
def check(ok,msg):
 if not ok:raise ValueError(msg)
def update(run,state,**kw):
 p=run/'status.json';d=read_json(p) if p.exists() else {};d.update(state=state,updated_utc=now(),**kw);write_json(p,d)
 print(json.dumps({'state':state,**kw},ensure_ascii=False),flush=True)
def prepare(run):
 if (run/'manifest.json').exists():return verify(run)
 check(not run.exists(),'Unmanifested existing run')
 source=core.Sources();slots=read_json(V5/'inputs/slots.json')
 old=read_rows(OLD/'evaluation/A/training_1000.jsonl');ix={r['id']:i for i,r in enumerate(source.rows)}
 check({s['original_seed_id'] for s in slots}=={r['seed_id'] for r in old},'Old seed cohort differs')
 check(all(s['index']==ix[s['original_seed_id']] for s in slots),'Old seed indices differ')
 options=ordinary_by_al();alids={r['id'] for r in source.rag}
 check(set(options).issubset(alids) and len(options)>=990,'Missing ordinary retrieval cards')
 check(len(slots)==1000,'Wrong slots')
 pilot=[s['slot_id'] for c in range(20) for s in [x for x in slots if x['source_cluster']==c][:5]]
 run.mkdir(parents=True);(run/'inputs').mkdir();(run/'rounds').mkdir()
 (run/'inputs/prompts').mkdir();[shutil.copy(HERE/'prompts'/name,run/'inputs/prompts'/name) for name in ['generate_single.txt','review_items.txt']];shutil.copy(OLD/'inputs/forbidden_context_hashes.json',run/'inputs/forbidden_context_hashes.json')
 write_json(run/'inputs/slots.json',slots)
 cfg={'created_utc':now(),'model':core.MODEL,'target_rows':1000,'source_cluster_quotas':dict(Counter(s['source_cluster'] for s in slots)),'pilot_slot_ids':pilot,'concurrency':12,'batch_seeds':4,'review_batch':20,'max_slot_attempts':8,'max_rounds':12,'budget':{'max_usd':3.,'max_requests':1800,'max_seeds':{'A':3000}},'label_policy':'Same as v5: no requested seed class, no class quota or loss weights; final new action is labeled independently and separately blind-reviewed.','style_policy':'Same five actual AL references as v5 govern form; same descriptive same-response format check. Ordinary examples only supply optional decision contrast, never a writing template.','source_policy':'Exact v5 original slots, same source-cluster quotas; replacements in same cluster, one distinct seed per accepted row.','contrast_policy':'For each AL reference, supply its five previously retrieved relative-easier ordinary candidates; generator may use one meaningful pair to describe a local decision difference. No seed-label inheritance or hard semantic-preservation contract.','pricing':{'input_per_million':.1,'cached_input_per_million':.01,'cache_write_per_million':.125,'output_per_million':.5,'official_source':'https://developers.openai.com/api/docs/pricing','checked':'2026-11-13'},'estimated_usd':[.5,1.5],'estimated_basis':'v5 spent USD 0.333; extra ordinary context and contrast metadata increase tokens; provisional planning range, not an incurred charge.','gpu':False,'automatic_training':False,'limitations':['Same-Luna review is not human gold.','Contrast notes and format self-checks are generator self-reports, not independent evidence of student benefit.','Source-cluster quotas do not prove generated topic membership.','Natural ordinary neighbors do not identify causal reasons for model errors.']}
 files=[HERE/'generation.py',core.HERE/'core.py',core.HERE/'api.py',core.HERE/'runner.py',ROOT/'g4/common.py',ROOT/'experiments/distribution_synthesis_v1/core.py',core.PROFILE,core.ANNOTATIONS,OLD/'evaluation/A/training_1000.jsonl',V5/'inputs/slots.json',TOP5]+[core.CLUSTER/n for n in ['train.jsonl','rag.jsonl','embeddings.npz','settings.json']]
 hashes={str(p):sha256(p) for p in files};cfg['campaign']=digest([cfg,slots,hashes,{p.name:sha256(p) for p in (run/'inputs/prompts').glob('*.txt')}])
 write_json(run/'inputs/config.json',cfg);write_json(run/'manifest.json',{'campaign':cfg['campaign'],'code_sources':hashes,'inputs':{str(p.relative_to(run)):sha256(p) for p in (run/'inputs').rglob('*') if p.is_file()}})
 update(run,'prepared',target_rows=1000,budget_usd=3.,gpu_requested=False);return verify(run)
def verify(run):
 m=read_json(run/'manifest.json')
 for p,h in m['code_sources'].items():check(sha256(p)==h,'Frozen source changed:'+p)
 for p,h in m['inputs'].items():check(sha256(run/p)==h,'Frozen input changed:'+p)
 cfg=read_json(run/'inputs/config.json');check(cfg['campaign']==m['campaign'],'Identity mismatch');return cfg

@lru_cache(maxsize=1)
def ordinary_by_al():
 cards=read_rows(TOP5)
 check(len({c['seed_id'] for c in cards})==len(cards),'Repeated AL retrieval card')
 return {c['seed_id']:c['ordinary_options'] for c in cards}

def card(source,slot,index):
 c=source.card(index,'A');c['slot_id']=slot['slot_id']
 c['payload']={k:v for k,v in c['payload'].items() if k in ['seed','references']}
 options=ordinary_by_al()
 c['payload']['ordinary_candidates']={
  alias:{key:{f:r[f] for f in ('context','action','label')}
         for key,r in options.get(alid,{}).items()}
  for alias,alid in c['aliases'].items()}
 return c

def generation_request(cards,cfg,run):
 mapping={'s'+str(i):c for i,c in enumerate(cards)};schemas={}
 for alias,c in mapping.items():
  candidate=core.object_schema({'context':core.TEXT,'action':core.TEXT,'proposed_label':core.LABEL,'label_basis':core.TEXT,'relevant_reference_ids':core.reference_array(c['aliases']),'primary_reference_id':{'type':'string','enum':list(c['aliases'])},'format_selfcheck':core.object_schema({k:core.TEXT for k in FORMAT_FIELDS})})
  contrast=core.object_schema({'used':core.BOOL,
   'al_reference_id':{'type':'string','enum':['none']+list(c['aliases'])},
   'ordinary_option_id':{'type':'string','enum':['none','O1','O2','O3','O4','O5']},
   **{k:core.TEXT for k in CONTRAST_FIELDS}})
  schemas[alias]=core.object_schema({'candidates':{'type':'array','items':candidate},'contrast_card':contrast,'skip_reason':core.TEXT})
 payload={'seeds':{k:c['payload'] for k,c in mapping.items()}}
 return core.request(cfg['campaign'],'generation',payload,core.object_schema(schemas),(run/'inputs/prompts/generate_single.txt').read_text(),mapping,11000,'A')

def contrast_warnings(note,c,primary):
 if not note['used']:return []
 warnings=[];alias=note['al_reference_id'];option=note['ordinary_option_id']
 if alias!=primary:warnings.append('contrast_style_anchor_mismatch')
 ref=next((r for r in c['payload']['references'] if r['id']==alias),None)
 ordinary=c['payload']['ordinary_candidates'].get(alias,{}).get(option)
 if ref is None or ordinary is None:return warnings+['contrast_pair_missing']
 if not note['key_difference'].strip() or not note['influence_on_new_case'].strip():
  warnings.append('contrast_explanation_missing')
 if not note['al_quote'].strip() or not any(norm(note['al_quote']) in norm(ref[k]) for k in ('context','action')):
  warnings.append('al_quote_unsupported')
 if not note['ordinary_quote'].strip() or not any(norm(note['ordinary_quote']) in norm(ordinary[k]) for k in ('context','action')):
  warnings.append('ordinary_quote_unsupported')
 return warnings

def collect(ledger):
 units,bad,items,transfers,cards=[],[],{},{},{}
 for rec in ledger.records():
  req=rec['request']
  if req['kind']=='generation':
   for c in req['mapping'].values():cards[c['seed_id']]=c
  if rec['status']!='succeeded':continue
  if req['kind']=='generation':
   try:u,b=core.generation_units(req,rec['response'])
   except (ValueError,KeyError,TypeError) as exc:
    bad.extend({'seed_id':c['seed_id'],'reason':'invalid_generation_'+type(exc).__name__} for c in req['mapping'].values());continue
   bad.extend(b)
   for un in u:
    r=un['rows'][0];c=cards[r['seed_id']]
    try:
     anchor=c['aliases'][r['primary_reference_id']];check(anchor in r['relevant_reference_ids'],'Primary reference missing from cited references')
     check(all(r['format_selfcheck'][k].strip() for k in FORMAT_FIELDS),'Missing descriptive format notes')
     note=un['generation_metadata']['contrast_card']
     warnings=contrast_warnings(note,c,r['primary_reference_id'])
     r.update(primary_reference_id=anchor,slot_id=c['slot_id'],contrast_card=note,contrast_warnings=warnings)
     units.append(un)
    except (KeyError,ValueError) as exc:bad.append({'id':r['id'],'seed_id':r['seed_id'],'reason':str(exc)})
  else:
   data=core.parse_response(req,rec['response']);target=items
   check(req['kind']=='item_review','Only original blind label review is allowed')
   for alias,result in data.items():
    value={**result,**req['mapping'][alias],'request_id':req['id']};rid=value['id']
    check(rid not in target or target[rid]==value,'Repeated inconsistent review');target[rid]=value
 return units,bad,items,transfers,cards

def screened(run,screen,ledger):
 units,initial,items,transfers,cards=collect(ledger);good,bad=screen.screen(units,items,{})
 accepted={};more=[]
 exclusions=read_json(run/'exclusions.json') if (run/'exclusions.json').exists() else {}
 for u in good['A']:
  r=u['rows'][0];reason=None
  if r['id'] in exclusions:reason='content_audit_exclusion'
  if reason:more.append({'id':r['id'],'seed_id':r['seed_id'],'reason':reason});continue
  sid=r['slot_id'];check(sid not in accepted,'Multiple accepted rows per slot');accepted[sid]={**r,'quality_status':'blind_label_consistent_format_notes_unverified'}
 candidates=[r for u in units for r in u['rows']]
 write_rows(run/'candidates.jsonl',candidates);write_rows(run/'accepted.jsonl',sorted(accepted.values(),key=lambda r:r['slot_id']));write_rows(run/'rejected.jsonl',initial+bad+more);write_rows(run/'item_reviews.jsonl',list(items.values()));write_rows(run/'format_selfchecks.jsonl',[{'id':r['id'],**r['format_selfcheck']} for r in candidates])
 report={'accepted':len(accepted),'candidate_rows':len(candidates),'attempted_seeds':len(cards),'labels':dict(Counter(r['label'] for r in accepted.values())),'rejections':dict(Counter(b['reason'] for b in initial+bad+more)),'contrast_used':sum(r['contrast_card']['used'] for r in accepted.values()),'contrast_warnings':dict(Counter(w for r in accepted.values() for w in r['contrast_warnings'])),'api_calls':len(ledger.records()),'accounted_usd':ledger.total(),'independent_gold':False}
 write_json(run/'screen_report.json',report)
 return accepted,report

def dispatch(reqs,run,folder,name,ledger,cfg):
 path=folder/(name+'.jsonl')
 if path.exists():reqs=read_rows(path)
 else:write_rows(path,reqs)
 seal=folder/(name+'.sha256.json')
 if seal.exists():check(read_json(seal)['sha256']==sha256(path),'Request file changed')
 else:write_json(seal,{'sha256':sha256(path)})
 def notify(e):
  update(run,folder.name+'_'+name,api_calls=len(ledger.records()),accounted_usd=ledger.total(),pid=os.getpid(),in_flight=e['in_flight'])
 asyncio.run(run_requests(reqs,ledger,notify,cfg['concurrency']))

def execute_round(run,source,screen,ledger,cfg,slots,number):
 folder=run/'rounds'/f'round_{number:02d}';folder.mkdir(exist_ok=True)
 if (folder/'completed.json').exists():return
 if (folder/'cards.json').exists():cards=read_json(folder/'cards.json')
 else:
  accepted,_=screened(run,screen,ledger);used=set();attempts=Counter()
  for rec in ledger.records():
   if rec['request']['kind']=='generation':
    for c in rec['request']['mapping'].values():used.add(c['index']);attempts[c['slot_id']]+=1
  groups={source.rows[i]['group'] for i in used};cards=[]
  pending=[s for s in slots if s['slot_id'] not in accepted];reserved={s['index'] for s in pending if attempts[s['slot_id']]==0}
  for s in pending:
   check(attempts[s['slot_id']]<cfg['max_slot_attempts'],'Slot cap reached: '+s['slot_id'])
   i=s['index'];reserved.discard(i)
   if i in used or source.rows[i]['group'] in groups:
    i=next((j for j in source.queues[s['source_cluster']] if j not in used and j not in reserved and source.rows[j]['group'] not in groups),None)
   check(i is not None,'No replacement seed');used.add(i);groups.add(source.rows[i]['group']);cards.append(card(source,s,i))
  write_json(folder/'cards.json',cards)
 reqs=[generation_request(cards[i:i+cfg['batch_seeds']],cfg,run) for i in range(0,len(cards),cfg['batch_seeds'])]
 dispatch(reqs,run,folder,'generation',ledger,cfg)
 units,_,items,transfers,mappings=collect(ledger)
 pending=[r for u in units for r in u['rows'] if r['id'] not in items and not screen.text_reason(r)]
 reqs=[core.item_review_request(b,cfg['campaign'],run/'inputs/prompts') for b in core.blind_batches(pending,cfg['review_batch'])]
 dispatch(reqs,run,folder,'item_review',ledger,cfg)
 accepted,report=screened(run,screen,ledger);write_json(folder/'completed.json',report);update(run,'round_complete',round=number,**report)

def finish(run,source,screen,ledger,cfg):
 accepted,report=screened(run,screen,ledger);rows=sorted(accepted.values(),key=lambda r:digest(['v5_training',r['id']]));slots=read_json(run/'inputs/slots.json')
 check(len(rows)==len({r['id'] for r in rows})==len({r['seed_id'] for r in rows})==1000,'Wrong final count')
 check(Counter(r['source_cluster'] for r in rows)==Counter(s['source_cluster'] for s in slots),'Source quotas changed')
 check(all(not screen.text_reason(r) for r in rows),'Final structural check failed')
 write_rows(run/'selected_1000.jsonl',rows)
 _,_,items,transfers,cards=collect(ledger)
 comparisons=[]
 for r in rows:
  c=cards[r['seed_id']];anchor=next(a for a in c['payload']['references'] if c['aliases'][a['id']]==r['primary_reference_id'])
  note=r['contrast_card'];alias=note['al_reference_id'];option=note['ordinary_option_id']
  ordinary=c['payload']['ordinary_candidates'].get(alias,{}).get(option) if note['used'] else None
  comparisons.append({'id':r['id'],'seed_id':r['seed_id'],'source_cluster':r['source_cluster'],'seed':c['payload']['seed'],'primary_AL_reference':{**anchor,'id':r['primary_reference_id']},'ordinary_comparison':ordinary,'synthetic':r,'blind_review':items[r['id']],'format_selfcheck':r['format_selfcheck'],'contrast_card':note,'contrast_warnings':r['contrast_warnings']})
 write_rows(run/'comparisons_1000.jsonl',comparisons)
 def stats(rs):return {'rows':len(rs),'labels':dict(Counter(r['label'] for r in rs)),'context_words_median':statistics.median(len(r['context'].split()) for r in rs),'action_words_median':statistics.median(len(r['action'].split()) for r in rs),'context_words_mean':statistics.mean(len(r['context'].split()) for r in rs),'action_words_mean':statistics.mean(len(r['action'].split()) for r in rs)}
 usage={}
 for rec in ledger.records():
  k=rec['request']['kind'];z=usage.setdefault(k,{'calls':0,'usd':0.,'input_tokens':0,'cached_input_tokens':0,'output_tokens':0});z['calls']+=1;z['usd']+=rec['cost']
  check(rec['status']=='succeeded','Unresolved API call')
  u=rec['response']['usage'];z['input_tokens']+=u['input_tokens'];z['cached_input_tokens']+=u.get('input_tokens_details',{}).get('cached_tokens',0);z['output_tokens']+=u['output_tokens']
 check(ledger.total()<=cfg['budget']['max_usd'],'Budget exceeded')
 manifest={'created_utc':now(),'sha256':sha256(run/'selected_1000.jsonl'),'rows':1000,'unique_seeds':1000,'labels':dict(Counter(r['label'] for r in rows)),'source_clusters':dict(Counter(r['source_cluster'] for r in rows)),'unique_primary_references':len({r['primary_reference_id'] for r in rows}),'contrast_used':sum(r['contrast_card']['used'] for r in rows),'contrast_warnings':dict(Counter(w for r in rows for w in r['contrast_warnings'])),'usage':usage,'api_usd':ledger.total(),'statistics':{'new':stats(rows),'AL1000':stats(source.rag),'primary_reference_occurrences':stats([c['primary_AL_reference'] for c in comparisons])},'checks':['one_accepted_row_per_seed_and_slot','source_cluster_counts_preserved','primary_reference_from_actual_top5','primary_reference_in_cited_references','no_exact_source_pair_copy_or_heldout_context_overlap','no_student_token_truncation','blind_label_agreement','same_response_descriptive_format_notes_retained_not_verified','local_contrast_recorded_as_auditable_metadata_not_hard_acceptance'],'limitations':cfg['limitations']}
 write_json(run/'dataset_manifest.json',manifest);write_json(run/'quality_checks.json',{'passed':True,**manifest})
 update(run,'complete_pending_content_audit',**report)

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','pilot','run']);p.add_argument('--run',type=Path,default=RUN);a=p.parse_args()
 if a.stage=='prepare':print(json.dumps(prepare(a.run),indent=2));return
 cfg=verify(a.run)
 with process_lock(a.run/'generation_lock'):
  source=core.Sources();screen=Screening(a.run,source);ledger=Ledger(a.run/'calls.sqlite',cfg['campaign'],cfg['budget']);slots=read_json(a.run/'inputs/slots.json')
  try:
   if a.stage=='pilot':
    execute_round(a.run,source,screen,ledger,cfg,[s for s in slots if s['slot_id'] in cfg['pilot_slot_ids']],0)
    update(a.run,'pilot_ready_for_inspection',**read_json(a.run/'screen_report.json'));return
   gate=read_json(a.run/'pilot_gate.json');check(gate['passed'] and gate['campaign']==cfg['campaign'] and gate['pilot_sha256']==sha256(a.run/'rounds/round_00/completed.json'),'Pilot gate invalid')
   for n in range(1,cfg['max_rounds']+1):
    accepted,_=screened(a.run,screen,ledger)
    if len(accepted)==1000:finish(a.run,source,screen,ledger,cfg);return
    execute_round(a.run,source,screen,ledger,cfg,slots,n)
   finish(a.run,source,screen,ledger,cfg)
  except BaseException as exc:
   update(a.run,'stopped_needs_inspection',error_type=type(exc).__name__,error=str(exc),accounted_usd=ledger.total());raise
  finally:ledger.close()
if __name__=='__main__':main()
