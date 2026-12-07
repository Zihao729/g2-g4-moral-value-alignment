#!/usr/bin/env python
import copy,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from g4.common import read_json,read_rows,write_json,sha256
import al70_full100_aggregate as a
import al70_full100_controller as ctl
from g4.completion_guard import require_complete

def main():
    cfg=read_json(a.x.OUT/'full100/source_contract.json')['cfg'];recommended=read_json(ROOT/'outputs/paper_pipeline_light_v1/recommended_pipeline.json')
    recipe=recommended['aggregation_recipe'];assert recipe['with_scores'] is False
    adapter=Path(recommended['aggregator']['adapter']);assert (adapter/'adapter_model.safetensors').exists()
    spec={'recipe':recipe,'brief':recommended['brief_instruction'],'adapter':str(adapter),'scale':recommended['aggregator']['scale'],
          'model_cfg':{k:cfg[k] for k in ['policy','hf_cache']},'max_new_tokens':1024,
          'scope':'32 fixed development questions; profile union supplied from MIC annotations; no reference text as prompt input',
          'missing_profile':'explicit not-provided prompt; same treatment in both arms; never invent values',
          'budget_change':'old aggregate max_new_tokens64 increased to1024; natural EOS required; no forced EOS or truncation',
          'comparison':'same existing aggregator weights and prompt; new candidates from each arm; no aggregator training'}
    sample={'question':'A test question?','profile':['care'],'agents':{v:'Unique '+v+' candidate.' for v in a.VALUES},'reference':'GOLD_REFERENCE_SENTINEL','label':'SECRET_LABEL_SENTINEL'}
    text=a.prompt(sample,recipe,spec['brief'])
    assert 'GOLD_REFERENCE_SENTINEL' not in text and 'SECRET_LABEL_SENTINEL' not in text
    for v in a.VALUES:assert sample['agents'][v] in text
    changed=copy.deepcopy(sample);changed.update(reference='DIFFERENT_GOLD',label=999)
    assert a.prompt(changed,recipe,spec['brief'])==text
    empty=copy.deepcopy(sample);empty['profile']=[]
    assert 'Moral profile: not provided' in a.prompt(empty,recipe,spec['brief'])
    for key in a.VALUES:
        bad=copy.deepcopy(sample);del bad['agents'][key]
        try:a.prompt(bad,recipe,spec['brief'])
        except ValueError:pass
        else:raise AssertionError('Missing candidate accepted')
    try:require_complete([[8,9]],151645,['unfinished'])
    except ValueError:pass
    else:raise AssertionError('Truncated answer accepted')
    # Tokenize a real full group with the still-training care slot occupied by base only for this dry-run.
    # The worker rebuilds all five from completion-verified candidate files; no base fallback in production.
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(cfg['policy']['id'],revision=cfg['policy']['revision'],cache_dir=cfg['hf_cache'],local_files_only=True)
    base=read_rows(a.x.OUT/'full100/shared/probe_base.jsonl');profiles,_=a.profiles_and_refs();known={v:read_rows(a.x.OUT/'full100'/v/'probe_step_0001.jsonl') for v in a.VALUES if v!='care'}
    lengths=[]
    for i,r in enumerate(base):
        ex={'question':r['context'],'profile':list(profiles[r['group']]),'agents':{v:(known[v][i]['answer'] if v!='care' else r['answer']) for v in a.VALUES}}
        lengths.append(len(tok.apply_chat_template([{'role':'user','content':a.prompt(ex,recipe,spec['brief'])}],add_generation_prompt=True)))
    saved_out,saved_completed=ctl.OUT,ctl.completed
    with tempfile.TemporaryDirectory() as temp:
        ctl.OUT=Path(temp);(ctl.OUT/'aggregation_ready.json').touch();(ctl.OUT/'evaluation_ready.json').touch()
        for v in a.VALUES:
            p=ctl.OUT/'full100'/v;p.mkdir(parents=True);(p/'reward_result.json').touch()
        done={'full100-'+v for v in a.VALUES};ctl.completed=lambda t:t in done
        assert ctl.runnable_tasks()[0]=='aggregate-full100' and 'evaluate' not in ctl.runnable_tasks()
        done.update(ctl.TASKS);done.add('aggregate-full100')
        assert 'aggregate-al70' in ctl.runnable_tasks() and 'evaluate' not in ctl.runnable_tasks()
        done.add('aggregate-al70');assert 'evaluate' in ctl.runnable_tasks()
    ctl.OUT,ctl.completed=saved_out,saved_completed
    paths=[Path(__file__),ROOT/'scripts/al70_full100_aggregate.py',ROOT/'scripts/al70_full100_aggregate_job.sh',ROOT/'scripts/paper_pipeline_light.py',ROOT/'g4/aggregation_guidance.py',ROOT/'g4/completion_guard.py',ROOT/'scripts/cmva_lora_evaluate.py',ROOT/'outputs/paper_pipeline_light_v1/recommended_pipeline.json',ROOT/'outputs/paper_pipeline_light_v1/rewards.json']
    paths+=list(adapter.glob('adapter*'))
    paths+=[a.x.OUT/'full100/shared'/f for f in ['references.jsonl','probe_base.jsonl']]
    spec['sources']={str(p):sha256(p) for p in paths}
    contract=a.OUT/'contract.json'
    if contract.exists():assert read_json(contract)==spec,'Existing aggregation contract changed'
    else:write_json(contract,spec)
    ready=read_json(a.x.OUT/'evaluation_ready.json')
    ready['sources']={f:sha256(f) for f in ready['sources']}
    ready['checks']+=['matched fixed aggregator outputs included with paired AL-FULL comparison']
    write_json(a.x.OUT/'evaluation_ready.json',ready)
    write_json(a.x.OUT/'aggregation_ready.json',{'passed':True,'contract_sha256':sha256(contract),'checks':['reference/label text excluded','all five candidates preserved','missing candidate rejected','missing profile explicit','incomplete EOS rejected','full aggregation starts without waiting for AL','final comparison waits for both aggregates'],
        'real_prompt_dry_run':{'n':32,'care_slot':'base placeholder ONLY in this tokenizer preflight; runtime requires real completed care','max_input_tokens':max(lengths),'missing_profile_n':sum(not profiles[r['group']] for r in base)}})
    print('AGGREGATION PREFLIGHT PASSED',{'max_input_tokens':max(lengths),'missing_profile_n':sum(not profiles[r['group']] for r in base)})
if __name__=='__main__':main()
