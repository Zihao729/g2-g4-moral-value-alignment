"""Balanced-topic pilot from the immutable prepared cohort; no seed recomputation."""
import argparse
import copy
import os
import shutil
import subprocess
import sys
from pathlib import Path
from g4.common import digest,read_json,read_rows,sha256,write_json,write_rows
from .pipeline import DEFAULT,ARMS,verify,generation_request

PILOT=DEFAULT.parent/'pilot_2026-12-02_100'


def prepare():
    if (PILOT/'protocol.json').exists():return verify(PILOT)
    parent=verify(DEFAULT);allcards=read_rows(DEFAULT/'cards.jsonl');cards=[]
    for cluster in range(20):
        pool=sorted((c for c in allcards if c['source_cluster']==cluster),key=lambda c:digest(['pilot_20x5',101,c['seed_id']]))
        if len(pool)<5:raise ValueError('Need five distinct AL seeds in every topic')
        cards.extend(pool[:5])
    assert len(cards)==len({c['seed_id'] for c in cards})==100
    assert not PILOT.exists()
    PILOT.mkdir(parents=True)
    shutil.copytree(DEFAULT/'prompts',PILOT/'prompts');shutil.copytree(DEFAULT/'inputs',PILOT/'inputs')
    write_rows(PILOT/'cards.jsonl',cards);write_rows(PILOT/'unmatched.jsonl',[])
    cfg=copy.deepcopy(parent);cfg.pop('campaign')
    cfg.update(requested_seeds=100,matched_seeds=100,concurrency=4,
       pilot_note='20 source topics x five distinct AL seeds. One candidate per seed/arm. Three concurrent processes x four requests = at most twelve API requests. Equal-topic pilot is diagnostic, not the full AL distribution.',
       parent_protocol_sha256=sha256(DEFAULT/'protocol.json'))
    cfg['source_hashes'].update({str(p):sha256(p) for p in [Path(__file__),DEFAULT/'protocol.json',PILOT/'cards.jsonl',PILOT/'unmatched.jsonl',*list((PILOT/'prompts').glob('*.txt')),*list((PILOT/'inputs').rglob('*.txt')),PILOT/'inputs/forbidden_context_hashes.json']})
    cfg['campaign']=digest(cfg);write_json(PILOT/'protocol.json',cfg)
    for arm in ARMS:
        requests=[generation_request(cards[i:i+4],arm,cfg,PILOT) for i in range(0,len(cards),4)]
        write_rows(PILOT/(arm+'_requests.jsonl'),requests)
        write_json(PILOT/(arm+'_requests.sha256.json'),{'sha256':sha256(PILOT/(arm+'_requests.jsonl'))})
    return verify(PILOT)


def run():
    verify(PILOT)
    env=os.environ.copy();env.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    processes=[]
    for arm in ARMS:
        f=(PILOT/(arm+'.log')).open('a')
        p=subprocess.Popen([sys.executable,'-u','-m','experiments.contrastive_synthesis_v1.pipeline','run','--run',str(PILOT),'--arm',arm,'--max-usd','0.5'],stdout=f,stderr=subprocess.STDOUT,env=env)
        processes.append((arm,p,f))
    results={}
    for arm,p,f in processes:
        results[arm]=p.wait();f.close()
    write_json(PILOT/'process_results.json',results)
    print(results,flush=True)
    if any(results.values()):raise RuntimeError('Pilot arm failed; inspect ledger before retrying')


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run']);a=p.parse_args()
    if a.stage=='prepare':print({'run':str(PILOT),'seeds':prepare()['matched_seeds'],'max_total_usd':1.5})
    else:run()
if __name__=='__main__':main()
