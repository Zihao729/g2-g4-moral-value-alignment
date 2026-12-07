import math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import al70_full100 as x
from g4.common import read_rows,read_json,write_json,sha256,digest

def main():
    m=x.verify()
    assert x.select_ids(['a','b','c'],[.1,.49,.8],['w'],2)==['w','b']
    assert x.select_ids(['b','a'],[.5,.5],[],1)==['a']
    for bad in [lambda:x.select_ids(['a','a'],[.5,.5],[],1),lambda:x.select_ids(['w'],[.5],['w'],1)]:
        try:bad()
        except ValueError:pass
        else:raise AssertionError('Invalid selection accepted')
    for v in x.VALUES:
        r=read_rows(x.OUT/'data'/v/'train.jsonl');w=x.warm_ids(r,v)
        changed=[dict(row,label=1-row['label']) for row in r]
        assert x.warm_ids(changed,v)==w
        n=len(r);b=m['counts'][v];assert b['al70']==math.ceil(n*.7) and b['warm10_included_in_al70']==len(w)
        assert set(w)<={row['id'] for row in r}
        assert len(w)==len(set(w))
        cfg=read_json(x.OUT/'configs'/(v+'.json'))
        assert cfg['value']==x.old.FOUNDATIONS[v] and cfg['model']['epochs']==3
        assert cfg['pool_size'] is None and cfg['pilot_size']==0
        assert Path(cfg['weight_root']).is_relative_to(Path('/path/to/model_storage/g4_checkpoints'))
        if v!='care':
            source=read_json(x.OUT/'reuse.json')[v]
            if Path(source['reward_result']).exists():
                d=read_json(source['reward_result']);a=read_json(Path(d['checkpoint'])/'artifact.json')
                assert a['selected_count']==n and a['model_spec']==cfg['model'],(v,a['model_spec'],cfg['model'])
    previous=read_json(x.OLD/'preflight.json');assert previous['passed']
    assert previous['tiny_real_ppo_update_and_checkpoint']['optimizer_steps']==64
    result={'passed':True,'runner_sha256':sha256(ROOT/'scripts/al70_full100.py'),'manifest_sha256':sha256(x.OUT/'manifest.json'),
        'checks':['AL exact ceil70 budget including warm10','warmup independent of labels','uncertainty selects nearest to 0.5','stable ties','reject overlap and duplicates','full reuse corpus size and model spec','all weights in project storage'],
        'reused_actual_cpu_ppo_test':previous['tiny_real_ppo_update_and_checkpoint']}
    write_json(x.OUT/'preflight.json',result)
    for arm in x.ARMS:write_json(x.OUT/arm/'preflight.json',result)
    print('PAIRED FIVE-VALUE PREFLIGHT PASSED',m['counts'])
if __name__=='__main__':main()
