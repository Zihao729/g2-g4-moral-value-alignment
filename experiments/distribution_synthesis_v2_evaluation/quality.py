"""Read-only checks of generated data; no API calls or student fitting."""
import html
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from g4.common import digest, norm, read_json, read_rows, sha256, write_json, write_rows
from experiments.distribution_synthesis_v2 import core
from experiments.distribution_synthesis_v2.runner import collect, Screening, verify


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_records(run):
    db = sqlite3.connect('file:' + str((run/'calls.sqlite').resolve()) + '?mode=ro', uri=True)
    try:
        return [{'request':json.loads(q),'response':json.loads(r) if r else None,'status':s,'cost':c}
                for q,r,s,c in db.execute('SELECT request,response,status,cost FROM calls ORDER BY rowid')]
    finally:
        db.close()


def validate_dataset(arm, rows, units, manifest):
    check(len(rows)==1000, arm+': expected exactly 1000 rows')
    check(len({r['id'] for r in rows})==1000, arm+': duplicate IDs')
    check(all(type(r['label']) is int and r['label'] in (0,1) for r in rows), arm+': invalid labels')
    check({r['label'] for r in rows}=={0,1}, arm+': only one class')
    check(len({(norm(r['context']),norm(r['action'])) for r in rows})==1000, arm+': duplicate training text')
    groups=defaultdict(list)
    for row in rows:
        check(row['arm']==arm, 'Wrong arm in dataset')
        groups[row['unit_id']].append(row)
    target=1000 if arm=='A' else 500
    check(len(groups)==target and len({r['seed_id'] for r in rows})==target, arm+': wrong seed/unit budget')
    check(set(groups)==set(manifest['selected_unit_ids']), arm+': manifest unit mismatch')
    eligible={u['id']:u for u in units}
    for uid,members in groups.items():
        check(uid in eligible, arm+': selected unit failed reconstructed QC')
        expected={r['id']:r for r in eligible[uid]['rows']}
        check({r['id'] for r in members}==set(expected), arm+': partial or modified unit')
        for row in members:
            check(digest(row)==digest(expected[row['id']]), arm+': selected content/provenance changed')
        if arm=='B':
            check(len(members)==2 and {r['label'] for r in members}=={0,1}, 'B: not a whole opposite-label pair')
            check(len({r['action'] for r in members})==1, 'B: actions differ')
    return groups


def summarize(rows, tokenizer):
    ctx=[len(r['context'].split()) for r in rows];act=[len(r['action'].split()) for r in rows]
    ct=[len(tokenizer.encode(r['context'],add_special_tokens=False)) for r in rows]
    at=[len(tokenizer.encode(r['action'],add_special_tokens=False)) for r in rows]
    quant=lambda v:{'median':float(np.median(v)),'p95':float(np.quantile(v,.95)),'max':max(v)}
    return {'rows':len(rows),'labels':dict(Counter(r['label'] for r in rows)),
            'context_words':quant(ctx),'action_words':quant(act),'context_tokens':quant(ct),
            'action_tokens':quant(at),'total_text_tokens':sum(ct)+sum(at),
            'distinct_contexts':len({norm(r['context']) for r in rows}),
            'distinct_actions':len({norm(r['action']) for r in rows})}


def nearest_text(rows):
    from sklearn.feature_extraction.text import TfidfVectorizer
    texts=[norm(r['context'])+' [ACTION] '+norm(r['action']) for r in rows]
    x=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),dtype=np.float32).fit_transform(texts)
    sim=(x @ x.T).toarray(); np.fill_diagonal(sim,-1)
    # The two members of B are deliberately close; measure redundancy ACROSS seeds.
    for i,row in enumerate(rows):
        for j in range(i+1,len(rows)):
            if row.get('unit_id') is not None and row.get('unit_id')==rows[j].get('unit_id'):
                sim[i,j]=sim[j,i]=-1
    pairs=[];seen=set();best=sim.max(axis=1)
    for i in np.argsort(-best):
        j=int(sim[i].argmax());key=tuple(sorted((int(i),j)))
        if key in seen:continue
        seen.add(key)
        pairs.append({'similarity':float(sim[i,j]),'left_id':rows[i]['id'],'right_id':rows[j]['id'],
                      'left':{k:rows[i][k] for k in ('context','action','label')},
                      'right':{k:rows[j][k] for k in ('context','action','label')}})
        if len(pairs)==10:break
    return {'method':'character 3-5gram TF-IDF cosine, within-pair members excluded; diagnostic only, no score threshold selection',
            'nearest_similarity_median':float(np.median(best)), 'nearest_similarity_p95':float(np.quantile(best,.95)),
            'top10':pairs}


def spotcheck_units(units):
    samples=[]
    for c in range(20):
        choices=sorted((u for u in units if u['source_cluster']==c),key=lambda u:digest(['final_audit',u['id']]))
        chosen=[]
        if choices and choices[0]['arm']=='A':
            for label in (0,1):
                row=next((u for u in choices if u['rows'][0]['label']==label),None)
                if row:chosen.append(row)
        for u in choices:
            if len(chosen)==2:break
            if u not in chosen:chosen.append(u)
        samples.extend(chosen)
    return samples


def audit(run):
    cfg=verify(run)
    check(not (run/'evaluation/training_protocol.json').exists(),'Training is frozen; do not rewrite its audit')
    check(read_json(run/'status.json')['state']=='complete','Generation/review is not complete')
    dest=run/'evaluation';dest.mkdir(exist_ok=True)
    source=core.Sources();screen=Screening(run,source)
    records=load_records(run)
    check(all(r['status']=='succeeded' for r in records),'Unresolved API calls remain')
    units,generated_rejects,items,pairs=collect(SimpleNamespace(records=lambda:records))
    good,rejected=screen.screen(units,items,pairs)
    exclusions=read_json(dest/'exclusions.json')
    blocked={x['unit_id'] for x in exclusions['units']}
    check(blocked <= {u['id'] for u in units}, 'Unknown excluded source unit')
    datasets={};stats={};samples=[];hashes={};near={};generation_hashes={};dataset_paths={}
    removed_from_original={}

    for arm in ('A','B'):
        path=run/arm/'selected_1000.jsonl';manifest=read_json(run/arm/'dataset_manifest.json')
        generation_hashes[arm]=sha256(path);check(generation_hashes[arm]==manifest['sha256'],'Dataset fingerprint mismatch')
        original=read_rows(path);validate_dataset(arm,original,good[arm],manifest)
        target=1000 if arm=='A' else 500
        pool=[u for u in good[arm] if u['id'] not in blocked]
        check(len(pool)>=target, arm+': insufficient eligible units after content exclusions: '+str(len(pool)))
        chosen=core.select_units(pool,target,cfg['source_counts'])
        rows=[r for u in chosen for r in u['rows']]
        rows.sort(key=lambda r:digest(['training_order',r['id']]))
        view=dest/arm/'training_1000.jsonl';view.parent.mkdir(exist_ok=True)
        write_rows(view,rows);hashes[arm]=sha256(view);dataset_paths[arm]=str(view.resolve())
        view_manifest={'selected_unit_ids':[u['id'] for u in chosen]}
        groups=validate_dataset(arm,rows,good[arm],view_manifest);datasets[arm]=rows
        removed_from_original[arm]=sorted({r['unit_id'] for r in original} & blocked)
        write_json(dest/arm/'training_dataset_manifest.json',{
            'sha256':hashes[arm],'generation_sha256':generation_hashes[arm],
            'exclusions_sha256':sha256(dest/'exclusions.json'),**view_manifest,
            'selection':'Same source-cluster/hash policy after excluding identified problematic whole units; no label edits or prediction ranking.'})
        stats[arm]=summarize(rows,screen.tokenizer)
        stats[arm].update(unique_seeds=len(groups),source_clusters=dict(Counter(r['source_cluster'] for r in rows)),
             generated_candidates=sum(len(u['rows']) for u in units if u['arm']==arm),
             accepted_before_final_selection=len(good[arm])*(1 if arm=='A' else 2))
        counts=Counter(r['source_cluster'] for r in rows)
        stats[arm]['source_cluster_total_variation_distance']=.5*sum(abs(counts[c]/1000-cfg['source_counts'][c]/20000) for c in range(20))
        chosen=[u for u in good[arm] if u['id'] in groups]
        stats[arm]['conditions_per_unit']=dict(Counter(u['generation_metadata'].get('condition_id','single') for u in chosen))
        for u in spotcheck_units(chosen):
            refs=[]
            ids={ref for r in u['rows'] for ref in r['relevant_reference_ids']}
            for r in source.rag:
                if r['id'] in ids:refs.append({k:r[k] for k in ('id','context','action','label')})
            samples.append({'arm':arm,'unit_id':u['id'],'source_cluster':u['source_cluster'],
                'rows':[{k:r[k] for k in ('id','context','action','label')} for r in u['rows']],
                'generation_metadata':u['generation_metadata'],'references':refs,
                'pair_review':pairs.get(u['id'])})
        near[arm]=nearest_text(rows)
    base=read_rows(core.BASE/'batch_2026-11-12_ceil125pct/quick_1000/selected_1000.jsonl')
    references={'active_learning_1000':summarize(source.rag,screen.tokenizer),
                'previous_synthetic_1000':summarize(base,screen.tokenizer)}
    cross={(norm(r['context']),norm(r['action'])) for r in datasets['A']} & {(norm(r['context']),norm(r['action'])) for r in datasets['B']}
    report={'checked_utc':datetime.now(timezone.utc).isoformat(),'campaign':cfg['campaign'],'dataset_sha256':hashes,
       'dataset_paths':dataset_paths,'generation_dataset_sha256':generation_hashes,
       'excluded_units':exclusions['units'],'excluded_units_in_original_final':removed_from_original,
       'programmatic_checks_passed':True,'checks':['1000 distinct rows each; 1000 versus 500 distinct seeds',
       'All selected units reconstructed from paid generation plus frozen blind and pair reviews',
       'No exact original copies, heldout-context overlap, duplicate full examples or token truncation',
       'B contains 500 whole pairs, exactly 500 labels each, identical action and exact context-template reconstruction'],
       'stats':stats,'references':references,'cross_arm_exact_overlap':len(cross),
       'rejections':dict(Counter(r['reason'] for r in generated_rejects+rejected)),
       'sample_units':len(samples),'sample_rows':sum(len(s['rows']) for s in samples),
       'actual_api_usd':sum(r['cost'] for r in records),'prior_pilot_usd':cfg['prior_pilot_spend_usd'],
       'semantic_spotcheck_pending':True,
       'limitations':['Same-model Luna label checks are not independent gold labels.',
       'Source cluster balance does not establish generated semantic-distribution equality.',
       'Longer explicit synthetic contexts and class-prior differences can affect training.',
       'Nearest-text comparisons are diagnostics, not an arbitrary quality filter.']}
    write_json(dest/'quality_report.json',report);write_rows(dest/'audit_examples.jsonl',samples)
    write_json(dest/'near_duplicate_diagnostics.json',near)
    render(run,report)
    return report


def render(run,report):
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><title>G4 两组样本质量检查</title><style>body{font:17px/1.7 system-ui;max-width:1100px;margin:30px auto;padding:20px}td,th{border:1px solid #cbd3dc;padding:10px}table{border-collapse:collapse;width:100%}pre{white-space:pre-wrap;background:#f1f4f8;padding:15px}</style><h1>两组1000条合成数据：训练前质量检查</h1><p>自动复核已完成；语义抽查结论见下方记录。<a href="training_progress.html">训练进度</a> · <a href="audit_examples.jsonl">跨20簇抽查样本</a> · <a href="near_duplicate_diagnostics.json">近重复诊断</a></p><table><tr><th>数据</th><th>条数</th><th>负/非负</th><th>情境词数中位数</th><th>不同动作</th><th>文本token总量</th></tr>'
    for key,s in {**report['stats'],**report['references']}.items():
        labels=s['labels'];page+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [key,s['rows'],str(labels.get(0,labels.get('0',0)))+'/'+str(labels.get(1,labels.get('1',0))),s['context_words']['median'],s['distinct_actions'],s['total_text_tokens']])+'</tr>'
    page+='</table><p>配对组的相同行动是有意设计；近重复检查已排除同一对内部的比较。样本数相同不等于文本token总量或计算量完全相同。质量检查通过只表示适合进入探索性训练，不代表已证明训练效果提高。</p><pre>'+html.escape(json.dumps(report,ensure_ascii=False,indent=2))+'</pre></html>'
    (run/'evaluation/quality_report.html').write_text(page)
