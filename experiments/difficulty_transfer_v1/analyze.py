"""Paired, training-side diagnostics. No fitting, generation or test evaluation."""
import csv
import json
import re
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata, spearmanr
from g4.common import ROOT, read_json, read_rows, sha256, write_json, write_rows
from .prepare import OUT, V5, V6, DIAG, CLUSTER


def keyed(path):
    return {r['id']: r for r in read_rows(path)}


def summary(rows):
    a = np.array([r['seed_h'] for r in rows])
    b = np.array([r['child_h'] for r in rows])
    return {'n': len(rows), 'seed_mean_h': float(a.mean()), 'child_mean_h': float(b.mean()),
            'mean_delta_h': float((b-a).mean()), 'median_delta_h': float(np.median(b-a)),
            'n_harder': int((b > a).sum()), 'n_easier': int((b < a).sum()),
            'n_tied': int((b == a).sum()),
            'spearman': float(spearmanr(a,b).statistic),
            'seed_correct': sum(r['seed_correct'] for r in rows),
            'child_label_agreement': sum(r['child_label_agrees'] for r in rows)/len(rows)}


def csv_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v
                     for k,v in r.items()} for r in rows])


def bootstrap(rows, rng, n=2000):
    # Keep every row from the same original situation together. Assign a group
    # spanning multiple topics to its smallest cluster for stratified sampling.
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r['group']].append(i)
    strata = defaultdict(list)
    for ix in groups.values():
        strata[min(rows[i]['cluster'] for i in ix)].append(ix)
    a=np.array([r['seed_h'] for r in rows]); b=np.array([r['child_h'] for r in rows])
    vals=[]
    for _ in range(n):
        ix=np.array([i for gs in strata.values() for j in rng.integers(len(gs),size=len(gs)) for i in gs[j]])
        vals.append([float((b[ix]-a[ix]).mean()),float(spearmanr(a[ix],b[ix]).statistic)])
    lo,hi=np.quantile(vals,[.025,.975],axis=0)
    return {'mean_delta_h_ci95':[float(lo[0]),float(hi[0])],
            'spearman_ci95':[float(lo[1]),float(hi[1])], 'replicates':n,
            'groups':len(groups), 'unit':'original situation, stratified by topic'}


def main():
    plan=read_json(OUT/'plan.json')
    inf=read_json(OUT/'matched_inference/inference.json')
    assert inf['state']=='complete' and inf['plan_sha256']==sha256(OUT/'plan.json')
    for p,h in plan['source_hashes'].items():
        assert sha256(p)==h,p
    pools=keyed(ROOT/'data/main/train.jsonl'); syn=keyed(V5/'selected_1000.jsonl')
    rag=keyed(CLUSTER/'rag.jsonl'); candidates=keyed(V6/'generation/candidates.jsonl')
    scores={k:keyed(OUT/f'matched_inference/{k}_scores.jsonl') for k in ['seed','synthetic','rewrite','AL']}
    # Only retrospective correctness audit: these labels do not select/generate
    # data, define the entropy tails, or train any model.
    labels_path=ROOT/'data/main/private/train_labels.json'
    labels=read_json(labels_path)
    pairs=[]
    for r in read_rows(OUT/'pairs_input.jsonl'):
        s=pools[r['seed_id']]; c=syn[r['synthetic_id']]
        sp=scores['seed'][s['id']]; cp=scores['synthetic'][c['id']]
        ref=rag[r['primary_reference_id']]
        pairs.append({**r,'seed_p':sp['p'],'seed_h':sp['entropy_bits'],
                      'child_p':cp['p'],'child_h':cp['entropy_bits'],
                      'delta_h':cp['entropy_bits']-sp['entropy_bits'],
                      'seed_label':labels[s['id']], 'child_label':c['label'],
                      'seed_correct':int(sp['p']>=.5)==labels[s['id']],
                      'child_label_agrees':int(cp['p']>=.5)==c['label'],
                      'primary_ref_h':scores['AL'][ref['id']]['entropy_bits'],
                      'top5_mean_h':float(np.mean([scores['AL'][i]['entropy_bits'] for i in r['reference_ids']])),
                      'seed_context':s['context'],'seed_action':s['action'],
                      'child_context':c['context'],'child_action':c['action'],
                      'primary_ref_context':ref['context'],'primary_ref_action':ref['action'],
                      'primary_ref_label':ref['label'], 'tail':'excluded_seen_group'})
    eligible=sorted([r for r in pairs if not r['seed_seen_group']],key=lambda r:(r['seed_h'],r['seed_id']))
    k=len(eligible)//4
    easy,hard=eligible[:k],eligible[-k:]
    for r in eligible:r['tail']='middle'
    for r in easy:r['tail']='easy_quarter'
    for r in hard:r['tail']='hard_quarter'
    rng=np.random.default_rng(plan['random_seed'])
    results={'all_pairs':summary(pairs),'eligible_pairs':summary(eligible),
             'eligible_ci':bootstrap(eligible,rng), 'hard_quarter':summary(hard),
             'easy_quarter':summary(easy), 'hard_ci':bootstrap(hard,rng), 'easy_ci':bootstrap(easy,rng),
             'easy_confident_correct':summary([r for r in easy if r['seed_correct']]),
             'easy_confident_wrong':summary([r for r in easy if not r['seed_correct']]),
             'quartile_size':k, 'easy_max_seed_h':easy[-1]['seed_h'], 'hard_min_seed_h':hard[0]['seed_h'],
             'label_audit':{'purpose':'retrospective audit only; no training or selection use', 'file_sha256':sha256(labels_path)}}
    a=np.array([r['seed_h'] for r in eligible]); b=np.array([r['child_h'] for r in eligible])
    c=np.array([r['cluster'] for r in eligible]); topic_ix=[np.flatnonzero(c==v) for v in sorted(set(c))]
    ar=rankdata(a); br=rankdata(b)
    perms=[]
    for _ in range(2000):
        ix=np.arange(len(a))
        for ids in topic_ix:ix[ids]=rng.permutation(ids)
        bp=b[ix]
        perms.append([float(np.corrcoef(ar,br[ix])[0,1]),float((bp[:k]-a[:k]).mean()),
                      float((bp[-k:]-a[-k:]).mean()),float((bp[:k]>a[:k]).mean()),
                      float((bp[-k:]<a[-k:]).mean())])
    perms=np.array(perms)
    names=['spearman','easy_mean_delta','hard_mean_delta','easy_fraction_harder','hard_fraction_easier']
    results['within_cluster_shuffle']={name:{'mean':float(perms[:,i].mean()),
        'range95':[float(v) for v in np.quantile(perms[:,i],[.025,.975])]} for i,name in enumerate(names)}
    results['within_cluster_shuffle']['spearman_positive_tail_p']=(1+int((perms[:,0]>=results['eligible_pairs']['spearman']).sum()))/2001
    results['reference_comparison']={
        'primary_reference_mean_h':float(np.mean([r['primary_ref_h'] for r in eligible])),
        'top5_reference_mean_h':float(np.mean([r['top5_mean_h'] for r in eligible])),
        'child_below_primary_n':sum(r['child_h']<r['primary_ref_h'] for r in eligible),
        'primary_ref_child_spearman':float(spearmanr([r['primary_ref_h'] for r in eligible],b).statistic),
        'unique_primary_refs':len(set(r['primary_reference_id'] for r in eligible))}
    results['difficulty_transfer_counts']={
        'hard_seed_child_below_easy_cut':sum(r['child_h']<=easy[-1]['seed_h'] for r in hard),
        'easy_seed_child_above_hard_cut':sum(r['child_h']>=hard[0]['seed_h'] for r in easy)}
    oldcache=keyed(DIAG/'initial_real1k_on_v5_synthetic1000.jsonl')
    results['cache_sensitivity']={'max_abs_child_h_delta':max(abs(r['child_h']-oldcache[r['synthetic_id']]['entropy_bits']) for r in pairs),
        'spearman_using_historical_children':float(spearmanr(a,[oldcache[r['synthetic_id']]['entropy_bits'] for r in eligible]).statistic)}
    rw=[]
    v5old=keyed(DIAG/'v5_student_on_v5_synthetic1000.jsonl')
    v5new=keyed(DIAG/'v5_student_on_rewrite_candidates200.jsonl')
    for r in read_rows(V6/'scoring/paired_scores.jsonl'):
        old=syn[r['parent_id']]; new=candidates[r['candidate_id']]
        op=scores['synthetic'][old['id']]; np_=scores['rewrite'][new['id']]
        rw.append({'parent_id':old['id'],'candidate_id':new['id'],'accepted':r['accepted'],
            'old_label':old['label'],'new_label':new['label'],'label_flip':old['label']!=new['label'],
            'old_h':op['entropy_bits'],'new_h':np_['entropy_bits'],'delta_h':np_['entropy_bits']-op['entropy_bits'],
            'old_p':op['p'],'new_p':np_['p'],
            'old_label_agrees':int(op['p']>=.5)==old['label'],'new_label_agrees':int(np_['p']>=.5)==new['label'],
            'v5_old_h':v5old[old['id']]['entropy_bits'],'v5_new_h':v5new[new['id']]['entropy_bits'],
            'old_context':old['context'],'old_action':old['action'],'new_context':new['context'],'new_action':new['action']})
    def rwsummary(rows):
        return {'n':len(rows),'old_mean_h':float(np.mean([r['old_h'] for r in rows])),
            'new_mean_h':float(np.mean([r['new_h'] for r in rows])),
            'mean_delta_h':float(np.mean([r['delta_h'] for r in rows])),
            'n_harder':sum(r['delta_h']>0 for r in rows),
            'old_label_agreement':float(np.mean([r['old_label_agrees'] for r in rows])),
            'new_label_agreement':float(np.mean([r['new_label_agrees'] for r in rows])),
            'v5_old_mean_h':float(np.mean([r['v5_old_h'] for r in rows])),
            'v5_new_mean_h':float(np.mean([r['v5_new_h'] for r in rows])),
            'label_flips':sum(r['label_flip'] for r in rows),
            'old_context_words':float(np.mean([len(r['old_context'].split()) for r in rows])),
            'new_context_words':float(np.mean([len(r['new_context'].split()) for r in rows]))}
    accepted=[r for r in rw if r['accepted']]
    results['rewrite']={name:rwsummary(rows) for name,rows in {
        'all200':rw,'accepted161':accepted,'rejected39':[r for r in rw if not r['accepted']],
        'accepted_label_flip':[r for r in accepted if r['label_flip']],
        'accepted_same_label':[r for r in accepted if not r['label_flip']]}.items()}
    local=read_json(DIAG/'local_diagnostics.json')
    results['existing_dev_results']={k:local['dev_metrics'][k] for k in ['v5','v6']}
    results['existing_dev_comparison']=local['paired_comparisons']['v6_minus_v5']
    results['inference']=inf
    results['new_fits']=0;results['api_calls']=0;results['new_test_evaluation']=False
    examples=[]
    for name,rows in [('hard_to_easy',[r for r in hard if r['delta_h']<0]),
                      ('easy_to_hard',[r for r in easy if r['delta_h']>0])]:
        rows=sorted(rows,key=lambda r:(r['delta_h'],r['seed_id']))
        for position in [.25,.5,.75]:
            examples.append({'kind':name,'delta_rank_fraction':position,**rows[round((len(rows)-1)*position)]})
    for flip in [False,True]:
        rows=sorted([r for r in accepted if r['label_flip']==flip],key=lambda r:(r['delta_h'],r['candidate_id']))
        examples.append({'kind':'rewrite_label_flip' if flip else 'rewrite_same_label',**rows[len(rows)//2]})
    write_rows(OUT/'paired_difficulty.jsonl',pairs); csv_rows(OUT/'paired_difficulty.csv',pairs)
    write_rows(OUT/'rewrite_difficulty.jsonl',rw); csv_rows(OUT/'rewrite_difficulty.csv',rw)
    write_rows(OUT/'illustrative_examples.jsonl',examples)
    write_json(OUT/'results.json',results)
    # Standalone scientific figures, not a new application.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(14.4,4.2),layout='constrained')
    axes[0].scatter(a,b,s=11,alpha=.3,color='#376a9f',edgecolors='none')
    axes[0].plot([0,1],[0,1],color='gray',lw=1,ls='--')
    axes[0].set(xlabel='Original seed uncertainty (bits)',ylabel='Synthetic child uncertainty (bits)',
        title=f"947 unseen-situation pairs\nSpearman = {results['eligible_pairs']['spearman']:.3f}",xlim=(0,1),ylim=(0,1))
    bins=np.array_split(np.arange(len(a)),10)
    axes[1].plot(range(1,11),[a[ix].mean() for ix in bins],'-o',label='Original seed')
    axes[1].plot(range(1,11),[b[ix].mean() for ix in bins],'-o',label='Synthetic child')
    axes[1].set(xlabel='Seed uncertainty decile (easy to hard)',ylabel='Mean uncertainty (bits)',title='Difficulty transfer across the full range',ylim=(0,1));axes[1].legend()
    labels_=['Accepted, same label','Accepted, changed label']
    vals=[results['rewrite'][k] for k in ['accepted_same_label','accepted_label_flip']]
    xx=np.arange(2)
    axes[2].bar(xx-.18,[v['old_mean_h'] for v in vals],.36,label='Before rewrite',color='#376a9f')
    axes[2].bar(xx+.18,[v['new_mean_h'] for v in vals],.36,label='After rewrite',color='#dc8b35')
    axes[2].set(xticks=xx,xticklabels=labels_,ylabel='Frozen-model uncertainty (bits)',title='Failed v6: harder does not imply useful',ylim=(0,1));axes[2].legend()
    fig.savefig(OUT/'difficulty_transfer.png',dpi=180)
    fig.savefig(OUT/'difficulty_transfer.pdf')
    plt.close(fig)
    print(json.dumps({k:results[k] for k in ['eligible_pairs','hard_quarter','easy_quarter','easy_confident_correct','rewrite','within_cluster_shuffle','reference_comparison']},indent=2))


if __name__=='__main__':main()
