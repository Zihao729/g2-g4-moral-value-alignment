"""One authorized API rewrite per confident-correct parent; no extra LLM reviews."""
import argparse, asyncio, copy, json, html
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from datetime import datetime, timezone
from g4.common import ROOT, read_json, read_rows, write_json, write_rows, sha256, digest, norm, process_lock
from experiments.distribution_synthesis_v2 import core
from experiments.distribution_synthesis_v2.api import Ledger, run_requests
from experiments.distribution_synthesis_v2.runner import Screening
from experiments.distribution_synthesis_v5.generation import generation_request, FORMAT_FIELDS
from .rank_existing import SOURCE, OUT
RUN = OUT.parent
GEN = RUN / 'generation'
HERE = Path(__file__).resolve().parent


def update(state, **fields):
    path = GEN / 'status.json'
    previous = read_json(path) if path.exists() else {}
    previous.update(state=state, updated_utc=datetime.now(timezone.utc).isoformat(), **fields)
    write_json(path, previous)
    print(json.dumps(previous, ensure_ascii=False), flush=True)


def verify():
    m = read_json(GEN / 'manifest.json')
    for path, expected in m['hashes'].items():
        if sha256(path) != expected:
            raise ValueError('Frozen input changed: ' + path)
    return read_json(GEN / 'inputs/config.json')


def prepare():
    if (GEN / 'manifest.json').exists():
        return verify()
    parents = read_rows(RUN / 'selection/rewrite_200.jsonl')
    retained = read_rows(RUN / 'selection/retain_800.jsonl')
    original = read_rows(SOURCE / 'selected_1000.jsonl')
    ranking = {r['id']: r for r in read_rows(OUT / 'v5_synthetic1k_ranked.jsonl')}
    assert len(parents) == 200 and len(retained) == 800
    assert all(ranking[r['id']]['agrees_with_synthetic_label'] for r in parents)
    assert {r['id'] for r in parents}.isdisjoint({r['id'] for r in retained})
    assert {r['id'] for r in parents + retained} == {r['id'] for r in original}
    frozen_cards = {}
    cardfiles = sorted((SOURCE / 'rounds').glob('round_*/cards.json'))
    for path in cardfiles:
        for c in read_json(path):
            frozen_cards[c['seed_id']] = c
    cards = []
    for parent in parents:
        old = frozen_cards[parent['seed_id']]
        assert old['slot_id'] == parent['slot_id']
        c = copy.deepcopy(old)
        c['parent_id'] = parent['id']
        c['payload']['seed'] = {k: parent[k] for k in ('context', 'action')}
        assert len(c['payload']['references']) == 5
        assert parent['primary_reference_id'] in c['aliases'].values()
        cards.append(c)
    (GEN / 'inputs/prompts').mkdir(parents=True, exist_ok=True)
    prompt = HERE / 'prompts/rewrite_existing_draft.txt'
    base = (SOURCE / 'inputs/prompts/generate_single.txt').read_text()
    addition = '\n'.join(read_json(HERE / 'prompts/rewrite_existing_draft.provenance.json')['added_sentences'])
    assert prompt.read_text().replace(addition + '\n\n', '', 1) == base
    (GEN / 'inputs/prompts/generate_single.txt').write_text(prompt.read_text())
    write_json(GEN / 'inputs/cards.json', cards)
    write_json(GEN / 'inputs/forbidden_context_hashes.json', read_json(SOURCE / 'inputs/forbidden_context_hashes.json'))
    cfg = {'model': core.MODEL, 'batch_seeds': 4, 'concurrency': 12,
           'budget': {'max_usd': 1.0, 'max_requests': 50, 'max_seeds': {'A': 200}},
           'target_parents': 200, 'rounds': 1, 'extra_label_review_calls': 0,
           'policy': 'One rewrite attempt per selected parent; retain all 800 other originals unchanged; skip or reject means retain original.',
           'pricing': {'input_per_million': .1, 'cached_input_per_million': .01, 'output_per_million': .5,
                       'source': 'https://developers.openai.com/api/docs/models/gpt-6-luna'},
           'estimated_usd': .052, 'estimate_basis': 'v5 generation cost 0.29287076 /1122 parents *200; no extra reviewer calls',
           'student_checkpoint': read_json(SOURCE / 'training/ALformat1000/result.json')['model_path']}
    cfg['campaign'] = digest([cfg, cards, sha256(prompt)])
    write_json(GEN / 'inputs/config.json', cfg)
    reqs = [generation_request(cards[i:i+4], cfg, GEN) for i in range(0, 200, 4)]
    write_rows(GEN / 'requests.jsonl', reqs)
    files = [Path(__file__), Path(core.__file__), ROOT / 'experiments/distribution_synthesis_v2/api.py',
             ROOT / 'experiments/distribution_synthesis_v2/runner.py',
             ROOT / 'experiments/distribution_synthesis_v5/generation.py', ROOT / 'g4/common.py',
             RUN / 'selection/rewrite_200.jsonl', RUN / 'selection/retain_800.jsonl', SOURCE / 'selected_1000.jsonl',
             OUT / 'v5_synthetic1k_ranked.jsonl', prompt, GEN / 'requests.jsonl'] + cardfiles
    files += [p for p in (GEN / 'inputs').rglob('*') if p.is_file()]
    write_json(GEN / 'manifest.json', {'hashes': {str(p): sha256(p) for p in files}})
    update('prepared', parents=200, requests=len(reqs), estimated_usd=cfg['estimated_usd'], budget_cap_usd=1.)
    return cfg


def collect(ledger):
    source = SimpleNamespace(rows=read_rows(core.CLUSTER / 'train.jsonl'))
    screen = Screening(GEN, source)
    originals = read_rows(SOURCE / 'selected_1000.jsonl')
    original_pairs = {(norm(r['context']), norm(r['action'])) for r in originals}
    parent_map = {r['id']: r for r in read_rows(RUN / 'selection/rewrite_200.jsonl')}
    candidates, rejected, all_rows, comparisons = [], [], [], []
    seen = set()
    records = ledger.records()
    assert len(records) == 50 and all(r['status'] == 'succeeded' for r in records)
    for rec in records:
        req = rec['request']
        assert req['kind'] == 'generation'
        units, bad = core.generation_units(req, rec['response'])
        cards = {c['seed_id']: c for c in req['mapping'].values()}
        for b in bad:
            rejected.append({**b, 'parent_id': cards[b['seed_id']]['parent_id']})
        for unit in units:
            r = unit['rows'][0]; c = cards[r['seed_id']]
            parent = parent_map[c['parent_id']]
            anchor = c['aliases'][r['primary_reference_id']]
            r.update(parent_id=parent['id'], slot_id=parent['slot_id'], label=r['proposed_label'],
                     primary_reference_id=anchor, quality_status='same_response_selfcheck_only_not_independent_gold')
            reason = screen.text_reason(r)
            pair = norm(r['context']), norm(r['action'])
            if pair in original_pairs: reason = 'unchanged_or_copy_of_existing_synthetic'
            if pair in seen: reason = 'duplicate_new_candidate'
            if anchor not in r['relevant_reference_ids']: reason = 'primary_reference_not_cited'
            if not all(r['format_selfcheck'][k].strip() for k in FORMAT_FIELDS): reason = 'missing_selfcheck'
            all_rows.append(r)
            comparisons.append({'parent': parent, 'candidate': r, 'references': c['payload']['references'],
                                'aliases': c['aliases'], 'structural_rejection': reason})
            if reason:
                rejected.append({'id': r['id'], 'parent_id': parent['id'], 'reason': reason})
            else:
                seen.add(pair); candidates.append(r)
    assert len({r['parent_id'] for r in all_rows}) == len(all_rows)
    assert {r['parent_id'] for r in all_rows}.issubset(parent_map)
    write_rows(GEN / 'all_candidates.jsonl', all_rows)
    write_rows(GEN / 'candidates.jsonl', candidates)
    write_rows(GEN / 'rejected.jsonl', rejected)
    write_rows(GEN / 'comparisons.jsonl', comparisons)
    usage = {'input_tokens': 0, 'cached_input_tokens': 0, 'output_tokens': 0}
    for rec in records:
        u = rec['response']['usage']
        usage['input_tokens'] += u['input_tokens']; usage['output_tokens'] += u['output_tokens']
        usage['cached_input_tokens'] += u.get('input_tokens_details', {}).get('cached_tokens', 0)
    report = {'attempted_parents': 200, 'generated_candidates': len(all_rows), 'structurally_valid': len(candidates),
              'labels': dict(Counter(r['label'] for r in candidates)), 'api_calls': len(records),
              'api_usd': ledger.total(), 'usage': usage, 'rejections': dict(Counter(r['reason'] for r in rejected)),
              'extra_label_review_calls': 0, 'training_started': False,
              'limitations': ['Generation self-check is not independent label verification.', 'Candidate difficulty and downstream benefit are not yet measured.']}
    write_json(GEN / 'report.json', report)
    parts = ['<!doctype html><meta charset="utf-8"><title>第二轮逐条改写对照</title><style>body{font:15px/1.6 system-ui;margin:25px}td,th{border:1px solid #ccd;padding:8px;vertical-align:top}table{border-collapse:collapse;width:100%}</style><h1>200 条改写：生成结果与原文对照</h1>',
             '<p>仅改写高确定性且预测与标签一致的样本；其余 800 条原样保留。以下为候选，最终是否替换还需检查内容和学生评分。</p>',
             '<pre>' + html.escape(json.dumps(report, ensure_ascii=False, indent=2)) + '</pre>',
             '<table><tr><th>序号</th><th>原文</th><th>新文</th><th>标签</th><th>标签依据</th><th>结构问题</th></tr>']
    for i, c in enumerate(comparisons, 1):
        a, b = c['parent'], c['candidate']
        vals = [str(i), a['context']+' / '+a['action'], b['context']+' / '+b['action'],
                str(a['label'])+' → '+str(b['label']), b['label_basis'], c['structural_rejection'] or '无']
        parts.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in vals)+'</tr>')
    parts.append('</table>'); (GEN / 'report.html').write_text(''.join(parts))
    update('generated_pending_content_inspection', **report)


def run():
    cfg = verify()
    with process_lock(GEN / 'generation_lock'):
        ledger = Ledger(GEN / 'calls.sqlite', cfg['campaign'], cfg['budget'])
        try:
            def notify(event):
                update('generating', completed_calls=sum(r['status']=='succeeded' for r in ledger.records()),
                       api_usd=ledger.total(), in_flight=event['in_flight'])
            asyncio.run(run_requests(read_rows(GEN / 'requests.jsonl'), ledger, notify, cfg['concurrency']))
            collect(ledger)
        finally:
            ledger.close()


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare','run']); a=p.parse_args()
    if a.stage=='prepare': prepare()
    else: run()
