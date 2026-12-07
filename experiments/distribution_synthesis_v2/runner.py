"""Prepare, pilot, inspect, and directly run two CPU/API generation experiments.

No Slurm commands, CUDA calls, model fitting, or automatic training exist here.
"""
import argparse
import asyncio
import html
import json
import math
import os
import shutil
import socket
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from g4.common import digest, norm, process_lock, read_json, read_rows, sha256, write_json, write_rows
from . import core
from .api import Ledger, BudgetLimit, reservation, run_requests

DEFAULT_RUN = core.ROOT / 'outputs/distribution_synthesis_v2/run_2026-11-13_r2'


def now():
    return datetime.now(timezone.utc).isoformat()


def fingerprint_files():
    files = list(core.HERE.glob('*.py')) + list((core.HERE / 'prompts').glob('*.txt'))
    files += [core.ROOT / 'g4/common.py', core.ROOT / 'experiments/distribution_synthesis_v1/core.py',
              core.PROFILE, core.ANNOTATIONS]
    files += [core.CLUSTER / n for n in ('manifest.json', 'train.jsonl', 'rag.jsonl', 'embeddings.npz', 'settings.json')]
    return {str(p): sha256(p) for p in files}


def prepare(run):
    if (run / 'manifest.json').exists():
        return verify(run)
    if run.exists():
        raise ValueError('Preparation directory already exists without a manifest')
    from experiments.distribution_synthesis_v1.core import verify as verify_source
    verify_source(core.CLUSTER)
    source = core.Sources()
    counts = source.counts
    initial = {'A': [(n + 19) // 20 for n in counts], 'B': [(n + 39) // 40 for n in counts]}
    cfg = {'created_utc': now(), 'model': core.MODEL, 'seed': 101, 'clusters': 20,
           'source_counts': counts, 'initial_seed_quotas': initial,
           'target_units': {'A': 1000, 'B': 500}, 'rows_per_unit': {'A': 1, 'B': 2},
           'generation_batch_seeds': {'A': 4, 'B': 2}, 'item_review_batch_rows': 20,
           'pair_review_batch_units': 10, 'concurrency': 8,
           'generation_reasoning': 'medium (model default, matching historical generation)',
           'review_reasoning': 'low (matching historical blind review)',
           'source_selection': 'Shared per-cluster hash order; one representative per situation; B initial nested in A before QC.',
           'single_variation': 'Independent seed hash assigns natural with probability 2/5 and condition with probability 3/5; no hard final variation quota.',
           'budget': {'max_usd': 9.9, 'max_requests': 2000,
                      'max_seeds': {a: 2 * sum(initial[a]) for a in ('A', 'B')}},
           'prior_pilot_spend_usd': 0.021921315,
           'budget_reason': 'This campaign cap plus the archived pilot stays below USD10. Ceiling covers initial generation, blind and pair review, plus at most one initial-size reserve of new seeds per arm. This is an operational cost cap, not a scientific sampling optimum.',
           'pricing': {'input': .1, 'cached_input': .01, 'cache_write': .125, 'output': .5,
                       'unit': 'USD per million tokens', 'checked': '2026-11-12',
                       'source': 'https://developers.openai.com/api/docs/models/gpt-6-luna'},
           'gpu': False, 'automatic_training': False,
           'limitations': read_json(core.PLAN / 'protocol.json')['interpretation_limits']}
    cfg['campaign'] = digest([cfg, fingerprint_files()])
    run.mkdir(parents=True); (run / 'inputs').mkdir(); (run / 'rounds').mkdir()
    shutil.copytree(core.HERE / 'prompts', run / 'inputs/prompts')
    write_json(run / 'inputs/profile.json', source.profile)
    write_json(run / 'inputs/queues.json', source.queues)
    # Heldout text is used only for a hash denylist; labels never enter this program.
    forbidden = set()
    m = read_json(core.ROOT / 'data/main/manifest.json')
    for name in ('dev.jsonl', 'test.jsonl'):
        p = core.ROOT / 'data/main' / name
        if sha256(p) != m['files'][name]:
            raise ValueError('Heldout text fingerprint mismatch')
        forbidden.update(digest(norm(r['context'])) for r in read_rows(p))
    write_json(run / 'inputs/forbidden_context_hashes.json', sorted(forbidden))
    write_json(run / 'inputs/config.json', cfg)
    write_json(run / 'manifest.json', {'campaign': cfg['campaign'], 'sources_and_code': fingerprint_files(),
               'inputs': {str(p.relative_to(run)): sha256(p) for p in (run / 'inputs').rglob('*') if p.is_file()}})
    update(run, 'prepared', api_calls=0, gpu_requested=False, new_student_fits=0,
           initial_seed_counts={a: sum(initial[a]) for a in initial},
           target_training_rows={'A': 1000, 'B': 1000})
    return cfg


def verify(run):
    meta = read_json(run / 'manifest.json')
    for p, sha in meta['sources_and_code'].items():
        if sha256(p) != sha:
            raise ValueError('Frozen source/code changed: ' + p)
    for p, sha in meta['inputs'].items():
        if sha256(run / p) != sha:
            raise ValueError('Frozen inputs changed: ' + p)
    cfg = read_json(run / 'inputs/config.json')
    if cfg['campaign'] != meta['campaign']:
        raise ValueError('Campaign mismatch')
    return cfg


def update(run, state, **fields):
    path = run / 'status.json'
    s = read_json(path) if path.exists() else {}
    s.update(state=state, updated_utc=now(), **fields)
    write_json(path, s)
    page = ('<!doctype html><html lang="zh"><meta charset="utf-8"><title>G4 两组生成进度</title>'
            '<style>body{font:17px/1.6 system-ui;max-width:1000px;margin:35px auto;padding:20px}pre{white-space:pre-wrap;background:#f2f5f8;padding:18px}</style>'
            '<h1>G4：单样本生成 / 正负配对生成</h1>'
            '<p>A：1000个种子各1条。B：500个种子各1正1负。两组各保留1000条。直接CPU/API运行。</p>'
            '<p>API返回的候选数不等于审核通过数。Luna盲审为同模型一致性复核，不是独立金标准。</p>'
            '<pre>' + html.escape(json.dumps(s, ensure_ascii=False, indent=2)) + '</pre>'
            '<p><a href="screen_report.json">质量筛选统计</a> · <a href="inputs/config.json">执行配置</a> · '
            '<a href="A/selected_1000.jsonl">A最终数据</a> · <a href="B/selected_1000.jsonl">B最终数据</a></p></html>')
    tmp = run / 'progress.html.partial'; tmp.write_text(page); tmp.replace(run / 'progress.html')
    return s


def collect(ledger):
    units, rejected, item_reviews, pair_reviews = [], [], {}, {}
    for rec in ledger.records():
        if rec['status'] != 'succeeded':
            continue
        req, raw = rec['request'], rec['response']
        if req['kind'] == 'generation':
            try:
                u, bad = core.generation_units(req, raw); units.extend(u); rejected.extend(bad)
            except (ValueError, KeyError, TypeError) as exc:
                rejected.extend({'arm': req['arm'], 'seed_id': c['seed_id'],
                                 'reason': 'invalid_response_' + type(exc).__name__}
                                for c in req['mapping'].values())
        else:
            data = core.parse_response(req, raw)
            target = item_reviews if req['kind'] == 'item_review' else pair_reviews
            for alias, result in data.items():
                item = {**result, **req['mapping'][alias], 'request_id': req['id']}
                if item['id'] in target and target[item['id']] != item:
                    raise ValueError('More than one review for a frozen item')
                target[item['id']] = item
    return units, rejected, item_reviews, pair_reviews


class Screening:
    def __init__(self, run, source):
        from transformers import BertTokenizerFast
        spec = read_json(core.ROOT / 'configs/main.json')['model']
        self.tokenizer = BertTokenizerFast.from_pretrained(spec['id'], revision=spec['revision'],
                           cache_dir='/path/to/model_storage/hub', local_files_only=True)
        self.forbidden = set(read_json(run / 'inputs/forbidden_context_hashes.json'))
        self.original = {(norm(r['context']), norm(r['action'])) for r in source.rows}

    def text_reason(self, row):
        pair = norm(row['context']), norm(row['action'])
        if not all(pair): return 'empty_text'
        if pair in self.original: return 'exact_original_copy'
        if digest(pair[0]) in self.forbidden: return 'heldout_context_overlap'
        if (len(self.tokenizer.encode(row['context'], add_special_tokens=False)) > 157 or
                len(self.tokenizer.encode(row['action'], add_special_tokens=False)) > 96):
            return 'would_truncate'
        return None

    def screen(self, units, items, pairs):
        good, bad = {'A': [], 'B': []}, []
        seen = {'A': set(), 'B': set()}
        for u in sorted(units, key=lambda x: digest(['screen', x['id']])):
            reason = next((self.text_reason(r) for r in u['rows'] if self.text_reason(r)), None)
            if not reason:
                for r in u['rows']:
                    review = items.get(r['id'])
                    if review is None: reason = 'missing_blind_review'; break
                    if review['text_sha256'] != core.text_hash(r):
                        raise ValueError('Reviewed item text changed')
                    if not core.item_ok(r, review): reason = 'invalid_or_disagreed_label'; break
            if not reason and u['arm'] == 'B':
                review = pairs.get(u['id'])
                expected = digest([{k: r[k] for k in ('context', 'action')}
                    for r in sorted(u['rows'], key=lambda r: digest(['pair_review_order', r['id']]))])
                if review and review['text_sha256'] != expected:
                    raise ValueError('Reviewed pair text changed')
                if not review: reason = 'missing_pair_review'
                elif not all(review[k] for k in ('same_action', 'stable_scene', 'one_decisive_change', 'coherent', 'accept')):
                    reason = 'failed_pair_relation'
            keys = [(norm(r['context']), norm(r['action'])) for r in u['rows']]
            if not reason and (len(set(keys)) != len(keys) or any(k in seen[u['arm']] for k in keys)):
                reason = 'exact_generated_duplicate'
            if reason:
                bad.append({'id': u['id'], 'arm': u['arm'], 'seed_id': u['seed_id'], 'reason': reason})
            else:
                seen[u['arm']].update(keys)
                good[u['arm']].append({**u, 'rows': [{**r, 'label': items[r['id']]['label'],
                     'quality_status': 'same_model_blind_consistency_passed'} for r in u['rows']]})
        return good, bad


def save_screen(run, ledger, screen, cfg):
    units, generated_bad, items, pairs = collect(ledger)
    good, bad = screen.screen(units, items, pairs)
    write_rows(run / 'candidates.jsonl', [r for u in units for r in u['rows']])
    write_rows(run / 'units.jsonl', units)
    write_rows(run / 'item_reviews.jsonl', list(items.values()))
    write_rows(run / 'pair_reviews.jsonl', list(pairs.values()))
    write_rows(run / 'rejected.jsonl', generated_bad + bad)
    report = {'updated_utc': now(), 'candidate_rows': sum(len(u['rows']) for u in units),
              'item_reviews': len(items), 'pair_reviews': len(pairs),
              'eligible_units': {a: len(good[a]) for a in good},
              'eligible_rows': {a: sum(len(u['rows']) for u in good[a]) for a in good},
              'rejections': dict(Counter(x['reason'] for x in generated_bad + bad)),
              'accounted_usd': ledger.total(), 'independent_gold_audit': False}
    for arm in ('A', 'B'):
        folder = run / arm; folder.mkdir(exist_ok=True)
        write_rows(folder / 'eligible_units.jsonl', good[arm])
        if len(good[arm]) >= cfg['target_units'][arm] and not (folder / 'selected_1000.jsonl').exists():
            selected = core.select_units(good[arm], cfg['target_units'][arm], cfg['source_counts'])
            rows = [r for u in selected for r in u['rows']]
            rows.sort(key=lambda r: digest(['training_order', r['id']]))
            if len(rows) != 1000 or len({r['seed_id'] for r in rows}) != cfg['target_units'][arm]:
                raise ValueError('Final budget or distinct-seed invariant failed')
            if arm == 'B' and Counter(r['label'] for r in rows) != {0: 500, 1: 500}:
                raise ValueError('Pair class balance invariant failed')
            write_rows(folder / 'selected_1000.jsonl', rows)
            write_json(folder / 'dataset_manifest.json', {'sha256': sha256(folder / 'selected_1000.jsonl'),
                 'rows': len(rows), 'unique_seeds': len(selected), 'labels': dict(Counter(r['label'] for r in rows)),
                 'source_clusters': dict(Counter(r['source_cluster'] for r in rows)),
                 'selected_unit_ids': [u['id'] for u in selected], 'campaign': cfg['campaign'],
                 'review': 'same_model_blind_consistency', 'independent_gold_audit': False})
    write_json(run / 'screen_report.json', report)
    return good, report


def stage(run, folder, name, requests, ledger, cfg):
    path = folder / (name + '.jsonl')
    if path.exists():
        saved = read_rows(path)
        # Persisted review batches are reused, including successful calls on resume.
        requests = saved
    else:
        write_rows(path, requests)
    seal = folder / (name + '.sha256.json')
    fingerprint = sha256(path)
    if seal.exists() and read_json(seal)['sha256'] != fingerprint:
        raise ValueError('Frozen stage request file changed')
    if not seal.exists(): write_json(seal, {'sha256': fingerprint})
    if any(r['campaign'] != cfg['campaign'] for r in requests):
        raise ValueError('Stage requests from a different campaign')
    state = folder.name + '_' + name
    def notify(event):
        counts = dict(ledger.db.execute('SELECT status,COUNT(*) FROM calls GROUP BY status'))
        update(run, state, api_states=counts, api_calls=sum(counts.values()),
               accounted_usd=ledger.total(), pid=os.getpid(), host=socket.gethostname())
        print(json.dumps(event), flush=True)
    update(run, state, phase_requests=len(requests), pid=os.getpid(), host=socket.gethostname())
    asyncio.run(run_requests(requests, ledger, notify, cfg['concurrency']))


def execute_round(run, folder, indices, source, screen, ledger, cfg):
    folder.mkdir(parents=True, exist_ok=True)
    chosen = folder / 'indices.json'
    if chosen.exists(): indices = read_json(chosen)
    else: write_json(chosen, indices)
    prompts = run / 'inputs/prompts'
    reqs = []
    for arm in ('A', 'B'):
        cards = [source.card(i, arm) for i in indices[arm]]
        size = cfg['generation_batch_seeds'][arm]
        reqs.extend(core.generation_request(cards[i:i+size], arm, cfg['campaign'], source.profile, prompts)
                    for i in range(0, len(cards), size))
    # Interleave arms to keep both moving rather than finishing A before B.
    reqs.sort(key=lambda r: digest(['dispatch', r['id']]))
    stage(run, folder, 'generation', reqs, ledger, cfg)
    units, _, items, pairs = collect(ledger)
    missing = [r for u in units for r in u['rows'] if r['id'] not in items
               and not any(screen.text_reason(x) for x in u['rows'])]
    reqs = [core.item_review_request(b, cfg['campaign'], prompts)
            for b in core.blind_batches(missing, cfg['item_review_batch_rows'])]
    stage(run, folder, 'item_review', reqs, ledger, cfg)
    units, _, items, pairs = collect(ledger)
    missing_pairs = sorted((u for u in units if u['arm'] == 'B' and u['id'] not in pairs
                            and all(core.item_ok(r, items.get(r['id'])) for r in u['rows'])
                            and not any(screen.text_reason(r) for r in u['rows'])), key=lambda u: u['id'])
    size = cfg['pair_review_batch_units']
    reqs = [core.pair_review_request(missing_pairs[i:i+size], cfg['campaign'], prompts)
            for i in range(0, len(missing_pairs), size)]
    stage(run, folder, 'pair_review', reqs, ledger, cfg)
    good, report = save_screen(run, ledger, screen, cfg)
    write_json(folder / 'completed.json', {'completed_utc': now(), 'report': report})
    update(run, folder.name + '_complete', **{k:v for k,v in report.items() if k != 'updated_utc'})
    return good, report


def used_indices(ledger):
    return {arm: {c['index'] for rec in ledger.records() if rec['request']['kind'] == 'generation'
                  and rec['request']['arm'] == arm for c in rec['request']['mapping'].values()}
            for arm in ('A', 'B')}


def initial_remaining(source, used, cfg):
    return {arm: [i for c, q in enumerate(cfg['initial_seed_quotas'][arm])
                  for i in source.queues[c][:q] if i not in used[arm]] for arm in ('A', 'B')}


def supplement_indices(source, used, good, cfg):
    chosen = {'A': [], 'B': []}
    for arm in ('A', 'B'):
        deficit = cfg['target_units'][arm] - len(good[arm])
        if deficit <= 0: continue
        cap = cfg['budget']['max_seeds'][arm] - len(used[arm])
        if cap <= 0: continue
        rate = len(good[arm]) / max(1, len(used[arm]))
        if rate == 0:
            raise RuntimeError('No accepted examples for arm ' + arm + '; inspect before spending further')
        n = min(cap, math.ceil(deficit / rate))
        counts = Counter(u['source_cluster'] for u in good[arm])
        queues = [[i for i in q if i not in used[arm]] for q in source.queues]
        for _ in range(n):
            available = [c for c in range(20) if queues[c]]
            if not available: break
            c = max(available, key=lambda c: (cfg['target_units'][arm] * source.counts[c] / 20000 - counts[c], -c))
            chosen[arm].append(queues[c].pop(0)); counts[c] += 1
    return chosen


def run_stage(run, mode):
    cfg = verify(run)
    with process_lock(run):
        source = core.Sources(); screen = Screening(run, source)
        ledger = Ledger(run / 'calls.sqlite', cfg['campaign'], cfg['budget'])
        try:
            update(run, 'starting_' + mode, pid=os.getpid(), host=socket.gethostname(), gpu_requested=False, new_student_fits=0)
            if mode == 'pilot':
                indices = {a: [q[0] for q in source.queues] for a in ('A', 'B')}
                good, report = execute_round(run, run / 'rounds/round_00', indices, source, screen, ledger, cfg)
                update(run, 'pilot_ready_for_inspection', **{k:v for k,v in report.items() if k != 'updated_utc'})
                return
            gate = read_json(run / 'pilot_gate.json')
            if not gate['passed'] or gate['campaign'] != cfg['campaign'] or gate['pilot_report_sha256'] != sha256(run / 'rounds/round_00/completed.json'):
                raise ValueError('Missing inspection of this pilot/config')
            round_id = 1
            while True:
                good, report = save_screen(run, ledger, screen, cfg)
                if all((run / a / 'selected_1000.jsonl').exists() for a in ('A', 'B')):
                    update(run, 'complete', **{k:v for k,v in report.items() if k != 'updated_utc'},
                           final_rows={'A':1000,'B':1000}, completed_utc=now(), new_student_fits=0)
                    return
                folder = run / 'rounds' / ('round_%02d' % round_id)
                if (folder / 'completed.json').exists(): round_id += 1; continue
                used = used_indices(ledger)
                if (folder / 'indices.json').exists():
                    indices = read_json(folder / 'indices.json')
                elif round_id == 1:
                    indices = initial_remaining(source, used, cfg)
                else:
                    indices = supplement_indices(source, used, good, cfg)
                if not any(indices.values()):
                    update(run, 'seed_budget_exhausted', **{k:v for k,v in report.items() if k != 'updated_utc'})
                    return
                execute_round(run, folder, indices, source, screen, ledger, cfg)
                round_id += 1
        except BaseException as exc:
            update(run, 'stopped_needs_inspection', error_type=type(exc).__name__,
                   error=str(exc) if isinstance(exc, (ValueError, RuntimeError)) else type(exc).__name__,
                   accounted_usd=ledger.total())
            raise
        finally:
            ledger.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','pilot','run','status'])
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    if args.stage == 'prepare': result = prepare(args.run)
    elif args.stage == 'status': result = read_json(args.run / 'status.json')
    else: run_stage(args.run, args.stage); result = read_json(args.run / 'status.json')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
