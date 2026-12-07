"""Offline sampling, retrieval, request construction and semantic-contract checks."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from g4.common import digest, norm, read_json, read_rows
from experiments.distribution_synthesis_v1.core import object_schema, validate_schema, LABEL, REVIEW_SCHEMA

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MODEL = 'gpt-6-luna'
CLUSTER = Path('/path/to/synthesis_storage/clusters_2026-11-12_top5_style')
BASE = ROOT / 'outputs/distribution_synthesis_v1'
PLAN = BASE / 'two_experiment_plan_2026-11-12'
PROFILE = BASE / 'run_2026-11-12_condition_guided/generation_profile.json'
ANNOTATIONS = BASE / 'active_pattern_analysis_2026-11-12/annotated_cases.jsonl'
TEXT = {'type': 'string'}
BOOL = {'type': 'boolean'}


def text_hash(row):
    return digest({k: row[k] for k in ('context', 'action')})


def source_queues(rows, labels, nclusters=20):
    """One deterministic representative per situation, shared across both arms."""
    queues = [[] for _ in range(nclusters)]
    seen = set()
    for i in sorted(range(len(rows)), key=lambda j: digest([101, rows[j]['id']])):
        group = rows[i]['group']
        if group in seen:
            continue
        seen.add(group)
        queues[int(labels[i])].append(i)
    return queues


def choose_references(seed, rag, scores, arm, duplicate_ceiling=.97):
    ordered = sorted((i for i, r in enumerate(rag)
                      if r['group'] != seed['group'] and float(scores[i]) < duplicate_ceiling),
                     key=lambda i: (-float(scores[i]), rag[i]['id']))
    chosen, groups = [], set()
    if arm == 'B':
        # Reserve both classes, but applicability remains a generation-time check.
        for label in (0, 1):
            match = next((i for i in ordered if rag[i]['label'] == label
                          and rag[i]['group'] not in groups), None)
            if match is None:
                raise ValueError('No distinct reference situation for both classes')
            chosen.append(match); groups.add(rag[match]['group'])
    for i in ordered:
        if len(chosen) == 5:
            break
        if rag[i]['group'] not in groups:
            chosen.append(i); groups.add(rag[i]['group'])
    if len(chosen) != 5:
        raise ValueError('Expected five distinct reference situations')
    return [{**rag[i], 'similarity': float(scores[i])} for i in chosen]


class Sources:
    def __init__(self):
        self.rows = read_rows(CLUSTER / 'train.jsonl')
        self.rag = read_rows(CLUSTER / 'rag.jsonl')
        if len(self.rows) != 20000 or len(self.rag) != 1000:
            raise ValueError('Unexpected source counts')
        if any('label' in r or r.get('split') != 'train' for r in self.rows):
            raise ValueError('Seeds must be unlabeled training texts')
        index = {r['id']: i for i, r in enumerate(self.rows)}
        self.rag_indices = [index[r['id']] for r in self.rag]
        with np.load(CLUSTER / 'embeddings.npz') as z:
            self.c, self.a = z['context'], z['action']
            self.labels = z['clusters'].astype(int)
        self.counts = np.bincount(self.labels, minlength=20).tolist()
        self.queues = source_queues(self.rows, self.labels)
        self.profile = read_json(PROFILE)
        self.annotations = {r['id']: r for r in read_rows(ANNOTATIONS)}
        self.condition_ids = [r['id'] for r in self.profile['condition_cards']]
        self.duplicate_ceiling = read_json(CLUSTER / 'settings.json')['pair_duplicate_cosine']

    def card(self, index, arm):
        seed = self.rows[index]
        scores = np.minimum(self.c[self.rag_indices] @ self.c[index],
                            self.a[self.rag_indices] @ self.a[index])
        refs = choose_references(seed, self.rag, scores, arm, self.duplicate_ceiling)
        aliases, diagnostics, payload_refs = {}, [], []
        for n, r in enumerate(refs, 1):
            alias = 'R' + str(n); aliases[alias] = r['id']
            a = self.annotations[r['id']]
            if any(a[k] != r[k] for k in ('context', 'action', 'label')):
                raise ValueError('Reference annotation/source mismatch')
            payload_refs.append({**{k: r[k] for k in ('context', 'action', 'label')}, 'id': alias})
            diagnostics.append({'reference_id': alias, 'context_action_relation': a['relation'],
                                'judgeability': a['judgeability'],
                                'blind_label_disagreement': a['luna_dataset_disagreement'],
                                'reviewed_concern': a['manual_note']})
        return {'seed_id': seed['id'], 'source_cluster': int(self.labels[index]), 'index': index,
                'aliases': aliases,
                'payload': {'seed': {k: seed[k] for k in ('context', 'action')},
                            'references': payload_refs, 'reference_diagnostics': diagnostics,
                            'variation_kind': 'natural_variation' if int(digest(['variation', 101, seed['id']]), 16) % 5 < 2 else 'condition_variation',
                            'requested_first_label': int(digest(['direction', 101, seed['id']]), 16) % 2}}


def reference_array(values):
    return {'type': 'array', 'items': {'type': 'string', 'enum': list(values)}}


def single_schema(card, condition_ids):
    candidate = object_schema({'context': TEXT, 'action': TEXT, 'proposed_label': LABEL,
                              'changed_factor': TEXT, 'label_basis': TEXT,
                              'relevant_reference_ids': reference_array(card['aliases']),
                              'applied_condition_ids': reference_array(condition_ids)})
    return object_schema({'candidates': {'type': 'array', 'items': candidate}, 'skip_reason': TEXT})


def pair_schema(card, condition_ids):
    refs = card['payload']['references']
    member = object_schema({'context': TEXT, 'proposed_label': LABEL, 'label_basis': TEXT})
    return object_schema({'status': {'type': 'string', 'enum': ['pair', 'skip']},
                          'shared_action': TEXT, 'context_prefix': TEXT, 'context_suffix': TEXT, 'members': {'type': 'array', 'items': member},
                          'changed_fact_before': TEXT, 'changed_fact_after': TEXT,
                          'condition_id': {'type': 'string', 'enum': ['none'] + condition_ids},
                          'positive_reference_ids': reference_array([r['id'] for r in refs if r['label'] == 1]),
                          'negative_reference_ids': reference_array([r['id'] for r in refs if r['label'] == 0]),
                          'short_reference_evidence': TEXT, 'skip_reason': TEXT})


def request(campaign, kind, payload, schema, system, mapping, max_output, arm=None):
    body = {'model': MODEL, 'store': False, 'service_tier': 'default',
            'input': [{'role': 'system', 'content': system},
                      {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
            'max_output_tokens': max_output,
            'text': {'format': {'type': 'json_schema', 'name': 'g4_' + kind, 'strict': True, 'schema': schema}}}
    if kind != 'generation':
        body['reasoning'] = {'effort': 'low'}
    return {'id': digest([campaign, kind, arm, body, mapping]), 'campaign': campaign, 'kind': kind,
            'arm': arm, 'body': body, 'mapping': mapping}


def generation_request(cards, arm, campaign, profile, prompt_dir):
    ids = [r['id'] for r in profile['condition_cards']]
    mapping = {'s' + str(i): card for i, card in enumerate(cards)}
    schema = object_schema({k: (single_schema(c, ids) if arm == 'A' else pair_schema(c, ids))
                            for k, c in mapping.items()})
    payload = {'profile': profile, 'seeds': {k: c['payload'] for k, c in mapping.items()}}
    # Only fields meaningful to the arm enter the API payload.
    payload['seeds'] = {k: {f: v for f, v in c['payload'].items()
                            if f != ('requested_first_label' if arm == 'A' else 'variation_kind')}
                        for k, c in mapping.items()}
    system = (Path(prompt_dir) / ('generate_single.txt' if arm == 'A' else 'generate_pair.txt')).read_text()
    system += '\nBatched transport: respond under every supplied seed alias. Treat each seed independently; never transfer references between seed aliases. Output exactly the JSON schema, with empty fields for a skipped case.\n'
    return request(campaign, 'generation', payload, schema, system, mapping, 8000, arm)


def parse_response(req, raw):
    if raw.get('status') != 'completed' or raw.get('model') != MODEL:
        raise ValueError('Incomplete response or model substitution')
    chunks = []
    for item in raw.get('output', []):
        for c in item.get('content', []):
            if c.get('type') == 'refusal':
                raise ValueError('Response refusal')
            if c.get('type') == 'output_text':
                chunks.append(c['text'])
    data = json.loads(''.join(chunks))
    validate_schema(data, req['body']['text']['format']['schema'])
    return data


def generation_units(req, raw):
    """Semantic cardinality/provenance checks are additional to JSON schema."""
    data = parse_response(req, raw)
    units, rejected = [], []
    for alias, item in data.items():
        card = req['mapping'][alias]; arm = req['arm']
        uid = digest([req['campaign'], arm, card['seed_id']])
        base = {'id': uid, 'arm': arm, 'seed_id': card['seed_id'],
                'source_cluster': card['source_cluster'], 'request_id': req['id']}
        try:
            if arm == 'A':
                candidates = item['candidates']
                if len(candidates) == 0:
                    rejected.append({**base, 'reason': 'generation_skip', 'note': item['skip_reason']}); continue
                if len(candidates) != 1:
                    raise ValueError('A_must_have_exactly_one_candidate')
                x = candidates[0]
                if type(x['proposed_label']) is not int or x['proposed_label'] not in (0, 1):
                    raise ValueError('ambiguous_generated_label')
                if not x['relevant_reference_ids']:
                    raise ValueError('missing_judgment_reference')
                members = [x]
            else:
                if item['status'] == 'skip':
                    if item['members']:
                        raise ValueError('skip_with_members')
                    rejected.append({**base, 'reason': 'generation_skip', 'note': item['skip_reason']}); continue
                members = item['members']
                if len(members) != 2 or {m['proposed_label'] for m in members} != {0, 1}:
                    raise ValueError('B_requires_two_opposite_labels')
                if not item['positive_reference_ids'] or not item['negative_reference_ids']:
                    raise ValueError('missing_two_sided_reference_support')
                if item['condition_id'] == 'none' or not all(item[f].strip() for f in
                    ('shared_action', 'changed_fact_before', 'changed_fact_after', 'short_reference_evidence')):
                    raise ValueError('missing_pair_condition')
                expected = [item['context_prefix'] + item[f] + item['context_suffix']
                            for f in ('changed_fact_before', 'changed_fact_after')]
                if [m['context'] for m in members] != expected:
                    raise ValueError('pair_context_does_not_match_single_edit_template')
                if norm(members[0]['context']) == norm(members[1]['context']):
                    raise ValueError('same_text_opposite_labels')
                members = [{**m, 'action': item['shared_action'],
                            'relevant_reference_ids': item['positive_reference_ids'] + item['negative_reference_ids'],
                            'applied_condition_ids': [item['condition_id']]} for m in members]
            rows = []
            for i, m in enumerate(members):
                if not m['context'].strip() or not m['action'].strip():
                    raise ValueError('empty_training_text')
                r = {**m, 'id': digest([uid, i, m['context'], m['action']]), 'unit_id': uid,
                     'arm': arm, 'seed_id': card['seed_id'], 'source_cluster': card['source_cluster']}
                r['relevant_reference_ids'] = [card['aliases'][x] for x in m['relevant_reference_ids']]
                rows.append(r)
            units.append({**base, 'rows': rows, 'generation_metadata': item})
        except (ValueError, KeyError, TypeError) as exc:
            rejected.append({**base, 'reason': str(exc)})
    return units, rejected


def blind_batches(rows, size=20):
    """Separate the two members of each unit even across the same API batch."""
    pending = sorted(rows, key=lambda r: digest(['blind_order', r['id']]))
    batches = []
    while pending:
        batch, rest, seen = [], [], set()
        for r in pending:
            if len(batch) < size and r['unit_id'] not in seen:
                batch.append(r); seen.add(r['unit_id'])
            else:
                rest.append(r)
        batches.append(batch); pending = rest
    return batches


def item_review_request(rows, campaign, prompt_dir):
    mapping = {'r' + str(i): {'id': r['id'], 'text_sha256': text_hash(r)} for i, r in enumerate(rows)}
    payload = {k: {f: r[f] for f in ('context', 'action')} for k, r in zip(mapping, rows)}
    return request(campaign, 'item_review', payload, object_schema({k: REVIEW_SCHEMA for k in mapping}),
                   (Path(prompt_dir) / 'review_items.txt').read_text(), mapping, 6000)


PAIR_REVIEW_SCHEMA = object_schema({'same_action': BOOL, 'stable_scene': BOOL, 'one_decisive_change': BOOL,
                                    'coherent': BOOL, 'accept': BOOL, 'observed_change': TEXT,
                                    'evidence_note': TEXT})


def pair_review_request(units, campaign, prompt_dir):
    mapping, payload = {}, {}
    for i, unit in enumerate(units):
        alias = 'p' + str(i)
        rows = sorted(unit['rows'], key=lambda r: digest(['pair_review_order', r['id']]))
        payload[alias] = [{k: r[k] for k in ('context', 'action')} for r in rows]
        mapping[alias] = {'id': unit['id'], 'text_sha256': digest(payload[alias])}
    return request(campaign, 'pair_review', payload, object_schema({k: PAIR_REVIEW_SCHEMA for k in mapping}),
                   (Path(prompt_dir) / 'review_pairs.txt').read_text(), mapping, 6000)


def item_ok(row, review):
    return (review is not None and review['text_sha256'] == text_hash(row)
            and review['valid'] and review['care_relevant'] and not review['ambiguous']
            and type(review['label']) is int and review['label'] == row['proposed_label'])


def select_units(units, target, source_counts):
    """Drop whole units by SOURCE overrepresentation; never rank on labels/scores."""
    selected = list(sorted(units, key=lambda u: digest(['selection', u['id']])))
    counts = Counter(u['source_cluster'] for u in selected)
    while len(selected) > target:
        cluster = max(counts, key=lambda c: (counts[c] - target * source_counts[c] / sum(source_counts), -c))
        victim = next(u for u in reversed(selected) if u['source_cluster'] == cluster)
        selected.remove(victim); counts[cluster] -= 1
    return selected
