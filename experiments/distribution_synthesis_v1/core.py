"""Pure protocol rules: no oracle, model training, or API access."""
from collections import Counter
from pathlib import Path
import json
import math
import re
import numpy as np
from g4.common import digest, norm, read_json, read_rows, sha256, write_json, write_rows

HERE = Path(__file__).resolve().parent
TEXT_FIELDS = ('id', 'group', 'split', 'context', 'action')


def settings():
    return read_json(HERE / 'settings.json')


def validate_pilot_config(cfg):
    if cfg['pilot_seeds'] != cfg['clusters'] or cfg['pilot_per_seed'] != 5:
        raise ValueError('Pilot requires one seed per cluster and five candidates per seed; rebuild stale source artifacts')


def validate_retrieval_config(cfg):
    if cfg.get('rag_policy') != 'topk_luna_judged' or 'rag_min_similarity' in cfg:
        raise ValueError('Stale threshold retrieval settings; refresh the RAG artifact')

def text_rows(rows, training=False):
    result = []
    for row in rows:
        if training and row.get('split') != 'train':
            raise ValueError('Seeds and RAG must come exclusively from TRAIN')
        if training and any(k in row for k in ('label', 'labels', 'proposed_label', 'judgment')):
            raise ValueError('Training text input must be label-free')
        r = {k: row[k] for k in TEXT_FIELDS}
        if any(not isinstance(v, str) or not v.strip() for v in r.values()):
            raise ValueError('Empty or invalid text field')
        result.append(r)
    if len({r['id'] for r in result}) != len(result):
        raise ValueError('Duplicate row IDs')
    return result


def active_rag(rows, ledger, batch_size=1000):
    """Read labels ONLY for the first active increment, not the later 12k batch."""
    batches = ledger['batches']
    if len(batches) < 2 or any(len(b['ids']) != batch_size for b in batches[:2]):
        raise ValueError('Expected initial 1000 followed by first active 1000')
    first, active = batches[0]['ids'], batches[1]['ids']
    if len(set(first + active)) != 2 * batch_size:
        raise ValueError('Repeated historical queried IDs')
    byid = {r['id']: r for r in rows}
    result = []
    for i in active:
        if i not in byid:
            raise ValueError('RAG ID outside training pool')
        y = ledger['known'][i]
        if type(y) is not int or y not in (0, 1):
            raise ValueError('Invalid queried label')
        result.append({**byid[i], 'label': y})
    return result


def apportion(total, weights, minimum=None):
    """Deterministic proportional integer allocation, optionally with lower bounds."""
    w = np.asarray(weights, dtype=float)
    if total < 0 or w.ndim != 1 or not len(w) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError('Invalid quota arguments')
    ideal = total * w / w.sum()
    q = np.zeros(len(w), dtype=int) if minimum is None else np.asarray(minimum, dtype=int).copy()
    if len(q) != len(w) or (q < 0).any() or q.sum() > total or np.any((w == 0) & (q > 0)):
        raise ValueError('Impossible quota lower bounds')
    while q.sum() < total:
        deficit = np.where(w > 0, ideal - q, -np.inf)
        q[int(np.argmax(deficit))] += 1
    return q


def tokens(text):
    return set(re.findall(r"\w+", norm(text)))


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def nearest_clusters(joint, centers):
    # Centers are raw KMeans centroids, NOT re-normalized cosine prototypes.
    d = (joint * joint).sum(1)[:, None] + (centers * centers).sum(1)[None, :] - 2 * joint @ centers.T
    return np.argmin(d, axis=1)


def choose_seeds(rows, labels, context_vectors, action_vectors, cfg):
    validate_pilot_config(cfg)
    k = cfg['clusters']
    counts = np.bincount(labels, minlength=k)
    if len(counts) != k or np.any(counts == 0):
        raise ValueError('Empty cluster: inspect representation instead of silently reducing K')
    targets = apportion(cfg['final_count'], counts)
    minimum = np.maximum(1, np.ceil(targets / cfg['retain_per_seed']).astype(int))
    quotas = apportion(cfg['seed_count'], counts, minimum)
    rng = np.random.default_rng(cfg['random_seed'])
    queues = [rng.permutation(np.flatnonzero(labels == c)).tolist() for c in range(k)]
    selected, groups, used = [], set(), Counter()
    # Round-robin coverage, then remaining proportional quotas. No label-based selection.
    while len(selected) < cfg['seed_count']:
        progress = False
        for c in range(k):
            if used[c] >= quotas[c]:
                continue
            while queues[c]:
                i = queues[c].pop()
                if rows[i]['group'] in groups:
                    continue
                if selected:
                    similarity = np.minimum(context_vectors[selected] @ context_vectors[i],
                                            action_vectors[selected] @ action_vectors[i])
                    if float(similarity.max()) >= cfg['pair_duplicate_cosine']:
                        continue
                selected.append(i); groups.add(rows[i]['group']); used[c] += 1
                progress = True
                break
        if not progress:
            raise ValueError('Insufficient distinct seeds for quotas; inspect shortage, do not relax silently')
    pilot_q = np.ones(k, dtype=int)  # Exactly one pilot seed per cluster.
    if np.any(pilot_q > quotas):
        raise ValueError('Pilot coverage exceeds available seed quota')
    pilot, seen = [], Counter()
    for i in selected:
        c = int(labels[i])
        if seen[c] < pilot_q[c]:
            pilot.append(rows[i]['id']); seen[c] += 1
    return selected, pilot, {'cluster_counts': counts.tolist(), 'seed_quotas': quotas.tolist(),
                              'pilot_quotas': pilot_q.tolist(), 'final_quotas': targets.tolist()}


def retrieve(seed_index, rows, rag, context_vectors, action_vectors, cfg):
    # Rank candidates; applicability is judged by Luna in the generation call.
    validate_retrieval_config(cfg)
    index = {r['id']: i for i, r in enumerate(rows)}
    scores = []
    seed = rows[seed_index]
    for r in rag:
        i = index[r['id']]
        if r['group'] == seed['group']:
            continue
        score = float(min(context_vectors[seed_index] @ context_vectors[i],
                          action_vectors[seed_index] @ action_vectors[i]))
        if score < cfg['pair_duplicate_cosine']:
            scores.append((score, r))
    result, groups = [], set()
    for score, r in sorted(scores, key=lambda x: (-x[0], x[1]['id'])):
        if r['group'] in groups:
            continue
        result.append({**r, 'similarity': score}); groups.add(r['group'])
        if len(result) == cfg['rag_count']:
            break
    return result


def object_schema(fields):
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}


LABEL = {'type': ['integer', 'null'], 'enum': [0, 1, None]}
CANDIDATE = object_schema({
    'slot': {'type': 'integer'}, 'variation': {'type': 'string', 'enum': ['natural_variation', 'condition_variation']},
    'context': {'type': 'string'}, 'action': {'type': 'string'}, 'proposed_label': LABEL,
    'changed_factor': {'type': 'string'}, 'label_basis': {'type': 'string'},
    'relevant_reference_ids': {'type': 'array', 'items': {'type': 'string'}}})
GENERATION_SCHEMA = object_schema({'candidates': {'type': 'array', 'items': CANDIDATE}, 'skip_reason': {'type': 'string'}})
CONDITION_CANDIDATE = object_schema({**CANDIDATE['properties'],
    'applied_condition_ids': {'type': 'array', 'items': {'type': 'string'}}})
CONDITION_GENERATION_SCHEMA = object_schema({'candidates': {'type': 'array', 'items': CONDITION_CANDIDATE},
    'skip_reason': {'type': 'string'}})
REVIEW_SCHEMA = object_schema({'label': LABEL, 'valid': {'type': 'boolean'},
    'care_relevant': {'type': 'boolean'}, 'ambiguous': {'type': 'boolean'}, 'evidence_note': {'type': 'string'}})


def validate_schema(value, schema):
    """Validate the small JSON-schema subset used by this module, including strict booleans."""
    kinds = schema['type'] if isinstance(schema['type'], list) else [schema['type']]
    matches = {'null': value is None, 'integer': type(value) is int, 'boolean': type(value) is bool,
               'string': isinstance(value, str), 'array': isinstance(value, list), 'object': isinstance(value, dict)}
    if not any(matches.get(k, False) for k in kinds):
        raise ValueError('Response field has wrong type')
    if 'enum' in schema and value not in schema['enum']:
        raise ValueError('Response field outside enum')
    if isinstance(value, dict):
        if set(value) != set(schema['properties']):
            raise ValueError('Missing or unexpected response fields')
        for key, sub in schema['properties'].items():
            validate_schema(value[key], sub)
    elif isinstance(value, list):
        for item in value:
            validate_schema(item, schema['items'])


def prompt(name):
    return (HERE / 'prompts' / (name + '.txt')).read_text()


def make_generation_request(card, slots, campaign, cfg):
    validate_retrieval_config(cfg)
    if card['split'] != 'train' or 'label' in card:
        raise ValueError('Generation seed must be unlabeled TRAIN text')
    if not slots or len(set(slots)) != len(slots) or any(s not in range(cfg['candidates_per_seed']) for s in slots):
        raise ValueError('Invalid generation slots')
    if not card['references']:
        raise ValueError('Empty retrieval candidate pool after exclusions; inspect RAG source')
    refs = [{k: r[k] for k in ('id', 'context', 'action', 'label')} for r in card['references']]
    payload = {'seed': {k: card[k] for k in ('id', 'context', 'action')}, 'references': refs,
               'requested_slots': [{'slot': s, 'variation': 'natural_variation' if s < 2 else 'condition_variation'} for s in slots]}
    body = {'model': cfg['generator'], 'input': [
        {'role': 'system', 'content': prompt('task') + '\n' + prompt('generate')},
        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
        'text': {'format': {'type': 'json_schema', 'name': 'g4_candidates', 'strict': True, 'schema': GENERATION_SCHEMA}},
        'max_output_tokens': cfg['generation_max_output_tokens'], 'store': False}
    version = digest([prompt('task'), prompt('generate'), GENERATION_SCHEMA])
    return {'id': digest([campaign, body]), 'campaign': campaign, 'kind': 'generation',
            'seed_id': card['id'], 'cluster': card['cluster'], 'slots': slots,
            'reference_ids': [r['id'] for r in refs], 'prompt_version': version, 'body': body}


def make_review_request(row, campaign, model, cfg):
    if not model.strip() or model == cfg['generator']:
        raise ValueError('Choose a separate review model explicitly, or use human blind review')
    # Strict allowlist: no proposed label, rationale, references, seed or student scores.
    payload = {k: row[k] for k in ('context', 'action')}
    body = {'model': model, 'input': [
        {'role': 'system', 'content': prompt('task') + '\n' + prompt('review')},
        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
        'text': {'format': {'type': 'json_schema', 'name': 'g4_review', 'strict': True, 'schema': REVIEW_SCHEMA}},
        'max_output_tokens': cfg['review_max_output_tokens'], 'store': False}
    return {'id': digest([campaign, row['id'], body]), 'campaign': campaign, 'kind': 'review',
            'candidate_id': row['id'], 'body': body}


def model_family(model):
    return re.sub(r'-\d{4}-\d{2}-\d{2}$', '', model)


def response_rows(request, response):
    """Source IDs/model identity come from transport, never model-written metadata."""
    if response.get('status') != 'completed' or not response.get('model') or not response.get('id'):
        raise ValueError('Incomplete, refused, or missing transport metadata')
    chunks = []
    for output in response.get('output', []):
        for item in output.get('content', []):
            if item.get('type') == 'refusal':
                raise ValueError('Model refusal')
            if item.get('type') == 'output_text':
                chunks.append(item['text'])
    parsed = json.loads(''.join(chunks))
    if request.get('schema_variant') == 'condition_guided_v1':
        if request['kind'] != 'generation':
            raise ValueError('Condition schema only supports generation')
        schema = CONDITION_GENERATION_SCHEMA
    else:
        schema = GENERATION_SCHEMA if request['kind'] == 'generation' else REVIEW_SCHEMA
    validate_schema(parsed, schema)
    metadata = {'request_id': request['id'], 'call_id': response['id'], 'served_model': response['model'],
                'requested_model': request['body']['model'], 'usage': response.get('usage'), 'campaign': request['campaign']}
    if request['kind'] == 'review':
        return [{**parsed, **metadata, 'id': request['candidate_id'], 'reviewer': response['model'], 'review_type': 'model',
                 'text_sha256': digest(json.loads(request['body']['input'][-1]['content']))}]
    if len(parsed['candidates']) > len(request['slots']):
        raise ValueError('Too many generated candidates')
    rows, used = [], set()
    for r in parsed['candidates']:
        slot = r['slot']
        if slot not in request['slots'] or slot in used:
            raise ValueError('Unexpected or repeated slot')
        if r['variation'] != ('natural_variation' if slot < 2 else 'condition_variation'):
            raise ValueError('Incorrect variation slot')
        if not set(r['relevant_reference_ids']).issubset(request['reference_ids']):
            raise ValueError('Fabricated reference ID')
        if request.get('schema_variant') == 'condition_guided_v1':
            condition_ids = r['applied_condition_ids']
            if len(condition_ids) != len(set(condition_ids)) or not set(condition_ids).issubset(request['condition_ids']):
                raise ValueError('Unknown, diagnostic-only or repeated condition ID')
        used.add(slot)
        rows.append({**r, **metadata, 'id': digest([request['id'], slot]), 'seed_id': request['seed_id'],
                     'source_cluster': request['cluster'], 'generator': response['model'],
                     'prompt_version': request['prompt_version']})
    return rows


def new_directory(path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=False)
    return p


def seal(directory, manifest):
    p = Path(directory)
    manifest = dict(manifest)
    manifest['files'] = {f.name: sha256(f) for f in p.iterdir() if f.is_file() and f.name != 'manifest.json'}
    write_json(p / 'manifest.json', manifest)


def verify(directory):
    p = Path(directory); manifest = read_json(p / 'manifest.json')
    for name, checksum in manifest['files'].items():
        if Path(name).name != name or sha256(p / name) != checksum:
            raise ValueError('Changed artifact: ' + name)
    return manifest
