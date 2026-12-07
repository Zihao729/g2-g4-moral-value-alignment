"""Blind label checks, novelty quarantine, generated distribution, and human gates."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from .core import (text_rows, tokens, jaccard, nearest_clusters, model_family, new_directory,
                   verify, seal, validate_schema, REVIEW_SCHEMA)
from .embedding import Encoder
from g4.common import digest, norm, read_json, read_rows, sha256, write_json, write_rows


def verdict_ok(review):
    return (type(review.get('label')) is int and review['label'] in (0, 1)
            and review.get('valid') is True and review.get('care_relevant') is True
            and review.get('ambiguous') is False)


def allocate_final(rows, quotas, cap):
    """Maximum flow avoids a greedy seed cap accidentally preventing feasible cluster quotas."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow
    seeds = sorted({r['seed_id'] for r in rows}); si = {s: i + 1 for i, s in enumerate(seeds)}
    start = len(seeds) + 1; sink = start + len(quotas)
    edge_rows = defaultdict(list)
    for r in rows:
        edge_rows[(r['seed_id'], r['cluster'])].append(r)
    source_indices, dest_indices, capacities = [], [], []
    def edge(a, b, capacity):
        source_indices.append(a); dest_indices.append(b); capacities.append(int(capacity))
    for s in seeds:
        edge(0, si[s], cap)
    for (s, c), items in sorted(edge_rows.items()):
        edge(si[s], start + c, len(items))
    for c, q in enumerate(quotas):
        edge(start + c, sink, q)
    graph = csr_matrix((np.array(capacities, dtype=np.int64), (source_indices, dest_indices)), shape=(sink + 1, sink + 1))
    flow = maximum_flow(graph, 0, sink)
    chosen = []
    for (s, c), items in sorted(edge_rows.items()):
        n = int(flow.flow[si[s], start + c])
        chosen.extend(sorted(items, key=lambda r: r['id'])[:n])
    return sorted(chosen, key=lambda r: r['id'])


def check_candidates(generated, reviews, train, forbidden, vectors, cfg, token_lengths,
                     novelty_decisions=None):
    """Pure screening core; vectors contain frozen train/generated/forbidden representations."""
    if len({r['id'] for r in generated}) != len(generated) or len({r['id'] for r in reviews}) != len(reviews):
        raise ValueError('Duplicate candidate/review IDs')
    review_map = {r['id']: r for r in reviews}
    if set(review_map) != {r['id'] for r in generated}:
        raise ValueError('Every generated candidate needs exactly one matching review')
    decisions = novelty_decisions or {}
    if set(decisions) - {r['id'] for r in generated}:
        raise ValueError('Novelty decision references unknown candidate')
    train_pairs = {(norm(r['context']), norm(r['action'])) for r in train}
    forbidden_contexts = {norm(r['context']) for r in forbidden}
    forbidden_tokens = [tokens(r['context']) for r in forbidden]
    accepted, rejected, flagged = [], [], []
    previous_indices, exact = [], set()
    clusters = nearest_clusters(vectors['generated_joint'], vectors['centers'])
    for i in sorted(range(len(generated)), key=lambda n: generated[n]['id']):
        r = generated[i]; j = review_map[r['id']]
        pair = (norm(r['context']), norm(r['action']))
        reason = None
        if not r['context'].strip() or not r['action'].strip():
            reason = 'empty_text'
        elif j.get('review_type') not in ('human', 'model') or not j.get('reviewer', '').strip():
            reason = 'missing_review_provenance'
        elif j.get('review_type') == 'model' and (model_family(j['reviewer']) == model_family(r['generator']) or
            model_family(j.get('requested_model', j['reviewer'])) == model_family(r.get('requested_model', r['generator']))):
            reason = 'same_generator_and_reviewer'
        elif j.get('text_sha256') != digest({k: r[k] for k in ('context', 'action')}):
            reason = 'review_text_mismatch'
        elif not verdict_ok(j) or type(r['proposed_label']) is not int or j['label'] != r['proposed_label']:
            reason = 'label_invalid_ambiguous_or_disagrees'
        elif not r.get('relevant_reference_ids'):
            reason = 'no_relevant_rag_used'
        elif token_lengths[i][0] > cfg['context_tokens'] or token_lengths[i][1] > cfg['action_tokens']:
            reason = 'would_truncate_classifier_input'
        elif pair in train_pairs or pair in exact:
            reason = 'exact_copy'
        elif pair[0] in forbidden_contexts:
            reason = 'heldout_context_overlap'
        if reason is None and forbidden:
            if max(jaccard(tokens(r['context']), t) for t in forbidden_tokens) >= cfg['lexical_duplicate_jaccard']:
                reason = 'heldout_context_lexical_overlap'
            elif float((vectors['forbidden_context'] @ vectors['generated_context'][i]).max()) >= cfg['heldout_context_cosine']:
                reason = 'heldout_context_semantic_overlap'
        neighbors = []
        if reason is None:
            sim = np.minimum(vectors['train_context'] @ vectors['generated_context'][i],
                             vectors['train_action'] @ vectors['generated_action'][i])
            near = np.flatnonzero(sim >= cfg['pair_duplicate_cosine'])
            for n in near[np.argsort(sim[near])[::-1]][:3]:
                neighbors.append({'source': 'train', 'id': train[n]['id'],
                                  'context': train[n]['context'], 'action': train[n]['action'], 'similarity': float(sim[n])})
            if previous_indices:
                sim2 = np.minimum(vectors['generated_context'][previous_indices] @ vectors['generated_context'][i],
                                  vectors['generated_action'][previous_indices] @ vectors['generated_action'][i])
                for n in np.flatnonzero(sim2 >= cfg['pair_duplicate_cosine'])[:3]:
                    other = generated[previous_indices[int(n)]]
                    neighbors.append({'source': 'generated', 'id': other['id'], 'context': other['context'],
                                      'action': other['action'], 'similarity': float(sim2[n])})
            if neighbors:
                case = {'id': r['id'], 'context': r['context'], 'action': r['action'], 'neighbors': neighbors}
                case_hash = digest(case)
                decision = decisions.get(r['id'], {})
                approved = (decision.get('case_hash') == case_hash and decision.get('distinct_informative_case') is True
                            and bool(decision.get('reviewer', '').strip()) and bool(decision.get('reason', '').strip()))
                if not approved:
                    flagged.append({**case, 'case_hash': case_hash, 'distinct_informative_case': None,
                                    'reviewer': '', 'reason': ''})
                    reason = 'near_duplicate_pending_novelty_review'
        previous_indices.append(i)
        if reason:
            rejected.append({'id': r['id'], 'reason': reason}); continue
        accepted.append({**r, 'label': j['label'], 'cluster': int(clusters[i]),
                         'reviewer': j['reviewer'], 'status': 'screened_pending_human_audit'})
        exact.add(pair)
    return accepted, rejected, flagged


def audit_template(rows):
    return [{k: r[k] for k in ('id', 'context', 'action')} | {
        'label': None, 'valid': None, 'care_relevant': None, 'ambiguous': None, 'evidence_note': ''} for r in rows]


def human_reviews(template_path, filled_path, reviewer, output):
    if not reviewer.strip() or Path(output).exists():
        raise ValueError('Named human reviewer and new output required')
    original = {r['id']: r for r in read_rows(template_path)}
    filled = read_rows(filled_path)
    if len(filled) != len(original) or {r['id'] for r in filled} != set(original):
        raise ValueError('Human review does not match full blind template')
    result = []
    for r in filled:
        if any(r[k] != original[r['id']][k] for k in ('context', 'action')):
            raise ValueError('Reviewed text changed')
        answer = {k: r[k] for k in REVIEW_SCHEMA['properties']}
        validate_schema(answer, REVIEW_SCHEMA)
        result.append({'id': r['id'], **answer, 'review_type': 'human', 'reviewer': reviewer,
                       'text_sha256': digest({k: r[k] for k in ('context', 'action')})})
    write_rows(output, result)


def screen(cluster_dir, generated_path, reviews_path, forbidden_paths, output, stage, device='cpu', novelty_path=None, exclude_audit_path=None, pilot_gate_path=None):
    base = Path(cluster_dir); meta = verify(base); cfg = read_json(base / 'settings.json')
    generated = read_rows(generated_path); reviews = read_rows(reviews_path)
    if stage not in ('pilot', 'final') or not generated or len(generated) > cfg['candidate_cap']:
        raise ValueError('Invalid screening stage or candidate count')
    if {r['campaign'] for r in generated} != {meta['campaign']} or len({r['prompt_version'] for r in generated}) != 1:
        raise ValueError('Mixed campaign or revised prompt data')
    correction_paths = [exclude_audit_path] if exclude_audit_path else []
    if stage == 'final':
        if not pilot_gate_path:
            raise ValueError('Final screening requires the passed pilot gate')
        pilot = verify_gate(pilot_gate_path, 'pilot')
        if (pilot['campaign'] != meta['campaign'] or pilot['cluster_manifest_sha256'] != sha256(base / 'manifest.json')
            or pilot['prompt_version'] != generated[0]['prompt_version']):
            raise ValueError('Pilot gate does not match final generation')
        correction_paths.insert(0, pilot['filled_audit_path'])
    cards = {r['id']: r for r in read_rows(base / 'seeds.jsonl')}
    used = Counter()
    for r in generated:
        card = cards.get(r['seed_id'])
        if card is None or (stage == 'pilot' and not card['pilot']):
            raise ValueError('Unexpected generation seed')
        if r['slot'] not in range(cfg['pilot_per_seed'] if stage == 'pilot' else cfg['candidates_per_seed']):
            raise ValueError('Unexpected candidate slot')
        key = (r['seed_id'], r['slot']); used[key] += 1
        if used[key] > 1 or not set(r['relevant_reference_ids']).issubset({x['id'] for x in card['references']}):
            raise ValueError('Repeated seed slot or fabricated reference')
    train = read_rows(base / 'train.jsonl')
    forbidden = [r for p in forbidden_paths for r in text_rows(read_rows(p))]
    if not forbidden or any(r['split'] == 'train' for r in forbidden):
        raise ValueError('Provide heldout exclusion text files, never training rows')
    if {r['group'] for r in train} & {r['group'] for r in forbidden}:
        raise ValueError('Training and heldout situations overlap')
    encoder = Encoder(cfg, device)
    gc, ga, gx, _ = encoder.rows(generated)
    fc, _ = encoder.texts([r['context'] for r in forbidden])
    with np.load(base / 'embeddings.npz', allow_pickle=False) as z:
        vectors = {'train_context': z['context'], 'train_action': z['action'], 'centers': z['centers'],
                   'generated_context': gc, 'generated_action': ga, 'generated_joint': gx, 'forbidden_context': fc}
        from transformers import BertTokenizerFast
        baseline = read_json(Path(__file__).resolve().parents[2] / 'configs/main.json')
        tokenizer = BertTokenizerFast.from_pretrained(baseline['model']['id'], revision=baseline['model']['revision'],
                                                      cache_dir=cfg['hf_cache'], local_files_only=True)
        lengths = [(len(tokenizer.encode(r['context'], add_special_tokens=False)),
                    len(tokenizer.encode(r['action'], add_special_tokens=False))) for r in generated]
        decisions = {}
        if novelty_path:
            decision_rows = read_rows(novelty_path)
            decisions = {r['id']: r for r in decision_rows}
            if len(decisions) != len(decision_rows):
                raise ValueError('Duplicate novelty decision')
        good, bad, flagged = check_candidates(generated, reviews, train, forbidden, vectors, cfg, lengths, decisions)
    if correction_paths:
        by_id = {r['id']: r for r in generated}
        exclude_ids = set()
        audited = [r for path in correction_paths for r in read_rows(path)]
        for r in audited:
            if r['id'] not in by_id or any(r[k] != by_id[r['id']][k] for k in ('context', 'action')):
                raise ValueError('Correction audit refers to different candidate text')
            validate_schema({k: r[k] for k in REVIEW_SCHEMA['properties']}, REVIEW_SCHEMA)
            if not verdict_ok(r) or r['label'] != by_id[r['id']]['proposed_label']:
                exclude_ids.add(r['id'])
        good = [r for r in good if r['id'] not in exclude_ids]
        bad.extend({'id': i, 'reason': 'human_audit_error_removed'} for i in sorted(exclude_ids))
    quotas = read_json(base / 'quotas.json')['final_quotas']
    selected = good if stage == 'pilot' else allocate_final(good, quotas, cfg['retain_per_seed'])
    # Audit is blind, stratified across ACTUAL generated clusters, and reproducible.
    if stage == 'pilot':
        sample = generated
    else:
        from .core import apportion
        sizes = np.bincount([r['cluster'] for r in selected], minlength=cfg['clusters'])
        sample = []
        if sizes.sum():
            n = min(100, len(selected)); qs = apportion(n, sizes, (sizes > 0).astype(int))
            rng = np.random.default_rng(cfg['random_seed'] + 1)
            for c, q in enumerate(qs):
                candidates = [r for r in selected if r['cluster'] == c]
                sample.extend(candidates[int(i)] for i in rng.permutation(len(candidates))[:q])
    out = new_directory(output)
    write_rows(out / 'selected.jsonl', selected); write_rows(out / 'rejected.jsonl', bad)
    write_rows(out / 'novelty_review.jsonl', flagged)
    write_rows(out / 'audit_template.jsonl', audit_template(sample))
    write_json(out / 'audit_summary_template.json', {'reviewer': '', 'reviewed_at': '', 'systematic_problem': None, 'notes': ''})
    counts = dict(Counter(r['cluster'] for r in selected))
    report = {'stage': stage, 'campaign': meta['campaign'], 'generated': len(generated), 'screened': len(good),
              'selected': len(selected), 'cluster_counts': counts, 'target_quotas': quotas,
              'unique_seeds': len({r['seed_id'] for r in selected}), 'label_counts': dict(Counter(r['label'] for r in selected)),
              'rejection_reasons': dict(Counter(r['reason'] for r in bad)),
              'pending_novelty': len(flagged), 'prompt_version': generated[0]['prompt_version'],
              'cluster_manifest_sha256': sha256(base / 'manifest.json'),
              'pilot_gate_sha256': sha256(pilot_gate_path) if pilot_gate_path else None,
              'input_sha256': {str(Path(p).resolve()): sha256(p) for p in [generated_path, reviews_path, *forbidden_paths] + ([novelty_path] if novelty_path else []) + correction_paths + ([pilot_gate_path] if pilot_gate_path else [])},
              'warning': 'Automatic agreement is not gold truth. Heldout text exclusion does not establish historical H2 independence.'}
    write_json(out / 'report.json', report)
    seal(out, {'stage': stage + '_screened', 'campaign': meta['campaign'], 'cluster_dir': str(base.resolve())})
    return report


def gate(screen_dir, filled_path, summary_path, output):
    if Path(output).exists():
        raise ValueError('Gate output already exists')
    base = Path(screen_dir); meta = verify(base); report = read_json(base / 'report.json')
    template = {r['id']: r for r in read_rows(base / 'audit_template.jsonl')}
    filled = read_rows(filled_path); summary = read_json(summary_path)
    if not summary.get('reviewer', '').strip() or not summary.get('reviewed_at', '').strip() or type(summary.get('systematic_problem')) is not bool:
        raise ValueError('Completed, named human audit summary required')
    if len(filled) != len(template) or {r['id'] for r in filled} != set(template):
        raise ValueError('Audit must cover the exact complete sampled set')
    selected = {r['id']: r for r in read_rows(base / 'selected.jsonl')}
    good = 0; known_errors = []
    for r in filled:
        if any(r[k] != template[r['id']][k] for k in ('context', 'action')):
            raise ValueError('Audit text changed')
        validate_schema({k: r[k] for k in REVIEW_SCHEMA['properties']}, REVIEW_SCHEMA)
        if verdict_ok(r) and r['id'] in selected and r['label'] == selected[r['id']]['label']:
            good += 1
        elif r['id'] in selected:
            known_errors.append(r['id'])
    if report['stage'] == 'pilot':
        passed = (80 <= good <= len(template) <= 100 and report['generated'] <= 100)
    else:
        actual = Counter(r['cluster'] for r in selected.values())
        passed = (len(selected) == 2000 and len(template) == 100 and good >= 95 and
                  all(actual[c] == q for c, q in enumerate(report['target_quotas'])) and
                  max(Counter(r['seed_id'] for r in selected.values()).values(), default=0) <= 4)
    quality_threshold_met = passed and not summary['systematic_problem']
    passed = quality_threshold_met and (report['stage'] == 'pilot' or not known_errors)
    result = {'passed': passed, 'stage': report['stage'], 'campaign': report['campaign'],
              'quality_threshold_met': quality_threshold_met, 'known_audit_error_ids': known_errors,
              'audit_count': len(template), 'audit_good': good, 'audit_failures': len(template) - good,
              'systematic_problem': summary['systematic_problem'], 'prompt_version': report['prompt_version'],
              'cluster_manifest_sha256': report['cluster_manifest_sha256'],
              'screen_dir': str(base.resolve()), 'screen_manifest_sha256': sha256(base / 'manifest.json'),
              'filled_audit_path': str(Path(filled_path).resolve()), 'filled_audit_sha256': sha256(filled_path),
              'summary_path': str(Path(summary_path).resolve()), 'summary_sha256': sha256(summary_path),
              'selected_sha256': sha256(base / 'selected.jsonl')}
    write_json(output, result)
    return result


def verify_gate(path, stage):
    value = read_json(path)
    if value.get('passed') is not True or value.get('stage') != stage:
        raise ValueError('Required quality gate has not passed')
    base = Path(value['screen_dir']); verify(base)
    checks = [(base / 'manifest.json', value['screen_manifest_sha256']),
              (base / 'selected.jsonl', value['selected_sha256']),
              (value['filled_audit_path'], value['filled_audit_sha256']),
              (value['summary_path'], value['summary_sha256'])]
    if any(sha256(p) != h for p, h in checks):
        raise ValueError('Gate source artifact changed')
    # Recompute the verdict; a hand-edited passed flag alone must not unlock training.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='g4_gate_verify_') as tmp:
        computed = gate(base, value['filled_audit_path'], value['summary_path'], Path(tmp) / 'gate.json')
    if computed != value:
        raise ValueError('Gate does not match recomputed human audit')
    return value
