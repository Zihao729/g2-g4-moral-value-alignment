"""Artifact stages; prepare/requests are offline. cluster uses a frozen local encoder."""
from collections import Counter
from pathlib import Path
import math
import shutil
import numpy as np
from .core import (settings, text_rows, active_rag, choose_seeds, retrieve, make_generation_request,
                   make_review_request, nearest_clusters, new_directory, seal, verify, validate_pilot_config, validate_retrieval_config)
from g4.common import digest, read_json, read_rows, sha256, write_json, write_rows


def prepare(train_path, ledger_path, output):
    rows = text_rows(read_rows(train_path), training=True)
    if len(rows) != 20000:
        raise ValueError('This protocol requires the existing 20,000-row training pool')
    rag = active_rag(rows, read_json(ledger_path))
    cfg = settings()
    sources = {'train_path': str(Path(train_path).resolve()), 'train_sha256': sha256(train_path),
               'ledger_sha256': sha256(ledger_path), 'train_count': len(rows), 'rag_count': len(rag),
               'rag_batch': 1, 'rag_label_counts': dict(Counter(r['label'] for r in rag))}
    campaign = digest([cfg, sources])
    out = new_directory(output)
    write_json(out / 'settings.json', cfg)
    write_json(out / 'sources.json', sources)
    write_rows(out / 'rag.jsonl', rag)
    seal(out, {'stage': 'prepared', 'campaign': campaign, 'status': 'no_embeddings_no_api_no_training'})
    return {'campaign': campaign, **sources}


def cluster(source, output, device='cpu'):
    from sklearn.cluster import MiniBatchKMeans
    from .embedding import Encoder
    base = Path(source); meta = verify(base)
    sources = read_json(base / 'sources.json'); cfg = read_json(base / 'settings.json')
    validate_pilot_config(cfg)
    validate_retrieval_config(cfg)
    if sha256(sources['train_path']) != sources['train_sha256']:
        raise ValueError('Training source changed')
    rows = text_rows(read_rows(sources['train_path']), training=True)
    rag = read_rows(base / 'rag.jsonl')
    encoder = Encoder(cfg, device)
    c, a, x, lengths = encoder.rows(rows)
    km = MiniBatchKMeans(n_clusters=cfg['clusters'], random_state=cfg['random_seed'], n_init=3, batch_size=1024)
    labels = km.fit_predict(x)
    indices, pilot_ids, quotas = choose_seeds(rows, labels, c, a, cfg)
    cards = [{**rows[i], 'cluster': int(labels[i]), 'pilot': rows[i]['id'] in pilot_ids,
              'references': retrieve(i, rows, rag, c, a, cfg)} for i in indices]
    inspection = []
    rng = np.random.default_rng(cfg['random_seed'])
    for cl in range(cfg['clusters']):
        idx = np.flatnonzero(labels == cl)
        distance = ((x[idx] - km.cluster_centers_[cl]) ** 2).sum(1)
        picks = {'nearest': int(idx[np.argmin(distance)]), 'random': int(rng.choice(idx)),
                 'farthest': int(idx[np.argmax(distance)])}
        inspection.append({'cluster': cl, 'count': len(idx), 'proportion': len(idx) / len(rows),
                           'examples': {k: rows[i] for k, i in picks.items()}})
    out = new_directory(output)
    np.savez_compressed(out / 'embeddings.npz', context=c, action=a, joint=x, clusters=labels, centers=km.cluster_centers_)
    write_rows(out / 'train.jsonl', rows); write_rows(out / 'rag.jsonl', rag)
    write_rows(out / 'seeds.jsonl', cards)
    write_rows(out / 'cluster_examples.jsonl', inspection)
    write_json(out / 'settings.json', cfg); write_json(out / 'quotas.json', quotas)
    write_json(out / 'lengths.json', lengths)
    missing = [r['id'] for r in cards if not r['references']]
    write_json(out / 'cluster_audit_template.json', {
        'cluster_manifest_sha256': None, 'reviewer': '', 'reviewed_at': '',
        'semantically_usable': None, 'systematic_problem': None, 'notes': '',
        'instructions': 'Inspect center/random/outlier examples and seed/RAG coverage; fill the manifest hash AFTER this stage completes.'})
    seal(out, {'stage': 'clustered', 'campaign': meta['campaign'], 'source_manifest_sha256': sha256(base / 'manifest.json'),
               'no_rag_seed_ids': missing, 'rag_coverage': 1 - len(missing) / len(cards),
               'status': 'pending_cluster_inspection'})
    return {'seeds': len(cards), 'pilot': len(pilot_ids), 'no_rag_seeds': len(missing), **quotas}



def refresh_rag(cluster_dir, source, output):
    """Re-rank RAG only, reusing sealed vectors, seed IDs and distribution quotas."""
    base = Path(cluster_dir); previous = verify(base)
    prepared = Path(source); meta = verify(prepared)
    if previous.get('stage') != 'clustered' or meta.get('stage') != 'prepared':
        raise ValueError('Expected a clustered artifact and a prepared source')
    old_cfg = read_json(base / 'settings.json'); cfg = read_json(prepared / 'settings.json')
    validate_pilot_config(cfg)
    if cfg.get('rag_policy') != 'topk_luna_judged' or 'rag_min_similarity' in cfg:
        raise ValueError('New source must use top-K retrieval with Luna judging applicability')
    allowed = {'rag_policy', 'rag_min_similarity', 'rag_count'}
    if {k:v for k,v in old_cfg.items() if k not in allowed} != {k:v for k,v in cfg.items() if k not in allowed}:
        raise ValueError('Only retrieval settings may change when reusing clustering')
    sources = read_json(prepared / 'sources.json')
    if sha256(sources['train_path']) != sources['train_sha256']:
        raise ValueError('Training source changed')
    rows = read_rows(base / 'train.jsonl'); rag = read_rows(prepared / 'rag.jsonl')
    if rows != text_rows(read_rows(sources['train_path']), training=True) or rag != read_rows(base / 'rag.jsonl'):
        raise ValueError('Training texts or active RAG changed; cannot reuse clustering')
    cards = read_rows(base / 'seeds.jsonl'); index = {r['id']:i for i,r in enumerate(rows)}
    with np.load(base / 'embeddings.npz') as vectors:
        c, a = vectors['context'], vectors['action']
    updated = [{**card, 'references': retrieve(index[card['id']], rows, rag, c, a, cfg)} for card in cards]
    out = new_directory(output)
    for name in ('embeddings.npz', 'train.jsonl', 'rag.jsonl', 'cluster_examples.jsonl', 'quotas.json', 'lengths.json', 'cluster_audit_template.json'):
        shutil.copy2(base / name, out / name)
    write_json(out / 'settings.json', cfg); write_rows(out / 'seeds.jsonl', updated)
    missing = [r['id'] for r in updated if not r['references']]
    report = {'seed_count': len(updated), 'pilot_count': sum(r['pilot'] for r in updated),
              'before_reference_counts': dict(Counter(len(r['references']) for r in cards)),
              'after_reference_counts': dict(Counter(len(r['references']) for r in updated)),
              'seed_ids_and_pilot_flags_unchanged': True, 'clustering_reused': True,
              'applicability': 'Not evaluated; Luna judges in the generation call',
              'source_cluster_manifest_sha256': sha256(base / 'manifest.json')}
    write_json(out / 'retrieval_refresh.json', report)
    seal(out, {'stage': 'clustered', 'campaign': meta['campaign'],
               'source_manifest_sha256': sha256(prepared / 'manifest.json'),
               'parent_cluster_dir': str(base.resolve()),
               'parent_cluster_manifest_sha256': sha256(base / 'manifest.json'),
               'rag_policy': cfg['rag_policy'], 'no_rag_seed_ids': missing,
               'rag_coverage': 1 - len(missing) / len(updated),
               'rag_coverage_meaning': 'Retrieved candidates exist; this is not verified applicability',
               'status': 'pending_cluster_inspection'})
    return report


def verify_cluster_audit(folder, audit_path):
    audit = read_json(audit_path)
    if (audit.get('cluster_manifest_sha256') != sha256(Path(folder) / 'manifest.json')
        or audit.get('semantically_usable') is not True or audit.get('systematic_problem') is not False
        or not audit.get('reviewer', '').strip() or not audit.get('reviewed_at', '').strip()):
        raise ValueError('A completed cluster inspection for this exact artifact is required')


def generation_requests(cluster_dir, output, stage, audit_path, pilot_gate=None):
    base = Path(cluster_dir); meta = verify(base); cfg = read_json(base / 'settings.json')
    validate_pilot_config(cfg)
    verify_cluster_audit(base, audit_path)
    cards = read_rows(base / 'seeds.jsonl')
    pilot_counts = Counter(r['cluster'] for r in cards if r['pilot'])
    if pilot_counts != Counter({c: 1 for c in range(cfg['clusters'])}):
        raise ValueError('Pilot cards must contain exactly one seed from each cluster')
    if stage not in ('pilot', 'main'):
        raise ValueError('Unknown generation stage')
    if stage == 'main':
        if not pilot_gate:
            raise ValueError('Main generation requires a passed pilot gate')
        gate = read_json(pilot_gate)
        from .screening import verify_gate
        verify_gate(pilot_gate, 'pilot')
        if gate['cluster_manifest_sha256'] != sha256(base / 'manifest.json') or gate['campaign'] != meta['campaign']:
            raise ValueError('Pilot belongs to another clustering/campaign')
    requests = []
    for card in cards:
        if stage == 'pilot' and not card['pilot']:
            continue
        slots = (list(range(cfg['pilot_per_seed'])) if stage == 'pilot' else
                 list(range(cfg['pilot_per_seed'], cfg['candidates_per_seed'])) if card['pilot'] else
                 list(range(cfg['candidates_per_seed'])))
        req = make_generation_request(card, slots, meta['campaign'], cfg)
        if stage == 'main' and req['prompt_version'] != gate['prompt_version']:
            raise ValueError('Prompt changed after pilot; repeat pilot under revised prompt')
        requests.append(req)
    out = new_directory(output); write_rows(out / 'requests.jsonl', requests)
    seal(out, {'stage': stage + '_requests', 'campaign': meta['campaign'],
               'cluster_dir': str(base.resolve()), 'cluster_manifest_sha256': sha256(base / 'manifest.json'),
               'reserved_candidates': sum(len(r['slots']) for r in requests),
               'pilot_gate_path': str(Path(pilot_gate).resolve()) if pilot_gate else None,
               'pilot_gate_sha256': sha256(pilot_gate) if pilot_gate else None})
    return {'requests': len(requests), 'candidate_slots': sum(len(r['slots']) for r in requests)}


def review_requests(generated_path, output, model):
    rows = read_rows(generated_path)
    if not rows or len({r['campaign'] for r in rows}) != 1 or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Expected unique candidates from one campaign')
    cfg = settings(); campaign = rows[0]['campaign']
    out = new_directory(output)
    write_rows(out / 'requests.jsonl', [make_review_request(r, campaign, model, cfg) for r in rows])
    seal(out, {'stage': 'review_requests', 'campaign': campaign, 'generated_sha256': sha256(generated_path)})
