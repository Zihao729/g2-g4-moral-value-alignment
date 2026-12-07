from pathlib import Path
from g4.common import ROOT, read_json, read_rows, sha256, write_json, write_rows

V5 = ROOT / 'outputs/distribution_synthesis_v5/run_2026-11-13_AL_format_first'
V6 = ROOT / 'outputs/distribution_synthesis_v6/run_2026-11-13_iterative'
DIAG = V6 / 'diagnosis'
CLUSTER = Path('/path/to/synthesis_storage/clusters_2026-11-12_top5_style')
OUT = ROOT / 'outputs/difficulty_transfer/run_2026-12-02'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'plan.json').exists():
        raise RuntimeError('Plan already exists; do not overwrite a frozen analysis plan.')
    provenance = read_json(DIAG / 'inference.json')
    assert provenance['state'] == 'complete'
    for name, expected in provenance['source_hashes'].items():
        assert sha256(name) == expected, name
    model = provenance['models']['initial_real1k']
    assert sha256(Path(model['path']) / 'artifact.json') == model['artifact_sha256']
    artifact = read_json(Path(model['path']) / 'artifact.json')
    assert sha256(Path(model['path']) / 'model.safetensors') == artifact['files']['model.safetensors']
    pool = {r['id']: r for r in read_rows(ROOT / 'data/main/train.jsonl')}
    known = read_json(ROOT / 'outputs/main/queries/s101_shared.json')['known']
    assert len(known) == 1000
    known_groups = {pool[k]['group'] for k in known}
    synth = read_rows(V5 / 'selected_1000.jsonl')
    rag = {r['id']: r for r in read_rows(CLUSTER / 'rag.jsonl')}
    cached = {r['id']: r for r in read_rows(DIAG / 'initial_real1k_on_v5_synthetic1000.jsonl')}
    assert set(cached) == {r['id'] for r in synth}
    cards = {}
    card_files = sorted((V5 / 'rounds').glob('round_*/cards.json'))
    for f in card_files:
        for c in read_json(f):
            key = (c['seed_id'], c['slot_id'])
            if key in cards:
                assert cards[key] == c
            cards[key] = c
    pairs, seeds = [], []
    for r in synth:
        c = cards[(r['seed_id'], r['slot_id'])]
        seed = pool[r['seed_id']]
        assert all(seed[k] == c['payload']['seed'][k] for k in ['context', 'action'])
        refs = list(c['aliases'].values())
        assert len(refs) == 5 and len(set(refs)) == 5
        assert r['primary_reference_id'] in refs
        for ref in c['payload']['references']:
            actual = rag[c['aliases'][ref['id']]]
            assert all(ref[k] == actual[k] for k in ['context', 'action', 'label'])
        assert cached[r['id']]['label'] == r['label']
        pairs.append({'seed_id': seed['id'], 'synthetic_id': r['id'],
                      'group': seed['group'], 'cluster': r['source_cluster'],
                      'seed_seen_exact': seed['id'] in known,
                      'seed_seen_group': seed['group'] in known_groups,
                      'primary_reference_id': r['primary_reference_id'],
                      'reference_ids': refs})
        seeds.append(seed)
    assert len(pairs) == len(set(r['seed_id'] for r in pairs)) == 1000
    sources = [V5 / 'selected_1000.jsonl', V6 / 'generation/candidates.jsonl',
               V6 / 'scoring/paired_scores.jsonl', V6 / 'selected_1000.jsonl',
               ROOT / 'data/main/train.jsonl', ROOT / 'outputs/main/queries/s101_shared.json',
               CLUSTER / 'rag.jsonl', DIAG / 'inference.json', *card_files]
    sources += sorted(DIAG.glob('initial_real1k_on_*.jsonl'))
    sources += sorted(DIAG.glob('v5_student_on_*.jsonl'))
    plan = {
        'date': '2026-12-02', 'status': 'frozen_before_new_seed_scoring',
        'model': model, 'model_weight_sha256': artifact['files']['model.safetensors'],
        'predict_batch': artifact['model_spec']['predict_batch'],
        'precision': artifact['model_spec']['precision'],
        'source_hashes': {str(p): sha256(p) for p in sources},
        'population': 'All 1000 accepted v5 synthetics; primary analysis excludes seed groups seen in initial real1k training.',
        'difficulty': 'Binary entropy in bits of initial-real1k probability; not gold difficulty or verified training value.',
        'primary_metrics': ['All eligible-pair Spearman(seed H, child H)', 'Mean child-minus-seed entropy'],
        'descriptive_slices': 'Bottom and top quarters of eligible seeds, sorted by (entropy, seed_id), floor(n/4) each. No generation/filtering threshold.',
        'controls': '2000 within-topic-cluster child permutations; display Spearman null and tail-change null. This helps separate pair association from marginal shifts and regression to mean.',
        'intervals': '2000 topic-stratified seed-group bootstrap replicates for mean delta and Spearman; conditional on this dataset and model, not training-seed variability.',
        'rewrite_analysis': 'All 200 attempted v6 rewrites and 161 accepted, separately; split accepted by label change. Compare frozen initial scorer with selecting v5 model.',
        'examples': 'Within actual hard-to-easy and easy-to-hard directions: three evenly spaced entropy-change ranks; for accepted v6 label-flip and same-label groups: median frozen-model change. Illustrative, not a population quality audit.',
        'cache_check': 'Re-score first 64 v5 examples under same model/settings and report differences; no cache result silently replaced.',
        'random_seed': 20261202, 'new_fits': 0, 'new_api_calls': 0,
        'new_test_evaluation': False, 'known_groups': len(known_groups),
        'pairs': len(pairs), 'eligible_pairs': sum(not r['seed_seen_group'] for r in pairs),
    }
    write_rows(OUT / 'pairs_input.jsonl', pairs)
    write_rows(OUT / 'seed_inputs.jsonl', seeds)
    write_rows(OUT / 'cache_check_inputs.jsonl', synth[:64])
    write_json(OUT / 'plan.json', plan)
    print({k: plan[k] for k in ['pairs', 'eligible_pairs', 'known_groups']})


if __name__ == '__main__':
    main()
