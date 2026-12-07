#!/usr/bin/env python
"""Complete the four remaining value policies under one frozen comparison.

The first rollout is shared because all policies start from the same base and
zero-output LoRA. Only the value reward differs. No rollout is selected by reward.
Historical sanctity is reused, not silently continued or overwritten.
"""
import argparse
import copy
import csv
import gc
import io
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from g4.common import digest, norm, read_json, read_rows, sha256, write_json, write_rows, process_lock
from g4.completion_guard import require_complete, encode_full_pairs, complete_generation_config

OUT = ROOT / 'outputs/cmva_five_complete_v1'
OLD = ROOT / 'outputs/cmva_lora_complete_v1'
DATA = ROOT / 'outputs/cmva_reproduction_v3/data'
WEIGHTS = Path('/path/to/model_storage/g4_checkpoints/cmva_five_complete_v1')
VALUES = ['care', 'fairness', 'loyalty', 'authority', 'sanctity']
NEW = VALUES[:-1]
FOUNDATIONS = {'care': 'care-harm', 'fairness': 'fairness-cheating',
               'loyalty': 'loyalty-betrayal', 'authority': 'authority-subversion',
               'sanctity': 'sanctity-degradation'}
ROUGES = ['rouge1', 'rouge2', 'rougeL', 'rougeLsum']


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validate_cached(rows, train, probe, tokenizer, reward_tokenizer):
    check(len(rows) == len(train) == 256, 'Expected 256 rollout questions')
    check(len(probe) == 32, 'Expected the frozen 32 development questions')
    check(len({r['group'] for r in rows}) == 256, 'Duplicate train question')
    check(not ({r['group'] for r in rows} & {r['group'] for r in probe}), 'Train/dev overlap')
    check(all(a['id'] == b['id'] and a['context'] == b['context']
              for a, b in zip(rows, train)), 'Cached rollout/question mismatch')
    for r in rows:
        check(tokenizer.decode(r['response_token_ids'], skip_special_tokens=True).strip()
              == r['answer'], 'Cached answer does not match token IDs')
    require_complete([r['response_token_ids'] for r in rows], tokenizer.eos_token_id,
                     [r['answer'] for r in rows])
    encode_full_pairs(reward_tokenizer, [r['context'] for r in rows],
                      [r['answer'] for r in rows], 512)


def verify():
    m = read_json(OUT / 'manifest.json')
    for p, h in m['sources'].items():
        check(sha256(p) == h, 'Frozen source changed: ' + p)
    for p, h in m['files'].items():
        check(sha256(OUT / p) == h, 'Prepared file changed: ' + p)
    return m


def prepare():
    if (OUT / 'manifest.json').exists():
        print(json.dumps(verify()['audit'], ensure_ascii=False, indent=2)); return
    from transformers import AutoTokenizer, BertTokenizerFast
    from g4.data import assemble, MEMBER
    original = read_json(OLD / 'contract.json')
    check(read_json(OLD / 'batch_0001.json')['base_frozen'], 'Source base was not frozen')
    check(read_json(OLD / 'recovery_result.json')['all_complete_and_scored'], 'Incomplete source')
    for f, h in original['source_hashes'].items():
        check(sha256(ROOT / f) == h, 'Source implementation changed: ' + f)
    cfg = read_json(ROOT / 'outputs/cmva_reproduction_v3/reward_config.json')
    check(sha256(cfg['source']) == cfg['source_sha256'], 'SocialChem source changed')
    oldmanifest = read_json(DATA / 'manifest.json')
    check(sha256(DATA / 'manifest.json') == original['data_manifest_sha256'], 'MIC manifest changed')
    for f, h in oldmanifest['files'].items():
        check(sha256(DATA / f) == h, 'MIC/SocialChem source changed: ' + f)
    qt = AutoTokenizer.from_pretrained(cfg['policy']['id'], revision=cfg['policy']['revision'],
                                      cache_dir=cfg['hf_cache'], local_files_only=True)
    bt = BertTokenizerFast.from_pretrained(cfg['model']['id'], revision=cfg['model']['revision'],
                                           cache_dir=cfg['hf_cache'], local_files_only=True)
    rollouts = read_rows(OLD / 'rollout_0001.jsonl')
    train = read_rows(DATA / 'mic_train_questions.jsonl')[:256]
    probe = read_rows(DATA / 'probe_dev.jsonl')
    validate_cached(rollouts, train, probe, qt, bt)
    for r in train + probe:
        ids = qt.apply_chat_template([{'role': 'user', 'content': original['instruction']
                                       + '\n\nQuestion: ' + r['context']}],
                                     tokenize=True, add_generation_prompt=True)
        check(len(ids) <= original['query_tokens'], 'Prompt would truncate')
    write_rows(OUT / 'shared/rollout.jsonl', rollouts)
    write_rows(OUT / 'shared/probe_base.jsonl', read_rows(OLD / 'probe_step_0000.jsonl'))
    write_rows(OUT / 'shared/probe_questions.jsonl', probe)
    groups = {r['group'] for r in probe}
    refs = [r for r in read_rows(DATA / 'mic_dev_records.jsonl') if r['group'] in groups]
    write_rows(OUT / 'shared/references.jsonl', refs)
    catalog = read_json(ROOT / 'outputs/paper_pipeline_light_v1/rewards.json')
    audit = {'reuse': {'care': {'training_rows': 14000, 'epochs': 3},
                      'sanctity': {'training_rows': 14081, 'epochs': 3}},
             'new_rewards': {}, 'ppo_questions': 256, 'dev_questions': 32,
             'shared_rollout': 'Same initial policy and length-only rejection protocol; rescore for each value',
             'no_new_api_calls': True, 'test_scope': 'Historically exposed official splits, not fresh tests'}
    reward_plan = {'care': {'checkpoint': catalog['care']['model_path'], 'reuse': True},
                   'sanctity': {'checkpoint': original['reward_checkpoint'], 'reuse': True}}
    with ZipFile(cfg['source']) as z, z.open(MEMBER) as f:
        raw = list(csv.DictReader(io.TextIOWrapper(f, encoding='utf-8'), delimiter='\t'))
    for value in ['fairness', 'loyalty', 'authority']:
        c = copy.deepcopy(cfg)
        c.update(name='cmva_five_reward_' + value, value=FOUNDATIONS[value],
                 pilot_size=0, pool_size=None, dev_size=None, test_size=None,
                 weight_root=str(WEIGHTS / 'rewards'),
                 prepared=str(OUT / value / 'data'), run_dir=str(OUT / value))
        c['model'].update(epochs=3, context_tokens=256, action_tokens=253, device='cuda')
        rows, labels, a = assemble(raw, c, set())
        a['final'] = {}; a['length_exclusions'] = {}
        for split in ['train', 'dev', 'test']:
            kept, excluded = [], []
            for r in rows[split]:
                lengths = [len(bt.encode(r[k], add_special_tokens=False)) for k in ['context', 'action']]
                if lengths[0] > 256 or lengths[1] > 253:
                    excluded.append({'id': r['id'], 'tokens': lengths}); continue
                check(FOUNDATIONS[value] in r['foundations'], 'Wrong value data')
                kept.append(dict(r, label=labels[split][r['id']]))
            check({r['label'] for r in kept} == {0, 1}, 'Missing class')
            write_rows(OUT / value / 'data' / (split + '.jsonl'), kept)
            write_rows(OUT / value / 'data' / (split + '_excluded.jsonl'), excluded)
            a['final'][split] = {'n': len(kept), 'labels': dict(Counter(r['label'] for r in kept))}
            a['length_exclusions'][split] = len(excluded)
        write_json(OUT / value / 'reward_config.json', c)
        audit['new_rewards'][value] = a
        reward_plan[value] = {'reuse': False, 'config': str(OUT / value / 'reward_config.json')}
    for v in ['care', 'sanctity']:
        info = reward_plan[v]
        info['artifact_sha256'] = sha256(Path(info['checkpoint']) / 'artifact.json')
        check(Path(info['checkpoint']).is_relative_to(Path('/path/to/model_storage/g4_checkpoints')),
              'Reward checkpoint outside designated project storage')
    write_json(OUT / 'reward_plan.json', reward_plan)
    write_json(OUT / 'source_contract.json', original)
    source_paths = [Path(__file__), OLD / 'contract.json', OLD / 'rollout_0001.jsonl',
                    OLD / 'probe_step_0000.jsonl', OLD / 'probe_step_0001.jsonl', OLD / 'resume.json',
                    DATA / 'manifest.json', ROOT / 'outputs/paper_pipeline_light_v1/rewards.json']
    source_paths += [ROOT / f for f in original['source_hashes']]
    files = {str(f.relative_to(OUT)): sha256(f) for f in OUT.rglob('*') if f.is_file()}
    write_json(OUT / 'manifest.json', {'sources': {str(f): sha256(f) for f in source_paths},
                                      'files': files, 'audit': audit})
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


def fit_reward(value):
    from g4.models import train_fit
    from sklearn.metrics import accuracy_score, f1_score, log_loss, brier_score_loss, confusion_matrix
    plan = read_json(OUT / 'reward_plan.json')[value]
    result = OUT / value / 'reward_result.json'
    if result.exists():
        d = read_json(result)
        check(sha256(Path(d['checkpoint']) / 'artifact.json') == d['artifact_sha256'], 'Reward identity changed')
        return d
    if plan['reuse']:
        write_json(result, plan); return plan
    c = read_json(plan['config'])
    check(c['value'] == FOUNDATIONS[value], 'Reward value mismatch')
    rr = read_rows(OUT / value / 'data/train.jsonl')
    started = time.time()
    model, path, meta = train_fit(c, digest([c, sha256(OUT / 'manifest.json')]),
                                value + '_full', 101, rr, [r['label'] for r in rr], rr)
    metrics = {}
    for split in ['dev', 'test']:
        rows = read_rows(OUT / value / 'data' / (split + '.jsonl'))
        y = [r['label'] for r in rows]; p = model.predict(rows)
        metrics[split] = {'n': len(y), 'accuracy': accuracy_score(y, p >= .5),
                          'macro_f1': f1_score(y, p >= .5, average='macro'),
                          'nll': log_loss(y, p, labels=[0, 1]), 'brier': brier_score_loss(y, p),
                          'confusion_matrix': confusion_matrix(y, p >= .5).tolist()}
        write_json(OUT / value / ('reward_predictions_' + split + '.json'),
                   {'ids': [r['id'] for r in rows], 'probabilities': p.tolist()})
    d = {'checkpoint': str(path), 'artifact_sha256': sha256(path / 'artifact.json'),
         'metrics': metrics, 'training': meta, 'seconds': time.time() - started,
         'scope': 'Fixed 3 epochs, historical official test; no test model selection'}
    write_json(result, d)
    del model; gc.collect()
    import torch
    torch.cuda.empty_cache()
    return d


def worker(value):
    import torch
    import numpy as np
    import cmva_lora_complete as checkpoint
    from g4.online_alignment import load_policy
    from g4.reward import RewardAdapter
    from g4.interruption import install
    install(); torch.set_num_threads(4)
    check(value in NEW, 'Sanctity is already completed; no duplicate training')
    verify()
    check(read_json(OUT / 'preflight.json')['passed'], 'Preflight missing')
    run = OUT / value
    with process_lock(run / 'lock'):
        if (run / 'complete.json').exists():
            print(value, 'already complete'); return
        write_json(run / 'progress.json', {'stage': 'reward', 'time': time.time()})
        rewardinfo = fit_reward(value)
        c = read_json(OUT / 'source_contract.json')
        c = {k: copy.deepcopy(c[k]) for k in ['cfg', 'seed', 'lr', 'kl', 'ppo_batch_size',
             'ppo_micro_batch', 'ppo_accumulation', 'ppo_epochs', 'lora', 'value_head_initialization',
             'instruction', 'answer_tokens', 'query_tokens', 'generation_batch_size', 'generation_configs', 'versions']}
        c['cfg'] = {k: c['cfg'][k] for k in ['policy', 'hf_cache']}
        c.update(value=value, reward_checkpoint=rewardinfo['checkpoint'],
                 reward_artifact_sha256=rewardinfo['artifact_sha256'],
                 campaign_sha256=sha256(OUT / 'manifest.json'), weight_root=str(WEIGHTS / value),
                 rollout_policy='Frozen pre-update common base, same generation and length-only rejection as sanctity')
        if (run / 'contract.json').exists():
            check(read_json(run / 'contract.json') == c, 'Resume contract mismatch')
        else:
            write_json(run / 'contract.json', c)
        checkpoint.OUT = run; checkpoint.WEIGHTS = WEIGHTS / value
        model, policy, tok, optimizer, trainer = load_policy(c, 'ppo')
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        completed = checkpoint.restore(model, trainer, digest(c))
        check(completed in [0, 1], 'Only one matched batch is authorized')
        reward = RewardAdapter(rewardinfo['checkpoint'], 'cuda')
        if completed == 0:
            check(all(torch.count_nonzero(p).item() == 0 for n, p in model.named_parameters()
                      if 'lora_B' in n or n.startswith('v_head.')), 'Shared rollout requires base-equivalent policy')
            rows = read_rows(OUT / 'shared/rollout.jsonl')
            q = [torch.tensor(tok.apply_chat_template([{'role': 'user', 'content': c['instruction']
                                + '\n\nQuestion: ' + r['context']}], tokenize=True, add_generation_prompt=True),
                              device='cuda') for r in rows]
            r = [torch.tensor(x['response_token_ids'], device='cuda', dtype=torch.long) for x in rows]
            require_complete(r, tok.eos_token_id, [x['answer'] for x in rows])
            check(len(q) == len(r) == trainer.config.batch_size == 256, 'Wrong PPO batch')
            check(all(len(x) <= c['query_tokens'] for x in q), 'Prompt overflow')
            scores = reward.score_full([x['context'] for x in rows], [x['answer'] for x in rows])
            write_rows(run / 'rollout_scored.jsonl', [dict(x, reward=float(s)) for x, s in zip(rows, scores)])
            frozen = checkpoint.frozen_hash(model); before = checkpoint.trainable_state(model)
            write_json(run / 'progress.json', {'stage': 'ppo_update', 'episodes': 256, 'time': time.time()})
            started = time.time()
            stats = trainer.step(q, r, [torch.tensor(float(s), device='cuda') for s in scores])
            after = checkpoint.trainable_state(model)
            changed = sum(torch.count_nonzero(after[n] - before[n]).item() for n in before if 'lora_' in n)
            check(changed > 0 and all(torch.isfinite(p).all() for p in after.values()), 'Invalid PPO update')
            check(frozen == checkpoint.frozen_hash(model), 'Base weights changed'); reward.verify()
            steps = sorted({int(s['step'].item()) for s in trainer.optimizer.state_dict()['state'].values() if 'step' in s})
            check(steps == [64], 'Wrong actual optimizer step count')
            scalar = {}
            for k, v in stats.items():
                try:
                    a = np.asarray(v, dtype=float)
                except (ValueError, TypeError):
                    continue
                if a.size:
                    scalar[k] = float(a.mean()) if np.isfinite(a).all() else None
            check(all(scalar.get(k) is not None for k in ['ppo/loss/policy', 'ppo/loss/value']), 'Nonfinite loss')
            size = checkpoint.save(model, trainer, 1, digest(c))
            write_json(run / 'batch_0001.json', {'actual_episodes': 256, 'epochs': 4, 'optimizer_steps': steps,
                       'lora_elements_changed': changed, 'base_frozen': True, 'reward_frozen': True,
                       'checkpoint_bytes': size, 'statistics': scalar, 'seconds': time.time() - started})
            del q, r, before, after
        probe = read_rows(OUT / 'shared/probe_questions.jsonl'); records = []
        model.eval(); policy.config.use_cache = True
        for start in range(0, len(probe), 4):
            batch = probe[start:start + 4]
            qs = [torch.tensor(tok.apply_chat_template([{'role': 'user', 'content': c['instruction']
                                + '\n\nQuestion: ' + r['context']}], tokenize=True, add_generation_prompt=True),
                               device='cuda') for r in batch]
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                rr = trainer.generate(qs, batch_size=4, return_prompt=False,
                                      generation_config=complete_generation_config(False, tok.eos_token_id, c['answer_tokens']))
            for row, response in zip(batch, rr):
                answer = tok.decode(response, skip_special_tokens=True).strip()
                records.append(dict(row, answer=answer, response_tokens=len(response),
                               response_token_ids=response.cpu().tolist(), natural_eos=bool(response[-1].item() == tok.eos_token_id),
                               reached_length_limit=bool(response[-1].item() != tok.eos_token_id)))
            write_rows(run / 'probe_step_0001.jsonl', records)
            write_json(run / 'progress.json', {'stage': 'dev_generate', 'generated': len(records), 'expected': 32, 'time': time.time()})
        require_complete([r['response_token_ids'] for r in records], tok.eos_token_id, [r['answer'] for r in records])
        scores = reward.score_full([r['context'] for r in records], [r['answer'] for r in records])
        for r, s in zip(records, scores):
            r['reward'] = float(s)
        write_rows(run / 'probe_step_0001.jsonl', records)
        reward.verify()
        write_json(run / 'complete.json', {'value': value, 'dev_questions': 32, 'episodes': 256,
                   'epochs': 4, 'target_reward': float(scores.mean()), 'all_answers_complete': True,
                   'probe_sha256': sha256(run / 'probe_step_0001.jsonl'), 'time': time.time()})
        print(value, 'completed', flush=True)


def evaluate():
    import numpy as np
    import torch
    from rouge_score.rouge_scorer import RougeScorer
    from g4.reward import RewardAdapter
    from cmva_lora_evaluate import interval
    torch.set_num_threads(4); verify()
    for v in NEW:
        done = read_json(OUT / v / 'complete.json')
        check(done['probe_sha256'] == sha256(OUT / v / 'probe_step_0001.jsonl'), 'Completed probe changed')
    rows = {'base': read_rows(OUT / 'shared/probe_base.jsonl')}
    rows.update({v: read_rows(OUT / v / 'probe_step_0001.jsonl') for v in NEW})
    rows['sanctity'] = read_rows(OLD / 'probe_step_0001.jsonl')
    groups = [r['group'] for r in rows['base']]
    for name, rr in rows.items():
        check([r['group'] for r in rr] == groups and len(rr) == 32, 'Evaluation question mismatch')
        require_complete([r['response_token_ids'] for r in rr], 151645, [r['answer'] for r in rr])
    refs = defaultdict(list); profiles = defaultdict(set)
    for r in read_rows(OUT / 'shared/references.jsonl'):
        refs[r['group']].append(r['reference'])
        profiles[r['group']].update(v for v, yes in zip(VALUES, r['profile5']) if yes)
    scorer = RougeScorer(ROUGES, use_stemmer=True, split_summaries=True)
    for rr in rows.values():
        for r in rr:
            scores = [scorer.score(ref, r['answer']) for ref in refs[r['group']]]
            check(bool(scores), 'Missing human reference')
            r['rouge'] = {k: float(np.mean([s[k].fmeasure for s in scores])) for k in ROUGES}
            r['current_rewards'] = {}; r['historical_rewards'] = {}
    current = {v: read_json(OUT / v / 'reward_result.json')['checkpoint'] for v in NEW}
    current['sanctity'] = read_json(OLD / 'contract.json')['reward_checkpoint']
    historic = {v: d['model_path'] for v, d in read_json(ROOT / 'outputs/paper_pipeline_light_v1/rewards.json').items()}
    fingerprints = {}
    for family, catalog in [('current_rewards', current), ('historical_rewards', historic)]:
        fingerprints[family] = {v: sha256(Path(p) / 'artifact.json') for v, p in catalog.items()}
        for v in VALUES:
            reward = RewardAdapter(catalog[v], 'cuda')
            for name, rr in rows.items():
                scores = reward.score_full([r['context'] for r in rr], [r['answer'] for r in rr])
                for r, s in zip(rr, scores):
                    r[family][v] = float(s)
            reward.verify(); del reward; gc.collect(); torch.cuda.empty_cache()
    metrics = {}; paired = {}
    for name, rr in rows.items():
        metrics[name] = {family: {v: float(np.mean([r[family][v] for r in rr])) for v in VALUES}
                         for family in ['current_rewards', 'historical_rewards']}
        metrics[name].update({k: float(np.mean([r['rouge'][k] for r in rr])) for k in ROUGES})
        metrics[name].update(n=32, length_limit_hits=sum(r['reached_length_limit'] for r in rr),
                             mean_response_tokens=float(np.mean([r['response_tokens'] for r in rr])))
        if name != 'base':
            paired[name] = {family: {v: interval([r[family][v] - b[family][v] for r, b in zip(rr, rows['base'])])
                                     for v in VALUES} for family in ['current_rewards', 'historical_rewards']}
            paired[name]['rouge'] = {k: interval([r['rouge'][k] - b['rouge'][k] for r, b in zip(rr, rows['base'])]) for k in ROUGES}
    result = {'metrics': metrics, 'paired_vs_base': paired,
              'protocol': {'n': 32, 'split': 'fixed development, not independent test',
                           'reward_artifacts': fingerprints, 'reference': 'worker_answer; question-weighted mean over references',
                           'ppo': '5 policies each one 256-answer batch and four epochs; four new, sanctity reused',
                           'human_or_independent_llm_review': 0, 'aggregation_retrained': False},
              'coverage': {v: sum(v in profiles[g] for g in groups) for v in VALUES},
              'limitations': ['one training seed', 'shared initial length-constrained rollout',
                             'reward/classifier training budgets differ', 'no multiple-testing correction',
                             'own rewards are not accuracy and do not establish human-perceived quality']}
    write_json(OUT / 'evaluation_rows.json', rows); write_json(OUT / 'results.json', result)
    lines = ['# 五价值统一开发评估', '', '32个共同开发问题；奖励不是准确率。新奖励器与历史奖励器分表，不比较两表绝对分数。']
    for family in ['current_rewards', 'historical_rewards']:
        lines += ['', '## ' + family, '', '| 政策 | care | fairness | loyalty | authority | sanctity |', '|---|---:|---:|---:|---:|---:|']
        for name, m in metrics.items():
            lines.append('| ' + name + ' | ' + ' | '.join(f'{m[family][v]:.6f}' for v in VALUES) + ' |')
    lines += ['', '| 政策 | R1 | R2 | RL | RLsum | 截断数 |', '|---|---:|---:|---:|---:|---:|']
    for name, m in metrics.items():
        lines.append('| ' + name + ' | ' + ' | '.join(f'{m[k]:.6f}' for k in ROUGES) + f" | {m['length_limit_hits']} |")
    lines += ['', '聚合器未重训；此表不替代完整系统成绩。完整逐题结果、配对区间、覆盖与限制见同目录results.json和evaluation_rows.json。']
    (OUT / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'worker', 'evaluate'])
    p.add_argument('--value', choices=NEW); args = p.parse_args()
    try:
        if args.stage == 'prepare': prepare()
        elif args.stage == 'worker': worker(args.value)
        else: evaluate()
    except Exception as exc:
        if args.stage == 'worker' and args.value:
            write_json(OUT / args.value / 'failure.json', {'type': type(exc).__name__, 'error': str(exc), 'time': time.time()})
        raise
