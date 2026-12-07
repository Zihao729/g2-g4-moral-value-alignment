#!/usr/bin/env python
"""Data/identity checks plus a real tiny-model 256-answer PPO/checkpoint test."""
import copy
import sys
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import cmva_five_complete as suite
from g4.common import read_json, read_rows, write_json, sha256


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Invalid input was accepted')


def main():
    from transformers import AutoTokenizer, BertTokenizerFast
    m = suite.verify(); source = read_json(suite.OUT / 'source_contract.json')
    c = source['cfg']
    qt = AutoTokenizer.from_pretrained(c['policy']['id'], revision=c['policy']['revision'],
                                      cache_dir=c['hf_cache'], local_files_only=True)
    bt = BertTokenizerFast.from_pretrained(c['model']['id'], revision=c['model']['revision'],
                                          cache_dir=c['hf_cache'], local_files_only=True)
    rows = read_rows(suite.OUT / 'shared/rollout.jsonl')
    train = read_rows(suite.DATA / 'mic_train_questions.jsonl')[:256]
    probe = read_rows(suite.OUT / 'shared/probe_questions.jsonl')
    suite.validate_cached(rows, train, probe, qt, bt)
    bad = copy.deepcopy(rows); bad[0]['answer'] += ' changed'
    rejects(lambda: suite.validate_cached(bad, train, probe, qt, bt))
    bad = copy.deepcopy(rows); bad[0]['response_token_ids'] = bad[0]['response_token_ids'][:-1]
    rejects(lambda: suite.validate_cached(bad, train, probe, qt, bt))
    bad = copy.deepcopy(probe); bad[0]['group'] = rows[0]['group']
    rejects(lambda: suite.validate_cached(rows, train, bad, qt, bt))
    rejects(lambda: suite.validate_cached(rows[::-1], train, probe, qt, bt))
    for value in ['fairness', 'loyalty', 'authority']:
        cfg = read_json(suite.OUT / value / 'reward_config.json')
        assert cfg['value'] == suite.FOUNDATIONS[value] and cfg['model']['epochs'] == 3
        assert cfg['model']['micro_batch'] * cfg['model']['accumulation'] == 16
        assert Path(cfg['weight_root']).is_relative_to(Path('/path/to/model_storage/g4_checkpoints'))
        split_groups = {}
        for split in ['train', 'dev', 'test']:
            rr = read_rows(suite.OUT / value / 'data' / (split + '.jsonl'))
            assert len(rr) == m['audit']['new_rewards'][value]['final'][split]['n']
            assert len({r['id'] for r in rr}) == len(rr)
            assert all(suite.FOUNDATIONS[value] in r['foundations'] and r['split'] == split for r in rr)
            assert {r['label'] for r in rr} == {0, 1}
            split_groups[split] = {r['group'] for r in rr}
        assert not (split_groups['train'] & split_groups['dev'])
        assert not (split_groups['train'] & split_groups['test'])
        assert not (split_groups['dev'] & split_groups['test'])
    assert source['ppo_batch_size'] == 256 and source['ppo_epochs'] == 4
    assert source['ppo_micro_batch'] == source['ppo_accumulation'] == 4
    assert source['lora']['rank'] == 8 and source['lr'] == 5e-6 and source['kl'] == .02
    assert read_json(suite.OLD / 'resume.json')['completed_batches'] == 1
    # Exercise the exact checkpoint helpers and TRL PPO path used by the workers.
    # Save the test result in this campaign; never rewrite the historical run.
    import cmva_lora_check
    captured = {}
    cmva_lora_check.write_json = lambda _path, obj: captured.update(obj)
    cmva_lora_check.main()
    assert captured['passed'] and captured['optimizer_steps'] == 64
    result = {'passed': True, 'campaign_sha256': sha256(suite.OUT / 'manifest.json'),
              'runner_sha256': sha256(ROOT / 'scripts/cmva_five_complete.py'),
              'data_and_value_mapping_verified': True, 'cached_rollout_token_identity_verified': True,
              'negative_checks': ['modified_text', 'missing_EOS', 'train_dev_overlap', 'reordered_questions'],
              'tiny_real_ppo_update_and_checkpoint': captured,
              'scope': 'CPU and frozen-data checks; GPU completion remains to be measured'}
    write_json(suite.OUT / 'preflight.json', result)
    print('FIVE-VALUE PREFLIGHT PASSED', flush=True)


if __name__ == '__main__':
    main()
