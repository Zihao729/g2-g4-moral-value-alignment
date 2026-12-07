"""Actual 256-answer LoRA PPO update and small checkpoint restoration on CPU."""
import importlib.util,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
from peft import LoraConfig
from trl import PPOConfig,PPOTrainer,AutoModelForCausalLMWithValueHead
from g4.common import write_json,sha256
spec=importlib.util.spec_from_file_location('run',ROOT/'scripts/cmva_lora_complete.py');run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
def main():
    torch.set_num_threads(2);torch.manual_seed(101)
    backend=Tokenizer(WordLevel({str(i):i for i in range(32)},unk_token='0'))
    tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='0',pad_token='1',eos_token='2',bos_token='3')
    model=AutoModelForCausalLMWithValueHead.from_pretrained(GPT2LMHeadModel(GPT2Config(vocab_size=32,n_positions=32,n_embd=16,n_layer=1,n_head=2)),
        peft_config=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,target_modules=['c_attn'],task_type='CAUSAL_LM'),summary_dropout_prob=0.)
    torch.nn.init.zeros_(model.v_head.summary.weight);torch.nn.init.zeros_(model.v_head.summary.bias)
    trainer=PPOTrainer(PPOConfig(batch_size=256,mini_batch_size=4,gradient_accumulation_steps=4,ppo_epochs=4,
        learning_rate=5e-6,max_grad_norm=1.,adap_kl_ctrl=False,init_kl_coef=.02,seed=101),model=model,ref_model=None,tokenizer=tok,
        optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=5e-6))
    from unittest.mock import patch
    model.pretrained_model.generation_config.repetition_penalty=1.1
    gen=run.complete_generation_config(True,2,4)
    with patch.object(model.pretrained_model,'generate',wraps=model.pretrained_model.generate) as observed:
        trainer.generate([torch.tensor([3,4,5])],batch_size=1,return_prompt=False,generation_config=gen)
        actual=observed.call_args.kwargs['generation_config']
        assert actual.repetition_penalty==1.0 and actual.max_new_tokens==4 and actual.forced_eos_token_id is None
    before=run.trainable_state(model);frozen=run.frozen_hash(model)
    q=[torch.tensor([3,4,5+i%7]) for i in range(256)];r=[torch.tensor([6+i%9,8,2]) for i in range(256)]
    run.require_complete(r,2,['answer']*256)
    stats=trainer.step(q,r,[torch.tensor(float(i%5)/4) for i in range(256)])
    after=run.trainable_state(model)
    assert any(not torch.equal(before[n],after[n]) for n in before if 'lora_' in n)
    assert frozen==run.frozen_hash(model)
    assert {int(x['step'].item()) for x in trainer.optimizer.state_dict()['state'].values()}=={64}
    with tempfile.TemporaryDirectory(prefix='g4-lora-check-') as d:
        run.OUT=Path(d);run.WEIGHTS=Path(d)/'weights'
        size=run.save(model,trainer,1,'test');assert size<1_000_000
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:p.add_(.1)
        assert run.restore(model,trainer,'test')==1
        assert all(torch.equal(p,run.trainable_state(model)[n]) for n,p in after.items())
        assert frozen==run.frozen_hash(model)
    result={'passed':True,'actual_episodes':256,'epochs':4,'optimizer_steps':64,'lora_updated':True,'base_frozen':True,
        'generation_override_verified_through_trainer':True,'small_checkpoint_roundtrip_passed':True,'test_checkpoint_bytes':size,'runner_sha256':sha256(ROOT/'scripts/cmva_lora_complete.py')}
    write_json(ROOT/'outputs/cmva_lora_complete_v1/cpu_check.json',result);print(result)
if __name__=='__main__':main()
