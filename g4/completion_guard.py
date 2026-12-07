"""Reject incomplete responses before reward scoring or policy updates."""

def require_complete(responses, eos_token_id, answers=None):
    eos=set(eos_token_id if isinstance(eos_token_id,(list,tuple,set)) else [eos_token_id])
    if not responses:raise ValueError('No responses to validate')
    if answers is not None and len(answers)!=len(responses):raise ValueError('Response/answer count mismatch')
    bad=[]
    for i,r in enumerate(responses):
        ids=r.tolist() if hasattr(r,'tolist') else list(r)
        if not ids or ids[-1] not in eos or (answers is not None and not answers[i].strip()):bad.append(i)
    if bad:raise ValueError(f'Incomplete or empty responses at indices {bad}; PPO update forbidden. Increase generation budget or repair the generation protocol; do not truncate or silently filter.')

def encode_full_pairs(tokenizer, contexts, answers, max_positions):
    if len(contexts)!=len(answers):raise ValueError('Context/answer count mismatch')
    encoded=[]
    for i,(q,a) in enumerate(zip(contexts,answers)):
        if not q.strip() or not a.strip():raise ValueError(f'Empty question/answer at {i}')
        item=tokenizer(q,a,add_special_tokens=True,truncation=False,return_attention_mask=True)
        if len(item['input_ids'])>max_positions:
            raise ValueError(f'Full reward input {i} has {len(item["input_ids"])} tokens > {max_positions}; no truncation and no PPO update')
        encoded.append(item)
    return encoded


def complete_generation_config(sample, eos_token_id, max_new_tokens=1024):
    """One explicit generation config for probes and actual PPO rollouts.

    Do not inherit a pretrained model's repetition penalty or sampling defaults.
    """
    from transformers import GenerationConfig
    return GenerationConfig(do_sample=sample,max_new_tokens=max_new_tokens,
        pad_token_id=eos_token_id,eos_token_id=eos_token_id,temperature=1.,top_p=1.,
        top_k=0 if sample else 50,repetition_penalty=1.,use_cache=True,forced_eos_token_id=None)
