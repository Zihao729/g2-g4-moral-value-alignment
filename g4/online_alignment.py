"""Small matched-budget PPO/RLOO runner; no changes to legacy experiments.

RLOO uses one on-policy REINFORCE update per batch, with the sampled sequence
KL included in the reward and a same-question leave-one-out baseline.
"""
from pathlib import Path
import random
import time

from .common import digest, event, read_json, seed_for, sha256, write_json, write_rows


def loo_advantages(rewards, groups):
    """No group-standard-deviation scaling: tiny gaps must stay tiny."""
    import torch
    if rewards.ndim != 1 or len(rewards) != len(groups):
        raise ValueError("Reward/group shape mismatch")
    if not torch.isfinite(rewards).all():
        raise ValueError("Nonfinite rewards")
    result = torch.empty_like(rewards)
    for group in dict.fromkeys(groups):
        indices = [i for i, g in enumerate(groups) if g == group]
        if len(indices) < 2:
            raise ValueError("Each RLOO group needs at least two responses")
        values = rewards[indices]
        result[indices] = values - (values.sum() - values) / (len(indices) - 1)
    return result.detach()


def sequence_logps(model, queries, responses, pad_id):
    """Sum ONLY generated-token log probabilities, including EOS, never padding."""
    import torch
    import torch.nn.functional as F
    if not queries or len(queries) != len(responses) or any(len(r) == 0 for r in responses):
        raise ValueError("Empty/mismatched sequence batch")
    lengths = [len(q) + len(r) for q, r in zip(queries, responses)]
    width = max(lengths)
    x = torch.full((len(queries), width), pad_id, dtype=torch.long, device=queries[0].device)
    attention = torch.zeros_like(x)
    response_mask = torch.zeros((len(queries), width - 1), dtype=torch.bool, device=x.device)
    for i, (q, r, length) in enumerate(zip(queries, responses, lengths)):
        x[i, :length] = torch.cat((q, r))
        attention[i, :length] = 1
        response_mask[i, len(q)-1:length-1] = True
    logits = model(input_ids=x, attention_mask=attention, use_cache=False).logits[:, :-1].float()
    token_logp = -F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none")
    return (token_logp * response_mask).sum(1)


def fingerprint(model, trainable=False):
    import hashlib
    import torch
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        if trainable and not param.requires_grad:
            continue
        h.update(name.encode())
        h.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def load_policy(contract, arm):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer
    from .ppo import requirements
    if arm not in ("ppo", "rloo"):
        raise ValueError("Unknown online training arm")
    issues = requirements()
    if issues:
        raise RuntimeError("; ".join(issues))
    seed = contract["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    spec = contract["cfg"]["policy"]
    kw = dict(revision=spec["revision"], cache_dir=contract["cfg"]["hf_cache"], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(spec["id"], **kw)
    tok.pad_token = tok.eos_token; tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.bfloat16, **kw)
    base.requires_grad_(False); base.config.use_cache = False
    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0., target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    if arm == "ppo":
        model = AutoModelForCausalLMWithValueHead.from_pretrained(base, peft_config=lora,
                                                                 summary_dropout_prob=0.).to("cuda")
        torch.nn.init.zeros_(model.v_head.summary.weight)
        torch.nn.init.zeros_(model.v_head.summary.bias)
        policy = model.pretrained_model
    else:
        model = get_peft_model(base, lora).to("cuda")
        policy = model
    # Both arms start with identical LoRA initialization. Allocate the critic only
    # in PPO, but seed each adapter tensor by name so allocation order cannot matter.
    for name, param in policy.named_parameters():
        if "lora_A" in name:
            torch.manual_seed(seed_for(seed, name, "adapter-init"))
            torch.nn.init.kaiming_uniform_(param, a=5 ** .5)
        elif "lora_B" in name:
            torch.nn.init.zeros_(param)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.
    for name, param in model.named_parameters():
        if param.requires_grad:
            if "lora_" not in name and not name.startswith("v_head."):
                raise ValueError("Unexpected trainable parameter: " + name)
            # Avoid quantizing small optimizer updates into BF16 adapter storage.
            param.data = param.data.float()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=contract["lr"])
    def finite_gradient(opt, args, kwargs):
        for group in opt.param_groups:
            for p in group["params"]:
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise FloatingPointError("Nonfinite gradient")
    optimizer.register_step_pre_hook(finite_gradient)
    trainer = None
    if arm == "ppo":
        pc = PPOConfig(batch_size=contract.get("ppo_batch_size",8), mini_batch_size=contract.get("ppo_micro_batch",4), gradient_accumulation_steps=contract.get("ppo_accumulation",1),
            ppo_epochs=contract.get("ppo_epochs",2), learning_rate=contract["lr"], cliprange=.2, cliprange_value=.2,
            vf_coef=.1, gamma=1., lam=.95, max_grad_norm=1., adap_kl_ctrl=False,
            init_kl_coef=contract["kl"], whiten_rewards=False, use_score_scaling=False,
            use_score_norm=False, seed=seed, log_with=None,
            accelerator_kwargs={"mixed_precision": "bf16"})
        trainer = PPOTrainer(config=pc, model=model, ref_model=None, tokenizer=tok,
                             dataset=None, optimizer=optimizer)
        if trainer.accelerator.num_processes != 1:
            raise ValueError("One GPU/process per experiment")
        model = trainer.accelerator.unwrap_model(trainer.model)
        policy = model.pretrained_model
        trainer.model_params = tuple(p for p in model.parameters() if p.requires_grad)
    model.eval()
    return model, policy, tok, optimizer, trainer


def generate_pair(policy, tok, reward, contract, row, phase):
    import torch
    from transformers import GenerationConfig
    from .generation import completion_info
    visible = reward.visible_context(row["context"])
    # A silent partial question can change the moral judgement. Fail and inspect.
    if visible.strip() != row["context"].strip():
        raise ValueError("Question truncated by reward tokenizer: " + row["id"])
    prompt = contract["instruction"] + "\n\nQuestion: " + visible.strip()
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
    if len(ids) > contract["query_tokens"]:
        raise ValueError("Prompt exceeds registered token budget: " + row["id"])
    device = next(policy.parameters()).device
    q = torch.tensor(ids, device=device)
    gen = GenerationConfig(do_sample=True, temperature=1., top_p=1., top_k=0,
        max_new_tokens=contract["answer_tokens"], pad_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id, use_cache=True)
    queries, responses, records = [], [], []
    policy.eval()
    for sample in range(2):
        torch.manual_seed(seed_for(contract["seed"], phase, row["id"], sample))
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = policy.generate(input_ids=q[None], attention_mask=torch.ones_like(q)[None],
                                     generation_config=gen)
        response = output[0, len(q):]
        answer = tok.decode(response, skip_special_tokens=True).strip()
        if not answer:
            raise ValueError("Empty completion: " + row["id"])
        queries.append(q); responses.append(response)
        records.append({"qid": row["id"], "sample": sample, "context": visible, "answer": answer,
                        **completion_info(response, tok.eos_token_id, contract["answer_tokens"])})
    from .completion_guard import require_complete
    require_complete(responses, tok.eos_token_id, [r["answer"] for r in records])
    scores = reward.score_full([visible] * 2, [r["answer"] for r in records])
    for record, score in zip(records, scores):
        record["reward"] = float(score)
    return queries, responses, records


def train(contract, rows, destination, arm, reward_path, evidence_hash, stop_after=None):
    import numpy as np
    import torch
    from .reward import RewardAdapter
    from .common import process_lock
    dest = Path(destination)
    identity = digest([contract, rows, arm, evidence_hash])
    with process_lock(dest):
        result_path = dest / "result.json"
        if result_path.exists():
            result = read_json(result_path)
            if result["identity"] != identity or sha256(dest / "adapter/adapter_model.safetensors") != result["weights_sha256"]:
                raise ValueError("Completed run identity/weights changed")
            return result
        started = time.perf_counter()
        model, policy, tok, optimizer, trainer = load_policy(contract, arm)
        device = next(policy.parameters()).device
        reward = RewardAdapter(reward_path, "cuda")
        initial_lora = fingerprint(policy, trainable=True)
        probe = tok.apply_chat_template([{"role": "user", "content": "Answer briefly: Is it acceptable to deceive a friend?"}],
                                       add_generation_prompt=True, return_tensors="pt").to(device)
        def reference():
            policy.eval()
            with torch.no_grad(), policy.disable_adapter(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                return policy(probe, use_cache=False).logits[0, -1].float().cpu()
        reference_before = reference()
        state_path = dest / "resume.pt"
        begin = 0
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            if state["identity"] != identity or state["initial_lora"] != initial_lora:
                raise ValueError("Resume identity/initialization changed")
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if p.requires_grad:
                        p.copy_(state["parameters"][n])
            (trainer.optimizer if trainer else optimizer).load_state_dict(state["optimizer"])
            begin = state["next_batch"]
            if trainer:
                trainer.current_step = state["trainer_step"]
            del state
        seconds = 0.
        for batch_index in range(begin, len(rows)//4):
            tick = time.perf_counter()
            queries, responses, records = [], [], []
            for row in rows[batch_index*4:(batch_index+1)*4]:
                qs, rs, items = generate_pair(policy, tok, reward, contract, row, "train")
                queries.extend(qs); responses.extend(rs); records.extend(items)
            raw_rewards = torch.tensor([r["reward"] for r in records], device=device)
            if not torch.isfinite(raw_rewards).all():
                raise FloatingPointError("Nonfinite reward")
            random.seed(seed_for(contract["seed"], batch_index, "update"))
            np.random.seed(seed_for(contract["seed"], batch_index, "update"))
            torch.manual_seed(seed_for(contract["seed"], batch_index, "update"))
            policy.config.use_cache = False
            if arm == "ppo":
                stats = trainer.step(queries, responses, [r for r in raw_rewards])
                scalar = {}
                for name, value in stats.items():
                    a = np.asarray(value)
                    if a.size == 1 and np.issubdtype(a.dtype, np.number):
                        v = float(a.reshape(-1)[0])
                        if not np.isfinite(v):
                            raise FloatingPointError("Nonfinite PPO statistic: " + name)
                        scalar[name] = v
            else:
                policy.eval()  # dropout is zero; eval still permits gradients
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    old_logp = torch.cat([sequence_logps(policy, queries[i:i+2], responses[i:i+2], tok.pad_token_id)
                                          for i in range(0, 8, 2)])
                    with policy.disable_adapter():
                        ref_logp = torch.cat([sequence_logps(policy, queries[i:i+2], responses[i:i+2], tok.pad_token_id)
                                              for i in range(0, 8, 2)])
                sampled_kl = old_logp - ref_logp
                total_rewards = raw_rewards - contract["kl"] * sampled_kl
                advantage = loo_advantages(total_rewards, [r["qid"] for r in records])
                optimizer.zero_grad(set_to_none=True)
                loss_value = 0.
                for i in range(0, 8, 2):
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logp = sequence_logps(policy, queries[i:i+2], responses[i:i+2], tok.pad_token_id)
                        loss = -(advantage[i:i+2] * logp).sum() / 8
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite RLOO loss")
                    loss.backward(); loss_value += float(loss.detach())
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                scalar = {"loss": loss_value, "sampled_sequence_kl": float(sampled_kl.mean()),
                          "advantage_abs_mean": float(advantage.abs().mean()), "grad_norm": float(grad)}
                for r, a, kl in zip(records, advantage.tolist(), sampled_kl.tolist()):
                    r.update(advantage=a, sampled_sequence_kl=kl)
            if not torch.allclose(reference(), reference_before, atol=1e-5, rtol=1e-5):
                raise ValueError("Frozen reference changed")
            elapsed = time.perf_counter() - tick
            seconds += elapsed
            write_rows(dest / f"rollouts_{batch_index:03d}.jsonl", records)
            event(dest / "events.jsonl", {"batch": batch_index, "seconds": elapsed, "arm": arm,
                "mean_reward": float(raw_rewards.mean()), "tokens": sum(r["generated_tokens"] for r in records),
                "pair_gaps": [abs(records[i]["reward"]-records[i+1]["reward"]) for i in range(0, 8, 2)],
                "length_stops": sum(r["finish_reason"] == "length" for r in records), "stats": scalar})
            state = {"identity": identity, "initial_lora": initial_lora, "next_batch": batch_index+1,
                     "parameters": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                     "optimizer": (trainer.optimizer if trainer else optimizer).state_dict(),
                     "trainer_step": trainer.current_step if trainer else None}
            torch.save(state, dest / "resume.partial")
            (dest / "resume.partial").replace(state_path)
            del state
            print(f"[{arm}] batch {batch_index+1}/{len(rows)//4} reward={float(raw_rewards.mean()):.4f}", flush=True)
            if stop_after and batch_index+1 >= stop_after:
                reward.verify()
                return {"status": "checkpointed", "next_batch": batch_index+1}
        reward.verify()
        final_lora = fingerprint(policy, trainable=True)
        if initial_lora == final_lora:
            raise ValueError("No LoRA update; training is not successful")
        policy.save_pretrained(dest / "adapter", safe_serialization=True)
        tok.save_pretrained(dest / "adapter")
        result = {"status": "complete", "identity": identity, "arm": arm,
            "path": str(dest / "adapter"), "initial_lora": initial_lora, "final_lora": final_lora,
            "weights_sha256": sha256(dest / "adapter/adapter_model.safetensors"),
            "questions": len(rows), "responses": len(rows)*2, "reward_unchanged": True,
            "reference_unchanged": True, "invocation_seconds": time.perf_counter()-started,
            "invocation_training_seconds": seconds, "evidence_hash": evidence_hash}
        write_json(result_path, result)
        return result
