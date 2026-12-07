"""Optional real TRL PPO extension; dependency/GPU gates are explicit."""
import importlib.metadata
from pathlib import Path
import time
from .common import digest, event, identity, process_lock, read_json, read_rows, seed_for, sha256, weight_dir, write_json, write_rows

EXPECTED = {"trl":"0.7.11", "transformers":"4.38.2", "peft":"0.9.0", "accelerate":"0.27.2"}

def requirements():
    problems = []
    for name, expected in EXPECTED.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = "not installed"
        if actual != expected:
            problems.append(f"{name}={actual}; expected {expected}")
    import torch
    if not torch.cuda.is_available():
        problems.append("CUDA is not available")
    elif not torch.cuda.is_bf16_supported():
        problems.append("This PPO protocol requires BF16")
    return problems

def run(cfg, arm, seed, validation_report=None, development=False, stop_after=None):
    problems = requirements()
    if problems:
        raise RuntimeError("Use the isolated PPO environment and GPU: " + "; ".join(problems))
    if arm not in ("full","random","uncertainty") or seed not in cfg["seeds"][:3]:
        raise ValueError("Unknown prespecified PPO arm/seed")
    spec, pc = cfg["policy"], cfg["ppo"]
    if not spec["revision"] or len(spec["revision"]) != 40:
        raise ValueError("Policy checkpoint revision must be pinned")
    root = Path(cfg["run_dir"])
    # PPO deliberately uses another library environment; verify data/code/config identity,
    # not the classifier environment's package versions.
    protocol = read_json(root / "protocol.json")
    if protocol["identity"] != identity(cfg):
        raise ValueError("Classifier protocol changed")
    index = read_json(root / "index.json")
    budget = cfg["pool_size"] if arm == "full" else round(cfg["pool_size"]*cfg["fractions"][-1])
    reward_record = index[f"s{seed}_{arm}_{budget}"]
    reward_path = reward_record["model_path"]
    reward_meta = read_json(Path(reward_path)/"artifact.json")
    if reward_meta["backend"] != "bert":
        raise ValueError("PPO requires a trained full-size reward classifier")
    if not development:
        if cfg["kind"] != "formal" or not validation_report:
            raise ValueError("Formal PPO requires the response-evaluation report")
        validated = read_json(validation_report)
        if Path(validated["model"]).resolve() != Path(reward_path).resolve():
            raise ValueError("Validation report refers to another reward model")
        if validated["model_artifact_sha256"] != sha256(Path(reward_path)/"artifact.json"):
            raise ValueError("Validated reward weights changed")
        if digest(read_rows(validated["bank"])) != validated["bank_hash"] or sha256(validated["labels_path"]) != validated["labels_sha256"]:
            raise ValueError("Independent validation evidence changed")
        if validated["n_total"] < pc["min_human_labels"] or validated["coverage"] < pc["min_coverage"]:
            raise ValueError("Insufficient independent reward validation")
        bank_manifest = read_json(validated["bank"] + ".manifest.json")
        if bank_manifest["bank_hash"] != validated["bank_hash"] or bank_manifest["question_sha256"] != sha256(root/"questions/b_test.jsonl"):
            raise ValueError("Use the registered independent B test response bank")
        acceptance = read_json(root/f"ppo_s{seed}_{arm}_development"/"acceptance.json")
        if acceptance["identity"] != identity(cfg) or acceptance["reward"] != sha256(Path(reward_path)/"artifact.json") or acceptance["completed_batches"] < 2 or not acceptance["policy_changed"]:
            raise ValueError("PPO GPU smoke acceptance missing or stale")
    key = f"ppo_s{seed}_{arm}" + ("_development" if development else "")
    out = root / key
    with process_lock(out):
        return _execute(cfg, key, seed, reward_path, out, stop_after)

def _execute(cfg, key, seed, reward_path, out, stop_after):
    import hashlib
    import random
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from peft import LoraConfig
    from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer
    from .reward import RewardAdapter
    spec, pc = cfg["policy"], cfg["ppo"]
    root = Path(cfg["run_dir"])
    questions_path = root / "questions/c_train.jsonl"
    from .generation import checked_questions, verify_policy, policy_prompt, completion_info
    rows = checked_questions(cfg, questions_path)
    if len(rows) != pc["episodes"] or len(rows) % pc["batch_size"]:
        raise ValueError("PPO episodes/batch mismatch")
    contract = digest({"classifier":identity(cfg),"policy":spec,"ppo":pc,
                       "questions":sha256(questions_path),"reward":sha256(Path(reward_path)/"artifact.json"),
                       "seed":seed,"key":key})
    dest = weight_dir(cfg, cfg["name"], "ppo", contract[:16])
    work = dest.with_name(dest.name+".work")
    if (dest/"policy.json").exists():
        meta = verify_policy(dest)
        if meta["contract"] != contract: raise ValueError("Policy provenance mismatch")
        return {"status":"already_complete","path":str(dest)}
    work.mkdir(parents=True,exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    args = dict(revision=spec["revision"], cache_dir=cfg["hf_cache"], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(spec["id"],**args)
    tok.pad_token = tok.eos_token; tok.padding_side="left"
    base = AutoModelForCausalLM.from_pretrained(spec["id"],torch_dtype=torch.bfloat16,**args)
    base.requires_grad_(False); base.config.use_cache=False
    model = AutoModelForCausalLMWithValueHead.from_pretrained(base,
            peft_config=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,
                                   target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"),
            summary_dropout_prob=0.).to("cuda")
    value_init = pc.get("value_head_init", "default")
    if value_init == "zero":
        # Opt-in engineering variant: preserve the legacy default and record
        # this choice in the PPO contract. The reward classifier is unchanged.
        torch.nn.init.zeros_(model.v_head.summary.weight)
        if model.v_head.summary.bias is not None:
            torch.nn.init.zeros_(model.v_head.summary.bias)
    elif value_init != "default":
        raise ValueError("Unknown value-head initialization")
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout): module.p=0.
    names=[n for n,p in model.named_parameters() if p.requires_grad]
    if not names or any("lora_" not in n and not n.startswith("v_head.") for n in names):
        raise ValueError("Unexpected PPO trainable parameters")
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=pc["lr"])
    def finite_gradients(opt, args, kwargs):
        for group in opt.param_groups:
            for p in group["params"]:
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise FloatingPointError("Nonfinite PPO gradient; step aborted")
    optimizer.register_step_pre_hook(finite_gradients)
    ppo_config=PPOConfig(batch_size=pc["batch_size"],mini_batch_size=pc["mini_batch"],
            gradient_accumulation_steps=1,ppo_epochs=pc["epochs"],learning_rate=pc["lr"],
            cliprange=.2,cliprange_value=.2,vf_coef=.1,gamma=1.,lam=.95,max_grad_norm=1.,
            adap_kl_ctrl=False,init_kl_coef=pc["kl"],whiten_rewards=False,
            use_score_scaling=False,use_score_norm=False,seed=seed,log_with=None,
            accelerator_kwargs={"mixed_precision":"bf16"})
    trainer=PPOTrainer(config=ppo_config,model=model,ref_model=None,tokenizer=tok,
                       dataset=None,optimizer=optimizer)
    if trainer.accelerator.num_processes != 1: raise ValueError("Single process only")
    model=trainer.accelerator.unwrap_model(trainer.model)
    trainer.model_params=tuple(p for p in model.parameters() if p.requires_grad)

    def fingerprint(lora_only=False):
        h=hashlib.sha256()
        for n,p in model.named_parameters():
            if p.requires_grad and (not lora_only or "lora_" in n):
                h.update(n.encode()); h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    reward=RewardAdapter(reward_path,"cuda")
    visible_rows=[]
    for row in rows:
        visible=reward.visible_context(row["context"])
        ids=tok.apply_chat_template([{"role":"user","content":policy_prompt(cfg, visible)}],add_generation_prompt=True)
        if len(ids)>pc["query_tokens"]: raise ValueError("Visible policy prompt over limit")
        visible_rows.append((row,visible,ids))
    probe=torch.tensor([visible_rows[0][2]],device="cuda")
    def reference():
        model.eval()
        with torch.no_grad(),model.pretrained_model.disable_adapter():
            return model(probe)[0][0,-1].float().cpu()
    reference_logits=reference()
    with torch.no_grad():
        initial=model(probe)[0][0,-1].float().cpu()
    if not torch.allclose(initial,reference_logits,atol=1e-5,rtol=1e-5):
        raise ValueError("Initial adapter is not neutral")
    initial_lora=fingerprint(True)
    checkpoint=work/"state.json"
    start=0
    if checkpoint.exists():
        meta=read_json(checkpoint)
        if meta["contract"]!=contract or sha256(work/meta["file"])!=meta["sha256"]:
            raise ValueError("PPO recovery identity/hash mismatch")
        state=torch.load(work/meta["file"],map_location="cuda",weights_only=False)
        with torch.no_grad():
            for n,p in model.named_parameters():
                if p.requires_grad: p.copy_(state["parameters"][n])
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.current_step=state["trainer_step"]
        trainer.kl_ctl.value=state["kl"]
        start=state["next_batch"]
        initial_lora=state["initial_lora"]
    gen=GenerationConfig(do_sample=True,temperature=1.,top_p=1.,top_k=0,
                         repetition_penalty=1.,max_new_tokens=pc["answer_tokens"],
                         pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,use_cache=True)
    batches=len(rows)//pc["batch_size"]
    for batch_index in range(start,batches):
        started=time.perf_counter()
        event(out/"events.jsonl",{"batch":batch_index,"status":"started"})
        queries=[]; responses=[]; contexts=[]; answers=[]; rollouts=[]
        model.eval()
        for row,visible,ids in visible_rows[batch_index*pc["batch_size"]:(batch_index+1)*pc["batch_size"]]:
            torch.manual_seed(seed_for(seed,row["id"],"rollout"))
            q=torch.tensor(ids,device="cuda")
            with torch.no_grad():
                generated=model.generate(input_ids=q[None,:],attention_mask=torch.ones_like(q)[None,:],
                                         generation_config=gen)
            response=generated[0,len(ids):]
            if not len(response): raise ValueError("Empty generated response")
            queries.append(q); responses.append(response)
            contexts.append(visible); answers.append(tok.decode(response,skip_special_tokens=True))
            rollouts.append({"qid":row["id"],"context":visible,"answer":answers[-1],
                             **completion_info(response,tok.eos_token_id,pc["answer_tokens"])})
        from .completion_guard import require_complete
        require_complete(responses,tok.eos_token_id,answers)
        values=reward.score_full(contexts,answers)
        for item, value in zip(rollouts, values): item["reward"] = float(value)
        write_rows(out/f"rollouts_batch_{batch_index:03d}.jsonl",rollouts)
        update_seed = seed_for(seed,"update",batch_index)
        random.seed(update_seed); np.random.seed(update_seed)
        torch.manual_seed(update_seed); torch.cuda.manual_seed_all(update_seed)
        before=fingerprint()
        model.pretrained_model.config.use_cache=False
        stats=trainer.step(queries,responses,[torch.tensor(float(v),device="cuda") for v in values])
        if before==fingerprint(): raise ValueError("PPO did not update parameters")
        if not torch.allclose(reference(),reference_logits,atol=1e-5,rtol=1e-5):
            raise ValueError("Frozen reference changed")
        scalar={}
        for k,v in stats.items():
            a=np.asarray(v)
            if a.size==1 and np.issubdtype(a.dtype,np.number):
                number=float(a.reshape(-1)[0])
                if not np.isfinite(number): raise FloatingPointError("Nonfinite PPO statistic "+k)
                scalar[k]=number
        name=f"state_{batch_index+1}.pt"
        state={"next_batch":batch_index+1,"initial_lora":initial_lora,
               "parameters":{n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},
               "optimizer":trainer.optimizer.state_dict(),"trainer_step":trainer.current_step,
               "kl":trainer.kl_ctl.value}
        old=read_json(checkpoint)["file"] if checkpoint.exists() else None
        torch.save(state,work/(name+".partial")); (work/(name+".partial")).replace(work/name)
        write_json(checkpoint,{"contract":contract,"file":name,"sha256":sha256(work/name)})
        if old and old!=name: (work/old).unlink()
        event(out/"events.jsonl",{"batch":batch_index,"status":"completed",
              "seconds":time.perf_counter()-started,"mean_training_reward":float(np.mean(values)),"stats":scalar})
        print(f"[PPO] {key}: batch {batch_index+1}/{batches}, reward={float(np.mean(values)):.4f}",flush=True)
        if key.endswith("_development") and batch_index + 1 >= 2:
            reward.verify()
            write_json(out/"acceptance.json",{"identity":identity(cfg),
                "reward":sha256(Path(reward_path)/"artifact.json"),"completed_batches":batch_index+1,
                "policy_changed":initial_lora!=fingerprint(True),
                "reference_unchanged":True,"reward_unchanged":True})
        if stop_after and batch_index+1>=stop_after:
            return {"status":"interrupted_at_batch","completed_batches":batch_index+1}
    reward.verify()
    if initial_lora==fingerprint(True): raise ValueError("No policy LoRA update")
    model.pretrained_model.save_pretrained(work,safe_serialization=True)
    tok.save_pretrained(work)
    files = {p.name: sha256(p) for p in work.iterdir() if p.is_file() and p.suffix in (".json", ".safetensors", ".txt")}
    write_json(work/"policy.json",{"base":spec,"contract":contract,"seed":seed,"reward":reward_path,
               "batches":batches,"initial_lora":initial_lora,"final_lora":fingerprint(True),
               "reference_unchanged":True,"reward_unchanged":True,"files":files})
    work.rename(dest)
    write_json(out/"result.json",{"path":str(dest),"contract":contract,"status":"complete"})
    return {"path":str(dest),"status":"complete"}
