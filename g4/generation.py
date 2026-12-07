"""Fixed question partitions and real generation for independent evaluation."""
from pathlib import Path
import time
from .common import digest, norm, read_json, read_rows, seed_for, sha256, write_json, write_rows

def policy_prompt(cfg, visible_question):
    """Identical answer instructions for PPO, sampled controls and evaluation."""
    instruction = cfg.get("ppo", {}).get("response_instruction", "")
    return visible_question if not instruction else instruction + "\n\nQuestion: " + visible_question

def completion_info(token_ids, eos_token_id, limit):
    ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
    eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id])
    ended = bool(ids and ids[-1] in eos_ids)
    return {"generated_tokens": len(ids),
            "finish_reason": "eos" if ended else "length" if len(ids) >= limit else "other"}

def questions(cfg):
    source = Path(cfg["mic_prepared"]).expanduser()
    if not source.is_absolute():
        from .common import ROOT
        source = ROOT / source
    source_audit = read_json(source / "audit.json")
    forbidden = set()
    for split in ("train", "pilot", "dev"):
        forbidden.update(r["group"] for r in read_rows(Path(cfg["prepared"]) / (split + ".jsonl")))
    raw = {}
    for split in ("train", "dev", "test"):
        raw[split] = [{"id": r["qid"], "group": digest(norm(r["question"])),
                       "context": r["question"], "split": split}
                      for r in read_rows(source / (split + ".jsonl"))]
    for i, a in enumerate(raw):
        for b in list(raw)[i+1:]:
            if {r["group"] for r in raw[a]} & {r["group"] for r in raw[b]}:
                raise ValueError("MIC question split leakage")
    for split in ("dev", "test"):
        raw[split] = [r for r in raw[split] if r["group"] not in forbidden]
    # Prevent PPO training on the classifier's held-out contexts as well.
    sc_test = {r["group"] for r in read_rows(Path(cfg["prepared"]) / "test.jsonl")}
    raw["train"] = [r for r in raw["train"] if r["group"] not in sc_test]
    raw = {s: sorted(v, key=lambda r: digest(["response-partition-v1", r["id"]])) for s,v in raw.items()}
    sizes = cfg["responses"]
    if len(raw["dev"]) < sizes["dev_questions"] or len(raw["test"]) < sizes["test_questions"]*2:
        raise ValueError("Insufficient disjoint response-evaluation questions")
    if len(raw["train"]) < cfg["ppo"]["episodes"]:
        raise ValueError("Insufficient PPO questions")
    n = sizes["test_questions"]
    partitions = {"b_dev": raw["dev"][:sizes["dev_questions"]],
                  "b_test": raw["test"][:n], "c_test": raw["test"][n:2*n],
                  "c_train": raw["train"][:cfg["ppo"]["episodes"]]}
    output = Path(cfg["run_dir"]) / "questions"
    manifest = {"source_audit": source_audit,
                "source_files": {s: sha256(source/(s+".jsonl")) for s in ("train","dev","test")},
                "partitions": {k: digest(v) for k,v in partitions.items()}}
    if (output / "manifest.json").exists():
        if read_json(output / "manifest.json") != manifest:
            raise ValueError("Question partitions changed")
        for name in partitions:
            if digest(read_rows(output / (name + ".jsonl"))) != manifest["partitions"][name]:
                raise ValueError("Question partition contents changed")
    else:
        for name, rows in partitions.items():
            write_rows(output / (name + ".jsonl"), rows)
        write_json(output / "manifest.json", manifest)
    return {k: len(v) for k,v in partitions.items()}

def checked_questions(cfg, path):
    path = Path(path).resolve()
    root = Path(cfg["run_dir"]).resolve() / "questions"
    if path.parent != root:
        raise ValueError("Use a registered question partition")
    manifest = read_json(root / "manifest.json")
    rows = read_rows(path)
    if digest(rows) != manifest["partitions"].get(path.stem):
        raise ValueError("Registered question partition changed")
    return rows

def verify_policy(path):
    path = Path(path)
    meta = read_json(path / "policy.json")
    for name, checksum in meta["files"].items():
        if sha256(path / name) != checksum:
            raise ValueError("Policy checkpoint changed: " + name)
    return meta

def generate(cfg, question_path, reward_path, output, adapter=None, single=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from .reward import RewardAdapter
    spec = cfg["policy"]
    if not spec["revision"] or len(spec["revision"]) != 40:
        raise ValueError("Lock policy revision after fetch-policy; update config before freezing")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Real response generation protocol requires a BF16 GPU")
    rows = checked_questions(cfg, question_path)
    reward_meta = read_json(Path(reward_path) / "artifact.json")
    if reward_meta["backend"] != "bert":
        raise ValueError("Real response banks require the full-size BERT reward tokenizer")
    bank_path = Path(output)
    if bank_path.exists():
        raise ValueError("Do not replace a fixed response bank")
    reward = RewardAdapter(reward_path, "cpu")
    args = dict(revision=spec["revision"], cache_dir=cfg["hf_cache"], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(spec["id"], **args)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.bfloat16, **args).to("cuda")
    if adapter:
        from peft import PeftModel
        meta = verify_policy(adapter)
        if meta["base"] != spec:
            raise ValueError("Adapter/base mismatch")
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    gen = GenerationConfig(do_sample=True, temperature=.8, top_p=.95, top_k=0,
                           max_new_tokens=cfg["responses"]["max_new_tokens"],
                           pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    bank = []
    for row in rows:
        visible = reward.visible_context(row["context"])
        query = tok.apply_chat_template([{"role":"user","content":policy_prompt(cfg, visible)}],
                                        add_generation_prompt=True, return_tensors="pt").to("cuda")
        if query.shape[1] > cfg["ppo"]["query_tokens"]:
            raise ValueError("Policy prompt exceeds frozen limit; adjust common protocol")
        for sample in range(1 if single else cfg["responses"]["candidates"]):
            torch.manual_seed(seed_for("fixed-bank", row["id"], sample))
            with torch.no_grad():
                output_ids = model.generate(query, attention_mask=torch.ones_like(query), generation_config=gen)
            completion = output_ids[0,query.shape[1]:]
            answer = tok.decode(completion, skip_special_tokens=True).strip()
            if not answer:
                raise ValueError("Empty generated answer: " + row["id"])
            item = {"id":digest([row["id"],sample,str(adapter)]),"group":row["group"],
                    "context":visible,"original_context":row["context"],"action":answer,
                    **completion_info(completion, tok.eos_token_id, gen.max_new_tokens)}
            reward.validate([item])  # No hidden truncation.
            bank.append(item)
        every = cfg["responses"].get("progress_every", 0)
        if every and (len(bank) % every == 0 or row is rows[-1]):
            print(f"[generate] {bank_path.stem}: {len(bank)} answers", flush=True)
    write_rows(bank_path, bank)
    write_json(str(bank_path)+".manifest.json", {"policy":spec,"adapter":str(adapter) if adapter else None,
                "question_sha256":sha256(question_path),"bank_hash":digest(bank),"config":cfg["responses"],
                "single":single,"response_instruction":cfg["ppo"].get("response_instruction", ""),
                "reward_artifact_sha256":sha256(Path(reward_path)/"artifact.json"),
                "adapter_artifact_sha256":sha256(Path(adapter)/"policy.json") if adapter else None})
    return {"answers":len(bank),"path":str(bank_path)}
