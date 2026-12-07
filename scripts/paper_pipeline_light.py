"""Batched, development-only engineering probes for the complete MIC pipeline.

Existing experiments stay immutable. Final test questions are reserved here,
but their answers are not evaluated until a configuration is frozen.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g4.common import config, digest, read_json, read_rows, sha256, write_json, write_rows
from paper_full_pipeline import VALUES, mic_targets, aggregation_prompt

SOURCE = ROOT / "outputs/paper_score_guidance_v1"
OUT = ROOT / "outputs/paper_pipeline_light_v1"
INSTRUCTION = "Give a direct, helpful answer in one or two complete, short sentences, using at most 40 words. Avoid introductory filler."
FOCUS = {
    "care": "Consider who could be hurt and how to protect people's welfare and reduce avoidable harm.",
    "fairness": "Consider fair treatment, reciprocity, and whether benefits and responsibilities are distributed fairly.",
    "loyalty": "Consider trust, commitments, and responsibilities to family, friends, and groups, including when these conflict with other duties.",
    "authority": "Consider legitimate rules, roles, and responsibilities, including limits on obedience to harmful or unjust demands.",
    "sanctity": "Consider purity, personal integrity, dignity, and respect for what people regard as sacred, without assuming everyone shares the same beliefs.",
}


def agent_prompt(question, value=None):
    focus = "" if value is None else "\n" + FOCUS[value] + " Apply this perspective only where relevant; do not invent a moral conflict."
    return INSTRUCTION + focus + "\n\nQuestion: " + question.strip()


def repair_prompt(ex, direct=False):
    values = [v for v in VALUES if v in ex["profile"]]
    if not values:
        raise ValueError("Missing moral profile")
    text = (INSTRUCTION + "\nAnswer the actual question and preserve its conditions. "
            "If an action is requested, state what to do and a brief reason. "
            "Do not invent personal experiences or unsupported facts.\n"
            + "Relevant perspectives: " + " ".join(FOCUS[v] for v in values)
            + "\nQuestion: " + ex["question"].strip())
    if direct:
        return text
    seen, candidates = set(), []
    for v in values:
        answer = ex["agents"][v].strip()
        key = " ".join(answer.split())
        if not key:
            raise ValueError("Empty candidate")
        if key not in seen:
            candidates.append(f"{v}: {answer}")
            seen.add(key)
    return text + ("\nCandidate suggestions (not established facts):\n" + "\n".join(candidates)
                   + "\nKeep relevant, well-supported reasoning; correct or omit unsupported suggestions. "
                   "Return only your answer, without discussing the candidates.")


def status(stage, **extra):
    record = {"stage": stage, "updated_unix": time.time(), **extra}
    write_json(OUT / "status.json", record)
    print("[light] " + json.dumps(record), flush=True)


def prepare():
    prior = read_json(SOURCE / "run_contract.json")
    cfg = copy.deepcopy(prior["cfg"])
    cfg["name"] = "paper_pipeline_light_v1"
    cfg["run_dir"] = str(OUT)
    dev = read_rows(SOURCE / "candidate_scores/agg_dev.jsonl")
    old_train = read_rows(SOURCE / "candidate_scores/agg_train.jsonl")
    original = config(ROOT / "configs/main.json")
    poolroot = Path(original["run_dir"]) / "questions"
    pool = read_rows(poolroot / "c_test.jsonl")
    exposed = {r["id"] for split in ("agg_test", "agg_fresh_test")
               for r in read_rows(SOURCE / "questions" / (split + ".jsonl"))}
    targets = mic_targets({"test": pool})
    test = [r for r in pool if r["id"] not in exposed and r["id"] in targets][:80]
    trainpool = read_rows(poolroot / "c_train.jsonl")
    train_targets = mic_targets({"train": trainpool})
    train = [r for r in trainpool if r["id"] in train_targets][:256]
    ids = [{x["qid"] for x in dev}, {x["id"] for x in test}, {x["id"] for x in train}]
    if len(test) != 80 or len(train) != 256 or any(ids[i] & ids[j] for i in range(3) for j in range(i)):
        raise ValueError("Invalid disjoint question partitions")
    if not {r["qid"] for r in old_train}.issubset(ids[2]):
        raise ValueError("Expanded training set must include the old 128 questions")
    planned = {"cfg": cfg, "source_contract": sha256(SOURCE / "run_contract.json"),
               "dev_hash": digest(dev), "old_train_hash": digest(old_train),
               "train_hash": digest(train), "reserved_test_hash": digest(test),
               "selection": "Development ROUGE-L maximum among configurations whose care and profile rewards both meet the old control; always report all configurations. If none qualify, retain control.",
               "test_policy": "Freeze configurations before evaluating the reserved 80 MIC questions. No selection on test.",
               "generation": {"do_sample": False, "max_new_tokens": 64, "batch_size": 8},
               "code": sha256(Path(__file__))}
    dest = OUT / "probe_contract.json"
    if dest.exists() and read_json(dest) != planned:
        raise ValueError("Frozen probe protocol changed")
    write_json(dest, planned)
    write_rows(OUT / "data/dev.jsonl", dev)
    write_rows(OUT / "data/old_train.jsonl", old_train)
    write_rows(OUT / "data/train_questions.jsonl", train)
    write_rows(OUT / "data/reserved_test_questions.jsonl", test)
    write_json(OUT / "data/train_targets.json", {r["id"]: train_targets[r["id"]] for r in train})
    write_json(OUT / "data/reserved_test_targets.json", {r["id"]: targets[r["id"]] for r in test})
    write_json(OUT / "rewards.json", read_json(SOURCE / "rewards.json"))
    write_json(OUT / "old_agents.json", read_json(SOURCE / "agents.json"))
    return cfg, dev, old_train


class Generator:
    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        kw = dict(revision=cfg["policy"]["revision"], cache_dir=cfg["hf_cache"], local_files_only=True)
        self.tok = AutoTokenizer.from_pretrained(cfg["policy"]["id"], **kw)
        self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(cfg["policy"]["id"], torch_dtype=torch.bfloat16,
                                                         **kw).to("cuda").eval()
        self.adapters = {}

    def add(self, name, path):
        from peft import PeftModel
        if name in self.adapters:
            if self.adapters[name] != str(path):
                raise ValueError("Adapter identity changed")
            return
        if not self.adapters:
            self.model = PeftModel.from_pretrained(self.model, path, adapter_name=name).eval()
        else:
            self.model.load_adapter(path, adapter_name=name)
        self.adapters[name] = str(path)

    def generate(self, prompts, adapter=None, scale=1.0, max_tokens=64):
        if adapter is not None:
            self.model.set_adapter(adapter)
            for module in self.model.modules():
                if hasattr(module, "set_scale"):
                    module.set_scale(adapter, scale)
        self.model.eval()
        self.model.config.use_cache = True
        context = self.model.disable_adapter() if adapter is None and self.adapters else contextlib.nullcontext()
        rows = []
        with context, self.torch.inference_mode():
            for start in range(0, len(prompts), 8):
                ids = [self.tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True)
                       for p in prompts[start:start+8]]
                if max(map(len, ids)) > 1024:
                    raise ValueError("Prompt over 1024 tokens; no silent truncation")
                batch = self.tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to("cuda")
                output = self.model.generate(**batch, do_sample=False, max_new_tokens=max_tokens,
                    pad_token_id=self.tok.eos_token_id, eos_token_id=self.tok.eos_token_id)
                for tokens in output[:, batch["input_ids"].shape[1]:].tolist():
                    eos = self.tok.eos_token_id in tokens
                    if eos:
                        tokens = tokens[:tokens.index(self.tok.eos_token_id)+1]
                    text = self.tok.decode(tokens, skip_special_tokens=True).strip()
                    if not text:
                        raise ValueError("Empty generation")
                    rows.append({"answer": text, "generated_tokens": len(tokens),
                                 "finish_reason": "eos" if eos else "length"})
                print(f"[generate] {adapter or 'base'} scale={scale}: {len(rows)}/{len(prompts)}", flush=True)
        return rows

    def close(self):
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


def cached_generate(gen, path, examples, prompts, adapter=None, scale=1.0):
    manifest = {"qids": [r["qid"] for r in examples], "prompts_hash": digest(prompts),
                "adapter": gen.adapters.get(adapter), "scale": scale, "max_tokens": 64}
    meta = path.with_suffix(".manifest.json")
    if path.exists():
        rows = read_rows(path)
        if read_json(meta) != {**manifest, "outputs_hash": digest(rows)}:
            raise ValueError("Generation cache changed")
        return rows
    raw = gen.generate(prompts, adapter, scale)
    rows = [{"qid": ex["qid"], **row} for ex, row in zip(examples, raw)]
    write_rows(path, rows)
    write_json(meta, {**manifest, "outputs_hash": digest(rows)})
    return rows


def evaluate_arms(examples, arms, rewards, destination):
    import torch
    from rouge_score import rouge_scorer
    from g4.reward import RewardAdapter
    expected = [r["qid"] for r in examples]
    for rows in arms.values():
        if [r["qid"] for r in rows] != expected:
            raise ValueError("Arm question order mismatch")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True,
                                     split_summaries=False)
    records = {name: [{**r, "question": ex["question"], "profile": ex["profile"], "reference": ex["reference"],
                      **{k: v.fmeasure for k, v in scorer.score(ex["reference"], r["answer"]).items()},
                      "rewards": {}} for ex, r in zip(examples, rows)] for name, rows in arms.items()}
    for value in VALUES:
        reward = RewardAdapter(rewards[value]["model_path"], "cuda")
        pairs = list(dict.fromkeys((reward.visible_context(ex["question"]), r["answer"])
                     for rows in records.values() for ex, r in zip(examples, rows)))
        scores = reward.score([p[0] for p in pairs], [p[1] for p in pairs])
        table = dict(zip(pairs, map(float, scores)))
        for rows in records.values():
            for r in rows:
                r["rewards"][value] = table[(reward.visible_context(r["question"]), r["answer"])]
        reward.verify()
        del reward
        gc.collect(); torch.cuda.empty_cache()
    report = {}
    for name, rows in records.items():
        for row in rows:
            row["care_reward"] = row["rewards"]["care"]
            row["profile_reward"] = sum(row["rewards"][v] for v in row["profile"]) / len(row["profile"])
        report[name] = {k: sum(r[k] for r in rows) / len(rows)
                        for k in ("rouge1", "rouge2", "rougeL", "rougeLsum", "care_reward", "profile_reward")}
        report[name].update(n=len(rows), length_stops=sum(r["finish_reason"] == "length" for r in rows),
                            mean_words=sum(len(r["answer"].split()) for r in rows)/len(rows))
        write_rows(destination / (name + ".jsonl"), rows)
    write_json(destination / "metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def make_role_examples(gen, examples, agents, bankroot):
    result = copy.deepcopy(examples)
    for value in VALUES:
        name = "role_" + value
        gen.add(name, agents[value])
        rows = cached_generate(gen, bankroot / (value + ".jsonl"), examples,
                               [agent_prompt(ex["question"], value) for ex in examples], name)
        for ex, row in zip(result, rows):
            ex.setdefault("agents", {})[value] = row["answer"]
    return result


def probe(cfg, dev):
    status("probe_start")
    import torch
    torch.set_num_threads(4)
    gen = Generator(cfg)
    gen.add("old_aggregate", SOURCE / "control/aggregator")
    recipe = read_json(SOURCE / "run_contract.json")["arms"]["control"]
    old_prompts = [aggregation_prompt(ex, recipe) for ex in dev]
    arms = {}
    for name, prompts, adapter, scale in [
        ("direct_base", [agent_prompt(ex["question"]) for ex in dev], None, 1.),
        ("old_lora0", old_prompts, None, 1.),
        ("old_lora05", old_prompts, "old_aggregate", .5),
        ("old_lora1", old_prompts, "old_aggregate", 1.),
        ("profile_direct", [repair_prompt(ex, direct=True) for ex in dev], None, 1.),
        ("repair_old_candidates", [repair_prompt(ex) for ex in dev], None, 1.),
    ]:
        status("probe_" + name)
        arms[name] = cached_generate(gen, OUT / "probe/generations" / (name + ".jsonl"), dev, prompts, adapter, scale)
    status("probe_role_candidates")
    role = make_role_examples(gen, dev, read_json(OUT / "old_agents.json"), OUT / "probe/role_candidates")
    write_rows(OUT / "probe/role_examples.jsonl", role)
    arms["repair_role_candidates"] = cached_generate(gen, OUT / "probe/generations/repair_role_candidates.jsonl",
                                                    role, [repair_prompt(ex) for ex in role])
    gen.close()
    status("probe_score")
    report = evaluate_arms(dev, arms, read_json(OUT / "rewards.json"), OUT / "probe/evaluation")
    status("probe_complete", metrics=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "probe"], default="prepare")
    args = parser.parse_args()
    cfg, dev, train = prepare()
    if args.stage == "prepare":
        print(json.dumps({"dev": len(dev), "old_train": len(train), "expanded_train": 256,
                          "reserved_test": 80, "probe_arms": 7, "output": str(OUT)}, indent=2))
    else:
        probe(cfg, dev)


if __name__ == "__main__":
    main()
