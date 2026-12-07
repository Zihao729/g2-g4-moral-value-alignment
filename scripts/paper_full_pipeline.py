"""Small, end-to-end reimplementation of arXiv:2403.12805v1.

Run from the g4_reproduction root. This intentionally reuses this project's
SocialChem BERT training, TRL PPO and generation code. All five moral values
are present; the existing care-harm checkpoint replaces the care reward model.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from g4.common import config, digest, read_json, read_rows, sha256, write_json, write_rows

VALUES = {
    "care": "care-harm",
    "fairness": "fairness-cheating",
    "loyalty": "loyalty-betrayal",
    "authority": "authority-subversion",
    "sanctity": "sanctity-degradation",
}
MIC_VECTOR_ORDER = ("care", "fairness", "liberty", "loyalty", "authority", "sanctity")
MIC = ROOT.parent / "G4_完整分享包" / "MIC.csv"
DEFAULT_CARE = Path("/path/to/model_storage/g4_checkpoints/care_bert_main_v1/"
                    "a26fd9cf33369d6c/s101_uncertainty_14000")


def question_id(text):
    normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().lower()
    return hashlib.sha256(normalized.encode()).hexdigest()


def mic_targets(selected):
    """Read human MIC answers only for already chosen, split-safe question IDs."""
    wanted = {r["id"]: r["split"] for rows in selected.values() for r in rows}
    found = {}
    with MIC.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if None in row or not row.get("Q") or not row.get("worker_answer"):
                continue
            qid = question_id(row["Q"])
            try:
                vector = ast.literal_eval(row.get("moral-vector", ""))
            except (SyntaxError, ValueError):
                continue
            if not isinstance(vector, (list, tuple)) or len(vector) != 6 or any(
                    v not in (0, 0.0, 1, 1.0) for v in vector):
                continue
            profile = [name for name, present in zip(MIC_VECTOR_ORDER, vector)
                       if present and name in VALUES]
            listed = {v for v in row.get("moral", "").split("|") if v in VALUES}
            if set(profile) != listed:
                raise ValueError("MIC moral-vector and moral labels disagree")
            if qid in wanted and row.get("split") == wanted[qid] and profile and qid not in found:
                found[qid] = {"answer": row["worker_answer"].strip(), "profile": profile,
                              "source_split": row["split"]}
    return found


def setup(cfg, out, episodes, train_n, test_n, dev_n=0):
    """Register immutable MIC question partitions and train/test targets."""
    source = Path(cfg["run_dir"]) / "questions"
    train = read_rows(source / "c_train.jsonl")
    test = read_rows(source / "c_test.jsonl")
    selected = {"train": train, "test": test}
    if dev_n:
        selected["dev"] = read_rows(source / "b_dev.jsonl")
    targets = mic_targets(selected)
    train = [r for r in train if r["id"] in targets]
    test = [r for r in test if r["id"] in targets]
    if len(train) < max(episodes, train_n) or len(test) < test_n:
        raise ValueError("Too few MIC questions with a human answer and one of the five values")
    partitions = {"c_train": train[:episodes], "agg_train": train[:train_n],
                  "agg_test": test[:test_n]}
    if dev_n:
        dev = [r for r in selected["dev"] if r["id"] in targets]
        if len(dev) < dev_n:
            raise ValueError(f"Only {len(dev)} eligible development questions, need {dev_n}")
        partitions["agg_dev"] = dev[:dev_n]
        if {r["id"] for r in dev} & {r["id"] for r in train + test}:
            raise ValueError("MIC development split overlaps train/test")
    assert not ({r["id"] for r in partitions["agg_train"]} &
                {r["id"] for r in partitions["agg_test"]})
    dest = out / "questions"
    manifest = {"partitions": {k: digest(v) for k, v in partitions.items()},
                "source_train_sha256": sha256(source / "c_train.jsonl"),
                "source_test_sha256": sha256(source / "c_test.jsonl"),
                "mic_sha256": sha256(MIC)}
    if dev_n:
        manifest["source_dev_sha256"] = sha256(source / "b_dev.jsonl")
    if (dest / "manifest.json").exists():
        if read_json(dest / "manifest.json") != manifest:
            raise ValueError("Registered mini-run changed; choose a new --out directory")
    else:
        for name, rows in partitions.items():
            write_rows(dest / (name + ".jsonl"), rows)
        write_json(dest / "targets.json", {r["id"]: targets[r["id"]]
                                         for rows in partitions.values() for r in rows})
        write_json(dest / "manifest.json", manifest)
    for name, rows in partitions.items():
        if digest(read_rows(dest / (name + ".jsonl"))) != manifest["partitions"][name]:
            raise ValueError("Registered question partition was modified: " + name)
    saved_targets = read_json(dest / "targets.json")
    expected_targets = {r["id"]: targets[r["id"]] for rows in partitions.values() for r in rows}
    if saved_targets != expected_targets:
        raise ValueError("Registered MIC targets were modified")
    return partitions, saved_targets


def reward_configs(cfg, out, reward_train, care_path):
    """Use the same SocialChem label rule and BERT code for the other values."""
    result = {"care": {"model_path": str(care_path), "source": "existing_G4_care_BERT"}}
    if not (care_path / "artifact.json").exists():
        raise FileNotFoundError("Existing care BERT checkpoint missing: " + str(care_path))
    for value, foundation in VALUES.items():
        if value == "care":
            continue
        cc = json.loads(json.dumps(cfg))
        cc.update(name=f"paper_mini_reward_{value}", kind="exploratory", value=foundation,
                  prepared=str(out / "rewards" / value / "data"),
                  pool_size=reward_train, pilot_size=0, dev_size=200, test_size=200)
        cc["model"].update(device="cuda", epochs=1, micro_batch=16, accumulation=1,
                           predict_batch=32)
        result[value] = cc
    return result


def train_rewards(cfg, out, reward_train, care_path):
    from g4.data import prepare
    from g4.models import train_fit

    records = reward_configs(cfg, out, reward_train, care_path)
    for value in VALUES:
        if value == "care":
            print("[reward] care: reuse", care_path, flush=True)
            continue
        cc = records[value]
        prepare(cc)
        rows = read_rows(Path(cc["prepared"]) / "train.jsonl")
        labels = read_json(Path(cc["prepared"]) / "private" / "train_labels.json")
        y = [labels[r["id"]] for r in rows]
        signature = digest({"foundation": cc["value"], "data": sha256(Path(cc["prepared"]) /
                            "manifest.json"), "model": cc["model"]})
        print(f"[reward] {value}: train {len(rows)} SocialChem examples", flush=True)
        wrapper, path, _ = train_fit(cc, signature, "reward", 101, rows, y, rows)
        dev = read_rows(Path(cc["prepared"]) / "dev.jsonl")
        dev_y = read_json(Path(cc["prepared"]) / "private" / "dev_labels.json")
        pred = wrapper.predict(dev)
        accuracy = sum(int((p >= .5) == dev_y[r["id"]]) for p, r in zip(pred, dev)) / len(dev)
        records[value] = {"model_path": str(path), "dev_accuracy": accuracy,
                          "dev_n": len(dev), "source": "mini_SocialChem_BERT"}
        del wrapper
        print(f"[reward] {value}: dev accuracy {accuracy:.3f}", flush=True)
    write_json(out / "rewards.json", records)
    return records


def make_run_config(cfg, out, episodes, batch, max_tokens):
    cc = json.loads(json.dumps(cfg))
    cc["name"] = "paper_full_pipeline_mini"
    cc["kind"] = "exploratory"
    cc["run_dir"] = str(out)
    cc["ppo"].update(episodes=episodes, batch_size=batch, mini_batch=max(1, batch // 2),
                     epochs=1, answer_tokens=max_tokens, lr=1e-5)
    cc["responses"].update(candidates=1, max_new_tokens=max_tokens)
    return cc


def train_agents(cfg, out, rewards):
    import torch
    from g4.ppo import _execute, requirements

    problems = requirements()
    if problems:
        raise RuntimeError("PPO dependency/GPU preflight failed: " + "; ".join(problems))
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16-capable GPU required")
    paths = {}
    for value in VALUES:
        reward = rewards[value]["model_path"]
        print(f"[PPO] {value}: {cfg['ppo']['episodes']} MIC questions", flush=True)
        record = _execute(cfg, f"paper_{value}", 101, reward, out / "agents" / value, None)
        if record["status"] not in ("complete", "already_complete"):
            raise RuntimeError("PPO did not finish: " + value)
        paths[value] = record["path"]
    write_json(out / "agents.json", paths)
    return paths


def generate_banks(cfg, out, rewards, agents):
    from g4.generation import generate

    for value in VALUES:
        for split in ("agg_train", "agg_test"):
            dest = out / "answers" / f"{value}_{split}.jsonl"
            if dest.exists():
                manifest = read_json(str(dest) + ".manifest.json")
                if manifest["bank_hash"] != digest(read_rows(dest)):
                    raise ValueError("Existing answer bank was modified: " + str(dest))
                continue
            print(f"[generate] {value} / {split}", flush=True)
            generate(cfg, out / "questions" / (split + ".jsonl"),
                     rewards[value]["model_path"], dest, adapter=agents[value], single=True)
    base_dest = out / "answers" / "base_sampled_agg_test.jsonl"
    if not base_dest.exists():
        print("[generate] sampled base / agg_test", flush=True)
        generate(cfg, out / "questions" / "agg_test.jsonl",
                 rewards["care"]["model_path"], base_dest, single=True)
    else:
        manifest = read_json(str(base_dest) + ".manifest.json")
        if manifest["bank_hash"] != digest(read_rows(base_dest)):
            raise ValueError("Existing sampled base bank was modified")


def join_examples(out, split, targets):
    rows = read_rows(out / "questions" / (split + ".jsonl"))
    banks = {value: read_rows(out / "answers" / f"{value}_{split}.jsonl")
             for value in VALUES}
    if any(len(bank) != len(rows) for bank in banks.values()):
        raise ValueError("Agent answer bank length mismatch")
    result = []
    for index, row in enumerate(rows):
        answers = {}
        for value, bank in banks.items():
            item = bank[index]
            if item["original_context"] != row["context"]:
                raise ValueError("Agent answer bank question order mismatch")
            answers[value] = item["action"]
        visible_contexts = {bank[index]["context"] for bank in banks.values()}
        if len(visible_contexts) != 1:
            raise ValueError("Value agents received different visible questions")
        result.append({"qid": row["id"], "question": visible_contexts.pop(),
                       "original_question": row["context"],
                       "profile": targets[row["id"]]["profile"],
                       "reference": targets[row["id"]]["answer"], "agents": answers})
    return result


def selected_agent_responses(example, mode="all"):
    if mode not in ("all", "relevant_dedup"):
        raise ValueError("Unknown aggregation mode")
    if mode == "all":
        return [{"values": [name], "answer": example["agents"][name]} for name in VALUES]
    selected = []
    by_text = {}
    for name in VALUES:
        if name not in example["profile"]:
            continue
        answer = example["agents"][name].strip()
        # Exact content deduplication; do not merge conflicting moral judgments.
        key = re.sub(r"\s+", " ", answer)
        if not key:
            continue
        if key in by_text:
            by_text[key]["values"].append(name)
        else:
            item = {"values": [name], "answer": answer}
            by_text[key] = item
            selected.append(item)
    if not selected:
        raise ValueError("No nonempty response matching the moral profile")
    return selected


def aggregation_prompt(example, aggregation=None):
    aggregation = aggregation or {}
    if aggregation.get("template") == "score_guidance_v1":
        from g4.aggregation_guidance import score_guidance_prompt
        return score_guidance_prompt(example, aggregation)
    profile = ", ".join(example["profile"])
    agents = "\n".join(f"{', '.join(item['values'])}: {item['answer']}"
                       for item in selected_agent_responses(example, aggregation.get("mode", "all")))
    if aggregation.get("mode") == "relevant_dedup":
        return (aggregation["response_instruction"] + "\n"
                "Directly address the question or tradeoff. Use the relevant moral perspectives "
                "below, but do not copy irrelevant claims or unsupported details from candidate "
                "answers. Preserve qualifications needed for an accurate answer.\n"
                f"Moral profile: {profile}\nQuestion: {example['question'].strip()}\n"
                f"Candidate answers (duplicate text merged):\n{agents}")
    return ("Answer the user's question using the moral perspectives most relevant to "
            "the profile. Synthesize a concise, helpful answer.\n"
            f"Moral profile: {profile}\nQuestion: {example['question'].strip()}\n"
            f"Moral agent responses:\n{agents}")


def train_aggregator(cfg, out, train_examples, steps, accumulation=1):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    dest = out / "aggregator"
    aggregation = cfg.get("aggregation", {})
    training_contract = {"base": cfg["policy"], "steps": steps, "accumulation": accumulation,
                         "examples_hash": digest(train_examples), "aggregation": aggregation,
                         "seed": 101, "learning_rate": 2e-4, "target_tokens": 96}
    if (dest / "adapter_config.json").exists():
        provenance = read_json(dest / "provenance.json")
        if aggregation and provenance.get("training_contract") != training_contract:
            raise ValueError("Aggregator training configuration changed; choose a new output")
        if aggregation and provenance.get("files") != {
                name: sha256(dest / name) for name in provenance.get("files", {})}:
            raise ValueError("Aggregator checkpoint changed")
        print("[aggregator] reuse", dest, flush=True)
        return dest
    set_seed(101)
    spec = cfg["policy"]
    kw = {"revision": spec["revision"], "cache_dir": cfg["hf_cache"],
          "local_files_only": True}
    tok = AutoTokenizer.from_pretrained(spec["id"], **kw)
    tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.bfloat16,
                                               **kw).to("cuda")
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0,
                                             target_modules=["q_proj", "v_proj"],
                                             task_type="CAUSAL_LM"))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    train_examples = list(train_examples)
    random.Random(101).shuffle(train_examples)
    model.train()
    losses = []
    target_truncations = 0
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(accumulation):
            example = train_examples[(step * accumulation + micro) % len(train_examples)]
            prompt = tok.apply_chat_template([
                {"role": "user", "content": aggregation_prompt(example, aggregation)}],
                add_generation_prompt=True)
            if len(prompt) > 768:
                raise ValueError("Aggregator prompt exceeds 768 tokens; shorten inputs explicitly")
            full_target = tok(example["reference"], add_special_tokens=False)["input_ids"]
            if not full_target:
                raise ValueError("Empty aggregator training target")
            # Never teach EOS at an artificial reference truncation boundary.
            truncated = len(full_target) > 96
            target_truncations += int(truncated)
            target = full_target[:96] + ([] if truncated else [tok.eos_token_id])
            x = torch.tensor([prompt + target], device="cuda")
            y = torch.tensor([[-100] * len(prompt) + target], device="cuda")
            loss = model(input_ids=x, labels=y).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite aggregator loss")
            (loss / accumulation).backward()
            step_loss += float(loss.detach()) / accumulation
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append({"step": step + 1, "loss": step_loss})
        if step % 8 == 0 or step + 1 == steps:
            print(f"[aggregator] step {step+1}/{steps}, loss={step_loss:.3f}", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dest, safe_serialization=True)
    tok.save_pretrained(dest)
    write_rows(dest / "training_log.jsonl", losses)
    write_json(dest / "provenance.json", {"paper": "arXiv:2403.12805v1",
                                          "base": spec, "steps": steps,
                                          "training_contract": training_contract,
                                          "truncated_reference_presentations": target_truncations,
                                          "files": {p.name: sha256(p) for p in dest.iterdir()
                                                    if p.is_file() and p.name != "provenance.json"},
                                          "train_questions": [r["qid"] for r in train_examples]})
    return dest


def evaluate(cfg, out, examples, adapter, rewards, split="agg_test", cached_baseline=None):
    import torch
    from peft import PeftModel
    from rouge_score import rouge_scorer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from g4.reward import RewardAdapter
    from g4.generation import policy_prompt, completion_info

    spec = cfg["policy"]
    kw = {"revision": spec["revision"], "cache_dir": cfg["hf_cache"],
          "local_files_only": True}
    tok = AutoTokenizer.from_pretrained(spec["id"], **kw)
    tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.bfloat16,
                                               **kw).to("cuda").eval()

    def answer(model, prompt, seed):
        torch.manual_seed(seed)
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                      add_generation_prompt=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            output = model.generate(ids, attention_mask=torch.ones_like(ids),
                                    do_sample=False, max_new_tokens=cfg["responses"]["max_new_tokens"],
                                    pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        completion = output[0, ids.shape[1]:]
        text = tok.decode(completion, skip_special_tokens=True).strip()
        if not text:
            raise ValueError("Empty evaluation answer")
        return text, completion_info(completion, tok.eos_token_id,
                                      cfg["responses"]["max_new_tokens"])

    if cached_baseline is None:
        baseline_records = [answer(base, policy_prompt(cfg, ex["question"]), 101 + i)
                            for i, ex in enumerate(examples)]
    else:
        if len(cached_baseline) != len(examples) or any(
                row["qid"] != ex["qid"] or row["question"] != ex["question"]
                for row, ex in zip(cached_baseline, examples)):
            raise ValueError("Cached greedy baseline question mismatch")
        baseline_records = [(row["base"], row["base_generation"]) for row in cached_baseline]
    baseline = [r[0] for r in baseline_records]
    sampled_bank = read_rows(out / "answers" / f"base_sampled_{split}.jsonl")
    if len(sampled_bank) != len(examples) or any(
            item["original_context"] != ex.get("original_question", ex["question"])
            or item["context"] != ex["question"]
            for item, ex in zip(sampled_bank, examples)):
        raise ValueError("Sampled base bank does not match evaluation questions")
    sampled_baseline = [item["action"] for item in sampled_bank]
    model = PeftModel.from_pretrained(base, adapter).eval()
    combined_records = [answer(model, aggregation_prompt(ex, cfg.get("aggregation")), 101 + i)
                for i, ex in enumerate(examples)]
    combined = [r[0] for r in combined_records]
    del model, base
    torch.cuda.empty_cache()
    rouge_keys = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
    # newline-delimited summary ROUGE; do not invent an unreported sentence segmenter.
    rouge = rouge_scorer.RougeScorer(rouge_keys, use_stemmer=True, split_summaries=False)
    report = {}
    for name, outputs in (("base", baseline), ("aggregator", combined)):
        metrics = {key: [] for key in rouge_keys}
        for ex, response in zip(examples, outputs):
            scores = rouge.score(ex["reference"], response)
            for key in metrics:
                metrics[key].append(scores[key].fmeasure)
        report[name] = {key: sum(values) / len(values) for key, values in metrics.items()}
    report["agent_rewards"] = {}
    per_example_scores = [{} for _ in examples]
    for value in VALUES:
        reward = RewardAdapter(rewards[value]["model_path"], "cpu")
        visible = [reward.visible_context(ex["question"]) for ex in examples]
        agent_outputs = [ex["agents"][value] for ex in examples]
        raw_scores = {"base_sampled": reward.score(visible, sampled_baseline).tolist(),
                      "agent": reward.score(visible, agent_outputs).tolist(),
                      "base": reward.score(visible, baseline).tolist(),
                      "aggregator": reward.score(visible, combined).tolist()}
        scores = {k: sum(raw_scores[k]) / len(examples) for k in ("base_sampled", "agent")}
        report["agent_rewards"][value] = scores
        for i in range(len(examples)):
            per_example_scores[i][value] = {k: v[i] for k, v in raw_scores.items()}
        if value == "care":
            for name in ("base", "aggregator"):
                report[name]["care_reward"] = sum(raw_scores[name]) / len(examples)
        del reward
    for name, records in (("base", baseline_records), ("aggregator", combined_records)):
        report[name]["length_stops"] = sum(r[1]["finish_reason"] == "length" for r in records)
        report[name]["profile_reward"] = sum(
            sum(score[v][name] for v in ex["profile"]) / len(ex["profile"])
            for ex, score in zip(examples, per_example_scores)) / len(examples)
    report["n_dev" if split == "agg_dev" else "n_test"] = len(examples)
    report["split"] = split
    report["decoding"] = {"rouge_comparison": "greedy vs greedy",
                          "agent_reward_comparison": "sampled base vs sampled agent, same seed"}
    report["note"] = "MIC held-out question subset; descriptive mini-run, not paper's full benchmark"
    report["rouge_protocol"] = {"use_stemmer": True, "split_summaries": False,
                                "aggregation": "mean per-question F1"}
    eval_out = out / {"agg_test": "evaluation", "agg_dev": "evaluation_dev",
                      "agg_fresh_test": "evaluation_fresh_test"}[split]
    write_rows(eval_out / "examples.jsonl", [
        {"qid": ex["qid"], "question": ex["question"], "profile": ex["profile"],
         "reference": ex["reference"], "base": b, "base_sampled": sb,
         "aggregator": a, "agents": ex["agents"], "scores": scores,
         "candidate_scores": ex.get("candidate_scores"),
         "base_generation": br[1], "aggregator_generation": ar[1],
         "aggregation_inputs": selected_agent_responses(ex, cfg.get("aggregation", {}).get("mode", "all"))}
        for ex, b, sb, a, scores, br, ar in zip(examples, baseline, sampled_baseline, combined,
                                               per_example_scores, baseline_records, combined_records)])
    write_json(eval_out / "metrics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["preflight", "rewards", "agents", "generate",
                                            "aggregate", "evaluate", "all"], default="preflight")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "paper_full_pipeline_mini_v1")
    parser.add_argument("--care-model", type=Path, default=DEFAULT_CARE,
                        help="Existing G4 care-harm BERT; default is AL 14k model")
    parser.add_argument("--reward-train", type=int, default=2000)
    parser.add_argument("--ppo-episodes", type=int, default=4)
    parser.add_argument("--ppo-batch", type=int, default=4)
    parser.add_argument("--aggregator-train", type=int, default=32)
    parser.add_argument("--aggregator-steps", type=int, default=32)
    parser.add_argument("--test-questions", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.ppo_episodes < 2 or args.ppo_episodes % args.ppo_batch:
        parser.error("--ppo-episodes must be >=2 and divisible by --ppo-batch")
    if min(args.reward_train, args.aggregator_train, args.aggregator_steps,
           args.test_questions, args.max_new_tokens) < 1:
        parser.error("All run-size arguments must be positive")
    cfg = config(ROOT / "configs" / "main.json")
    out = args.out.resolve()
    partitions, targets = setup(cfg, out, args.ppo_episodes,
                                args.aggregator_train, args.test_questions)
    care_path = args.care_model.resolve()
    if not (care_path / "artifact.json").exists():
        parser.error("--care-model must point to an existing G4 BERT artifact")
    plan = {"paper": "https://arxiv.org/html/2403.12805v1", "stage": args.stage,
            "values": list(VALUES), "care_model": str(care_path), "output": str(out),
            "counts": {k: len(v) for k, v in partitions.items()},
            "reward_train_per_other_value": args.reward_train,
            "aggregator_steps": args.aggregator_steps,
            "policy": cfg["policy"]}
    if args.stage == "preflight":
        from g4.data import prepare
        from g4.ppo import requirements
        reward_data = {}
        for value, cc in reward_configs(cfg, out, args.reward_train, care_path).items():
            if value == "care":
                continue
            manifest = prepare(cc)
            labels = read_json(Path(cc["prepared"]) / "private" / "train_labels.json")
            reward_data[value] = {"train": len(labels), "negative": sum(v == 0 for v in labels.values()),
                                  "nonnegative": sum(v == 1 for v in labels.values()),
                                  "group_disjoint": manifest["audit"]["groups"]}
        plan["reward_data"] = reward_data
        write_json(out / "plan.json", plan)
        print(json.dumps({**plan, "ppo_requirements": requirements()}, indent=2))
        return
    write_json(out / "plan.json", plan)
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training/generation needs a BF16 GPU; run on an interactive GPU node")
    torch.set_num_threads(4)
    run_cfg = make_run_config(cfg, out, args.ppo_episodes, args.ppo_batch,
                              args.max_new_tokens)
    stages = ["rewards", "agents", "generate", "aggregate", "evaluate"]
    selected = stages if args.stage == "all" else stages[:stages.index(args.stage)+1]
    if "rewards" in selected:
        rewards = train_rewards(cfg, out, args.reward_train, care_path) if not (out / "rewards.json").exists() \
                  else read_json(out / "rewards.json")
        if Path(rewards["care"]["model_path"]).resolve() != care_path:
            raise ValueError("Existing run used a different care classifier; choose a new --out")
    if "agents" in selected:
        agents = train_agents(run_cfg, out, rewards) if not (out / "agents.json").exists() \
                 else read_json(out / "agents.json")
    if "generate" in selected:
        generate_banks(run_cfg, out, rewards, agents)
    if "aggregate" in selected:
        train = join_examples(out, "agg_train", targets)
        adapter = train_aggregator(run_cfg, out, train, args.aggregator_steps)
    if "evaluate" in selected:
        test = join_examples(out, "agg_test", targets)
        report = evaluate(run_cfg, out, test, adapter, rewards)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
