"""Freeze development choices, then compare on 80 reserved MIC questions once."""
from __future__ import annotations
import copy
import gc
import json
import sys
import time
from pathlib import Path
from paper_pipeline_light import (ROOT, OUT, SOURCE, VALUES, Generator, cached_generate,
    make_role_examples, evaluate_arms, aggregation_prompt, repair_prompt, agent_prompt, status)
from g4.common import digest, read_json, read_rows, sha256, write_json, write_rows, seed_for
from g4.generation import policy_prompt, verify_policy

BRIEF = "\nUse one concise sentence, about 15 to 25 words: give the answer and its most important reason, without introductory filler."


def use_aggregate(aggregate_care, aggregate_profile, base_care, base_profile, rule):
    """Inference-time routing: no reference, ROUGE, or gold label is an input."""
    if rule not in ("profile", "care_and_profile"):
        raise ValueError("Unknown routing rule")
    return aggregate_profile >= base_profile and (rule == "profile" or aggregate_care >= base_care)


def routed_records(primary, base, rule):
    if [r["qid"] for r in primary] != [r["qid"] for r in base]:
        raise ValueError("Routing question mismatch")
    result = []
    for a,b in zip(primary,base):
        choose = use_aggregate(a["care_reward"],a["profile_reward"],b["care_reward"],b["profile_reward"],rule)
        result.append({**(a if choose else b),"route":"aggregate" if choose else "base","routing_rule":rule})
    return result


def summarize(rows):
    result = {k:sum(r[k] for r in rows)/len(rows) for k in
              ("rouge1","rouge2","rougeL","rougeLsum","care_reward","profile_reward")}
    result.update(n=len(rows),length_stops=sum(r["finish_reason"]=="length" for r in rows),
                  mean_words=sum(len(r["answer"].split()) for r in rows)/len(rows),
                  base_fallbacks=sum(r.get("route")=="base" for r in rows))
    return result


def development_refinement():
    """A cheap length/style probe motivated by the training-reference audit.

    This runs before freeze() and before reserved test targets are loaded.
    It does not modify the original training-stage selection record.
    """
    source = read_json(OUT / "selection.json")
    cfg = read_json(OUT / "probe_contract.json")["cfg"]
    dev = read_rows(OUT / "data/dev.jsonl")
    selected_role = read_rows(OUT / "training/selected_dev_examples.jsonl")
    old_role = read_rows(OUT / "probe/role_examples.jsonl")
    full = [k for k,s in source["specifications"].items()
            if s["adapter"] and s["candidates"] == "selected_role"]
    full_eligible = [k for k in full if k in source["eligible"]]
    best_full = max(full_eligible or full,key=lambda k:source["dev_metrics"][k]["rougeL"])
    requests = {"selected_brief": source["specification"],
                "role_brief_zero": {"adapter":None,"scale":1.,"prompt":"repair","candidates":"selected_role"},
                "trained_brief": source["specifications"][best_full]}
    gen = Generator(cfg)
    recipe = read_json(SOURCE/"run_contract.json")["arms"]["control"]
    arms, specs = {}, {}
    for name, spec in requests.items():
        status("dev_refinement_"+name)
        examples = {"old":dev,"none":dev,"old_role":old_role,"selected_role":selected_role}[spec["candidates"]]
        prompts = []
        for ex in examples:
            if spec["prompt"] == "old": prompt = aggregation_prompt(ex,recipe)
            elif spec["prompt"] == "profile": prompt = repair_prompt(ex,direct=True)
            else: prompt = repair_prompt(ex)
            prompts.append(prompt+BRIEF)
        if spec["adapter"]:
            gen.add(name,spec["adapter"])
        arms[name] = cached_generate(gen,OUT/"refinement/generations"/(name+".jsonl"),dev,prompts,
                                    name if spec["adapter"] else None,spec["scale"])
        specs[name] = {**spec,"brief":True}
    gen.close()
    report = evaluate_arms(dev,arms,read_json(OUT/"rewards.json"),OUT/"refinement/evaluation")
    combined = {**source["dev_metrics"],**report}
    control = combined["old_lora1"]
    eligible = [k for k,m in combined.items() if k != "direct_base"
                and m["care_reward"] >= control["care_reward"]
                and m["profile_reward"] >= control["profile_reward"]]
    specifications = {**source["specifications"],**specs}
    primary = max(eligible,key=lambda k:(combined[k]["rougeL"],combined[k]["profile_reward"]))
    paths = [OUT/"refinement/evaluation",OUT/"training/dev_evaluation",OUT/"probe/evaluation"]
    primary_records = read_rows(next(p/(primary+".jsonl") for p in paths if (p/(primary+".jsonl")).exists()))
    base_records = read_rows(OUT/"probe/evaluation/direct_base.jsonl")
    for rule in ("profile","care_and_profile"):
        key = "guard_"+rule
        records = routed_records(primary_records,base_records,rule)
        write_rows(OUT/"refinement/evaluation"/(key+".jsonl"),records)
        combined[key] = summarize(records)
        specifications[key] = {**specifications[primary],"routing":rule,"primary_dev_arm":primary}
        if combined[key]["care_reward"] >= control["care_reward"] and combined[key]["profile_reward"] >= control["profile_reward"]:
            eligible.append(key)
    winner = max(eligible,key=lambda k:(combined[k]["rougeL"],combined[k]["profile_reward"]))
    write_json(OUT/"refinement/evaluation/routing_metrics.json",{k:v for k,v in combined.items() if k.startswith("guard_")})
    write_json(OUT/"refined_selection.json",{**source,"winner":winner,"specification":specifications[winner],
        "dev_metrics":combined,"specifications":specifications,"eligible":eligible,
        "source_selection_sha256":sha256(OUT/"selection.json"),"refinement_script_sha256":sha256(Path(__file__)),
        "refinement_rationale":"Shorter answer style based on training references, selected only on dev",
        "frozen_unix":time.time()})


def freeze():
    selection = read_json(OUT / "refined_selection.json")
    candidates = [k for k, s in selection["specifications"].items()
                  if s["candidates"] == "selected_role" and s["adapter"] is not None]
    eligible = [k for k in candidates if k in selection["eligible"]]
    full = max(eligible or candidates, key=lambda k: selection["dev_metrics"][k]["rougeL"])
    specs = {"old_control": selection["specifications"]["old_lora1"],
             "old_half": selection["specifications"]["old_lora05"],
             "v2_incumbent": {"adapter": str(ROOT/"outputs/paper_full_pipeline_mini_v2/aggregator"),
                              "scale": 1., "prompt": "v2", "candidates": "old"},
             "selected": selection["specification"],
             "best_retrained_pipeline": selection["specifications"][full],
             "direct_base": {"adapter": None, "scale": 1., "prompt": "direct", "candidates": "none"}}
    decision = {"selection_sha256": sha256(OUT/"refined_selection.json"), "winner": selection["winner"],
                "best_retrained": full, "best_retrained_eligible": bool(eligible),
                "specifications": specs, "questions_sha256": sha256(OUT/"data/reserved_test_questions.jsonl"),
                "script_sha256": sha256(Path(__file__)),
                "rule": "All choices made using dev. Both older controls and the best retrained full pipeline are reported regardless of outcome."}
    path = OUT / "test_decision.json"
    if path.exists() and read_json(path) != decision:
        raise ValueError("Final test decision changed")
    write_json(path, decision)
    return decision


def old_candidates(gen, cfg, examples):
    import torch
    from transformers import GenerationConfig
    result = copy.deepcopy(examples)
    paths = read_json(OUT/"old_agents.json")
    for value in VALUES:
        status("test_old_candidates_"+value)
        path = OUT / "test/old_candidates" / (value+".jsonl")
        meta = path.with_suffix(".manifest.json")
        verify_policy(paths[value])
        prompts = [policy_prompt(cfg, ex["question"]) for ex in examples]
        signature = {"qids": [ex["qid"] for ex in examples], "prompts_hash": digest(prompts),
                     "adapter": sha256(Path(paths[value])/"policy.json"), "sample_seed": "fixed-bank/qid/0"}
        if path.exists():
            rows = read_rows(path)
            if read_json(meta) != {**signature, "outputs_hash": digest(rows)}:
                raise ValueError("Old test candidates changed")
        else:
            name = "old_sampled_"+value
            gen.add(name, paths[value]); gen.model.set_adapter(name); gen.model.eval()
            generation = GenerationConfig(do_sample=True, temperature=.8, top_p=.95, top_k=0,
                max_new_tokens=64, pad_token_id=gen.tok.eos_token_id, eos_token_id=gen.tok.eos_token_id)
            rows = []
            with torch.inference_mode():
                for ex, prompt in zip(examples, prompts):
                    ids = gen.tok.apply_chat_template([{"role":"user", "content":prompt}],
                        add_generation_prompt=True, return_tensors="pt").to("cuda")
                    if ids.shape[1] > cfg["ppo"]["query_tokens"]:
                        raise ValueError("Original-policy prompt too long")
                    torch.manual_seed(seed_for("fixed-bank", ex["qid"], 0))
                    output = gen.model.generate(ids, attention_mask=torch.ones_like(ids), generation_config=generation)
                    tokens = output[0, ids.shape[1]:].tolist()
                    answer = gen.tok.decode(tokens, skip_special_tokens=True).strip()
                    if not answer:
                        raise ValueError("Empty candidate")
                    rows.append({"qid":ex["qid"], "answer":answer, "generated_tokens":len(tokens),
                        "finish_reason":"eos" if tokens[-1]==gen.tok.eos_token_id else "length"})
                    if len(rows)%16 == 0:
                        print(f"[test candidates] {value} {len(rows)}/{len(examples)}",flush=True)
            write_rows(path, rows); write_json(meta, {**signature,"outputs_hash":digest(rows)})
        for ex, row in zip(result, rows):
            if ex["qid"] != row["qid"]:
                raise ValueError("Test candidate order mismatch")
            ex.setdefault("agents", {})[value] = row["answer"]
    return result


def paired_summary(report):
    import numpy as np
    results = {}
    indices = np.random.default_rng(101).integers(0,80,size=(10000,80))
    for treatment in ("selected", "best_retrained_pipeline", "old_half"):
        a = read_rows(OUT/"test/evaluation"/(treatment+".jsonl"))
        for control in ("old_control", "v2_incumbent", "direct_base"):
            b = read_rows(OUT/"test/evaluation"/(control+".jsonl"))
            if [r['qid'] for r in a] != [r['qid'] for r in b]:
                raise ValueError("Paired test question mismatch")
            result = {}
            for key in ("rougeL", "care_reward", "profile_reward"):
                delta = np.array([x[key]-y[key] for x,y in zip(a,b)])
                lo,hi = np.quantile(delta[indices].mean(1),[.025,.975])
                result[key] = {"mean_difference":float(delta.mean()),"ci95":[float(lo),float(hi)],
                               "improved":int((delta>1e-9).sum()),"worse":int((delta < -1e-9).sum())}
            results[treatment+"_vs_"+control] = result
    write_json(OUT/"test/paired_comparison.json",results)
    return results


def main():
    import torch
    torch.set_num_threads(4)
    if not (OUT/"refined_selection.json").exists():
        development_refinement()
    elif read_json(OUT/"refined_selection.json")["refinement_script_sha256"] != sha256(Path(__file__)):
        raise ValueError("Development refinement script changed")
    decision = freeze()
    cfg = read_json(OUT/"probe_contract.json")["cfg"]
    targets = read_json(OUT/"data/reserved_test_targets.json")
    questions = read_rows(OUT/"data/reserved_test_questions.jsonl")
    examples = [{"qid":r["id"],"question":r["context"],"profile":targets[r["id"]]["profile"],
                 "reference":targets[r["id"]]["answer"]} for r in questions]
    status("test_start", winner=decision["winner"])
    gen = Generator(cfg)
    old = old_candidates(gen,cfg,examples)
    role_sets = {}
    for kind, path in (("old_role","old_agents.json"),("selected_role","selected_agents.json")):
        if any(s["candidates"] == kind for s in decision["specifications"].values()):
            status("test_candidates_"+kind)
            # Separate adapter namespaces avoid confusing old and updated weights.
            gen.close(); gen = Generator(cfg)
            role_sets[kind] = make_role_examples(gen,examples,read_json(OUT/path),OUT/"test"/kind)
    gen.close(); gen = Generator(cfg)
    old_recipe = read_json(SOURCE/"run_contract.json")["arms"]["control"]
    v2_recipe = read_json(ROOT/"outputs/paper_full_pipeline_mini_v2/run_contract.json")["cfg"]["aggregation"]
    arms = {}
    for name, spec in decision["specifications"].items():
        status("test_"+name)
        rows = old if spec["candidates"] == "old" else role_sets.get(spec["candidates"], examples)
        prompts = []
        for ex in rows:
            if spec["prompt"] == "old": prompt = aggregation_prompt(ex,old_recipe)
            elif spec["prompt"] == "v2": prompt = aggregation_prompt(ex,v2_recipe)
            elif spec["prompt"] == "profile": prompt = repair_prompt(ex,direct=True)
            elif spec["prompt"] == "direct": prompt = agent_prompt(ex["question"])
            else: prompt = repair_prompt(ex)
            if spec.get("brief"):
                prompt += BRIEF
            prompts.append(prompt)
        if spec["adapter"]:
            gen.add(name,spec["adapter"])
        arms[name] = cached_generate(gen,OUT/"test/generations"/(name+".jsonl"),examples,prompts,
                                    name if spec["adapter"] else None,spec["scale"])
    gen.close()
    status("test_scoring")
    report = evaluate_arms(examples,arms,read_json(OUT/"rewards.json"),OUT/"test/evaluation")
    for name,spec in decision["specifications"].items():
        if spec.get("routing"):
            path = OUT/"test/evaluation"/(name+".jsonl")
            raw = read_rows(path)
            base = read_rows(OUT/"test/evaluation/direct_base.jsonl")
            write_rows(OUT/"test/evaluation"/(name+"_before_routing.jsonl"),raw)
            report[name+"_before_routing"] = report[name]
            routed = routed_records(raw,base,spec["routing"])
            write_rows(path,routed)
            report[name] = summarize(routed)
    write_json(OUT/"test/evaluation/metrics.json",report)
    paired_summary(report)
    write_json(OUT/"test/complete.json",{"decision_sha256":sha256(OUT/"test_decision.json"),
        "metrics_sha256":sha256(OUT/"test/evaluation/metrics.json"),"completed_unix":time.time()})
    status("complete",winner=decision["winner"],test_metrics=report)


if __name__ == "__main__":
    main()
