"""Budget loop; recovery cannot alter query accounting or training identities."""
import gc
import importlib.metadata
from pathlib import Path
import random
import time
import numpy as np
from .common import (code_hash, digest, event, identity, process_lock, read_json, read_rows,
                     sha256, write_json, write_rows)
from .data import verify
from .models import load_model, train_fit
from .oracle import LabelStore
from .metrics import scores

def freeze(cfg):
    verify(cfg)
    root = Path(cfg["run_dir"])
    token = identity(cfg)
    if cfg["kind"] == "formal":
        preflight = read_json(root / "preflight.json")
        if preflight["identity"] != token or not preflight["cuda_passed"] or preflight["steps"] < 100:
            raise ValueError("Formal GPU preflight missing or stale")
    env = {}
    for p in ("numpy", "scikit-learn", "torch", "transformers"):
        try:
            env[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            env[p] = None
    protocol = {"identity": token, "config": cfg, "code_hash": code_hash(),
                "environment": env, "test_opened": False}
    path = root / "protocol.json"
    if path.exists():
        previous = read_json(path)
        if previous["identity"] != token or previous["environment"] != env:
            raise ValueError("Existing protocol differs; choose another run directory")
        return previous
    if root.exists() and (root / "index.json").exists():
        raise ValueError("Cannot register an already trained experiment")
    write_json(path, protocol)
    return protocol

def check_protocol(cfg):
    protocol = read_json(Path(cfg["run_dir"]) / "protocol.json")
    if protocol["identity"] != identity(cfg):
        raise ValueError("Code, data or config changed; register a new run")
    for package, expected in protocol["environment"].items():
        if expected is not None and importlib.metadata.version(package) != expected:
            raise ValueError("Environment changed: " + package)
    return protocol

def choose(ids, probabilities, amount):
    if amount < 0 or amount > len(ids):
        raise ValueError("Invalid query amount")
    p = np.asarray(probabilities)
    if p.ndim != 1 or len(p) != len(ids) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid selection probabilities")
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (abs(float(p[i])-.5), ids[i]))[:amount]]

def run(cfg, stop_after=None, worker_seed=None, worker_arm=None):
    root = Path(cfg["run_dir"])
    parallel = worker_seed is not None or worker_arm is not None
    if parallel:
        if worker_seed not in cfg["seeds"] or worker_arm not in ("shared","full","random","uncertainty"):
            raise ValueError("Unknown parallel task")
        registration = read_json(root / "parallel.json")
        if registration["identity"] != identity(cfg):
            raise ValueError("Parallel registration changed")
        state_root = root / "workers" / f"s{worker_seed}_{worker_arm}"
    else:
        if (root / "parallel.json").exists():
            raise ValueError("Use registered workers for this parallel run")
        state_root = root
    with process_lock(state_root):
        verify(cfg)
        protocol = check_protocol(cfg)
        if protocol["test_opened"]:
            raise ValueError("Test already opened; experiment is sealed")
        run_id = protocol["identity"]
        prepared = Path(cfg["prepared"])
        pool = read_rows(prepared / "train.jsonl")
        dev = read_rows(prepared / "dev.jsonl")
        dev_y = read_json(prepared / "private/dev_labels.json")
        lookup = {r["id"]: r for r in pool}
        ids = sorted(lookup)
        index_path = state_root / "index.json"
        index = read_json(index_path) if index_path.exists() else {}
        if parallel and worker_arm in ("random","uncertainty") and not index:
            shared_root = root / "workers" / f"s{worker_seed}_shared"
            if read_json(shared_root / "completed.json")["identity"] != run_id:
                raise ValueError("Shared initialization not completed")
            index = read_json(shared_root / "index.json")
        budgets = [round(len(pool)*f) for f in cfg["fractions"]]
        completed = 0

        def fit(key, arm, seed, selected, oracle, acquisition=None):
            nonlocal completed
            if key in index:
                if index[key]["selected_hash"] != digest(sorted(selected)):
                    raise ValueError("Completed selection changed")
                meta = read_json(Path(index[key]["model_path"]) / "artifact.json")
                if meta["run_identity"] != run_id:
                    raise ValueError("Checkpoint provenance mismatch")
                completed += 1
                return index[key]
            from .interruption import check
            check()
            y = oracle.query(selected)
            if oracle.count != len(selected):
                raise ValueError("Oracle accounting and selected set diverged")
            start = time.perf_counter()
            event(state_root / "attempts.jsonl", {"fit": key, "status": "started"})
            try:
                wrapper, path, meta = train_fit(cfg, run_id, key, seed,
                                                [lookup[i] for i in selected], y, pool)
                pred = wrapper.predict(dev)
                pred_path = root / "dev" / (key + ".jsonl")
                write_rows(pred_path, [{"id": r["id"], "group": r["group"],
                                       "y": dev_y[r["id"]], "p": float(p)}
                                      for r, p in zip(dev, pred)])
                result = {"key": key, "arm": arm, "seed": seed, "budget": len(selected),
                          "fraction": len(selected)/len(pool), "model_path": str(path),
                          "selected_hash": digest(sorted(selected)),
                          "selected_groups": len({lookup[i]["group"] for i in selected}),
                          "selected_positive": sum(y), "dev_predictions": str(pred_path),
                          "dev_predictions_sha256": sha256(pred_path),
                          "dev_metrics": scores([dev_y[r["id"]] for r in dev], pred),
                          "acquisition": acquisition}
                del wrapper
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
                index[key] = result
                write_json(index_path, index)
                event(state_root / "attempts.jsonl", {"fit": key, "status": "completed",
                                               "wall_seconds": time.perf_counter()-start})
            except Exception as exc:
                event(state_root / "attempts.jsonl", {"fit": key, "status": "failed",
                          "wall_seconds": time.perf_counter()-start, "error": str(exc)})
                raise
            completed += 1
            return result

        selected_seeds = [worker_seed] if parallel else cfg["seeds"]
        for seed in selected_seeds:
            if parallel and worker_arm == "full":
                full = LabelStore(prepared / "private/train_labels.json",
                                  root / "queries" / f"s{seed}_full.json", ids, run_id)
                fit(f"s{seed}_full_{len(pool)}","full",seed,ids,full)
                continue
            order = ids.copy()
            random.Random(seed).shuffle(order)
            initial = order[:budgets[0]]
            shared_key = f"s{seed}_shared_{budgets[0]}"
            shared = LabelStore(prepared / "private/train_labels.json",
                                root / "queries" / f"s{seed}_shared.json", ids, run_id)
            prior = fit(shared_key, "shared", seed, initial, shared)
            if stop_after and completed >= stop_after:
                return {"status": "interrupted_at_completed_fit", "fits": len(index)}
            if parallel and worker_arm == "shared":
                continue
            selected_arms = [worker_arm] if parallel else ("random","uncertainty")
            for arm in selected_arms:
                selected = initial.copy()
                previous = prior
                oracle = LabelStore(prepared / "private/train_labels.json",
                                    root / "queries" / f"s{seed}_{arm}.json", ids, run_id)
                oracle.query(initial)
                for budget in budgets[1:]:
                    key = f"s{seed}_{arm}_{budget}"
                    selection_path = root / "selection" / (key + ".json")
                    if selection_path.exists():
                        selection = read_json(selection_path)
                        if selection["identity"] != run_id or selection["parent"] != digest(sorted(selected)):
                            raise ValueError("Selection recovery chain changed")
                        selected = selection["ids"]
                    else:
                        chosen = set(selected)
                        remaining = [i for i in ids if i not in chosen]
                        start = time.perf_counter()
                        if arm == "random":
                            new = [i for i in order if i not in chosen][:budget-len(selected)]
                        else:
                            model = load_model(previous["model_path"], cfg["model"]["device"])
                            ps = model.predict([lookup[i] for i in remaining])
                            new = choose(remaining, ps, budget-len(selected))
                            del model
                        selection = {"identity": run_id, "parent": digest(sorted(selected)),
                                     "ids": selected + new, "scored_rows": len(remaining) if arm == "uncertainty" else 0,
                                     "seconds": time.perf_counter()-start}
                        write_json(selection_path, selection)
                        selected = selection["ids"]
                    if len(selected) != budget or len(set(selected)) != budget:
                        raise ValueError("Selection budget mismatch")
                    previous = fit(key, arm, seed, selected, oracle, {
                        k: selection[k] for k in ("scored_rows", "seconds")})
                    if stop_after and completed >= stop_after:
                        return {"status": "interrupted_at_completed_fit", "fits": len(index)}
            if parallel:
                continue
            full = LabelStore(prepared / "private/train_labels.json",
                              root / "queries" / f"s{seed}_full.json", ids, run_id)
            fit(f"s{seed}_full_{len(pool)}", "full", seed, ids, full)
            if stop_after and completed >= stop_after:
                return {"status": "interrupted_at_completed_fit", "fits": len(index)}
        expected = (1 if worker_arm in ("shared","full") else len(budgets)) if parallel else len(cfg["seeds"]) * (2 * len(budgets))
        if len(index) != expected:
            raise ValueError("Incomplete experimental matrix")
        write_json(state_root / "completed.json", {"identity": run_id, "fits": len(index)})
        return {"status": "complete", "fits": len(index)}

def evaluate(cfg, split="dev"):
    root = Path(cfg["run_dir"])
    with process_lock(root, blocking=True):
        verify(cfg)
        protocol = check_protocol(cfg)
        index = read_json(root / "index.json")
        if split == "test":
            if cfg["kind"] != "formal":
                raise ValueError("Exploratory/validation runs cannot open the formal test set")
            if read_json(root / "completed.json")["identity"] != protocol["identity"]:
                raise ValueError("Incomplete matrix")
            protocol["test_opened"] = True
            write_json(root / "protocol.json", protocol)
        rows = read_rows(Path(cfg["prepared"]) / (split + ".jsonl"))
        labels = read_json(Path(cfg["prepared"]) / "private" / (split + "_labels.json"))
        result = []
        prediction_hashes = {}
        for item in index.values():
            path = root / split / (item["key"] + ".jsonl")
            if split == "dev":
                if sha256(path) != item["dev_predictions_sha256"]:
                    raise ValueError("Development predictions changed")
                predictions = read_rows(path)
            else:
                model = load_model(item["model_path"], cfg["model"]["device"])
                ps = model.predict(rows)
                predictions = [{"id": r["id"], "group": r["group"], "y": labels[r["id"]], "p": float(p)}
                               for r, p in zip(rows, ps)]
                write_rows(path, predictions)
                del model
            prediction_hashes[item["key"]] = sha256(path)
            result.append({**{k: item[k] for k in ("key", "arm", "seed", "budget", "fraction")},
                           **scores([r["y"] for r in predictions], [r["p"] for r in predictions])})
        write_json(root / (split + "_evaluation.json"), {"identity": protocol["identity"], "predictions": prediction_hashes})
        write_json(root / (split + "_metrics.json"), result)
        return result
