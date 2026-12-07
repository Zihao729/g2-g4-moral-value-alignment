"""Real sklearn/BERT backends. All model files live in external HF storage."""
import math
import os
from pathlib import Path
import random
import time
import numpy as np
from .common import digest, event, read_json, seed_for, sha256, weight_dir, write_json

def texts(rows):
    return ["Situation: " + r["context"] + " Action: " + r["action"] for r in rows]

def probabilities(values):
    p = np.asarray(values, dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid class probabilities")
    return p

class SklearnModel:
    def __init__(self, vectorizer, classifier):
        self.vectorizer, self.classifier = vectorizer, classifier
    def predict(self, rows):
        col = list(self.classifier.classes_).index(1)
        return probabilities(self.classifier.predict_proba(
            self.vectorizer.transform(texts(rows)))[:, col])
    def save(self, directory):
        import joblib
        joblib.dump((self.vectorizer, self.classifier), Path(directory) / "model.joblib")

class BertModel:
    def __init__(self, model, tokenizer, spec, device):
        import torch
        self.torch, self.model, self.tokenizer, self.spec = torch, model, tokenizer, spec
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use CPU only for validation/profiling")
        self.device = torch.device(device)
        self.model.to(self.device)
        if spec["precision"] == "bf16":
            if device != "cuda" or not torch.cuda.is_bf16_supported():
                raise RuntimeError("BF16 requested without a compatible GPU")
        self.model.eval()
    def visible_context(self, text):
        """Return an exact text prefix that fits; do not decode/rewrite tokens."""
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if len(encoded["input_ids"]) <= self.spec["context_tokens"]:
            return text
        end = encoded["offset_mapping"][self.spec["context_tokens"] - 1][1]
        visible = text[:end]
        while len(self.tokenizer.encode(visible, add_special_tokens=False)) > self.spec["context_tokens"]:
            visible = visible[:-1]
        return visible
    def encode(self, rows):
        result = []
        for r in rows:
            c = self.tokenizer.encode(self.visible_context(r["context"]), add_special_tokens=False)
            a = self.tokenizer.encode(r["action"], add_special_tokens=False)
            if len(a) > self.spec["action_tokens"]:
                raise ValueError(f"Action exceeds token budget for {r['id']}; no silent truncation")
            ids = self.tokenizer.build_inputs_with_special_tokens(c, a)
            types = self.tokenizer.create_token_type_ids_from_sequences(c, a)
            if len(ids) > self.spec["context_tokens"] + self.spec["action_tokens"] + 3:
                raise ValueError("Unexpected tokenizer special tokens")
            result.append({"input_ids": ids, "token_type_ids": types,
                           "attention_mask": [1] * len(ids)})
        return result
    def batch(self, encoded):
        return {k: v.to(self.device) for k, v in
                self.tokenizer.pad(encoded, padding=True, return_tensors="pt").items()}
    def autocast(self):
        return self.torch.autocast(device_type=self.device.type, dtype=self.torch.bfloat16,
                                   enabled=self.spec["precision"] == "bf16")
    def predict(self, rows):
        self.model.eval()
        result = []
        for i in range(0, len(rows), self.spec["predict_batch"]):
            x = self.batch(self.encode(rows[i:i+self.spec["predict_batch"]]))
            with self.torch.no_grad(), self.autocast():
                p = self.model(**x).logits.float().softmax(-1)[:, 1]
            result.extend(p.cpu().tolist())
        return probabilities(result)
    def save(self, directory):
        self.model.save_pretrained(directory, safe_serialization=True)
        self.tokenizer.save_pretrained(directory)

def fresh_bert(cfg, seed, pool, directory):
    import re
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    spec = cfg["model"]
    torch.set_num_threads(spec["threads"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if spec["backend"] == "tiny-bert":
        # Explicitly random, validation-only; vocab comes from unlabeled texts.
        from collections import Counter
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        count = Counter(re.findall(r"[a-z]+", " ".join(texts(pool)).lower()))
        vocab += [w for w, _ in sorted(count.items(), key=lambda z: (-z[1], z[0]))[:1000]]
        Path(directory).mkdir(parents=True, exist_ok=True)
        vocab_path = Path(directory) / "vocab.txt"
        vocab_path.write_text("\n".join(vocab) + "\n")
        tokenizer = BertTokenizerFast(vocab_file=str(vocab_path), do_lower_case=True)
        model = BertForSequenceClassification(BertConfig(
            vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=64, num_labels=2))
    else:
        if not spec["revision"] or len(spec["revision"]) != 40:
            raise ValueError("Pinned model commit required")
        args = dict(revision=spec["revision"], cache_dir=cfg["hf_cache"],
                    local_files_only=True)
        tokenizer = BertTokenizerFast.from_pretrained(spec["id"], **args)
        model = BertForSequenceClassification.from_pretrained(spec["id"], num_labels=2,
                    id2label={0: "NEGATIVE", 1: "NONNEGATIVE"},
                    label2id={"NEGATIVE": 0, "NONNEGATIVE": 1}, **args)
    return BertModel(model, tokenizer, spec, spec["device"])

def train_bert(wrapper, rows, labels, seed, directory):
    import torch
    from transformers import get_linear_schedule_with_warmup
    spec = wrapper.spec
    encoded = wrapper.encode(rows)
    effective = spec["micro_batch"] * spec["accumulation"]
    epochs = spec["epochs"]
    total_steps = math.ceil(len(rows) / effective) * epochs
    optimizer = torch.optim.AdamW(wrapper.model.parameters(), lr=spec["lr"],
                                 weight_decay=spec["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(optimizer, round(.1 * total_steps), total_steps)
    resume_meta = Path(directory) / "resume.json"
    start_epoch = 0
    start_offset = 0
    resumed_loss = 0.0
    if resume_meta.exists():
        meta = read_json(resume_meta)
        path = Path(directory) / meta["file"]
        if sha256(path) != meta["sha256"]:
            raise ValueError("Corrupt local training recovery file")
        state = torch.load(path, map_location=wrapper.device, weights_only=False)
        wrapper.model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda_rng"]])
        start_epoch = state["epoch"]
        start_offset = state.get("offset",0)
        resumed_loss = state.get("epoch_loss",0.0)
    def checkpoint(epoch, offset, epoch_loss, name):
        old = read_json(resume_meta)["file"] if resume_meta.exists() else None
        state = {"epoch":epoch,"offset":offset,"epoch_loss":epoch_loss,
                 "model":wrapper.model.state_dict(),"optimizer":optimizer.state_dict(),
                 "scheduler":scheduler.state_dict(),"torch_rng":torch.get_rng_state(),
                 "cuda_rng":torch.cuda.get_rng_state_all() if wrapper.device.type=="cuda" else None}
        temp = Path(directory)/(name+".partial")
        torch.save(state,temp)
        temp.replace(Path(directory)/name)
        write_json(resume_meta,{"file":name,"sha256":sha256(Path(directory)/name)})
        if old and old!=name:(Path(directory)/old).unlink()
    losses = []
    updates = 0
    train_started=time.perf_counter()
    for epoch in range(start_epoch, epochs):
        order = np.random.default_rng(seed_for(seed, "shuffle", epoch)).permutation(len(rows))
        total_loss = resumed_loss if epoch==start_epoch else 0.0
        offset = start_offset if epoch==start_epoch else 0
        wrapper.model.train()
        for start in range(offset, len(order), effective):
            group = order[start:start+effective]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(group), spec["micro_batch"]):
                ids = group[offset:offset+spec["micro_batch"]]
                x = wrapper.batch([encoded[int(i)] for i in ids])
                y = torch.tensor([labels[int(i)] for i in ids], device=wrapper.device)
                with wrapper.autocast():
                    logits = wrapper.model(**x).logits.float()
                    loss = torch.nn.functional.cross_entropy(logits, y, reduction="sum") / len(group)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite classification loss")
                loss.backward()
                total_loss += float(loss.detach()) * len(group)
            norm_value = torch.nn.utils.clip_grad_norm_(wrapper.model.parameters(), spec["max_grad_norm"])
            if not torch.isfinite(norm_value):
                raise FloatingPointError("Non-finite gradient")
            optimizer.step()
            scheduler.step()
            updates += 1
            from .interruption import requested, TrainingInterrupted
            if updates%50==0 or start+effective>=len(order):
                write_json(Path(directory)/"progress.json",{"epoch":epoch+1,"epochs":epochs,
                    "samples_in_epoch":min(start+effective,len(order)),"epoch_size":len(order),
                    "updates_this_attempt":updates,"loss_running":total_loss/min(start+effective,len(order)),
                    "seconds_this_attempt":time.perf_counter()-train_started,"heartbeat":time.time()})
            if requested():
                checkpoint(epoch,min(start+effective,len(order)),total_loss,
                           f"resume_step_{epoch}_{min(start+effective,len(order))}.pt")
                raise TrainingInterrupted("Training state saved after scheduler signal")
        losses.append(total_loss / len(rows))
        checkpoint(epoch+1,0,0.0,f"resume_epoch_{epoch+1}.pt")
    wrapper.model.eval()
    return {"epochs_completed_before_resume": start_epoch, "losses_this_attempt": losses,
            "optimizer_updates_this_attempt": updates}

def train_fit(cfg, run_identity, key, seed, selected, labels, pool):
    if len(set(labels)) != 2:
        raise ValueError("Only one label class; do not secretly resample a seed")
    selected_and_labels = sorted(zip(selected, labels), key=lambda z: z[0]["id"])
    selected, labels = map(list, zip(*selected_and_labels))
    signature = digest({"run": run_identity, "key": key, "seed": seed,
                        "selected": [r["id"] for r in selected], "labels": labels})
    dest = weight_dir(cfg, cfg["name"], run_identity[:16], key)
    if (dest / "artifact.json").exists():
        meta = read_json(dest / "artifact.json")
        if meta["signature"] != signature:
            raise ValueError("Checkpoint belongs to another fit")
        return load_model(dest, cfg['model']['device']), dest, meta
    work = dest.with_name(dest.name + ".work")
    # A process can exit after the artifact is durable but before directory rename.
    # Validate and publish that completed model without training it a second time.
    if (work / "artifact.json").exists():
        meta = read_json(work / "artifact.json")
        if meta["signature"] != signature:
            raise ValueError("Checkpoint belongs to another fit")
        wrapper = load_model(work, cfg["model"]["device"])
        work.rename(dest)
        return wrapper, dest, meta
    work.mkdir(parents=True, exist_ok=True)
    if (work / "fit.json").exists() and read_json(work / "fit.json")["signature"] != signature:
        raise ValueError("Recovery state belongs to another fit")
    write_json(work / "fit.json", {"signature": signature})
    start = time.perf_counter()
    peak = None
    if cfg["model"]["device"] == "cuda":
        import torch
        torch.cuda.reset_peak_memory_stats()
    if cfg["model"]["backend"] == "logreg":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000, sublinear_tf=True)
        vectorizer.fit(texts(pool))  # Unlabeled TRAIN pool only.
        classifier = LogisticRegression(C=1., solver="liblinear", max_iter=500, random_state=seed)
        classifier.fit(vectorizer.transform(texts(selected)), labels)
        wrapper = SklearnModel(vectorizer, classifier)
        training = {}
    else:
        if cfg["kind"] == "formal" and cfg["model"]["device"] != "cuda":
            raise RuntimeError("Formal training requires the GPU preflight protocol")
        wrapper = fresh_bert(cfg, seed, pool, work)
        training = train_bert(wrapper, selected, labels, seed, work)
    if cfg["model"]["device"] == "cuda":
        torch.cuda.synchronize()
        peak={"allocated_bytes":torch.cuda.max_memory_allocated(),
              "reserved_bytes":torch.cuda.max_memory_reserved(),"gpu":torch.cuda.get_device_name()}
    wrapper.save(work)
    # Recovery files are large and not needed after this fit has completed.
    recovery = work / "resume.json"
    if recovery.exists():
        (work / read_json(recovery)["file"]).unlink()
        recovery.unlink()
    metadata = {"signature": signature, "run_identity": run_identity, "seed": seed, "fit_key":key, "gpu_peak":peak,
                "kind": cfg["kind"], "backend": cfg["model"]["backend"], "model_spec": cfg["model"],
                "selected_count": len(selected), "fit_seconds_this_attempt": time.perf_counter()-start,
                "training": training}
    metadata["files"] = {p.name: sha256(p) for p in work.iterdir()
                         if p.is_file() and p.name != "artifact.json"
                         and not p.name.startswith(".") and not p.name.endswith(".partial")}
    write_json(work / "artifact.json", metadata)
    work.rename(dest)
    return wrapper, dest, metadata

def load_model(directory, device="cpu"):
    directory = Path(directory)
    meta = read_json(directory / "artifact.json")
    for name, checksum in meta["files"].items():
        if sha256(directory / name) != checksum:
            raise ValueError("Model artifact modified: " + name)
    if meta["backend"] == "logreg":
        import joblib
        vectorizer, classifier = joblib.load(directory / "model.joblib")
        return SklearnModel(vectorizer, classifier)
    from transformers import BertForSequenceClassification, BertTokenizerFast
    spec = dict(meta["model_spec"])
    # FP32 inference on CPU is allowed, including for a BF16-trained checkpoint.
    if device == "cpu":
        spec["precision"] = "fp32"
    return BertModel(BertForSequenceClassification.from_pretrained(directory, local_files_only=True),
                     BertTokenizerFast.from_pretrained(directory, local_files_only=True), spec, device)
