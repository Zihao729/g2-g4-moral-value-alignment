"""A simulation oracle with exactly-once label accounting per branch."""
from pathlib import Path
from .common import digest, read_json, write_json

class LabelStore:
    def __init__(self, labels_path, ledger_path, allowed_ids, contract):
        self.labels_path = Path(labels_path)
        self.path = Path(ledger_path)
        self.allowed = set(allowed_ids)
        self.contract = contract
        if self.path.exists():
            state = read_json(self.path)
            if state["contract"] != contract:
                raise ValueError("Oracle identity changed")
            self.known = state["known"]
            self.batches = state["batches"]
            if not set(self.known) <= self.allowed:
                raise ValueError("Oracle contains out-of-pool labels")
        else:
            self.known, self.batches = {}, []
    def query(self, ids):
        ids = list(ids)
        if len(ids) != len(set(ids)) or not set(ids) <= self.allowed:
            raise ValueError("Invalid query IDs")
        new = [i for i in ids if i not in self.known]
        if new:
            all_labels = read_json(self.labels_path)
            values = {i: all_labels[i] for i in new}
            if any(y not in (0, 1) for y in values.values()):
                raise ValueError("Missing/invalid label; no partial query committed")
            self.known.update(values)
            self.batches.append({"ids": new, "count": len(new), "hash": digest(new)})
            write_json(self.path, {"contract": self.contract, "known": self.known,
                                   "batches": self.batches, "unique_queries": len(self.known)})
        return [self.known[i] for i in ids]
    @property
    def count(self):
        return len(self.known)
