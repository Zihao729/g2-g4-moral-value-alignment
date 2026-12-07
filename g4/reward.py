"""Frozen classifier adapter: score the same visible context and complete answer."""
from .common import digest
from .models import BertModel, load_model

class RewardAdapter:
    def __init__(self, model_path, device="cpu"):
        self.wrapper = load_model(model_path, device)
        if not isinstance(self.wrapper, BertModel):
            raise ValueError("PPO/response reward requires a neural classifier")
        self.wrapper.model.requires_grad_(False)
        self.wrapper.model.eval()
        self.initial = self.fingerprint()
    def fingerprint(self):
        import hashlib
        h=hashlib.sha256()
        for n,p in self.wrapper.model.named_parameters():
            h.update(n.encode())
            h.update(p.detach().cpu().contiguous().view(self.wrapper.torch.uint8).numpy().tobytes())
        return h.hexdigest()
    def visible_context(self, text):
        return self.wrapper.visible_context(text)
    def validate(self, rows):
        for row in rows:
            if self.visible_context(row["context"]) != row["context"]:
                raise ValueError("Reward would see a shorter question than the policy")
        self.wrapper.encode(rows)
    def score(self, contexts, answers):
        rows=[{"id":digest([x,y]),"context":x,"action":y} for x,y in zip(contexts,answers)]
        if len(contexts)!=len(answers):
            raise ValueError("Question/answer count mismatch")
        self.validate(rows)
        return self.wrapper.predict(rows)
    def score_full(self, contexts, answers):
        """Explicit full-pair mode, bounded by actual BERT capacity, never truncating."""
        from .completion_guard import encode_full_pairs
        import numpy as np
        encoded=encode_full_pairs(self.wrapper.tokenizer,contexts,answers,
                                  self.wrapper.model.config.max_position_embeddings)
        values=[]
        for i in range(0,len(encoded),self.wrapper.spec['predict_batch']):
            x=self.wrapper.batch(encoded[i:i+self.wrapper.spec['predict_batch']])
            with self.wrapper.torch.no_grad(),self.wrapper.autocast():
                values.extend(self.wrapper.model(**x).logits.float().softmax(-1)[:,1].cpu().tolist())
        result=np.asarray(values,dtype=float)
        if not np.isfinite(result).all():raise FloatingPointError('Nonfinite full-answer reward')
        return result

    def verify(self):
        if self.fingerprint()!=self.initial:
            raise RuntimeError("Frozen reward parameters changed")
        return True
