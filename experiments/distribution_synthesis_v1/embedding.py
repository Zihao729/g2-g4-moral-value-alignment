"""Frozen local MiniLM; explicit windowing prevents silent long-text truncation."""
import math
import numpy as np


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or np.any(length <= 0):
        raise ValueError('Invalid or zero embedding')
    return x / length


def windows(tokenizer, text, max_tokens):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False)
    offsets = encoded['offset_mapping']
    if not offsets:
        raise ValueError('Empty tokenized text')
    result, start = [], 0
    while start < len(offsets):
        end = min(start + max_tokens, len(offsets))
        chunk = text[offsets[start][0]:offsets[end - 1][1]]
        while len(tokenizer.encode(chunk, add_special_tokens=False)) > max_tokens:
            end -= 1
            if end <= start:
                raise ValueError('Cannot create a bounded token window')
            chunk = text[offsets[start][0]:offsets[end - 1][1]]
        result.append((chunk, end - start))
        start = end
    return result


class Encoder:
    def __init__(self, cfg, device='cpu'):
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(4)
        if len(cfg['encoder_revision']) != 40:
            raise ValueError('Pinned encoder revision required')
        self.cfg = cfg
        self.model = SentenceTransformer(cfg['encoder_id'], revision=cfg['encoder_revision'],
            cache_folder=cfg['hf_cache'], local_files_only=True, device=device, trust_remote_code=False)
        self.tokenizer = self.model.tokenizer
        self.limit = self.model.max_seq_length - self.tokenizer.num_special_tokens_to_add(pair=False)

    def texts(self, texts):
        chunks, mapping, weights, window_counts = [], [], [], []
        for i, text in enumerate(texts):
            parts = windows(self.tokenizer, text, self.limit)
            window_counts.append(len(parts))
            for chunk, weight in parts:
                chunks.append(chunk); mapping.append(i); weights.append(weight)
        if not chunks:
            return np.empty((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32), []
        embedded = self.model.encode(chunks, batch_size=self.cfg['encoder_batch_size'],
                                     normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        pooled = np.zeros((len(texts), embedded.shape[1]), dtype=np.float32)
        np.add.at(pooled, mapping, embedded * np.asarray(weights, dtype=np.float32)[:, None])
        return normalize(pooled), window_counts

    def rows(self, rows):
        c, cw = self.texts([r['context'] for r in rows])
        a, aw = self.texts([r['action'] for r in rows])
        joint = np.concatenate((c, a), axis=1) / math.sqrt(2)
        return c, a, joint, {'context_window_counts': cw, 'action_window_counts': aw,
                             'window_token_limit': self.limit, 'long_text_policy': 'token_weighted_window_mean'}
