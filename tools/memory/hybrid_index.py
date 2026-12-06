"""Exact dense + BM25 index over the memory service's vector records."""
from __future__ import annotations

import bisect
import math
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ALPHA_RE = re.compile(r"[a-z]+")
BM25_K1 = 1.2
BM25_B = 0.75
RRF_K = 60
PREFIX_MIN = 5  # bench <-> benchmarking, embed <-> embeddings; shorter prefixes match too much
PREFIX_WEIGHT = 0.6
PREFIX_MAX_VARIANTS = 40


def tokenize(text: str) -> List[str]:
    """Alphanumeric tokens, plus the letter runs of mixed tokens (qwen3 -> qwen3, qwen)."""
    out = []
    for tok in _TOKEN_RE.findall(text.lower()):
        out.append(tok)
        if not tok.isalpha() and not tok.isdigit():
            out.extend(a for a in _ALPHA_RE.findall(tok) if len(a) >= 3)
    return out


class HybridIndex:
    """Float32 matrix + BM25 counts; sync() matches records by object identity and holds refs so ids can't be reused."""

    def __init__(self, dim: int):
        self.dim = dim
        self._mat = np.zeros((0, dim), dtype=np.float32)
        self._keys: List[str] = []
        self._row: Dict[str, int] = {}
        self._src: Dict[str, Tuple[Any, Any]] = {}
        self._tf: Dict[str, Counter] = {}
        self._dl: Dict[str, int] = {}
        self._post: Dict[str, Set[str]] = {}
        self._vocab: Optional[List[str]] = None
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._keys)

    def is_vector_record(self, rec: Any) -> bool:
        if not isinstance(rec, dict):
            return False
        emb = rec.get("embedding")
        return isinstance(emb, list) and len(emb) == self.dim

    # ---------------- maintenance ----------------

    def sync(self, memory: Dict[str, Any]) -> int:
        """Bring the index in line with `memory`. Returns the number of rows changed."""
        changed = 0
        live = 0
        for key, rec in memory.items():
            if not self.is_vector_record(rec):
                continue
            live += 1
            emb, text = rec["embedding"], rec.get("text")
            src = self._src.get(key)
            if src is None or src[0] is not emb or src[1] is not text:
                self._upsert(key, emb, text)
                changed += 1
        if live != len(self._keys):
            for key in [k for k in self._keys if not self.is_vector_record(memory.get(k))]:
                self._remove(key)
                changed += 1
        return changed

    def _ensure_capacity(self, n: int) -> None:
        if n > self._mat.shape[0]:
            grown = np.zeros((max(n, self._mat.shape[0] * 2, 256), self.dim), dtype=np.float32)
            grown[: len(self._keys)] = self._mat[: len(self._keys)]
            self._mat = grown

    def _upsert(self, key: str, emb: List[float], text: Any) -> None:
        vec = np.asarray(emb, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        row = self._row.get(key)
        if row is None:
            row = len(self._keys)
            self._ensure_capacity(row + 1)
            self._keys.append(key)
            self._row[key] = row
        else:
            self._drop_terms(key)
        self._mat[row] = vec
        tf = Counter(tokenize(key))
        tf.update(tokenize(text if isinstance(text, str) else ""))
        self._tf[key] = tf
        self._dl[key] = sum(tf.values())
        self._total_len += self._dl[key]
        for term in tf:
            docs = self._post.get(term)
            if docs is None:
                self._post[term] = {key}
                self._vocab = None
            else:
                docs.add(key)
        self._src[key] = (emb, text)

    def _drop_terms(self, key: str) -> None:
        tf = self._tf.pop(key, None)
        if tf is None:
            return
        self._total_len -= self._dl.pop(key, 0)
        for term in tf:
            docs = self._post.get(term)
            if docs is not None:
                docs.discard(key)
                if not docs:
                    del self._post[term]
                    self._vocab = None

    def _remove(self, key: str) -> None:
        row = self._row.pop(key, None)
        if row is None:
            return
        self._drop_terms(key)
        self._src.pop(key, None)
        last = len(self._keys) - 1
        if row != last:
            moved = self._keys[last]
            self._mat[row] = self._mat[last]
            self._keys[row] = moved
            self._row[moved] = row
        self._keys.pop()

    # ---------------- scoring ----------------

    def mask(self, pred: Optional[Callable[[str], bool]]) -> Optional[np.ndarray]:
        if pred is None:
            return None
        return np.fromiter((pred(k) for k in self._keys), dtype=bool, count=len(self._keys))

    def _dense(self, query_vec: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm
        scores = self._mat[: len(self._keys)] @ q
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        return scores

    def _variants(self, term: str) -> List[Tuple[str, float]]:
        """The term itself plus vocab terms sharing a >= PREFIX_MIN-char prefix with it, down-weighted."""
        out = [(term, 1.0)] if term in self._post else []
        if len(term) < PREFIX_MIN:
            return out
        if self._vocab is None:
            self._vocab = sorted(self._post)
        longer = []
        i = bisect.bisect_left(self._vocab, term)
        while i < len(self._vocab) and self._vocab[i].startswith(term):
            if self._vocab[i] != term:
                longer.append(self._vocab[i])
            i += 1
        shorter = [term[:n] for n in range(PREFIX_MIN, len(term)) if term[:n] in self._post]
        expansions = sorted(longer + shorter, key=lambda v: abs(len(v) - len(term)))[:PREFIX_MAX_VARIANTS]
        return out + [(v, PREFIX_WEIGHT) for v in expansions]

    def _bm25(self, query: str, rows: np.ndarray) -> Dict[int, float]:
        n = len(self._keys)
        if n == 0:
            return {}
        groups = [g for g in (self._variants(t) for t in dict.fromkeys(tokenize(query))) if g]
        if not groups:
            return {}
        allowed = np.zeros(n, dtype=bool)
        allowed[rows] = True
        avgdl = self._total_len / n or 1.0
        idf = {}
        docs: Set[str] = set()
        for group in groups:
            for v, _ in group:
                df = len(self._post[v])
                idf[v] = math.log(1 + (n - df + 0.5) / (df + 0.5))
                docs |= self._post[v]
        out: Dict[int, float] = {}
        for key in docs:
            row = self._row[key]
            if not allowed[row]:
                continue
            tf = self._tf[key]
            norm = BM25_K1 * (1 - BM25_B + BM25_B * self._dl[key] / avgdl)
            score = 0.0
            # Each query term scores by its best variant, so expansions can't stack for one word.
            for group in groups:
                best = 0.0
                for v, w in group:
                    f = tf.get(v)
                    if f:
                        best = max(best, w * idf[v] * f * (BM25_K1 + 1) / (f + norm))
                score += best
            if score > 0:
                out[row] = score
        return out

    def search_dense(self, query_vec: np.ndarray, top_k: int, mask: Optional[np.ndarray] = None,
                     threshold: Optional[float] = None) -> List[Tuple[str, float]]:
        if not self._keys or top_k <= 0:
            return []
        scores = self._dense(query_vec, mask)
        finite = int(np.isfinite(scores).sum())
        k = min(top_k, finite)
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        out = []
        for row in top:
            sim = float(scores[row])
            if threshold is not None and sim < threshold:
                break
            out.append((self._keys[row], sim))
        return out

    def search_hybrid(self, query_vec: np.ndarray, query: str, n_dense: int, n_lex: int,
                      mask: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
        """Union of dense top n_dense and BM25 top n_lex in RRF order; every item carries its true cosine."""
        if not self._keys:
            return []
        scores = self._dense(query_vec, mask)
        valid = np.flatnonzero(np.isfinite(scores))
        if valid.size == 0:
            return []
        order = valid[np.argsort(-scores[valid], kind="stable")]
        dense_rank = np.zeros(len(self._keys), dtype=np.int64)
        dense_rank[order] = np.arange(1, order.size + 1)

        lex = self._bm25(query, valid)
        lex_order = sorted(lex, key=lex.__getitem__, reverse=True)
        lex_rank = {row: i + 1 for i, row in enumerate(lex_order)}

        rows = dict.fromkeys([int(r) for r in order[:n_dense]] + lex_order[:n_lex])
        items = []
        for row in rows:
            d_rank = int(dense_rank[row])
            fused = 1.0 / (RRF_K + d_rank)
            if row in lex_rank:
                fused += 1.0 / (RRF_K + lex_rank[row])
            items.append({
                "key": self._keys[row],
                "similarity": float(scores[row]),
                "bm25": round(float(lex.get(row, 0.0)), 4),
                "dense_rank": d_rank,
                "lex_rank": lex_rank.get(row),
                "fused": float(fused),
            })
        items.sort(key=lambda it: it["fused"], reverse=True)
        return items

    def stats(self) -> Dict[str, Any]:
        return {"rows": len(self._keys), "terms": len(self._post), "capacity": int(self._mat.shape[0])}
