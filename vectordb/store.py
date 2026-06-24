"""In-memory vector store: CRUD + similarity search (working) plus three
advanced-retrieval methods that are NOT yet implemented.

`distances.py` is complete and the CRUD + `search` API below already works.
Your job is to implement `upsert`, `recommend`, and `search_mmr` (each currently
raises NotImplementedError). Do not change the existing behavior of the rest of
the class — other code depends on it.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence

from .distances import cosine_similarity, euclidean_distance

_OPERATORS = {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in"}


class VectorStore:
    def __init__(self, metric: str = "cosine") -> None:
        if metric not in ("cosine", "euclidean"):
            raise ValueError('metric must be "cosine" or "euclidean"')
        self.metric = metric
        self.records: Dict[str, Dict[str, Any]] = {}
        self.dimension: Optional[int] = None
        self._id_counter = 0

    # ---------- internal helpers ----------
    def _coerce_vector(self, vector: Sequence[float]) -> List[float]:
        if not isinstance(vector, (list, tuple)) or len(vector) == 0:
            raise ValueError("vector must be a non-empty sequence of numbers")
        vec = [float(x) for x in vector]
        if self.dimension is None:
            self.dimension = len(vec)
        elif len(vec) != self.dimension:
            raise ValueError(
                f"dimension mismatch: expected {self.dimension}, got {len(vec)}"
            )
        return vec

    def _next_id(self) -> str:
        self._id_counter += 1
        return f"rec-{self._id_counter}"

    @staticmethod
    def _cond_holds(present: bool, value: Any, cond: Any) -> bool:
        if not isinstance(cond, dict):
            return present and value == cond
        for op, operand in cond.items():
            if op not in _OPERATORS:
                raise ValueError(f"unknown filter operator: {op}")
            if not present:
                return False
            try:
                if op == "$eq" and not (value == operand):
                    return False
                elif op == "$ne" and not (value != operand):
                    return False
                elif op == "$gt" and not (value > operand):
                    return False
                elif op == "$gte" and not (value >= operand):
                    return False
                elif op == "$lt" and not (value < operand):
                    return False
                elif op == "$lte" and not (value <= operand):
                    return False
                elif op == "$in" and value not in operand:
                    return False
            except TypeError:
                return False
        return True

    @classmethod
    def _matches(cls, metadata: Dict[str, Any], filt: Dict[str, Any]) -> bool:
        for key, cond in filt.items():
            if not cls._cond_holds(key in metadata, metadata.get(key), cond):
                return False
        return True

    def _result(self, rid: str, score: float, rec: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": rid,
            "score": score,
            "vector": list(rec["vector"]),
            "metadata": copy.deepcopy(rec["metadata"]),
        }

    # ---------- CRUD ----------
    def create(self, vector, metadata=None, *, id=None) -> str:
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be a dict or None")
        vec = self._coerce_vector(vector)
        if id is None:
            rid = self._next_id()
            while rid in self.records:
                rid = self._next_id()
        else:
            rid = str(id)
            if rid in self.records:
                raise ValueError(f"duplicate id: {rid}")
        self.records[rid] = {
            "vector": vec,
            "metadata": dict(metadata) if metadata else {},
        }
        return rid

    def read(self, id) -> dict:
        rid = str(id)
        if rid not in self.records:
            raise KeyError(rid)
        rec = self.records[rid]
        return {
            "id": rid,
            "vector": list(rec["vector"]),
            "metadata": copy.deepcopy(rec["metadata"]),
        }

    def update(self, id, *, vector=None, metadata=None) -> dict:
        rid = str(id)
        if rid not in self.records:
            raise KeyError(rid)
        if vector is None and metadata is None:
            return self.read(rid)
        rec = self.records[rid]
        if vector is not None:
            rec["vector"] = self._coerce_vector(vector)
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise ValueError("metadata must be a dict")
            for k, v in metadata.items():
                if v is None:
                    rec["metadata"].pop(k, None)
                else:
                    rec["metadata"][k] = v
        return self.read(rid)

    def delete(self, id) -> None:
        rid = str(id)
        if rid not in self.records:
            raise KeyError(rid)
        del self.records[rid]

    # ---------- batch (atomic) ----------
    def create_many(self, items) -> List[str]:
        if not isinstance(items, list):
            raise ValueError("items must be a list")
        expected_dim = self.dimension
        staged: List[tuple] = []
        batch_ids = set()
        for it in items:
            if not isinstance(it, dict) or "vector" not in it:
                raise ValueError("each item must be a dict containing 'vector'")
            metadata = it.get("metadata")
            if metadata is not None and not isinstance(metadata, dict):
                raise ValueError("metadata must be a dict or None")
            vector = it["vector"]
            if not isinstance(vector, (list, tuple)) or len(vector) == 0:
                raise ValueError("vector must be a non-empty sequence of numbers")
            vec = [float(x) for x in vector]
            if expected_dim is None:
                expected_dim = len(vec)
            elif len(vec) != expected_dim:
                raise ValueError(
                    f"dimension mismatch: expected {expected_dim}, got {len(vec)}"
                )
            rid = it.get("id")
            if rid is not None:
                rid = str(rid)
                if rid in self.records or rid in batch_ids:
                    raise ValueError(f"duplicate id: {rid}")
                batch_ids.add(rid)
            staged.append((rid, vec, dict(metadata) if metadata else {}))
        if self.dimension is None:
            self.dimension = expected_dim
        out: List[str] = []
        for rid, vec, metadata in staged:
            if rid is None:
                rid = self._next_id()
                while rid in self.records:
                    rid = self._next_id()
            self.records[rid] = {"vector": vec, "metadata": metadata}
            out.append(rid)
        return out

    def delete_many(self, ids) -> None:
        if not isinstance(ids, (list, tuple)):
            raise ValueError("ids must be a list")
        rids = [str(i) for i in ids]
        missing = [r for r in rids if r not in self.records]
        if missing:
            raise KeyError(missing[0] if len(missing) == 1 else tuple(missing))
        for r in rids:
            del self.records[r]

    # ---------- search ----------
    def search(self, query, k=5, *, filter=None, min_score=None) -> list:
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")
        if not self.records:
            return []
        if len(query) != self.dimension:
            raise ValueError(
                f"dimension mismatch: expected {self.dimension}, got {len(query)}"
            )
        q = [float(x) for x in query]

        scored = []
        for rid, rec in self.records.items():
            if filter is not None and not self._matches(rec["metadata"], filter):
                continue
            if self.metric == "cosine":
                score = cosine_similarity(q, rec["vector"])
            else:
                score = euclidean_distance(q, rec["vector"])
            if min_score is not None:
                if self.metric == "cosine" and score < min_score:
                    continue
                if self.metric == "euclidean" and score > min_score:
                    continue
            scored.append((rid, score, rec))

        if self.metric == "cosine":
            scored.sort(key=lambda t: (-t[1], t[0]))
        else:
            scored.sort(key=lambda t: (t[1], t[0]))

        return [self._result(rid, score, rec) for rid, score, rec in scored[:k]]

    # ---------- advanced retrieval (IMPLEMENT THESE) ----------
    def upsert(self, id, vector=None, metadata=None) -> dict:
        """Insert or update the record identified by `id`. Unlike `create`, an
        existing id is never an error. See the task instructions for the exact
        insert/update/merge semantics. Returns the resulting record dict."""
        raise NotImplementedError

    def recommend(self, positive_ids, negative_ids=(), k=5, *, filter=None) -> list:
        """Query-by-example: rank stored records by similarity to a target built
        from the given example ids. See the task instructions for the exact
        target construction, seed exclusion, and result contract."""
        raise NotImplementedError

    def search_mmr(
        self,
        query,
        k=5,
        *,
        fetch_k=20,
        lambda_mult=0.5,
        group_key=None,
        max_per_group=None,
        filter=None,
    ) -> list:
        """Maximal Marginal Relevance search: relevance/diversity trade-off over
        the top `fetch_k` candidates, with optional per-group result capping.
        See the task instructions for the exact algorithm, scoring, grouping,
        and result contract."""
        raise NotImplementedError

    # ---------- introspection ----------
    def count(self) -> int:
        return len(self.records)

    def __len__(self) -> int:
        return len(self.records)

    def __contains__(self, id) -> bool:
        return str(id) in self.records

    # ---------- serialization ----------
    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "records": [
                {
                    "id": rid,
                    "vector": list(rec["vector"]),
                    "metadata": copy.deepcopy(rec["metadata"]),
                }
                for rid, rec in self.records.items()
            ],
        }

    @classmethod
    def from_dict(cls, data) -> VectorStore:
        store = cls(metric=data.get("metric", "cosine"))
        for rec in data.get("records", []):
            store.create(rec["vector"], rec.get("metadata"), id=rec["id"])
        return store
