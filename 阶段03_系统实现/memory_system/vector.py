"""Deterministic offline mechanism baseline plus a real local embedding adapter.

HashEmbedding is lexical character n-gram hashing, NOT semantic embedding.
Random-hyperplane LSH performs approximate nearest-neighbour candidate search.
It has a configurable exact fallback, separately reported in query diagnostics.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import random
import re
import urllib.request


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9_]+|[\u3400-\u9fff]", text.lower())
    # Chinese bigrams are retained for exact identifiers and short names.
    for span in re.findall(r"[\u3400-\u9fff]+", text):
        words.extend(span[i:i+2] for i in range(len(span)-1))
    return words


def cosine(a, b) -> float:
    return sum(x*y for x,y in zip(a,b))


class HashEmbedding:
    name = "lexical_hash_not_semantic"

    def __init__(self, dimensions=256):
        self.dimensions = dimensions

    def encode(self, text):
        result = [0.0] * self.dimensions
        for token in tokenize(text):
            h = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            n = int.from_bytes(h, "little")
            result[n % self.dimensions] += 1.0 if n & (1 << 63) else -1.0
        norm = math.sqrt(sum(v*v for v in result)) or 1.0
        return tuple(v/norm for v in result)


class LocalEmbedding:
    """Ollama-compatible local /api/embed; never called by default.

    No model is automatically pulled and no credentials are read. Only localhost
    URLs are accepted, so running the offline prototype never uploads user data.
    """
    name = "local_model_embedding"

    def __init__(self, base_url="http://127.0.0.1:11434", model="bge-m3"):
        from urllib.parse import urlparse
        parsed = urlparse(base_url)
        if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Only local embedding services are permitted")
        self.url = base_url.rstrip("/") + "/api/embed"
        self.model = model
        self.name = f"local_model_embedding:{model}"

    def encode(self, text):
        body = json.dumps({"model":self.model,"input":text}).encode("utf-8")
        req = urllib.request.Request(self.url, body, {"Content-Type":"application/json"})
        with urllib.request.urlopen(req, timeout=60) as response:
            vector = json.load(response)["embeddings"][0]
        if not vector or any(not math.isfinite(v) for v in vector):
            raise ValueError("Invalid embedding vector")
        norm = math.sqrt(sum(v*v for v in vector)) or 1
        return tuple(float(v)/norm for v in vector)


class TransformersEmbedding:
    """Pinned local neural encoder, CLS pooling and L2 normalization.

    BAAI/bge-small-zh-v1.5 is the validated configuration. Model weights must
    already exist locally as safetensors. No remote code or pickle is loaded.
    Query instructions follow the publisher's Chinese retrieval model card.
    """
    def __init__(self, model_path, *, batch_size=16, max_length=512, threads=4,
                 query_prefix='为这个句子生成表示以用于检索相关文章：', device='cpu'):
        from pathlib import Path
        import torch
        from transformers import AutoModel, AutoTokenizer
        path = Path(model_path).resolve()
        if not path.is_dir() or not (path / 'model.safetensors').is_file():
            raise FileNotFoundError('A local safetensors model directory is required')
        if batch_size <= 0 or max_length <= 0 or threads <= 0:
            raise ValueError('batch_size, max_length and threads must be positive')
        manifest_path = path / 'download_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
        revision = manifest.get('revision', 'local_unversioned')
        repo = manifest.get('repo_id', path.name)
        self.name = f'transformers:{repo}@{revision}:cls:l2:max{max_length}'
        self.batch_size, self.max_length = batch_size, max_length
        self.query_prefix, self.device = query_prefix, device
        # CPU thread setting is explicit and recorded for repeatable experiments.
        if device == 'cpu':
            torch.set_num_threads(threads)
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(str(path), local_files_only=True,
                                               trust_remote_code=False, use_safetensors=True)
        self.model.to(device).eval()
        self.dimensions = int(self.model.config.hidden_size)
        self._torch = torch

    def encode_many(self, texts, *, query=False):
        texts = list(texts)
        results = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start+self.batch_size]
            if query:
                batch = [self.query_prefix + text for text in batch]
            inputs = self.tokenizer(batch, padding=True, truncation=True,
                                    max_length=self.max_length, return_tensors='pt')
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with self._torch.inference_mode():
                output = self.model(**inputs).last_hidden_state[:, 0]
                output = self._torch.nn.functional.normalize(output, p=2, dim=1)
            results.extend(tuple(float(x) for x in row) for row in output.cpu().tolist())
        return results

    def encode(self, text):
        return self.encode_many([str(text)])[0]

    def encode_query(self, text):
        return self.encode_many([str(text)], query=True)[0]


class LSHIndex:
    """Random hyperplane ANN: tables=4, bits=10, seed=41 by default.

    Exact fallback fills candidates when buckets are sparse. It can be disabled
    for measuring ANN recall. Parameters must be tuned on a development set.
    """
    def __init__(self, vectors, tables=4, bits=10, seed=41, use_numpy=None):
        self.vectors = vectors
        self.tables = tables
        self.bits = bits
        self._numpy = None
        if use_numpy is not False:
            try:
                import numpy as np
                self._numpy = np
            except ImportError:
                if use_numpy:
                    raise
        self.backend = 'numpy_float64' if self._numpy is not None else 'python_stdlib'
        dim = len(next(iter(vectors.values()))) if vectors else 256
        rng = random.Random(seed)
        self.planes = [
            [tuple(rng.gauss(0,1) for _ in range(dim)) for _ in range(bits)]
            for _ in range(tables)
        ]
        self.buckets = [defaultdict(set) for _ in range(tables)]
        self._keys = list(vectors)
        self._row_ids = {key: i for i, key in enumerate(self._keys)}
        if self._numpy is not None and vectors:
            np = self._numpy
            self._matrix = np.asarray([vectors[key] for key in self._keys], dtype=np.float64)
            self._planes = np.asarray(self.planes, dtype=np.float64)
            self._powers = np.asarray([1 << i for i in range(bits)], dtype=np.int64)
            signs = self._matrix @ self._planes.reshape(tables * bits, dim).T >= 0
            for i in range(tables):
                signatures = (signs[:,i*bits:(i+1)*bits] * self._powers).sum(axis=1)
                for key, signature in zip(self._keys, signatures):
                    self.buckets[i][int(signature)].add(key)
        else:
            self._matrix = None
            for key, vector in vectors.items():
                for i in range(tables):
                    self.buckets[i][self._signature(vector,i)].add(key)

    def _signature(self, vector, table):
        if self._numpy is not None and self._matrix is not None:
            return int(((self._planes[table] @ vector >= 0) * self._powers).sum())
        signature = 0
        for i,plane in enumerate(self.planes[table]):
            if cosine(vector,plane) >= 0:
                signature |= 1 << i
        return signature

    def search(self, vector, allowed, count=40, exact_fallback=True):
        candidates = set()
        for i in range(self.tables):
            signature = self._signature(vector,i)
            candidates.update(self.buckets[i].get(signature, ()))
            # One-bit probes improve recall for small Chinese benchmark sets.
            for bit in range(self.bits):
                candidates.update(self.buckets[i].get(signature ^ (1 << bit), ()))
        if allowed is not None:
            candidates.intersection_update(allowed)
        else:
            allowed = self.vectors
        used_fallback = exact_fallback and len(candidates) < min(count, len(allowed))
        if used_fallback:
            candidates = set(allowed)
        tie_refinements = 0
        if self._numpy is not None and self._matrix is not None and candidates:
            keys = list(candidates)
            values = self._matrix[[self._row_ids[key] for key in keys]] @ vector
            # BLAS and Python summation differ at machine precision. Resolve
            # near-ties using the original dot product so equal hash vectors
            # retain deterministic ID tie-breaking and identical top-k sets.
            raw = [(key, float(value)) for key, value in zip(keys, values)]
            refine = {key for key, value in raw if abs(value) <= 1e-12}
            positive = sorted((pair for pair in raw if pair[1] > 1e-12), key=lambda p:-p[1])
            start = 0
            while start < len(positive):
                end = start + 1
                while end < len(positive) and positive[start][1]-positive[end][1] <= 1e-12:
                    end += 1
                if end-start > 1:
                    refine.update(key for key,_ in positive[start:end])
                start = end
            tie_refinements = len(refine)
            # A sparse hash query often has a single nonzero coordinate.
            # Preserve the order of the scalar dot product for tie breaking.
            nonzero = [(i,x) for i,x in enumerate(vector) if x]
            def exact(key):
                other = self.vectors[key]
                if len(nonzero)*4 < len(vector) and len(other)==len(vector):
                    return sum(x*other[i] for i,x in nonzero)
                return cosine(vector,other)
            scores = [(key,max(0.0,exact(key) if key in refine else value))
                      for key,value in raw]
        else:
            scores = [(key,max(0.0,cosine(vector,self.vectors[key]))) for key in candidates]
        ranked = sorted(scores, key=lambda pair:(-pair[1],pair[0]))[:count]
        return ranked, {"candidates":len(candidates),"exact_fallback":used_fallback,
                        "tables":self.tables,"bits":self.bits,"backend":self.backend,
                        "python_tie_refinements":tie_refinements}


class HNSWIndex:
    """Read-only graph over the vectors visible in one session snapshot."""
    def __init__(self, vectors, m=16, ef_construction=100, ef_search=64):
        import faiss
        import numpy as np
        self.vectors = vectors
        self.keys = list(vectors)
        self.params = dict(m=m, ef_construction=ef_construction, ef_search=ef_search)
        self.graph = None
        if vectors:
            data = np.asarray(list(vectors.values()), dtype="float32")
            self.graph = faiss.IndexHNSWFlat(data.shape[1], m, faiss.METRIC_INNER_PRODUCT)
            self.graph.hnsw.efConstruction = ef_construction
            self.graph.hnsw.efSearch = ef_search
            self.graph.add(data)

    def search(self, vector, allowed, count=40, exact_fallback=True):
        import numpy as np
        if allowed is None:
            allowed = self.vectors.keys()
        limit = min(count, len(allowed))
        candidates = []
        if self.graph is not None and limit > 0:
            # Filter by the query's effective time before any result leaves this index.
            width = min(len(self.keys), max(count, self.params["ef_search"]))
            _, positions = self.graph.search(np.asarray([vector], dtype="float32"), width)
            candidates = [self.keys[i] for i in positions[0] if i >= 0 and self.keys[i] in allowed]
        fallback = exact_fallback and len(candidates) < limit
        if fallback:
            candidates = self.vectors.keys() & allowed
        scores = [(key, max(0.0, cosine(vector, self.vectors[key]))) for key in candidates]
        return sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:limit], {
            "backend":"faiss_hnsw", "candidates":len(candidates), "exact_fallback":fallback, **self.params}


def token_cost(value, tokenizer=None):
    text = value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,sort_keys=True)
    if tokenizer is not None:
        return len(tokenizer.encode(text))
    # Conservative UTF-8 byte budget, not a model-specific tokenizer result.
    return len(text.encode("utf-8"))

