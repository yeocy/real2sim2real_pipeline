"""Small NumPy 2 compatible L2 search adapter for the legacy ML stages.

Only the FAISS API used by this repository is implemented. Search is batched
to avoid allocating a full query-by-database distance matrix.
"""

import numpy as np
import torch


class StandardGpuResources:
    pass


class IndexFlatL2:
    def __init__(self, dimension):
        self.dimension = int(dimension)
        self.reset()

    def reset(self):
        self._vectors = None

    def add(self, vectors):
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(f"Expected vectors with dimension {self.dimension}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        data = torch.as_tensor(vectors, device=device)
        self._vectors = data if self._vectors is None else torch.cat((self._vectors, data))

    def search(self, queries, k):
        queries = np.asarray(queries, dtype=np.float32)
        if self._vectors is None or not len(self._vectors):
            raise ValueError("Search index has no vectors")
        if queries.ndim != 2 or queries.shape[1] != self.dimension:
            raise ValueError(f"Expected queries with dimension {self.dimension}")
        k = int(k)
        if k < 1:
            raise ValueError("k must be positive")
        database = self._vectors
        n = min(k, len(database))
        distances, indices = [], []
        # A small query batch keeps memory bounded even for large mesh feature banks.
        for start in range(0, len(queries), 64):
            query = torch.as_tensor(queries[start:start + 64], device=database.device)
            best_d = torch.full((len(query), n), float("inf"), device=database.device)
            best_i = torch.full((len(query), n), -1, dtype=torch.long, device=database.device)
            for base in range(0, len(database), 16384):
                chunk = database[base:base + 16384]
                dist = torch.cdist(query[None], chunk[None])[0].square()
                local_d, local_i = torch.topk(dist, min(n, len(chunk)), largest=False)
                local_i += base
                merged_d = torch.cat((best_d, local_d), dim=1)
                merged_i = torch.cat((best_i, local_i), dim=1)
                best_d, selected = torch.topk(merged_d, n, largest=False)
                best_i = torch.gather(merged_i, 1, selected)
            if n < k:
                best_d = torch.nn.functional.pad(best_d, (0, k - n), value=float("inf"))
                best_i = torch.nn.functional.pad(best_i, (0, k - n), value=-1)
            distances.append(best_d.cpu().numpy())
            indices.append(best_i.cpu().numpy())
        return np.concatenate(distances), np.concatenate(indices)


def index_cpu_to_gpu(_resources, _device, index):
    return index
