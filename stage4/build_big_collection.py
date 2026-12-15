"""Stage 4, step 6a: build a large collection so that Qdrant builds an HNSW index.

177 chunks are too few: Qdrant only builds HNSW above a size threshold, so there
is nothing to compare. We take the 177 real chunk vectors from 'nist_csf' and
make noisy copies of them (real cluster structure, synthetic scale), then upload
N_POINTS vectors to a new collection 'nist_big'.

Caveat: synthetic data. The exact-vs-HNSW comparison is meaningful, the absolute
numbers are not what a real 100k-chunk corpus would give.

Run from the project root:  python stage4/build_big_collection.py
"""
import sys
import time

import numpy as np
from qdrant_client import QdrantClient, models

SOURCE = "nist_csf"
BIG = "nist_big"
N_POINTS = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
NOISE = 0.025  # per-dimension std; on 384 dims the noise vector has norm ~0.5 (the original has norm 1)

# gRPC (port 6334) is much faster than HTTP/JSON for bulk uploads.
client = QdrantClient(host="localhost", port=6333, grpc_port=6334, prefer_grpc=True)

# 1. Read the real vectors back from Qdrant (no re-embedding needed).
points, _ = client.scroll(SOURCE, limit=1000, with_vectors=True, with_payload=False)
base = np.array([p.vector for p in points], dtype=np.float32)
print(f"read {len(base)} real vectors, shape {base.shape}")

# 2. Make N_POINTS noisy copies: pick a base vector, add Gaussian noise, renormalize to length 1.
rng = np.random.default_rng(42)
origin = rng.integers(0, len(base), size=N_POINTS)
vectors = base[origin] + rng.normal(0, NOISE, size=(N_POINTS, base.shape[1])).astype(np.float32)
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
cos_to_origin = (vectors * base[origin]).sum(axis=1)
print(f"{N_POINTS} synthetic vectors, mean cosine to their source chunk: {cos_to_origin.mean():.3f}")

# 3. New collection with the default HNSW settings (m=16, ef_construct=100).
if client.collection_exists(BIG):
    client.delete_collection(BIG)
client.create_collection(
    BIG, vectors_config=models.VectorParams(size=base.shape[1], distance=models.Distance.COSINE)
)

# 4. Upload in batches. The payload only keeps which real chunk the copy came from.
t0 = time.time()
client.upload_collection(
    BIG,
    vectors=vectors,
    payload=[{"origin": int(o)} for o in origin],
    ids=range(N_POINTS),
    batch_size=1000,
    wait=True,
)
print(f"uploaded in {time.time() - t0:.1f}s")

# 5. Wait until Qdrant has finished building the index in the background (status green).
print("waiting for the index to build...")
t0 = time.time()
while True:
    info = client.get_collection(BIG)
    if info.status == models.CollectionStatus.GREEN and info.indexed_vectors_count:
        break
    time.sleep(2)
    if time.time() - t0 > 300:
        print("gave up waiting after 300s")
        break
print(f"status={info.status}, points={info.points_count}, indexed_vectors={info.indexed_vectors_count}, "
      f"segments={info.segments_count}")
print(f"HNSW config: {info.config.hnsw_config}")
print(f"optimizer:   indexing_threshold={info.config.optimizer_config.indexing_threshold}")
