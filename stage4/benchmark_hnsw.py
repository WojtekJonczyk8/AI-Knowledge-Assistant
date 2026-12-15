"""Stage 4, step 6b: exact search vs HNSW on the 100k-vector collection.

For N_QUERIES query vectors we run:
  - exact search  (search_params exact=True): compares against every vector; the reference answer
  - HNSW search   (hnsw_ef = 10, 32, 64, 128, 256): follows the graph, may miss true neighbours
and measure
  - latency:       time per query (median and 95th percentile)
  - index recall:  how many of the exact top-10 ids HNSW also returned (1.0 = identical)
  - memory:        what the Qdrant container uses (docker stats)

Queries are noisy copies of real chunk vectors (different noise seed than the data), so they
come from the same distribution as the collection. Needs `python stage4/build_big_collection.py`.

Run from the project root:  python stage4/benchmark_hnsw.py
"""
import subprocess
import time

import numpy as np
from qdrant_client import QdrantClient, models

SOURCE = "nist_csf"
BIG = "nist_big"
K = 10
N_QUERIES = 200
EF_VALUES = [10, 32, 64, 128, 256]
NOISE = 0.025

client = QdrantClient(host="localhost", port=6333, grpc_port=6334, prefer_grpc=True)

# Query vectors: noisy copies of the real chunks, with a different seed than the data (42).
points, _ = client.scroll(SOURCE, limit=1000, with_vectors=True, with_payload=False)
base = np.array([p.vector for p in points], dtype=np.float32)
rng = np.random.default_rng(7)
queries = base[rng.integers(0, len(base), size=N_QUERIES)]
queries = queries + rng.normal(0, NOISE, size=queries.shape).astype(np.float32)
queries /= np.linalg.norm(queries, axis=1, keepdims=True)


def run(search_params):
    """Run all queries one by one; return (list of result id lists, list of latencies in ms)."""
    results, times = [], []
    for q in queries:
        t0 = time.perf_counter()
        res = client.query_points(
            BIG, query=q.tolist(), limit=K, search_params=search_params, with_payload=False
        )
        times.append((time.perf_counter() - t0) * 1000)
        results.append([p.id for p in res.points])
    return results, times


# Warm-up so the first timed run doesn't pay for cold caches.
run(models.SearchParams(exact=True))

exact_ids, exact_times = run(models.SearchParams(exact=True))
print(f"{'setting':<14}{'median ms':>11}{'p95 ms':>9}{'recall@10':>11}")
print(f"{'exact':<14}{np.median(exact_times):>11.1f}{np.percentile(exact_times, 95):>9.1f}{1.0:>11.3f}")

for ef in EF_VALUES:
    ids, times = run(models.SearchParams(hnsw_ef=ef))
    recall = np.mean([len(set(a) & set(b)) / K for a, b in zip(ids, exact_ids)])
    print(f"{'hnsw ef=' + str(ef):<14}{np.median(times):>11.1f}{np.percentile(times, 95):>9.1f}{recall:>11.3f}")

# Memory: raw vectors vs what the whole container uses.
info = client.get_collection(BIG)
raw_mb = info.points_count * base.shape[1] * 4 / 1e6
print(f"\nraw vectors: {info.points_count} x {base.shape[1]} x 4 bytes = {raw_mb:.0f} MB")
stats = subprocess.run(
    ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", "qdrant"],
    capture_output=True, text=True,
)
print(f"qdrant container memory (docker stats): {stats.stdout.strip() or stats.stderr.strip()}")
