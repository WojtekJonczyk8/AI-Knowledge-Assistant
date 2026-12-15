"""Stage 4, step 3: load the NIST chunks into a Qdrant collection.

Needs the Qdrant container running (see the docker command in the README).
The chunks are built exactly as in stage3/rag_pdf.py (cleaned, sentence-aware,
500 chars, overlap 100) so results can later be compared with the NumPy search.

Run from the project root:  python stage4/load_chunks.py
"""
import sys

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "stage3")  # the stage 3 scripts import each other by plain name
from clean_pages import clean_pages  # noqa: E402
from extract_pages import extract_pages  # noqa: E402
from sentence_chunks import chunk_pages_by_sentence  # noqa: E402

PDF = "sample_docs/NIST.CSWP.29.pdf"
COLLECTION = "nist_csf"
CHUNK_SIZE = 500
OVERLAP = 100

client = QdrantClient(host="localhost", port=6333)

# 1. Build the chunks (same as before) and embed them (same as before).
pages = clean_pages(extract_pages(PDF))
chunks = chunk_pages_by_sentence(pages, CHUNK_SIZE, OVERLAP)
model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
print(f"{len(chunks)} chunks embedded, vector size {vectors.shape[1]}")

# 2. Create the collection. We recreate it on every run, so the script can be re-run safely.
if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)
    print(f"deleted the existing collection '{COLLECTION}'")
client.create_collection(
    collection_name=COLLECTION,
    vectors_config=models.VectorParams(
        size=vectors.shape[1],            # 384 for all-MiniLM-L6-v2
        distance=models.Distance.COSINE,  # same measure as our NumPy dot product on normalized vectors
    ),
)

# 3. Upload the points: id + vector + payload (the metadata we need for citations).
client.upsert(
    collection_name=COLLECTION,
    points=[
        models.PointStruct(
            id=chunk["chunk_index"],
            vector=vector.tolist(),
            payload={
                "file": chunk["file"],
                "page_index": chunk["page_index"],
                "page_label": chunk["page_label"],
                "chunk_index": chunk["chunk_index"],
                "text": chunk["text"],
            },
        )
        for chunk, vector in zip(chunks, vectors)
    ],
)

# 4. Look at what is stored.
info = client.get_collection(COLLECTION)
print(f"\ncollection '{COLLECTION}': status={info.status}, points={info.points_count}, "
      f"indexed_vectors={info.indexed_vectors_count}")
print(f"vector config: {info.config.params.vectors}")
print(f"HNSW config:   {info.config.hnsw_config}")

point = client.retrieve(COLLECTION, ids=[116], with_payload=True, with_vectors=False)[0]
print(f"\npoint id={point.id}, payload:")
for key, value in point.payload.items():
    shown = value if key != "text" else value[:120] + "..."
    print(f"  {key}: {shown!r}")
