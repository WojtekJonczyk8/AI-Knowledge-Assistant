from pathlib import Path

import anthropic
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

CHUNK_SIZE = 500  # characters
OVERLAP = 100     # characters shared between neighboring chunks
TOP_K = 3

SYSTEM_PROMPT = (
    "Answer only using the provided context. "
    "If the answer is not in the context, say you don't know. "
    "Cite the chunk numbers you used, like [chunk 3]."
)

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks


def retrieve(query, chunks, chunk_vectors, model, k=TOP_K):
    query_vector = model.encode([query], normalize_embeddings=True)[0]
    scores = chunk_vectors @ query_vector
    top_indices = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i]), chunks[i]) for i in top_indices]


def build_prompt(query, retrieved):
    context = "\n\n".join(f"[chunk {i}]\n{chunk}" for i, _, chunk in retrieved)
    return f"Context:\n{context}\n\nQuestion: {query}"


def answer(query, retrieved):
    response = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(query, retrieved)}],
    )
    return response.content[0].text


if __name__ == "__main__":
    text = Path("sample_docs/sample.txt").read_text(encoding="utf-8")
    chunks = chunk_text(text)
    print(f"{len(chunks)} chunks created")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    chunk_vectors = model.encode(chunks, normalize_embeddings=True)

    while True:
        query = input("\nQuestion (empty to quit): ").strip()
        if not query:
            break

        retrieved = retrieve(query, chunks, chunk_vectors, model)
        for index, score, chunk in retrieved:
            print(f"\n[chunk {index}] score={score:.2f}\n{chunk[:150]}...")

        print("\nAnswer:\n" + answer(query, retrieved))
