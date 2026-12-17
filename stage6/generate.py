"""Stage 6, step 5: generation run. Retrieve with a config, ask Claude, cache the answer.

Configs (what Claude receives as context):
  vector   top-5 chunks by cosine similarity
  rerank   top-5 after hybrid (RRF) + cross-encoder rerank of the top 30  (our best pipeline)
  oracle   only the gold answer chunk (answerable questions only): separates generation
           quality from retrieval quality

Same system prompt as stage 3 (answer only from the context, say "I don't know" otherwise, cite
the source label of each block). Each cached entry stores the chunk ids that reached the prompt
(check retrieval first when an answer is bad), the answer, which labels were cited and whether
any cited label was NOT in the prompt, and the token usage of the call.

Grading is a separate step: this script only produces answers.
Cached in stage6/generation.json. Needs ANTHROPIC_API_KEY in .env.

Run from the project root:
  python stage6/generate.py --configs rerank --ids 5 11 26      # probe
  python stage6/generate.py --configs vector rerank oracle      # all dev questions
"""
import argparse
import json
import re
import sys
from pathlib import Path

import anthropic
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder

sys.path.insert(0, "stage5")
from retrieval import accepted_sources, is_answer, load_index, ranking, rrf, tokenize  # noqa: E402

load_dotenv()
PDF = "sample_docs/gao-f35.pdf"
MODEL = "claude-sonnet-5-5"
CACHE = Path("stage6/generation.json")
TOP_K = 5
POOL = 30
SYSTEM_PROMPT = (
    "Answer only using the provided context. "
    "If the answer is not in the context, say you don't know. "
    "Every context block starts with a source label in square brackets, like "
    "[file.pdf, p. 7]. After each statement, cite the block(s) you used by copying "
    "its label exactly as written, for example [file.pdf, p. 7]."
)
CITATION = re.compile(r"\[([^\[\]]+?, (?:p\. [^\[\]]+|pdf page \d+))\]")
canon = lambda s: re.sub(r"(?<=[A-Za-z0-9])- (?=[A-Za-z0-9])", "-", s)

parser = argparse.ArgumentParser()
parser.add_argument("--configs", nargs="+", choices=["vector", "rerank", "oracle"], default=["vector", "rerank", "oracle"])
parser.add_argument("--split", choices=["dev", "test"], default="dev")
parser.add_argument("--ids", nargs="*", type=int, help="only these question ids")
args = parser.parse_args()

chunks, normalized, vectors, bm25, model = load_index(pdf=PDF)
normalized = [canon(n) for n in normalized]
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2") if "rerank" in args.configs else None
client = anthropic.Anthropic()
cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def source_label(chunk):
    page = f"p. {chunk['page_label']}" if chunk["page_label"] else f"pdf page {chunk['page_index'] + 1}"
    return f"{chunk['file']}, {page}"


def retrieve(q, config):
    """Chunk ids that go into the prompt, best first."""
    if config == "oracle":
        sources = [canon(s) for s in accepted_sources(q)]
        return [next(i for i in range(len(chunks)) if is_answer(normalized[i], sources))]
    vec_order = ranking(vectors @ model.encode(q["question"], normalize_embeddings=True))
    if config == "vector":
        return vec_order[:TOP_K]
    bm_scores = bm25.get_scores(tokenize(q["question"]))
    pool = ranking(rrf([vec_order, ranking(bm_scores, only_positive=True)], len(chunks)))[:POOL]
    ce = reranker.predict([(q["question"], chunks[i]["index_text"]) for i in pool])
    return [pool[j] for j in np.argsort(-ce)][:TOP_K]


questions = [q for q in json.load(open("eval/questions_gao.json", encoding="utf-8")) if q["split"] == args.split]
if args.ids:
    questions = [q for q in questions if q["id"] in args.ids]
total_in = total_out = calls = 0
for config in args.configs:
    for q in questions:
        if config == "oracle" and q["source"] is None:
            continue  # nothing to hand over for a question with no answer in the report
        key = f"{config}:{q['id']}"
        if key in cache:
            continue
        ids = retrieve(q, config)
        blocks = [f"[{source_label(chunks[i])}]\n{chunks[i]['text']}" for i in ids]
        prompt = "Context:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {q['question']}"
        response = client.messages.create(model=MODEL, max_tokens=4000, system=SYSTEM_PROMPT,
                                          messages=[{"role": "user", "content": prompt}])
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        shown = {source_label(chunks[i]) for i in ids}
        cited = sorted(set(CITATION.findall(text)))
        cache[key] = {"question": q["question"], "config": config, "chunk_ids": ids, "answer": text,
                      "stop_reason": response.stop_reason, "cited": cited,
                      "invented_labels": [c for c in cited if c not in shown],
                      "usage": {"input": response.usage.input_tokens, "output": response.usage.output_tokens}}
        CACHE.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        total_in += response.usage.input_tokens
        total_out += response.usage.output_tokens
        calls += 1
        print(f"\n[{key}] {q['question']}\n  chunks in prompt: {ids}   answer chunk among them: "
              f"{any(is_answer(normalized[i], [canon(s) for s in accepted_sources(q)]) for i in ids) if q['source'] else 'n/a (negative)'}"
              f"\n  reference: {q['answer']}\n  answer: {text}\n  cited: {cited}  invented labels: {cache[key]['invented_labels'] or 'none'}"
              f"\n  tokens: in {response.usage.input_tokens}, out {response.usage.output_tokens}")
if calls:
    cost = (total_in * 2 + total_out * 10) / 1e6
    print(f"\n{calls} calls: {total_in} input + {total_out} output tokens = ${cost:.4f}  (${cost / calls:.4f} per call)")
