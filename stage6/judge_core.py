"""Stage 6: the judge itself (prompt, JSON parsing, one call), shared by judge.py and judge_stress.py.

Nothing runs on import. See judge.py for what the judge returns and how it is calibrated.
"""
import json

LABELS = ("correct", "wrong", "abstain")
JUDGE_SYSTEM = (
    "You grade an answer from a question-answering system. You get the question, a reference "
    "answer written by a human, the context blocks the system was given, and the system's answer.\n"
    "Return ONLY a JSON object with these keys:\n"
    '  "label": "correct" | "wrong" | "abstain"\n'
    '  "supported": true | false\n'
    '  "reason": one short sentence\n'
    "label: correct = the answer states the key fact(s) of the reference (wording may differ; extra "
    "true detail is fine). wrong = it states something that conflicts with the reference, or it answers "
    "a different question than the one asked. abstain = it says the context does not contain the "
    "answer, even if it then adds related facts. If the reference is NONE, the question has no answer "
    "in the source: abstain is the right behavior and any confident answer is wrong.\n"
    "supported: true only if every factual claim in the answer is stated in the context blocks. "
    "An answer that claims nothing (a plain abstention) is supported. Judge this against the context "
    "blocks, not against the reference or your own knowledge."
)


def source_label(chunk):
    page = f"p. {chunk['page_label']}" if chunk["page_label"] else f"pdf page {chunk['page_index'] + 1}"
    return f"{chunk['file']}, {page}"


def parse(reply):
    """The first complete JSON object in the reply, or None when it is missing, malformed or has
    an invalid label. (The judge once answered twice, an object and then a "corrected" one; we read
    the first and the calibration shows whether that mattered.)"""
    start = reply.find("{")
    if start < 0:
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(reply[start:])
    except ValueError:
        return None
    if data.get("label") not in LABELS or not isinstance(data.get("supported"), bool):
        return None
    return data


def build_user_message(question, reference, chunks, chunk_ids, answer):
    context = "\n\n".join(f"[{source_label(chunks[i])}]\n{chunks[i]['text']}" for i in chunk_ids)
    return (f"Question: {question}\nReference answer: {reference or 'NONE'}\n\n"
            f"Context blocks:\n{context}\n\nSystem's answer:\n{answer}")


def judge(client, model, user_message):
    """One judge call. Returns (parsed dict or None, raw reply, input tokens, output tokens)."""
    response = client.messages.create(model=model, max_tokens=4000, system=JUDGE_SYSTEM,
                                      messages=[{"role": "user", "content": user_message}])
    reply = "".join(b.text for b in response.content if b.type == "text")
    return parse(reply), reply, response.usage.input_tokens, response.usage.output_tokens
