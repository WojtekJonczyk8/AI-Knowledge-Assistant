# AI-Knowledge-Assistant
Document Intelligence Platform powered by RAG and Large Language Models


## Stage 0
- Related sentences scored ~0.34, unrelated 0.01-0.07.
- Stock sentences matched with zero shared words (semantic, not keyword).
- Absolute scores are low for this model, so use ranking, not fixed thresholds.
- You can use multilingual models for queries in different languages.

## Stage 1
- Answerable questions returned correct answers with chunk citations.
- Reworded questions still found the right chunk, with a slightly lower
  similarity score than the original wording.
- For a question the document can't answer, the model said it didn't know
  instead of guessing.
- Similarity scores are low in absolute terms, so ranking matters more
  than any fixed threshold.