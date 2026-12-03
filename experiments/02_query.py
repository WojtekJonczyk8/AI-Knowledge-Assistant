import numpy as np
from sentence_transformers import SentenceTransformer

# model = SentenceTransformer("all-MiniLM-L6-v2")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

sentences = [
  "A dog runs through the park",
  "A cat chases a ball in the garden",
  "The stock price dropped by five percent",
  "The market closed in the red",
  "How do I install Python on Windows?",
]

query = "Kto biega w parku?"

sentence_vectors = model.encode(sentences)
query_vector = model.encode([query])[0]


def cosine(a, b):
  return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


scores = [cosine(query_vector, v) for v in sentence_vectors]

# Print sentences from best to worst match
for index in np.argsort(scores)[::-1]:
  print(f"{scores[index]:.2f} | {sentences[index]}")
