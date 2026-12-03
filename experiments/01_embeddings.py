import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
  "A dog runs through the park",
  "A car is parked in the driveway",
  "An automobile sits outside the house",
  "A cat chases a ball in the garden",
  "The stock price dropped by five percent",
  "The market closed in the red",
  "How do I install Python on Windows?",
]

vectors = model.encode(sentences)
print("Matrix shape:", vectors.shape)  # (5, 384)

def cosine(a, b):
  return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

for i, a in enumerate(sentences):
  for j, b in enumerate(sentences):
    if i < j:
      print(f"{cosine(vectors[i], vectors[j]):.2f} | {a}  <->  {b}")
