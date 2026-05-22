import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

CLEAN_FILE = "clean_kcc_data.csv"
VECTOR_FILE = "kcc_vectors.npy"
MODEL_NAME = "all-MiniLM-L6-v2"

print("=" * 50)
print("        EMBEDDER - VECTOR GENERATION")
print("=" * 50)

print(f"  Loading model: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)
print("  Model loaded successfully.")

df = pd.read_csv(CLEAN_FILE)
questions = df["questions"].tolist()
print(f"  Total questions to embed : {len(questions)}")

print("  Generating embeddings... please wait.")
embeddings = model.encode(questions, show_progress_bar=True)

np.save(VECTOR_FILE, embeddings)

print("=" * 50)
print(f"  Embeddings saved to      : {VECTOR_FILE}")
print(f"  Embedding matrix shape   : {embeddings.shape}")
print("  Vector generation complete.")
print("=" * 50)