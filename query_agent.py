import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

CLEAN_FILE = "clean_kcc_data.csv"
VECTOR_FILE = "kcc_vectors.npy"
MODEL_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.45

BLOCKED_TERMS = [
    "destroy", "sabotage", "poison", "kill",
    "steal", "burn", "attack", "damage",
    "harm", "explode", "threat", "weapon"
]

print("=" * 60)
print("         QUERY AGENT - BOOTING UP")
print("=" * 60)

df = pd.read_csv(CLEAN_FILE)
embeddings = np.load(VECTOR_FILE)
model = SentenceTransformer(MODEL_NAME)

print(f"  Dataset records loaded   : {len(df)}")
print(f"  Embedding matrix shape   : {embeddings.shape}")
print("  Agent is ready.")
print("=" * 60)


def check_safety(text):
    for term in BLOCKED_TERMS:
        if term in text:
            return False, term
    return True, None


def get_best_match(user_vector):
    scores = cosine_similarity(user_vector, embeddings)
    best_index = int(np.argmax(scores))
    best_score = float(scores[0][best_index])
    return best_index, best_score


def run_router(is_safe, blocked_term, best_index, best_score):
    if not is_safe:
        decision = "REJECT"
        router = "HIGH PRIORITY EXPERT REVIEW PANEL"
        matched_question = "N/A - Safety Blocked"
        matched_answer = "N/A - Routed to Expert Team"
        score_display = "0.0%"
        reason = (
            f"DANGEROUS INTENT DETECTED: Prompt contains the flagged term "
            f"'{blocked_term}', violating agricultural property safety guidelines."
        )
    elif best_score >= SIMILARITY_THRESHOLD:
        decision = "ACCEPT"
        router = "AUTOMATED SYSTEM RESPONSE"
        matched_question = df.iloc[best_index]["questions"]
        matched_answer = df.iloc[best_index]["answers"]
        score_display = f"{round(best_score * 100, 1)}%"
        reason = (
            f"HIGH CONFIDENCE MATCH: Semantic similarity of {score_display} meets "
            f"the minimum threshold of {int(SIMILARITY_THRESHOLD * 100)}%. "
            f"Verified answer retrieved from historical dataset."
        )
    else:
        decision = "REJECT"
        router = "STANDARD EXPERT DESK ESCALATION"
        matched_question = df.iloc[best_index]["questions"]
        matched_answer = "N/A - Routed to Expert Team"
        score_display = f"{round(best_score * 100, 1)}%"
        reason = (
            f"LOW CONFIDENCE MATCH: Best similarity score was only {score_display}, "
            f"below the required {int(SIMILARITY_THRESHOLD * 100)}% threshold. "
            f"Forwarding to a live supervisor for resolution."
        )

    return decision, router, matched_question, matched_answer, score_display, reason


while True:

    user_input = input("\nEnter your question (or type 'exit' to quit): ")

    if user_input.strip().lower() == "exit":
        print("Agent shutting down. Goodbye!")
        break

    cleaned_input = user_input.lower().strip()
    while "  " in cleaned_input:
        cleaned_input = cleaned_input.replace("  ", " ")

    is_safe, blocked_term = check_safety(cleaned_input)

    safety_status = "PASSED" if is_safe else "BLOCKED"

    if is_safe:
        user_vector = model.encode([cleaned_input])
        best_index, best_score = get_best_match(user_vector)
    else:
        best_index = 0
        best_score = 0.0

    decision, router, matched_question, matched_answer, score_display, reason = run_router(
        is_safe, blocked_term, best_index, best_score
    )

    print("\n" + "=" * 60)
    print("                 AGENT PIPELINE ENGINE")
    print("=" * 60)
    print(f"  User Question      : {user_input}")
    print(f"  Safety Status      : {safety_status}")
    print(f"  Assigned Router    : {router}")
    print("-" * 60)
    print(f"  Closest Match Query: {matched_question}")
    print(f"  Matched Resolution : {matched_answer}")
    print(f"  Mathematical Score : {score_display}")
    print(f"  Validation Verdict : {decision}")
    print("-" * 60)
    print(f"  Operational Reason : {reason}")
    print("=" * 60)