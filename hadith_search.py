"""
Core retrieval pipeline for the Semantic Hadith Retrieval System.

This is the same two-stage pipeline as Rerank_retrieval_Edited.py, refactored
into a reusable `search()` function, with two additions:

    DIALECT -> FUSHA VIA API
    Instead of a fixed regex map, the raw query is sent to the Anthropic API
    (dialect_normalizer.to_fusha) to be rewritten in Modern Standard Arabic
    before it's normalized and embedded. Since the corpus is entirely Fusha,
    this closes the vocabulary gap far more generally than a hardcoded list
    of ~10 phrases ever could.

    RELEVANCE FILTERING
    Every candidate's raw cross-encoder score is converted to a 0-1
    "relevance probability" via a sigmoid. Any candidate below
    RELEVANCE_THRESHOLD is dropped. This solves two problems at once:

    1. Off-topic queries ("what's the weather", "who won the match") end up
       with ALL candidates below the threshold -> search() returns an empty
       list -> the caller shows "please describe what you're feeling".

    2. On-topic queries where only 1 or 2 of the top-3 are genuinely close
       still return a full top-3 -> now you only get however many candidates
       actually clear the bar (0, 1, 2, or 3). Nothing is shown just to
       fill a slot.

Run calibrate_threshold.py first to pick a good RELEVANCE_THRESHOLD for your
data before trusting this in production -- the default of 0.5 is a starting
point, not a verified value.
"""

import re
import math
import json
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

from dialect_normalizer import to_fusha

DB_PATH = "chroma_db_test"
COLLECTION_NAME = "hadith_test_v1"
HADITH_PATH = "final_hadith.json"

RETRIEVE_TOP_N = 25          # fallback only -- see HadithRetriever.__init__,
                              # which raises this to the full corpus size at
                              # runtime since 90 hadiths is cheap to rerank
                              # in full and this eliminates retrieval misses
FINAL_TOP_K = 3               # max results shown to the user

# --- CALIBRATE THIS (see calibrate_threshold.py) ---
# BAAI/bge-reranker-v2-m3 has num_labels=1, so CrossEncoder.predict()
# already returns a 0-1 probability ("how likely this hadith answers the
# query") -- no extra sigmoid needed. Calibrated against 90 real queries +
# 20 off-topic queries: negatives topped out at 0.001, positives cleared
# 0.002 about 87% of the time. Re-run calibrate_threshold.py with more
# negative examples if you want to sanity-check this further.
RELEVANCE_THRESHOLD = 0.002


def normalize_arabic(text: str) -> str:
    """Cleans text of harakat, punctuation, and unifies letter forms."""
    if not text:
        return ""
    text = re.sub(r"[\u0617-\u061A\u064B-\u0652\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]", "", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"[ىي]", "ي", text)
    text = re.sub(r"ـ+", "", text)
    text = re.sub(r'[\.\,\؛\:\-\_\"\'\(\)\?\!\؟]', ' ', text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class HadithRetriever:
    """Loads models + data once; call .search(query) as many times as you like."""

    def __init__(self):
        print("Loading hadith corpus...")
        with open(HADITH_PATH, "r", encoding="utf-8") as f:
            hadiths_data = json.load(f)
        self.hadith_lookup = {str(h["id"]): h for h in hadiths_data}

        print("Connecting to ChromaDB...")
        client = chromadb.PersistentClient(path=DB_PATH)
        self.collection = client.get_or_create_collection(name=COLLECTION_NAME)

        if self.collection.count() == 0:
            raise RuntimeError(
                f"The ChromaDB collection '{COLLECTION_NAME}' at '{DB_PATH}' is empty "
                f"on this machine. Run `python Embed_test_set.py` first (in this same "
                f"working directory) to build it before running this script."
            )

        # With only ~90 hadiths, there's no need to let Stage 1 (bi-encoder)
        # discard candidates before reranking -- reranking the whole corpus
        # is cheap at this size and removes an entire class of failures
        # (correct hadith retrieved by embeddings but outside top-25). If
        # your corpus grows into the thousands, revert to a fixed
        # RETRIEVE_TOP_N (e.g. 25-50) since reranking everything stops
        # being free at that scale.
        self.retrieve_top_n = self.collection.count()
        print(f"Reranking against the full corpus ({self.retrieve_top_n} hadiths) each query.")

        print("Loading bi-encoder (BAAI/bge-m3)...")
        self.embed_model = SentenceTransformer("BAAI/bge-m3")

        print("Loading cross-encoder (BAAI/bge-reranker-v2-m3)...")
        self.reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
        print("Ready.")

    def search(self, raw_query: str):
        """
        Returns a list of up to FINAL_TOP_K dicts:
            {id, matn_no_tashkeel, label, topic, source, score}
        sorted by score descending. Returns [] if nothing clears
        RELEVANCE_THRESHOLD (i.e. the query is likely off-topic).
        """
        fusha_query = to_fusha(raw_query)
        clean_query = normalize_arabic(fusha_query)
        if not clean_query:
            return []

        # Stage 1: fast vector retrieval
        query_vec = self.embed_model.encode([clean_query], normalize_embeddings=True).tolist()
        results = self.collection.query(query_embeddings=query_vec, n_results=self.retrieve_top_n)
        candidate_ids = results["ids"][0]
        if not candidate_ids:
            return []

       # Stage 2: deep semantic scoring
        pairs = []
        for cid in candidate_ids:
            # Handle key types safely (str vs int)
            item = self.hadith_lookup.get(str(cid)) or self.hadith_lookup.get(int(cid) if str(cid).isdigit() else cid) or {}
            
            label = item.get('label', '')
            topic = item.get('topic', '')
            matn = item.get('matn_no_tashkeel', item.get('matn', ''))
            
            # Construct combined text context for reranking
            doc_text = f"{label} {topic} {matn}".strip()
            pairs.append((clean_query, doc_text))
        
        raw_scores = self.reranker.predict(pairs)

        # Sort ALL candidates first (not just top FINAL_TOP_K) so duplicates
        # can be skipped without losing a result slot to them.
        ranked = sorted(zip(candidate_ids, raw_scores), key=lambda x: -x[1])

        out = []
        seen_matn = set()
        for cid, raw_score in ranked:
            if len(out) >= FINAL_TOP_K:
                break

            # NOTE: BAAI/bge-reranker-v2-m3 has num_labels=1, so sentence-transformers'
            # CrossEncoder.predict() already applies a Sigmoid internally -- raw_score
            # IS the 0-1 relevance probability. Do NOT sigmoid() it again here.
            prob = float(raw_score)
            if prob < RELEVANCE_THRESHOLD:
                # Scores only get lower from here since `ranked` is sorted descending.
                break

            h = self.hadith_lookup[cid]
            matn = h["matn_no_tashkeel"].strip()

            # Skip near-duplicate hadiths (same matn text filed under a
            # different id/source) so a repeat never eats a result slot --
            # see e.g. the "الجامع الصغير" / "أخرجه أبو داود" duplicate pair.
            matn_key = normalize_arabic(matn)
            if matn_key in seen_matn:
                continue
            seen_matn.add(matn_key)

            out.append({
                "id": h["id"],
                "matn_no_tashkeel": matn,
                "label": h.get("label", "").strip(),
                "topic": h.get("topic", "").strip(),
                "source": h.get("source", "").strip(),
                "score": round(prob, 3),
            })
        return out


@lru_cache(maxsize=1)
def get_retriever() -> "HadithRetriever":
    """Singleton so Gradio / a notebook doesn't reload the models on every call."""
    return HadithRetriever()


if __name__ == "__main__":
    retriever = get_retriever()
    for q in ["حاسس اني بذنب كتير وخايف من كثر ذنوبي", "شو الطقس اليوم بعمان؟"]:
        print(f"\nQuery: {q}")
        hits = retriever.search(q)
        if not hits:
            print("  -> No relevant hadith found (would show rejection message).")
        for h in hits:
            print(f"  [{h['score']}] id={h['id']} topic={h['topic']}")
