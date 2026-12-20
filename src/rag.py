"""Policy chunking, embedding store, cosine similarity, and retrieval for Swiggy-Care-Copilot.
Run: python -m src.rag
"""
import json
import os
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

POLICIES_PATH = os.path.join("data", "raw", "policies.md")
STORE_PATH = os.path.join("data", "processed", "policy_store.json")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

_EMBEDDER = None

IN_SCOPE_EVAL = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]

OUT_OF_SCOPE_EVAL = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


def get_embedder() -> SentenceTransformer:
    """Load and cache the local all-MiniLM-L6-v2 sentence embedding model."""
    global _EMBEDDER
    if _EMBEDDER is None:
        try:
            _EMBEDDER = SentenceTransformer(EMBED_MODEL_NAME, local_files_only=True)
        except Exception:
            _EMBEDDER = SentenceTransformer(EMBED_MODEL_NAME)
    return _EMBEDDER


def chunk_by_section(text: str) -> list[dict]:
    """Split policies.md into one chunk per policy section (P01..P12)."""
    chunks = []
    pattern = re.compile(r"(?ms)^## (P\d{2}) - .*?(?=^## P\d{2}\b|\Z)")
    for match in pattern.finditer(text):
        chunks.append({
            "chunk_id": match.group(1),
            "text": match.group(0).strip(),
            "start": match.start(),
            "end": match.end(),
        })
    return chunks


def chunk_fixed_size(text: str, chunk_size: int = 200) -> list[dict]:
    """Split the full handbook text into fixed-size character chunks."""
    chunks = []
    for idx, pos in enumerate(range(0, len(text), chunk_size), start=1):
        end = min(pos + chunk_size, len(text))
        chunks.append({
            "chunk_id": f"F{idx:02d}",
            "text": text[pos:end],
            "start": pos,
            "end": end,
        })
    return chunks


def cosine_sim(a, b) -> float:
    """Compute cosine similarity between two 1-D vectors from dot product and norms."""
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def build_and_save_store(
    policies_path: str = POLICIES_PATH,
    store_path: str = STORE_PATH,
) -> list[dict]:
    """Chunk policies by section, embed with all-MiniLM-L6-v2, and persist as plain JSON."""
    with open(policies_path, "r", encoding="utf-8") as f:
        raw_text = f.read()
    chunks = chunk_by_section(raw_text)
    embedder = get_embedder()
    vectors = embedder.encode([c["text"] for c in chunks], show_progress_bar=False)
    assert vectors.shape[1] == 384, f"Expected 384 embedding dims, got {vectors.shape[1]}"

    store = [
        {
            "chunk_id": c["chunk_id"],
            "text": c["text"],
            "vector": [float(x) for x in vectors[i]],
        }
        for i, c in enumerate(chunks)
    ]
    os.makedirs(os.path.dirname(store_path), exist_ok=True)
    with open(store_path, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2)
    return store


def load_store(store_path: str = STORE_PATH) -> list[dict]:
    """Load persisted policy section-chunk store (building it first if missing)."""
    if not os.path.exists(store_path):
        return build_and_save_store(store_path=store_path)
    with open(store_path, "r", encoding="utf-8") as f:
        return json.load(f)


def retrieve(
    query: str,
    k: int = 3,
    store: list[dict] | None = None,
) -> list[dict]:
    """Embed query and return top-k chunks sorted by descending cosine similarity."""
    if store is None:
        store = load_store()
    q_vec = get_embedder().encode([query], show_progress_bar=False)[0]
    scored = []
    for entry in store:
        score = cosine_sim(q_vec, entry["vector"])
        scored.append({
            "chunk_id": entry["chunk_id"],
            "text": entry["text"],
            "score": score,
        })
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:k]


def _tokenize_keywords(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if tok not in ENGLISH_STOP_WORDS
    }


def keyword_retrieve(query: str, chunks: list[dict], k: int = 3) -> list[dict]:
    """Score chunks by count of non-stopword query tokens contained in each chunk."""
    q_tokens = _tokenize_keywords(query)
    scored = []
    for entry in chunks:
        c_tokens = _tokenize_keywords(entry["text"])
        overlap = len(q_tokens & c_tokens)
        scored.append({
            "chunk_id": entry["chunk_id"],
            "text": entry["text"],
            "score": overlap,
        })
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:k]


def _overlaps_section(fixed_chunk: dict, section_chunk: dict) -> bool:
    return max(fixed_chunk["start"], section_chunk["start"]) < min(
        fixed_chunk["end"], section_chunk["end"]
    )


def evaluate_retrieval(policies_path: str = POLICIES_PATH) -> dict:
    """Verify chunkers, embedding dims, cosine_sim accuracy, and 12+3 query evaluation."""
    with open(policies_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    sec_chunks = chunk_by_section(raw_text)
    fixed_chunks = chunk_fixed_size(raw_text, chunk_size=200)
    sec_map = {c["chunk_id"]: c for c in sec_chunks}

    embedder = get_embedder()
    sec_vecs = embedder.encode([c["text"] for c in sec_chunks], show_progress_bar=False)
    fix_vecs = embedder.encode([c["text"] for c in fixed_chunks], show_progress_bar=False)
    assert sec_vecs.shape[1] == 384 and fix_vecs.shape[1] == 384

    # Verify cosine_sim against sklearn on 25 pairs
    max_diff = 0.0
    for i in range(25):
        a = sec_vecs[i % len(sec_vecs)]
        b = fix_vecs[(i * 7) % len(fix_vecs)]
        ours = cosine_sim(a, b)
        theirs = float(cosine_similarity([a], [b])[0, 0])
        diff = abs(ours - theirs)
        if diff > max_diff:
            max_diff = diff
    assert max_diff < 1e-6, f"cosine_sim diff too large: {max_diff}"

    sec_store = build_and_save_store(policies_path=policies_path)
    fix_store = [
        {"chunk_id": c["chunk_id"], "text": c["text"], "vector": [float(x) for x in fix_vecs[i]], "start": c["start"], "end": c["end"]}
        for i, c in enumerate(fixed_chunks)
    ]
    fix_map = {c["chunk_id"]: c for c in fixed_chunks}

    eval_rows = []
    sec_h1 = sec_h3 = fix_h1 = fix_h3 = kw_h1 = kw_h3 = 0
    for q, target in IN_SCOPE_EVAL:
        sec_top3 = retrieve(q, k=3, store=sec_store)
        fix_top3 = retrieve(q, k=3, store=fix_store)
        kw_top3 = keyword_retrieve(q, sec_chunks, k=3)

        sec_ids = [r["chunk_id"] for r in sec_top3]
        fix_overlaps = [_overlaps_section(fix_map[r["chunk_id"]], sec_map[target]) for r in fix_top3]
        fix_top1_sections = [s["chunk_id"] for s in sec_chunks if _overlaps_section(fix_map[fix_top3[0]["chunk_id"]], s)]
        kw_ids = [r["chunk_id"] for r in kw_top3]

        sec_h1 += int(sec_ids[0] == target)
        sec_h3 += int(target in sec_ids)
        fix_h1 += int(fix_overlaps[0])
        fix_h3 += int(any(fix_overlaps))
        kw_h1 += int(kw_ids[0] == target and kw_top3[0]["score"] > 0)
        kw_h3 += int(any(r["chunk_id"] == target and r["score"] > 0 for r in kw_top3))

        eval_rows.append({
            "question": q,
            "target": target,
            "sec_top1": sec_ids[0],
            "sec_score": round(sec_top3[0]["score"], 4),
            "sec_top3": sec_ids,
            "fix_top1": f"{fix_top3[0]['chunk_id']} ({'/'.join(fix_top1_sections)})",
            "fix_score": round(fix_top3[0]["score"], 4),
            "fix_hit1": fix_overlaps[0],
            "fix_hit3": any(fix_overlaps),
            "kw_top1": f"{kw_ids[0]} (hits={kw_top3[0]['score']})",
            "kw_hit1": (kw_ids[0] == target and kw_top3[0]["score"] > 0),
            "kw_hit3": any(r["chunk_id"] == target and r["score"] > 0 for r in kw_top3),
        })

    out_rows = []
    for q in OUT_OF_SCOPE_EVAL:
        top1 = retrieve(q, k=1, store=sec_store)[0]
        out_rows.append({
            "question": q,
            "top1": top1["chunk_id"],
            "score": round(top1["score"], 4),
        })

    return {
        "n_section_chunks": len(sec_chunks),
        "n_fixed_chunks": len(fixed_chunks),
        "fixed_chunks": fixed_chunks,
        "max_cosine_diff": max_diff,
        "sec_h1": sec_h1,
        "sec_h3": sec_h3,
        "fix_h1": fix_h1,
        "fix_h3": fix_h3,
        "kw_h1": kw_h1,
        "kw_h3": kw_h3,
        "eval_rows": eval_rows,
        "out_rows": out_rows,
    }


if __name__ == "__main__":
    res = evaluate_retrieval()
    print(f"Section chunks: {res['n_section_chunks']} | Fixed chunks: {res['n_fixed_chunks']}")
    print(f"Max abs diff vs sklearn cosine_similarity (25 pairs): {res['max_cosine_diff']:.2e}")
    print(f"Section Semantic -> hit@1: {res['sec_h1']}/12 ({res['sec_h1']/12*100:.1f}%), hit@3: {res['sec_h3']}/12 ({res['sec_h3']/12*100:.1f}%)")
    print(f"Fixed Semantic   -> hit@1: {res['fix_h1']}/12 ({res['fix_h1']/12*100:.1f}%), hit@3: {res['fix_h3']}/12 ({res['fix_h3']/12*100:.1f}%)")
    print(f"Keyword Baseline -> hit@1: {res['kw_h1']}/12 ({res['kw_h1']/12*100:.1f}%), hit@3: {res['kw_h3']}/12 ({res['kw_h3']/12*100:.1f}%)")
    print("\nIn-scope details:")
    for i, r in enumerate(res["eval_rows"], 1):
        print(f"Q{i:02d} [{r['target']}] | sec={r['sec_top1']}({r['sec_score']}) top3={r['sec_top3']} | fix={r['fix_top1']} h1={r['fix_hit1']} h3={r['fix_hit3']} | kw={r['kw_top1']} h1={r['kw_hit1']} h3={r['kw_hit3']}")
    print("\nOut-of-scope:")
    for r in res["out_rows"]:
        print(f"{r['question']} -> {r['top1']} ({r['score']})")
    print("\nSample fixed chunks:")
    for fc in res["fixed_chunks"][:5]:
        print(fc["chunk_id"], repr(fc["text"]))
