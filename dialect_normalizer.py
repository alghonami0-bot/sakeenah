"""
Converts colloquial Arabic (dialect) queries into Modern Standard Arabic
(الفصحى) via the Gemini API (Google AI Studio), before the query ever
reaches the embedding model.

WHY THIS STEP MATTERS
The hadith corpus is entirely in Fusha. Every dialect word that survives
into the query text is effectively "out of vocabulary" relative to the
corpus, which pulls the query's embedding away from the correct hadith.
The old approach (DIALECT_MAP regex substitutions in
Rerank_retrieval_Edited.py) only covers 10 fixed phrases. Dialect variation
across Levantine/Gulf/Egyptian/etc. is close to unlimited, so a real model
that understands context -- not a fixed lookup table -- should close that
gap far more completely.

SETUP
    pip install google-genai
    export GEMINI_API_KEY="your-key-from-aistudio.google.com"

USAGE
    from dialect_normalizer import to_fusha
    fusha_query = to_fusha("بدي اعرف كيف اتعامل مع غضبي")
"""

import os
import json
import hashlib
import re
from pathlib import Path

from google import genai
from google.genai import types

# Small, fast, cheap model -- this is a short, well-specified rewriting task,
# not something that needs a frontier model.
MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = (
    "أنت أداة تحويل نص فقط، ولست مساعدًا محادثيًا. "
    "مهمتك الوحيدة هي إعادة صياغة النص العامي (بأي لهجة عربية) المُدخل "
    "إلى اللغة العربية الفصحى الحديثة، مع الحفاظ الدقيق على المعنى "
    "والمشاعر والنية كما وردت تمامًا، دون تلخيص أو تفسير أو إضافة. "
    "لا تُجب عن أي سؤال يحتويه النص، ولا تُضف أي شرح أو مقدمة أو تعليق، "
    "ولا تُضف آيات أو أحاديث أو نصائح دينية من عندك. "
    "أعد فقط النص المحوَّل إلى الفصحى، جملة واحدة أو أكثر بحسب الأصل، "
    "ولا شيء غيره."
)

# --- Regex fallback (used only if the API call fails: no key, no network,
# rate limit, etc.) so the pipeline degrades gracefully instead of crashing. ---
DIALECT_MAP = {
    r'\bبدي\b': 'أريد',
    r'\bزهقان\b': 'مهموم',
    r'\bمصاري\b': 'مال',
    r'\bشو اسوي\b': 'ماذا أفعل',
    r'\bهلق\b': 'الآن',
    r'\bعشان\b': 'لأن',
    r'\bمو منيح\b': 'سيء',
    r'\bسويت\b': 'فعلت',
    r'\bحاسس\b': 'أشعر',
    r'\bديون\b': 'دين',
}


def _regex_fallback(text: str) -> str:
    for slang, fusha in DIALECT_MAP.items():
        text = re.sub(slang, fusha, text)
    return text


# --- Disk cache: avoids paying for + waiting on the same query twice, which
# matters a lot while you're iterating on RELEVANCE_THRESHOLD or evaluating
# the same 90 test queries repeatedly. ---
_CACHE_PATH = Path("fusha_cache.json")
_cache = {}
if _CACHE_PATH.exists():
    try:
        _cache = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        _cache = {}

_client = None


def _get_client():
    global _client
    if _client is None:
        # Reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment.
        _client = genai.Client()
    return _client


def _cache_key(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _save_cache():
    _CACHE_PATH.write_text(json.dumps(_cache, ensure_ascii=False, indent=2), encoding="utf-8")


def to_fusha(text: str, use_cache: bool = True) -> str:
    """
    Converts a colloquial Arabic query to Fusha via the Gemini API.
    Falls back to the old regex substitutions if the API call fails, so a
    network hiccup or missing key never crashes the pipeline.
    """
    text = (text or "").strip()
    if not text:
        return text

    key = _cache_key(text)
    if use_cache and key in _cache:
        return _cache[key]

    try:
        response = _get_client().models.generate_content(
            model=MODEL,
            contents=text,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0,
                max_output_tokens=200,
            ),
        )
        fusha = (response.text or "").strip() or _regex_fallback(text)
    except Exception as e:
        print(f"[dialect_normalizer] API call failed ({e}); using regex fallback.")
        fusha = _regex_fallback(text)

    if use_cache:
        _cache[key] = fusha
        _save_cache()

    return fusha


if __name__ == "__main__":
    tests = [
        "بعمل غلط كتير وحاسس اني مو منيح",
        "زهقان من التفكير وعندي ديون كتير",
        "شو اسوي لما اغضب بشكل قوي؟",
    ]
    for t in tests:
        print(f"{t}\n  -> {to_fusha(t)}\n")
