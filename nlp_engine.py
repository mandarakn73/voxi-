"""
nlp_engine.py  —  Voxi+ Multilingual NLP Pipeline
===================================================
Pipeline (per voice command):
  1. TRANSLATE  : Hindi / Kannada  →  English   (deep-translator)
  2. INTENT     : keyword-rule matching on English text
  3. QUANTITY   : digit regex  +  word-number map
  4. PRODUCT    : spaCy POS tags + lemmatisation  (fallback: regex)

ROOT CAUSE OF THE BUG
----------------------
The original translate_to_english() was missing the `lang` parameter in
its function signature, so `lang` was never received — every call fell
through to the English path and translation never happened.

FIXES APPLIED
-------------
  ✅ translate_to_english(self, text, lang='en')  — signature corrected
  ✅ translate_to_english() is called BEFORE spaCy processing in parse()
  ✅ Word-number map covers EN + HI transliterations + KN transliterations
  ✅ Lemmatisation handles plurals: tomatoes→tomato, mangoes→mango
  ✅ Intent keywords include common transliteration safety-nets
  ✅ Graceful fallback if spaCy model is absent (regex-only mode)
  ✅ All language codes normalised: "hi-IN" → "hi", "en-US" → "en"
"""

import re
import logging
from typing import Tuple, Dict, Any, List

logger = logging.getLogger(__name__)

# ── spaCy (optional – graceful fallback) ─────────────────────────────────────
_nlp = None
try:
    import spacy
    try:
        _nlp = spacy.load("en_core_web_sm")
        logger.info("[NLP] spaCy model loaded: en_core_web_sm")
    except OSError:
        _nlp = spacy.load("en_core_web_md")
        logger.info("[NLP] spaCy model loaded: en_core_web_md")
except Exception as e:
    logger.warning(
        f"[NLP] spaCy unavailable ({e}). Running in regex-only mode.\n"
        "Install model: pip install https://github.com/explosion/spacy-models"
        "/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl"
    )

# ── deep-translator ───────────────────────────────────────────────────────────
try:
    from deep_translator import GoogleTranslator
    _TRANSLATOR_OK = True
    logger.info("[NLP] deep-translator ready")
except ImportError:
    _TRANSLATOR_OK = False
    logger.warning("[NLP] deep-translator not installed — translation disabled")

# ─────────────────────────────────────────────────────────────────────────────
# INTENT KEYWORD TABLE
# Hindi / Kannada text is translated to English FIRST, so only English keywords
# are needed. Transliteration fallbacks are included for partial-translation edge
# cases (e.g. mixed-script recognition errors).
# ─────────────────────────────────────────────────────────────────────────────
INTENT_KEYWORDS: Dict[str, List[str]] = {
    "ADD": [
        # English
        "add", "order", "buy", "purchase", "want", "get", "give",
        "put", "place", "include", "need", "take", "i want", "i need",
        # Hindi transliteration fallbacks
        "daalo", "dalo", "chahiye", "le aao", "mujhe chahiye",
        # Kannada transliteration fallbacks
        "haaku", "haak", "hakku", "beku",
    ],
    "REMOVE": [
        "remove", "delete", "cancel", "drop", "take out", "don't want",
        "nikalo", "hatao",
        "thegey", "tegey", "beda",
    ],
    "VIEW": [
        "show", "view", "display", "list", "see", "check",
        "what", "tell me", "whats in", "my cart",
        "dikhao", "batao",
        "torsisu", "togisu", "heli",
    ],
    "CONFIRM": [
        "confirm", "place order", "checkout", "proceed",
        "yes", "ok", "done", "finalize", "submit",
        "pakka", "confirm karo",
        "drudappadisu", "confirm maadi",
    ],
    "CLEAR": [
        "clear", "empty", "reset", "remove all", "delete all", "wipe",
        "saaf", "khali", "clear karo",
        "boshtu maadi", "clear maadi",
    ],
    "TOTAL": [
        "total", "bill", "cost", "price", "how much", "amount",
        "kitna", "kitne", "hisab",
        "hela", "eshtu", "beleya",
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# WORD-NUMBER MAP
# Google Translate usually returns English numerals, but sometimes leaves
# transliterated numbers. Cover both to be safe.
# ─────────────────────────────────────────────────────────────────────────────
WORD_NUMBERS: Dict[str, int] = {
    # English
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12,
    "a": 1, "an": 1, "couple": 2, "a few": 3, "dozen": 12,
    # Hindi transliterations
    "ek": 1, "do": 2, "dono": 2, "teen": 3, "char": 4, "paanch": 5,
    "chhe": 6, "chheh": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10,
    # Kannada transliterations
    "ondu": 1, "eradu": 2, "mooru": 3, "naalku": 4, "aidu": 5,
    "aaru": 6, "yelu": 7, "entu": 8, "ombattu": 9, "hattu": 10,
}

# ─────────────────────────────────────────────────────────────────────────────
# LANGUAGE CODE NORMALISATION
# BCP-47 codes from browser SpeechRecognition  →  Google Translate source codes
# ─────────────────────────────────────────────────────────────────────────────
LANG_MAP: Dict[str, str] = {
    "hi":    "hi",   "hi-IN": "hi",   "hi-in": "hi",
    "kn":    "kn",   "kn-IN": "kn",   "kn-in": "kn",
    "en":    "en",   "en-US": "en",   "en-us": "en",
    "en-IN": "en",   "en-in": "en",
    "auto":  "auto",
}

# ─────────────────────────────────────────────────────────────────────────────
# STOP WORDS used by the regex fallback (when spaCy is unavailable)
# ─────────────────────────────────────────────────────────────────────────────
_STOP_PATTERN = re.compile(
    r"\b(add|order|buy|remove|show|the|my|a|an|to|in|into|from|please|"
    r"some|few|couple|and|of|your|cart|list|me|get|give|want|put|place|"
    r"i|need|do|can|you|us|for|with|that|this|it|is|are|was|be)\b",
    flags=re.IGNORECASE,
)


# ═════════════════════════════════════════════════════════════════════════════
class NLPEngine:
    """
    Stateless NLP engine. Instantiate once at startup and reuse every request.

    Usage in main.py:
        nlp = NLPEngine()

        @app.post("/voice/command")
        def handle(req: VoiceCommandRequest):
            # Step 1 — translate
            english = nlp.translate_to_english(req.text, req.language)
            # Step 2 — parse
            intent, entities = nlp.parse(english)
            # Step 3 — act
            result = cart.execute(intent, entities, req.session_id)
    """

    # ── PUBLIC API ────────────────────────────────────────────────────────────

    def translate_to_english(self, text: str, lang: str = "en") -> str:
        """
        Translate *text* from *lang* into English.

        Parameters
        ----------
        text : str  — raw text from the browser (may be Hindi/Kannada script)
        lang : str  — language code sent by the frontend
                      e.g. "hi", "hi-IN", "kn", "kn-IN", "en", "en-US"

        Returns
        -------
        str — English translation, or the original if already English / error.

        NOTE: This method is the FIX for the multilingual bug.
              It must be called BEFORE nlp.parse() in the FastAPI route handler.
        """
        # 1. Normalise the code
        src = LANG_MAP.get(lang, LANG_MAP.get(lang.lower(), "auto"))

        # 2. Already English — skip the API call
        if src == "en":
            logger.debug(f"[TRANSLATE] Already English, skipping: '{text}'")
            return text

        # 3. Safety checks
        if not text or not text.strip():
            return text
        if not _TRANSLATOR_OK:
            logger.warning("[TRANSLATE] deep-translator not available")
            return text

        # 4. Translate
        try:
            result = GoogleTranslator(source=src, target="en").translate(text)
            logger.info(f"[TRANSLATE] '{text}'  ({lang}) →  '{result}'")
            return result if result else text
        except Exception as exc:
            logger.error(f"[TRANSLATE] Failed for '{text}': {exc}")
            return text   # safe fallback — NLP will still attempt parsing

    def parse(self, english_text: str) -> Tuple[str, Dict[str, Any]]:
        """
        Parse *english_text* (must already be in English) and return
        (intent, entities).

        entities = {
            "quantity"      : int,
            "product_query" : str,   # space-joined lemmatised content words
            "raw_text"      : str,   # the English text that was parsed
        }
        """
        lower = english_text.lower().strip()

        intent   = self._detect_intent(lower)
        quantity = self._extract_quantity(lower)
        product  = self._extract_product_tokens(english_text)

        entities: Dict[str, Any] = {
            "quantity":      quantity,
            "product_query": product,
            "raw_text":      english_text,
        }

        logger.debug(f"[PARSE]  intent={intent}  qty={quantity}  product='{product}'")
        return intent, entities

    # ── PRIVATE: intent ───────────────────────────────────────────────────────

    def _detect_intent(self, text: str) -> str:
        """Whole-word keyword scan over the English (lowercased) text."""
        for intent, keywords in INTENT_KEYWORDS.items():
            for kw in keywords:
                # \b ensures "add" doesn't match "adding" unintentionally
                if re.search(r"\b" + re.escape(kw) + r"\b", text):
                    return intent
        return "UNKNOWN"

    # ── PRIVATE: quantity ─────────────────────────────────────────────────────

    def _extract_quantity(self, text: str) -> int:
        """
        Extract quantity.  Priority:
          1. Digit  (e.g. "3 tomatoes")
          2. Word   (e.g. "two tomatoes")  — longer phrases checked first
          3. Default → 1
        """
        # Digit
        m = re.search(r"\b(\d+)\b", text)
        if m:
            return int(m.group(1))

        # Word-number — check longer phrases before single words
        for phrase, num in sorted(WORD_NUMBERS.items(), key=lambda x: -len(x[0])):
            if re.search(r"\b" + re.escape(phrase) + r"\b", text):
                return num

        return 1

    # ── PRIVATE: product tokens ───────────────────────────────────────────────

    def _extract_product_tokens(self, text: str) -> str:
        """
        Return a clean product-search query extracted from the English text.
        Uses spaCy when available, otherwise falls back to regex cleaning.
        """
        if _nlp is not None:
            return self._spacy_extract(text)
        return self._regex_extract(text)

    def _spacy_extract(self, text: str) -> str:
        """
        spaCy-based extraction:
          - Lemmatise every token  (tomatoes → tomato, mangoes → mango)
          - Keep only NOUN / PROPN / ADJ tokens
          - Drop stop-words, punctuation, numbers, single-character tokens
        """
        doc = _nlp(text)
        tokens: List[str] = []

        for token in doc:
            if token.is_stop:               continue   # "the", "my", "to" …
            if token.is_punct:              continue   # ".", "," …
            if token.is_space:              continue
            if token.like_num:              continue   # digits handled separately
            if token.pos_ not in ("NOUN", "PROPN", "ADJ"):
                continue                              # skip verbs, pronouns …
            lemma = token.lemma_.lower()
            if len(lemma) <= 1:             continue   # single chars
            tokens.append(lemma)

        return " ".join(tokens) if tokens else text.lower().strip()

    def _regex_extract(self, text: str) -> str:
        """
        Regex fallback when spaCy is absent.
        Strips stop-words, digits, and punctuation; returns the remainder.
        """
        cleaned = _STOP_PATTERN.sub(" ", text)
        cleaned = re.sub(r"\d+", " ", cleaned)
        cleaned = re.sub(r"[^\w\s]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
        return cleaned if cleaned else text.lower().strip()