"""
main.py  —  Voxi+ FastAPI Backend
===================================
MULTILINGUAL FIX APPLIED
--------------------------
The /voice/command route now correctly calls:

    1.  nlp.translate_to_english(text, lang)   ← MUST happen first
    2.  nlp.parse(english_text)                ← works on English only
    3.  cart.execute(intent, entities, sid)

Previously the translation step was missing or the `lang` parameter was
not forwarded, so Hindi / Kannada text reached spaCy untranslated and
produced "UNKNOWN" intent every time.
"""

import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from nlp_engine import NLPEngine
from cart_manager import CartManager
from database import Database

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Voxi+ API",
    version="2.1.0",
    description="Multilingual voice-based shopping assistant backend",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten to specific origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialise services once at startup
db   = Database()
nlp  = NLPEngine()
cart = CartManager(db)


# ── Request / Response models ─────────────────────────────────────────────────

class VoiceCommandRequest(BaseModel):
    text:       str
    language:   Optional[str] = "en"     # e.g. "hi", "kn", "en-US", "hi-IN"
    session_id: Optional[str] = "default"


class CartActionRequest(BaseModel):
    session_id: str
    product_id: int
    quantity:   int = 1


class OrderRequest(BaseModel):
    session_id: str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "status":   "running",
        "version":  "2.1.0",
        "products": len(db.get_all_products()),
        "languages": ["en", "hi", "kn"],
    }


@app.get("/products")
def get_products(
    query:    Optional[str] = None,
    category: Optional[str] = None,
):
    if category:
        return db.get_by_category(category)
    if query:
        return db.search_products(query)
    return db.get_all_products()


@app.get("/products/categories")
def get_categories():
    return db.get_categories()


@app.get("/products/{product_id}")
def get_product(product_id: int):
    p = db.get_product(product_id)
    if not p:
        raise HTTPException(status_code=404, detail="Product not found")
    return p


# ── MAIN VOICE ENDPOINT  ──────────────────────────────────────────────────────
@app.post("/voice/command")
def handle_voice_command(req: VoiceCommandRequest):
    """
    Full multilingual pipeline:

        Hindi / Kannada text
              ↓  translate_to_english()
        English text
              ↓  nlp.parse()
        intent + entities
              ↓  cart.execute()
        cart action + response message

    Request body:
        {
            "text":       "दो टमाटर डालो",
            "language":   "hi",
            "session_id": "user123"
        }

    Response:
        {
            "original_text":  "दो टमाटर डालो",
            "english_text":   "Add two tomatoes",
            "intent":         "ADD",
            "entities":       {"quantity": 2, "product_query": "tomato", ...},
            "response":       "Added 2 Tomatoes 1kg to your cart! 🛒",
            "cart":           { ... cart snapshot ... },
            "success":        true
        }
    """
    logger.info(f"[VOICE] text='{req.text}'  lang='{req.language}'  sid='{req.session_id}'")

    # ── Step 1: TRANSLATE  (THE FIX) ──────────────────────────────────────────
    # `req.language` is forwarded here so the correct Google Translate source
    # language is used. Without this, Hindi/Kannada text was never translated.
    english_text = nlp.translate_to_english(req.text, req.language)

    # ── Step 2: PARSE (intent + entities from English text) ───────────────────
    intent, entities = nlp.parse(english_text)

    # ── Step 3: EXECUTE cart action ───────────────────────────────────────────
    result = cart.execute(intent, entities, req.session_id)

    return {
        "original_text": req.text,
        "english_text":  english_text,
        "intent":        intent,
        "entities":      entities,
        "response":      result["message"],
        "cart":          result.get("cart"),
        "success":       result["success"],
    }


@app.get("/cart/{session_id}")
def get_cart(session_id: str):
    return cart.get_cart(session_id)


@app.post("/cart/add")
def add_to_cart(req: CartActionRequest):
    product = db.get_product(req.product_id)
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    return cart.add_item(req.session_id, product, req.quantity)


@app.delete("/cart/remove/{session_id}/{product_id}")
def remove_from_cart(session_id: str, product_id: int):
    return cart.remove_item(session_id, product_id)


@app.delete("/cart/clear/{session_id}")
def clear_cart(session_id: str):
    cart.clear(session_id)
    return {"success": True, "message": "Cart cleared."}


@app.post("/order/confirm")
def confirm_order(req: OrderRequest):
    result = cart.confirm_order(req.session_id)
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["message"])
    return result


# ── Dev server entry point ────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)