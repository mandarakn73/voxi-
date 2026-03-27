"""
cart_manager.py  —  Voxi+ Cart Manager
========================================
Manages per-session shopping carts in memory.
Receives parsed (intent, entities) from the NLP engine and dispatches
to the correct cart operation.

IMPROVEMENTS
------------
  ✅ execute() passes the translated English product_query to the DB search
  ✅ Fuzzy fallback: if exact search fails, tries individual tokens
  ✅ Better "product not found" messages with suggestions
  ✅ Tax (5% GST) calculated on every snapshot
  ✅ Order ID format: VX-XXXXXX (6 hex chars)
"""

import uuid
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class CartManager:
    """
    In-memory cart store.

    Structure:
        _carts = {
            "session_id": {
                product_id (int): {
                    "id":        int,
                    "name":      str,
                    "brand":     str,
                    "price":     float,
                    "qty":       int,
                    "image_url": str,
                    "emoji":     str,
                    "unit":      str,
                }
            }
        }
    """

    def __init__(self, db):
        self._db    = db
        self._carts: Dict[str, Dict[int, Dict]] = {}

    # ── PUBLIC: intent dispatcher ─────────────────────────────────────────────

    def execute(
        self,
        intent:     str,
        entities:   Dict[str, Any],
        session_id: str,
    ) -> Dict[str, Any]:
        """
        Route intent to the correct cart method.

        `entities` contains:
            product_query : str   — English, lemmatised product search string
            quantity      : int
            raw_text      : str   — the translated English command text
        """
        query    = entities.get("product_query", "").strip()
        quantity = int(entities.get("quantity", 1))

        # ── ADD ────────────────────────────────────────────────────────────────
        if intent == "ADD":
            if not query:
                return self._fail("I couldn't identify a product in your command. Please try again.")

            # Primary search
            matches = self._db.search_products(query)

            # Fallback: try each token individually
            if not matches and " " in query:
                for token in query.split():
                    if len(token) > 2:
                        matches = self._db.search_products(token)
                        if matches:
                            break

            if not matches:
                return self._fail(
                    f"Sorry, I couldn't find '{query}' in the store. "
                    "Try a different product name."
                )

            product = matches[0]
            return self.add_item(session_id, product, quantity)

        # ── REMOVE ────────────────────────────────────────────────────────────
        if intent == "REMOVE":
            if not query:
                return self._fail("Which product should I remove? Please say its name.")

            matches = self._db.search_products(query)
            if not matches:
                return self._fail(f"I couldn't find '{query}' to remove.")

            product = matches[0]
            return self.remove_item(session_id, product["id"])

        # ── VIEW ──────────────────────────────────────────────────────────────
        if intent == "VIEW":
            return self._view_cart(session_id)

        # ── TOTAL ─────────────────────────────────────────────────────────────
        if intent == "TOTAL":
            snap = self._snapshot(session_id)
            items = snap["items"]
            if not items:
                return self._ok("Your cart is empty. Add some items first!", snap)
            totals = snap["totals"]
            return self._ok(
                f"Your cart total is ₹{totals['total']:.2f} "
                f"(₹{totals['subtotal']:.2f} + ₹{totals['tax']:.2f} GST). "
                f"You have {totals['item_count']} item(s).",
                snap,
            )

        # ── CONFIRM ───────────────────────────────────────────────────────────
        if intent == "CONFIRM":
            return self.confirm_order(session_id)

        # ── CLEAR ─────────────────────────────────────────────────────────────
        if intent == "CLEAR":
            self.clear(session_id)
            return self._ok("Cart cleared! Ready for your next shopping session. 🛒", {})

        # ── UNKNOWN ───────────────────────────────────────────────────────────
        return self._fail(
            "I didn't understand that. Try: "
            "'Add 2 tomatoes', 'Show my cart', 'What is the total', or 'Confirm order'."
        )

    # ── CART OPERATIONS ───────────────────────────────────────────────────────

    def add_item(
        self,
        session_id: str,
        product:    Dict,
        quantity:   int = 1,
    ) -> Dict[str, Any]:
        cart = self._get_cart(session_id)
        pid  = product["id"]

        if pid in cart:
            cart[pid]["qty"] += quantity
        else:
            cart[pid] = {
                "id":        pid,
                "name":      product.get("name", ""),
                "brand":     product.get("brand", ""),
                "price":     float(product.get("price", 0)),
                "qty":       quantity,
                "image_url": product.get("image_url", ""),
                "emoji":     product.get("emoji", "🛍"),
                "unit":      product.get("unit", ""),
                "category":  product.get("category", ""),
            }

        snap = self._snapshot(session_id)
        name = product.get("name", "item")
        return self._ok(
            f"Added {quantity}× {name} to your cart! 🛒",
            snap,
        )

    def remove_item(self, session_id: str, product_id: int) -> Dict[str, Any]:
        cart = self._get_cart(session_id)
        if product_id not in cart:
            return self._fail("That item is not in your cart.")

        name = cart[product_id].get("name", "item")
        del cart[product_id]
        snap = self._snapshot(session_id)
        return self._ok(f"Removed {name} from your cart.", snap)

    def clear(self, session_id: str) -> None:
        self._carts[session_id] = {}

    def get_cart(self, session_id: str) -> Dict:
        return self._snapshot(session_id)

    def confirm_order(self, session_id: str) -> Dict[str, Any]:
        snap = self._snapshot(session_id)
        if not snap["items"]:
            return self._fail("Your cart is empty. Add items before confirming.")

        order_id = "VX-" + uuid.uuid4().hex[:6].upper()
        total    = snap["totals"]["total"]
        count    = snap["totals"]["item_count"]
        self.clear(session_id)

        return self._ok(
            f"Order placed! 🎉 Your order ID is {order_id}. "
            f"{count} item(s) totalling ₹{total:.2f}. Thank you for shopping with Voxi+!",
            {"order_id": order_id, "total": total},
        )

    # ── PRIVATE HELPERS ───────────────────────────────────────────────────────

    def _get_cart(self, session_id: str) -> Dict[int, Dict]:
        if session_id not in self._carts:
            self._carts[session_id] = {}
        return self._carts[session_id]

    def _snapshot(self, session_id: str) -> Dict:
        cart  = self._get_cart(session_id)
        items = list(cart.values())

        subtotal   = sum(i["price"] * i["qty"] for i in items)
        tax        = round(subtotal * 0.05, 2)
        total      = round(subtotal + tax, 2)
        item_count = sum(i["qty"] for i in items)

        return {
            "session_id": session_id,
            "items":      items,
            "totals": {
                "subtotal":   round(subtotal, 2),
                "tax":        tax,
                "total":      total,
                "item_count": item_count,
            },
        }

    def _view_cart(self, session_id: str) -> Dict[str, Any]:
        snap  = self._snapshot(session_id)
        items = snap["items"]
        if not items:
            return self._ok("Your cart is empty. Say 'Add tomatoes' to get started!", snap)

        names = ", ".join(
            f"{i['qty']}× {i['name']}" for i in items
        )
        total = snap["totals"]["total"]
        return self._ok(
            f"Your cart has: {names}. Total: ₹{total:.2f}",
            snap,
        )

    @staticmethod
    def _ok(message: str, cart: Any) -> Dict[str, Any]:
        return {"success": True,  "message": message, "cart": cart}

    @staticmethod
    def _fail(message: str) -> Dict[str, Any]:
        return {"success": False, "message": message, "cart": None}