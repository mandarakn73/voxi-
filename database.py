"""
database.py  —  Voxi+ Product Database
========================================
Reads products.csv from the same folder and provides
search, filter, and lookup methods to the rest of the app.
"""

import csv
import os
from typing import List, Dict, Optional


class Database:

    def __init__(self):
        self._products: List[Dict] = []

        # Always look for products.csv in the same folder as this file
        base     = os.path.dirname(os.path.abspath(__file__))
        csv_path = os.path.join(base, "products.csv")

        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"products.csv not found at {csv_path}\n"
                "Run generate_products.py first to create it."
            )

        self._load(csv_path)
        print(f"[DB] Loaded {len(self._products)} products")

    # ── Loading ───────────────────────────────────────────────────────────────

    def _load(self, path: str):
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    row["id"]       = int(row["id"])
                    row["price"]    = float(row["price"])
                    row["rating"]   = float(row["rating"])
                    row["in_stock"] = row["in_stock"].strip().lower() == "true"

                    # keywords stored as "apple|apples|seb" → list of strings
                    row["keywords"] = [
                        k.strip().lower()
                        for k in row["keywords"].split("|")
                        if k.strip()
                    ]

                    self._products.append(row)

                except Exception as e:
                    print(f"[DB] Skipping bad row (id={row.get('id','?')}): {e}")

    # ── Public API ────────────────────────────────────────────────────────────

    def get_all_products(self) -> List[Dict]:
        """Return every product in the dataset."""
        return self._products

    def get_product(self, product_id: int) -> Optional[Dict]:
        """Return a single product by its numeric ID, or None if not found."""
        for p in self._products:
            if p["id"] == product_id:
                return p
        return None

    def get_by_category(self, category: str) -> List[Dict]:
        """Return all products in the given category (case-insensitive)."""
        cat = category.lower().strip()
        return [p for p in self._products if p["category"].lower() == cat]

    def get_categories(self) -> List[str]:
        """Return a sorted list of all unique category names."""
        return sorted(set(p["category"] for p in self._products))

    def search_products(self, query: str) -> List[Dict]:
        """
        Fuzzy keyword search.

        Scoring:
          +3  exact keyword match  (e.g. query token in p['keywords'] list)
          +2  match in product name
          +1  match in brand, category, or description

        Results are sorted by score descending, then by rating descending.
        Returns up to 50 results.
        """
        if not query or not query.strip():
            return self._products[:20]

        tokens  = query.lower().strip().split()
        results = []

        for p in self._products:
            score = 0
            for token in tokens:
                if len(token) < 2:          # skip single-character tokens
                    continue
                if token in p["keywords"]:
                    score += 3
                elif token in p["name"].lower():
                    score += 2
                elif token in p["brand"].lower():
                    score += 1
                elif token in p.get("description", "").lower():
                    score += 1
                elif token in p["category"].lower():
                    score += 1

            if score > 0:
                results.append((score, p))

        # Sort: highest score first, then highest rating first
        results.sort(key=lambda x: (-x[0], -x[1]["rating"]))
        return [p for _, p in results[:50]]