"""Seed Cloud Firestore with 60 B2C products (768d vectors), 150 variants, 185 reviews, coupons, and demo orders."""

from __future__ import annotations

import argparse
import os
from typing import Any

from shop_data.generate_catalog import EMBEDDING_DIM, generate_shop_dataset
from shop_data.projection import project_b2e_catalog_snapshot, synthesize_b2e_ledger_row


def _embed_live_768(texts: list[str], project_id: str, location: str) -> list[list[float]]:
    from google import genai
    from google.genai import types

    client = genai.Client(vertexai=True, project=project_id, location=location)
    vectors: list[list[float]] = []
    batch_size = 20
    for i in range(0, len(texts), batch_size):
        resp = client.models.embed_content(
            model="gemini-embedding-001",
            contents=texts[i : i + batch_size],
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
        )
        for emb in resp.embeddings or []:
            vectors.append(list(emb.values))
    return vectors


def seed_firestore(
    *,
    project_id: str,
    database: str = "(default)",
    live_embeddings: bool = False,
    location: str = "asia-northeast3",
) -> dict[str, Any]:
    from google.cloud import firestore
    from google.cloud.firestore_v1.vector import Vector

    db = firestore.Client(project=project_id, database=database)
    ds = generate_shop_dataset()

    b2e_rows = [synthesize_b2e_ledger_row(p) for p in ds.products]
    projected_products, projection_report = project_b2e_catalog_snapshot(b2e_rows)
    if not projection_report.zero_leak_verified:
        raise RuntimeError("B2E-to-B2C projection gate failed leak verification.")

    if live_embeddings:
        texts = [
            f"{p['product_name']} {p['category_l1']} {p['category_l2']} {' '.join(p['tags'])} {p['description']}"
            for p in projected_products
        ]
        vecs = _embed_live_768(texts, project_id=project_id, location=location)
        for p, v in zip(projected_products, vecs, strict=True):
            p["embedding_768"] = v

    def _batch_write(collection_name: str, items: list[dict[str, Any]], id_key: str) -> None:
        batch = db.batch()
        count = 0
        for doc in items:
            payload = dict(doc)
            if "embedding_768" in payload:
                payload["embedding_768"] = Vector(payload["embedding_768"])
            batch.set(db.collection(collection_name).document(str(payload[id_key])), payload)
            count += 1
            if count % 400 == 0:
                batch.commit()
                batch = db.batch()
        if count % 400 != 0:
            batch.commit()

    _batch_write("products", projected_products, "sku_id")
    _batch_write("variants", ds.variants, "variant_id")
    _batch_write("reviews", ds.reviews, "review_id")
    _batch_write("customers", ds.customers, "customer_id")
    _batch_write("coupons", ds.coupons, "coupon_code")
    _batch_write("orders", ds.orders, "order_id")
    db.close()

    return {
        "products": len(projected_products),
        "variants": len(ds.variants),
        "reviews": len(ds.reviews),
        "customers": len(ds.customers),
        "coupons": len(ds.coupons),
        "orders": len(ds.orders),
        "stripped_b2e_fields": projection_report.stripped_field_occurrences,
        "projection_sha256": projection_report.snapshot_sha256[:16],
    }


def main() -> int:
    default_location = os.environ.get("EMBEDDING_LOCATION", "").strip() or "asia-northeast3"
    parser = argparse.ArgumentParser(description="Seed GuogleShop B2C data into Cloud Firestore.")
    parser.add_argument("--project-id", default=os.environ.get("GOOGLE_CLOUD_PROJECT", ""))
    parser.add_argument("--database", default=os.environ.get("FIRESTORE_DATABASE", "") or "(default)")
    parser.add_argument("--live-embeddings", action="store_true")
    parser.add_argument("--location", default=default_location)
    args = parser.parse_args()
    project_id = args.project_id.strip()
    database = args.database.strip() or "(default)"
    location = args.location.strip() or "asia-northeast3"
    if not project_id:
        raise SystemExit("ERROR: --project-id or GOOGLE_CLOUD_PROJECT is required.")
    summary = seed_firestore(
        project_id=project_id,
        database=database,
        live_embeddings=args.live_embeddings,
        location=location,
    )
    print(f"FIRESTORE_SEED_OK: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
