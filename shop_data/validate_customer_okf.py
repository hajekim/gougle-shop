"""Validate customer-only OKF v0.3 bundle and prevent internal B2E policy leaks."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

FORBIDDEN_INTERNAL_TERMS = (
    "cost_krw",
    "SUP-OEM-01",
    "is_internal_test",
    "정산 보류",
    "pg-webhook",
    "q4-2026-promo-draft",
    "revenue-recognition-2025",
    "guoglestore_raw",
    "guoglestore_mart",
)


@dataclass(frozen=True)
class OkfValidationResult:
    errors: list[str]
    manifest: dict[str, Any]


def _parse_frontmatter(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---\n"):
        return {}, raw
    end = raw.find("\n---\n", 4)
    if end == -1:
        return {}, raw
    return yaml.safe_load(raw[4:end]) or {}, raw[end + 5 :]


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def validate_customer_okf(bundle_dir: Path) -> OkfValidationResult:
    """Validate customer OKF v0.3 bundle and return static manifest."""
    errors: list[str] = []
    index_path = bundle_dir / "index.md"
    if not index_path.is_file():
        return OkfValidationResult(errors=[f"Missing index.md in {bundle_dir}"], manifest={})

    idx_fm, _ = _parse_frontmatter(index_path)
    if idx_fm.get("okf_version") != "0.3":
        errors.append("Root index.md must declare okf_version: '0.3'.")
    if idx_fm.get("audience") != "customer":
        errors.append("Root index.md must declare audience: 'customer'.")

    docs: list[dict[str, Any]] = []
    for md_path in sorted(bundle_dir.rglob("*.md")):
        rel = md_path.relative_to(bundle_dir).as_posix()
        raw_text = md_path.read_text(encoding="utf-8")
        for forbidden in FORBIDDEN_INTERNAL_TERMS:
            if re.search(re.escape(forbidden), raw_text, re.IGNORECASE):
                errors.append(f"Internal B2E term '{forbidden}' leaked into customer OKF: {rel}")

        if rel in ("index.md", "log.md"):
            continue

        fm, body = _parse_frontmatter(md_path)
        if fm.get("audience") != "customer":
            errors.append(f"{rel}: audience must be 'customer'.")
        if fm.get("status") != "stable":
            errors.append(f"{rel}: customer-facing policy must have status 'stable'.")
        gen_at = (fm.get("generated") or {}).get("at")
        ver_at = (fm.get("verified") or {}).get("at")
        ver_by = str((fm.get("verified") or {}).get("by") or "")
        if not gen_at or not ver_at or not ver_by.startswith("human:"):
            errors.append(f"{rel}: customer policy requires human verification metadata.")
        elif _parse_iso(str(ver_at)) < _parse_iso(str(gen_at)):
            errors.append(f"{rel}: verified.at must be >= generated.at.")

        docs.append(
            {
                "path": rel,
                "title": fm.get("title", rel),
                "status": fm.get("status", "draft"),
                "audience": fm.get("audience", ""),
                "trust_tier": "human-reviewed" if ver_by.startswith("human:") else "unverified",
                "stale_after": fm.get("stale_after", ""),
                "summary": body.strip().splitlines()[0] if body.strip() else "",
            }
        )

    manifest = {
        "okf_version": "0.3",
        "audience": "customer",
        "document_count": len(docs),
        "documents": docs,
    }
    return OkfValidationResult(errors=errors, manifest=manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate customer-only OKF v0.3 bundle.")
    parser.add_argument("bundle_dir", type=Path, help="Path to okf_customer_bundle.")
    parser.add_argument("--manifest-out", type=Path, default=None, help="Output manifest JSON path.")
    args = parser.parse_args()
    res = validate_customer_okf(args.bundle_dir)
    if res.errors:
        raise SystemExit("\n".join(res.errors))
    if args.manifest_out is not None:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(
            json.dumps(res.manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(f"OKF_CUSTOMER_VALID: documents={res.manifest['document_count']}")


if __name__ == "__main__":
    main()
