#!/usr/bin/env python3
"""Run the queriability agent on extracted atomic clauses.

Each unique clause string in the manifest is judged once. The same assessment
is then written onto every leaf that uses that string, so duplicate wording
cannot receive two different verdicts. The extracted ``type`` and ``content``
are copied unchanged; a restatement lives only in ``rewritten_clause``.

Reads ``text2query/evaluation/raw/02_clause_queriability/`` and writes:

    text2query/evaluation/agent_outputs/<model_name>/02_queriability/<query>/<clause>.json

This step does not read gold decomposition trees and does not use the
topic-level isolated runner.

Usage (from the repository root)::

    python text2query/experiments/02_run_queriability.py --config config.json

``config.json`` is the implementation model config (``MODEL_NAME``,
``MODEL_PROVIDER``, and that provider's credentials). The concept catalog
is not loaded.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

_TEXT2QUERY = Path(__file__).resolve().parent.parent
_IMPLEMENTATION = _TEXT2QUERY / "implementation"
if str(_IMPLEMENTATION) not in sys.path:
    sys.path.insert(0, str(_IMPLEMENTATION))

_EXPERIMENTS = Path(__file__).resolve().parent
if str(_EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(_EXPERIMENTS))

from common import OUTPUT_ROOT, load_config, model_dir_name, write_json  # noqa: E402
from phoenix_ehr.core.querying.generation.query_generator import QueryGenerator  # noqa: E402

LEAVES_ROOT = _TEXT2QUERY / "evaluation" / "raw" / "02_clause_queriability"
MANIFEST_NAME = "manifest.json"
STEP_ID = "02_queriability"


def load_manifest(path: Path) -> list[dict[str, Any]]:
    """Return the unique-string records from the clause manifest."""
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    strings = payload.get("strings") if isinstance(payload, dict) else None
    if not isinstance(strings, list) or not strings:
        raise ValueError(f"{path} must contain a non-empty strings array")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, entry in enumerate(strings):
        if not isinstance(entry, dict):
            raise ValueError(f"{path} strings[{index}] must be an object")
        content = entry.get("content")
        occurrences = entry.get("occurrences")
        if not isinstance(content, str) or content == "":
            raise ValueError(f"{path} strings[{index}] is missing content")
        if content in seen:
            raise ValueError(f"{path} repeats content at strings[{index}]")
        if not isinstance(occurrences, list) or not occurrences:
            raise ValueError(f"{path} strings[{index}] is missing occurrences")
        parsed: list[dict[str, str]] = []
        for occurrence in occurrences:
            if not isinstance(occurrence, dict):
                raise ValueError(f"{path} strings[{index}] has a non-object occurrence")
            query_id = occurrence.get("queryId")
            clause_id = occurrence.get("clauseId")
            if not isinstance(query_id, str) or not isinstance(clause_id, str):
                raise ValueError(f"{path} strings[{index}] has an incomplete occurrence")
            parsed.append({"queryId": query_id, "clauseId": clause_id})
        seen.add(content)
        records.append({"content": content, "occurrences": parsed})
    return records


def load_leaf(leaves_root: Path, query_id: str, clause_id: str, content: str) -> dict[str, Any]:
    """Read one extracted leaf and require it to be that manifest string."""
    path = leaves_root / query_id / f"{clause_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing leaf for {query_id}/{clause_id} at {path}")
    with path.open(encoding="utf-8") as handle:
        leaf = json.load(handle)
    if not isinstance(leaf, dict):
        raise ValueError(f"{path} must be a JSON object")
    if leaf.get("content") != content:
        raise ValueError(
            f"{path} content does not match the manifest string for {query_id}/{clause_id}"
        )
    clause_type = leaf.get("type")
    if not isinstance(clause_type, str) or not clause_type:
        raise ValueError(f"{path} is missing type")
    return leaf


def assessment_document(leaf: dict[str, Any], assessment: Any) -> dict[str, Any]:
    """Leaf type and content, plus the model assessment. Content is not rewritten."""
    payload = assessment.model_dump(mode="json")
    return {
        "type": leaf["type"],
        "content": leaf["content"],
        "queriability": {
            "queriable": bool(payload.get("queriable")),
            "reason": payload.get("reason") or "",
            "clarifying_question": payload.get("clarifying_question") or "",
            "proposed_definition": payload.get("proposed_definition") or "",
            "rewritten_clause": payload.get("rewritten_clause") or "",
        },
    }


def output_leaf_path(output_root: Path, model_name: str, query_id: str, clause_id: str) -> Path:
    return (
        output_root
        / model_dir_name(model_name)
        / STEP_ID
        / query_id
        / f"{clause_id}.json"
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    log = logging.getLogger("experiments.02_run_queriability")

    parser = argparse.ArgumentParser(
        description=(
            "Run queriability in isolation on extracted clause leaves and write "
            "evaluation/agent_outputs/<model_name>/02_queriability/<query>/<clause>.json."
        )
    )
    parser.add_argument("--config", required=True, type=Path, help="Path to config.json.")
    parser.add_argument(
        "--leaves",
        type=Path,
        default=LEAVES_ROOT,
        help=f"Extracted clause directory (default: {LEAVES_ROOT}).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
        help=f"Output root (default: {OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on the number of unique strings to judge.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    model_name = str(cfg.get("MODEL_NAME") or "").strip()
    if not model_name:
        raise SystemExit(f"{args.config} is missing MODEL_NAME")

    manifest_path = args.leaves / MANIFEST_NAME
    records = load_manifest(manifest_path)
    if args.limit is not None:
        records = records[: args.limit]
    log.info("Loaded %d unique strings from %s", len(records), manifest_path)

    generator = QueryGenerator.for_queriability(**cfg)
    succeeded = 0
    failed = 0
    for index, record in enumerate(records, start=1):
        content = record["content"]
        occurrences = record["occurrences"]
        preview = " ".join(content.split())
        if len(preview) > 80:
            preview = preview[:77] + "..."
        log.info("[%d] %s %r occurrences=%d", index, STEP_ID, preview, len(occurrences))
        try:
            leaves = [
                load_leaf(args.leaves, item["queryId"], item["clauseId"], content)
                for item in occurrences
            ]
            assessment = generator.assess_clause_text(content)
            for item, leaf in zip(occurrences, leaves):
                destination = output_leaf_path(
                    args.output_root, model_name, item["queryId"], item["clauseId"]
                )
                write_json(destination, assessment_document(leaf, assessment))
        except Exception:
            failed += 1
            log.exception("%s failed for string %d", STEP_ID, index)
            continue
        succeeded += 1

    log.info(
        "Done. succeeded=%d failed=%d. Outputs in %s",
        succeeded,
        failed,
        args.output_root / model_dir_name(model_name) / STEP_ID,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
