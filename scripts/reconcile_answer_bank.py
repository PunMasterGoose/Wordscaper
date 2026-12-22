"""Audit a word-only catalog and reconcile independently checked answer lists.

Reference JSON format: {"source":"example.org","entries":[
    {"level":193,"answers":["WORD","WORDS"]}]}
A per-entry source URL/domain can override the top-level source.
Require three distinct source hosts with exactly matching answer sets before
repairing a row. Do not infer missing words from letter counts or union variants.
The optional numeric metrics CSV is diagnostic only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

try:
    from .import_answer_bank import atomic_write, DEFAULT_BANK
except ImportError:
    from import_answer_bank import atomic_write, DEFAULT_BANK


def source_host(source: str) -> str:
    if not isinstance(source, str) or not source:
        raise ValueError("Missing reference source")
    host = urlsplit(source if "://" in source else "https://" + source).hostname
    if not host or "." not in host:
        raise ValueError("Invalid reference source host")
    return host.lower().removeprefix("www.")


def word_set(words) -> frozenset[str]:
    if isinstance(words, str):
        words = words.split()
    if not isinstance(words, list) or not words:
        raise ValueError("Expected a nonempty word list")
    if any(not isinstance(w, str) or not re.fullmatch(r"[A-Z]{3,9}", w) for w in words):
        raise ValueError("Answers must be uppercase alphabetic words")
    if len(set(words)) != len(words):
        raise ValueError("Duplicate answer")
    return frozenset(words)


def check_wheel(wheel: str, words: frozenset[str]) -> None:
    if not isinstance(wheel, str) or not re.fullmatch(r"[A-Z]{3,9}", wheel):
        raise ValueError("Invalid wheel")
    available = Counter(wheel)
    if any(Counter(word) - available for word in words):
        raise ValueError("Answer exceeds wheel letter multiplicities")


def load_references(paths):
    witnesses = defaultdict(dict)
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for item in payload["entries"]:
            level = int(item["level"])
            host = source_host(item.get("source", payload.get("source")))
            words = word_set(item["answers"])
            previous = witnesses[level].get(host)
            if previous is not None and previous != words:
                raise ValueError(f"Conflicting snapshots from {host} for level {level}")
            witnesses[level][host] = words
    return witnesses


def load_metrics(path):
    if path is None:
        return {}
    out = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("level_type", "main") != "main":
                continue
            level = int(row.get("level", row.get("level_id")))
            counts = Counter({i: int(row[f"words_len{i}"]) for i in range(3, 10)})
            if any(n < 0 for n in counts.values()) or sum(counts.values()) != int(row["words_total"]):
                raise ValueError(f"Invalid reference counts for level {level}")
            if level in out:
                raise ValueError(f"Duplicate numeric reference for level {level}")
            out[level] = (int(row["letters_count"]), counts)
    return out


def audit_and_reconcile(payload, witnesses, metrics, start=1, through=5000):
    catalog = {}
    detailed = {}
    for row in payload["catalog"]:
        level, pack, wheel, count, answers = row
        if level in catalog:
            raise ValueError(f"Duplicate catalog level {level}")
        words = word_set(answers)
        check_wheel(wheel, words)
        if count is not None and not max(map(len, words)) <= count <= sum(map(len, words)):
            raise ValueError(f"Impossible tile count at level {level}")
        catalog[level] = row
    for entry in payload["puzzles"]:
        level = int(entry["level"])
        if level in detailed or level in catalog:
            raise ValueError(f"Duplicate level {level}")
        words = word_set(entry["answers"])
        check_wheel(entry["wheel"], words)
        detailed[level] = entry
    results = []
    repairs = {}
    for level in range(start, through+1):
        row = catalog.get(level)
        explicit = detailed.get(level)
        if row is None and explicit is None:
            results.append({"level": level, "status": "missing_level", "metrics": "not_checked"})
            continue
        wheel = row[2] if row else explicit["wheel"]
        old = word_set(row[4] if row else explicit["answers"])
        words = old
        sources = witnesses.get(level, {})
        status = "hand_verified" if explicit else "unverified"
        reason = None
        if sources:
            if len(sources) < 3:
                reason = "fewer_than_three_distinct_sources"
            elif len(set(sources.values())) != 1:
                reason = "reference_disagreement"
            else:
                candidate = next(iter(sources.values()))
                try:
                    check_wheel(wheel, candidate)
                except ValueError:
                    reason = "reference_wheel_mismatch"
                else:
                    if not old <= candidate:
                        reason = "would_remove_existing_word"
                    elif explicit and candidate != old:
                        reason = "hand_verified_entry_requires_review"
                    elif candidate == old:
                        status = "three_sources_agree"
                    else:
                        words = candidate
                        status = "repaired_three_sources"
                        repairs[level] = [row[0], row[1], wheel, None,
                           " ".join(sorted(words, key=lambda w: (len(w), w)))]
            if reason:
                status = "review_required"
        observed_lengths = Counter(map(len, words))
        metric_status = "not_checked"
        if level in metrics:
            size, expected = metrics[level]
            if len(wheel) != size:
                metric_status = "different_wheel_size"
            elif observed_lengths == expected:
                metric_status = "length_counts_match"
            elif observed_lengths <= expected:
                metric_status = "possible_count_deficit"
            else:
                metric_status = "different_word_counts"
        results.append({
            "level": level, "status": status, "reason": reason,
            "source_hosts": sorted(sources), "wheel": wheel,
            "prior_word_count": len(old), "word_count": len(words),
            "added_words": sorted(words - old),
            "full_wheel_word_present": any(len(w) == len(wheel) for w in words),
            "metrics": metric_status,
        })
    revised = dict(payload)
    revised["catalog"] = [repairs.get(row[0], row) for row in payload["catalog"]]
    return revised, results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--reference", type=Path, action="append", default=[])
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--report", type=Path, default=Path("catalog_audit.json"))
    parser.add_argument("--from-level", type=int, default=1)
    parser.add_argument("--through", type=int, default=5000)
    parser.add_argument("--apply", action="store_true", help="Write only three-source consensus repairs")
    args = parser.parse_args(argv)
    if not 1 <= args.from_level <= args.through:
        parser.error("Invalid level range")
    payload = json.loads(args.bank.read_text(encoding="utf-8"))
    proposed, rows = audit_and_reconcile(payload, load_references(args.reference),
                              load_metrics(args.metrics), args.from_level, args.through)
    summary = {
        "levels_audited": len(rows),
        "status_counts": Counter(r["status"] for r in rows),
        "metric_counts": Counter(r["metrics"] for r in rows),
        "words_added": sum(len(r.get("added_words", [])) for r in rows),
        "without_full_wheel_word": sum(r.get("full_wheel_word_present") is False for r in rows),
        "applied": args.apply,
        "numeric_reference_note": "Word length counts flag potential differences; they do not prove a puzzle variant or missing word."
    }
    if args.apply and proposed != payload:
        backup = args.bank.with_suffix(".before-reconcile.json")
        # Never overwrite a previous backup.
        if not backup.exists():
            backup.write_bytes(args.bank.read_bytes())
        atomic_write(args.bank, proposed)
    atomic_write(args.report, {"summary": summary, "levels": rows})
    print(json.dumps(summary, indent=2))
    print(f"Report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
