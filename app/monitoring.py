"""Record what each answer cost and how it went, without any text.

People may write about their health, so no question, answer or name of a visitor's file is saved.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from app import config
from app.assistant import CONFLICT, NO_MODEL

# USD per million tokens, input and output, from ai.google.dev on 28 December 2026
PRICES = {"gemini-3.5-flash-lite": (0.30, 2.50)}


def cost(usage: dict, model: str) -> float:
    price_in, price_out = PRICES.get(model, (0, 0))
    return (usage.get("input_tokens", 0) * price_in + usage.get("output_tokens", 0) * price_out) / 1e6


def outcome(result: dict) -> str:
    if result["needs_detail"]:
        return "asked_back"
    if result["warning"] == NO_MODEL:
        return "passages_only"
    if result["warning"] == CONFLICT:
        return "conflict"
    if result["warning"]:
        return "partly_confirmed" if result["claims"] else "not_confirmed"
    return "confirmed" if result["claims"] else "not_in_plan"


def record(result: dict, private: frozenset = frozenset()) -> None:
    entry = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": config.LLM_MODEL,
        "outcome": outcome(result),
        "seconds": result["seconds"],
        **result["usage"],
        "usd": round(cost(result["usage"], config.LLM_MODEL), 6),
        "pages": sorted({f"{s['source']}#{s['page']}" for s in result["sources"] if s["source"] not in private}),
        "sentences_removed": len(result["removed"]),
    }
    path = Path(config.LOG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def summary() -> dict:
    path = Path(config.LOG_PATH)
    if not path.exists():
        return {"answers": 0}
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    seconds = sorted(entry["seconds"] for entry in entries)
    outcomes = [entry["outcome"] for entry in entries]
    return {
        "answers": len(entries),
        "outcomes": {name: outcomes.count(name) for name in sorted(set(outcomes))},
        "median_seconds": median(seconds),
        "slowest_5_percent_seconds": seconds[int(len(seconds) * 0.95)],
        "usd": round(sum(entry["usd"] for entry in entries), 4),
        "sentences_removed": sum(entry.get("sentences_removed", 0) for entry in entries),
    }
