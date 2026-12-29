"""Limit how many requests each address can make, to protect the budget of the language model."""
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from fastapi import HTTPException, Request

from app import config

WINDOW_SECONDS = 60
recent = defaultdict(deque)
today = {"date": None, "questions": 0}


def limit_requests(request: Request) -> None:
    """Kept in memory, so it counts per process. More than one server needs a shared store."""
    now = time.monotonic()
    calls = recent[request.client.host if request.client else "unknown"]
    while calls and now - calls[0] > WINDOW_SECONDS:
        calls.popleft()
    if len(calls) >= config.REQUESTS_PER_MINUTE:
        raise HTTPException(429, "Too many questions in a minute. Please wait a little.")
    calls.append(now)


def count_question() -> bool:
    """False when everybody together used the questions of the day, so a public demo cannot overspend."""
    date = datetime.now(timezone.utc).date()
    if today["date"] != date:
        today.update(date=date, questions=0)
    if config.QUESTIONS_PER_DAY and today["questions"] >= config.QUESTIONS_PER_DAY:
        return False
    today["questions"] += 1
    return True


def not_in_demo() -> None:
    if config.DEMO:
        raise HTTPException(403, "This is turned off in the demo")
