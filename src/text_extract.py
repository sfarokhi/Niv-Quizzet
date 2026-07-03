#!/usr/bin/env python3
from __future__ import annotations

import json
import re
from typing import Any

MTG_KEYWORDS = frozenset(
    {
        "ability",
        "combat",
        "cost",
        "counter",
        "damage",
        "deck",
        "destroy",
        "draw",
        "enters",
        "exile",
        "graveyard",
        "instant",
        "land",
        "lands",
        "life",
        "mana",
        "mana curve",
        "permanent",
        "priority",
        "redirect",
        "rules",
        "sorcery",
        "stack",
        "target",
        "trigger",
        "turn",
    }
)

CARD_NAME_PATTERNS = (
    re.compile(
        r'\bcalled\s+["\']?([A-Z][A-Za-z0-9\'\-]+(?:\s+[A-Z]?[A-Za-z0-9\'\-]+){0,5})["\']?',
        re.IGNORECASE,
    ),
    re.compile(
        r'\bcard\s+["\']?([A-Z][A-Za-z0-9\'\-]+(?:\s+[A-Z]?[A-Za-z0-9\'\-]+){0,5})["\']?',
        re.IGNORECASE,
    ),
    re.compile(
        r'\babout\s+(?:this\s+card\s+)?["\']?([A-Z][A-Za-z0-9\'\-]+(?:\s+[A-Z]?[A-Za-z0-9\'\-]+){0,5})["\']?',
        re.IGNORECASE,
    ),
    re.compile(
        r'\bnamed\s+["\']?([A-Z][A-Za-z0-9\'\-]+(?:\s+[A-Z]?[A-Za-z0-9\'\-]+){0,5})["\']?',
        re.IGNORECASE,
    ),
)

NOISE_PHRASES = (
    "we need",
    "the user",
    "return only",
    "line 1",
    "line 2",
    "json",
    "example",
    "must ",
    "question:",
)


def _clean_term(term: str) -> str:
    return term.strip().strip("\"'`.,;:")


CARD_NAME_STOPWORDS = frozenset(
    {
        "called",
        "card",
        "curious",
        "garbage",
        "named",
        "question",
        "this",
        "total",
    }
)


def _is_probable_card_name(name: str) -> bool:
    name = _clean_term(name)
    if not name or len(name) < 3:
        return False
    lower = name.lower()
    if lower in {"this card", "the card", "magic", "gathering"}:
        return False
    words = [word for word in re.split(r"\s+", name) if word]
    if any(word.lower() in CARD_NAME_STOPWORDS for word in words):
        return False
    return any(word[0].isupper() for word in words)


def split_pipe_row(row: str) -> list[str]:
    row = row.strip()
    if not row or row.lower() in {"-", "none", "(none)", "n/a", "null"}:
        return []
    parts = re.split(r"[|/,]+", row)
    return [_clean_term(part) for part in parts if _clean_term(part)]


def looks_like_intent_row(line: str) -> bool:
    if not line or line.startswith("{") or line.startswith("["):
        return False
    if len(line) > 160:
        return False
    lower = line.lower()
    if any(phrase in lower for phrase in NOISE_PHRASES):
        return False
    if lower.startswith(("we ", "the user", "i need", "let's", "example", "reply with")):
        return False
    if re.match(r"^(cards?|keywords?|mechanics?|line\s*[12])\s*[:=]", lower):
        return True
    if line == "-" or "|" in line:
        return True
    words = line.split()
    if words and len(words) <= 6 and not line.endswith("."):
        return all(word[:1].isupper() for word in words if word)
    return False


def extract_card_names_from_text(text: str) -> list[str]:
    found: list[str] = []
    for pattern in CARD_NAME_PATTERNS:
        for match in pattern.finditer(text):
            name = _clean_term(match.group(1))
            if not _is_probable_card_name(name):
                continue
            if name not in found:
                found.append(name)

    for match in re.finditer(r'"([^"]{3,60})"', text):
        value = _clean_term(match.group(1))
        if _is_probable_card_name(value) and value not in found:
            found.append(value)
    return found


def extract_keywords_from_text(text: str) -> list[str]:
    lower = text.lower()
    found = [keyword for keyword in MTG_KEYWORDS if keyword in lower]
    if found:
        return found

    words = re.findall(r"[a-z]{4,}", lower)
    stop = {
        "about",
        "called",
        "card",
        "could",
        "curious",
        "does",
        "know",
        "more",
        "much",
        "question",
        "rules",
        "tell",
        "think",
        "want",
        "what",
        "your",
    }
    return [word for word in words if word not in stop][:6]


def extract_labeled_pipe_rows(text: str) -> tuple[list[str], list[str]] | None:
    cards_match = re.search(
        r"(?:cards?|card names?|line\s*1)\s*[:=\-]\s*(.+)",
        text,
        flags=re.IGNORECASE,
    )
    keywords_match = re.search(
        r"(?:keywords?|mechanics?|line\s*2)\s*[:=\-]\s*(.+)",
        text,
        flags=re.IGNORECASE,
    )
    if not cards_match and not keywords_match:
        return None
    cards = split_pipe_row(cards_match.group(1)) if cards_match else []
    keywords = split_pipe_row(keywords_match.group(1)) if keywords_match else []
    return cards, keywords


def extract_pipe_rows_from_lines(text: str) -> tuple[list[str], list[str]] | None:
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    pipe_lines = [line for line in lines if looks_like_intent_row(line)]
    if len(pipe_lines) >= 2:
        return split_pipe_row(pipe_lines[-2]), split_pipe_row(pipe_lines[-1])
    if len(pipe_lines) == 1:
        return split_pipe_row(pipe_lines[0]), []
    return None


def extract_intent_from_json_blob(text: str) -> tuple[list[str], list[str]] | None:
    first = text.find("{")
    last = text.rfind("}")
    if first < 0 or last <= first:
        return None
    try:
        data = json.loads(text[first : last + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    cards = [str(item).strip() for item in data.get("cards_mentioned", []) if str(item).strip()]
    keywords = [str(item).strip() for item in data.get("mechanics_involved", []) if str(item).strip()]
    core = str(data.get("core_interaction", "")).strip()
    if core and core not in keywords:
        keywords.append(core)
    return cards, keywords


def merge_intent_parts(
  card_names: list[str],
  keywords: list[str],
  question: str,
) -> tuple[list[str], list[str]]:
    cards = list(card_names)
    for name in extract_card_names_from_text(question):
        if name not in cards:
            cards.append(name)

    keys = list(keywords)
    if not keys:
        keys = extract_keywords_from_text(question)
    if not cards and not keys and question.strip():
        keys = [question.strip()]
    return cards, keys


def parse_intent_response(text: str, question: str) -> tuple[list[str], list[str]]:
    labeled = extract_labeled_pipe_rows(text)
    if labeled is not None:
        return merge_intent_parts(*labeled, question)

    from_lines = extract_pipe_rows_from_lines(text)
    if from_lines is not None:
        return merge_intent_parts(*from_lines, question)

    from_json = extract_intent_from_json_blob(text)
    if from_json is not None:
        return merge_intent_parts(*from_json, question)

    # Last resort: pull any short non-noise lines from the tail of the response.
    tail_lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    short_tail = [line for line in tail_lines[-4:] if looks_like_intent_row(line)]
    if len(short_tail) >= 2:
        return merge_intent_parts(
            split_pipe_row(short_tail[-2]),
            split_pipe_row(short_tail[-1]),
            question,
        )

    return merge_intent_parts([], [], question)


def parse_react_action_relaxed(raw: str) -> dict[str, Any] | None:
    stripped = raw.strip()
    if not stripped:
        return None

    action_match = re.search(r'"action"\s*:\s*"(SEARCH|FINAL)"', stripped, re.IGNORECASE)
    if not action_match:
        action_match = re.search(r"\baction\s*[:=]\s*(SEARCH|FINAL)\b", stripped, re.IGNORECASE)
    if not action_match:
        if stripped.startswith("{") or stripped.startswith("["):
            return None
        if len(stripped) > 40 and "search" not in stripped.lower()[:40]:
            return {"action": "FINAL", "answer": stripped}
        return None

    action = action_match.group(1).upper()
    result: dict[str, Any] = {"action": action}

    thought_match = re.search(r'"thought"\s*:\s*"(.*?)(?:"|$)', stripped, re.DOTALL)
    if not thought_match:
        thought_match = re.search(r"thought\s*[:=]\s*(.+?)(?:\n|$)", stripped, re.IGNORECASE)
    if thought_match:
        result["thought"] = thought_match.group(1).strip().strip('"')

    if action == "FINAL":
        answer_match = re.search(r'"answer"\s*:\s*"(.*)', stripped, re.DOTALL)
        if not answer_match:
            answer_match = re.search(r"answer\s*[:=]\s*(.+)", stripped, re.IGNORECASE | re.DOTALL)
        if answer_match:
            answer = answer_match.group(1).strip().strip('"').rstrip("}")
            result["answer"] = answer
    else:
        candidates: list[str] = []
        array_match = re.search(r'"candidates"\s*:\s*\[(.*?)\]', stripped, re.DOTALL)
        if array_match:
            for match in re.finditer(r'"([^"]{2,})"', array_match.group(1)):
                value = match.group(1)
                if value not in candidates:
                    candidates.append(value)
        if not candidates:
            pipe_match = re.search(r"candidates?\s*[:=]\s*(.+)", stripped, re.IGNORECASE)
            if pipe_match:
                candidates = split_pipe_row(pipe_match.group(1))
        if not candidates:
            for match in re.finditer(r'"([^"]{2,})"', stripped):
                value = match.group(1)
                if value.upper() in {"SEARCH", "FINAL", "thought", "action", "candidates"}:
                    continue
                if value not in candidates:
                    candidates.append(value)
        if candidates:
            result["candidates"] = candidates[:8]
    return result
