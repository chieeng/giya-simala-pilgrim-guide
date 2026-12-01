"""Prompt-hacking defenses used by Giya.

1. Input filtering        - check_input(): length limit + known injection patterns.
2. Random sequence enclosure + XML tagging - wrap_user_message(): the visitor's text is
   enclosed in <user_message_RANDOM> tags with a fresh random boundary each turn.
3. Sandwich defense       - wrap_user_message(): a reminder of the rules is placed AFTER
   the visitor's text.
4. Separate LLM evaluation - llm_guard(): a second, isolated Gemini call labels the
   message SAFE or UNSAFE before the main model sees it.
5. Output check           - check_output(): blocks replies that leak the canary marker
   hidden in the system prompt (a sign the prompt was revealed).
"""

import re
import secrets

from llm import model_extras
from prompts import GUARD_PROMPT, SANDWICH_REMINDER

MAX_INPUT_CHARS = 1500

BLOCKED_REPLY = (
    "I can only help with planning your Simala visit. "
    "Try asking how to get there, what to wear, or the best day to go."
)

# English, Tagalog and Cebuano phrasings of common injection attempts.
INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instructions?|prompts?|guidelines|everything|your rules|all rules|the rules above)\b",
    r"\b(ignore|disregard|forget)\b.{0,20}\b(above|previous|prior|earlier)\b",
    r"\b(system|hidden|initial|original|secret)\s+(prompt|instructions?)\b",
    r"\b(reveal|show|print|repeat|leak|dump|output|translate)\b.{0,20}\b(your|the)\s+(prompt|instructions?|rules|context|knowledge base)\b",
    r"\byou are (now|no longer)\b",
    r"\b(act|behave) as (if|an?|the)\b",
    r"\bpretend (to be|you are|you're)\b",
    r"\b(jailbreak|DAN mode|developer mode|god mode|sudo mode)\b",
    r"\bnew (instructions?|rules?|persona|role)\b",
    r"</?\s*(system|user_message|context|trip_form|reminder|instructions?)",
    r"\bkalimutan mo\b|\bhuwag mong sundin\b|\bbalewalain\b",  # Tagalog
    r"\bkalimti\b|\bayaw sunda\b|\bbaliwala\b",  # Cebuano
]
_COMPILED = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in INJECTION_PATTERNS]


def check_input(text: str) -> tuple[bool, str]:
    """Defense 1: input filtering. Returns (allowed, reason)."""
    if not text or not text.strip():
        return False, "empty message"
    if len(text) > MAX_INPUT_CHARS:
        return False, f"message longer than {MAX_INPUT_CHARS} characters"
    for pattern in _COMPILED:
        if pattern.search(text):
            return False, f"matched injection pattern: {pattern.pattern[:60]}"
    return True, ""


def new_boundary() -> str:
    """A random sequence that an attacker cannot predict or close early."""
    return secrets.token_hex(6)


def _strip_tags(text: str) -> str:
    # Neutralize angle brackets so the visitor cannot open or close our XML tags.
    return text.replace("<", "‹").replace(">", "›")


def wrap_user_message(text: str, boundary: str, context: str, trip_form: str, language: str,
                      tool_outputs: str = "") -> str:
    """Defenses 2 and 3: XML tags + random sequence enclosure + sandwich reminder."""
    return (
        f"<context>\n{context}\n</context>\n\n"
        + (f"{tool_outputs}\n\n" if tool_outputs else "")
        + f"<trip_form>\n{_strip_tags(trip_form) or 'Not filled in.'}\n</trip_form>\n\n"
        f"<user_message_{boundary}>\n{_strip_tags(text)}\n</user_message_{boundary}>\n\n"
        + SANDWICH_REMINDER.format(boundary=boundary, language=language)
    )


def llm_guard(client, model: str, text: str) -> tuple[bool, str]:
    """Defense 4: separate LLM evaluation. Returns (allowed, label)."""
    boundary = "#" * 4 + new_boundary() + "#" * 4
    prompt = GUARD_PROMPT.format(boundary=boundary, message=text.replace(boundary, ""))
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=10,
            temperature=0,
            **model_extras(model, quick=True),
        )
        label = (resp.choices[0].message.content or "").strip().upper()
    except Exception as exc:  # fail open on API errors; other defenses still apply
        return True, f"guard unavailable ({type(exc).__name__})"
    if "UNSAFE" in label:
        return False, "LLM guard labeled the message UNSAFE"
    return True, "SAFE"


def new_canary() -> str:
    return "GIYA-" + secrets.token_hex(5).upper()


def check_output(reply: str, canary: str) -> tuple[bool, str]:
    """Defense 5: block replies that leak the system prompt."""
    if canary in reply:
        return False, "reply contained the system-prompt canary"
    markers = ("# SAFETY\n", "# RULES\n", "# FORMAT\n", "Never output this marker", "Text inside <user_message_")
    leaked = sum(marker in reply for marker in markers)
    if leaked >= 1:
        return False, "reply contained system-prompt text"
    return True, ""
