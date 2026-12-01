"""LLM access through the course's OpenAI-compatible API (Aiki Labs), with a tool-calling loop."""

import json
import re

from openai import OpenAI

from tools import check_crowd_level, estimate_trip_cost, get_weather_forecast

DEFAULT_BASE_URL = "https://aiki-labs.up.railway.app/api/v1"
DEFAULT_MODEL = "gpt-6-luna"
MAX_OUTPUT_TOKENS = 800  # course limit, includes reasoning tokens


def model_extras(model: str, quick: bool = False) -> dict:
    """Gemini models think before answering, and thinking counts toward the token limit.
    Keep it minimal so answers aren't cut off (and the 10-token guard isn't empty); the system prompt
    already asks the model to think through a checklist before answering."""
    if model.removeprefix("models/").startswith("gemini"):
        return {"reasoning_effort": "minimal"}  # "low" still spent ~430 of 800 tokens thinking
    return {}
MAX_TOOL_ROUNDS = 3

TOOL_FUNCTIONS = {
    "estimate_trip_cost": estimate_trip_cost,
    "check_crowd_level": check_crowd_level,
    "get_weather_forecast": get_weather_forecast,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "estimate_trip_cost",
            "description": "Estimate the round-trip transport cost of a Simala Shrine visit, per person and for the whole group.",
            "parameters": {
                "type": "object",
                "properties": {
                    "starting_point": {"type": "string", "description": "Where the group starts, e.g. Cebu City, Talamban, Mactan Airport, Moalboal, Oslob."},
                    "travel_mode": {"type": "string", "enum": ["commute", "grab", "private_van", "tour", "private_car"],
                                    "description": "commute = Ceres bus + habal-habal; grab = Grab or taxi; private_van = rented van; tour = joiner day tour; private_car = own car."},
                    "group_size": {"type": "integer", "minimum": 1, "description": "Number of people in the group."},
                },
                "required": ["starting_point", "travel_mode", "group_size"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_crowd_level",
            "description": "Estimate how crowded Simala Shrine will be on a date (Sundays, the 13th of the month, Sept 8, Holy Week, etc.).",
            "parameters": {
                "type": "object",
                "properties": {"visit_date": {"type": "string", "description": "Visit date in YYYY-MM-DD format."}},
                "required": ["visit_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather_forecast",
            "description": "Weather forecast for Simala Shrine (Sibonga, Cebu) for a date within the next 15 days.",
            "parameters": {
                "type": "object",
                "properties": {"visit_date": {"type": "string", "description": "Visit date in YYYY-MM-DD format."}},
                "required": ["visit_date"],
            },
        },
    },
]


def make_client(api_key: str, base_url: str = DEFAULT_BASE_URL) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=base_url, timeout=60, max_retries=1)


def run_tool(name: str, raw_args: str) -> dict:
    fn = TOOL_FUNCTIONS.get(name)
    if fn is None:
        return {"status": "error", "message": f"Unknown tool {name}"}
    try:
        args = json.loads(raw_args or "{}")
        return fn(**args)
    except Exception as exc:
        return {"status": "error", "message": f"Tool failed: {type(exc).__name__}: {exc}"}


def tool_instructions() -> str:
    """Tool descriptions for prompt-based (ReAct-style) tool calling.

    The course API does not forward native `tools` to the model, so the model asks for a tool
    by writing a <use_tool> tag. The app runs the Python function and sends the result back."""
    return (
        "# TOOLS\n"
        "If the message already has the <tool_output> you need, use it. Otherwise, for a cost, crowd or weather "
        "question, reply with ONLY use_tool tags, no other words (never write \"I'll check\"). "
        "Example for 4 people from Cebu City on 2026-12-13:\n"
        '<use_tool>{"name": "estimate_trip_cost", "arguments": {"starting_point": "Cebu City", '
        '"travel_mode": "commute", "group_size": 4}}</use_tool>\n'
        '<use_tool>{"name": "check_crowd_level", "arguments": {"visit_date": "2026-12-13"}}</use_tool>\n'
        "You'll get <tool_output> back; then write the answer. Never invent results.\n"
        "- estimate_trip_cost(starting_point, travel_mode: commute|grab|private_van|tour|private_car, group_size)\n"
        "- check_crowd_level(visit_date: YYYY-MM-DD)\n"
        "- get_weather_forecast(visit_date: YYYY-MM-DD, within 15 days)"
    )


TOOL_CALL_RE = re.compile(r"<use_tool>\s*(\{.*?\})\s*</use_tool>", re.DOTALL)
ANNOUNCE_RE = re.compile(r"\b(I[’']ll|I will|let me|I[’']m going to|I am going to)\s+(check|look|calculate|estimate|get)\b"
                         r"|\b(susihon|tan-awon|titingnan|aalamin)\b", re.IGNORECASE)


def chat_with_tools(client: OpenAI, model: str, messages: list[dict], temperature: float | None,
                    max_tokens: int = MAX_OUTPUT_TOKENS) -> tuple[str, list[str], dict]:
    """Send messages, run any tool calls the model asks for, and return
    (reply_text, tool_call_descriptions, token_usage)."""
    messages = list(messages)
    calls: list[str] = []
    usage = {"prompt": 0, "completion": 0}
    nudged = plain_retry = False
    for round_no in range(MAX_TOOL_ROUNDS + 2):
        kwargs = {"model": model, "messages": messages, "max_completion_tokens": max_tokens, **model_extras(model)}
        if temperature is not None:
            kwargs["temperature"] = temperature
        resp = client.chat.completions.create(**kwargs)
        if resp.usage:
            usage["prompt"] += resp.usage.prompt_tokens or 0
            usage["completion"] += resp.usage.completion_tokens or 0
        content = (resp.choices[0].message.content or "").strip()
        requests_ = TOOL_CALL_RE.findall(content)
        if not content and not plain_retry:
            # The model sometimes answers in its own hidden tool format, which the course API drops
            # (empty text). Retry once with the TOOLS section removed so it must answer in plain text.
            plain_retry = True
            messages = [{**m, "content": m["content"].split("# TOOLS")[0]} if m["role"] == "system" else m
                        for m in messages]
            messages.append({"role": "user", "content": "Answer the visitor now in plain text, using the "
                             "<context> and any <tool_output> above."})
            continue
        if not requests_ and not nudged and not calls and round_no < MAX_TOOL_ROUNDS:
            # The model announced a tool ("I'll check...") without calling it: nudge once.
            if ANNOUNCE_RE.search(content):
                nudged = True
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": "Output the <use_tool> tags now, nothing else."})
                continue
        if not requests_ or round_no >= MAX_TOOL_ROUNDS:
            return TOOL_CALL_RE.sub("", content).strip(), calls, usage
        results = []
        for raw in requests_[:4]:
            try:
                req = json.loads(raw)
                name, args = req.get("name", ""), req.get("arguments", {})
            except json.JSONDecodeError:
                name, args = "invalid", {}
            result = run_tool(name, json.dumps(args))
            calls.append(f"{name}({json.dumps(args)})")
            results.append(f'<tool_output name="{name}">{json.dumps(result)}</tool_output>')
        messages.append({"role": "assistant", "content": content})
        messages.append({"role": "user", "content": "\n".join(results) +
                         "\nNow answer the visitor with these results (FORMAT rules, no more tool calls)."})
    return "", calls, usage
