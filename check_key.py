"""Check that an API key in .streamlit/secrets.toml works. Never prints the key.

Run from the giya folder:
  .venv\\Scripts\\python check_key.py          tests the key the app uses (LLM_API_KEY on LLM_BASE_URL)
  .venv\\Scripts\\python check_key.py gemini   tests the backup GEMINI_API_KEY on Google's Gemini server
"""

import sys
import tomllib
from pathlib import Path

from openai import OpenAI

GEMINI_URL, GEMINI_MODEL = "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.5-flash"

secrets = tomllib.loads((Path(__file__).parent / ".streamlit" / "secrets.toml").read_text(encoding="utf-8"))
if len(sys.argv) > 1 and sys.argv[1].lower() == "gemini":
    name, url, model, extra = "GEMINI_API_KEY", GEMINI_URL, GEMINI_MODEL, {"reasoning_effort": "minimal"}
else:
    name, url, model, extra = "LLM_API_KEY", secrets.get("LLM_BASE_URL"), secrets.get("LLM_MODEL"), {}
key = secrets.get(name, "")
print(f"Server: {url}  Model: {model}  Key found: {bool(key)}")
if not key:
    sys.exit(f'No key yet. Add a line  {name} = "your key"  to .streamlit/secrets.toml and save.')

client = OpenAI(api_key=key, base_url=url, max_retries=0)
try:
    reply = client.chat.completions.create(model=model, max_completion_tokens=50, **extra,
                                           messages=[{"role": "user", "content": "Say OK"}])
    print("WORKS. The model replied:", reply.choices[0].message.content)
except Exception as exc:
    print("FAILED:", str(exc)[:200])
