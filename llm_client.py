# llm_client.py
import json
import re
import urllib.request
from typing import Any, Dict


def _extract_json_object(text: str) -> Dict[str, Any]:
    """
    Robust JSON extractor:
    - If text is pure JSON -> loads it.
    - Else, find the first {...} block and parse it.
    Raises ValueError if no JSON object can be parsed.
    """
    text = text.strip()

    # 1) Try direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # 2) Find first JSON object block
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in model output.")

    candidate = match.group(0).strip()
    obj = json.loads(candidate)
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON but it is not an object.")
    return obj


def generate_python_fix_local(
    *,
    code: str,
    error: str,
    model: str = "llama3.2:3b",
    host: str = "http://localhost:11434",
) -> Dict[str, Any]:
    """
    Calls Ollama locally and returns a dict with:
      - explanation: str
      - fixed_code: str
      - confidence: float (0..1)
      - notes: list[str]
    """
    prompt = f"""
You are an expert Python tutor and debugger.

CURRENT PARSER ERROR:
{error}

TASK:
- Fix ONLY the issue needed to address the CURRENT PARSER ERROR.
- Do NOT delete code.
- Do NOT refactor.
- Keep changes minimal.
- Return the FULL updated code (not partial snippets).

Return ONLY valid JSON with keys:
- explanation (string)
- fixed_code (string)
- confidence (number 0..1)
- notes (array of strings)

CODE:
{code}
""".strip()

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",  # encourages JSON-only output for many models
    }

    req = urllib.request.Request(
        f"{host}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    text = (raw.get("response") or "").strip()
    if not text:
        raise RuntimeError("Empty response from Ollama.")

    data = _extract_json_object(text)

    # Normalize required keys
    data.setdefault("explanation", "")
    data.setdefault("fixed_code", "")
    data.setdefault("confidence", 0.5)
    data.setdefault("notes", [])

    # Type guards
    if not isinstance(data["notes"], list):
        data["notes"] = [str(data["notes"])]

    try:
        data["confidence"] = float(data["confidence"])
    except Exception:
        data["confidence"] = 0.5

    # clamp confidence
    data["confidence"] = max(0.0, min(1.0, data["confidence"]))

    return data
