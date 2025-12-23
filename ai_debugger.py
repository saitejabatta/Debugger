# ai_debugger.py
from __future__ import annotations

import ast
import difflib
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any

from llm_client import generate_python_fix_local


@dataclass
class CheckResult:
    ok: bool
    error_type: Optional[str] = None
    message: Optional[str] = None
    line: Optional[int] = None
    column: Optional[int] = None


@dataclass
class FixSuggestion:
    fixed_code: Optional[str]
    explanation: str
    confidence: float
    notes: List[str]
    validated: bool


def check_python_syntax(code: str) -> CheckResult:
    try:
        ast.parse(code)
        return CheckResult(ok=True)
    except SyntaxError as e:
        return CheckResult(
            ok=False,
            error_type="SyntaxError",
            message=e.msg,
            line=e.lineno,
            column=e.offset,
        )


def unified_diff(old: str, new: str) -> str:
    old_lines = old.splitlines(keepends=True)
    new_lines = new.splitlines(keepends=True)
    diff = difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile="before.py",
        tofile="after.py",
        lineterm="",
    )
    return "\n".join(diff)


def patch_loop_step_by_step(
    code: str,
    *,
    max_rounds: int = 5,
    model: str = "llama3.2:3b",
) -> Tuple[CheckResult, Optional[FixSuggestion], List[Dict[str, Any]]]:
    """
    Step-by-step patch loop:
    - Fix ONLY the current error each round (via prompt instruction)
    - Show diff each round
    - Validate with ast.parse() after each patch

    Returns:
      final_check, final_suggestion, history[]
    """
    initial = check_python_syntax(code)
    if initial.ok:
        return initial, None, []

    current_code = code
    current_check = initial
    history: List[Dict[str, Any]] = []

    for round_idx in range(1, max_rounds + 1):
        err_str = f"{current_check.error_type}: {current_check.message} (line={current_check.line}, col={current_check.column})"

        try:
            data = generate_python_fix_local(code=current_code, error=err_str, model=model)
        except Exception as e:
            # Graceful failure
            history.append(
                {
                    "round": round_idx,
                    "error_in": err_str,
                    "explanation": "Local LLM call failed (Ollama).",
                    "confidence": 0.0,
                    "notes": [
                        f"Reason: {type(e).__name__}: {e}",
                        "Make sure `ollama serve` is running and the model is pulled.",
                        f"Try: `ollama pull {model}`",
                    ],
                    "diff": "",
                    "parsed_ok": False,
                    "error_out": err_str,
                }
            )
            return current_check, FixSuggestion(
                fixed_code=None,
                explanation="Local LLM call failed (Ollama).",
                confidence=0.0,
                notes=history[-1]["notes"],
                validated=False,
            ), history

        fixed_code = str(data.get("fixed_code", ""))
        explanation = str(data.get("explanation", ""))
        confidence = float(data.get("confidence", 0.5))
        notes = data.get("notes", []) or []
        notes = [str(n) for n in notes]

        diff_text = unified_diff(current_code, fixed_code)

        recheck = check_python_syntax(fixed_code)

        history.append(
            {
                "round": round_idx,
                "error_in": err_str,
                "explanation": explanation,
                "confidence": confidence,
                "notes": notes,
                "diff": diff_text,
                "parsed_ok": recheck.ok,
                "error_out": None
                if recheck.ok
                else f"{recheck.error_type}: {recheck.message} (line={recheck.line}, col={recheck.column})",
            }
        )

        if recheck.ok:
            return recheck, FixSuggestion(
                fixed_code=fixed_code,
                explanation=explanation,
                confidence=min(0.98, confidence + 0.1),
                notes=notes,
                validated=True,
            ), history

        # Continue to next round with updated code + next parser error
        current_code = fixed_code
        current_check = recheck

    # Max rounds reached
    last_err = f"{current_check.error_type}: {current_check.message} (line={current_check.line}, col={current_check.column})"
    return current_check, FixSuggestion(
        fixed_code=None,
        explanation="Reached max rounds; code still fails parsing.",
        confidence=0.3,
        notes=[last_err],
        validated=False,
    ), history


def main():
    print("Python AI Debugger (Ollama + Step-by-step AST Validation)")
    print("Paste your Python code below. End input with a single line containing: <<<END>>>\n")

    lines: List[str] = []
    while True:
        line = input()
        if line.strip() == "<<<END>>>":
            break
        lines.append(line)

    code = "\n".join(lines)

    final_check, suggestion, history = patch_loop_step_by_step(
        code,
        max_rounds=5,
        model="llama3.2:3b",
    )

    print("\n--- Step-by-step fixes ---")
    if not history:
        print("(No fixes needed.)")
    else:
        for h in history:
            print(f"\nRound {h['round']}")
            print("Error in:", h["error_in"])
            print("Explanation:", h["explanation"])
            print("Confidence:", f"{h['confidence']:.2f}")

            if h["notes"]:
                print("Notes:")
                for n in h["notes"][:10]:
                    print(" -", n)

            print("\nDiff:")
            print(h["diff"] if h["diff"] else "(no changes)")

            print("\nParsed OK:", h["parsed_ok"])
            if h["error_out"]:
                print("Next error:", h["error_out"])

    print("\n--- Final Result ---")
    if final_check.ok:
        print("✅ Code parses successfully (ast.parse).")
    else:
        print("❌ Still failing to parse.")
        print(f"Error: {final_check.error_type}: {final_check.message} (line={final_check.line}, col={final_check.column})")

    if suggestion and suggestion.fixed_code:
        print("\n--- Final Fixed Code (validated) ---\n" if suggestion.validated else "\n--- Final Fixed Code (not validated) ---\n")
        print(suggestion.fixed_code)
    elif suggestion:
        print("\nNo final fixed code returned.")
        if suggestion.notes:
            print("Notes:")
            for n in suggestion.notes:
                print(" -", n)


if __name__ == "__main__":
    main()
