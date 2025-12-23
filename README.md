# Python AI Debugger (Ollama + AST Validation)

A step-by-step Python syntax fixer that:
- detects parse errors using `ast.parse()`
- calls a local LLM via Ollama to fix **one error per round**
- validates each fix and shows diffs

## Requirements
- Python 3.10+
- Ollama

## Setup
```bash
brew install ollama
ollama serve
ollama pull llama3.2:3b
python ai_debugger.py
