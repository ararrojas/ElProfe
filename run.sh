#!/usr/bin/env bash
# One-command start: ./run.sh
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Created .env from .env.example. Add your LLM API key to it, then run ./run.sh again."
  exit 1
fi
if ! grep -Eq '^(GOOGLE|ANTHROPIC|OPENAI)_API_KEY=.+' .env; then
  echo "No LLM API key found in .env (GOOGLE_API_KEY, ANTHROPIC_API_KEY or OPENAI_API_KEY)."
  exit 1
fi

docker compose up --build "$@"
