#!/usr/bin/env bash
# Start the server first:  pip install "ragtriage[server]" && ragtriage serve
set -euo pipefail
URL=${URL:-http://127.0.0.1:8000}

curl -sS "$URL/v1/triage/markdown" -H 'content-type: application/json' -d '{
  "cases": [
    {"id": "q1", "question": "What does error ACM-4291 mean?",
     "answer": "Your API token has expired.",
     "expected_answer": "The workspace has reached its storage quota.",
     "retrieved": ["ACM-1007: the API token has expired or was revoked."]}
  ],
  "corpus": [
    {"id": "errors-1", "text": "ACM-1007: the API token has expired or was revoked."},
    {"id": "errors-2", "text": "ACM-4291: the workspace has reached its storage quota."}
  ]
}'
