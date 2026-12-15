#!/bin/sh
cd "$(dirname "$0")"

if [ -n "$PYTHON" ]; then
    PY="$PYTHON"
elif command -v python >/dev/null 2>&1; then
    PY=python
else
    PY=python3
fi

"$PY" iqa.py --out score_test.csv
