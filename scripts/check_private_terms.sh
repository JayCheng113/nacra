#!/bin/sh
# Rejects staged additions that match a private denylist kept OUTSIDE the repo.
# Usage (pre-commit hook): NACRA_PRIVATE_DENYLIST=/path/to/list scripts/check_private_terms.sh
list="${NACRA_PRIVATE_DENYLIST:-$HOME/.nacra-private-denylist.txt}"
[ -r "$list" ] || exit 0
hits=$(git diff --cached -U0 --no-color -- . ':(exclude).venv' | grep '^+' | grep -v '^+++' | grep -niF -f "$list" || true)
if [ -n "$hits" ]; then
  echo "pre-commit: staged changes contain terms from the private denylist; remove them before committing." >&2
  echo "$hits" | cut -c1-160 >&2
  exit 1
fi
