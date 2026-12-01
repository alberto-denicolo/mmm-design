#!/usr/bin/env bash
# Commit results/ and figures/ and push them to the current branch.
#
# Several experiment runs may finish at about the same time. Each writes its
# own files, so their commits do not conflict: when a push is rejected because
# the branch has moved, the commit is replayed on top and the push retried.
set -euo pipefail

message="$1"
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
for dir in results figures; do
  if [ -d "$dir" ]; then git add "$dir"; fi
done
if git diff --cached --quiet; then
  echo "Nothing changed."
  exit 0
fi
git commit -m "$message"
for attempt in 1 2 3 4 5 6; do
  if git pull --rebase && git push; then
    exit 0
  fi
  git rebase --abort 2>/dev/null || true
  echo "Push failed (attempt $attempt), retrying." >&2
  sleep $((attempt * 15))
done
echo "Could not push the results; they are in the run's artifacts." >&2
exit 1
