#!/usr/bin/env bash
# Run from the checkout: does the sluice installed in the environment $1 work away from it?
set -euo pipefail
bin=$1/bin
# -P keeps the checkout's own package out: both answers come from the installed one, which
# reads the checkout's configs when run here and those it was shipped with elsewhere.
council='
from sluice.agents.config import current_council, load_council
c = load_council(current_council())
print(c.version, c.digest)'
expected=$("$bin/python" -P -c "$council")

away=$(mktemp -d "${TMPDIR:-/tmp}/sluice.XXXXXX")
export SLUICE_HOME=$away/home
mkdir "$away/cwd"
cd "$away/cwd"
"$bin/sluice" --version
found=$("$bin/python" -P -c "$council")
echo "council in the checkout: $expected; installed: $found"
test "$found" = "$expected"
"$bin/python" -P -c 'from sluice import paths; assert paths.CONFIGS == paths.PACKAGED_CONFIGS'

# without keys: refused, with the command that fixes it, and nothing left behind
status=0
said=$(env -u DEEPSEEK_API_KEY -u OPENROUTER_API_KEY -u ANTHROPIC_API_KEY \
  "$bin/sluice" council run 2>&1) || status=$?
test "$status" -eq 2
grep -q "sluice init" <<<"$said"
test -z "$(ls -A .)"
echo "ok"
