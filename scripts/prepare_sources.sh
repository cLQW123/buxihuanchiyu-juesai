#!/usr/bin/env bash
# Run in the network-enabled preparation environment, then transfer the checkout.
set -euo pipefail
sgcup_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
sgcup_python=${PYTHON:-python}

update_submodules() {
    local checkout=$1
    shift
    git -C "$checkout" submodule init -- "$@"
    local -a options=()
    if [[ ${sgcup_source:-} = --from-published-refs ]]; then
        options=(-c protocol.file.allow=always)
        local module
        for module in "$@"; do
            options+=(-c "submodule.$module.url=$sgcup_root")
        done
    fi
    git -C "$checkout" "${options[@]}" submodule update --init -- "$@"
    git -C "$checkout" submodule sync -- "$@"
}

sgcup_source=${1:-}
if [[ -n $sgcup_source && $sgcup_source != --from-published-refs ]] || (( $# > 1 )); then
    printf 'Usage: %s [--from-published-refs]\n' "$0" >&2
    exit 2
fi
update_submodules "$sgcup_root" \
    Projects/InfiniCore Projects/InfiniLM Projects/ninetoothed Projects/ntops
git -C "$sgcup_root/Projects/InfiniCore" submodule update --init --depth 1 -- third_party/spdlog
git -C "$sgcup_root/Projects/InfiniLM" submodule update --init --depth 1 --jobs 2 -- \
    third_party/spdlog third_party/json
"$sgcup_python" - "$sgcup_root" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
lock = json.loads((root / 'source-lock.json').read_text())
for name, record in lock['projects'].items():
    actual = subprocess.check_output(
        ['git', '-C', str(root / 'Projects' / name), 'rev-parse', 'HEAD'], text=True).strip()
    assert actual == record['commit'], (name, actual, record['commit'])
print('PINNED_SOURCE_CHECKOUT_READY')
PY
"$sgcup_python" "$sgcup_root/scripts/write_checkout_provenance.py"
"$sgcup_python" "$sgcup_root/scripts/check_inputs.py"
