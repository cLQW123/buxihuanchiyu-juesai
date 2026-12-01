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

restore_bundled_submodules() (
    local checkout=$1
    shift
    local scratch module commit source
    scratch=$(mktemp -d)
    trap 'rm -rf -- "$scratch"' EXIT
    git -C "$checkout" submodule init -- "$@"
    for module in "$@"; do
        commit=$(git -C "$checkout" rev-parse "HEAD:$module")
        source="$scratch/$module"
        git init --quiet --bare --initial-branch=main "$source"
        printf '%s\n' "$commit" > "$source/shallow"
        git -C "$source" index-pack --stdin < "$sgcup_root/dependencies/source-objects/$commit.pack"
        git -C "$source" update-ref refs/heads/main "$commit"
        git -C "$source" fsck --connectivity-only
        git -C "$checkout" -c protocol.file.allow=always -c "submodule.$module.url=$source" \
            submodule update --init -- "$module"
    done
    git -C "$checkout" submodule sync -- "$@"
)

sgcup_source=${1:-}
if [[ -n $sgcup_source && $sgcup_source != --from-published-refs ]] || (( $# > 1 )); then
    printf 'Usage: %s [--from-published-refs]\n' "$0" >&2
    exit 2
fi
update_submodules "$sgcup_root" \
    Projects/InfiniCore Projects/InfiniLM Projects/ninetoothed Projects/ntops
if [[ $sgcup_source = --from-published-refs ]]; then
    restore_bundled_submodules "$sgcup_root/Projects/InfiniCore" third_party/spdlog
    restore_bundled_submodules "$sgcup_root/Projects/InfiniLM" third_party/spdlog third_party/json
else
    update_submodules "$sgcup_root/Projects/InfiniCore" third_party/spdlog
    update_submodules "$sgcup_root/Projects/InfiniLM" third_party/spdlog third_party/json
fi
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
