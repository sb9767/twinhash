#!/usr/bin/env bash
# Clone each upstream harness pinned in pins.tsv into third_party/<name> at
# its pinned commit, then apply that harness's local-modification patch (if
# one exists) from src/integration/patches/<name>.patch.
#
# Idempotent: a clone already sitting at its pinned commit is left alone
# (patch is not re-applied). Works from any directory -- every path is
# derived from this script's own location, never from the caller's cwd.
#
# Rows whose "commit" column is not a git commit hash (e.g. a package
# version such as "0.21.0") name a pip dependency, not a clone, and are
# skipped here -- see envs/ for those.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PINS="$SCRIPT_DIR/pins.tsv"
PATCH_DIR="$ROOT/src/integration/patches"

is_commit_hash() {
    [[ "$1" =~ ^[0-9a-f]{7,40}$ ]]
}

clone_one() {
    local name="$1" url="$2" commit="$3"
    local dest="$SCRIPT_DIR/$name"

    if [ -d "$dest/.git" ]; then
        local head
        head="$(git -C "$dest" rev-parse HEAD)"
        if [ "$head" = "$commit" ]; then
            echo "[fetch.sh] $name already at $commit -- skipping"
            return 0
        fi
        echo "[fetch.sh] WARNING: $dest exists at $head, pinned commit is $commit -- leaving it as-is" >&2
        return 0
    fi

    echo "[fetch.sh] cloning $name @ $commit"
    git clone --quiet "$url" "$dest"
    git -C "$dest" checkout --quiet "$commit"

    local patch="$PATCH_DIR/$name.patch"
    if [ -f "$patch" ]; then
        echo "[fetch.sh] applying patch for $name"
        git -C "$dest" apply --whitespace=nowarn "$patch"
    fi
}

while IFS=$'\t' read -r name url commit role; do
    [ "$name" = "name" ] && continue   # header row
    [ -z "$name" ] && continue
    if ! is_commit_hash "$commit"; then
        echo "[fetch.sh] $name is a pip dependency ($commit), not a clone -- skipping"
        continue
    fi
    clone_one "$name" "$url" "$commit"
done < "$PINS"

echo "[fetch.sh] done"
