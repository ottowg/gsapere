#!/usr/bin/env bash
# Build gsapere from the committed HEAD and upload it to PyPI.
#
# Usage:
#   bash publish.sh            # build + upload
#   bash publish.sh --dry-run  # build + checks only, no upload
#
# The package is built from a clean `git worktree` checkout of HEAD, so
# untracked or uncommitted files in this folder can never end up on PyPI.
# The PyPI token is read from .pypi (must be gitignored) and never printed.
set -euo pipefail

DRY_RUN=false
case "${1:-}" in
    "") ;;
    --dry-run) DRY_RUN=true ;;
    *)
        echo "Usage: $0 [--dry-run]" >&2
        exit 1
        ;;
esac

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOKEN_FILE="$REPO_DIR/.pypi"
DIST_DIR="$REPO_DIR/dist"
cd "$REPO_DIR"

# --- Token checks -----------------------------------------------------------
if [[ ! -f "$TOKEN_FILE" ]]; then
    echo "Error: $TOKEN_FILE not found." >&2
    exit 1
fi
if ! git check-ignore -q "$TOKEN_FILE"; then
    echo "Error: $TOKEN_FILE is NOT gitignored. Aborting to protect the token." >&2
    exit 1
fi

# --- Source checks ----------------------------------------------------------
if ! git diff --quiet HEAD --; then
    echo "Error: uncommitted changes to tracked files. Commit or discard them first;" >&2
    echo "       the package is built from HEAD and would not contain them." >&2
    git status --short --untracked-files=no >&2
    exit 1
fi

VERSION="$(sed -n 's/^version = "\(.*\)"$/\1/p' pyproject.toml | head -n 1)"
if [[ -z "$VERSION" ]]; then
    echo "Error: could not read version from pyproject.toml." >&2
    exit 1
fi

STATUS="$(curl -s -o /dev/null -w '%{http_code}' "https://pypi.org/pypi/gsapere/$VERSION/json")"
if [[ "$STATUS" == "200" ]]; then
    echo "Error: gsapere $VERSION is already on PyPI. Bump the version in pyproject.toml." >&2
    exit 1
fi

echo "Publishing gsapere $VERSION from $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"

# --- Build from a clean checkout of HEAD ------------------------------------
BUILD_TREE="$(mktemp -d)"
cleanup() {
    git -C "$REPO_DIR" worktree remove --force "$BUILD_TREE" 2>/dev/null || rm -rf "$BUILD_TREE"
}
trap cleanup EXIT

git worktree add -q --detach "$BUILD_TREE" HEAD

echo "Building..."
rm -rf "$DIST_DIR"
(cd "$BUILD_TREE" && uv build -o "$DIST_DIR")

echo "Built files:"
ls -l "$DIST_DIR"

if [[ "$DRY_RUN" == true ]]; then
    echo "Dry run: skipping upload."
    exit 0
fi

# --- Upload -----------------------------------------------------------------
echo "Uploading to PyPI..."
UV_PUBLISH_TOKEN="$(cat "$TOKEN_FILE")" uv publish "$DIST_DIR"/gsapere-"$VERSION"*

echo "Done: https://pypi.org/project/gsapere/$VERSION/"
