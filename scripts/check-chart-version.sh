#!/usr/bin/env bash
# Keep published chart versions unchanged. Packages deploy/helm/amortized and compares it
# with the chart already published at the same version:
#   not published yet             -> OK (with --push, push it)
#   published, same content       -> OK, nothing to push
#   published, different content  -> fail: bump `version` in Chart.yaml
# Usage: check-chart-version.sh [--push]
set -euo pipefail

case "${1:-}" in
  "" | --push) ;;
  *) echo "Usage: $0 [--push]" >&2; exit 2 ;;
esac

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
CHART="$REPO/deploy/helm/amortized"
OCI_REPO=oci://ghcr.io/amortized-ai/charts
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# The chart's morty-config / morty-skills files are generated from agents/.
( cd "$REPO" && make prompt )
VERSION="$(helm show chart "$CHART" | sed -n 's/^version: //p')"
[ -n "$VERSION" ] || { echo "::error::No version found in $CHART/Chart.yaml"; exit 1; }
helm package "$CHART" -d "$WORK/new"
NEW="$WORK/new/amortized-$VERSION.tgz"

mkdir "$WORK/published" "$WORK/new-x" "$WORK/published-x"
if helm pull "$OCI_REPO/amortized" --version "$VERSION" -d "$WORK/published" 2>"$WORK/pull.err"; then
  PUBLISHED="$WORK/published/amortized-$VERSION.tgz"
  tar -xzf "$NEW" -C "$WORK/new-x"
  tar -xzf "$PUBLISHED" -C "$WORK/published-x"
  # helm package rewrites Chart.yaml, and the published one may come from another helm
  # version, so compare its fields as printed by this helm.
  helm show chart "$NEW" > "$WORK/new-x/amortized/Chart.yaml"
  helm show chart "$PUBLISHED" > "$WORK/published-x/amortized/Chart.yaml"
  if (cd "$WORK" && diff -rq new-x published-x); then
    echo "Chart $VERSION is already published with the same content; nothing to push."
    exit 0
  fi
  echo "::error::Chart $VERSION is already published with different content. Bump version in deploy/helm/amortized/Chart.yaml."
  exit 1
fi
if ! grep -q ': not found$' "$WORK/pull.err"; then
  cat "$WORK/pull.err" >&2
  exit 1
fi
if [ "${1:-}" = --push ]; then
  helm push "$NEW" "$OCI_REPO"
else
  echo "Chart $VERSION is not published yet."
fi
