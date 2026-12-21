#!/usr/bin/env bash
# Assemble the teaser bundle under publish/.staging/.
#
# Layout mirrors the repo (data/ + notebooks/) so the notebooks' hard-coded
# DATA_DIR = '../data' keeps working with no edits:
#
#   .staging/
#     data/{metadata.json, process_parameters.csv, h5/sample.zip}
#     rddac_documentation.pdf
#     README.md
#
# Notebooks are published separately as Kaggle kernels (publish/kaggle/kernels),
# so they are intentionally not bundled into the dataset.
#
# Source dir holding process_parameters.csv + h5/sample.zip (metadata.json comes from docs/).
# Defaults to ./data; override with RDDAC_TEASER_SRC.
# Files are dereferenced on copy. Only .staging/ is git-ignored; the scripts are committed.
set -euo pipefail

PUB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # publish/
ROOT="$(cd "$PUB/.." && pwd)"                          # repo root
STAGE="$PUB/.staging"
SRC="${RDDAC_TEASER_SRC:-$ROOT/data}"

rm -rf "$STAGE"
mkdir -p "$STAGE/data/h5"

# 1. Data bundle: require the two data files to resolve under $SRC.
missing=()
for rel in process_parameters.csv "h5/sample.zip"; do
  [ -e "$SRC/$rel" ] || missing+=("$rel")
done
if [ "${#missing[@]}" -ne 0 ]; then
  echo "Missing under SRC='$SRC': ${missing[*]}" >&2
  echo "Point RDDAC_TEASER_SRC at a dir with process_parameters.csv, h5/sample.zip" >&2
  echo "(e.g. RDDAC_TEASER_SRC=<data source dir> $0)" >&2
  exit 1
fi
echo "Staging data from $SRC ..."
# The manifest comes from the repo, the copy next to the data can be an older one.
cp "$ROOT/docs/metadata.json"       "$STAGE/data/metadata.json"
cp -L "$SRC/process_parameters.csv" "$STAGE/data/process_parameters.csv"
cp -L "$SRC/h5/sample.zip"          "$STAGE/data/h5/sample.zip"

# Refuse to stage data of another dataset version than the manifest describes.
python3 - "$STAGE/data" <<'PY'
import hashlib, json, sys
from pathlib import Path

data = Path(sys.argv[1])
expected = {d["name"]: d.get("md5") for d in json.loads((data / "metadata.json").read_text())["distribution"]}
for path in (data / "process_parameters.csv", data / "h5" / "sample.zip"):
    if hashlib.md5(path.read_bytes()).hexdigest() != expected[path.name]:
        sys.exit(f"{path.name} is not the file described in docs/metadata.json (old dataset version?)")
PY

# Documentation PDF — from the source dir, else from the doc build in .helper.
if [ -e "$SRC/rddac_documentation.pdf" ]; then
  cp -L "$SRC/rddac_documentation.pdf" "$STAGE/rddac_documentation.pdf"
  echo "Included rddac_documentation.pdf (from SRC)"
elif [ -e "$ROOT/.helper/v1/documentation/rddac_documentation.pdf" ]; then
  cp -L "$ROOT/.helper/v1/documentation/rddac_documentation.pdf" "$STAGE/rddac_documentation.pdf"
  echo "Included rddac_documentation.pdf (from .helper)"
else
  echo "note: rddac_documentation.pdf not found — skipping" >&2
fi

# 2. Bundle-level readme (HF's upload overwrites this with the dataset card).
cp "$PUB/teaser/README.md" "$STAGE/README.md"

# 3. Platform descriptions are generated from this README (single source).
python3 "$PUB/build_descriptions.py"

echo "Staged teaser at $STAGE"
du -sh "$STAGE"
