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

# Documentation PDF: from the source dir, else the newest build in .helper, which is the
# one the upload puts on DaRUS.
PDF="$SRC/rddac_documentation.pdf"
[ -e "$PDF" ] || PDF="$(ls "$ROOT"/.helper/v*/documentation/rddac_documentation.pdf 2>/dev/null | sort -V | tail -n 1)"
if [ -z "$PDF" ] || [ ! -e "$PDF" ]; then
  echo "rddac_documentation.pdf not found in $SRC or .helper/v*/documentation" >&2
  exit 1
fi
cp -L "$PDF" "$STAGE/rddac_documentation.pdf"
echo "Included rddac_documentation.pdf (from $PDF)"

# The manifest does not list the PDF, so compare it with the file list of DaRUS
# (reading the list is not a download).
python3 - "$STAGE/rddac_documentation.pdf" <<'PY'
import hashlib, json, sys, urllib.request
from pathlib import Path

url = (
    "https://darus.uni-stuttgart.de/api/datasets/:persistentId/versions/:latest-published"
    "?persistentId=doi:10.18419/DARUS-5589"
)
request = urllib.request.Request(url, headers={"User-Agent": "stage-teaser/1.0"})
with urllib.request.urlopen(request, timeout=60) as response:
    files = json.load(response)["data"]["files"]
on_darus = {f["dataFile"]["filename"]: f["dataFile"]["md5"] for f in files}
pdf = Path(sys.argv[1])
if hashlib.md5(pdf.read_bytes()).hexdigest() != on_darus.get(pdf.name):
    sys.exit(f"{pdf.name} is not the file published on DaRUS (old documentation?)")
PY

# 2. Bundle-level readme (HF's upload overwrites this with the dataset card).
cp "$PUB/teaser/README.md" "$STAGE/README.md"

# 3. Platform descriptions are generated from this README (single source).
python3 "$PUB/build_descriptions.py"

echo "Staged teaser at $STAGE"
du -sh "$STAGE"
