"""Croissant manifest access for RDDAC — thin wrappers over :mod:`ddacs.croissant`.

The machinery lives in the ``ddacs`` package (shared with the DDACS simulation
dataset); everything here just injects :data:`rddac.spec.RDDAC_SPEC` so the
manifest resolution targets the RDDAC dataset. The manifest conventions
(``field-map`` RecordSet, ``process-parameters`` join on ``index``) are
identical between the datasets, so ``add_view`` & friends pass through as-is.
"""

from __future__ import annotations

import copy
import json
import urllib.request
from pathlib import Path
from typing import Any

import mlcroissant as mlc
from ddacs import croissant as _ddacs_croissant
from ddacs.croissant import (  # noqa: F401  — shared, dataset-agnostic API; noqa: F401  — internals used by tests/tools
    FieldSpec,
    TimestepSpec,
    _build_mapping,
    _load_jsonld_dict,
    _lookup_data_type,
    _normalize_field_spec,
    _record_set,
    _resolve_field_id,
    _slicing_to_jsonpath,
    add_view,
    dataset_name,
    field_map,
    process_parameters_descriptions,
)

from .spec import RDDAC_SPEC

DEFAULT_DATA_DIR = RDDAC_SPEC.default_data_dir


def metadata_url() -> str:
    """Return the DaRUS download URL for the published RDDAC ``metadata.json``.

    Resolved via the DaRUS API (numeric file id — DaRUS has no per-file
    persistent ids) and cached for the process lifetime.
    """
    return _ddacs_croissant.metadata_url(RDDAC_SPEC)


def __getattr__(name: str) -> Any:
    # Lazy module attribute (PEP 562): METADATA_URL mirrors the ddacs API.
    if name == "METADATA_URL":
        return metadata_url()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def resolve_source(source: str | Path | None = None, data_dir: str | Path | None = None) -> str:
    """Return the source string (path or URL) that :func:`load` would use.

    Resolution order:
        1. ``source`` if given (local path or HTTP(S) URL).
        2. ``<data_dir>/metadata.json`` if it exists locally.
        3. The DaRUS download URL from :func:`metadata_url`.
    """
    return _ddacs_croissant.resolve_source(source, data_dir, spec=RDDAC_SPEC)


def darus_files(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Map file name to download url, md5 and size for the ``files`` of a DaRUS version."""
    files = {}
    for entry in entries:
        data = entry["dataFile"]
        name = data["filename"]
        url = f"{RDDAC_SPEC.darus_base_url}/api/access/datafile/{data['id']}"
        if data.get("originalFileName"):  # DaRUS lists an ingested csv as .tab
            name = data["originalFileName"]
            url += "?format=original"
        files[name] = {"url": url, "md5": data["md5"], "size": data.get("originalFileSize") or data["filesize"]}
    return files


def fetch_darus_files(version: str = ":latest-published", token: str | None = None) -> dict[str, dict[str, Any]]:
    """:func:`darus_files` of one dataset version, e.g. ``"2.0"`` or ``":draft"`` (needs a token)."""
    base = RDDAC_SPEC.darus_base_url
    api = f"{base}/api/datasets/:persistentId/versions/{version}?persistentId={RDDAC_SPEC.dataset_doi}"
    request = urllib.request.Request(api, headers={"X-Dataverse-key": token} if token else {})
    with urllib.request.urlopen(request, timeout=60) as response:
        return darus_files(json.load(response)["data"]["files"])


def with_live_links(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``manifest`` with the current DaRUS download links.

    Takes link, checksum and size of every file from the latest published version.
    The manifest published with dataset 2.0 needs this: its links lead to the zips
    of version 1.0.
    """
    manifest = copy.deepcopy(manifest)
    files = fetch_darus_files()
    for node in manifest["distribution"]:
        live = files.get(node.get("name"))
        if node.get("@type") == "cr:FileObject" and live:
            node.update(contentUrl=live["url"], md5=live["md5"], contentSize=f"{live['size']} B")
    return manifest


def load(
    source: str | Path | None = None,
    data_dir: str | Path | None = DEFAULT_DATA_DIR,
) -> mlc.Dataset:
    """Return an :class:`mlcroissant.Dataset` for the RDDAC manifest.

    Local-first, URL-fallback resolution — see :func:`resolve_source`. When
    ``data_dir`` points at a directory that contains files referenced by the
    manifest (e.g. zips written by ``rddac download``), `mlcroissant` is told
    to use those local copies instead of refetching from DaRUS.

    Pass ``data_dir=None`` to opt out of local-file discovery and force
    `mlcroissant` to download via its own cache. A manifest fetched from DaRUS
    gets its download links from :func:`with_live_links`.
    """
    resolved = resolve_source(source, data_dir)
    if source is not None or not resolved.startswith(("http://", "https://")):
        return _ddacs_croissant.load(source, data_dir, spec=RDDAC_SPEC)
    manifest = with_live_links(_load_jsonld_dict(resolved))
    mapping = _build_mapping(manifest, data_dir) if data_dir is not None else None
    return mlc.Dataset(jsonld=manifest, mapping=mapping)
