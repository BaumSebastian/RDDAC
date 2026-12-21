"""Tests for `rddac.load`, `rddac.add_view` and internal parsers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rddac
from rddac import croissant
from rddac.croissant import _normalize_field_spec, _slicing_to_jsonpath

# ---------------------------------------------------------------------------
# Pure parsers
# ---------------------------------------------------------------------------


class TestNormalizeFieldSpec:
    def test_bare_string_means_whole_field(self):
        assert _normalize_field_spec("foo") == ("foo", None)

    def test_tuple_explicit_none(self):
        assert _normalize_field_spec(("foo", None)) == ("foo", None)

    def test_tuple_integer(self):
        assert _normalize_field_spec(("foo", 2)) == ("foo", 2)

    def test_tuple_list(self):
        assert _normalize_field_spec(("foo", [1, 2, 3])) == ("foo", [1, 2, 3])

    def test_rejects_wrong_tuple_arity(self):
        with pytest.raises(TypeError):
            _normalize_field_spec(("foo",))

    def test_rejects_non_string_field_id(self):
        with pytest.raises(TypeError):
            _normalize_field_spec((42, 0))


class TestSlicingToJsonPath:
    def test_none_is_no_transform(self):
        assert _slicing_to_jsonpath(None) is None

    def test_integer_single_index(self):
        assert _slicing_to_jsonpath(2) == "$[2]"

    def test_list_multi_index(self):
        assert _slicing_to_jsonpath([2, 3]) == "$[2,3]"

    def test_rejects_bool(self):
        # bool is an int subclass; we don't want True/False to silently work.
        with pytest.raises(TypeError):
            _slicing_to_jsonpath(True)

    def test_rejects_mixed_list(self):
        with pytest.raises(TypeError):
            _slicing_to_jsonpath([1, "x"])


# ---------------------------------------------------------------------------
# `load` over the synthetic dataset
# ---------------------------------------------------------------------------


class TestLoadSynthetic:
    def test_returns_mlc_dataset(self, synthetic_data_dir):
        ds = rddac.load(data_dir=str(synthetic_data_dir))
        assert type(ds).__module__.startswith("mlcroissant")
        assert ds.metadata.name == "synthetic-rddac"

    def test_mapping_picks_up_local_files(self, synthetic_data_dir):
        ds = rddac.load(data_dir=str(synthetic_data_dir))
        # 2 geometry zips + 1 csv
        assert len(ds.mapping or {}) == 3

    def test_record_sets_parsed(self, synthetic_data_dir):
        ds = rddac.load(data_dir=str(synthetic_data_dir))
        ids = {rs.id for rs in ds.metadata.record_sets}
        assert ids == {"process-parameters", "field-map", "force-curve"}

    def test_file_set_contained_in_parsed(self, synthetic_data_dir):
        """Regression check: `cr:containedIn` alias in the manifest's @context."""
        ds = rddac.load(data_dir=str(synthetic_data_dir))
        fs = next(n for n in ds.metadata.distribution if type(n).__name__ == "FileSet")
        assert len(fs.contained_in) == 2

    def test_process_parameters_descriptions(self, synthetic_data_dir):
        """Column descriptions come from the manifest, not the package."""
        from rddac.croissant import process_parameters_descriptions

        ds = rddac.load(data_dir=str(synthetic_data_dir))
        desc = process_parameters_descriptions(ds)
        assert set(desc) == {
            "index",
            "experiment_id",
            "category",
            "geometry",
            "blankholder_force",
            "mean_punch_temp",
            "oil_type",
            "has_pointcloud",
            "has_oil",
            "split",
        }

    def test_field_map_helper(self, synthetic_data_dir):
        from rddac.croissant import field_map

        ds = rddac.load(data_dir=str(synthetic_data_dir))
        fm = field_map(ds)
        assert "force_data" in fm
        assert "pointcloud_op10_z" in fm
        assert fm["force_data"].source.transforms[0].regex == "force/data"


# ---------------------------------------------------------------------------
# `add_view`
# ---------------------------------------------------------------------------


class TestAddView:
    def test_adds_record_set_in_place(self, synthetic_data_dir):
        ds = rddac.load(data_dir=str(synthetic_data_dir))
        before = {rs.id for rs in ds.metadata.record_sets}
        rddac.add_view(
            ds,
            "my-view",
            fields={
                "first_force_row": ("force_data", 0),
                "op10_z": "pointcloud_op10_z",
            },
        )
        after = {rs.id for rs in ds.metadata.record_sets}
        assert after == before | {"my-view"}

    def test_field_specs_round_trip(self, synthetic_data_dir):
        ds = rddac.load(data_dir=str(synthetic_data_dir))
        rddac.add_view(
            ds,
            "my-view",
            fields={
                "whole": "force_data",
                "one": ("force_data", 2),
                "subset": ("force_data", [2, 3]),
            },
        )
        rs = next(r for r in ds.metadata.record_sets if r.id == "my-view")
        by_name = {f.name: f for f in rs.fields}

        # "whole" should have no transform
        assert not by_name["whole"].source.transforms

        # "one" should have $[2]
        assert by_name["one"].source.transforms[0].json_path == "$[2]"

        # "subset" should have $[2,3]
        assert by_name["subset"].source.transforms[0].json_path == "$[2,3]"

    def test_returns_dataset_for_chaining(self, synthetic_data_dir):
        ds = rddac.load(data_dir=str(synthetic_data_dir))
        out = rddac.add_view(ds, "tmp", fields={"x": "pointcloud_op10_z"})
        assert out is ds

    def test_mixed_sources_with_metadata_columns(self, synthetic_data_dir):
        """Qualified 'process-parameters/<col>' ids pull CSV columns into a view."""
        ds = rddac.load(data_dir=str(synthetic_data_dir))
        rddac.add_view(
            ds,
            "mixed",
            fields={
                "force": "force_data",
                "geometry": "process-parameters/geometry",
                "bhf": "process-parameters/blankholder_force",
            },
        )
        rs = next(r for r in ds.metadata.record_sets if r.id == "mixed")
        by_name = {f.name: f for f in rs.fields}
        assert by_name["geometry"].source.uuid == "process-parameters/geometry"
        assert by_name["force"].source.uuid == "field-map/force_data"

    def test_slicing_on_csv_source_rejected(self, synthetic_data_dir):
        ds = rddac.load(data_dir=str(synthetic_data_dir))
        with pytest.raises(ValueError):
            rddac.add_view(
                ds,
                "bad",
                fields={"geometry": ("process-parameters/geometry", 0)},
            )

    def test_accumulates_across_calls(self, synthetic_data_dir):
        """Two add_view calls on the same dataset must both survive."""
        ds = rddac.load(data_dir=str(synthetic_data_dir))
        rddac.add_view(ds, "view-a", fields={"a": "force_data"})
        rddac.add_view(ds, "view-b", fields={"b": "sheet_thickness_data"})
        ids = {rs.id for rs in ds.metadata.record_sets}
        assert {"view-a", "view-b"} <= ids


# ---------------------------------------------------------------------------
# Download links taken from DaRUS
# ---------------------------------------------------------------------------

DARUS_LISTING = {
    "process_parameters.csv": {"url": "https://darus.example/2?format=original", "md5": "b" * 32, "size": 20},
    "sample.zip": {"url": "https://darus.example/3", "md5": "c" * 32, "size": 30},
}


class TestLiveLinks:
    @pytest.fixture
    def manifest_path(self, synthetic_data_dir):
        return synthetic_data_dir / "metadata.json"

    @pytest.fixture
    def darus(self, monkeypatch):
        monkeypatch.setattr(croissant, "fetch_darus_files", lambda: DARUS_LISTING)

    def test_replaces_link_and_checksum_without_touching_the_input(self, darus, manifest_path):
        manifest = json.loads(manifest_path.read_text())
        before = json.dumps(manifest)
        node = next(
            n for n in croissant.with_live_links(manifest)["distribution"] if n["name"] == "process_parameters.csv"
        )
        assert node["contentUrl"] == "https://darus.example/2?format=original"
        assert (node["md5"], node["contentSize"]) == ("b" * 32, "20 B")
        assert json.dumps(manifest) == before

    def test_load_from_darus_uses_live_links(self, darus, monkeypatch, manifest_path):
        # A remote manifest with outdated links, as shipped with dataset 2.0.
        manifest = json.loads(manifest_path.read_text())
        manifest["distribution"][0]["contentUrl"] = "https://darus.example/old"
        monkeypatch.setattr(croissant, "resolve_source", lambda *a: "https://darus.example/metadata.json")
        monkeypatch.setattr(croissant, "_load_jsonld_dict", lambda source: manifest)
        ds = rddac.load(data_dir=None)
        urls = {n.name: n.content_url for n in ds.metadata.distribution if hasattr(n, "content_url")}
        assert urls["process_parameters.csv"] == "https://darus.example/2?format=original"
        assert rddac.add_view(ds, "v", fields={"f": "force_data"}) is ds

    def test_local_manifest_needs_no_network(self, monkeypatch, synthetic_data_dir):
        monkeypatch.setattr(croissant, "fetch_darus_files", lambda: pytest.fail("contacted DaRUS"))
        rddac.load(data_dir=str(synthetic_data_dir))


def test_darus_files_links_the_original_csv():
    """DaRUS converts an uploaded csv to .tab; the manifest needs the file as uploaded."""
    csv = {"id": 7, "filename": "p.tab", "originalFileName": "p.csv", "md5": "d", "filesize": 9, "originalFileSize": 5}
    files = croissant.darus_files(
        [{"dataFile": csv}, {"dataFile": {"id": 8, "filename": "a.zip", "md5": "e", "filesize": 3}}]
    )
    assert files["p.csv"]["url"].endswith("/datafile/7?format=original") and files["p.csv"]["size"] == 5
    assert files["a.zip"]["url"].endswith("/datafile/8") and files["a.zip"]["size"] == 3


def test_repository_manifest_links_every_file():
    """Croissant tools load the data through these links, so each file needs a real one."""
    manifest = json.loads((Path(__file__).resolve().parents[1] / "docs" / "metadata.json").read_text())
    urls = [n["contentUrl"] for n in manifest["distribution"] if n["@type"] == "cr:FileObject"]
    assert len(urls) == len(set(urls)) == 4
    assert all(url.startswith("https://darus.uni-stuttgart.de/api/access/datafile/") for url in urls)


class TestDatasetVersion:
    """The dataset version is written once, in the manifest. Nothing else may disagree."""

    root = Path(__file__).resolve().parents[1]

    def _manifest_version(self) -> str:
        return json.loads((self.root / "docs" / "metadata.json").read_text())["version"]

    def test_package_default_is_the_manifest_version(self):
        from rddac.spec import RDDAC_SPEC

        assert RDDAC_SPEC.default_version == self._manifest_version()

    def test_zenodo_settings_have_no_version_of_their_own(self):
        # publish/zenodo/upload.py takes the version from the manifest.
        settings = json.loads((self.root / "publish" / "zenodo" / "metadata.json").read_text())
        assert "version" not in settings["metadata"]

    def test_citations_name_the_manifest_version(self):
        import re

        for name in ("README.md", "docs/index.md", "publish/teaser/README.md"):
            text = (self.root / name).read_text()
            for cited in re.findall(r"version\s*=\s*\{([^}]+)\}", text):
                assert cited == self._manifest_version(), f"{name} cites dataset version {cited}"

    def test_checker_reports_another_version(self, tmp_path):
        import importlib.util

        spec = importlib.util.spec_from_file_location("check_manifest", self.root / "scripts/check_manifest.py")
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        manifest = tmp_path / "metadata.json"
        manifest.write_text('{"version": "2.0"}')

        assert checker.version_problems(manifest, "2.0", major_only=False) == []
        assert checker.version_problems(manifest, "2.3", major_only=True) == []  # DaRUS 2.3
        assert checker.version_problems(manifest, None, major_only=False) == []  # no version there
        assert checker.version_problems(manifest, "1.0", major_only=False) == [
            "version: shows 1.0, the manifest describes 2.0"
        ]
        assert checker.version_problems(manifest, "", major_only=False)  # field left empty
        assert checker.version_problems(manifest, "3.0", major_only=True)

    def test_checker_compares_files_outside_the_manifest_with_darus(self, tmp_path):
        import importlib.util

        spec = importlib.util.spec_from_file_location("check_manifest", self.root / "scripts/check_manifest.py")
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        manifest = tmp_path / "metadata.json"
        manifest.write_text('{"version": "2.0", "distribution": []}')
        same = {"md5": checker.md5_of(manifest), "size": manifest.stat().st_size}
        darus = {"metadata.json": same, "rddac_documentation.pdf": {"md5": "new", "size": 1}}

        zenodo = {"metadata.json": same, "rddac_documentation.pdf": {"md5": "old", "size": 1}}
        assert checker.find_problems(manifest, zenodo, False, darus) == [
            "rddac_documentation.pdf: not the same file as on DaRUS"
        ]
        zenodo["rddac_documentation.pdf"]["md5"] = "new"
        assert checker.find_problems(manifest, zenodo, False, darus) == []
        assert checker.find_problems(manifest, zenodo, False) == []  # a local folder: nothing to compare

    def test_checker_compares_the_copy_in_the_croissant_gallery(self, tmp_path, monkeypatch):
        import importlib.util
        import io
        import urllib.error

        spec = importlib.util.spec_from_file_location("check_manifest", self.root / "scripts/check_manifest.py")
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        assert "/datasets/1.1/rddac/metadata.json" in checker.GALLERY_URL
        manifest = tmp_path / "metadata.json"
        manifest.write_text('{"version": "2.0", "distribution": []}')

        def gallery_holds(body):
            monkeypatch.setattr(checker.urllib.request, "urlopen", lambda request, timeout: io.BytesIO(body))

        gallery_holds(b'{"distribution": [],  "version": "2.0"}\n')  # same content, other layout
        assert checker.gallery_problems(manifest) == []
        gallery_holds(b'{"version": "1.0", "distribution": []}')
        assert checker.gallery_problems(manifest) == [
            "metadata.json: not the content of metadata.json in the repository"
        ]

        def not_there(request, timeout):
            raise urllib.error.HTTPError(checker.GALLERY_URL, 404, "Not Found", None, None)

        monkeypatch.setattr(checker.urllib.request, "urlopen", not_there)
        assert checker.gallery_problems(manifest) is None
