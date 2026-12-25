"""Keeps the version of the stored fin classifier in step with the code behind its training data.

The classifier is trained on scans that the pointcloud stage has aligned to their simulation. A
change in that code changes the training data and with it the model, so a model that was stored
before the change has to be retrained. This happens only when ``SCHEMA_VERSION`` in
``rddac/_preprocess/pointcloud/classifier.py`` is raised. The test below fails as soon as the code
differs from the state recorded for the current version, so the decision cannot be forgotten.

It reads source files only and needs neither the dataset nor the preprocessing extra. Comments,
docstrings and the layout of the code do not count.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

PREPROCESS = Path(__file__).resolve().parents[1] / "rddac" / "_preprocess"
# Everything that decides what the classifier is trained on and how.
MODULES = ("classifier.py", "features.py", "geometry.py", "registration.py", "simulation.py", "training.py")
DATA_FILES = ("calibration.json", "sim_params.csv")
DEFAULTS_PREFIX = "PC_"

# The state of the code for which SCHEMA_VERSION was last decided.
RECORDED_VERSION = 3
RECORDED_FINGERPRINT = "f719976564bd82667952f71243daff2bae1a6abbb443625256f2d76ec8cd2bc8"


def _normalized(node):
    """The syntax tree as nested lists, the same for every supported Python version."""
    if isinstance(node, ast.AST):
        fields = []
        for name, value in ast.iter_fields(node):
            if value is None or (isinstance(value, list) and not value):
                continue  # fields that newer Python versions add stay empty for older syntax
            if name == "body" and isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                value = _without_docstring(value)
            fields.append([name, _normalized(value)])
        return [type(node).__name__, fields]
    if isinstance(node, list):
        return [_normalized(item) for item in node]
    return repr(node)


def _without_docstring(body: list) -> list:
    first = body[0] if body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        return body[1:]
    return body


def _source_fingerprint(source: str) -> str:
    return hashlib.sha256(repr(_normalized(ast.parse(source))).encode()).hexdigest()


def _defaults_source() -> str:
    """The assignments of the pointcloud defaults, taken out of the defaults of all modalities."""
    tree = ast.parse((PREPROCESS / "defaults.py").read_text())
    keep = []
    for statement in tree.body:
        targets = statement.targets if isinstance(statement, ast.Assign) else [getattr(statement, "target", None)]
        if any(isinstance(t, ast.Name) and t.id.startswith(DEFAULTS_PREFIX) for t in targets):
            keep.append(statement)
    return ast.unparse(ast.Module(body=keep, type_ignores=[]))


def schema_version() -> int:
    tree = ast.parse((PREPROCESS / "pointcloud" / "classifier.py").read_text())
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SCHEMA_VERSION" for t in statement.targets
        ):
            return ast.literal_eval(statement.value)
    raise AssertionError("SCHEMA_VERSION not found in classifier.py")


def training_code_fingerprint() -> str:
    digest = hashlib.sha256()
    for name in MODULES:
        digest.update(f"{name}:{_source_fingerprint((PREPROCESS / 'pointcloud' / name).read_text())}\n".encode())
    digest.update(f"defaults:{_source_fingerprint(_defaults_source())}\n".encode())
    for name in DATA_FILES:
        content = (PREPROCESS / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(f"{name}:{hashlib.sha256(content).hexdigest()}\n".encode())
    return digest.hexdigest()


def test_fingerprint_ignores_layout_and_notices_code():
    documented = _source_fingerprint('def f(x):\n    """Add one."""\n    return x + 1  # comment\n')
    reformatted = _source_fingerprint("def f(x):\n\n    return (x +\n            1)\n")
    changed = _source_fingerprint("def f(x):\n    return x + 2\n")
    assert documented == reformatted
    assert documented != changed


def test_model_version_follows_the_training_code():
    version, fingerprint = schema_version(), training_code_fingerprint()
    assert (version, fingerprint) == (RECORDED_VERSION, RECORDED_FINGERPRINT), (
        "The code behind the training data of the fin classifier differs from the recorded state.\n"
        "1. If the change can alter the aligned scans, the simulation distance, the features or the\n"
        "   training, raise SCHEMA_VERSION in rddac/_preprocess/pointcloud/classifier.py, so that\n"
        "   stored models are retrained, and describe it in the changelog.\n"
        "2. Record the new state in tests/test_preprocess_model_version.py:\n"
        f"   RECORDED_VERSION = {version}\n"
        f'   RECORDED_FINGERPRINT = "{fingerprint}"'
    )
