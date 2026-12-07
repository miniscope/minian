"""Kernelspec checks for bundled notebooks and smoke tests for new notebooks.

The bundled notebooks with dedicated tests (``test_pipeline.py``,
``test_cross_reg.py``, ``test_groundtruth.py``) are executed there - the first
two assert golden values, the ground-truth one is gated on the optional
``minisim`` dependency - so they are not re-executed here. Any *other* shipped
notebook is discovered automatically and smoke-executed so it cannot rot silently.
"""

import json

import pytest

from ..notebooks import notebook_files
from ._notebook import NOTEBOOKS_DIR, execute_notebook

# Notebooks executed (with value assertions) by their own dedicated tests; the
# regression guarantee lives there, so we just skip re-running them here.
DEDICATED_TESTS = {
    "pipeline/pipeline.ipynb",
    "cross_registration/cross-registration.ipynb",
    "pipeline_groundtruth/pipeline_groundtruth.ipynb",
}

_SMOKE = [nb for nb in notebook_files() if nb not in DEDICATED_TESTS]


def _uses_default_kernel(spec: dict) -> bool:
    # nbconvert uses the kernel name to select the kernel for execution.
    return spec.get("name") == "python3"


@pytest.mark.parametrize("relpath", notebook_files())
def test_notebook_kernelspec(relpath):
    notebook = json.loads((NOTEBOOKS_DIR / relpath).read_text(encoding="utf-8"))
    spec = notebook["metadata"]["kernelspec"]
    assert _uses_default_kernel(spec), f"Expected kernel name 'python3', got {spec.get('name')!r}"


@pytest.mark.parametrize(
    ("name", "display_name", "expected"),
    [
        ("minian-3.14", "Python 3 (ipykernel)", False),
        ("python3", "Python 3 (lab workstation)", True),
    ],
)
def test_kernel_name_selection(name, display_name, expected):
    assert _uses_default_kernel({"name": name, "display_name": display_name}) is expected


@pytest.mark.slow
@pytest.mark.skipif(not _SMOKE, reason="every shipped notebook has a dedicated test")
@pytest.mark.parametrize("relpath", _SMOKE)
def test_notebook_executes(relpath):
    """Every shipped notebook without a dedicated test at least runs end to end."""
    execute_notebook(relpath, relpath.rsplit("/", 1)[-1].removesuffix(".ipynb"))
