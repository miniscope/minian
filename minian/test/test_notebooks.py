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


def _is_default_kernelspec(spec: dict) -> bool:
    # nbconvert looks up the kernel by name. Both display labels ship with MiniAn.
    return (
        spec.get("name") == "python3"
        and spec.get("language") == "python"
        and spec.get("display_name") in ("Python 3", "Python 3 (ipykernel)")
    )


@pytest.mark.parametrize("relpath", notebook_files())
def test_notebook_kernelspec(relpath):
    notebook = json.loads((NOTEBOOKS_DIR / relpath).read_text(encoding="utf-8"))
    spec = notebook["metadata"]["kernelspec"]
    assert _is_default_kernelspec(spec), f"Expected the default Python 3 kernelspec, got {spec!r}"


@pytest.mark.parametrize(
    ("field", "value"),
    [("name", "minian-3.14"), ("display_name", "minian-3.14"), ("language", "julia")],
)
def test_rejects_nondefault_kernelspec(field, value):
    spec = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}
    spec[field] = value
    assert not _is_default_kernelspec(spec)


@pytest.mark.slow
@pytest.mark.skipif(not _SMOKE, reason="every shipped notebook has a dedicated test")
@pytest.mark.parametrize("relpath", _SMOKE)
def test_notebook_executes(relpath):
    """Every shipped notebook without a dedicated test at least runs end to end."""
    execute_notebook(relpath, relpath.rsplit("/", 1)[-1].removesuffix(".ipynb"))
