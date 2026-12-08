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


@pytest.mark.parametrize("relpath", notebook_files())
def test_notebook_kernel_name(relpath):
    notebook = json.loads((NOTEBOOKS_DIR / relpath).read_text(encoding="utf-8"))
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"


@pytest.mark.slow
@pytest.mark.skipif(not _SMOKE, reason="every shipped notebook has a dedicated test")
@pytest.mark.parametrize("relpath", _SMOKE)
def test_notebook_executes(relpath):
    """Every shipped notebook without a dedicated test at least runs end to end."""
    execute_notebook(relpath, relpath.rsplit("/", 1)[-1].removesuffix(".ipynb"))
