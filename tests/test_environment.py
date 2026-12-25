"""Check the development stack without downloading the hydraulic dataset."""

import importlib
import sys

import pytest


def test_python_version():
    assert sys.version_info[:2] == (3, 11), "Use Python 3.11 for BayesGuard"


@pytest.mark.parametrize("module", [
    "numpy", "pandas", "networkx", "sklearn", "streamlit", "plotly.express",
    "ipykernel", "pgmpy.models", "pgmpy.inference", "pgmpy.sampling",
])
def test_dependency_import(module):
    importlib.import_module(module)
