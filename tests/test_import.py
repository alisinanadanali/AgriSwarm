"""T00: paket ve temel bağımlılıkların temiz import kontrolü."""

import importlib

import pytest


def test_package_import():
    import agriswarm

    assert agriswarm.__version__ == "0.0.1"


@pytest.mark.parametrize(
    "module", ["numpy", "torch", "pettingzoo", "gymnasium", "matplotlib", "yaml"]
)
def test_dependency_import(module):
    importlib.import_module(module)


def test_pettingzoo_parallel_api_available():
    from pettingzoo import ParallelEnv
    from pettingzoo.test import parallel_api_test

    assert callable(parallel_api_test) and ParallelEnv is not None
