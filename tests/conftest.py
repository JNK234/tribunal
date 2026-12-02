# ABOUTME: Shared pytest setup for tribunal tests.
# ABOUTME: Skips tests marked "gpu" unless the env var TRIBUNAL_GPU=1 is set.
import os

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a CUDA GPU; skipped unless TRIBUNAL_GPU=1")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("TRIBUNAL_GPU") == "1":
        return
    skip = pytest.mark.skip(reason="gpu test; set TRIBUNAL_GPU=1 to run")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
