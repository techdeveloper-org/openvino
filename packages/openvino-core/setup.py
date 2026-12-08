# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Standalone setuptools entrypoint for the openvino-core package (no hardware plugins)."""

import os
import runpy
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

if __name__ == "__main__":
    os.environ.setdefault("OV_PLUGINS", "none")
    os.environ.setdefault("OV_INCREMENTAL", "1")
    os.environ.setdefault("OPENVINO_BINARY_DIR", "D:/ov_build/core")
    os.chdir(str(REPO_ROOT))
    runpy.run_path(str(REPO_ROOT / "setup.py"), run_name="__main__")
