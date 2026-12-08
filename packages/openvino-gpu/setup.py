# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Standalone setuptools entrypoint for the openvino-gpu plugin package."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _plugin_pkg import build_plugin_package

if __name__ == "__main__":
    build_plugin_package("gpu")
