# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Shared setuptools packaging helper for standalone OpenVINO hardware plugin wheels."""

import os
import subprocess
import sys
from pathlib import Path
from shutil import copy2
from setuptools import setup
from setuptools.command.build_py import build_py

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_ROOT = Path(os.getenv("OV_BUILD_ROOT", "D:/ov_build"))

PLUGIN_SPECS = {
    "cpu": {
        "name": "openvino-cpu",
        "description": "OpenVINO(TM) Intel CPU Plugin (standalone incremental package)",
        "preset": "cpu",
        "component": "cpu",
        "dll_patterns": ["openvino_intel_cpu_plugin*.dll"],
    },
    "gpu": {
        "name": "openvino-gpu",
        "description": "OpenVINO(TM) Intel GPU Plugin (standalone incremental package)",
        "preset": "gpu",
        "component": "gpu",
        "dll_patterns": ["openvino_intel_gpu_plugin*.dll", "*ze_loader*.dll", "*OpenCL*.dll", "cache.json"],
    },
    "npu": {
        "name": "openvino-npu",
        "description": "OpenVINO(TM) Intel NPU Plugin (standalone incremental package)",
        "preset": "npu",
        "component": "npu",
        "dll_patterns": ["openvino_intel_npu_plugin*.dll", "*npu_compiler*.dll", "openvino_intel_npu_vm_runtime*.dll", "*ze_loader*.dll"],
    },
}


def build_plugin_package(plugin_key: str) -> None:
    """Configure and build a standalone wheel package for a single hardware plugin.

    Args:
        plugin_key: Normalized plugin identifier ('cpu', 'gpu', or 'npu').
    """
    spec = PLUGIN_SPECS[plugin_key]
    plugin_src_dir = REPO_ROOT / "modules" / plugin_key
    plugin_build_dir = BUILD_ROOT / plugin_key
    config = os.getenv("BUILD_TYPE", "Release")
    bin_dir = BUILD_ROOT / "out" / "bin" / "intel64" / config

    class BuildPluginPy(build_py):
        """Custom build_py command that builds only the target plugin and stages its binaries."""

        def run(self) -> None:
            """Run incremental CMake build for the plugin and copy its artifacts into openvino/libs."""
            if not (plugin_build_dir / "build.ninja").exists():
                subprocess.check_call(
                    ["cmake", "--preset", spec["preset"], f"-DCMAKE_BUILD_TYPE={config}"],
                    cwd=str(plugin_src_dir),
                )
            subprocess.check_call(["cmake", "--build", "--preset", spec["preset"]], cwd=str(plugin_src_dir))

            target_libs_dir = Path(self.build_lib) / "openvino" / "libs"
            target_libs_dir.mkdir(parents=True, exist_ok=True)
            if bin_dir.exists():
                for pattern in spec["dll_patterns"]:
                    for artifact in bin_dir.glob(pattern):
                        copy2(artifact, target_libs_dir / artifact.name)
            super().run()

    setup(
        name=spec["name"],
        version=os.getenv("OV_PACKAGE_VERSION", "2026.0.0.dev0"),
        description=spec["description"],
        license="Apache-2.0",
        python_requires=">=3.11",
        install_requires=["openvino-core>=2026.0.0.dev0"],
        packages=[],
        cmdclass={"build_py": BuildPluginPy},
        has_ext_modules=lambda: True,
    )
