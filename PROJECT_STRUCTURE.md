# OpenVINO Modular Project & Package Structure

This repository is organized into **four distinct layers** so that core platform code, hardware-specific plugins (`CPU`, `GPU`, `NPU`), standalone Python wheels, and `D:\ov_build\` build artifacts stay cleanly separated.

```mermaid
flowchart TB
    subgraph Core["src/ — Core Platform"]
        core["core/ (ov::Model, Ops, Shape Inference)"]
        common["common/ (Transformations, Snippets, LPT, ITT)"]
        inf["inference/ (ov::Core, Plugin Loader, dev_api)"]
        fe["frontends/ (ONNX, PyTorch, TF, Paddle, JAX, GGUF, IR)"]
        bind["bindings/ (Python, C, JS)"]
        meta["plugins/ (auto, auto_batch, hetero, proxy, template)"]
    end

    subgraph Modules["modules/ — Hardware Modules (Independent CMake Trees)"]
        cpu["modules/cpu/ (src, tests, thirdparty)"]
        gpu["modules/gpu/ (src, include, tests, thirdparty)"]
        npu["modules/npu/ (src, tests, thirdparty)"]
    end

    subgraph Packages["packages/ — Standalone Python Wheels"]
        pcore["openvino-core"]
        pcpu["openvino-cpu"]
        pgpu["openvino-gpu"]
        pnpu["openvino-npu"]
    end

    subgraph Build["D:\ov_build\ — Isolated Ninja + sccache Builds"]
        bcore["core/ + out/ + temp/ + tmp/ + sccache/"]
        bcpu["cpu/"]
        bgpu["gpu/"]
        bnpu["npu/"]
    end

    cpu & gpu & npu -->|find_package OpenVINODeveloperPackage| inf
    pcore --> Core
    pcpu --> cpu
    pgpu --> gpu
    pnpu --> npu
    Core --> bcore
    cpu --> bcpu
    gpu --> bgpu
    npu --> bnpu
```

---

## Top-Level Directory Map

| Directory | Purpose | Build / Packaging Role |
| :--- | :--- | :--- |
| [`src/`](./src/README.md) | Core platform (IR, runtime, frontends, bindings, meta-plugins) | Built once via `core` preset (`D:\ov_build\core`) |
| [`modules/`](./modules/README.md) | Hardware plugins (`cpu`, `gpu`, `npu`) | Built independently against `OpenVINODeveloperPackage` |
| [`packages/`](./packages/README.md) | Modular Python wheel definitions | `pip wheel` per component (`openvino-{core,cpu,gpu,npu}`) |
| [`scripts/`](./scripts) | Build & developer automation (`build_component.ps1`) | Orchestrates isolated `D:\ov_build\` builds + `plugins.xml` |
| [`cmake/`](./cmake) | Shared CMake developer scripts & feature flags | Exports `OpenVINODeveloperPackageConfig.cmake` |
| [`thirdparty/`](./thirdparty) | Shared core/frontend thirdparty dependencies | Submodules scoped to core/frontends |
| `tests/`, `samples/`, `tools/`, `docs/` | Cross-component validation, samples, tools, docs | Optional (`ENABLE_TESTS`, `ENABLE_SAMPLES`, `ENABLE_DOCS`) |

---

## Standard Hardware Module Contract (`modules/<name>/`)

Every hardware module under `modules/` follows a uniform structure:

```text
modules/<name>/
├── CMakeLists.txt       # Supports both standalone (OpenVINODeveloperPackage) and in-tree builds
├── CMakePresets.json    # Isolated Ninja preset -> D:/ov_build/<name>
├── src/                 # Module C++ implementation
├── tests/               # Module unit & functional tests
├── thirdparty/          # Module-scoped thirdparty submodules (oneDNN, TernOCL, level-zero-ext, etc.)
├── tools/               # Module-specific utilities
└── docs/                # Module-specific documentation
```

---

## D: Drive Build & Cache Isolation (`D:\ov_build\`)

To keep `C:` drive free of build artifacts and enable **single-plugin incremental rebuilds**:
- `D:\ov_build\core` — Core runtime, frontends, Python bindings, and `OpenVINODeveloperPackageConfig.cmake`
- `D:\ov_build\cpu` | `gpu` | `npu` — Independent Ninja build trees per hardware module
- `D:\ov_build\out\bin\intel64\Release\` — Unified runtime `.dll` / `.pyd` / `plugins.xml` output (`OUTPUT_ROOT`)
- `D:\ov_build\temp` — Downloaded build dependencies (`OV_TEMP`)
- `D:\ov_build\tmp` — MSVC compiler/linker scratch (`TEMP` / `TMP`)
- `D:\ov_build\sccache` — Shared `sccache` compiler cache (capped at `20 GiB`)
