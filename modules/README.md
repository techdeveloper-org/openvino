# Hardware Modules (`modules/`)

Each directory under `modules/` is a **self-contained hardware plugin** that compiles and links independently against `D:\ov_build\core` via `find_package(OpenVINODeveloperPackage REQUIRED)`.

| Module | Target Output | Build Tree | Preset |
| :--- | :--- | :--- | :--- |
| [`cpu/`](./cpu) | `openvino_intel_cpu_plugin.dll` | `D:\ov_build\cpu` | `cpu` |
| [`gpu/`](./gpu) | `openvino_intel_gpu_plugin.dll` | `D:\ov_build\gpu` | `gpu` |
| [`npu/`](./npu) | `openvino_intel_npu_plugin.dll` | `D:\ov_build\npu` | `npu` |

## Building a Single Module Incrementally

```powershell
# Only recompiles changed files in the selected module (never touches core or other modules):
.\scripts\build_component.ps1 -Component gpu
.\scripts\build_component.ps1 -Component npu
.\scripts\build_component.ps1 -Component cpu
```

## Module Rules
1. Never reference `${CMAKE_HOME_DIRECTORY}` inside `modules/*`; always use `${OpenVINO_SOURCE_DIR}` (for core repo paths) or `${CMAKE_CURRENT_SOURCE_DIR}` / module-local `*_SOURCE_DIR`.
2. Never add cross-module CMake dependencies between `cpu`, `gpu`, and `npu`; all shared contracts live in `src/inference/dev_api` and `src/core/dev_api`.
3. Keep `if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)` standalone guards intact at the top of each module's `CMakeLists.txt`.
