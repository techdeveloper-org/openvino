# Modular Python Packages (`packages/`)

`packages/` provides independent Python wheel entrypoints so you can build and distribute **only the component you modified** instead of rebuilding a monolithic wheel.

| Package | Source | Contents |
| :--- | :--- | :--- |
| [`openvino-core/`](./openvino-core) | `src/` (`OV_PLUGINS=none`) | Core runtime, frontends, Python bindings |
| [`openvino-cpu/`](./openvino-cpu) | `modules/cpu` | `openvino_intel_cpu_plugin.dll` + CPU runtime libs |
| [`openvino-gpu/`](./openvino-gpu) | `modules/gpu` | `openvino_intel_gpu_plugin.dll` + OpenCL libs |
| [`openvino-npu/`](./openvino-npu) | `modules/npu` | `openvino_intel_npu_plugin.dll` + NPU compiler libs |

## Building Standalone Wheels

```powershell
# Build only the GPU plugin wheel incrementally:
pip wheel --no-build-isolation --no-deps .\packages\openvino-gpu -w D:\ov_build\wheels

# Build only the NPU plugin wheel incrementally:
pip wheel --no-build-isolation --no-deps .\packages\openvino-npu -w D:\ov_build\wheels
```

All shared wheel packaging logic lives in [`_plugin_pkg.py`](./_plugin_pkg.py).
