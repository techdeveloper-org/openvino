# OpenVINO Core Platform (`src/`)

`src/` contains the shared OpenVINO runtime, IR, model frontends, language bindings, and lightweight meta-plugins. Hardware-specific plugins (`cpu`, `gpu`, `npu`) live separately under [`../modules/`](../modules/README.md).

| Subdirectory | Responsibility |
| :--- | :--- |
| `core/` | Graph IR (`ov::Model`), operators, shape inference, reference kernels, `dev_api` |
| `common/` | Shared internal libraries (`transformations`, `snippets`, `low_precision_transformations`, `util`, `itt`, `zero_loader`) |
| `inference/` | Runtime & dynamic plugin loader (`ov::Core`, `ov::CompiledModel`, `plugins.xml`, `dev_api`) |
| `frontends/` | Model importers (`onnx`, `pytorch`, `tensorflow`, `tensorflow_lite`, `paddle`, `jax`, `gguf`, `ir`) |
| `bindings/` | Language bindings (`python`, `c`, `js`) |
| `plugins/` | Lightweight meta/routing plugins (`auto`, `auto_batch`, `hetero`, `proxy`, `template`) |
| `tests/` | Shared functional test infrastructure & `ov_helpers` |

## Building Core Only

```powershell
.\scripts\build_component.ps1 -Component core
```

This generates `D:\ov_build\core\OpenVINODeveloperPackageConfig.cmake` and outputs `openvino.dll` + frontends + Python bindings to `D:\ov_build\out\bin\intel64\Release\`.
