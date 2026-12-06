# Third-Party Licenses & Attribution Notice

`PreplayWM` v1 code (this repository) and our four trained `BlockLatentIDM` checkpoints (`hf_model`) are released under the **MIT License**.
Our newly created `PreplayWM-OOD` numerical task specifications and audit manifests (`hf_dataset`) are released under **CC-BY-4.0**.

**Zero Third-Party Code, Weights, or Raw Datasets Are Bundled Here:**
We do **not** redistribute any upstream pretrained checkpoints (`quentinll/lewm-*`, `INTACT-JEPA/INTACT`), external repositories, or raw HDF5 video archives. Users install dependencies via `pip` and download official upstream checkpoints directly from their original authors under their respective licenses below.

| Component / Dependency | Upstream Project | License | How Used by PreplayWM v1 |
| :--- | :--- | :--- | :--- |
| `le-wm` & `quentinll/lewm-{tworooms,reacher,pusht,cube}` | Maes et al. (2026) | **MIT** | External runtime download (frozen pretrained world models) |
| `INTACT-JEPA` | Sun et al. (2026) | **MIT** | Optional reference baseline (external download) |
| `stable-worldmodel` & `stable-pretraining` | Galilai-group / Meta | **MIT** | Runtime environment & ViT utilities (`pip` dependency) |
| `ogbench` | Park et al. (2024) | **MIT** | Runtime 3D `OGBCube-v0` environment (`pip` dependency) |
| `gymnasium` & `pymunk` | Farama / Pymunk | **MIT** | Runtime Gym API & 2D Push-T physics (`pip` dependency) |
| `dm-control` & `mujoco` | Google DeepMind | **Apache-2.0** | Runtime MuJoCo physics for `Reacher` & `OGBCube` (`pip` dependency) |
| `transformers` & `timm` | HuggingFace | **Apache-2.0** | Runtime ViT architecture (`pip` dependency) |
| `torch` | PyTorch / Meta | **BSD-3-Clause** | Runtime deep learning framework (`pip` dependency) |
| `pygame` | Pygame Community | **LGPL-2.1** | Transitive `pip` dependency of `stable-worldmodel` for 2D rendering — **never statically bundled or modified** |

> **Note on `quentinll/lewm-reacher`:** The upstream HuggingFace repo for `lewm-reacher` inherits the `le-wm` repository's MIT License, while its underlying MuJoCo/DMControl simulator is Apache-2.0. Always respect upstream license notices when downloading external weights.
