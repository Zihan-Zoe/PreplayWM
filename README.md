# PREPLAY: Don't Shoot from One End — A Preplay Planner for Frozen JEPA World Models

**Zihan Jin, Shawn Li, Yuehan Qin, Defu Cao, Yue Zhao**  
University of Southern California

[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](docs/paper.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-1f5aa6.svg)](https://zihan-zoe.github.io/PreplayWM/)
[![HF Model](https://img.shields.io/badge/HF%20Model-6%20MB-ff9d00.svg)](https://huggingface.co/Zihan-Zoe/preplaywm-v1)
[![HF Dataset](https://img.shields.io/badge/HF%20Dataset-13%20Suites-009688.svg)](https://huggingface.co/datasets/Zihan-Zoe/PreplayWM-OOD)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Preprint PDF:** [Download `docs/paper.pdf`](docs/paper.pdf) &nbsp;|&nbsp; **HF Model:** [`Zihan-Zoe/preplaywm-v1`](https://huggingface.co/Zihan-Zoe/preplaywm-v1) &nbsp;|&nbsp; **HF Benchmark:** [`Zihan-Zoe/PreplayWM-OOD`](https://huggingface.co/datasets/Zihan-Zoe/PreplayWM-OOD)

![PREPLAY 4-Env Comparison](docs/media/gif_teaser_4env_grid.gif)

**PREPLAY** is a plug-and-play boundary-value planner and zero-label OOD replanning engine for **100% frozen pretrained JEPA visual world models** (`LeWM` & `INTACT`). Unified by a single dimensionless feasibility score $c(z_i, z_j) = \lVert \Phi(z_i, \mathrm{clip}(g_\psi(z_i, z_j))) - z_j \rVert_2^2 / \bar{\delta}^2$ without changing a single world-model weight:

1. **Zero-Backprop On-Manifold BVP + Cycle-Consistent IDM (`P = 0` default)** lifts 4/4 hard long-horizon benchmarks (`TwoRoom`, `Reacher`, `Push-T`, **3D UR5e `Cube`**) from **`7.5%` (`LeWM+CEM`) → `85.0%`** (**`94% / 100% / 54% / 92%`**, **`1,434×` fewer world-model calls**, `40–240 ms`), and transfers unchanged onto frozen **`INTACT`** world models (`25.0% → 66.5%`, `42` calls/plan, `104 ms`).
2. **Coupled Zero-Label Online Surprise Replanning (`err_q99`)** unlocks emergent obstacle detouring under the same `P = 0` configuration (`TwoRoom` invisible wall `2%→66%` / `-68%` contacts, `TwoRoom` compound doorway+glass `0%→42%` / `-49%` contacts, `Reacher` invisible arc `0%→46%` / `-83%` contacts, `Reacher 2× damping 52%→60%`, `Push-T` invisible bar `-64%` contacts, `Cube 2.5× mass 90%` unchanged).
3. **13 Audited Test Suites (`<1 MB`)**: 650 held-out long-horizon and OOD tasks across all four environments (no 250 GB HDF5 download required).

### Summary of Results (Frozen `LeWM` & `INTACT`, Unified `P = 0`)

![Summary of Results on Frozen World Models](docs/media/teaser_4env_summary.png)

![All Nine OOD Suites Summary](docs/media/p1_ood_barchart_9suites.png)

![Getting Around Invisible Obstacles](docs/media/p1_ood_trajs_4env_p0.png)

---

## Quickstart

```bash
# 1. Install preplaywm in editable mode (see pyproject.toml)
pip install -e .

# 2. Install upstream benchmark environments (external dependencies)
pip install stable-worldmodel ogbench

# 3. Download official frozen LeWM & INTACT weights + PREPLAY IDMs (6 MB) + 13 suites (<1 MB)
python scripts/download_v1_assets.py --model_repo Zihan-Zoe/preplaywm-v1 --dataset_repo Zihan-Zoe/PreplayWM-OOD

# 4. Verify 0/50 multi-body overlap & non-degeneracy audit on all 13 suites (650 tasks)
python -m preplaywm.ood_wrappers --audit_dir ./data/PreplayWM-OOD/suites
```

```python
from preplaywm import get_recommended_polish_steps, solve_on_manifold_bvp

# Returns 10 for "pusht_1a_official", 6 for "pusht_2c_ood_2x_mass", and 0 for all other suites
p_steps = get_recommended_polish_steps(suite_name)
actions, info = solve_on_manifold_bvp(
    step_fn, rollout_fn, idm, z0, z_goal, horizon, delta_bar, a_min, a_max, bvp_graph,
    polish_steps=p_steps,
)
```

---

## Parameter Guide: What Is Fixed vs. What May Need Tuning

To make PREPLAY easy to deploy on new environments, all parameters are grouped below by **whether they are automatic, robust (keep fixed), or may benefit from task-specific adjustment**:

| Category | Parameter | Default | Need to Tune? | Physical Role & Tuning Advice |
|---|---|---:|---|---|
| **1. Automatic Data Stats** | `delta_bar` ($\bar{\delta}$) | auto | **Never** | Median 1-step latent displacement ($\mathrm{median}\,\lVert z_{t+1}-z_t \rVert_2$); normalizes all distances/errors across models and dimensions. |
| | `[a_min, a_max]` | auto | **Never** | Per-dim `0.5% / 99.5%` quantiles of training action blocks; prevents out-of-distribution action extrapolation. |
| | `err_q99` | auto | **Never** | 99th percentile of held-out 1-step prediction error $e_t$; automatically calibrates surprise sensitivity to each world model. |
| **2. Robust Engineering Budgets** | `k_nn`, `radius_mult` | `16`, `3.0 δ̄` | **No** | Offline bridge-search budget; larger values only add minor build time with negligible SR change. |
| | `k_end`, `anchor_cost` | `12`, `3.0` | **No** | Endpoint attachment candidates and cost weight (`3c`); insensitive across 2D–3D tasks. |
| | `dijkstra_limit`, `max_lookahead` | `30.0`, `6` | **No** | Search & greedy shortcut window caps; keep online NFE around ~50. |
| | `edge_penalty`, `min_intended`, `cos_thresh` | `80.0`, `0.20 δ̄`, `0.30` | **No** | OOD graph-editing guards (`80.0` acts as soft infinity; `0.20 δ̄` filters stationary noise; `0.30` blocks forward push edges). |
| | IDM loss weights | `0.5 / 1.0 / 0.15 / 1.0` | **No** | Shared across all 8 frozen models (`LeWM` & `INTACT`). |
| **3. Core Physics Thresholds** | **`cyc_thresh`** (Eq. 3) | **`0.25`** | **Rarely** | 1-step kinematic/dynamic reachability boundary ($\sqrt{0.25} = 0.5\,\bar{\delta}$). Real steps score `0.015–0.065` vs. random `1.08–14.06`, leaving a wide insensitive margin; only adjust if a new world model is unusually noisy. |
| | **`stall_ratio`** (Eq. 4) | **`0.50`** | **Rarely** | Separates rigid obstacle collisions (`actual < 0.5 * intended`) from heavier mass/damping slowdowns (`0.6–0.8×`). Raise slightly (e.g. `0.65–0.75`) only if an environment has purely glancing wall slides and no mass/damping shift. |
| **4. Task-Specific Precision Knob** | **`polish_steps` (`P`)** | **`0`** *(see presets below)* | **Optional** | Number of Adam refinement steps through the frozen predictor (`lr = 0.12`). **Keep `P = 0` by default** for fastest runtime and highest average SR. |

### Why Default Presets Use `P = 10` on Push-T 1A and `P = 6` on Push-T 2C Instead of `P = 0`

Our core solver defaults to **`polish_steps = 0`** (zero world-model backpropagation), which is **5–8× faster** and achieves the highest average SR on long-horizon detours (`85.0%` on `LeWM`, `66.5%` on `INTACT`), navigation, Reacher, and 3D Cube (`100%` on Cube 1A, `92%` on Cube 1B, `90%` on Cube `2.5×` mass).

However, in `RECOMMENDED_POLISH_STEPS` (`preplaywm.get_recommended_polish_steps(suite_name)`), two Push-T contact-alignment suites intentionally keep gradient refinement enabled:
- **`pusht_1a_official` → `P = 10`** (`92.0%` SR / `23.1 px` vs. `82.0%` / `33.8 px` at `P = 0`)
- **`pusht_2c_ood_2x_mass` → `P = 6`** (`56.0%` SR vs. `50.0%` at `P = 0`)

**Reason:** Push-T success requires tightly aligning **four continuous coordinates simultaneously** (pusher XY, T-block XY, and T-block orientation `< 20°`) through non-smooth pushing contact. On short-horizon (`1A`) and heavier-block (`2C`) Push-T tasks, a few terminal gradient refinement steps tighten the final contact alignment by ~10 px, whereas all long-horizon detour, navigation, Reacher, and 3D Cube tasks work best at `P = 0`.

---

## License & Third-Party Notice
- Our code is **MIT Licensed** ([`LICENSE`](LICENSE)).
- Our 13 test suites are **CC-BY-4.0**.
- Zero third-party weights, source code, or raw datasets are bundled; see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

## Citation (BibTeX)
```bibtex
@misc{jin2026preplay,
  title  = {Don't Shoot from One End: A Preplay Planner for Frozen {JEPA} World Models},
  author = {Jin, Zihan and Li, Shawn and Qin, Yuehan and Cao, Defu and Zhao, Yue},
  year   = {2026},
  note   = {Preprint},
  url    = {https://zihan-zoe.github.io/PreplayWM/}
}
```
