"""Download official upstream frozen LeWM & INTACT weights + PreplayWM v1 checkpoints & 13-suite benchmark."""
from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="./data")
    ap.add_argument("--model_repo", type=str, default="Zihan-Zoe/preplaywm-v1")
    ap.add_argument("--dataset_repo", type=str, default="Zihan-Zoe/PreplayWM-OOD")
    ap.add_argument("--skip_upstream", action="store_true", help="Skip downloading official LeWM & INTACT checkpoints")
    ap.add_argument("--skip_intact", action="store_true", help="Skip downloading official INTACT-JEPA checkpoints")
    args = ap.parse_args()
    out = Path(args.out_dir)

    if not args.skip_upstream:
        for env_name, repo in [
            ("tworooms", "quentinll/lewm-tworooms"),
            ("reacher", "quentinll/lewm-reacher"),
            ("pusht", "quentinll/lewm-pusht"),
            ("cube", "quentinll/lewm-cube"),
        ]:
            print(f"[Upstream MIT] Downloading {repo}...")
            snapshot_download(repo, repo_type="model", local_dir=str(out / f"lewm_{env_name}"))

        if not args.skip_intact:
            print("[Upstream MIT] Downloading INTACT-JEPA/INTACT (task-specific E1 checkpoints)...")
            snapshot_download(
                "INTACT-JEPA/INTACT",
                repo_type="model",
                allow_patterns=[
                    "INTACT/intact_goal_*_s3072_p77_v1/*",
                    "checkpoints/intact_goal_*_s3072_p77_v1/*",
                ],
                local_dir=str(out / "intact_ckpts"),
            )

    print(f"[PreplayWM v1 Model MIT] Downloading {args.model_repo}...")
    snapshot_download(args.model_repo, repo_type="model", local_dir=str(out / "preplaywm_v1_model"))
    print(f"[PreplayWM-OOD Dataset CC-BY-4.0] Downloading {args.dataset_repo}...")
    snapshot_download(args.dataset_repo, repo_type="dataset", local_dir=str(out / "PreplayWM-OOD"))
    print("All v1 assets downloaded!")


if __name__ == "__main__":
    main()
