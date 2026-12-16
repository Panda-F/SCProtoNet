#!/usr/bin/env python3
"""Export SCProtoNet checkpoint and upload weights + Model Card to Hugging Face Hub."""

from __future__ import annotations

import argparse

from scprotonet.config import SCProtoNetConfig
from scprotonet.utils.hub import export_for_hub, upload_folder_to_hub


def main() -> None:
    p = argparse.ArgumentParser(description="Upload SCProtoNet weights to Hugging Face Hub")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to trained .pth checkpoint.")
    p.add_argument("--config", type=str, default="configs/scprotonet_swin_t_coco.yaml")
    p.add_argument("--repo-id", type=str, default="Arkanaa/SCProtoNet")
    p.add_argument("--weight-stem", type=str, default="scprotonet_swin_t_coco")
    p.add_argument("--export-dir", type=str, default="dist/hf_hub")
    p.add_argument("--token", type=str, default=None, help="Optional HF write token (or use `hf auth login`).")
    p.add_argument("--private", action="store_true")
    p.add_argument("--export-only", action="store_true", help="Only export files locally without uploading.")
    args = p.parse_args()

    cfg = SCProtoNetConfig.from_yaml(args.config)
    export_dir = export_for_hub(
        checkpoint_path=args.checkpoint,
        cfg=cfg,
        export_dir=args.export_dir,
        repo_id=args.repo_id,
        weight_stem=args.weight_stem,
    )
    print(f"[ok] Exported HF Hub bundle -> {export_dir}")

    if not args.export_only:
        url = upload_folder_to_hub(export_dir, repo_id=args.repo_id, token=args.token, private=args.private)
        print(f"[ok] Uploaded to Hugging Face Hub: {url}")


if __name__ == "__main__":
    main()
