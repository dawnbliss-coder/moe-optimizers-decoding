"""Uploads all trained checkpoints under a directory (one subfolder per
run, each containing a final.pt) to a single public HuggingFace model
repo, one HF subfolder per run. Generic across parts -- used for both
Part 1's 5 FFN-variant checkpoints and Part 2's 4 optimizer checkpoints.

Requires being logged in already (`uv run hf auth login`).

Usage:
    uv run python -m src.upload_checkpoints \\
        --repo-id <hf-username>/anlp-a2-part1-moe --checkpoint-dir checkpoints/part1
    uv run python -m src.upload_checkpoints \\
        --repo-id <hf-username>/anlp-a2-part2-optimizers --checkpoint-dir checkpoints/part2
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload trained checkpoints to a public HF model repo")
    parser.add_argument("--repo-id", type=str, required=True, help="e.g. your-username/anlp-a2-part1-moe")
    parser.add_argument("--checkpoint-dir", type=str, required=True, help="e.g. checkpoints/part1")
    return parser.parse_args()


def main(repo_id: str, checkpoint_dir: str) -> None:
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    ckpt_dir = Path(checkpoint_dir)
    uploaded = []
    for run_dir in sorted(p for p in ckpt_dir.iterdir() if p.is_dir()):
        final_ckpt = run_dir / "final.pt"
        if not final_ckpt.exists():
            print(f"  skipping {run_dir.name}: no final.pt")
            continue
        print(f"  uploading {run_dir.name}/final.pt ...")
        api.upload_file(
            path_or_fileobj=str(final_ckpt),
            path_in_repo=f"{run_dir.name}/final.pt",
            repo_id=repo_id,
            repo_type="model",
        )
        uploaded.append(run_dir.name)

    readme_lines = [
        f"# {repo_id.split('/')[-1]}",
        "",
        "Checkpoints from ANLP Assignment 2. Each subfolder is one run's final",
        "checkpoint (`{\"model_state_dict\": ..., \"config\": ...}`, loadable via",
        "`torch.load`).",
        "",
        "## Runs",
        "",
    ]
    for name in uploaded:
        readme_lines.append(f"- `{name}/final.pt`")
    api.upload_file(
        path_or_fileobj="\n".join(readme_lines).encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )

    print(f"\nUploaded {len(uploaded)} checkpoints to https://huggingface.co/{repo_id}")
    for name in uploaded:
        print(f"  https://huggingface.co/{repo_id}/blob/main/{name}/final.pt")


if __name__ == "__main__":
    args = parse_args()
    main(args.repo_id, args.checkpoint_dir)
