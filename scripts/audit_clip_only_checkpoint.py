#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path

import torch


ALLOWED_PREFIXES = ("interactive4d.point_clip_projection.",)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Verify that CLIP-only training changed only the point projection head."
    )
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    args = parser.parse_args()

    before = torch.load(args.before, map_location="cpu")
    after = torch.load(args.after, map_location="cpu")
    before_state = before.get("state_dict", before)
    after_state = after.get("state_dict", after)
    common_keys = sorted(set(before_state) & set(after_state))
    changed = []
    forbidden = []
    for key in common_keys:
        if torch.equal(before_state[key], after_state[key]):
            continue
        changed.append(key)
        if not key.startswith(ALLOWED_PREFIXES):
            forbidden.append(key)

    if forbidden:
        raise RuntimeError(
            f"CLIP-only training changed frozen tensors: {forbidden[:20]}"
        )
    if not changed:
        raise RuntimeError("CLIP-only training did not update the point projection head.")

    print(
        json.dumps(
            {
                "status": "passed",
                "before": str(Path(args.before).resolve()),
                "after": str(Path(args.after).resolve()),
                "before_sha256": sha256(args.before),
                "after_sha256": sha256(args.after),
                "after_epoch": after.get("epoch"),
                "after_global_step": after.get("global_step"),
                "common_tensors": len(common_keys),
                "changed_tensors": changed,
                "frozen_tensor_changes": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
