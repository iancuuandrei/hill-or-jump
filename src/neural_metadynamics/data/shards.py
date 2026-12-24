"""Immutable SHA-256 dataset shard serialization and optional HuggingFace Hub sync."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from neural_metadynamics.data.generate import TrajectoryDataset
from neural_metadynamics.envs.scene import Scene2D

SHARD_SCHEMA_VERSION = 2


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_dataset_shard(
    ds: TrajectoryDataset,
    out_dir: Path,
    *,
    split_name: str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically write a TrajectoryDataset to contiguous .npz + scene metadata + SHA-256 manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_tmp = out_dir / f".{split_name}.tmp.npz"
    npz_path = out_dir / f"{split_name}.npz"
    scenes_path = out_dir / f"{split_name}_scenes.json"
    manifest_path = out_dir / f"{split_name}_manifest.json"

    np.savez(
        npz_tmp,
        row_to_root_idx=ds.row_to_root_idx,
        canonical_obstacles=ds.canonical_obstacles,
        obstacle_masks=ds.obstacle_masks,
        clean_z=ds.clean_z,
        negative_z=ds.negative_z,
        neg_valid_mask=ds.neg_valid_mask,
    )
    os.replace(npz_tmp, npz_path)

    scene_records = [
        {
            "scene_id": sc.scene_id,
            "scene_group_id": sc.scene_group_id,
            "family": sc.family,
            "split": sc.split,
            "start": sc.start.tolist(),
            "goal": sc.goal.tolist(),
            "obstacles": sc.obstacles.tolist(),
            "bounds": sc.bounds.tolist(),
            "robot_radius": sc.robot_radius,
            "twin_partner_id": sc.twin_partner_id,
            "canonical_rotation_rad": sc.canonical_rotation_rad,
        }
        for sc in ds.scenes
    ]
    scenes_tmp = out_dir / f".{split_name}_scenes.tmp.json"
    scenes_tmp.write_text(json.dumps(scene_records), encoding="utf-8")
    os.replace(scenes_tmp, scenes_path)

    manifest = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "split": split_name,
        "attempted_scenes": ds.attempted_scenes,
        "accepted_scenes": ds.accepted_scenes,
        "num_examples": int(ds.clean_z.shape[0]),
        "k_waypoints": int(ds.clean_z.shape[1]),
        "num_negatives": int(ds.negative_z.shape[1]),
        "verified_negative_rate": float(ds.neg_valid_mask.mean()) if ds.neg_valid_mask.size > 0 else 1.0,
        "npz_sha256": _sha256_file(npz_path),
        "scenes_sha256": _sha256_file(scenes_path),
        "metadata": metadata or {},
    }
    man_tmp = out_dir / f".{split_name}_manifest.tmp.json"
    man_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(man_tmp, manifest_path)
    return manifest_path


def load_dataset_shard(shard_dir: Path, split_name: str, *, verify_hash: bool = True) -> TrajectoryDataset:
    """Load an immutable TrajectoryDataset shard and optionally verify its SHA-256 checksums."""
    manifest_path = shard_dir / f"{split_name}_manifest.json"
    npz_path = shard_dir / f"{split_name}.npz"
    scenes_path = shard_dir / f"{split_name}_scenes.json"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if verify_hash:
        if _sha256_file(npz_path) != manifest["npz_sha256"]:
            raise ValueError(f"Corrupted shard checksum: {npz_path}")
        if _sha256_file(scenes_path) != manifest["scenes_sha256"]:
            raise ValueError(f"Corrupted scene JSON checksum: {scenes_path}")

    raw_scenes = json.loads(scenes_path.read_text(encoding="utf-8"))
    scenes = [
        Scene2D(
            scene_id=int(r["scene_id"]),
            scene_group_id=int(r["scene_group_id"]),
            family=str(r["family"]),
            split=str(r["split"]),
            start=np.asarray(r["start"], dtype=np.float64),
            goal=np.asarray(r["goal"], dtype=np.float64),
            obstacles=np.asarray(r["obstacles"], dtype=np.float64),
            bounds=np.asarray(r["bounds"], dtype=np.float64),
            robot_radius=float(r["robot_radius"]),
            twin_partner_id=r["twin_partner_id"],
            canonical_rotation_rad=float(r["canonical_rotation_rad"]),
        )
        for r in raw_scenes
    ]
    data = np.load(npz_path)
    return TrajectoryDataset(
        scenes=scenes,
        row_to_root_idx=data["row_to_root_idx"],
        canonical_obstacles=data["canonical_obstacles"],
        obstacle_masks=data["obstacle_masks"],
        clean_z=data["clean_z"],
        negative_z=data["negative_z"],
        neg_valid_mask=data["neg_valid_mask"],
        attempted_scenes=int(manifest["attempted_scenes"]),
        accepted_scenes=int(manifest["accepted_scenes"]),
    )


def download_hf_dataset_shards(
    repo_id: str,
    local_dir: Path,
    *,
    revision: str | None = None,
    allow_patterns: list[str] | None = None,
) -> Path:
    """Download revision-pinned dataset shards from Hugging Face Hub."""
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
    )
    return Path(path)


def upload_hf_dataset_shards(
    local_dir: Path,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
) -> str:
    """Upload generated SHA-256 dataset shards to Hugging Face Hub for instant Colab reuse."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=private)
    commit_info = api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="dataset",
    )
    return str(getattr(commit_info, "commit_url", repo_id))
