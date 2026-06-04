#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Prepare a front-only (single camera) multiview dataset for fine-tuning with HD Map control.

Supports two modes:

  --from-synthetic <path>
      Extract training data from the Cosmos-Drive-Dreams `cosmos_synthetic/single_view/`
      folder. Supports partial downloads -- only download 1-2 parts of generation.tar.gz
      (~43-86 GB) instead of the full 714 GB to get enough data for fine-tuning.

  --from-rdshq <path>
      Generate HD Map control videos from raw RDS-HQ annotations (pose, 3D objects, etc.)
      using `scripts/generate_control_videos.py`. NOTE: this mode only produces control
      videos; it does NOT produce RGB ground-truth.

Optional flags:

  --download
      Automatically downloads only the minimal required files from HuggingFace
      (caption.tar.gz + hdmap.tar.gz + enough generation.tar.gz parts for your --num_clips).

  --rerender-controls --rdshq-dir <path>
      Re-render HD Map control videos from RDS-HQ annotations using the reference
      rendering style (gradient-shaded 3D cuboids) instead of using the pre-rendered
      hdmap.tar.gz. This produces controls that match the style the pre-trained model
      was trained on. Requires OpenGL (headless EGL works on DGX Spark).

Output structure (matches MultiviewTransferDataset expectations):
    <output_dir>/
    ├── videos/
    │   └── ftheta_camera_front_wide_120fov/
    │       └── <clip_name>.mp4
    ├── captions/
    │   └── ftheta_camera_front_wide_120fov/
    │       └── <clip_name>.json
    └── control_input_hdmap_bbox/
        └── ftheta_camera_front_wide_120fov/
            └── <clip_name>.mp4

Usage examples:

    # Auto-download only what's needed (~50 GB for 2000 clips) and prepare:
    python scripts/prepare_front_only_dataset.py \\
        --from-synthetic assets/rdshq-data/cosmos_synthetic/single_view \\
        --output_dir datasets/front_only_hdmap \\
        --num_clips 2000 \\
        --download

    # From already-downloaded synthetic data (partial or full):
    python scripts/prepare_front_only_dataset.py \\
        --from-synthetic assets/rdshq-data/cosmos_synthetic/single_view \\
        --output_dir datasets/front_only_hdmap \\
        --num_clips 2000

    # Re-render controls in reference style (recommended for best fine-tuning quality):
    python scripts/prepare_front_only_dataset.py \\
        --from-synthetic assets/rdshq-data/cosmos_synthetic/single_view \\
        --output_dir datasets/front_only_hdmap \\
        --num_clips 2000 \\
        --rerender-controls --rdshq-dir assets/rdshq-data

    # With weather filter:
    python scripts/prepare_front_only_dataset.py \\
        --from-synthetic assets/rdshq-data/cosmos_synthetic/single_view \\
        --output_dir datasets/front_only_hdmap \\
        --num_clips 2000 \\
        --weather Night,Rainy,Sunny

    # Generate controls from RDS-HQ annotations:
    python scripts/prepare_front_only_dataset.py \\
        --from-rdshq assets/rdshq-data \\
        --output_dir datasets/front_only_hdmap \\
        --num_clips 500
"""

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Optional


FRONT_CAMERA_COLON = "camera:front:wide:120fov"
FRONT_CAMERA_FOLDER = "ftheta_camera_front_wide_120fov"
FRONT_CAMERA_RENDER_NAME = "camera_front_wide_120fov"

ALL_WEATHERS = ["Foggy", "Golden_hour", "Morning", "Night", "Rainy", "Snowy", "Sunny"]

SYNTHETIC_CLIP_FRAMES = 121

HF_DATASET_REPO = "nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams"
SYNTHETIC_SUBDIR = "cosmos_synthetic/single_view"
ESTIMATED_VIDEOS_PER_PART = 4800  # ~43GB / ~9MB avg compressed video


# ---------------------------------------------------------------------------
# Streaming multi-part reader
# ---------------------------------------------------------------------------

class MultiPartReader:
    """Reads multiple sequential file parts as a single contiguous byte stream.

    This allows Python's tarfile module to stream-extract from a partial
    multipart tar.gz without needing to join all parts into a single file first.
    """

    def __init__(self, paths: list[Path]):
        self.paths = sorted(paths)
        self._file_idx = 0
        self._current = open(self.paths[0], "rb")

    def read(self, size: int = -1) -> bytes:
        if size == -1:
            chunks = []
            while self._file_idx < len(self.paths):
                data = self._current.read()
                if data:
                    chunks.append(data)
                self._current.close()
                self._file_idx += 1
                if self._file_idx < len(self.paths):
                    self._current = open(self.paths[self._file_idx], "rb")
            return b"".join(chunks)

        buf = bytearray()
        remaining = size
        while remaining > 0 and self._file_idx < len(self.paths):
            chunk = self._current.read(remaining)
            if chunk:
                buf.extend(chunk)
                remaining -= len(chunk)
            else:
                self._current.close()
                self._file_idx += 1
                if self._file_idx < len(self.paths):
                    self._current = open(self.paths[self._file_idx], "rb")
                else:
                    break
        return bytes(buf)

    def readinto(self, b):
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    @property
    def readable(self):
        return True

    def seekable(self):
        return False

    def close(self):
        if hasattr(self, "_current") and self._current and not self._current.closed:
            self._current.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def stream_extract_from_parts(
    parts: list[Path],
    output_dir: Path,
    max_files: int,
    suffix_filter: str = ".mp4",
) -> dict[str, Path]:
    """Stream-extract files from multipart tar.gz, stopping early when target reached.

    Works with partial downloads -- extracts as many complete entries as possible
    from whatever parts are available.

    Returns dict mapping filename stem to extracted path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted = {}

    reader = MultiPartReader(parts)
    try:
        with tarfile.open(fileobj=reader, mode="r|gz") as tf:
            for member in tf:
                if len(extracted) >= max_files:
                    break
                if not member.isfile():
                    continue
                if suffix_filter and not member.name.endswith(suffix_filter):
                    continue
                tf.extract(member, output_dir, set_attrs=False)
                fpath = output_dir / member.name
                extracted[fpath.stem] = fpath
    except (EOFError, tarfile.ReadError, OSError):
        # Expected when reading from partial data -- we got what we could
        pass
    finally:
        reader.close()

    return extracted


# ---------------------------------------------------------------------------
# Video utilities
# ---------------------------------------------------------------------------


def normalize_video_fps(input_path: Path, output_path: Path, target_fps: float = 24.0) -> bool:
    """Rewrite video container to set FPS metadata without re-encoding.

    Uses `ffmpeg -r <fps> -i input -c copy output` which only rewrites timestamps.
    Returns True if successful, False if ffmpeg unavailable (falls back to plain copy).
    """
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-r", str(target_fps),
                "-i", str(input_path),
                "-c", "copy",
                str(output_path),
            ],
            check=True,
            capture_output=True,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def extract_chunk_from_video(
    input_path: Path,
    output_path: Path,
    chunk_id: int,
    chunk_frames: int = 121,
    target_fps: float = 24.0,
) -> bool:
    """Extract a specific chunk of frames from a video and write at target FPS.

    Uses ffmpeg to select frames [chunk_id*chunk_frames, (chunk_id+1)*chunk_frames)
    and re-encode at target_fps. Since HD Map renders are simple colored shapes,
    re-encoding is fast and quality loss is negligible with crf=18.

    Returns True if successful, False otherwise.
    """
    start_frame = chunk_id * chunk_frames
    end_frame = start_frame + chunk_frames - 1
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(input_path),
                "-vf", f"select='between(n\\,{start_frame}\\,{end_frame})',setpts=N/{target_fps}/TB",
                "-r", str(target_fps),
                "-frames:v", str(chunk_frames),
                "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                str(output_path),
            ],
            check=True,
            capture_output=True,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def rerender_clip_controls(
    rdshq_dir: Path,
    clip_id: str,
    render_temp: Path,
) -> Optional[Path]:
    """Render HD Map control video for a clip using generate_control_videos.py.

    Returns path to the rendered full-clip video, or None on failure.
    Caches rendered clips in render_temp to avoid re-rendering the same clip
    for different chunks/weathers.
    """
    clip_render_dir = render_temp / clip_id
    expected_output = clip_render_dir / clip_id / f"{clip_id}.{FRONT_CAMERA_RENDER_NAME}.mp4"

    if expected_output.exists():
        return expected_output

    try:
        result = subprocess.run(
            [
                sys.executable,
                "scripts/generate_control_videos.py",
                "-i", str(rdshq_dir),
                "-o", str(clip_render_dir),
                "--cameras", FRONT_CAMERA_RENDER_NAME,
                "--clip-id", clip_id,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        # Store error for diagnostics
        if not hasattr(rerender_clip_controls, "_error_shown"):
            rerender_clip_controls._error_shown = 0
        rerender_clip_controls._error_shown += 1
        if rerender_clip_controls._error_shown <= 3:
            stderr_snippet = (e.stderr or "")[-500:]
            print(f"    RENDER ERROR (exit code {e.returncode}):")
            if stderr_snippet:
                for line in stderr_snippet.strip().split("\n")[-5:]:
                    print(f"      {line}")
        return None

    if expected_output.exists():
        return expected_output

    # Fall back to glob in case output naming differs
    mp4s = list(clip_render_dir.rglob("*.mp4"))
    if mp4s:
        return mp4s[0]

    # No output produced -- print diagnostic for first occurrence
    if not hasattr(rerender_clip_controls, "_no_output_shown"):
        rerender_clip_controls._no_output_shown = 0
    rerender_clip_controls._no_output_shown += 1
    if rerender_clip_controls._no_output_shown <= 2:
        print(f"    NO OUTPUT: Render completed but no .mp4 found in {clip_render_dir}")
        stdout_snippet = (result.stdout or "")[-300:]
        if stdout_snippet:
            for line in stdout_snippet.strip().split("\n")[-3:]:
                print(f"      {line}")
    return None


# ---------------------------------------------------------------------------
# Clip ID discovery (for --from-rdshq mode)
# ---------------------------------------------------------------------------

def discover_clip_ids_from_rdshq(rdshq_dir: Path, limit: Optional[int] = None) -> list[str]:
    """Discover clip IDs by reading tar filenames from the pose/ directory."""
    pose_dir = rdshq_dir / "pose"
    if not pose_dir.exists():
        print(f"ERROR: pose/ directory not found in {rdshq_dir}")
        print(f"  Available directories: {sorted([d.name for d in rdshq_dir.iterdir() if d.is_dir()])}")
        sys.exit(1)

    tar_files = sorted(pose_dir.glob("*.tar"))
    clip_ids = [t.stem for t in tar_files]
    print(f"  Found {len(clip_ids)} clips in {pose_dir}")

    if limit and limit < len(clip_ids):
        clip_ids = clip_ids[:limit]
        print(f"  Limiting to first {limit} clips")

    return clip_ids


# ---------------------------------------------------------------------------
# Tar extraction helpers
# ---------------------------------------------------------------------------

def extract_tar_gz(tar_path: Path, extract_dir: Path, pattern: Optional[str] = None) -> list[Path]:
    """Extract a tar.gz file to extract_dir.

    If `pattern` is provided, only extract members whose names contain it.
    """
    extract_dir.mkdir(parents=True, exist_ok=True)
    extracted = []

    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            members = tf.getmembers()
            if pattern:
                members = [m for m in members if pattern in m.name]
            tf.extractall(extract_dir, members=members)
            extracted = [extract_dir / m.name for m in members if m.isfile()]
    except tarfile.ReadError:
        with tarfile.open(tar_path, "r:*") as tf:
            members = tf.getmembers()
            if pattern:
                members = [m for m in members if pattern in m.name]
            tf.extractall(extract_dir, members=members)
            extracted = [extract_dir / m.name for m in members if m.isfile()]

    return extracted


# ---------------------------------------------------------------------------
# Selective HuggingFace download
# ---------------------------------------------------------------------------

def download_synthetic_partial(synthetic_dir: Path, num_clips: int, skip_hdmap: bool = False) -> None:
    """Download only the minimal files needed from HuggingFace.

    Downloads: caption.tar.gz + hdmap.tar.gz + enough generation.tar.gz parts.
    If skip_hdmap=True, omits hdmap.tar.gz (when using --rerender-controls).
    """
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    # Estimate how many generation parts we need
    n_parts_needed = max(1, math.ceil(num_clips / ESTIMATED_VIDEOS_PER_PART))
    total_parts = 17  # generation.tar.gz.part-000 through part-016
    n_parts_needed = min(n_parts_needed, total_parts)

    files_to_download = [
        f"{SYNTHETIC_SUBDIR}/caption.tar.gz",
    ]
    if not skip_hdmap:
        files_to_download.append(f"{SYNTHETIC_SUBDIR}/hdmap.tar.gz")
    for i in range(n_parts_needed):
        files_to_download.append(f"{SYNTHETIC_SUBDIR}/generation.tar.gz.part-{i:03d}")

    hdmap_size = 0 if skip_hdmap else 7.2
    total_size_gb = 0.022 + hdmap_size + (n_parts_needed * 43.0)
    print(f"\n[Download] Downloading {len(files_to_download)} files (~{total_size_gb:.0f} GB total):")
    print(f"  - caption.tar.gz (22 MB)")
    if not skip_hdmap:
        print(f"  - hdmap.tar.gz (7.2 GB)")
    else:
        print(f"  - hdmap.tar.gz SKIPPED (using --rerender-controls)")
    print(f"  - generation.tar.gz parts 000-{n_parts_needed-1:03d} ({n_parts_needed} x 43 GB)")
    print(f"  Estimated sufficient for ~{n_parts_needed * ESTIMATED_VIDEOS_PER_PART} RGB videos")
    print()

    # Use huggingface-cli for each file
    for rel_path in files_to_download:
        local_path = synthetic_dir.parent.parent / rel_path.split("/", 1)[-1]
        # Check if already downloaded
        target = synthetic_dir / Path(rel_path).name
        if target.exists():
            print(f"  [skip] {Path(rel_path).name} (already exists)")
            continue

        print(f"  [downloading] {Path(rel_path).name}...")
        try:
            subprocess.run(
                [
                    "huggingface-cli", "download",
                    HF_DATASET_REPO,
                    rel_path,
                    "--repo-type", "dataset",
                    "--local-dir", str(synthetic_dir.parent.parent),
                ],
                check=True,
            )
        except FileNotFoundError:
            print(f"\n  ERROR: 'huggingface-cli' not found. Install it with:")
            print(f"    pip install huggingface_hub[cli]")
            print(f"\n  Or download manually:")
            for f in files_to_download:
                print(f"    huggingface-cli download {HF_DATASET_REPO} {f} --repo-type dataset --local-dir {synthetic_dir.parent.parent}")
            sys.exit(1)
        except subprocess.CalledProcessError as e:
            print(f"\n  ERROR: Download failed for {rel_path}")
            print(f"  You may need to authenticate: huggingface-cli login")
            sys.exit(1)

    print(f"\n  Download complete. Files at: {synthetic_dir}")


def download_rdshq_annotations(rdshq_dir: Path, clip_ids: set[str]) -> None:
    """Download RDS-HQ annotations for specific clip IDs only.

    Downloads just the tar files needed for the given clip IDs across
    all required attribute directories. Much faster than downloading all.
    """
    rdshq_dir.mkdir(parents=True, exist_ok=True)

    required_attrs = ["pose", "all_object_info", "vehicle_pose", "3d_lanes",
                      "3d_road_boundaries", "ftheta_intrinsic"]

    # Determine which clip IDs actually need downloading
    clips_to_download = set()
    for clip_id in clip_ids:
        pose_tar = rdshq_dir / "pose" / f"{clip_id}.tar"
        if not pose_tar.exists():
            clips_to_download.add(clip_id)

    if not clips_to_download:
        print(f"  All {len(clip_ids)} clip annotations already present.")
        return

    print(f"\n[Download] Downloading RDS-HQ annotations for {len(clips_to_download)} clips...")
    print(f"  Attributes: {', '.join(required_attrs)}")
    print(f"  Files: ~{len(clips_to_download) * len(required_attrs)} tar files")

    # Build list of specific files to download
    files_to_download = []
    for clip_id in sorted(clips_to_download):
        for attr in required_attrs:
            files_to_download.append(f"{attr}/{clip_id}.tar")

    # Download in batches via huggingface-cli (accepts multiple file paths)
    batch_size = 50
    for batch_start in range(0, len(files_to_download), batch_size):
        batch = files_to_download[batch_start:batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        total_batches = math.ceil(len(files_to_download) / batch_size)
        print(f"  Downloading batch {batch_num}/{total_batches} ({len(batch)} files)...")

        try:
            subprocess.run(
                [
                    "huggingface-cli", "download",
                    HF_DATASET_REPO,
                    *batch,
                    "--repo-type", "dataset",
                    "--local-dir", str(rdshq_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            print(f"\n  ERROR: 'huggingface-cli' not found. Install it with:")
            print(f"    pip install huggingface_hub[cli]")
            sys.exit(1)
        except subprocess.CalledProcessError as e:
            # Some files may not exist (not all clips have all attributes)
            # This is OK -- rendering will still work with partial data
            if batch_num == 1:
                print(f"    Note: Some annotation files may not exist for all clips (OK)")

    # Verify we got at least pose data
    downloaded_count = sum(1 for c in clips_to_download if (rdshq_dir / "pose" / f"{c}.tar").exists())
    print(f"  Downloaded annotations for {downloaded_count}/{len(clips_to_download)} clips")


# ---------------------------------------------------------------------------
# Main preparation modes
# ---------------------------------------------------------------------------

def prepare_from_synthetic(
    synthetic_dir: Path,
    output_dir: Path,
    num_clips: int,
    weather_filter: Optional[list[str]],
    rerender_controls: bool = False,
    rdshq_dir: Optional[Path] = None,
    download: bool = False,
) -> int:
    """Prepare dataset from cosmos_synthetic/single_view/ tar archives.

    Supports partial downloads: if only some generation.tar.gz parts are present,
    extracts as many videos as possible via streaming.

    If rerender_controls=True, generates HD Map controls from RDS-HQ annotations
    using the reference rendering style (gradient-shaded 3D cuboids) instead of
    using the pre-rendered hdmap.tar.gz.
    """
    print(f"\n=== Mode: --from-synthetic ===")
    print(f"  Source: {synthetic_dir}")
    print(f"  Weather filter: {weather_filter or 'all'}")
    print(f"  Target clips: {num_clips}")
    if rerender_controls:
        print(f"  Re-render controls: YES (from {rdshq_dir})")
        print(f"  Rendering style: v3 gradient-shaded 3D cuboids (reference style)")

    video_out = output_dir / "videos" / FRONT_CAMERA_FOLDER
    caption_out = output_dir / "captions" / FRONT_CAMERA_FOLDER
    control_out = output_dir / "control_input_hdmap_bbox" / FRONT_CAMERA_FOLDER
    video_out.mkdir(parents=True, exist_ok=True)
    caption_out.mkdir(parents=True, exist_ok=True)
    control_out.mkdir(parents=True, exist_ok=True)

    work_dir = Path(tempfile.mkdtemp(prefix="cosmos_prep_"))
    print(f"  Working directory: {work_dir}")

    try:
        # Step 1: Extract captions
        print("\n[Step 1/4] Extracting captions...")
        caption_tar = synthetic_dir / "caption.tar.gz"
        if not caption_tar.exists():
            print(f"  WARNING: {caption_tar} not found, will use default captions")
            caption_texts = {}
        else:
            caption_dir = work_dir / "captions"
            caption_files = extract_tar_gz(caption_tar, caption_dir)
            caption_texts = {}
            for f in caption_files:
                if f.suffix == ".txt":
                    try:
                        caption_texts[f.stem] = f.read_text().strip()
                    except Exception:
                        pass
            print(f"  Extracted {len(caption_texts)} captions")

        # Step 2: Extract generation (RGB) videos via streaming
        print("\n[Step 2/4] Extracting synthetic RGB videos (streaming)...")
        gen_tar = synthetic_dir / "generation.tar.gz"
        if gen_tar.exists():
            gen_parts = [gen_tar]
        else:
            gen_parts = sorted(synthetic_dir.glob("generation.tar.gz.part-*"))
            if not gen_parts:
                print(f"  ERROR: No generation.tar.gz or generation.tar.gz.part-* found in {synthetic_dir}")
                print(f"  Download at least the first part with:")
                print(f"    huggingface-cli download {HF_DATASET_REPO} {SYNTHETIC_SUBDIR}/generation.tar.gz.part-000 --repo-type dataset --local-dir {synthetic_dir.parent.parent}")
                sys.exit(1)

        n_available = len(gen_parts)
        estimated_available = n_available * ESTIMATED_VIDEOS_PER_PART
        print(f"  Found {n_available} generation part(s) (~{estimated_available} videos available)")

        # Use a generous max_files limit to account for weather filtering
        extraction_target = num_clips * 3 if weather_filter else num_clips * 2
        extraction_target = min(extraction_target, estimated_available)

        gen_dir = work_dir / "generation"
        print(f"  Streaming extraction (target: up to {extraction_target} videos)...")
        gen_mp4s = stream_extract_from_parts(gen_parts, gen_dir, extraction_target)
        print(f"  Extracted {len(gen_mp4s)} RGB videos")

        if len(gen_mp4s) == 0:
            print(f"  ERROR: No videos extracted. The tar file may be corrupted.")
            return 0

        # Step 3: Prepare HD Map control source
        render_temp = None
        available_clip_ids = None

        if rerender_controls:
            print("\n[Step 3/4] Preparing HD Map re-rendering from RDS-HQ annotations...")
            print(f"  Style: v3 (gradient-shaded 3D cuboids)")
            hdmap_mp4s = {}
            render_temp = Path(tempfile.mkdtemp(prefix="cosmos_render_"))
            print(f"  Render cache: {render_temp}")

            # Identify which base clip IDs we actually need from extracted RGB videos
            needed_clip_ids = set()
            for gen_name in gen_mp4s.keys():
                parts = gen_name.rsplit("_", 1)
                if len(parts) != 2:
                    continue
                clip_chunk = parts[0]
                chunk_parts = clip_chunk.rsplit("_", 1)
                if len(chunk_parts) == 2 and chunk_parts[1].isdigit():
                    needed_clip_ids.add(chunk_parts[0])
            print(f"  Unique base clip IDs needed from RGB: {len(needed_clip_ids)}")

            # Check which annotations are already available
            rdshq_dir.mkdir(parents=True, exist_ok=True)
            pose_dir = rdshq_dir / "pose"
            if pose_dir.exists():
                available_clip_ids = {t.stem for t in pose_dir.glob("*.tar")}
            else:
                available_clip_ids = set()

            missing_clip_ids = needed_clip_ids - available_clip_ids
            print(f"  Already have annotations: {len(needed_clip_ids) - len(missing_clip_ids)}/{len(needed_clip_ids)}")

            if missing_clip_ids:
                if download:
                    print(f"  Downloading annotations for {len(missing_clip_ids)} missing clips...")
                    download_rdshq_annotations(rdshq_dir, missing_clip_ids)
                    # Refresh available clip IDs
                    if pose_dir.exists():
                        available_clip_ids = {t.stem for t in pose_dir.glob("*.tar")}
                else:
                    print(f"  WARNING: {len(missing_clip_ids)} clips lack annotations. Add --download to auto-fetch.")
                    print(f"  Or download manually:")
                    print(f"    wget -P scripts https://raw.githubusercontent.com/nv-tlabs/Cosmos-Drive-Dreams/main/scripts/download.py")
                    print(f"    python scripts/download.py --odir {rdshq_dir} --file_types hdmap --workers 4")

            print(f"  Available RDS-HQ clips: {len(available_clip_ids)}")
        else:
            print("\n[Step 3/4] Extracting HD Map control videos...")
            hdmap_tar = synthetic_dir / "hdmap.tar.gz"
            if not hdmap_tar.exists():
                print(f"  ERROR: {hdmap_tar} not found")
                print(f"  Download it with:")
                print(f"    huggingface-cli download {HF_DATASET_REPO} {SYNTHETIC_SUBDIR}/hdmap.tar.gz --repo-type dataset --local-dir {synthetic_dir.parent.parent}")
                print(f"  Or use --rerender-controls --rdshq-dir <path> to render from annotations instead.")
                sys.exit(1)
            hdmap_dir = work_dir / "hdmap"
            hdmap_files = extract_tar_gz(hdmap_tar, hdmap_dir)
            hdmap_mp4s = {f.stem: f for f in hdmap_files if f.suffix == ".mp4"}
            print(f"  Extracted {len(hdmap_mp4s)} HD Map control videos")

        # Step 4: Pair RGB + control + caption and organize
        print("\n[Step 4/4] Pairing and organizing clips...")
        print("  (No video splitting -- dataloader handles multi-sample extraction from longer videos)")

        organized_count = 0
        skipped_weather = 0
        skipped_no_control = 0
        render_failures = 0
        render_attempts = 0

        for gen_name in sorted(gen_mp4s.keys()):
            if organized_count >= num_clips:
                break

            gen_path = gen_mp4s[gen_name]

            # Parse the generation filename: {clip_id}_{chunk_id}_{weather}
            parts = gen_name.rsplit("_", 1)
            if len(parts) != 2:
                continue
            clip_chunk = parts[0]  # {clip_id}_{chunk_id}
            weather = parts[1]

            # Apply weather filter
            if weather_filter and weather not in weather_filter:
                skipped_weather += 1
                continue

            # Get control video
            ctrl_dst = control_out / f"{gen_name}.mp4"

            if rerender_controls:
                # Parse base clip_id and chunk_id from clip_chunk
                chunk_parts = clip_chunk.rsplit("_", 1)
                if len(chunk_parts) != 2 or not chunk_parts[1].isdigit():
                    skipped_no_control += 1
                    continue
                base_clip_id = chunk_parts[0]
                chunk_id = int(chunk_parts[1])

                # Check if this clip exists in RDS-HQ annotations
                if base_clip_id not in available_clip_ids:
                    skipped_no_control += 1
                    continue

                # Render the full clip (cached per base_clip_id)
                render_attempts += 1
                if render_attempts % 10 == 1 or render_attempts <= 5:
                    print(f"  [{organized_count}/{num_clips} done] Rendering #{render_attempts}: {base_clip_id[:50]}...")
                rendered_video = rerender_clip_controls(rdshq_dir, base_clip_id, render_temp)
                if rendered_video is None:
                    render_failures += 1
                    if render_failures <= 5:
                        print(f"    WARNING: Render failed for {base_clip_id[:50]}")
                    continue

                # Extract the correct 121-frame chunk and normalize to 24fps
                if not extract_chunk_from_video(rendered_video, ctrl_dst, chunk_id,
                                                chunk_frames=SYNTHETIC_CLIP_FRAMES, target_fps=24.0):
                    # Fallback: try simple FPS normalization of first frames
                    if not normalize_video_fps(rendered_video, ctrl_dst, target_fps=24.0):
                        shutil.copy2(rendered_video, ctrl_dst)
            else:
                # Use pre-rendered hdmap from cosmos_synthetic
                if clip_chunk not in hdmap_mp4s:
                    skipped_no_control += 1
                    continue

                hdmap_path = hdmap_mp4s[clip_chunk]

                # Normalize control video FPS to match RGB (24fps) to avoid
                # dataloader FPS mismatch error. This rewrites container metadata
                # only (no re-encoding), so it's nearly instant.
                if not normalize_video_fps(hdmap_path, ctrl_dst, target_fps=24.0):
                    shutil.copy2(hdmap_path, ctrl_dst)

            # Get caption
            caption_text = caption_texts.get(
                gen_name,
                "A front-facing driving scene captured from a vehicle's front wide-angle camera.",
            )

            # Copy directly -- the dataloader creates multiple 29-frame training
            # samples from each 121-frame video via sliding window
            shutil.copy2(gen_path, video_out / f"{gen_name}.mp4")

            caption_data = {"caption": caption_text}
            with open(caption_out / f"{gen_name}.json", "w") as f:
                json.dump(caption_data, f, indent=2)

            organized_count += 1

        print(f"\n  Results:")
        print(f"    Organized: {organized_count} video pairs (each yields ~4 training samples)")
        print(f"    Skipped (weather filter): {skipped_weather}")
        print(f"    Skipped (no matching control): {skipped_no_control}")
        if rerender_controls:
            print(f"    Render failures: {render_failures}")

        if organized_count < num_clips:
            print(f"\n  NOTE: Only {organized_count}/{num_clips} clips produced.")
            if n_available < 17:
                print(f"  To get more, download additional generation parts:")
                next_part = n_available
                print(f"    huggingface-cli download {HF_DATASET_REPO} {SYNTHETIC_SUBDIR}/generation.tar.gz.part-{next_part:03d} --repo-type dataset --local-dir {synthetic_dir.parent.parent}")

    finally:
        print(f"\n  Cleaning up working directory...")
        shutil.rmtree(work_dir, ignore_errors=True)
        if rerender_controls and render_temp and render_temp.exists():
            print(f"  Cleaning up render cache...")
            shutil.rmtree(render_temp, ignore_errors=True)

    return organized_count


def prepare_from_rdshq(
    rdshq_dir: Path,
    output_dir: Path,
    num_clips: int,
) -> int:
    """Prepare dataset by generating HD Map controls from RDS-HQ annotations.

    This only generates control videos. RGB ground-truth videos must come from
    the cosmos_synthetic download (--file_types synthetic).
    """
    print(f"\n=== Mode: --from-rdshq ===")
    print(f"  Source: {rdshq_dir}")
    print(f"  Target clips: {num_clips}")
    print(f"  NOTE: This mode generates control videos only. For complete training data,")
    print(f"        use --from-synthetic with the cosmos_synthetic download instead.")

    control_out = output_dir / "control_input_hdmap_bbox" / FRONT_CAMERA_FOLDER
    control_out.mkdir(parents=True, exist_ok=True)

    # Discover clip IDs from tar filenames
    print("\n[Step 1/2] Discovering clip IDs...")
    clip_ids = discover_clip_ids_from_rdshq(rdshq_dir, limit=num_clips)

    if not clip_ids:
        print("  ERROR: No clips found")
        return 0

    # Generate control videos
    print(f"\n[Step 2/2] Generating HD Map control videos for {len(clip_ids)} clips...")
    control_temp = output_dir / "_control_render_temp"
    control_temp.mkdir(parents=True, exist_ok=True)

    generated_count = 0
    failed_count = 0

    for i, clip_id in enumerate(clip_ids):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Processing clip {i+1}/{len(clip_ids)}: {clip_id[:40]}...")

        try:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/generate_control_videos.py",
                    "-i", str(rdshq_dir),
                    "-o", str(control_temp / clip_id),
                    "--cameras", FRONT_CAMERA_RENDER_NAME,
                    "--clip-id", clip_id,
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            expected_pattern = str(control_temp / clip_id / "*.mp4")
            generated_files = glob.glob(expected_pattern)
            if generated_files:
                src = Path(generated_files[0])
                shutil.copy2(src, control_out / f"{clip_id}.mp4")
                generated_count += 1
            else:
                failed_count += 1

        except subprocess.CalledProcessError as e:
            failed_count += 1
            if failed_count <= 5:
                print(f"    WARNING: Failed for {clip_id[:40]}: {e.stderr[:100]}")

    shutil.rmtree(control_temp, ignore_errors=True)

    print(f"\n  Results:")
    print(f"    Generated: {generated_count} control videos")
    print(f"    Failed: {failed_count}")
    print(f"\n  Control videos saved to: {control_out}")
    print(f"\n  NEXT STEP: To get paired RGB videos, download synthetic data:")
    print(f"    python scripts/prepare_front_only_dataset.py \\")
    print(f"        --from-synthetic {rdshq_dir}/cosmos_synthetic/single_view \\")
    print(f"        --output_dir {output_dir} --num_clips {num_clips} --download")

    return generated_count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Prepare front-only multiview dataset for HD Map fine-tuning.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-download (~50 GB) and prepare 2000 clips:
  python scripts/prepare_front_only_dataset.py \\
      --from-synthetic assets/rdshq-data/cosmos_synthetic/single_view \\
      --output_dir datasets/front_only_hdmap --num_clips 2000 --download

  # Re-render controls in reference style (recommended for best quality):
  python scripts/prepare_front_only_dataset.py \\
      --from-synthetic assets/rdshq-data/cosmos_synthetic/single_view \\
      --output_dir datasets/front_only_hdmap --num_clips 2000 \\
      --rerender-controls --rdshq-dir assets/rdshq-data

  # From already-downloaded data (partial OK):
  python scripts/prepare_front_only_dataset.py \\
      --from-synthetic assets/rdshq-data/cosmos_synthetic/single_view \\
      --output_dir datasets/front_only_hdmap --num_clips 2000

  # With weather filter:
  python scripts/prepare_front_only_dataset.py \\
      --from-synthetic assets/rdshq-data/cosmos_synthetic/single_view \\
      --output_dir datasets/front_only_hdmap --num_clips 2000 \\
      --weather Night,Rainy,Sunny

  # From RDS-HQ annotations (control-only):
  python scripts/prepare_front_only_dataset.py \\
      --from-rdshq assets/rdshq-data \\
      --output_dir datasets/front_only_hdmap --num_clips 500

Download size estimates (--from-synthetic --download):
  2,000 clips: ~50 GB  (1 generation part + hdmap + caption)
  5,000 clips: ~93 GB  (2 generation parts + hdmap + caption)
  10,000 clips: ~136 GB (3 generation parts + hdmap + caption)
  All 81,802:  ~714 GB (17 generation parts + hdmap + caption)

Note: --rerender-controls does NOT require hdmap.tar.gz (saves ~7 GB download).
""",
    )

    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--from-synthetic",
        type=str,
        metavar="PATH",
        help="Path to cosmos_synthetic/single_view/ directory (supports partial downloads)",
    )
    mode_group.add_argument(
        "--from-rdshq",
        type=str,
        metavar="PATH",
        help="Path to RDS-HQ annotations directory (contains pose/, vehicle_pose/, 3d_lanes/, etc.)",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for the organized training dataset",
    )
    parser.add_argument(
        "--num_clips",
        type=int,
        default=2000,
        help="Maximum number of training clips to produce (default: 2000)",
    )
    parser.add_argument(
        "--weather",
        type=str,
        default=None,
        help=(
            "Comma-separated list of weather variants to include (default: all). "
            f"Options: {', '.join(ALL_WEATHERS)}"
        ),
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help=(
            "Auto-download only the minimal required files from HuggingFace. "
            "Downloads caption.tar.gz + hdmap.tar.gz + enough generation.tar.gz "
            "parts for your --num_clips target. Requires huggingface-cli."
        ),
    )
    parser.add_argument(
        "--rerender-controls",
        action="store_true",
        help=(
            "Re-render HD Map controls from RDS-HQ annotations using the reference "
            "rendering style (gradient-shaded 3D cuboids). Requires --rdshq-dir and "
            "OpenGL support (headless EGL on DGX Spark). Produces controls that match "
            "the style the pre-trained model was trained on."
        ),
    )
    parser.add_argument(
        "--rdshq-dir",
        type=str,
        metavar="PATH",
        help=(
            "Path to RDS-HQ annotations directory (contains pose/, all_object_info/, "
            "3d_lanes/, etc.). Required when --rerender-controls is used."
        ),
    )

    args = parser.parse_args()
    output_dir = Path(args.output_dir)

    # Validate --rerender-controls requires --rdshq-dir
    if args.rerender_controls and not args.rdshq_dir:
        print("ERROR: --rerender-controls requires --rdshq-dir <path>")
        sys.exit(1)

    rdshq_dir = Path(args.rdshq_dir) if args.rdshq_dir else None
    if rdshq_dir and not rdshq_dir.exists():
        print(f"ERROR: RDS-HQ directory not found: {rdshq_dir}")
        sys.exit(1)

    # Parse weather filter
    weather_filter = None
    if args.weather:
        weather_filter = [w.strip() for w in args.weather.split(",")]
        invalid = [w for w in weather_filter if w not in ALL_WEATHERS]
        if invalid:
            print(f"ERROR: Invalid weather variant(s): {invalid}")
            print(f"  Valid options: {ALL_WEATHERS}")
            sys.exit(1)

    print("=" * 60)
    print("  Cosmos-Transfer2.5 Front-Only Dataset Preparation")
    print("=" * 60)

    if args.from_synthetic:
        synthetic_dir = Path(args.from_synthetic)

        if args.download:
            download_synthetic_partial(synthetic_dir, args.num_clips, skip_hdmap=args.rerender_controls)

        if not synthetic_dir.exists():
            print(f"\nERROR: Synthetic data directory not found: {synthetic_dir}")
            print(f"\nTo download it, either:")
            print(f"  1. Add --download flag to auto-download minimal files")
            print(f"  2. Download manually:")
            print(f"     huggingface-cli download {HF_DATASET_REPO} {SYNTHETIC_SUBDIR}/hdmap.tar.gz --repo-type dataset --local-dir {synthetic_dir.parent.parent}")
            print(f"     huggingface-cli download {HF_DATASET_REPO} {SYNTHETIC_SUBDIR}/caption.tar.gz --repo-type dataset --local-dir {synthetic_dir.parent.parent}")
            print(f"     huggingface-cli download {HF_DATASET_REPO} {SYNTHETIC_SUBDIR}/generation.tar.gz.part-000 --repo-type dataset --local-dir {synthetic_dir.parent.parent}")
            sys.exit(1)

        count = prepare_from_synthetic(
            synthetic_dir, output_dir, args.num_clips, weather_filter,
            rerender_controls=args.rerender_controls,
            rdshq_dir=rdshq_dir,
            download=args.download,
        )

    elif args.from_rdshq:
        rdshq_dir = Path(args.from_rdshq)
        if not rdshq_dir.exists():
            print(f"\nERROR: RDS-HQ directory not found: {rdshq_dir}")
            sys.exit(1)

        if args.download:
            print("  NOTE: --download is only supported with --from-synthetic mode")

        count = prepare_from_rdshq(rdshq_dir, output_dir, args.num_clips)

    print(f"\n{'=' * 60}")
    print(f"  Dataset ready at: {output_dir}")
    print(f"  Total samples: {count}")
    print(f"{'=' * 60}")

    if count > 0:
        print(f"\nTo fine-tune, run:")
        print(f"  torchrun --nproc_per_node=8 --master_port=12345 -m cosmos_transfer2.train \\")
        print(f"    --config=cosmos_transfer2/_src/transfer2_multiview/configs/vid2vid_transfer/config.py \\")
        print(f"    -- experiment=transfer2_auto_multiview_front_only_post_train \\")
        print(f"    dataloader_train.dataset.dataset_dir={output_dir} \\")
        print(f"    trainer.max_iter=5000 checkpoint.save_iter=500")
    elif args.from_synthetic:
        print(f"\n  WARNING: No samples organized. Check that the tar files exist and contain .mp4 files.")


if __name__ == "__main__":
    main()
