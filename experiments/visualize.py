from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple

import numpy as np
import tyro


@dataclass
class Args:
    path_to_data: str = "~/bc_data"
    output_dir: Optional[str] = None
    fps: Optional[int] = None
    scale: float = 1.0
    visualize_depth: bool = True
    overwrite: bool = False
    num_workers: int = 0
    strict: bool = False
    episode_ids: Optional[Tuple[int, ...]] = None


def _episode_id_from_path(path: Path) -> Optional[int]:
    if not path.stem.startswith("episode_"):
        return None

    try:
        return int(path.stem.split("_")[-1])
    except ValueError:
        return None


def _find_episode_files(path_to_data: Path) -> List[Path]:
    if path_to_data.is_file():
        if path_to_data.suffix not in {".hdf5", ".h5"}:
            raise ValueError(f"Expected an HDF5 file, got: {path_to_data}")
        return [path_to_data]

    if not path_to_data.is_dir():
        raise FileNotFoundError(f"Data path does not exist: {path_to_data}")

    episode_files = []
    for pattern in ("episode_*.hdf5", "episode_*.h5"):
        episode_files.extend(path_to_data.glob(pattern))

    return sorted(
        episode_files,
        key=lambda p: (_episode_id_from_path(p) is None, _episode_id_from_path(p) or -1),
    )


def _filter_episode_files(
    episode_files: Iterable[Path], episode_ids: Optional[Tuple[int, ...]]
) -> List[Path]:
    if episode_ids is None:
        return list(episode_files)

    requested = set(episode_ids)
    filtered = [
        episode_file
        for episode_file in episode_files
        if _episode_id_from_path(episode_file) in requested
    ]
    missing = sorted(requested - {_episode_id_from_path(path) for path in filtered})
    if missing:
        print(f"Warning: no matching files found for episode ids: {missing}")
    return filtered


def _prepare_depth_vis(depth: np.ndarray) -> np.ndarray:
    import cv2

    depth_2d = np.asarray(depth).squeeze().astype(np.float32)
    finite_mask = np.isfinite(depth_2d)
    if not finite_mask.any():
        normalized = np.zeros_like(depth_2d, dtype=np.uint8)
    else:
        valid_depth = depth_2d[finite_mask]
        depth_min = np.percentile(valid_depth, 2)
        depth_max = np.percentile(valid_depth, 98)
        if depth_max <= depth_min:
            depth_max = depth_min + 1.0
        clipped = np.clip(depth_2d, depth_min, depth_max)
        normalized = ((clipped - depth_min) / (depth_max - depth_min) * 255).astype(
            np.uint8
        )

    return cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)


def _format_vector(values: np.ndarray, max_items: int = 4) -> str:
    flat = np.asarray(values).reshape(-1)
    if flat.size == 0:
        return "[]"
    shown = np.array2string(flat[:max_items], precision=3, separator=", ")
    return shown if flat.size <= max_items else f"{shown[:-1]}, ...]"


def _draw_overlay(
    frame: np.ndarray,
    episode_id: Optional[int],
    frame_idx: int,
    total_frames: int,
    qpos: Optional[np.ndarray],
    gripper: Optional[np.ndarray],
    action: Optional[np.ndarray],
) -> np.ndarray:
    import cv2

    overlay_lines = [
        f"Episode {episode_id if episode_id is not None else '?'}",
        f"Frame {frame_idx + 1}/{total_frames}",
    ]
    if qpos is not None:
        overlay_lines.append(f"qpos {_format_vector(qpos)}")
    if gripper is not None:
        overlay_lines.append(f"gripper {_format_vector(gripper, max_items=1)}")
    if action is not None:
        overlay_lines.append(f"action {_format_vector(action)}")

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    thickness = 1
    padding = 10
    line_height = 22
    panel_width = max(
        cv2.getTextSize(line, font, font_scale, thickness)[0][0]
        for line in overlay_lines
    ) + padding * 2
    panel_height = line_height * len(overlay_lines) + padding

    blended = frame.copy()
    panel = blended.copy()
    cv2.rectangle(panel, (0, 0), (panel_width, panel_height), (18, 18, 18), -1)
    cv2.addWeighted(panel, 0.62, blended, 0.38, 0, blended)
    cv2.line(blended, (0, panel_height), (panel_width, panel_height), (60, 170, 255), 2)

    y = padding + 8
    for line in overlay_lines:
        cv2.putText(
            blended,
            line,
            (padding, y),
            font,
            font_scale,
            (235, 235, 235),
            thickness,
            cv2.LINE_AA,
        )
        y += line_height

    return blended


def _build_visualization_frame(
    rgb: np.ndarray,
    depth: np.ndarray,
    episode_id: Optional[int],
    frame_idx: int,
    total_frames: int,
    qpos: Optional[np.ndarray],
    gripper: Optional[np.ndarray],
    action: Optional[np.ndarray],
    scale: float,
    visualize_depth: bool,
) -> np.ndarray:
    import cv2

    rgb_bgr = np.asarray(rgb)[:, :, ::-1].copy()
    if visualize_depth:
        depth_vis = _prepare_depth_vis(depth)
        if depth_vis.shape[:2] != rgb_bgr.shape[:2]:
            depth_vis = cv2.resize(
                depth_vis,
                (rgb_bgr.shape[1], rgb_bgr.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        frame = np.hstack([rgb_bgr, depth_vis])
    else:
        frame = rgb_bgr

    frame = _draw_overlay(frame, episode_id, frame_idx, total_frames, qpos, gripper, action)

    if scale != 1.0:
        height, width = frame.shape[:2]
        frame = cv2.resize(
            frame,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_LINEAR,
        )

    return frame


def _read_optional_dataset(group: Any, key: str) -> Optional[Any]:
    return group[key] if key in group else None


def _write_episode_video(
    episode_path: Path,
    output_path: Path,
    fps_override: Optional[int],
    scale: float,
    visualize_depth: bool,
    overwrite: bool,
) -> Optional[Path]:
    import cv2
    import h5py

    if output_path.exists() and not overwrite:
        print(f"Skipping existing video: {output_path}")
        return None

    if not h5py.is_hdf5(episode_path):
        raise OSError(f"{episode_path} is not a valid HDF5 file")

    with h5py.File(episode_path, "r") as f:
        if "observations" not in f:
            raise KeyError(f"{episode_path} does not contain an 'observations' group")

        obs = f["observations"]
        rgb = obs["rgb"]
        depth = obs["depth"]
        qpos = _read_optional_dataset(obs, "qpos")
        gripper = _read_optional_dataset(obs, "gripper")
        actions = _read_optional_dataset(f, "actions")

        total_frames = rgb.shape[0]
        if total_frames == 0:
            print(f"Skipping empty episode: {episode_path}")
            return None

        fps = int(fps_override or f.attrs.get("hz", 30))
        episode_id = _episode_id_from_path(episode_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        first_frame = _build_visualization_frame(
            rgb[0],
            depth[0],
            episode_id,
            0,
            total_frames,
            qpos[0] if qpos is not None else None,
            gripper[0] if gripper is not None else None,
            actions[0] if actions is not None else None,
            scale,
            visualize_depth,
        )
        height, width = first_frame.shape[:2]
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open video writer for {output_path}")

        try:
            writer.write(first_frame)
            for frame_idx in range(1, total_frames):
                frame = _build_visualization_frame(
                    rgb[frame_idx],
                    depth[frame_idx],
                    episode_id,
                    frame_idx,
                    total_frames,
                    qpos[frame_idx] if qpos is not None else None,
                    gripper[frame_idx] if gripper is not None else None,
                    actions[frame_idx] if actions is not None else None,
                    scale,
                    visualize_depth,
                )
                writer.write(frame)
        finally:
            writer.release()

    return output_path


def _render_episode_job(
    job: Tuple[Path, Path, Optional[int], float, bool, bool]
) -> Optional[Path]:
    episode_file, output_path, fps, scale, visualize_depth, overwrite = job
    return _write_episode_video(
        episode_file,
        output_path,
        fps_override=fps,
        scale=scale,
        visualize_depth=visualize_depth,
        overwrite=overwrite,
    )


def _retry_failed_jobs_serially(
    failed_jobs: List[Tuple[Path, Path, Optional[int], float, bool, bool]]
) -> Tuple[int, List[Tuple[Path, Exception]]]:
    written = 0
    remaining_errors = []

    for job in failed_jobs:
        episode_file, output_path, fps, scale, visualize_depth, _overwrite = job
        try:
            saved_path = _write_episode_video(
                episode_file,
                output_path,
                fps_override=fps,
                scale=scale,
                visualize_depth=visualize_depth,
                overwrite=True,
            )
        except Exception as exc:
            remaining_errors.append((episode_file, exc))
            print(f"Retry failed {episode_file}: {exc}")
            continue

        if saved_path is not None:
            written += 1
            print(f"Saved {saved_path} on serial retry")

    return written, remaining_errors


def _resolve_num_workers(requested_workers: int, num_jobs: int) -> int:
    if num_jobs <= 1:
        return 1
    if requested_workers < 0:
        raise ValueError("--num-workers must be >= 0")
    if requested_workers > 0:
        return min(requested_workers, num_jobs)

    cpu_count = os.cpu_count() or 1
    return min(max(1, cpu_count - 1), num_jobs)


def main(args: Args) -> None:
    path_to_data = Path(args.path_to_data).expanduser()
    episode_files = _filter_episode_files(
        _find_episode_files(path_to_data), args.episode_ids
    )
    if not episode_files:
        print(f"No episode_*.hdf5 files found under {path_to_data}")
        return

    if args.output_dir is None:
        base_dir = path_to_data.parent if path_to_data.is_file() else path_to_data
        output_dir = base_dir / "vis"
    else:
        output_dir = Path(args.output_dir).expanduser()

    output_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        (
            episode_file,
            output_dir / f"{episode_file.stem}.mp4",
            args.fps,
            args.scale,
            args.visualize_depth,
            args.overwrite,
        )
        for episode_file in episode_files
    ]
    num_workers = _resolve_num_workers(args.num_workers, len(jobs))

    print(f"Writing visualizations to {output_dir}")
    print(f"Using {num_workers} worker process(es) for {len(jobs)} episode(s).")
    written = 0
    errors = []
    failed_jobs = []

    if num_workers == 1:
        for job in jobs:
            try:
                saved_path = _render_episode_job(job)
            except Exception as exc:
                errors.append((job[0], exc))
                continue
            if saved_path is not None:
                written += 1
                print(f"Saved {saved_path}")
    else:
        start_method = "fork" if sys.platform.startswith("linux") else "spawn"
        multiprocessing_context = multiprocessing.get_context(start_method)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=multiprocessing_context,
        ) as executor:
            future_to_episode = {
                executor.submit(_render_episode_job, job): job for job in jobs
            }
            for future in concurrent.futures.as_completed(future_to_episode):
                job = future_to_episode[future]
                episode_file = job[0]
                try:
                    saved_path = future.result()
                except Exception as exc:
                    errors.append((episode_file, exc))
                    failed_jobs.append(job)
                    print(f"Failed {episode_file}: {exc}")
                    continue
                if saved_path is not None:
                    written += 1
                    print(f"Saved {saved_path}")

        if failed_jobs:
            print(f"Retrying {len(failed_jobs)} failed episode(s) serially.")
            retry_written, retry_errors = _retry_failed_jobs_serially(failed_jobs)
            written += retry_written
            errors = retry_errors

    print(f"Done. Wrote {written} video(s).")
    if errors:
        failed = ", ".join(str(path) for path, _ in errors)
        print(f"Skipped {len(errors)} failed episode(s): {failed}")
        if args.strict:
            raise RuntimeError(f"Failed to visualize {len(errors)} episode(s): {failed}")


def entrypoint() -> None:
    main(tyro.cli(Args))


if __name__ == "__main__":
    entrypoint()
