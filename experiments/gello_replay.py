"""Replay GELLO-collected UR10e HDF5 episodes through the GELLO ZMQ robot stack.

Supported collect.py layouts:
  current:
    /observations/qpos (T, 7) = 6 arm joints + gripper
    /actions           (T, 7) = 6 arm joint targets + gripper
  legacy/original:
    /observations/qpos (T, 8) = 6 arm joints + blank compatibility dim + gripper
    /actions           (T, 8) = 6 arm joint targets + blank compatibility dim + gripper

The old training/inference path used a legacy GELLO joint order for the first
six values: elbow, shoulder_lift, shoulder_pan, wrist_1, wrist_2, wrist_3.
Live UR/GELLO deployment expects UR RTDE order:
shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple

import h5py
import numpy as np
import tyro


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gello.cameras.realsense_camera import RealSenseCamera, get_device_ids
from gello.env import RobotEnv
from gello.robots.robot import PrintRobot
from gello.zmq_core.robot_node import ZMQClientRobot


UR10E_ARM_DOF = 6
UR10E_DEPLOY_DOF = 7
UR10E_LEGACY_DOF = 8
UR10E_JOINT_ORDER = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
UR10E_LEGACY_GELLO_JOINT_ORDER = (
    "elbow_joint",
    "shoulder_lift_joint",
    "shoulder_pan_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
UR10E_JOINT_ORDER_PRESETS = {
    "ur_rtde": UR10E_JOINT_ORDER,
    "collect": UR10E_JOINT_ORDER,
    "gello": UR10E_JOINT_ORDER,
    "legacy_gello": UR10E_LEGACY_GELLO_JOINT_ORDER,
    "legacy_elbow_first": UR10E_LEGACY_GELLO_JOINT_ORDER,
}


@dataclass
class Args:
    path: str
    episode: Optional[int] = None
    source: str = "actions"
    hz: Optional[int] = None

    robot_port: int = 30004
    hostname: str = "192.168.1.103"
    mock: bool = False

    # Default source order matches the original 8D data used by the Octo checkpoint.
    source_joint_order: str = "legacy_gello"
    target_joint_order: str = "ur_rtde"

    move_to_start: bool = True
    start_source: str = "qpos"
    start_duration: float = 4.0
    max_start_joint_delta: float = 0.04
    max_replay_joint_delta: Optional[float] = None

    camera_device_id: Optional[str] = None
    camera_flip: bool = False
    preview: bool = True
    live_preview: bool = True
    scale: float = 1.0

    gripper_deadband: float = 0.01
    dry_run: bool = False
    yes: bool = False
    list: bool = False


@dataclass
class EpisodeData:
    path: Path
    qpos: np.ndarray
    commands: np.ndarray
    rgb: Optional[np.ndarray]
    depth: Optional[np.ndarray]
    timestamps: Optional[np.ndarray]
    hz: Optional[int]


def _episode_id_from_path(path: Path) -> Optional[int]:
    if not path.stem.startswith("episode_"):
        return None
    try:
        return int(path.stem.split("_")[-1])
    except ValueError:
        return None


def _find_episode_files(path: Path) -> List[Path]:
    path = path.expanduser()
    if path.is_file():
        if path.suffix not in {".hdf5", ".h5"}:
            raise ValueError(f"Expected an HDF5 episode file, got {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Data path does not exist: {path}")

    episode_files = list(path.glob("episode_*.hdf5"))
    episode_files.extend(path.glob("episode_*.h5"))
    return sorted(
        episode_files,
        key=lambda p: (_episode_id_from_path(p) is None, _episode_id_from_path(p) or -1),
    )


def _select_episode_file(path: Path, episode: Optional[int]) -> Path:
    episode_files = _find_episode_files(path)
    if not episode_files:
        raise FileNotFoundError(f"No episode_*.hdf5 files found under {path}")
    if episode is None:
        return episode_files[0]

    for episode_file in episode_files:
        if _episode_id_from_path(episode_file) == episode:
            return episode_file

    available = [
        episode_id
        for episode_id in (_episode_id_from_path(path) for path in episode_files)
        if episode_id is not None
    ]
    raise FileNotFoundError(f"Episode {episode} not found. Available episode ids: {available}")


def _first_available_dataset(handle: h5py.File, keys: Iterable[str]) -> h5py.Dataset:
    for key in keys:
        if key in handle:
            dataset = handle[key]
            if not isinstance(dataset, h5py.Dataset):
                raise TypeError(f"{key} exists but is not a dataset")
            return dataset
    raise KeyError(f"None of these datasets exist: {', '.join(keys)}")


def _resolve_joint_order(joint_order: str | Tuple[str, ...]) -> Tuple[str, ...]:
    if isinstance(joint_order, str):
        if joint_order in UR10E_JOINT_ORDER_PRESETS:
            return UR10E_JOINT_ORDER_PRESETS[joint_order]
        names = tuple(name.strip() for name in joint_order.split(",") if name.strip())
    else:
        names = tuple(joint_order)

    if len(names) != UR10E_ARM_DOF or set(names) != set(UR10E_JOINT_ORDER):
        raise ValueError(
            "UR10e joint order must contain exactly these joints: "
            + ", ".join(UR10E_JOINT_ORDER)
        )
    return names


def _reorder_arm_joints(
    values: np.ndarray,
    source_order: str | Tuple[str, ...],
    target_order: str | Tuple[str, ...],
) -> np.ndarray:
    source_order = _resolve_joint_order(source_order)
    target_order = _resolve_joint_order(target_order)
    values = np.asarray(values, dtype=np.float32)
    indices = [source_order.index(name) for name in target_order]
    return values[..., indices]


def _normalize_gripper(gripper: Any, default: float = 0.0) -> np.float32:
    gripper_arr = np.asarray(gripper, dtype=np.float32).reshape(-1)
    if gripper_arr.size == 0:
        return np.float32(default)
    return np.float32(np.clip(gripper_arr[0], 0.0, 1.0))


def _canonical_command(
    values: np.ndarray,
    *,
    source_joint_order: str | Tuple[str, ...],
    target_joint_order: str | Tuple[str, ...],
    gripper_fallback: Optional[np.ndarray] = None,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size >= UR10E_LEGACY_DOF:
        arm = values[:UR10E_ARM_DOF]
        gripper = values[-1]
    elif values.size >= UR10E_DEPLOY_DOF:
        arm = values[:UR10E_ARM_DOF]
        gripper = values[-1]
    elif values.size == UR10E_ARM_DOF:
        arm = values
        gripper = _normalize_gripper(gripper_fallback)
    else:
        raise ValueError(f"Expected 6, 7, or 8 command dims, got {values.size}: {values}")

    arm = _reorder_arm_joints(arm, source_joint_order, target_joint_order)
    return np.concatenate(
        [arm.astype(np.float32, copy=False), np.array([_normalize_gripper(gripper)], dtype=np.float32)]
    )


def _canonical_sequence(
    values: np.ndarray,
    *,
    source_joint_order: str | Tuple[str, ...],
    target_joint_order: str | Tuple[str, ...],
    gripper: Optional[np.ndarray] = None,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2D command sequence, got shape {values.shape}")

    commands = []
    for idx, row in enumerate(values):
        fallback = None if gripper is None else gripper[idx]
        commands.append(
            _canonical_command(
                row,
                source_joint_order=source_joint_order,
                target_joint_order=target_joint_order,
                gripper_fallback=fallback,
            )
        )
    return np.stack(commands, axis=0).astype(np.float32)


def _read_optional_dataset(group: h5py.Group | h5py.File, key: str) -> Optional[np.ndarray]:
    if key in group:
        return group[key][:]
    return None


def list_episodes(path: Path) -> None:
    episode_files = _find_episode_files(path)
    if not episode_files:
        print(f"No episode files found under {path}")
        return

    print(f"Found {len(episode_files)} episode file(s):")
    for episode_file in episode_files:
        try:
            with h5py.File(episode_file, "r") as handle:
                length = _first_available_dataset(
                    handle,
                    ("actions", "observations/qpos", "data/obs/joint_pose"),
                ).shape[0]
                action_shape = handle["actions"].shape if "actions" in handle else None
                qpos_shape = handle["observations/qpos"].shape if "observations/qpos" in handle else None
                hz = handle.attrs.get("hz", "?")
            print(
                f"  episode {_episode_id_from_path(episode_file)}: {episode_file} "
                f"frames={length} hz={hz} qpos={qpos_shape} actions={action_shape}"
            )
        except Exception as exc:
            print(f"  {episode_file}: failed to inspect ({exc})")


def load_episode(args: Args) -> EpisodeData:
    episode_path = _select_episode_file(Path(args.path), args.episode)
    source_joint_order = _resolve_joint_order(args.source_joint_order)
    target_joint_order = _resolve_joint_order(args.target_joint_order)

    with h5py.File(episode_path, "r") as handle:
        if "observations/qpos" not in handle:
            raise KeyError(f"{episode_path} is missing /observations/qpos")

        gripper = _read_optional_dataset(handle["observations"], "gripper")
        qpos = _canonical_sequence(
            handle["observations/qpos"][:],
            source_joint_order=source_joint_order,
            target_joint_order=target_joint_order,
            gripper=gripper,
        )

        if args.source == "actions":
            if "actions" not in handle:
                raise KeyError(f"{episode_path} is missing /actions; use --source qpos to replay qpos")
            commands = _canonical_sequence(
                handle["actions"][:],
                source_joint_order=source_joint_order,
                target_joint_order=target_joint_order,
                gripper=gripper,
            )
        elif args.source == "qpos":
            commands = qpos
        else:
            raise ValueError(f"Unsupported source {args.source!r}. Use 'actions' or 'qpos'.")

        observations = handle["observations"]
        rgb = _read_optional_dataset(observations, "rgb")
        depth = _read_optional_dataset(observations, "depth")
        timestamps = _read_optional_dataset(handle, "timestamps")
        hz_attr = handle.attrs.get("hz", None)
        hz = int(hz_attr) if hz_attr is not None else None

    if commands.shape[0] != qpos.shape[0]:
        min_len = min(commands.shape[0], qpos.shape[0])
        print(f"Warning: qpos/actions length mismatch; truncating replay to {min_len} frames.")
        qpos = qpos[:min_len]
        commands = commands[:min_len]
        if rgb is not None:
            rgb = rgb[:min_len]
        if depth is not None:
            depth = depth[:min_len]
        if timestamps is not None:
            timestamps = timestamps[:min_len]

    return EpisodeData(
        path=episode_path,
        qpos=qpos,
        commands=commands,
        rgb=rgb,
        depth=depth,
        timestamps=timestamps,
        hz=hz,
    )


def _command_for_robot(command: np.ndarray, robot_dofs: int) -> np.ndarray:
    command = np.asarray(command, dtype=np.float32).reshape(-1)
    if robot_dofs <= UR10E_ARM_DOF:
        return command[:robot_dofs]
    if robot_dofs == UR10E_DEPLOY_DOF:
        return command[:UR10E_DEPLOY_DOF]
    if robot_dofs > UR10E_DEPLOY_DOF:
        blank = np.zeros(robot_dofs - UR10E_DEPLOY_DOF, dtype=np.float32)
        return np.concatenate([command[:UR10E_ARM_DOF], blank, command[-1:]])
    return command[:robot_dofs]


def _move_smoothly(
    env: RobotEnv,
    target_command: np.ndarray,
    *,
    duration: float,
    hz: int,
    max_joint_delta: float,
) -> None:
    target = _command_for_robot(target_command, env.robot().num_dofs())
    obs = env.get_obs()
    current = np.asarray(obs["joint_positions"], dtype=np.float32).reshape(-1)
    if current.shape[0] != target.shape[0]:
        raise ValueError(f"Robot DOF mismatch: current={current.shape}, target={target.shape}")

    steps = max(1, int(duration * hz))
    for alpha in np.linspace(0.0, 1.0, steps, endpoint=True):
        obs = env.get_obs()
        current = np.asarray(obs["joint_positions"], dtype=np.float32).reshape(-1)
        desired = current + (target - current) * float(alpha)
        delta = desired - current
        max_delta = float(np.max(np.abs(delta))) if delta.size else 0.0
        if max_delta > max_joint_delta:
            delta = delta / max_delta * max_joint_delta
        env.step((current + delta).astype(np.float32))


def _clip_replay_step(
    command: np.ndarray,
    current: np.ndarray,
    max_joint_delta: Optional[float],
    gripper_deadband: float,
) -> np.ndarray:
    clipped = command.copy()
    if clipped.size > UR10E_ARM_DOF and current.size > UR10E_ARM_DOF:
        if abs(float(clipped[-1] - current[-1])) < gripper_deadband:
            clipped[-1] = current[-1]
    if max_joint_delta is None:
        return clipped

    n = min(UR10E_ARM_DOF, command.size, current.size)
    delta = command[:n] - current[:n]
    max_delta = float(np.max(np.abs(delta))) if delta.size else 0.0
    if max_delta > max_joint_delta:
        clipped[:n] = current[:n] + delta / max_delta * max_joint_delta
    return clipped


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
        normalized = ((clipped - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)
    return cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)


def _draw_label(frame: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    import cv2

    display = frame.copy()
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (display.shape[1], 64), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.58, display, 0.42, 0, display)
    cv2.putText(
        display,
        title,
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (80, 220, 80),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        display,
        subtitle,
        (12, 51),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return display


def _make_preview_frame(
    episode: EpisodeData,
    frame_idx: int,
    command: np.ndarray,
    scale: float,
    live_frame: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    import cv2

    if episode.rgb is None:
        return None

    recorded = np.asarray(episode.rgb[frame_idx])
    recorded_bgr = recorded[:, :, ::-1].copy() if recorded.ndim == 3 else recorded.copy()
    panels = [
        _draw_label(
            recorded_bgr,
            f"Replay {frame_idx + 1}/{episode.commands.shape[0]}",
            f"gripper={command[-1]:.3f}   q=quit",
        )
    ]

    if live_frame is not None:
        live_bgr = np.asarray(live_frame)
        if live_bgr.shape[:2] != recorded_bgr.shape[:2]:
            live_bgr = cv2.resize(live_bgr, (recorded_bgr.shape[1], recorded_bgr.shape[0]))
        panels.append(_draw_label(live_bgr, "Live Observation", "RealSense now"))
    elif episode.depth is not None:
        depth_vis = _prepare_depth_vis(episode.depth[frame_idx])
        if depth_vis.shape[:2] != recorded_bgr.shape[:2]:
            depth_vis = cv2.resize(depth_vis, (recorded_bgr.shape[1], recorded_bgr.shape[0]))
        panels.append(_draw_label(depth_vis, "Recorded Depth", "episode depth"))

    preview = np.hstack(panels)
    if scale != 1.0:
        preview = cv2.resize(
            preview,
            (max(1, int(preview.shape[1] * scale)), max(1, int(preview.shape[0] * scale))),
            interpolation=cv2.INTER_LINEAR,
        )
    return preview


def _open_camera(args: Args) -> Optional[RealSenseCamera]:
    if not args.live_preview:
        return None
    if args.camera_device_id is None:
        device_ids = get_device_ids()
        if len(device_ids) == 0:
            print("No RealSense devices found; continuing with recorded preview only.")
            return None
        camera_device_id = device_ids[0]
        print(f"Using first RealSense device: {camera_device_id}")
    else:
        camera_device_id = args.camera_device_id
    return RealSenseCamera(device_id=camera_device_id, flip=args.camera_flip)


def _confirm_or_exit(args: Args, episode: EpisodeData, hz: int) -> None:
    print(f"Episode: {episode.path}")
    print(f"Frames: {episode.commands.shape[0]}")
    print(f"Replay source: {args.source}")
    print(f"Source joint order: {', '.join(_resolve_joint_order(args.source_joint_order))}")
    print(f"Target joint order: {', '.join(_resolve_joint_order(args.target_joint_order))}")
    print(f"Command shape after canonicalization: {episode.commands.shape}")
    print(f"First command: {np.array2string(episode.commands[0], precision=4, separator=', ')}")
    print(f"Last command:  {np.array2string(episode.commands[-1], precision=4, separator=', ')}")
    print(f"Replay rate: {hz} Hz")
    if args.dry_run or args.yes:
        return

    response = input("Move the real robot through this episode? Type 'yes' to continue: ")
    if response.strip().lower() != "yes":
        raise SystemExit("Replay cancelled.")


def replay_episode(args: Args) -> None:
    if args.source not in {"actions", "qpos"}:
        raise ValueError("--source must be either 'actions' or 'qpos'")
    if args.start_source not in {"actions", "qpos"}:
        raise ValueError("--start-source must be either 'actions' or 'qpos'")

    episode = load_episode(args)
    hz = int(args.hz or episode.hz or 30)
    dt = 1.0 / float(hz)
    _confirm_or_exit(args, episode, hz)

    if args.dry_run:
        print("Dry run complete; no robot commands were sent.")
        return

    if args.mock:
        robot_client = PrintRobot(UR10E_DEPLOY_DOF, dont_print=False)
    else:
        robot_client = ZMQClientRobot(port=args.robot_port, host=args.hostname)
    env = RobotEnv(robot_client, control_rate_hz=hz, camera_dict={})

    camera = None
    if args.preview:
        camera = _open_camera(args)

    try:
        if args.move_to_start:
            print("Moving to episode start...")
            start_command = episode.qpos[0] if args.start_source == "qpos" else episode.commands[0]
            _move_smoothly(
                env,
                start_command,
                duration=args.start_duration,
                hz=hz,
                max_joint_delta=args.max_start_joint_delta,
            )

        print("Replaying. Press q in the preview window to stop.")
        for frame_idx, command in enumerate(episode.commands):
            cycle_start = time.perf_counter()
            obs = env.get_obs()
            current = np.asarray(obs["joint_positions"], dtype=np.float32).reshape(-1)
            robot_command = _command_for_robot(command, env.robot().num_dofs())
            robot_command = _clip_replay_step(
                robot_command,
                current,
                args.max_replay_joint_delta,
                args.gripper_deadband,
            )
            env.step(robot_command.astype(np.float32))

            if args.preview:
                live_frame = None
                if camera is not None:
                    live_rgb, _ = camera.read()
                    live_frame = live_rgb[:, :, ::-1].copy()

                preview = _make_preview_frame(episode, frame_idx, command, args.scale, live_frame)
                if preview is not None:
                    import cv2

                    cv2.imshow("gello_replay", preview)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            remaining = dt - (time.perf_counter() - cycle_start)
            if remaining > 0:
                time.sleep(remaining)

    finally:
        if hasattr(robot_client, "close"):
            robot_client.close()
        if camera is not None and hasattr(camera, "_pipeline"):
            try:
                camera._pipeline.stop()
            except Exception:
                pass
        if args.preview:
            try:
                import cv2

                cv2.destroyAllWindows()
            except Exception:
                pass


def main(args: Args) -> None:
    if args.list:
        list_episodes(Path(args.path))
        return
    replay_episode(args)


def entrypoint() -> None:
    main(tyro.cli(Args))


if __name__ == "__main__":
    entrypoint()
