"""Replay GELLO-collected UR10e HDF5 episodes on the real robot.

Expected current collect.py layout:
  /observations/qpos    (T, 7) = 6 arm joints + gripper
  /observations/gripper (T, 1)
  /observations/rgb     (T, H, W, 3)
  /actions              (T, 7) = 6 arm joint targets + gripper

Older action files with shape (T, 8) are also supported. In that case the
replay command is interpreted as first 6 arm joints plus the final gripper dim;
the middle compatibility/blank dim is ignored.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

UR_ARM_DOF = 6
DEPLOY_DOF = 7
LEGACY_DOF = 8


def _log_step(message: str) -> None:
    print(f"[replay] {message}", flush=True)


@dataclass
class EpisodeData:
    path: Path
    qpos: np.ndarray
    actions: np.ndarray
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


def find_episode_files(data_path: Path) -> list[Path]:
    data_path = data_path.expanduser()
    if data_path.is_file():
        if data_path.suffix not in {".hdf5", ".h5"}:
            raise ValueError(f"Expected an HDF5 episode file, got {data_path}")
        return [data_path]
    if not data_path.is_dir():
        raise FileNotFoundError(f"Data path does not exist: {data_path}")

    episode_files = list(data_path.glob("episode_*.hdf5"))
    episode_files.extend(data_path.glob("episode_*.h5"))
    return sorted(
        episode_files,
        key=lambda path: (_episode_id_from_path(path) is None, _episode_id_from_path(path) or -1),
    )


def select_episode_file(data_path: Path, episode: Optional[int]) -> Path:
    episode_files = find_episode_files(data_path)
    if not episode_files:
        raise FileNotFoundError(f"No episode_*.hdf5 files found under {data_path}")

    if episode is None:
        return episode_files[0]

    for episode_file in episode_files:
        if _episode_id_from_path(episode_file) == episode:
            return episode_file
    available = [eid for eid in (_episode_id_from_path(path) for path in episode_files) if eid is not None]
    raise FileNotFoundError(f"Episode {episode} not found. Available episode ids: {available}")


def list_episodes(data_path: Path) -> None:
    episode_files = find_episode_files(data_path)
    if not episode_files:
        print(f"No episode files found under {data_path}")
        return

    print(f"Found {len(episode_files)} episode file(s):")
    for episode_file in episode_files:
        try:
            with h5py.File(episode_file, "r") as f:
                length = _first_available_dataset(f, ("actions", "observations/qpos")).shape[0]
                action_shape = f["actions"].shape if "actions" in f else None
                qpos_shape = f["observations/qpos"].shape if "observations/qpos" in f else None
                hz = f.attrs.get("hz", "?")
            print(
                f"  episode {_episode_id_from_path(episode_file)}: {episode_file} "
                f"frames={length} hz={hz} qpos={qpos_shape} actions={action_shape}"
            )
        except Exception as exc:
            print(f"  {episode_file}: failed to inspect ({exc})")


def _first_available_dataset(f: h5py.File, keys: Iterable[str]) -> h5py.Dataset:
    for key in keys:
        if key in f:
            return f[key]
    raise KeyError(f"None of these datasets exist: {', '.join(keys)}")


def _canonical_command(values: np.ndarray, gripper_fallback: Optional[np.ndarray] = None) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size >= LEGACY_DOF:
        gripper = values[-1]
    elif values.size >= DEPLOY_DOF:
        gripper = values[-1]
    elif values.size == UR_ARM_DOF:
        if gripper_fallback is None:
            gripper = np.float32(0.0)
        else:
            gripper = np.asarray(gripper_fallback, dtype=np.float32).reshape(-1)[0]
    else:
        raise ValueError(f"Expected 6, 7, or 8 command dims, got {values.size}: {values}")

    return np.concatenate(
        [values[:UR_ARM_DOF], np.array([np.clip(gripper, 0.0, 1.0)], dtype=np.float32)]
    )


def _canonical_sequence(
    values: np.ndarray,
    gripper: Optional[np.ndarray] = None,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2D command sequence, got shape {values.shape}")

    commands = []
    for idx, row in enumerate(values):
        fallback = None if gripper is None else gripper[idx]
        commands.append(_canonical_command(row, fallback))
    return np.stack(commands, axis=0).astype(np.float32)


def load_episode(episode_path: Path, source: str) -> EpisodeData:
    _log_step(f"Loading episode file: {episode_path}")
    with h5py.File(episode_path, "r") as f:
        if "observations/qpos" not in f:
            raise KeyError(f"{episode_path} is missing /observations/qpos")
        qpos_raw = f["observations/qpos"][:]
        gripper = f["observations/gripper"][:] if "observations/gripper" in f else None
        qpos = _canonical_sequence(qpos_raw, gripper)

        if source == "actions":
            if "actions" not in f:
                raise KeyError(f"{episode_path} is missing /actions; use --source qpos to replay qpos")
            actions = _canonical_sequence(f["actions"][:], gripper)
        elif source == "qpos":
            actions = qpos
        else:
            raise ValueError(f"Unsupported replay source: {source}")

        rgb = f["observations/rgb"][:] if "observations/rgb" in f else None
        depth = f["observations/depth"][:] if "observations/depth" in f else None
        timestamps = f["timestamps"][:] if "timestamps" in f else None
        hz_attr = f.attrs.get("hz", None)
        hz = int(hz_attr) if hz_attr is not None else None

    if actions.shape[0] != qpos.shape[0]:
        min_len = min(actions.shape[0], qpos.shape[0])
        actions = actions[:min_len]
        qpos = qpos[:min_len]
        if rgb is not None:
            rgb = rgb[:min_len]
        if depth is not None:
            depth = depth[:min_len]
        if timestamps is not None:
            timestamps = timestamps[:min_len]

    _log_step("Episode loaded.")
    return EpisodeData(
        path=episode_path,
        qpos=qpos,
        actions=actions,
        rgb=rgb,
        depth=depth,
        timestamps=timestamps,
        hz=hz,
    )


class URRTDEReplayInterface:
    def __init__(
        self,
        robot_ip: str,
        *,
        use_gripper: bool,
        gripper_backend: str,
        gripper_serial_port: str,
        gripper_ip: str,
        gripper_tcp_port: int,
        auto_calibrate_gripper: bool,
        velocity: float,
        acceleration: float,
        lookahead_time: float,
        gain: int,
    ) -> None:
        import rtde_control
        import rtde_receive

        _log_step(f"Connecting RTDE control: {robot_ip}")
        self.control = rtde_control.RTDEControlInterface(robot_ip)
        _log_step("RTDE control connected.")
        _log_step(f"Connecting RTDE receive: {robot_ip}")
        self.receive = rtde_receive.RTDEReceiveInterface(robot_ip)
        _log_step("RTDE receive connected.")
        self.velocity = velocity
        self.acceleration = acceleration
        self.lookahead_time = lookahead_time
        self.gain = gain
        self.gripper = None
        self.last_gripper = None

        if use_gripper:
            _log_step("Connecting gripper...")
            self.gripper = self._connect_gripper(
                gripper_backend,
                gripper_serial_port,
                gripper_ip,
                gripper_tcp_port,
                auto_calibrate_gripper,
            )
            _log_step("Gripper connected.")

    @staticmethod
    def _connect_gripper(
        backend: str,
        serial_port: str,
        ip: str,
        tcp_port: int,
        auto_calibrate: bool,
    ):
        if backend == "usb":
            from gello.robots.py_robotiq_gripper import RobotiqGripper

            gripper = RobotiqGripper()
            _log_step(f"Opening USB gripper serial port: {serial_port}")
            gripper.connect(serial_port)
            print(f"USB gripper connected on {serial_port}")
            if auto_calibrate and hasattr(gripper, "activate"):
                _log_step("Activating USB gripper...")
                gripper.activate()
                _log_step("USB gripper activated.")
            return gripper

        if backend == "tcp":
            from gello.robots.robotiq_gripper import RobotiqGripper

            gripper = RobotiqGripper()
            _log_step(f"Opening TCP gripper connection: {ip}:{tcp_port}")
            gripper.connect(ip, tcp_port)
            _log_step("Activating/calibrating TCP gripper...")
            gripper.activate(auto_calibrate=auto_calibrate)
            print(f"TCP gripper connected at {ip}:{tcp_port}")
            return gripper

        raise ValueError(f"Unsupported gripper backend: {backend}")

    def current_arm_joints(self) -> np.ndarray:
        return np.asarray(self.receive.getActualQ(), dtype=np.float32)

    def current_command_state(self) -> np.ndarray:
        arm = self.current_arm_joints()
        gripper = np.float32(0.0)
        if self.gripper is not None:
            try:
                gripper = np.float32(self.gripper.get_current_position() / 255.0)
            except Exception:
                if self.last_gripper is not None:
                    gripper = np.float32(self.last_gripper)
        return np.concatenate([arm, np.array([np.clip(gripper, 0.0, 1.0)], dtype=np.float32)])

    def command(self, command: np.ndarray, dt: float, *, gripper_deadband: float) -> None:
        command = _canonical_command(command)
        target_arm = command[:UR_ARM_DOF].astype(float).tolist()
        period = self.control.initPeriod()
        self.control.servoJ(
            target_arm,
            self.velocity,
            self.acceleration,
            dt,
            self.lookahead_time,
            self.gain,
        )
        if self.gripper is not None:
            self.command_gripper(float(command[-1]), deadband=gripper_deadband)
        self.control.waitPeriod(period)

    def command_gripper(self, gripper: float, *, deadband: float = 0.0) -> None:
        if self.gripper is None:
            return
        gripper = float(np.clip(gripper, 0.0, 1.0))
        if self.last_gripper is None or abs(gripper - self.last_gripper) >= deadband:
            self.gripper.move(int(gripper * 255), 255, 10)
            self.last_gripper = gripper

    def move_arm_smooth(self, target_arm: np.ndarray, duration: float, hz: int) -> None:
        target_arm = np.asarray(target_arm, dtype=np.float32).reshape(-1)[:UR_ARM_DOF]
        current = self.current_arm_joints()
        steps = max(1, int(duration * hz))
        dt = 1.0 / float(hz)
        for arm in np.linspace(current, target_arm, steps):
            gripper = 0.0 if self.last_gripper is None else self.last_gripper
            self.command(np.concatenate([arm, np.array([gripper])]), dt, gripper_deadband=2.0)
        self.stop_servo()

    def stop_servo(self) -> None:
        for method_name in ("servoStop", "stopScript"):
            method = getattr(self.control, method_name, None)
            if method is None:
                continue
            try:
                method()
            except TypeError:
                method(0.5)
            except Exception:
                pass

    def close(self) -> None:
        self.stop_servo()
        if self.gripper is not None:
            try:
                self.gripper.disconnect()
            except Exception:
                pass


def _format_vector(values: Optional[np.ndarray], precision: int = 3) -> str:
    if values is None:
        return "n/a"
    return np.array2string(np.asarray(values).reshape(-1), precision=precision, separator=", ")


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


def _image_panel(
    title: str,
    rgb: Optional[np.ndarray],
    depth: Optional[np.ndarray],
    lines: list[str],
    *,
    width: int = 640,
    height: int = 480,
) -> np.ndarray:
    import cv2

    if rgb is None:
        image = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.putText(
            image,
            "WAITING FOR CAMERA...",
            (int(width * 0.1), int(height / 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        rgb_bgr = np.asarray(rgb)[:, :, ::-1].copy()
        image = rgb_bgr
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    label_color = (0, 255, 0) if "Collected" in title or "START" in title else (0, 0, 255)
    cv2.putText(image, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, label_color, 2, cv2.LINE_AA)

    overlay = image.copy()
    panel_height = 30 + 22 * len(lines)
    cv2.rectangle(overlay, (0, height - panel_height), (width, height), (18, 18, 18), thickness=-1)
    cv2.addWeighted(overlay, 0.55, image, 0.45, 0, image)
    y = height - panel_height + 24
    for line in lines:
        cv2.putText(image, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (225, 225, 225), 1, cv2.LINE_AA)
        y += 22
    return image


def _rgb_panel_size(episode: EpisodeData) -> tuple[int, int]:
    if episode.rgb is None:
        return 640, 480
    height, width = episode.rgb[0].shape[:2]
    return int(width), int(height)


def _build_layout_check_frame(
    live_rgb: Optional[np.ndarray],
    live_depth: Optional[np.ndarray],
    live_state: Optional[np.ndarray],
    episode: EpisodeData,
    frame_idx: int,
    scale: float,
) -> np.ndarray:
    import cv2

    frame_idx = int(np.clip(frame_idx, 0, episode.qpos.shape[0] - 1))
    data_state = episode.qpos[frame_idx]
    action = episode.actions[frame_idx]

    data_lines = [
        f"frame: {frame_idx + 1}/{episode.qpos.shape[0]}",
        f"qpos: {_format_vector(data_state[:UR_ARM_DOF])}",
        f"gripper: {data_state[-1]:.3f}",
        f"action: {_format_vector(action)}",
    ]
    if live_state is None:
        live_lines = [
            "robot: not connected yet",
            "press s to connect and start",
            "use --no-layout-camera if camera blocks",
        ]
    else:
        delta = live_state - data_state
        live_lines = [
            f"qpos: {_format_vector(live_state[:UR_ARM_DOF])}",
            f"gripper: {live_state[-1]:.3f}",
            f"arm delta max: {np.max(np.abs(delta[:UR_ARM_DOF])):.4f} rad",
            f"gripper delta: {delta[-1]:+.4f}",
        ]

    collected_rgb = episode.rgb[frame_idx] if episode.rgb is not None else None
    panel_width, panel_height = _rgb_panel_size(episode)
    data_panel = _image_panel(
        "START POS" if frame_idx == 0 else f"REPLAY: {frame_idx}/{episode.qpos.shape[0]}",
        collected_rgb,
        None,
        data_lines,
        width=panel_width,
        height=panel_height,
    )
    live_panel = _image_panel(
        "LIVE OBSERVATION",
        live_rgb,
        None,
        live_lines,
        width=panel_width,
        height=panel_height,
    )
    frame = np.hstack((data_panel, live_panel))

    footer_h = 42
    footer = np.full((footer_h, frame.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(
        footer,
        "s=start replay   q=quit   n/p=next/previous collected frame",
        (16, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (185, 185, 185),
        1,
        cv2.LINE_AA,
    )
    frame = np.vstack([frame, footer])
    if scale != 1.0:
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return frame


def _open_layout_camera(args: argparse.Namespace):
    if not args.layout_camera:
        _log_step("Layout camera disabled.")
        return None

    from gello.cameras.realsense_camera import RealSenseCamera, get_device_ids

    camera_device_id = args.camera_device_id
    if camera_device_id is None:
        _log_step("Scanning host USB RealSense device ids with GELLO camera code...")
        device_ids = get_device_ids()
        if not device_ids:
            raise RuntimeError(
                "No USB RealSense devices found on host machine. "
                "Check the camera USB connection or pass --camera-device-id if known."
            )
        camera_device_id = device_ids[0]
        print(f"Using first RealSense device for layout check: {camera_device_id}")
    _log_step(f"Opening RealSense camera: {camera_device_id}")
    camera = RealSenseCamera(device_id=camera_device_id, flip=args.camera_flip)
    _log_step("RealSense camera opened.")
    return camera


def _close_layout_camera(camera) -> None:
    if camera is None:
        return
    if hasattr(camera, "close"):
        try:
            camera.close()
        except Exception:
            pass
        return
    if hasattr(camera, "_pipeline"):
        try:
            camera._pipeline.stop()
        except Exception:
            pass


def _show_layout_check(
    args: argparse.Namespace,
    robot: Optional[URRTDEReplayInterface],
    episode: EpisodeData,
) -> bool:
    import cv2

    camera = None
    frame_idx = int(np.clip(args.layout_frame, 0, episode.qpos.shape[0] - 1))
    try:
        print("READY. Press 's' to start replay.")
        cv2.namedWindow("Teleop System", cv2.WINDOW_NORMAL)
        initial_frame = _build_layout_check_frame(None, None, None, episode, frame_idx, args.layout_scale)
        cv2.imshow("Teleop System", initial_frame)
        cv2.waitKey(1)
        while True:
            live_rgb = None
            live_depth = None
            if args.layout_camera:
                if camera is None:
                    try:
                        print("Opening layout camera...")
                        camera = _open_layout_camera(args)
                    except Exception as exc:
                        print(f"Layout camera unavailable: {exc}")
                        args.layout_camera = False
                if camera is not None:
                    live_rgb, live_depth = camera.read()
            live_state = None if robot is None else robot.current_command_state()
            frame = _build_layout_check_frame(live_rgb, live_depth, live_state, episode, frame_idx, args.layout_scale)
            cv2.imshow("Teleop System", frame)
            key = cv2.waitKey(50) & 0xFF
            if key in (ord("s"), ord("c"), ord(" ")):
                return True
            if key == ord("q") or key == 27:
                return False
            if key == ord("n"):
                frame_idx = min(frame_idx + 1, episode.qpos.shape[0] - 1)
            if key == ord("p"):
                frame_idx = max(frame_idx - 1, 0)
    finally:
        _close_layout_camera(camera)
        cv2.destroyWindow("Teleop System")


def _read_camera_frame(camera) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if camera is None:
        return None, None
    _log_step("Reading camera frame...")
    frame = camera.read()
    _log_step("Camera frame read.")
    return frame


def _draw_frame(
    frame: np.ndarray,
    frame_idx: int,
    total_frames: int,
    command: np.ndarray,
    scale: float,
) -> np.ndarray:
    import cv2

    display = np.asarray(frame).copy()
    if display.ndim == 3 and display.shape[-1] == 3:
        display = display[:, :, ::-1]
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (display.shape[1], 92), (18, 18, 18), thickness=-1)
    cv2.addWeighted(overlay, 0.55, display, 0.45, 0, display)
    cv2.putText(
        display,
        f"Replay {frame_idx + 1}/{total_frames}",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (80, 220, 80),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        display,
        f"arm {np.array2string(command[:UR_ARM_DOF], precision=2, separator=', ')}",
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        display,
        f"gripper {command[-1]:.3f}    q=quit",
        (12, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 200, 255),
        1,
        cv2.LINE_AA,
    )
    if scale != 1.0:
        display = cv2.resize(display, None, fx=scale, fy=scale)
    return display


def _draw_replay_gui(
    replay_rgb: Optional[np.ndarray],
    live_rgb: Optional[np.ndarray],
    frame_idx: int,
    total_frames: int,
    command: np.ndarray,
    scale: float,
) -> np.ndarray:
    import cv2

    if replay_rgb is None:
        replay = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(replay, "NO REPLAY IMAGE", (64, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        replay = np.asarray(replay_rgb)[:, :, ::-1].copy()

    h, w = replay.shape[:2]
    if live_rgb is None:
        live = np.zeros_like(replay)
        cv2.putText(
            live,
            "WAITING FOR CAMERA...",
            (int(w * 0.1), int(h / 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        live = np.asarray(live_rgb)[:, :, ::-1].copy()
        live = cv2.resize(live, (w, h), interpolation=cv2.INTER_AREA)

    cv2.putText(
        replay,
        f"REPLAYING: {frame_idx}/{total_frames}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(live, "LIVE OBSERVATION", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(
        replay,
        f"arm {np.array2string(command[:UR_ARM_DOF], precision=2, separator=', ')}",
        (10, h - 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        replay,
        f"gripper {command[-1]:.3f}    q=quit",
        (10, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )

    combined = np.hstack((replay, live))
    if scale != 1.0:
        combined = cv2.resize(
            combined,
            (max(1, int(combined.shape[1] * scale)), max(1, int(combined.shape[0] * scale))),
            interpolation=cv2.INTER_LINEAR,
        )
    return combined


def _print_episode_summary(episode: EpisodeData, dt: float) -> None:
    print(f"Episode: {episode.path}")
    print(f"Frames: {episode.actions.shape[0]}")
    print(f"Command shape: {episode.actions.shape}")
    print(f"First command: {np.array2string(episode.actions[0], precision=4, separator=', ')}")
    print(f"Last command:  {np.array2string(episode.actions[-1], precision=4, separator=', ')}")
    print(f"Replay dt: {dt:.4f}s ({1.0 / dt:.1f} Hz)")


def _confirm_or_exit(args: argparse.Namespace, episode: EpisodeData, dt: float) -> None:
    _print_episode_summary(episode, dt)
    if args.dry_run:
        return
    if args.yes:
        return
    response = input("Move the real robot through this episode? Type 'yes' to continue: ")
    if response.strip().lower() != "yes":
        raise SystemExit("Replay cancelled.")


def replay_episode(args: argparse.Namespace) -> None:
    _log_step("Selecting episode file...")
    episode_file = select_episode_file(Path(args.path), args.episode)
    episode = load_episode(episode_file, args.source)
    hz = args.hz or episode.hz or 30
    dt = 1.0 / float(hz)
    if args.layout_check:
        _print_episode_summary(episode, dt)
    else:
        _confirm_or_exit(args, episode, dt)

    if args.dry_run:
        print("Dry run complete; no robot commands were sent.")
        return

    robot = None
    camera = None
    try:
        if args.layout_check:
            _log_step("Opening layout check GUI...")
            should_continue = _show_layout_check(args, None, episode)
            _log_step(f"Layout check closed. continue={should_continue}")
            if args.layout_check_only or not should_continue:
                print("Layout check complete; no replay commands were sent.")
                return

        _log_step(f"Connecting to UR robot at {args.robot_ip}...")
        robot = URRTDEReplayInterface(
            args.robot_ip,
            use_gripper=not args.no_gripper,
            gripper_backend=args.gripper_backend,
            gripper_serial_port=args.gripper_serial_port,
            gripper_ip=args.gripper_ip,
            gripper_tcp_port=args.gripper_tcp_port,
            auto_calibrate_gripper=args.auto_calibrate_gripper,
            velocity=args.velocity,
            acceleration=args.acceleration,
            lookahead_time=args.lookahead_time,
            gain=args.gain,
        )
        _log_step("Robot connected.")

        if args.preview and args.layout_camera:
            _log_step("Opening preview camera...")
            camera = _open_layout_camera(args)

        if args.open_gripper_first and not args.no_gripper:
            _log_step("Opening gripper before replay...")
            robot.command(np.concatenate([robot.current_arm_joints(), np.array([0.0])]), dt, gripper_deadband=0.0)
            time.sleep(0.5)
            _log_step("Initial gripper open command finished.")

        if args.move_to_start:
            _log_step("Moving to episode start...")
            start_command = episode.qpos[0] if args.start_source == "qpos" else episode.actions[0]
            _log_step("Commanding start gripper position...")
            robot.command_gripper(float(start_command[-1]), deadband=0.0)
            _log_step("Commanding smooth arm move to start...")
            robot.move_arm_smooth(start_command[:UR_ARM_DOF], args.start_duration, hz)
            _log_step("Move to episode start finished.")

        _log_step("Starting replay loop. Press q in the preview window to stop.")
        total_frames = episode.actions.shape[0]
        for frame_idx, command in enumerate(episode.actions):
            if frame_idx == 0:
                _log_step("Sending first replay command...")
            cycle_start = time.perf_counter()
            robot.command(command, dt, gripper_deadband=args.gripper_deadband)
            if frame_idx == 0:
                _log_step("First replay command sent.")

            if args.preview:
                import cv2

                live_rgb, _live_depth = _read_camera_frame(camera)
                replay_rgb = episode.rgb[frame_idx] if episode.rgb is not None else None
                display = _draw_replay_gui(replay_rgb, live_rgb, frame_idx, total_frames, command, args.scale)
                cv2.imshow("Teleop System", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            remaining = dt - (time.perf_counter() - cycle_start)
            if remaining > 0:
                time.sleep(remaining)
    finally:
        _close_layout_camera(camera)
        if robot is not None:
            robot.close()
        if args.preview:
            try:
                import cv2

                cv2.destroyAllWindows()
            except Exception:
                pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay GELLO collect.py HDF5 episodes on a UR10e.")
    parser.add_argument("--path", required=True, help="Episode file or folder containing episode_*.hdf5 files.")
    parser.add_argument("--episode", type=int, default=None, help="Episode id to replay when --path is a folder.")
    parser.add_argument("--list", action="store_true", help="List episodes and exit.")
    parser.add_argument("--source", choices=("actions", "qpos"), default="actions", help="Replay stored actions or observed qpos.")
    parser.add_argument("--hz", type=int, default=None, help="Replay frequency. Defaults to episode attr hz or 30.")
    parser.add_argument("--robot-ip", default="192.168.1.9")
    parser.add_argument("--no-gripper", action="store_true", help="Only replay arm joints.")
    parser.add_argument(
        "--gripper-backend",
        choices=("usb", "tcp"),
        default="usb",
        help="How to connect to the Robotiq gripper. Defaults to the host USB serial connection.",
    )
    parser.add_argument(
        "--gripper-serial-port",
        default="/dev/ttyUSB0",
        help="USB serial port for the directly connected Robotiq gripper.",
    )
    parser.add_argument("--gripper-ip", default="192.168.1.10", help="Robotiq TCP IP when --gripper-backend=tcp.")
    parser.add_argument(
        "--gripper-tcp-port",
        type=int,
        default=63352,
        help="Robotiq TCP port when --gripper-backend=tcp.",
    )
    parser.add_argument(
        "--auto-calibrate-gripper",
        action="store_true",
        help="Activate/calibrate the gripper on connect when supported.",
    )
    parser.add_argument("--open-gripper-first", action="store_true")
    parser.add_argument("--move-to-start", action="store_true", default=True)
    parser.add_argument("--no-move-to-start", dest="move_to_start", action="store_false")
    parser.add_argument("--start-source", choices=("qpos", "actions"), default="qpos")
    parser.add_argument("--start-duration", type=float, default=4.0)
    parser.add_argument("--velocity", type=float, default=0.5)
    parser.add_argument("--acceleration", type=float, default=0.5)
    parser.add_argument("--lookahead-time", type=float, default=0.2)
    parser.add_argument("--gain", type=int, default=100)
    parser.add_argument("--gripper-deadband", type=float, default=0.01)
    parser.add_argument(
        "--preview",
        dest="preview",
        action="store_true",
        default=True,
        help="Show the Teleop System replay/live GUI while replaying.",
    )
    parser.add_argument(
        "--no-preview",
        dest="preview",
        action="store_false",
        help="Disable the replay/live GUI during replay.",
    )
    parser.add_argument("--scale", type=float, default=0.7, help="Preview scale.")
    parser.add_argument(
        "--layout-check",
        dest="layout_check",
        action="store_true",
        default=True,
        help="Before replay, show live observation beside collected data to confirm experiment layout.",
    )
    parser.add_argument(
        "--no-layout-check",
        dest="layout_check",
        action="store_false",
        help="Skip the Teleop System layout confirmation GUI.",
    )
    parser.add_argument(
        "--layout-check-only",
        action="store_true",
        help="Show the layout comparison and exit without replaying.",
    )
    parser.add_argument(
        "--layout-frame",
        type=int,
        default=0,
        help="Collected frame index used first in the layout comparison.",
    )
    parser.add_argument(
        "--layout-scale",
        type=float,
        default=0.7,
        help="Display scale for the layout comparison window.",
    )
    parser.add_argument(
        "--layout-camera",
        dest="layout_camera",
        action="store_true",
        default=True,
        help="Read the current RealSense image for layout comparison.",
    )
    parser.add_argument(
        "--no-layout-camera",
        dest="layout_camera",
        action="store_false",
        help="Compare robot state only, without reading the RealSense camera.",
    )
    parser.add_argument("--camera-device-id", default=None, help="RealSense device id for layout comparison.")
    parser.add_argument("--camera-flip", action="store_true", help="Flip RealSense image during layout comparison.")
    parser.add_argument("--dry-run", action="store_true", help="Load and summarize episode without commanding robot.")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.layout_check_only:
        args.layout_check = True
    if args.list:
        list_episodes(Path(args.path))
        return
    replay_episode(args)


if __name__ == "__main__":
    main()
