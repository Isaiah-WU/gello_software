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


@dataclass
class EpisodeData:
    path: Path
    qpos: np.ndarray
    actions: np.ndarray
    rgb: Optional[np.ndarray]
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
        timestamps = f["timestamps"][:] if "timestamps" in f else None
        hz_attr = f.attrs.get("hz", None)
        hz = int(hz_attr) if hz_attr is not None else None

    if actions.shape[0] != qpos.shape[0]:
        min_len = min(actions.shape[0], qpos.shape[0])
        actions = actions[:min_len]
        qpos = qpos[:min_len]
        if rgb is not None:
            rgb = rgb[:min_len]
        if timestamps is not None:
            timestamps = timestamps[:min_len]

    return EpisodeData(
        path=episode_path,
        qpos=qpos,
        actions=actions,
        rgb=rgb,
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

        self.control = rtde_control.RTDEControlInterface(robot_ip)
        self.receive = rtde_receive.RTDEReceiveInterface(robot_ip)
        self.velocity = velocity
        self.acceleration = acceleration
        self.lookahead_time = lookahead_time
        self.gain = gain
        self.gripper = None
        self.last_gripper = None

        if use_gripper:
            self.gripper = self._connect_gripper(
                gripper_backend,
                gripper_serial_port,
                gripper_ip,
                gripper_tcp_port,
                auto_calibrate_gripper,
            )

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
            gripper.connect(serial_port)
            print(f"USB gripper connected on {serial_port}")
            if auto_calibrate and hasattr(gripper, "activate"):
                gripper.activate()
            return gripper

        if backend == "tcp":
            from gello.robots.robotiq_gripper import RobotiqGripper

            gripper = RobotiqGripper()
            gripper.connect(ip, tcp_port)
            gripper.activate(auto_calibrate=auto_calibrate)
            print(f"TCP gripper connected at {ip}:{tcp_port}")
            return gripper

        raise ValueError(f"Unsupported gripper backend: {backend}")

    def current_arm_joints(self) -> np.ndarray:
        return np.asarray(self.receive.getActualQ(), dtype=np.float32)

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


def _confirm_or_exit(args: argparse.Namespace, episode: EpisodeData, dt: float) -> None:
    print(f"Episode: {episode.path}")
    print(f"Frames: {episode.actions.shape[0]}")
    print(f"Command shape: {episode.actions.shape}")
    print(f"First command: {np.array2string(episode.actions[0], precision=4, separator=', ')}")
    print(f"Last command:  {np.array2string(episode.actions[-1], precision=4, separator=', ')}")
    print(f"Replay dt: {dt:.4f}s ({1.0 / dt:.1f} Hz)")
    if args.dry_run:
        return
    if args.yes:
        return
    response = input("Move the real robot through this episode? Type 'yes' to continue: ")
    if response.strip().lower() != "yes":
        raise SystemExit("Replay cancelled.")


def replay_episode(args: argparse.Namespace) -> None:
    episode_file = select_episode_file(Path(args.path), args.episode)
    episode = load_episode(episode_file, args.source)
    hz = args.hz or episode.hz or 30
    dt = 1.0 / float(hz)
    _confirm_or_exit(args, episode, dt)

    if args.dry_run:
        print("Dry run complete; no robot commands were sent.")
        return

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

    try:
        if args.open_gripper_first and not args.no_gripper:
            robot.command(np.concatenate([robot.current_arm_joints(), np.array([0.0])]), dt, gripper_deadband=0.0)
            time.sleep(0.5)

        if args.move_to_start:
            print("Moving to episode start...")
            start_command = episode.qpos[0] if args.start_source == "qpos" else episode.actions[0]
            robot.command_gripper(float(start_command[-1]), deadband=0.0)
            robot.move_arm_smooth(start_command[:UR_ARM_DOF], args.start_duration, hz)

        print("Replaying. Press q in the preview window to stop.")
        total_frames = episode.actions.shape[0]
        for frame_idx, command in enumerate(episode.actions):
            cycle_start = time.perf_counter()
            robot.command(command, dt, gripper_deadband=args.gripper_deadband)

            if args.preview and episode.rgb is not None:
                import cv2

                display = _draw_frame(episode.rgb[frame_idx], frame_idx, total_frames, command, args.scale)
                cv2.imshow("gello_replay", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            remaining = dt - (time.perf_counter() - cycle_start)
            if remaining > 0:
                time.sleep(remaining)
    finally:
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
    parser.add_argument("--preview", action="store_true", help="Show recorded RGB while replaying.")
    parser.add_argument("--scale", type=float, default=1.0, help="Preview scale.")
    parser.add_argument("--dry-run", action="store_true", help="Load and summarize episode without commanding robot.")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.list:
        list_episodes(Path(args.path))
        return
    replay_episode(args)


if __name__ == "__main__":
    main()
