"""Solution 2: slow auto-align engagement (慢速自动对齐 / soft-start).

Self-contained variant of collect.py. Pressing 'r' starts an automatic, slow
interpolation of the follower toward the leader's current pose; once the arm
error drops below engage_align_threshold the controller switches to normal
teleoperation and recording begins. This removes the start-up jump by closing
the leader/follower gap at a controlled, gentle speed instead of rushing at the
normal delta-clip rate.

Safety (the auto-move travels on its own, without the operator in the loop):
  * Distance cap (enforced for the whole move): 'r' is REFUSED if the leader is
    farther than engage_max_align_dist from the follower, AND the same cap is
    re-checked every iteration during auto-align -- if the leader is yanked or
    drifts beyond the cap mid-move, auto-align aborts back to hold. So the robot
    never auto-travels a long, unsupervised path to an arbitrary pose.
  * Speed cap: during auto-align every per-step arm delta is clipped to
    engage_align_speed (rad/step), much slower than normal teleop. This bounds
    velocity; total travel distance is bounded by the distance re-gate above.
  * No frames are recorded during auto-align; the episode starts clean once the
    controller is actually tracking.

State machine:  hold  --r-->  align(auto-move)  --(aligned)-->  record
                  ^---------------d/s-----------------------------^

This file leaves collect.py untouched. Rename to collect.py (or run with a
launcher) to use it.
"""

import datetime
import glob
import concurrent.futures
import multiprocessing
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

import h5py
import numpy as np
import tyro

from gello.cameras.realsense_camera import RealSenseCamera, get_device_ids
from gello.agents.agent import Agent
from gello.env import RobotEnv
from gello.robots.robot import PrintRobot
from gello.utils.control_utils import move_to_start_position
from gello.utils.launch_utils import instantiate_from_dict
from gello.zmq_core.robot_node import ZMQClientRobot

# 6 arm joints + gripper fully open (0.0 = open)
UR10E_RESET_JOINTS_DEG = [0.00, -82.85, -122.92, -64.39, 90.26, -87.38]
UR10E_RESET_GRIPPER_OPEN = 0.0


@dataclass
class Args:
    agent: str = "none"
    robot_port: int = 30004
    hostname: str = "192.168.1.103"
    robot_type: Optional[str] = None
    hz: int = 30
    start_joints: Optional[Tuple[float, ...]] = None

    gello_port: Optional[str] = None
    mock: bool = False
    verbose: bool = False

    path_to_save: str = "~/demo1"
    scale: float = 1.0
    max_joint_delta: float = 0.1
    # Larger per-step delta for wrist rotation joints to make rotation follow faster
    max_joint_delta_wrist: float = 0.2
    # Indices (0-based) of arm joints treated as wrist/rotation joints
    wrist_joint_ids: Tuple[int, ...] = (3, 4, 5)

    camera_device_id: Optional[str] = None
    camera_flip: bool = False

    # UI display scale factor (does not affect recorded resolution)
    ui_scale: float = 2.0
    # Number of arm joints (gripper is excluded from delta clipping)
    arm_dofs: int = 6
    # Max joint delta per step when returning to start position (rad); smaller = slower
    reset_joint_delta: float = 0.1

    # Save episodes asynchronously to keep teleop responsive
    async_save: bool = True
    # Saving backend: thread or process (process is best effort; larger overhead)
    save_backend: str = "thread"
    # Max number of background saves allowed before blocking
    max_pending_saves: int = 1

    # --- Solution 2: slow auto-align engagement -----------------------------
    # Per-step arm delta (rad) during auto-align. Smaller = gentler/slower.
    # e.g. 0.02 rad/step @ 30 Hz ~= 0.6 rad/s (vs ~3 rad/s normal clip speed).
    engage_align_speed: float = 0.02
    # Auto-align is considered complete once max per-arm-joint error <= this.
    engage_align_threshold: float = 0.05
    # Hard safety cap: refuse to start auto-align if the leader is farther than
    # this (rad, max per arm joint) from the follower. Prevents long unsupervised
    # auto-travel to an arbitrary leader pose.
    engage_max_align_dist: float = 0.6

    def __post_init__(self):
        if self.start_joints is not None:
            self.start_joints = np.asarray(self.start_joints, dtype=np.float32)


def _build_agent_cfg(args: Args, robot_num_dofs: int) -> Dict[str, Any]:
    if args.agent == "gello":
        gello_port = args.gello_port
        if gello_port is None:
            usb_ports = glob.glob(
                "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTB2QCX0-if00-port0"
            )
            print(f"Found {len(usb_ports)} gello ports")
            if len(usb_ports) > 0:
                gello_port = usb_ports[0]
                print(f"Using gello port: {gello_port}")
            else:
                raise ValueError(
                    "No gello port found, please specify --gello-port or plug in gello"
                )

        return {
            "_target_": "gello.agents.gello_agent.GelloAgent",
            "port": gello_port,
            "start_joints": args.start_joints,
        }

    if args.agent == "quest":
        return {
            "_target_": "gello.agents.quest_agent.SingleArmQuestAgent",
            "robot_type": args.robot_type,
            "which_hand": "l",
        }

    if args.agent == "spacemouse":
        return {
            "_target_": "gello.agents.spacemouse_agent.SpacemouseAgent",
            "robot_type": args.robot_type,
            "verbose": args.verbose,
        }

    if args.agent in {"dummy", "none"}:
        return {
            "_target_": "gello.agents.agent.DummyAgent",
            "num_dofs": robot_num_dofs,
        }

    raise ValueError(f"Invalid agent name: {args.agent}")


def _prepare_depth_vis(depth: np.ndarray) -> np.ndarray:
    import cv2

    depth_2d = depth.squeeze(-1).astype(np.float32)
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


def _build_preview_frame(
    rgb: np.ndarray,
    depth: np.ndarray,
    mode: str,
    frame_count: int,
    episode_id: int,
    align_err: Optional[float] = None,
    align_thresh: Optional[float] = None,
    align_worst: Optional[int] = None,
    ui_scale: float = 1.5,
) -> np.ndarray:
    import cv2

    depth_vis = _prepare_depth_vis(depth)
    # Keep a clean copy for recording; work on a display copy
    rgb_bgr = rgb[:, :, ::-1].copy()
    preview = np.hstack([rgb_bgr, depth_vis])

    H, W = preview.shape[:2]

    # Semi-transparent dark panel behind the status text
    overlay = preview.copy()
    panel_h = 128
    cv2.rectangle(overlay, (0, 0), (W, panel_h), (18, 18, 18), thickness=-1)
    cv2.addWeighted(overlay, 0.55, preview, 0.45, 0, preview)

    # Mode-dependent accent + label (hold=green, align=amber, record=red)
    if mode == "record":
        accent_color = (0, 60, 220)
        mode_text = "[REC]"
        mode_color = (80, 80, 255)
    elif mode == "align":
        accent_color = (0, 170, 230)
        mode_text = "[AUTO-ALIGN]"
        mode_color = (60, 200, 250)
    else:
        accent_color = (0, 180, 60)
        mode_text = "[HOLD]"
        mode_color = (80, 220, 80)

    # Thin accent line at the bottom of the panel
    cv2.line(preview, (0, panel_h), (W, panel_h), accent_color, 2)

    cv2.putText(
        preview, mode_text, (12, 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.88, mode_color, 2, cv2.LINE_AA,
    )
    cv2.putText(
        preview,
        f"Episode {episode_id}   |   Frames {frame_count}",
        (12, 64),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (210, 210, 210), 1, cv2.LINE_AA,
    )

    if mode == "align" and align_err is not None:
        thresh_txt = f"{align_thresh:.3f}" if align_thresh is not None else "?"
        worst_txt = f"  worst J{align_worst}" if (align_worst is not None and align_worst >= 0) else ""
        cv2.putText(
            preview,
            f"auto-align err {align_err:.3f} / thresh {thresh_txt} rad{worst_txt}",
            (12, 94),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 200, 250), 1, cv2.LINE_AA,
        )
        cv2.putText(
            preview,
            "Robot moving slowly to the leader -- keep clear of the arm.",
            (12, 118),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (170, 170, 170), 1, cv2.LINE_AA,
        )
    else:
        cv2.putText(
            preview,
            "r=engage  s=save  x=reset  d=cancel/discard  q=quit",
            (12, 94),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 160, 160), 1, cv2.LINE_AA,
        )

    # Scale the display window (recorded data stays at original resolution)
    if ui_scale != 1.0:
        new_w = max(1, int(W * ui_scale))
        new_h = max(1, int(H * ui_scale))
        preview = cv2.resize(preview, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    return preview


def _next_episode_id(save_dir: Path) -> int:
    existing = sorted(save_dir.glob("episode_*.hdf5"))
    if not existing:
        return 0

    ids = []
    for episode_file in existing:
        stem = episode_file.stem
        try:
            ids.append(int(stem.split("_")[-1]))
        except ValueError:
            continue
    return (max(ids) + 1) if ids else 0


def _action_to_qpos_gripper(action: np.ndarray, obs: Dict[str, Any]) -> np.ndarray:
    action_vec = np.asarray(action, dtype=np.float32).reshape(-1)
    gripper = np.asarray(obs.get("gripper_position", 0.0), dtype=np.float32).reshape(-1)
    gripper_val = gripper[0] if gripper.size > 0 else np.float32(0.0)

    arm = np.zeros(6, dtype=np.float32)
    arm[: min(6, action_vec.size)] = action_vec[:6]
    gripper_target = action_vec[-1] if action_vec.size >= 7 else gripper_val

    return np.concatenate([arm, np.array([gripper_target], dtype=np.float32)], axis=0)


def _save_episode_hdf5(
    save_dir: Path,
    episode_id: int,
    rgbs: List[np.ndarray],
    depths: List[np.ndarray],
    qpos: List[np.ndarray],
    gripper: List[np.ndarray],
    actions: List[np.ndarray],
    timestamps: List[float],
    args: Args,
) -> Path:
    return _save_episode_hdf5_from_lists(
        save_dir=save_dir,
        episode_id=episode_id,
        rgbs=rgbs,
        depths=depths,
        qpos=qpos,
        gripper=gripper,
        actions=actions,
        timestamps=timestamps,
        agent=args.agent,
        hz=args.hz,
        scale=args.scale,
    )


def _save_episode_hdf5_from_lists(
    save_dir: Path,
    episode_id: int,
    rgbs: List[np.ndarray],
    depths: List[np.ndarray],
    qpos: List[np.ndarray],
    gripper: List[np.ndarray],
    actions: List[np.ndarray],
    timestamps: List[float],
    agent: str,
    hz: int,
    scale: float,
) -> Path:
    return _save_episode_hdf5_payload(
        save_dir=save_dir,
        episode_id=episode_id,
        rgbs=np.stack(rgbs, axis=0).astype(np.uint8),
        depths=np.stack(depths, axis=0).astype(np.uint16),
        qpos=np.stack(qpos, axis=0).astype(np.float32),
        gripper=np.stack(gripper, axis=0).astype(np.float32),
        actions=np.stack(actions, axis=0).astype(np.float32),
        timestamps=np.asarray(timestamps, dtype=np.float64),
        agent=agent,
        hz=hz,
        scale=scale,
    )


def _save_episode_hdf5_payload(
    save_dir: Path,
    episode_id: int,
    rgbs: np.ndarray,
    depths: np.ndarray,
    qpos: np.ndarray,
    gripper: np.ndarray,
    actions: np.ndarray,
    timestamps: np.ndarray,
    agent: str,
    hz: int,
    scale: float,
) -> Path:
    save_path = save_dir / f"episode_{episode_id}.hdf5"

    with h5py.File(save_path, "w") as f:
        f.attrs["created_at"] = datetime.datetime.now().isoformat()
        f.attrs["agent"] = agent
        f.attrs["hz"] = hz
        f.attrs["scale"] = scale

        obs_group = f.create_group("observations")
        obs_group.create_dataset(
            "rgb",
            data=rgbs,
            compression="gzip",
            compression_opts=4,
        )
        obs_group.create_dataset(
            "depth",
            data=depths,
            compression="gzip",
            compression_opts=4,
        )
        obs_group.create_dataset("qpos", data=qpos)
        obs_group.create_dataset("gripper", data=gripper)

        f.create_dataset("actions", data=actions)
        f.create_dataset("timestamps", data=timestamps)

    return save_path


def _reset_episode_buffers() -> Dict[str, List[Any]]:
    return {
        "rgbs": [],
        "depths": [],
        "qpos": [],
        "gripper": [],
        "actions": [],
        "timestamps": [],
    }


def _clip_and_scale_action(
    raw_action: np.ndarray,
    current_joints: np.ndarray,
    scale: float,
    max_joint_delta: float,
    max_joint_delta_wrist: float,
    wrist_joint_ids: Tuple[int, ...],
    arm_dofs: int = 6,
) -> np.ndarray:
    n = min(arm_dofs, len(raw_action), len(current_joints))

    # Apply delta clipping only to arm joints, not to the gripper channel.
    # Allow higher per-step deltas for wrist joints to speed up rotation tracking.
    arm_delta = (raw_action[:n] - current_joints[:n]) * scale
    if arm_delta.size > 0:
        per_joint_max = np.full(n, max_joint_delta, dtype=np.float32)
        for jid in wrist_joint_ids:
            if 0 <= jid < n:
                per_joint_max[jid] = max_joint_delta_wrist
        arm_delta = np.clip(arm_delta, -per_joint_max, per_joint_max)

    command = current_joints.copy()
    command[:n] = current_joints[:n] + arm_delta

    # Gripper: pass leader value through directly, clamped to [0, 1]
    if len(raw_action) > n:
        command[n:] = np.clip(raw_action[n:], 0.0, 1.0)

    return command


def _arm_alignment_error(
    raw_action: np.ndarray, current_joints: np.ndarray, arm_dofs: int
) -> Tuple[float, int]:
    """Max absolute per-arm-joint error (rad) between leader and follower.

    Returns (max_error, worst_joint_index). Gripper channel is excluded so
    alignment is judged on arm pose only.
    """
    n = min(arm_dofs, len(raw_action), len(current_joints))
    if n <= 0:
        return 0.0, -1
    per = np.abs(
        np.asarray(raw_action, dtype=np.float32)[:n]
        - np.asarray(current_joints, dtype=np.float32)[:n]
    )
    return float(per.max()), int(per.argmax())


def _auto_align_command(
    raw_action: np.ndarray,
    current_joints: np.ndarray,
    align_speed: float,
    arm_dofs: int,
) -> np.ndarray:
    """One slow step of the follower toward the leader's arm pose.

    Arm joints move at most `align_speed` rad this step; gripper / extra
    channels are held at their current value (no gripper actuation during the
    automatic move).
    """
    command = np.asarray(current_joints, dtype=np.float32).copy()
    n = min(arm_dofs, len(raw_action), len(current_joints))
    if n > 0:
        delta = (
            np.asarray(raw_action, dtype=np.float32)[:n]
            - np.asarray(current_joints, dtype=np.float32)[:n]
        )
        delta = np.clip(delta, -align_speed, align_speed)
        command[:n] = np.asarray(current_joints, dtype=np.float32)[:n] + delta
    return command


def _gripper_toggle_state_from_obs(obs: Dict[str, Any], threshold: float = 0.5) -> float:
    gripper = np.asarray(obs.get("gripper_position", 0.0), dtype=np.float32).reshape(-1)
    gripper_val = float(gripper[0]) if gripper.size > 0 else 0.0
    return np.float32(1.0 if gripper_val >= threshold else 0.0)


def _gello_trigger_pressed(
    raw_action: np.ndarray, agent: str, arm_dofs: int, threshold: float
) -> bool:
    return (
        agent == "gello"
        and len(raw_action) > arm_dofs
        and float(np.asarray(raw_action, dtype=np.float32)[arm_dofs]) >= threshold
    )


def _maybe_apply_robot_reset_joints(env: RobotEnv, args: Args) -> None:
    # Always fall back to the default reset joints when none are given explicitly.
    # Include gripper-open so the 7-DOF shape matches when a gripper is attached.
    if args.start_joints is None:
        arm_reset = np.deg2rad(UR10E_RESET_JOINTS_DEG).astype(np.float32)
        args.start_joints = np.append(arm_reset, UR10E_RESET_GRIPPER_OPEN).astype(np.float32)

    _move_robot_to_reset_joints(env, args.start_joints)


def _move_robot_to_reset_joints(
    env: RobotEnv, start_joints: Optional[np.ndarray | Tuple[float, ...]]
) -> bool:
    if start_joints is None:
        return False

    reset_joints = np.asarray(start_joints, dtype=np.float32)
    curr_joints = np.asarray(env.get_obs()["joint_positions"], dtype=np.float32)
    n_robot = len(curr_joints)
    n_reset = len(reset_joints)

    # Pad reset target with zeros if robot has more DOFs (e.g. gripper added)
    if n_reset < n_robot:
        reset_joints = np.concatenate(
            [reset_joints, np.zeros(n_robot - n_reset, dtype=np.float32)]
        )
    elif n_reset > n_robot:
        reset_joints = reset_joints[:n_robot]

    max_delta = float(np.abs(curr_joints - reset_joints).max())
    steps = min(int(max_delta / 0.01), 100)
    if steps <= 0:
        return True

    for jnt in np.linspace(curr_joints, reset_joints, steps):
        env.step(jnt.astype(np.float32))

    return True


def _should_run_agent_start_motion(args: Args) -> bool:
    if args.agent == "gello" and args.start_joints is not None:
        return False
    return True


def main(args: Args) -> None:
    if args.mock:
        robot_client = PrintRobot(8, dont_print=True)
    else:
        robot_client = ZMQClientRobot(port=args.robot_port, host=args.hostname)

    env = RobotEnv(robot_client, control_rate_hz=args.hz, camera_dict={})

    _maybe_apply_robot_reset_joints(env, args)

    agent_cfg = _build_agent_cfg(args, robot_client.num_dofs())
    agent = cast(Agent, instantiate_from_dict(agent_cfg))

    if _should_run_agent_start_motion(args):
        moved = move_to_start_position(
            env, agent, max_delta=args.max_joint_delta, steps=25
        )
        if not moved:
            print("Failed to move to start position safely; exiting.")
            return
    else:
        print(
            "Skipping agent-based start-position check because explicit start_joints reset was applied."
        )

    if args.camera_device_id is None:
        device_ids = get_device_ids()
        if len(device_ids) == 0:
            raise RuntimeError("No RealSense devices found on host machine.")
        camera_device_id = device_ids[0]
        print(f"Using first RealSense device: {camera_device_id}")
    else:
        camera_device_id = args.camera_device_id

    camera = RealSenseCamera(device_id=camera_device_id, flip=args.camera_flip)

    import cv2

    # Pre-read one frame to know the display dimensions before opening the window
    _init_rgb, _init_depth = camera.read()
    _init_frame = _build_preview_frame(
        _init_rgb, _init_depth,
        mode="hold", frame_count=0, episode_id=0,
        ui_scale=args.ui_scale,
    )
    cv2.namedWindow("collect_rgbd", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("collect_rgbd", _init_frame.shape[1], _init_frame.shape[0])
    del _init_rgb, _init_depth, _init_frame

    save_dir = Path(args.path_to_save).expanduser()
    save_dir.mkdir(parents=True, exist_ok=True)

    episode_id = _next_episode_id(save_dir)
    # phase: "hold" -> "align" (slow auto-move) -> "record"
    phase = "hold"
    buffers = _reset_episode_buffers()
    gripper_toggle_state = np.float32(0.0)
    trigger_pressed_last = False
    gripper_toggle_threshold = 0.5

    save_executor: Optional[concurrent.futures.Executor] = None
    pending_saves: List[concurrent.futures.Future] = []
    if args.async_save:
        if args.save_backend == "process":
            # Linux can use fork for lower overhead; macOS/Windows should use spawn.
            start_method = "fork" if sys.platform.startswith("linux") else "spawn"
            ctx = multiprocessing.get_context(start_method)
            save_executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=1,
                mp_context=ctx,
            )
        else:
            save_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    print("\nCollector started (Solution 2: slow auto-align engagement).")
    print("  Robot holds the start position until you engage.")
    print("  r : start slow auto-align to the leader, then recording begins.")
    print(
        f"      (refused if the leader is farther than {args.engage_max_align_dist:.3f} rad;"
        f" moves at {args.engage_align_speed:.3f} rad/step)"
    )
    print("  s : save current episode and return to hold")
    print("  d : cancel align / discard current episode")
    print("  x : force-reset robot to start position")
    print("  q : quit")

    # Resolve the hold target once; fall back to current joints if not configured
    if args.start_joints is not None:
        hold_joints = np.asarray(args.start_joints, dtype=np.float32)
    else:
        hold_joints = None

    try:
        obs = env.get_obs()
        while True:
            # Always read the leader so its internal state stays current
            raw_action = agent.act(obs)
            current_joints = np.asarray(obs["joint_positions"], dtype=np.float32)

            # Leader<->follower arm alignment (gate + UI readout)
            align_err, align_worst = _arm_alignment_error(
                raw_action, current_joints, args.arm_dofs
            )

            # Auto-align complete -> switch to normal teleop + recording.
            if phase == "align" and align_err <= args.engage_align_threshold:
                phase = "record"
                buffers = _reset_episode_buffers()
                gripper_toggle_state = _gripper_toggle_state_from_obs(
                    obs, threshold=gripper_toggle_threshold
                )
                trigger_pressed_last = _gello_trigger_pressed(
                    raw_action, args.agent, args.arm_dofs, gripper_toggle_threshold
                )
                print(
                    f"[Episode {episode_id}] auto-align complete (err={align_err:.3f} rad); recording started."
                )

            # Safety re-gate: the distance cap must hold for the WHOLE unsupervised
            # move, not only at engage time. If the leader is yanked/drifts beyond
            # the cap during auto-align, abort back to hold instead of chasing it
            # over an unbounded total path. (align_err is already computed above.)
            if phase == "align" and align_err > args.engage_max_align_dist:
                phase = "hold"
                print(
                    f"[Episode {episode_id}] leader moved too far during auto-align "
                    f"({align_err:.3f} rad > cap {args.engage_max_align_dist:.3f}); aborting to hold."
                )

            if phase == "record":
                # Teleoperation: follow agent with delta clipping
                command = _clip_and_scale_action(
                    np.asarray(raw_action, dtype=np.float32),
                    current_joints,
                    args.scale,
                    args.max_joint_delta,
                    args.max_joint_delta_wrist,
                    args.wrist_joint_ids,
                    arm_dofs=args.arm_dofs,
                )
                if args.agent == "gello" and len(command) > args.arm_dofs:
                    trigger_pressed = (
                        float(np.asarray(raw_action, dtype=np.float32)[args.arm_dofs])
                        >= gripper_toggle_threshold
                    )
                    if trigger_pressed and not trigger_pressed_last:
                        gripper_toggle_state = np.float32(1.0 - gripper_toggle_state)
                    command[args.arm_dofs :] = gripper_toggle_state
                    trigger_pressed_last = trigger_pressed
                obs = env.step(command)
            elif phase == "align":
                # Slow automatic move toward the leader; gripper held. The speed
                # cap bounds per-step velocity; the distance re-gate above bounds
                # total unsupervised travel if the leader is yanked mid-align.
                command = _auto_align_command(
                    raw_action, current_joints, args.engage_align_speed, args.arm_dofs
                )
                # Keep trigger edge state fresh so engagement does not false-fire.
                trigger_pressed_last = _gello_trigger_pressed(
                    raw_action, args.agent, args.arm_dofs, gripper_toggle_threshold
                )
                obs = env.step(command)
            else:
                # Hold: ramp smoothly toward start position (never jump directly)
                if hold_joints is not None:
                    target = hold_joints.copy()
                    # Pad/truncate to match actual robot DOFs
                    n = len(current_joints)
                    if len(target) < n:
                        target = np.concatenate([target, np.zeros(n - len(target), dtype=np.float32)])
                    else:
                        target = target[:n]
                    delta = target - current_joints
                    max_d = float(np.abs(delta).max())
                    if max_d > args.reset_joint_delta:
                        delta = delta / max_d * args.reset_joint_delta
                    command = current_joints + delta
                else:
                    command = current_joints
                trigger_pressed_last = _gello_trigger_pressed(
                    raw_action, args.agent, args.arm_dofs, gripper_toggle_threshold
                )
                obs = env.step(command)

            rgb, depth = camera.read()

            if phase == "record":
                buffers["rgbs"].append(rgb.copy())
                buffers["depths"].append(depth.copy())
                buffers["qpos"].append(current_joints[:7].copy())
                buffers["gripper"].append(
                    np.asarray(obs.get("gripper_position", 0.0), dtype=np.float32)
                    .reshape(-1)[:1]
                    .copy()
                )
                buffers["actions"].append(_action_to_qpos_gripper(command, obs))
                buffers["timestamps"].append(datetime.datetime.now().timestamp())

            frame = _build_preview_frame(
                rgb,
                depth,
                mode=phase,
                frame_count=len(buffers["rgbs"]),
                episode_id=episode_id,
                align_err=align_err,
                align_thresh=args.engage_align_threshold,
                align_worst=align_worst,
                ui_scale=args.ui_scale,
            )
            cv2.imshow("collect_rgbd", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("r"):
                if phase == "hold":
                    if align_err > args.engage_max_align_dist:
                        print(
                            f"Leader too far for safe auto-align "
                            f"({align_err:.3f} rad > cap {args.engage_max_align_dist:.3f}). "
                            f"Move the GELLO leader closer, then press r."
                        )
                    else:
                        phase = "align"
                        print(
                            f"[Episode {episode_id}] auto-aligning to leader "
                            f"(err={align_err:.3f} rad) at {args.engage_align_speed:.3f} rad/step; "
                            f"recording starts within {args.engage_align_threshold:.3f} rad. "
                            f"Keep clear of the arm."
                        )
                elif phase == "align":
                    print("Already auto-aligning.")
                else:
                    print(f"[Episode {episode_id}] already recording.")

            elif key == ord("s"):
                if phase != "record":
                    print("No active recording to save.")
                elif len(buffers["rgbs"]) == 0:
                    phase = "hold"
                    buffers = _reset_episode_buffers()
                    print(f"[Episode {episode_id}] no frames recorded; skipped save.")
                else:
                    phase = "hold"
                    if args.async_save and save_executor is not None:
                        while len(pending_saves) >= max(1, args.max_pending_saves):
                            done = [f for f in pending_saves if f.done()]
                            if done:
                                pending_saves = [f for f in pending_saves if not f.done()]
                                break
                            pending_saves[0].result()
                            pending_saves = [f for f in pending_saves if not f.done()]

                        future = save_executor.submit(
                            _save_episode_hdf5_from_lists,
                            save_dir,
                            episode_id,
                            buffers["rgbs"],
                            buffers["depths"],
                            buffers["qpos"],
                            buffers["gripper"],
                            buffers["actions"],
                            buffers["timestamps"],
                            args.agent,
                            args.hz,
                            args.scale,
                        )
                        pending_saves.append(future)
                        print(
                            f"[Episode {episode_id}] queued save of {len(buffers['rgbs'])} frames."
                        )
                    else:
                        save_path = _save_episode_hdf5(
                            save_dir=save_dir,
                            episode_id=episode_id,
                            rgbs=buffers["rgbs"],
                            depths=buffers["depths"],
                            qpos=buffers["qpos"],
                            gripper=buffers["gripper"],
                            actions=buffers["actions"],
                            timestamps=buffers["timestamps"],
                            args=args,
                        )
                        print(
                            f"[Episode {episode_id}] saved {len(buffers['rgbs'])} frames to {save_path}"
                        )
                    episode_id += 1
                    buffers = _reset_episode_buffers()

            elif key == ord("d"):
                if phase == "align":
                    phase = "hold"
                    print("Auto-align canceled; holding.")
                elif phase == "record":
                    phase = "hold"
                    dropped = len(buffers["rgbs"])
                    buffers = _reset_episode_buffers()
                    print(f"[Episode {episode_id}] discarded {dropped} frames.")
                else:
                    print("No in-progress episode to discard.")

            elif key == ord("x"):
                # Safety reset abandons any align/record (robot motion would
                # otherwise corrupt an in-progress episode).
                if phase == "record" and len(buffers["rgbs"]) > 0:
                    print(
                        f"[Episode {episode_id}] reset requested; discarding "
                        f"{len(buffers['rgbs'])} buffered frames."
                    )
                phase = "hold"
                buffers = _reset_episode_buffers()
                reset_ok = _move_robot_to_reset_joints(env, args.start_joints)
                if reset_ok:
                    obs = env.get_obs()
                    print("Robot reset to start position.")
                else:
                    print("Reset unavailable because no valid start_joints are configured.")

            elif key == ord("q"):
                if phase == "record" and len(buffers["rgbs"]) > 0:
                    print(
                        f"[Episode {episode_id}] quitting without saving {len(buffers['rgbs'])} buffered frames."
                    )
                print("Quit requested.")
                break

    finally:
        if save_executor is not None:
            for future in pending_saves:
                future.result()
            save_executor.shutdown(wait=True)
        cv2.destroyAllWindows()
        if hasattr(camera, "_pipeline"):
            try:
                camera._pipeline.stop()
            except Exception:
                pass


def entrypoint() -> None:
    main(tyro.cli(Args))


if __name__ == "__main__":
    entrypoint()
