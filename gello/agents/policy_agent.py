from typing import Any, Dict, Optional

import numpy as np

from gello.agents.agent import Agent


class PolicyAgent(Agent):
    """Agent that queries a remote openpi policy server for actions.

    Pairs with `scripts/serve_policy.py` in an openpi checkout (e.g.
    https://github.com/Isaiah-WU/openpi_tooluse) running on a GPU machine. This
    machine only needs the lightweight `openpi_client` package installed:

        pip install -e <path-to-openpi-repo>/packages/openpi-client

    NOTE: the observation keys built in `act()` ("joints", "gripper", "base_rgb",
    "wrist_rgb", "prompt") match the example `UR5Inputs` transform in
    examples/ur5/README.md of the openpi repo. If the TrainConfig you actually
    fine-tuned with uses different field names / image slots / action_dim, edit
    the dict below to match that config exactly.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8000,
        prompt: str = "",
        action_horizon: int = 10,
        camera_device_id: Optional[str] = None,
        wrist_camera_device_id: Optional[str] = None,
        resize: int = 224,
    ):
        from openpi_client import action_chunk_broker, websocket_client_policy

        from gello.cameras.realsense_camera import RealSenseCamera

        client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
        print(f"[PolicyAgent] connected to {host}:{port}, server metadata: {client.get_server_metadata()}")

        self._policy = action_chunk_broker.ActionChunkBroker(
            policy=client, action_horizon=action_horizon
        )
        self._prompt = prompt
        self._resize = resize

        self._base_camera = RealSenseCamera(device_id=camera_device_id)
        self._wrist_camera = (
            RealSenseCamera(device_id=wrist_camera_device_id)
            if wrist_camera_device_id is not None
            else None
        )

    def act(self, obs: Dict[str, Any]) -> np.ndarray:
        from openpi_client import image_tools

        base_rgb, _ = self._base_camera.read()
        wrist_rgb, _ = self._wrist_camera.read() if self._wrist_camera is not None else (base_rgb, None)

        joints = np.asarray(obs["joint_positions"])

        observation = {
            "joints": joints[:6],
            "gripper": joints[6:7],
            "base_rgb": image_tools.convert_to_uint8(
                image_tools.resize_with_pad(base_rgb, self._resize, self._resize)
            ),
            "wrist_rgb": image_tools.convert_to_uint8(
                image_tools.resize_with_pad(wrist_rgb, self._resize, self._resize)
            ),
            "prompt": self._prompt,
        }
        action = self._policy.infer(observation)["actions"]
        return np.asarray(action)
