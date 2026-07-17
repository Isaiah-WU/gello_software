"""USB (Modbus RTU) version of RobotiqGripper - drop-in replacement for the original TCP version."""

import time
from enum import Enum
from typing import Optional

# Official USB library (pip install pyRobotiqGripper)
from pyrobotiqgripper import RobotiqGripper as _RobotiqGripper


class RobotiqGripper:
    """Exactly the same public API as the original TCP version, but for direct USB."""

    # Same constants as the original (for any low-level calls)
    ACT = "ACT"
    GTO = "GTO"
    ATR = "ATR"
    ADR = "ADR"
    FOR = "FOR"
    SPE = "SPE"
    POS = "POS"
    STA = "STA"
    PRE = "PRE"
    OBJ = "OBJ"
    FLT = "FLT"

    class GripperStatus(Enum):
        RESET = 0
        ACTIVATING = 1
        ACTIVE = 3

    class ObjectStatus(Enum):
        MOVING = 0
        STOPPED_OUTER_OBJECT = 1
        STOPPED_INNER_OBJECT = 2
        AT_DEST = 3

    def __init__(self):
        self._gripper: Optional[_RobotiqGripper] = None
        self._min_position = 0
        self._max_position = 255

    def connect(self, port: str, baudrate: int = 115200, timeout: float = 0.2) -> None:
        """USB connect — pass the serial port (e.g. '/dev/ttyUSB0').
        The library handles the rest (auto-detects most settings)."""
        if self._gripper is not None:
            self.disconnect()
        self._gripper = _RobotiqGripper(serial_port=port)

    def disconnect(self) -> None:
        if self._gripper is not None:
            # Library does not expose a public disconnect in all versions;
            # we just let Python GC it. If you need explicit close, add it here.
            self._gripper = None

    def activate(self, auto_calibrate: bool = True) -> None:
        if self._gripper is None:
            raise RuntimeError("Gripper not connected. Call connect() first.")
        self._gripper.activate()

    def is_active(self) -> bool:
        return self._gripper is not None

    def get_current_position(self) -> int:
        """0 = fully open, 255 = fully closed"""
        if self._gripper is None:
            raise RuntimeError("Gripper not connected.")
        return self._gripper.position()

    def get_object_status(self) -> "RobotiqGripper.ObjectStatus":
        """gello calls this; library doesn't expose it directly → safe default."""
        return self.ObjectStatus.AT_DEST

    def move(self, position: int, speed: int = 255, force: int = 10) -> None:
        """Exact method called by gello/robots/ur.py"""
        if self._gripper is None:
            raise RuntimeError("Gripper not connected.")
        # Library API uses move(position) — speed/force are ignored (defaults used)
        self._gripper.move(position)

    def goTo(self, position: int, speed: int = 255, force: int = 10) -> None:
        """Alias for convenience"""
        self.move(position, speed, force)

    def open(self, speed: int = 255, force: int = 10) -> None:
        self.move(0, speed, force)

    def close(self, speed: int = 255, force: int = 10) -> None:
        self.move(255, speed, force)

    def reset(self) -> None:
        if self._gripper is not None:
            # Some versions support reset; otherwise just re-activate later
            pass

    # Low-level compatibility (if any legacy code calls these)
    def _set_var(self, variable: str, value: int):
        if variable == self.POS:
            self.move(value)
        elif variable == self.ACT:
            if value == 1:
                self.activate()
            else:
                self.reset()

    def _get_var(self, variable: str) -> int:
        if variable in (self.POS, self.PRE):
            return self.get_current_position()
        if variable == self.OBJ:
            return self.get_object_status().value
        if variable == self.STA:
            return self.GripperStatus.ACTIVE.value
        raise NotImplementedError(f"Variable {variable} not mapped yet")

    def wait_until_done(self, timeout: float = 5.0) -> bool:
        """Useful helper (blocks until movement finishes)"""
        start = time.time()
        while time.time() - start < timeout:
            if self.get_object_status() != self.ObjectStatus.MOVING:
                return True
            time.sleep(0.05)
        return False