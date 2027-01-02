"""How many pictures a second to ask the robot for.

Sending camera pictures over WiFi is what heats the robot's chip most, and the closed head traps that heat. So he only
sends as many as what he's doing needs: none asleep, some awake, the full rate while the head follows a face or he
watches for something. Too hot: a trickle whatever he's doing, until he has cooled well below the limit.
"""

from __future__ import annotations

from . import config


class CameraPace:
    def __init__(self) -> None:
        self.hot = False

    def fps(self, awake: bool, busy: bool, temperature: float | None, warm: bool = False, resting: bool = False,
            watching: bool = False) -> float:
        """busy: something needs every picture (following a face, watching, a focus session). warm: he saves a little.
        resting: he's cooling down (cooling.py), so no camera, unless he was asked to watch something (watching)."""
        if temperature is not None:
            if temperature >= config.CAMERA_HOT_C:
                self.hot = True
            elif temperature <= config.CAMERA_COOL_C:
                self.hot = False
        if resting:
            return config.CAMERA_FPS_HOT if watching else 0
        if not (awake or busy):
            return config.CAMERA_FPS_ASLEEP
        if self.hot:
            return config.CAMERA_FPS_HOT
        if busy:
            return config.CAMERA_FPS_WARM[1] if warm else config.CAMERA_FPS
        return config.CAMERA_FPS_WARM[0] if warm else config.CAMERA_FPS_AWAKE
