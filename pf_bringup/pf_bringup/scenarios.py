"""Simulation scenarios: walking people (Gazebo actors) in Nav2's depot world, plus their ground truth.

All coordinates here are in the Nav2 MAP frame, where the robot starts at (0, 0) facing +x.
The depot world is shifted: world = map + MAP_TO_WORLD.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAP_TO_WORLD = np.array([-8.0, 0.0])        # nav2_bringup spawns the robot at world (-8, 0) = map (0, 0)
DEPOT_WORLD = "/opt/ros/jazzy/share/nav2_minimal_tb4_sim/worlds/depot.sdf"
SKIN = "https://fuel.gazebosim.org/1.0/Mingfei/models/actor/tip/files/meshes/walk.dae"


@dataclass
class Walker:
    """A person walking through waypoints (map frame) at constant speed, after waiting `start` seconds.
    pauses = {waypoint index: seconds to wait there}. At the end, the person keeps waiting for `hold` seconds.

    Two Gazebo quirks shape this code (found by testing in this setup):
    - Actor scripts with <loop>false</loop> froze the simulation once the robot's sensors were rendering, and
      <delay_start> was ignored. So the script loops, and is made much longer than any test run.
    - While waiting, the person paces slowly back and forth over 40 cm, as people do, instead of standing
      perfectly still (the walking animation is driven by the distance walked)."""
    name: str
    waypoints: list
    speed: float = 0.8
    start: float = 30.0
    pauses: dict = field(default_factory=dict)
    hold: float = 600.0

    @staticmethod
    def _turn(frames, t, yaw):
        """Turn on the spot (0.5 s) if the heading changes."""
        if abs(math.atan2(math.sin(yaw - frames[-1][3]), math.cos(yaw - frames[-1][3]))) > 1e-3:
            t += 0.5
            frames.append((t, *frames[-1][1:3], yaw))
        return t

    def _wait(self, frames, t, until, p, yaw, step=0.4, pace=0.3):
        """Pace back and forth behind point p (facing `yaw`) until time `until`, ending at p facing `yaw`."""
        back = p - step * np.array([math.cos(yaw), math.sin(yaw)])
        leg = step / pace + 0.5 + step / pace + 0.5          # back, turn, forward, turn
        while t + leg <= until:
            t = self._turn(frames, t, yaw + math.pi); t += step / pace; frames.append((t, *back, yaw + math.pi))
            t = self._turn(frames, t, yaw);           t += step / pace; frames.append((t, *p, yaw))
        return t

    def keyframes(self):
        """(time, x, y, yaw) key frames, in simulation time."""
        pts = [np.array(p, float) for p in self.waypoints]
        yaw = math.atan2(*(pts[1] - pts[0])[::-1])
        # start 40 cm behind the first waypoint and step forward onto it, then pace until `start`
        frames = [(0.0, *(pts[0] - 0.4 * np.array([math.cos(yaw), math.sin(yaw)])), yaw), (0.4 / 0.3, *pts[0], yaw)]
        t = self._wait(frames, 0.4 / 0.3, self.start, pts[0], yaw)
        for i in range(1, len(pts)):
            seg = pts[i] - pts[i - 1]
            yaw = math.atan2(seg[1], seg[0])
            t = self._turn(frames, t, yaw)
            t += np.linalg.norm(seg) / self.speed
            frames.append((t, *pts[i], yaw))
            if self.pauses.get(i):
                t = self._wait(frames, t, t + self.pauses[i], pts[i], yaw)
        self._walk_end = t
        self._wait(frames, t, t + self.hold, pts[-1], yaw)
        return frames

    def position(self, t):
        """Ground-truth (x, y) in the map frame at simulation time t (it stands still until `start`)."""
        f = np.array(self.keyframes())
        return np.array([np.interp(t, f[:, 0], f[:, 1]), np.interp(t, f[:, 0], f[:, 2])])

    @property
    def end_time(self):
        """When the walk ends (the person then waits at the last waypoint)."""
        self.keyframes()
        return self._walk_end

    def to_sdf(self):
        wps = []
        for t, x, y, yaw in self.keyframes():
            wx, wy = np.array([x, y]) + MAP_TO_WORLD
            wps.append(f"<waypoint><time>{t:.3f}</time><pose>{wx:.3f} {wy:.3f} 1.0 0 0 {yaw:.4f}</pose></waypoint>")
        return f"""
    <actor name="{self.name}">
      <skin><filename>{SKIN}</filename><scale>1.0</scale></skin>
      <animation name="walking"><filename>{SKIN}</filename><interpolate_x>true</interpolate_x></animation>
      <script>
        <loop>true</loop><delay_start>0</delay_start><auto_start>true</auto_start>
        <trajectory id="0" type="walking">
          {chr(10).join('          ' + w for w in wps).strip()}
        </trajectory>
      </script>
    </actor>"""


# Walking speed of the people. Nav2's TurtleBot 4 settings limit the robot to 0.5 m/s (the real TurtleBot 4 tops
# out at 0.46 m/s), so the people walk at a slow shopping pace that this small robot can actually keep up with.
WALK_SPEED = 0.45


def _arrival(walker, index):
    """Simulation time at which a walker reaches waypoint `index` (on its walk, after `start`)."""
    target = np.array(walker.waypoints[index], float)
    for t, x, y, _ in walker.keyframes():
        if t >= walker.start - 2 and np.hypot(x - target[0], y - target[1]) < 1e-6:
            return t
    raise ValueError("waypoint not reached")


def _crossing():
    # The target stops at (6.5, 0); 1 s later the other person starts walking from (5.9, 3.5) to (5.9, -3.5), passing
    # between the robot and the target; the target waits until the other person has passed, then walks away.
    cross_time = 3.5 / WALK_SPEED                                   # seconds for the other person to reach y = 0
    target = Walker("target", [(2.0, 0.0), (6.5, 0.0), (6.5, 3.0), (3.0, 3.0)], speed=WALK_SPEED,
                    pauses={1: cross_time + 4.0})
    other = Walker("other", [(5.9, 3.5), (5.9, -3.5), (2.0, -3.5)], speed=WALK_SPEED,
                   start=_arrival(target, 1) + 1.0)
    return [target, other]


def _demo():
    # The showcase walk: the target waits, walks out, stops while another person crosses between the robot and
    # the target, then walks into an aisle between the racks (out of view) and along the back wall.
    cross_time = 3.5 / WALK_SPEED
    target = Walker("target", [(2.0, 0.0), (6.5, 0.0), (9.95, -1.0), (9.95, -6.5), (14.0, -6.5)], speed=WALK_SPEED,
                    pauses={1: cross_time + 4.0})
    other = Walker("other", [(5.9, 3.5), (5.9, -3.5), (2.0, -3.5)], speed=WALK_SPEED,
                   start=_arrival(target, 1) + 1.0)
    return [target, other]


SCENARIOS = {
    # The showcase: crossing person, then an aisle (used for the demo video).
    "demo": _demo(),
    # The target walks a loop in the open part of the depot.
    "open": [Walker("target", [(2.0, 0.0), (5.5, 0.0), (5.5, 3.0), (1.5, 3.0), (1.5, -3.0), (5.0, -3.0)],
                    speed=WALK_SPEED)],
    # The target walks into an aisle between racks (it disappears from view) and out along the back wall.
    "aisle": [Walker("target", [(2.0, 0.0), (6.5, 0.0), (9.95, -1.0), (9.95, -6.5), (13.0, -6.5), (16.0, -6.5)],
                     speed=WALK_SPEED)],
    # The target stops; another person (who looks exactly the same) crosses between the robot and the target;
    # then they walk away in different directions.
    "crossing": _crossing(),
}


def write_world(name, out_dir=Path.home() / ".ros" / "pf_bringup" / "worlds"):
    """Write <out_dir>/<name>.sdf: the depot world plus this scenario's walkers. Returns the path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sdf = Path(DEPOT_WORLD).read_text()
    actors = "".join(w.to_sdf() for w in SCENARIOS[name])
    path = out_dir / f"{name}.sdf"
    path.write_text(sdf.replace("  </world>", actors + "\n  </world>"))
    return path
