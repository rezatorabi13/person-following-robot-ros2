"""Choosing and keeping the target person.

Registration: the person who holds a hand raised for `gesture_hold_s` becomes the target. In "auto" mode,
if nobody raises a hand within `fallback_after_s`, the closest person in front of the robot is chosen
(useful in simulation, where the animated people cannot raise their hands).

Keeping the target: the tracker's ID is followed; a measurement that implies an impossible jump is not
trusted; when the target's track is lost, a new track that appears near the last-seen position (within a
radius that grows with the time lost, like the uncertainty of a prediction) is accepted as the target.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Person:
    box: np.ndarray           # x1, y1, x2, y2 [px]
    xy: np.ndarray            # position in the map [m]
    distance: float           # distance from the camera [m]
    raised_hand: bool


class TargetSelector:
    def __init__(self, mode="auto", gesture_hold_s=1.0, fallback_after_s=8.0, register_max_distance=4.0,
                 reacquire_radius=1.0, walk_speed=0.8, max_speed=2.0):
        self.mode, self.hold, self.fallback = mode, gesture_hold_s, fallback_after_s
        self.register_max, self.reacq_r, self.walk_speed, self.max_speed = (
            register_max_distance, reacquire_radius, walk_speed, max_speed)
        self.target_id = None
        self.registered_by = None          # "gesture" or "closest person in front"
        self.registered_t = None
        self.last_xy, self.last_t = None, None
        self._raise_since = {}
        self._t0 = None

    @property
    def registered(self):
        return self.registered_by is not None

    def update(self, t, people: dict[int, Person], image_width):
        """One frame. Returns (target id or None, its map position or None, list of event strings)."""
        events = []
        if self._t0 is None:
            self._t0 = t
        if not self.registered:
            self._register(t, people, image_width, events)
        elif self.target_id not in people:
            self._reacquire(t, people, events)
        if self.target_id in people and self.last_xy is not None:
            dt = max(t - self.last_t, 1e-3)
            if np.hypot(*(people[self.target_id].xy - self.last_xy)) > self.reacq_r + self.max_speed * dt:
                events.append(f"track {self.target_id} jumped: no longer trusted as the target")
                self.target_id = None
        if self.target_id in people:
            self.last_xy, self.last_t = people[self.target_id].xy.copy(), t
            return self.target_id, self.last_xy, events
        return self.target_id, None, events

    def _register(self, t, people, image_width, events):
        for pid, p in people.items():
            if p.raised_hand:
                self._raise_since.setdefault(pid, t)
            else:
                self._raise_since.pop(pid, None)
        if self.mode in ("gesture", "auto"):
            ready = [pid for pid, t0 in self._raise_since.items() if pid in people and t - t0 >= self.hold]
            if ready:
                self._set(min(ready, key=lambda pid: people[pid].distance), "gesture", t, people, events)
                return
        if self.mode == "closest" or (self.mode == "auto" and t - self._t0 >= self.fallback):
            centre = image_width / 2
            cand = [pid for pid, p in people.items()
                    if abs((p.box[0] + p.box[2]) / 2 - centre) < 0.25 * image_width and p.distance < self.register_max]
            if cand:
                self._set(min(cand, key=lambda pid: people[pid].distance), "closest person in front", t, people, events)

    def _set(self, pid, how, t, people, events):
        self.target_id, self.registered_by, self.registered_t = pid, how, t
        self.last_xy, self.last_t = people[pid].xy.copy(), t
        events.append(f"target registered: track {pid} ({how})")

    def _reacquire(self, t, people, events):
        lost_for = t - self.last_t
        if lost_for < 0.3 or not people:
            return
        radius = self.reacq_r + self.walk_speed * min(lost_for, 15.0)
        dist = {pid: np.hypot(*(p.xy - self.last_xy)) for pid, p in people.items()}
        pid = min(dist, key=dist.get)
        if dist[pid] < radius:
            events.append(f"target re-acquired: track {self.target_id} -> {pid} after {lost_for:.1f} s")
            self.target_id = pid
