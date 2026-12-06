"""Seeded reef layout and goals for the clownfish's continuous swimmer."""

from collections import deque
from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np


@dataclass(frozen=True)
class Shelter:
    centre: tuple[float, float, float]
    size: float
    rotation: float


@dataclass(frozen=True)
class Habitat:
    name: str
    shelters: tuple[Shelter, ...]
    rocks: tuple
    corals: tuple
    drift: tuple[float, float, float]


def make_habitat(seed, floor):
    rng = np.random.default_rng(seed)
    name = ("lagoon", "ridge", "coral garden")[seed % 3]
    if name == "lagoon":
        centres = ((-0.48, floor + 0.33, 0.37), (2.26, floor + 0.34, 1.15))
        rock_sites = (-4.3, -2.9, -1.1, 2.5, 4.2)
        rock_height, rock_depth = (0.18, 0.42), (2.2, 4.2)
        coral_sites, coral_size = (-4.4, -3.4, 2.8, 4.5), (0.19, 0.38)
    elif name == "ridge":
        centres = ((-1.30, floor + 0.53, 0.42), (1.35, floor + 0.50, 0.74))
        rock_sites = (-4.5, -3.4, -2.2, -0.7, 0.6, 2.2, 3.6, 4.6)
        rock_height, rock_depth = (0.5, 1.04), (1.6, 2.7)
        coral_sites, coral_size = (-4.2, -2.4, 0.1, 2.7, 3.9), (0.27, 0.49)
    else:
        centres = ((-0.85, floor + 0.38, 0.28), (1.85, floor + 0.47, 0.87))
        rock_sites = np.linspace(-4.7, 4.7, 7)
        rock_height, rock_depth = (0.30, 0.72), (1.6, 3.7)
        coral_sites, coral_size = (-4.5, -3.4, -2.5, 0.75, 2.9, 4.0, 4.8), (0.24, 0.75)
    shelters = tuple(
        Shelter((float(x + rng.uniform(-0.30, 0.30)), y, float(z + rng.uniform(-0.18, 0.18))),
                float(rng.uniform(*sizes)), float(rng.uniform(0, 2 * pi)))
        for (x, y, z), sizes in zip(centres, ((0.88, 1.02), (0.58, 0.79)))
    )
    rocks = [(x, z, site.size * 1.25, y - floor, site.size * 0.93, site.rotation)
             for site in shelters for x, y, z in (site.centre,)]
    for x in rock_sites:
        z = float(rng.uniform(*rock_depth))
        rocks.append((float(x + rng.uniform(-0.32, 0.32)), z, float(rng.uniform(0.4, 1.05)),
                      float(rng.uniform(*rock_height)), float(rng.uniform(0.55, 1.00)), float(rng.uniform(0, 10))))
    colors = ((236, 96, 132), (240, 150, 90), (80, 200, 200), (180, 110, 220))
    corals = tuple(
        (float(x + rng.uniform(-0.25, 0.25)), floor + float(rng.uniform(0.04, 0.23)),
         float(rng.uniform(0.35, 2.8)), float(rng.uniform(*coral_size)),
         colors[(i + seed) % len(colors)], int(rng.integers(0, 1 << 24)))
        for i, x in enumerate(coral_sites)
    )
    drift = (float(rng.choice((-1, 1)) * rng.uniform(0.025, 0.085)), 0.0, float(rng.uniform(-0.04, 0.04)))
    return Habitat(name, shelters, tuple(rocks), corals, drift)


@dataclass(frozen=True)
class Event:
    time: float
    kind: str
    place: tuple[float, float, float]
    gap: float = 0.0


class Swimmer:
    def __init__(self, seed, habitat, drive, dt, mouth, bite_radius, *, feeding=True):
        self.rng = np.random.default_rng(seed)
        self.habitat, self.drive, self.dt = habitat, drive, dt
        self.mouth, self.bite_radius = mouth, bite_radius
        self.drift = np.array(habitat.drift)
        self.tick = 0
        self.place = np.array(habitat.shelters[0].centre) + [1.08, 1.12, -0.80]
        self.angles = (2.70, -0.12)
        self.v, self.effort, self.phase = 0.24, 0.48, 0.0
        self.camera = self.place.copy()
        self.lead, self.zoom = cos(self.angles[0]), 1.03
        self.events = deque(maxlen=120)
        self.history = deque(maxlen=4)
        self.actions = ["shelter", "cross", "skim"]
        if feeding:
            self.actions += ["feed", "forage"]
        self.bag = ["feed" if feeding else "cross"]
        self.shelter = 0
        self.food = None
        self.spot = -99.0
        self.bite = -99.0
        self.bite_at = self.place.copy()
        self._start("shelter")
        self._save_state(0.7, 0.0, 0.0)

    @property
    def time(self):
        return self.tick * self.dt

    @property
    def state(self):
        return self.history[-1]

    def at(self, t):
        index = max(0, round(t / self.dt))
        return self.history[max(0, len(self.history) - 1 - (self.tick - index))]

    def _record(self, kind, point=None, gap=0.0):
        point = self.place if point is None else point
        self.events.append(Event(self.time, kind, tuple(float(p) for p in point), gap))

    def _goal(self, phase, point, effort, radius, seconds):
        self.action = phase
        self.target = np.asarray(point, float)
        self.wanted = effort
        self.radius = radius
        self.until = self.time + seconds

    def _site(self, offset):
        site = self.habitat.shelters[self.shelter]
        return np.array(site.centre) + site.size * np.array(offset)

    def _start(self, action=None):
        if action is None:
            if not self.bag:
                self.bag = self.rng.permutation(self.actions).tolist()
            action = self.bag.pop(0)
        if action == "shelter":
            self.shelter = 0 if self.tick == 0 else int(self.rng.integers(len(self.habitat.shelters)))
            dx = 0.28 if self.place[0] >= self.habitat.shelters[self.shelter].centre[0] else -0.28
            self._goal("approach", self._site((dx, 0.95, -0.65)), 0.78, 0.22, 8)
        elif action in ("feed", "forage"):
            self.remaining = int(self.rng.integers(2, 4)) if action == "forage" else 1
            self.foraging = action == "forage"
            self._spawn_food()
        else:
            side = -1 if self.place[0] > 0 else 1
            y = self.rng.uniform(0.53, 1.00) if action == "cross" else self.rng.uniform(-0.68, -0.43)
            z = self.rng.uniform(-0.5, 1.30) if action == "cross" else self.rng.uniform(-1.60, -0.82)
            target = (side * self.rng.uniform(2.1, 3.2), y, z)
            self._record(action, target)
            self._goal(action, target, 1.05 if action == "cross" else 0.67, 0.34, 9)

    def _spawn_food(self):
        x, y, z = self.place
        angle = self.angles[0] + self.rng.uniform(-0.6, 0.6)
        length = self.rng.uniform(0.90, 1.35)
        target = [x + length * cos(angle), y + self.rng.uniform(0.05, 0.34), z + length * sin(angle)]
        if self.foraging:
            target[1] = self.rng.uniform(-0.65, -0.42)
            target[2] = min(target[2], -1.05)
        self.food = np.clip(target, [-3.1, -0.75, -1.9], [3.1, 1.07, 1.65])
        if np.linalg.norm(self.food - self.place) < 0.70:
            self.food[0] = x - np.copysign(0.9, x)
        self.spot = self.time
        self.notice_until = self.time + float(self.rng.uniform(0.34, 0.64))
        self._record("food", self.food)
        self._goal("chase", self.food, 1.55, self.bite_radius, 8)

    def _update_goal(self):
        reached = np.linalg.norm(self.target - self.place) <= self.radius
        late = self.time >= self.until
        if self.action == "chase":
            self.food += (self.drift + [0.0, -0.025, 0.0]) * self.dt
            self.food[1] = max(-0.78, self.food[1])
            a, th = self.angles
            mouth = self.place + self.mouth * np.array([cos(a) * cos(th), sin(th), sin(a) * cos(th)])
            gap = float(np.linalg.norm(self.food - mouth))
            if gap <= self.bite_radius or late:
                if gap <= self.bite_radius:
                    self.bite, self.bite_at = self.time, self.food.copy()
                    self._record("bite", self.food, gap)
                self.food = None
                self.remaining -= 1
                self._goal("digest", self.place, 0.0, 0.0, 0.76)
        elif self.action == "digest":
            if late:
                if self.remaining > 0:
                    self._spawn_food()
                else:
                    self._start()
        elif self.action == "approach" and (reached or late):
            self._goal("enter", self._site((0.01, 0.66, 0.04)), 0.59, 0.19, 6)
        elif self.action == "enter" and reached:
            self._record("hide")
            self._goal("hidden", self.target, 0.0, 0.0, float(self.rng.uniform(1.1, 2.1)))
        elif self.action == "enter" and late:
            self._start()
        elif self.action == "hidden" and late:
            dx = self.rng.choice((-1, 1)) * self.rng.uniform(0.22, 0.58)
            self._record("peek")
            self._goal("peek", self._site((dx, 1.36, -0.56)), 0.71, 0.22, 5)
        elif self.action in ("peek", "skim", "cross") and (reached or late):
            self._start()

    def _save_state(self, hz, spin, slowing):
        gap = self.food - self.camera if self.food is not None else np.zeros(3)
        frame = dict(place=self.place.copy(), a=self.angles[0], th=self.angles[1],
                     v=self.v, speed=self.v, e=self.effort, phi=self.phase, hz=hz, spin=spin, slowing=slowing,
                     cam_x=self.camera[0], cam_y=self.camera[1], cam_z=self.camera[2], lead=self.lead, zoom=self.zoom,
                     spot=self.spot, food=self.time - self.spot if self.food is not None else -1,
                     prey=self.camera + gap, bite_age=self.time - self.bite, bite_at=self.bite_at.copy(),
                     action=self.action)
        self.history.append(frame)

    def step(self):
        self._update_goal()
        holding = self.action in ("hidden", "digest")
        staring = self.food is not None and self.time < self.notice_until
        goal = self.target - self.place
        want = self.wanted
        if self.action in ("approach", "enter", "peek"):
            want *= float(np.clip(np.linalg.norm(goal) / 0.37, 0.42, 1))
        if staring:
            want = 0.06
        elif self.action == "chase":
            want *= float(np.clip((np.linalg.norm(goal) - self.mouth + 0.14) / 0.73, 0.18, 1))
        a, th = self.angles
        if holding:
            goal = np.array([cos(a), 0.0, sin(a)])
        old_speed = self.v
        yaw, pitch, self.v, self.effort, self.phase, hz = self.drive(
            a, th, self.v, self.effort, self.phase, goal, want, holding, staring)
        self.angles = yaw, pitch
        heading = np.array([cos(yaw) * cos(pitch), sin(pitch), sin(yaw) * cos(pitch)])
        self.place += (self.v * heading + self.drift * (0.08 if holding else 0.26)) * self.dt
        self.place = np.clip(self.place, [-4.5, -0.84, -2.5], [4.5, 1.40, 2.15])
        focus = self.place if self.food is None else self.place + (self.food - self.place) * 0.28
        self.camera += (focus - self.camera) * self.dt / np.array([0.65, 0.80, 0.90])
        self.lead += (cos(yaw) - self.lead) * self.dt / 0.9
        desired_zoom = 1.24 - 0.48 * min(self.v / 0.85, 1) - (0.11 if self.food is not None else 0.0)
        self.zoom += (desired_zoom - self.zoom) * self.dt / 0.75
        self.tick += 1
        self._save_state(hz, (yaw - a) / self.dt, max(0, (old_speed - self.v) / self.dt))
