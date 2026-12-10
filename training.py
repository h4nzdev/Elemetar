"""Blue target practice in normalized camera coordinates."""
from math import hypot


class Training:
    positions = ((.68, .25), (.31, .30), (.55, .19), (.77, .34), (.39, .22))
    radius = 30

    def __init__(self):
        self.hits = 0
        self.bolts = []
        self.burst = 0.
        self.feedback = ''

    @property
    def target(self):
        return self.positions[self.hits % len(self.positions)]

    def cast(self, point):
        if self.burst <= 0:
            self.bolts.append(tuple(point))
            self.feedback = ''

    def advance(self, dt, size):
        if self.burst > 0:
            self.burst = max(0., self.burst - dt)
            return
        tx, ty = self.target
        flying = []
        for x, y in self.bolts:
            next_y = y - 1.45 * dt
            nearest = max(next_y, min(ty, y))
            if hypot((x-tx)*size[0], (nearest-ty)*size[1]) <= self.radius + 6:
                self.impact = self.target
                self.hits += 1
                self.burst = .45
                self.feedback = 'Direct hit!'
                self.bolts.clear()
                return
            if next_y > 0:
                flying.append((x, next_y))
            else:
                self.feedback = 'Miss - line up below the seal.'
        self.bolts = flying
