"""Animated 3D molecular and atomic models in display units."""
from dataclasses import dataclass
from math import cos, pi, radians, sin, sqrt

import numpy as np


@dataclass(frozen=True)
class Molecule:
    name: str
    formula: str
    shape: str
    elements: tuple
    centers: np.ndarray
    bonds: tuple
    mode: str = 'stretch'


# CPK-inspired radii and albedo colors (RGB in 0..1)
ELEMENTS = {
    'H': (.21, (.93, .95, .98)),   # Pearl white
    'O': (.34, (.90, .18, .16)),   # Crimson red
    'C': (.32, (.24, .27, .31)),   # Graphite charcoal
    'N': (.33, (.18, .42, .92)),   # Cobalt blue
    'P+': (.19, (.92, .24, .22)),  # Proton red
    'N0': (.19, (.58, .66, .74)),  # Neutron steel
    'e-': (.09, (.35, .92, 1.00)), # Electron cyan
}
BOND_COLOR = (.72, .77, .82)
ORBIT_COLOR = (.26, .78, .92)


def _water():
    half = radians(104.5 / 2)
    return Molecule(
        'Water', 'H2O', 'Bent  /  104.5 deg',
        ('O', 'H', 'H'),
        np.array([
            (0.0, -0.26, 0.0),
            (-sin(half), cos(half) - 0.26, 0.0),
            (sin(half), cos(half) - 0.26, 0.0),
        ]),
        ((0, 1, 1), (0, 2, 1)),
        'water',
    )


def _methane():
    pts = np.array([
        (0, 0, 0),
        (1, 1, 1),
        (-1, -1, 1),
        (-1, 1, -1),
        (1, -1, -1),
    ], dtype=float) / sqrt(3) * 1.05
    return Molecule(
        'Methane', 'CH4', 'Tetrahedral  /  109.5 deg',
        ('C', 'H', 'H', 'H', 'H'),
        pts,
        tuple((0, i, 1) for i in range(1, 5)),
        'stretch',
    )


def _co2():
    return Molecule(
        'Carbon Dioxide', 'CO2', 'Linear  /  Double Bonds',
        ('O', 'C', 'O'),
        np.array([(-1.12, 0.0, 0.0), (0.0, 0.0, 0.0), (1.12, 0.0, 0.0)]),
        ((0, 1, 2), (1, 2, 2)),
        'co2',
    )


def _benzene():
    r_c = 0.86
    r_h = 1.48
    ring_c = [(r_c * cos(i * pi / 3), r_c * sin(i * pi / 3), 0.0) for i in range(6)]
    ring_h = [(r_h * cos(i * pi / 3), r_h * sin(i * pi / 3), 0.0) for i in range(6)]
    bonds = []
    for i in range(6):
        bonds.append((i, (i + 1) % 6, 2 if i % 2 == 0 else 1))
        bonds.append((i, i + 6, 1))
    return Molecule(
        'Benzene', 'C6H6', 'Aromatic Ring  /  Planar',
        ('C',) * 6 + ('H',) * 6,
        np.array(ring_c + ring_h, dtype=float),
        tuple(bonds),
        'benzene',
    )


def _carbon_atom():
    # Compact 12-nucleon cluster (6 protons, 6 neutrons) on a Fibonacci shell
    nucleons = []
    elements = []
    golden = pi * (3 - sqrt(5))
    for i in range(12):
        y = 1 - 2 * (i + 0.5) / 12
        r = sqrt(max(0.0, 1 - y * y))
        theta = i * golden
        radius = 0.22 if i % 3 else 0.12
        nucleons.append((r * cos(theta) * radius, y * radius, r * sin(theta) * radius))
        elements.append('P+' if i % 2 == 0 else 'N0')
    return Molecule(
        'Carbon Atom', 'C-12', 'Animated Nucleus & Electron Shells',
        tuple(elements),
        np.array(nucleons, dtype=float),
        (),
        'atom',
    )


MODELS = (_water(), _methane(), _co2(), _benzene(), _carbon_atom())


def _basis_from_axis(delta, width):
    length = np.linalg.norm(delta)
    if length < 1e-6:
        return np.eye(3) * width, np.array([1.0, 0.0, 0.0])
    axis = delta / length
    reference = (0.0, 1.0, 0.0) if abs(axis[1]) < 0.9 else (1.0, 0.0, 0.0)
    side = np.cross(axis, reference)
    side /= np.linalg.norm(side)
    cross = np.cross(axis, side)
    # Unit cylinder spans z in [-1, 1], so half-length = length * 0.5
    basis = np.column_stack((side * width, cross * width, delta * 0.5))
    return basis, cross


def _animated_centers(model, time):
    centers = model.centers.copy()
    if model.mode == 'water':
        # Combined symmetric stretch and gentle scissoring bend
        stretch = 1.0 + 0.055 * sin(3.2 * time)
        bend = 0.09 * sin(2.1 * time)
        origin = centers[0]
        for idx, sign in ((1, -1.0), (2, 1.0)):
            vec = (centers[idx] - origin) * stretch
            c, s = cos(sign * bend), sin(sign * bend)
            centers[idx] = origin + np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1], vec[2]])
    elif model.mode == 'co2':
        # Asymmetric + symmetric stretch
        sym = 0.06 * sin(2.8 * time)
        asym = 0.08 * sin(4.1 * time)
        centers[0, 0] -= sym - asym
        centers[2, 0] += sym + asym
        centers[1, 0] -= asym * 0.45
    elif model.mode == 'benzene':
        # Out-of-plane ring ripple + radial breathing
        breath = 1.0 + 0.035 * sin(2.4 * time)
        centers[:, :2] *= breath
        for i in range(6):
            phase = 2.6 * time + i * pi / 3
            centers[i, 2] = 0.055 * sin(phase)
            centers[i + 6, 2] = 0.11 * sin(phase)
    elif model.mode == 'atom':
        # Subtle nuclear thermal jitter
        for i in range(len(centers)):
            centers[i, 0] += 0.014 * sin(6.5 * time + i * 1.7)
            centers[i, 1] += 0.014 * cos(5.8 * time + i * 2.3)
            centers[i, 2] += 0.014 * sin(6.1 * time + i * 3.1)
    else:
        centers *= 1.0 + 0.05 * sin(2.8 * time)
    return centers


def parts(model, time):
    """Yield (kind, center, basis, color, shininess) tuples for 3D rendering."""
    centers = _animated_centers(model, time)
    for element, center in zip(model.elements, centers):
        radius, color = ELEMENTS[element]
        yield 'sphere', center, np.eye(3) * radius, color, 64.0

    for start, end, order in model.bonds:
        delta = centers[end] - centers[start]
        width = 0.068 if order == 1 else 0.046
        basis, cross = _basis_from_axis(delta, width)
        midpoint = (centers[start] + centers[end]) * 0.5
        offsets = (0.0,) if order == 1 else (-0.085, 0.085)
        for offset in offsets:
            yield 'cylinder', midpoint + cross * offset, basis, BOND_COLOR, 48.0

    if model.mode == 'atom':
        # Three tilted 3D electron orbitals with 6 orbiting electrons
        shells = (
            (0.92, 0.35, 0.0, 2.6, 2),
            (1.38, -0.85, 0.95, 1.8, 2),
            (1.38, 0.85, -0.95, -2.1, 2),
        )
        e_rad, e_col = ELEMENTS['e-']
        for radius, tilt_x, tilt_z, speed, count in shells:
            cx, sx = cos(tilt_x), sin(tilt_x)
            cz, sz = cos(tilt_z), sin(tilt_z)
            rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
            rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
            rot = rot_z @ rot_x
            # Render orbital track as sleek ring segments
            segs = 20
            pts = np.array([
                rot @ np.array([radius * cos(2 * pi * k / segs), 0.0, radius * sin(2 * pi * k / segs)])
                for k in range(segs)
            ])
            for k in range(segs):
                p0, p1 = pts[k], pts[(k + 1) % segs]
                basis, _ = _basis_from_axis(p1 - p0, 0.015)
                yield 'cylinder', (p0 + p1) * 0.5, basis, ORBIT_COLOR, 24.0
            for j in range(count):
                angle = time * speed + j * (2 * pi / count)
                pos = rot @ np.array([radius * cos(angle), 0.0, radius * sin(angle)])
                yield 'sphere', pos, np.eye(3) * e_rad, e_col, 96.0
