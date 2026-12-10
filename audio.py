"""Offline procedural sound effects for Elemental AR using NumPy and pygame.mixer."""
import numpy as np
import pygame as pg


def _envelope(n, attack=0.05, release=0.35):
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    a = np.clip(t / max(1e-3, attack), 0.0, 1.0)
    r = np.clip((1.0 - t) / max(1e-3, release), 0.0, 1.0)
    return a * r


def _smooth_noise(rng, n, passes=4):
    x = rng.uniform(-1.0, 1.0, n).astype(np.float32)
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    for _ in range(passes):
        x = np.convolve(x, kernel, mode='same')
    return x / max(1e-4, float(np.max(np.abs(x))))


def _to_sound(mono, volume=0.45):
    pcm = np.clip(mono * volume, -1.0, 1.0)
    samples = (pcm * 32767.0).astype(np.int16)
    stereo = np.column_stack((samples, samples))
    return pg.sndarray.make_sound(stereo)


class SoundFX:
    """Synthesizes lightweight elemental SFX once at startup; degrades silently if no audio."""

    def __init__(self, enabled=True):
        self.enabled = False
        self.muted = not enabled
        self.sounds = {}
        if not enabled:
            return
        try:
            if not pg.mixer.get_init():
                pg.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            self._build()
            self.enabled = True
        except Exception as exc:
            print(f'Audio unavailable ({exc}). Continuing muted.', flush=True)

    def _build(self):
        sr = 22050
        rng = np.random.default_rng(7)

        # Element switch chime (crystalline resonant sweep)
        n = int(sr * 0.26)
        t = np.linspace(0.0, 0.26, n, dtype=np.float32)
        chime = (np.sin(2 * np.pi * (420 + 260 * t) * t) * 0.55
                 + np.sin(2 * np.pi * (840 + 520 * t) * t) * 0.25) * _envelope(n, 0.06, 0.65)
        self.sounds['SWITCH'] = _to_sound(chime, 0.28)

        # Fire blast: warm roaring noise + low punch
        n = int(sr * 0.42)
        t = np.linspace(0.0, 0.42, n, dtype=np.float32)
        roar = _smooth_noise(rng, n, passes=6)
        punch = np.sin(2 * np.pi * (135 * np.exp(-t * 5.0)) * t)
        self.sounds['FIRE'] = _to_sound((roar * 0.72 + punch * 0.45) * _envelope(n, 0.04, 0.55), 0.42)

        # Air blast: airy high-pass whoosh
        n = int(sr * 0.36)
        t = np.linspace(0.0, 0.36, n, dtype=np.float32)
        raw = _smooth_noise(rng, n, passes=2)
        whoosh = raw - _smooth_noise(rng, n, passes=12) * 0.5
        whistle = np.sin(2 * np.pi * (520 + 380 * np.sin(t * 9.0)) * t) * 0.14
        self.sounds['AIR'] = _to_sound((whoosh * 0.75 + whistle) * _envelope(n, 0.08, 0.60), 0.36)

        # Earth hurl: deep sub-bass rumble + gritty stone crack
        n = int(sr * 0.46)
        t = np.linspace(0.0, 0.46, n, dtype=np.float32)
        rumble = np.sin(2 * np.pi * (78 * np.exp(-t * 2.2)) * t) * 0.75
        grit = _smooth_noise(rng, n, passes=3) * 0.45 * np.exp(-t * 5.0)
        self.sounds['EARTH'] = _to_sound((rumble + grit) * _envelope(n, 0.03, 0.50), 0.48)

        # Water torrent: bubbly resonant wave sweep
        n = int(sr * 0.40)
        t = np.linspace(0.0, 0.40, n, dtype=np.float32)
        bubble = np.sin(2 * np.pi * (280 + 240 * np.sin(t * 26.0)) * t) * 0.32
        splash = _smooth_noise(rng, n, passes=4) * 0.65
        self.sounds['WATER'] = _to_sound((splash + bubble) * _envelope(n, 0.05, 0.58), 0.38)

        # Fusion swell: rising resonant chord when two powers combine
        n = int(sr * 0.7)
        t = np.linspace(0.0, 0.7, n, dtype=np.float32)
        sweep = sum(np.sin(2 * np.pi * f * (1 + 0.6 * t) * t) * a for f, a in ((180, .5), (270, .3), (360, .2)))
        shimmer = _smooth_noise(rng, n, passes=2) * 0.12
        self.sounds['COMBO'] = _to_sound((sweep + shimmer) * _envelope(n, 0.45, 0.35), 0.42)

        # Lightning: sharp electric crackle
        n = int(sr * 0.38)
        t = np.linspace(0.0, 0.38, n, dtype=np.float32)
        crackle = rng.uniform(-1, 1, n).astype(np.float32) * (rng.uniform(0, 1, n) > 0.82)
        buzz = np.sign(np.sin(2 * np.pi * 120 * t)) * 0.25
        self.sounds['LIGHTNING'] = _to_sound((crackle * 0.9 + buzz) * np.exp(-t * 6.0), 0.40)

        # Enemy hit impact: punchy low thump + crisp crackle
        n = int(sr * 0.22)
        t = np.linspace(0.0, 0.22, n, dtype=np.float32)
        thump = np.sin(2 * np.pi * (165 * np.exp(-t * 10.0)) * t) * 0.85
        snap = _smooth_noise(rng, n, passes=2) * np.exp(-t * 18.0) * 0.55
        self.sounds['HIT'] = _to_sound((thump + snap) * _envelope(n, 0.02, 0.65), 0.48)

        # Enemy defeated: dramatic sub-bass boom + crystalline shatter burst
        n = int(sr * 0.55)
        t = np.linspace(0.0, 0.55, n, dtype=np.float32)
        boom = np.sin(2 * np.pi * (110 * np.exp(-t * 3.8)) * t) * 0.8
        shatter = _smooth_noise(rng, n, passes=2) * np.exp(-t * 4.5) * 0.65
        ring = np.sin(2 * np.pi * (720 - 380 * t) * t) * 0.22 * np.exp(-t * 5.0)
        self.sounds['DEFEAT'] = _to_sound((boom + shatter + ring) * _envelope(n, 0.02, 0.55), 0.52)

        # Sentinel warning pulse before an attack
        n = int(sr * 0.34)
        t = np.linspace(0.0, 0.34, n, dtype=np.float32)
        pulse = (np.sin(2 * np.pi * 330 * t) * 0.5 + np.sin(2 * np.pi * 495 * t) * 0.3) * (np.sin(2 * np.pi * 9 * t) > 0)
        self.sounds['ALERT'] = _to_sound(pulse * _envelope(n, 0.04, 0.45), 0.30)

        # Wrong element resists: dull metallic deflection
        n = int(sr * 0.24)
        t = np.linspace(0.0, 0.24, n, dtype=np.float32)
        clank = np.sin(2 * np.pi * 640 * t) * 0.35 + _smooth_noise(rng, n, passes=8) * 0.55
        self.sounds['RESIST'] = _to_sound(clank * np.exp(-t * 14.0), 0.34)

    BLAST = {'LAVA': 'EARTH', 'STEAM': 'WATER', 'ICE': 'WATER', 'SAND': 'AIR', 'MUD': 'EARTH',
             'TELEKINESIS': 'AIR', 'PLASMA': 'LIGHTNING', 'GRAVITY': 'AIR', 'METAL': 'EARTH',
             'TIDE': 'WATER'}

    def play_blast(self, element):
        self.play(self.BLAST.get(element, element))

    def play(self, name):
        if not self.enabled or self.muted:
            return
        snd = self.sounds.get(name)
        if snd is not None:
            snd.play()

    def toggle_mute(self):
        self.muted = not self.muted
        return self.muted

    def close(self):
        if self.enabled:
            try:
                pg.mixer.quit()
            except Exception:
                pass
