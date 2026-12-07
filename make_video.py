#!/usr/bin/env python3
"""Astral Age — pilot ident for an 80s New Age space-magic fantasy series.

Builds video.mp4 (720x1280, ~47 s, H.264 + AAC) from the eight painted
shots in shots/. Each shot drifts with a slow zoom/pan under drifting
star-dust, soft bokeh orbs and twinkling four-point sparkles; a pulsing
bloom, a split-tone grade and a cinematic vignette unify the shots.
Shots crossfade through a diagonal sweep of sigil-light, a chrome title
opens the ident over the first shot and returns, larger, over the final
hero shot, and the soundtrack is an original synth pad + arpeggio with a
soft sub-bass pulse, cosmic wind and transition chimes, generated here.

Needs: Python 3, Pillow, numpy, and ffmpeg on PATH.
Run:   python3 make_video.py
"""

import math
import os
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SHOTS = [os.path.join(HERE, "shots", f"shot-{i}.jpg") for i in range(1, 9)]
OUT = os.path.join(HERE, "video.mp4")
WAV = os.path.join(HERE, "_soundtrack.wav")

W, H = 720, 1280          # vertical frame
FPS = 24
SHOT_LEN = 6.5            # seconds each shot plays
FADE = 0.75               # crossfade overlap between shots
TOTAL = SHOT_LEN * len(SHOTS) - FADE * (len(SHOTS) - 1)   # 46.75 s
SR = 44100                # audio sample rate
RNG = np.random.default_rng(1986)          # fixed seed: same magic every build


# ---------------------------------------------------------------- shots

def load_shots():
    """Load shots upscaled 1.5x so zoomed crops stay sharp."""
    imgs = []
    for path in SHOTS:
        im = Image.open(path).convert("RGB")
        imgs.append(im.resize((W * 3 // 2, H * 3 // 2), Image.LANCZOS))
    return imgs


def shot_frame(im, t, index):
    """One frame of a shot at local time t: slow zoom, gentle pan, breath.

    Even shots push in, odd shots pull back; the pan direction alternates
    so consecutive shots never drift the same way.
    """
    p = min(max(t / SHOT_LEN, 0.0), 1.0)
    ease = p * p * (3 - 2 * p)                      # smoothstep
    if index % 2 == 0:
        zoom = 1.0 + 0.16 * ease                    # push in
    else:
        zoom = 1.16 - 0.16 * ease                   # pull back
    sw, sh = im.size
    cw, ch = sw / zoom, sh / zoom
    pan_x = 0.5 + (0.07 if index % 2 == 0 else -0.07) * (ease - 0.5) * 2
    pan_y = 0.5 + (-0.045 if index % 3 == 0 else 0.035) * (ease - 0.5) * 2
    pan_x += 0.004 * math.sin(t * 0.55 + index * 1.7)   # slow breathing sway
    pan_y += 0.003 * math.cos(t * 0.42 + index * 2.3)
    x0 = min(max(pan_x * sw - cw / 2, 0), sw - cw)
    y0 = min(max(pan_y * sh - ch / 2, 0), sh - ch)
    crop = im.crop((round(x0), round(y0), round(x0 + cw), round(y0 + ch)))
    return crop.resize((W, H), Image.LANCZOS)


# ------------------------------------------------------- grade and glow

_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
_r = np.sqrt(((_xx - W / 2) / (W * 0.72)) ** 2 + ((_yy - H / 2) / (H * 0.62)) ** 2)
_vig = np.clip((_r - 0.52) / 0.75, 0, 1)
VIGNETTE = (1.0 - 0.40 * (_vig * _vig * (3 - 2 * _vig)))[..., None].astype(np.float32)
SWEEP_U = (_xx / W * 0.72 + _yy / H * 0.28).astype(np.float32)   # diagonal axis


def grade(frame, now, fade_boost=0.0):
    """Split-tone grade, pulsing bloom and vignette. frame: float32 0..1."""
    luma = frame @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    frame = luma[..., None] + (frame - luma[..., None]) * 1.10       # saturation
    frame = frame + 0.055 * np.sin(np.pi * np.clip(frame, 0, 1)) * (frame - 0.5) * 2
    shadow = (1 - luma)[..., None] ** 2                              # teal shadows
    high = luma[..., None] ** 2                                      # warm highlights
    frame = frame + shadow * np.array([-0.012, 0.020, 0.030], np.float32)
    frame = frame + high * np.array([0.028, 0.012, -0.014], np.float32)

    # bloom: bright areas, blurred small, screened back with a slow pulse
    small = Image.fromarray((np.clip(frame, 0, 1) * 255).astype(np.uint8))
    small = small.resize((180, 320), Image.BILINEAR)
    glow = np.asarray(small.filter(ImageFilter.GaussianBlur(7)), np.float32) / 255
    glow = np.clip(glow - 0.42, 0, 1) ** 1.6
    glow = np.asarray(Image.fromarray((glow * 255).astype(np.uint8))
                      .resize((W, H), Image.BILINEAR), np.float32) / 255
    pulse = 0.34 + 0.10 * math.sin(now * 1.15) + fade_boost
    frame = 1 - (1 - np.clip(frame, 0, 1)) * (1 - glow * pulse)
    return np.clip(frame * VIGNETTE, 0, 1)


# ------------------------------------------------------------ particles

DUST_COLORS = [(1.0, 0.85, 0.55), (0.55, 0.95, 1.0), (0.78, 0.68, 1.0),
               (1.0, 0.98, 0.92), (1.0, 0.72, 0.85)]


def _sprite(kind, size):
    """Soft radial sprite (dust / bokeh) or four-point star (sparkle)."""
    ax = np.linspace(-1, 1, size, dtype=np.float32)
    x, y = np.meshgrid(ax, ax)
    if kind == "sparkle":
        s = (np.exp(-np.abs(x) * 14) * np.exp(-np.abs(y) * 2.6)
             + np.exp(-np.abs(y) * 14) * np.exp(-np.abs(x) * 2.6)
             + 1.6 * np.exp(-(x * x + y * y) * 26))
    elif kind == "bokeh":
        s = np.exp(-(x * x + y * y) * 2.2)
    else:                                            # dust mote
        s = np.exp(-(x * x + y * y) * 5.0)
    return s.astype(np.float32)


class Particles:
    """Three drifting layers: dust motes, bokeh orbs, twinkling sparkles."""

    def __init__(self):
        self.layers = []
        specs = [("dust", 150, (7, 17), 0.50),       # kind, count, size px, alpha
                 ("bokeh", 20, (52, 130), 0.10),
                 ("sparkle", 26, (26, 58), 0.85)]
        for kind, count, (lo, hi), alpha in specs:
            layer = []
            for _ in range(count):
                size = int(RNG.integers(lo, hi)) | 1
                layer.append(dict(
                    sprite=_sprite(kind, size),
                    color=np.array(DUST_COLORS[RNG.integers(len(DUST_COLORS))],
                                   np.float32),
                    x=RNG.random(), y=RNG.random(),
                    rise=RNG.uniform(0.004, 0.016),          # drift upward /s
                    sway=RNG.uniform(0.004, 0.018),
                    sway_f=RNG.uniform(0.25, 0.8),
                    phase=RNG.uniform(0, 2 * np.pi),
                    twinkle_f=RNG.uniform(0.7, 2.4),
                    alpha=alpha * RNG.uniform(0.45, 1.0),
                ))
            self.layers.append(layer)

    def overlay(self, now):
        """Additive light canvas for time `now` (float32, screened later)."""
        canvas = np.zeros((H, W, 3), np.float32)
        for layer in self.layers:
            for p in layer:
                x = (p["x"] + p["sway"] * math.sin(now * p["sway_f"] + p["phase"])) % 1.0
                y = (p["y"] - now * p["rise"]) % 1.0
                tw = 0.55 + 0.45 * math.sin(now * p["twinkle_f"] * 2 * math.pi
                                            + p["phase"] * 3)
                sprite = p["sprite"]
                size = sprite.shape[0]
                cx, cy = int(x * W), int(y * H)
                x0, x1 = max(cx - size // 2, 0), min(cx + size // 2 + 1, W)
                y0, y1 = max(cy - size // 2, 0), min(cy + size // 2 + 1, H)
                if x1 <= x0 or y1 <= y0:
                    continue
                sx0, sy0 = x0 - (cx - size // 2), y0 - (cy - size // 2)
                stamp = sprite[sy0:sy0 + y1 - y0, sx0:sx0 + x1 - x0]
                canvas[y0:y1, x0:x1] += stamp[..., None] * (p["color"]
                                                            * p["alpha"] * tw)
        return canvas


# ---------------------------------------------------------------- title

def _font(name, size):
    path = f"/usr/share/fonts/truetype/noto/{name}"
    if not os.path.exists(path):
        path = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
    return ImageFont.truetype(path, size)


def _text_mask(text, font, tracking):
    widths = [font.getlength(c) + tracking for c in text]
    mask = Image.new("L", (int(sum(widths)) + 8, font.size * 2), 0)
    d = ImageDraw.Draw(mask)
    x = 4
    for c, cw in zip(text, widths):
        d.text((x, font.size // 2), c, font=font, fill=255)
        x += cw
    return mask.crop(mask.getbbox())


def _chrome(mask):
    """Fill a text mask with a bright silver -> teal -> violet gradient."""
    h = mask.height
    stops = [(0.0, (255, 255, 255)), (0.32, (190, 242, 252)),
             (0.52, (84, 214, 232)), (0.74, (140, 116, 240)),
             (1.0, (246, 232, 255))]
    grad = np.zeros((h, 3), np.float64)
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        lo, hi = int(p0 * h), int(p1 * h)
        for i in range(lo, max(hi, lo + 1)):
            f = (i - lo) / max(hi - lo, 1)
            grad[i] = [c0[k] + (c1[k] - c0[k]) * f for k in range(3)]
    rgb = np.repeat(grad[:, None, :], mask.width, axis=1)
    out = Image.fromarray(rgb.astype(np.uint8), "RGB").convert("RGBA")
    out.putalpha(mask)
    return out


def title_card(size=96, subtitle=True):
    """Chrome title with dark halo, teal glow, gold rules; transparent bg."""
    card = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    title = _chrome(_text_mask("ASTRAL AGE",
                               _font("NotoSerifDisplay-Bold.ttf", size), size // 7))
    if title.width > W - 56:
        s = (W - 56) / title.width
        title = title.resize((W - 56, round(title.height * s)), Image.LANCZOS)
    tx, ty = (W - title.width) // 2, 0
    mask = title.getchannel("A")

    halo = Image.new("RGBA", (W, H), (0, 0, 0, 0))          # dark seat for legibility
    halo.paste((8, 4, 34, 248), (tx, ty + 3),
               mask.filter(ImageFilter.MaxFilter(11)))
    card.alpha_composite(halo.filter(ImageFilter.GaussianBlur(16)))
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))          # teal magic glow
    glow.paste((46, 215, 235, 255), (tx, ty), mask)
    card.alpha_composite(glow.filter(ImageFilter.GaussianBlur(20)))
    card.alpha_composite(title, (tx, ty))

    # gold rules with a centre diamond, under the title
    ry = ty + title.height + size // 4
    d = ImageDraw.Draw(card)
    gold = (244, 205, 120, 235)
    d.line([(W // 2 - title.width // 2, ry), (W // 2 - 22, ry)], fill=gold, width=2)
    d.line([(W // 2 + 22, ry), (W // 2 + title.width // 2, ry)], fill=gold, width=2)
    d.polygon([(W // 2, ry - 8), (W // 2 + 8, ry), (W // 2, ry + 8),
               (W // 2 - 8, ry)], fill=gold)

    if subtitle:
        sub = _chrome(_text_mask("ONE MINUTE OF STAR MAGIC",
                                 _font("NotoSans-Light.ttf", 27), 7))
        sx, sy = (W - sub.width) // 2, ry + 24
        shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        shadow.paste((6, 3, 28, 230), (sx, sy + 2),
                     sub.getchannel("A").filter(ImageFilter.MaxFilter(5)))
        card.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(6)))
        card.alpha_composite(sub, (sx, sy))
    return card


def composite_title(frame, card, y, alpha, now):
    """Alpha-composite a title card (its art sits at the card's top) at y.

    A slow highlight sweeps across the lettering every few seconds.
    """
    if alpha <= 0:
        return frame
    arr = np.asarray(card, np.float32) / 255
    band = np.exp(-(((SWEEP_U - ((now % 3.6) / 3.6 * 1.7 - 0.35)) / 0.13) ** 2))
    arr[..., :3] = np.clip(arr[..., :3] + band[..., None] * 0.38
                           * (arr[..., 3:4] > 0.4), 0, 1)
    a = arr[..., 3:4] * alpha
    region = frame[y:y + H - y] if y else frame
    src = arr[:region.shape[0]]
    frame[y:y + region.shape[0]] = src[..., :3] * a[:region.shape[0]] \
        + region * (1 - a[:region.shape[0]])
    return frame


# ------------------------------------------------------------- soundtrack

def synth_soundtrack(path):
    """Original dreamy pad + arpeggio, written as a 16-bit stereo WAV.

    Four slow chords (Am9 - Fmaj7 - Cmaj9 - G6) crossfade under a soft
    pentatonic arpeggio with bell-like plucks and a dotted echo, a gentle
    sub-bass pulse on each chord root, cosmic wind, chime glissandi at
    every shot change, and a faint high shimmer.
    """
    n = int(TOTAL * SR)
    t = np.arange(n) / SR
    mix = np.zeros((n, 2))

    def freq(midi):
        return 440.0 * 2 ** ((midi - 69) / 12)

    chords = [
        [45, 52, 55, 59, 64],   # Am9
        [41, 48, 52, 57, 64],   # Fmaj7
        [48, 55, 59, 62, 67],   # Cmaj9
        [43, 50, 55, 59, 64],   # G6
    ]
    seg = TOTAL / len(chords)
    for ci, chord in enumerate(chords):
        start, end = ci * seg, (ci + 1) * seg
        lo = max(int((start - 2.0) * SR), 0)
        hi = min(int((end + 2.0) * SR), n)
        tt = t[lo:hi]
        env = np.clip((tt - (start - 2.0)) / 4.0, 0, 1)
        env *= np.clip(((end + 2.0) - tt) / 4.0, 0, 1)
        env = 0.5 - 0.5 * np.cos(np.pi * env)
        pad = np.zeros(hi - lo)
        for note in chord:
            f = freq(note)
            for detune in (-0.15, 0.15):            # slow chorus shimmer
                pad += np.sin(2 * np.pi * (f + detune) * tt
                              + 0.6 * np.sin(2 * np.pi * 0.07 * tt + note))
            pad += 0.35 * np.sin(2 * np.pi * 2 * f * tt)
        pad *= env * 0.055
        mix[lo:hi, 0] += pad
        mix[lo:hi, 1] += np.roll(pad, 613)          # slight stereo width

        # sub-bass heartbeat on the chord root, two soft pulses per bar
        root = freq(chord[0] - 12)
        pulse_env = np.exp(-((tt - start) % 1.56) * 2.6) \
            + 0.55 * np.exp(-(((tt - start) % 1.56) - 0.78).clip(0) * 3.2) \
            * (((tt - start) % 1.56) >= 0.78)
        sub = (np.sin(2 * np.pi * root * tt)
               + 0.30 * np.sin(2 * np.pi * 2 * root * tt)) \
            * pulse_env * env * 0.115
        mix[lo:hi, 0] += sub
        mix[lo:hi, 1] += sub

    # cosmic wind: low-passed noise swelling slowly, decorrelated per ear
    for ch in range(2):
        noise = RNG.standard_normal(n)
        spec = np.fft.rfft(noise)
        freqs = np.fft.rfftfreq(n, 1 / SR)
        spec *= np.exp(-freqs / 320) / (1 + (freqs / 90) ** 2)
        wind = np.fft.irfft(spec, n)
        wind /= np.abs(wind).max()
        swell = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.045 * t
                                                  + ch * 1.9)) ** 2
        mix[:, ch] += wind * swell * 0.045

    # arpeggio: A minor pentatonic bells, one note every 0.78 s, with echo
    arp = np.zeros((n, 2))
    scale = [69, 72, 74, 76, 79, 81, 84, 81, 79, 76, 74, 72]
    step = 0.78
    for i in range(int(TOTAL / step)):
        at = 1.2 + i * step
        if at > TOTAL - 1.5:
            break
        note = scale[i % len(scale)] + (12 if i % 24 >= 18 else 0)
        f = freq(note)
        lo = int(at * SR)
        length = min(int(2.4 * SR), n - lo)
        tt = np.arange(length) / SR
        bell = (np.sin(2 * np.pi * f * tt)
                + 0.45 * np.sin(2 * np.pi * 2.76 * f * tt)
                + 0.18 * np.sin(2 * np.pi * 5.4 * f * tt))
        bell *= np.exp(-tt * 2.1) * (1 - np.exp(-tt * 90)) * 0.16
        pan = 0.5 + 0.32 * math.sin(i * 1.7)
        arp[lo:lo + length, 0] += bell * (1 - pan)
        arp[lo:lo + length, 1] += bell * pan
    mix += arp
    for delay, gain in ((0.39, 0.34), (0.78, 0.18), (1.17, 0.09)):
        d = int(delay * SR)
        mix[d:, 0] += arp[:-d, 1] * gain            # echoes cross the stereo field
        mix[d:, 1] += arp[:-d, 0] * gain

    # chime glissando sweeping up at every shot change, and for the title
    def chime(at, base=81, gain=0.075):
        for k, note in enumerate([base, base + 3, base + 7, base + 12, base + 15]):
            start = at + k * 0.09
            lo = int(start * SR)
            if lo >= n:
                return
            length = min(int(2.8 * SR), n - lo)
            tt = np.arange(length) / SR
            f = freq(note)
            tone = (np.sin(2 * np.pi * f * tt)
                    + 0.35 * np.sin(2 * np.pi * 3.01 * f * tt))
            tone *= np.exp(-tt * 1.7) * (1 - np.exp(-tt * 140)) * gain
            pan = 0.18 + 0.16 * k                   # sweep left to right
            mix[lo:lo + length, 0] += tone * (1 - pan)
            mix[lo:lo + length, 1] += tone * pan

    for i in range(1, len(SHOTS)):
        chime(i * (SHOT_LEN - FADE) - 0.18, base=76 + (i % 3) * 2)
    chime(TOTAL - 6.0, base=81, gain=0.11)          # final title arrival
    chime(0.55, base=84, gain=0.06)                 # opening title sparkle

    # faint star shimmer on top
    mix[:, 0] += 0.012 * np.sin(2 * np.pi * 2637 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.11 * t))
    mix[:, 1] += 0.012 * np.sin(2 * np.pi * 3136 * t) * (0.5 + 0.5 * np.cos(2 * np.pi * 0.09 * t))

    # global fade in / out, soft-limit, normalise
    fade_in = np.clip(t / 2.0, 0, 1)
    fade_out = np.clip((TOTAL - t) / 3.5, 0, 1)
    mix *= (fade_in * fade_out)[:, None]
    mix = np.tanh(mix * 1.15)
    mix *= 0.89 / max(np.abs(mix).max(), 1e-9)

    pcm = (mix * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- render

def smooth(a):
    a = min(max(a, 0.0), 1.0)
    return a * a * (3 - 2 * a)


def render():
    shots = load_shots()
    title = title_card(96, subtitle=True)
    opening = title_card(66, subtitle=False)
    particles = Particles()
    synth_soundtrack(WAV)

    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
        "-r", str(FPS), "-i", "-",
        "-i", WAV,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-preset", "slow", "-profile:v", "high", "-tune", "film",
        "-c:a", "aac", "-b:a", "160k",
        "-shortest", "-movflags", "+faststart", OUT,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frames = int(TOTAL * FPS)
    title_start = TOTAL - 6.0                       # fade in over final shot
    for fi in range(frames):
        now = fi / FPS
        seg = SHOT_LEN - FADE                       # each shot starts every seg s
        idx = min(int(now / seg), len(shots) - 1)
        local = now - idx * seg
        frame = shot_frame(shots[idx], min(local, SHOT_LEN), idx)
        fade_a = 0.0
        if idx > 0 and local < FADE:                # previous shot dissolving out
            fade_a = local / FADE
            prev = shot_frame(shots[idx - 1], local + seg, idx - 1)
            frame = Image.blend(prev, frame, smooth(fade_a))
        arr = np.asarray(frame, np.float32) / 255
        boost = 0.30 * math.sin(math.pi * fade_a) if fade_a else 0.0
        arr = grade(arr, now, boost)

        if fade_a:                                  # diagonal sigil-light sweep
            centre = -0.25 + 1.55 * smooth(fade_a)
            band = np.exp(-(((SWEEP_U - centre) / 0.15) ** 2))
            light = band[..., None] * np.array([0.55, 0.92, 1.0], np.float32) \
                * (0.42 * math.sin(math.pi * fade_a))
            arr = 1 - (1 - arr) * (1 - np.clip(light, 0, 1))

        dust = particles.overlay(now)               # star magic, always drifting
        if fade_a:
            dust *= 1 + 0.9 * math.sin(math.pi * fade_a)
        arr = 1 - (1 - arr) * (1 - np.clip(dust, 0, 1))

        # opening title, low over the first shot, then away
        open_a = smooth((now - 0.7) / 1.3) * (1 - smooth((now - 4.3) / 1.1))
        arr = composite_title(arr, opening, 1012, open_a, now)
        # final title, fully arrived well before the last still is taken
        arr = composite_title(arr, title, 86, smooth((now - title_start) / 1.8), now)

        if now < 0.7:                               # fade up from black
            arr *= smooth(now / 0.7)
        if now > TOTAL - 0.8:                       # and gently back down
            arr *= 1 - 0.85 * smooth((now - (TOTAL - 0.8)) / 0.8)
        proc.stdin.write((np.clip(arr, 0, 1) * 255).astype(np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()
    os.remove(WAV)
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed with code {proc.returncode}")
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB, {TOTAL:.2f} s)")


if __name__ == "__main__":
    render()
