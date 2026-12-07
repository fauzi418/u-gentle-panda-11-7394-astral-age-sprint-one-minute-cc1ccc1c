#!/usr/bin/env python3
"""Astral Age — pilot ident for an 80s New Age space-magic fantasy series.

Builds video.mp4 (720x1280, ~47 s, H.264 + AAC) from the eight painted
shots in shots/. Each shot drifts with a slow zoom/pan, shots crossfade
into one another, a chrome title fades in over the final hero shot, and
the soundtrack is an original synth pad + arpeggio generated here.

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


def load_shots():
    """Load shots upscaled 1.5x so zoomed crops stay sharp."""
    imgs = []
    for path in SHOTS:
        im = Image.open(path).convert("RGB")
        imgs.append(im.resize((W * 3 // 2, H * 3 // 2), Image.LANCZOS))
    return imgs


def shot_frame(im, t, index):
    """One frame of a shot at local time t: slow zoom, gentle pan.

    Even shots push in, odd shots pull back; the pan direction alternates
    so consecutive shots never drift the same way.
    """
    p = t / SHOT_LEN
    ease = p * p * (3 - 2 * p)                      # smoothstep
    if index % 2 == 0:
        zoom = 1.0 + 0.13 * ease                    # push in
    else:
        zoom = 1.13 - 0.13 * ease                   # pull back
    sw, sh = im.size
    cw, ch = sw / zoom, sh / zoom
    pan_x = (0.5 + (0.06 if index % 2 == 0 else -0.06) * (ease - 0.5) * 2)
    pan_y = 0.5 + (-0.04 if index % 3 == 0 else 0.03) * (ease - 0.5) * 2
    x0 = min(max(pan_x * sw - cw / 2, 0), sw - cw)
    y0 = min(max(pan_y * sh - ch / 2, 0), sh - ch)
    crop = im.crop((round(x0), round(y0), round(x0 + cw), round(y0 + ch)))
    return crop.resize((W, H), Image.LANCZOS)


def title_overlay():
    """Chrome-gradient 'ASTRAL AGE' title card, transparent background."""
    card = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    serif = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
    sans = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    if not os.path.exists(serif):                   # fall back gracefully
        serif = sans = None

    def text_mask(text, font_path, size, tracking):
        font = (ImageFont.truetype(font_path, size) if font_path
                else ImageFont.load_default())
        widths = [font.getlength(c) + tracking for c in text]
        tw, th = int(sum(widths)), size * 2
        mask = Image.new("L", (tw, th), 0)
        d = ImageDraw.Draw(mask)
        x = 0
        for c, cw in zip(text, widths):
            d.text((x, size // 2), c, font=font, fill=255)
            x += cw
        return mask.crop(mask.getbbox())

    def chrome(mask):
        """Fill a text mask with a silver -> teal -> violet gradient."""
        h = mask.height
        stops = [(0.0, (240, 248, 255)), (0.35, (150, 230, 240)),
                 (0.55, (70, 200, 220)), (0.8, (150, 120, 235)),
                 (1.0, (235, 220, 255))]
        grad = np.zeros((h, 3), dtype=np.float64)
        for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
            lo, hi = int(p0 * h), int(p1 * h)
            for i in range(lo, max(hi, lo + 1)):
                f = (i - lo) / max(hi - lo, 1)
                grad[i] = [c0[k] + (c1[k] - c0[k]) * f for k in range(3)]
        rgb = np.repeat(grad[:, None, :], mask.width, axis=1)
        out = Image.fromarray(rgb.astype(np.uint8), "RGB").convert("RGBA")
        out.putalpha(mask)
        return out

    title = chrome(text_mask("ASTRAL AGE", serif, 92, 10))
    if title.width > W - 80:                        # keep inside the frame
        scale = (W - 80) / title.width
        title = title.resize((W - 80, round(title.height * scale)),
                             Image.LANCZOS)
    sub = chrome(text_mask("one minute of star magic", sans, 34, 4))

    # soft teal glow behind the title
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    glow.paste((40, 220, 230, 255), ((W - title.width) // 2, 118), title)
    card.alpha_composite(glow.filter(ImageFilter.GaussianBlur(18)))
    card.alpha_composite(title, ((W - title.width) // 2, 118))
    card.alpha_composite(sub, ((W - sub.width) // 2, 118 + title.height + 26))
    return card


def synth_soundtrack(path):
    """Original dreamy pad + arpeggio, written as a 16-bit stereo WAV.

    Four slow chords (Am9 - Fmaj7 - Cmaj9 - G6) crossfade under a soft
    pentatonic arpeggio with bell-like plucks and a faint high shimmer.
    """
    n = int(TOTAL * SR)
    t = np.arange(n) / SR
    mix = np.zeros((n, 2))

    def freq(midi):
        return 440.0 * 2 ** ((midi - 69) / 12)

    # chord voicings as MIDI notes, root position spread wide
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
        # raised-cosine envelope: 4 s swell in, 4 s release, overlapping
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

    # arpeggio: A minor pentatonic bells, one note every 0.78 s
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
        mix[lo:lo + length, 0] += bell * (1 - pan)
        mix[lo:lo + length, 1] += bell * pan

    # faint star shimmer on top
    mix[:, 0] += 0.012 * np.sin(2 * np.pi * 2637 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.11 * t))
    mix[:, 1] += 0.012 * np.sin(2 * np.pi * 3136 * t) * (0.5 + 0.5 * np.cos(2 * np.pi * 0.09 * t))

    # global fade in / out, then soft-limit
    fade_in = np.clip(t / 2.0, 0, 1)
    fade_out = np.clip((TOTAL - t) / 3.5, 0, 1)
    mix *= (fade_in * fade_out)[:, None]
    mix = np.tanh(mix * 1.15) * 0.82

    pcm = (mix * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def render():
    shots = load_shots()
    title = title_overlay()
    synth_soundtrack(WAV)

    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
        "-r", str(FPS), "-i", "-",
        "-i", WAV,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        "-preset", "medium", "-profile:v", "high",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", "-movflags", "+faststart", OUT,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frames = int(TOTAL * FPS)
    title_start = TOTAL - 4.2                       # fade in over final shot
    for fi in range(frames):
        now = fi / FPS
        # which shot is on screen, and is the next one crossfading in?
        pos = now / (SHOT_LEN - FADE)
        idx = min(int(pos), len(shots) - 1)
        local = now - idx * (SHOT_LEN - FADE)
        frame = shot_frame(shots[idx], min(local, SHOT_LEN), idx)
        if idx < len(shots) - 1 and local > SHOT_LEN - FADE:
            alpha = (local - (SHOT_LEN - FADE)) / FADE
            nxt = shot_frame(shots[idx + 1], local - (SHOT_LEN - FADE), idx + 1)
            frame = Image.blend(frame, nxt, alpha)
        if now > title_start:
            a = min((now - title_start) / 1.6, 1.0)
            card = title.copy()
            card.putalpha(card.getchannel("A").point(lambda v: int(v * a)))
            frame = Image.alpha_composite(frame.convert("RGBA"), card).convert("RGB")
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()
    os.remove(WAV)
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed with code {proc.returncode}")
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB, {TOTAL:.2f} s)")


if __name__ == "__main__":
    render()
