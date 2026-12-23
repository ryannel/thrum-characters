"""Render and decode the portable seven-second take in a clean Three.js page."""

import argparse, base64, subprocess, time
from pathlib import Path
import cv2, numpy as np
from playwright.sync_api import sync_playwright


def verify(file, rate=24, clip=None):
    video = cv2.VideoCapture(str(file))
    assert video.get(cv2.CAP_PROP_FPS) == rate
    ids = [0, 10, 20, 30, 40, 50, 59, 68, 76, 84, 93, 101, 110, 117, 127, 137, 147, 167]
    ids = [round(i * rate / 24) for i in ids]
    if clip:
        ids = [
            round(i * rate)
            for i in (
                0,
                0.54,
                1.0,
                1.62,
                2.1,
                2.9,
                3.8,
                4.14,
                4.57,
                4.74,
                4.89,
                5.08,
                5.25,
                5.48,
                5.69,
                5.95,
                6.32,
                6.95,
            )
        ]
        labels = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=duration",
                "-of",
                "csv=p=0",
                str(file),
            ]
        )
        assert abs(float(labels) - 7) < 0.01
    frames = []
    for i in range(rate * 7):
        ok, im = video.read()
        if not ok or im.shape[:2] != (720, 640):
            raise ValueError((file, i))
        if i in ids:
            frames.append(cv2.resize(im, (176, 198), interpolation=cv2.INTER_AREA))
    assert not video.read()[0]
    video.release()
    cv2.imwrite(
        str(file.parent / (clip + ".jpg" if clip else "film.jpg")),
        np.vstack([np.hstack(frames[i : i + 6]) for i in range(0, 18, 6)]),
        [cv2.IMWRITE_JPEG_QUALITY, 96],
    )


def render(browser, args, name, file):
    start = time.monotonic()
    stage = file.with_suffix(".partial.mp4")
    page = browser.new_page(viewport=dict(width=640, height=720))
    page.on("pageerror", lambda e: print(e, flush=True))
    page.goto(
        f"http://127.0.0.1:{args.port}/?still&room&detail&asset={args.asset}&person={name}&clip={args.clip or 'Approach'}"
    )
    page.wait_for_function("!!window.frame", timeout=90000)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "image2pipe",
        "-c:v",
        "mjpeg",
        "-framerate",
        str(args.rate),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        "-movflags",
        "+faststart",
        str(stage),
    ]
    if args.clip:
        index = cmd.index("-") + 1
        cmd[index:index] = [
            "-i",
            str(
                ((args.audio_root / name) if args.audio_root else file.parent)
                / (args.clip + ".wav")
            ),
            "-c:a",
            "aac",
            "-b:a",
            "96k",
        ]
        if page.locator("#clip").input_value() != args.clip:
            raise ValueError(args.clip)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        for f in range(args.rate * 7):
            pipe.stdin.write(
                base64.b64decode(page.evaluate("(t)=>window.frame(t)", f / args.rate))
            )
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("ffmpeg")
    page.close()
    verify(stage, args.rate, args.clip)
    stage.replace(file)
    print(name, round(time.monotonic() - start, 1), "sec", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("people", nargs="+")
    parser.add_argument("--port", type=int, default=5290)
    parser.add_argument("--asset", default="relief")
    parser.add_argument("--root", type=Path, default=Path(".cache/relief90"))
    parser.add_argument("--audio-root", type=Path, help="Reuse a previous voice take")
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Enable native hardware rendering on a trusted local machine",
    )
    parser.add_argument("--rate", type=int, choices=[24, 30, 60], default=24)
    parser.add_argument("--clip", choices=["Approach", "Reply", "Pickup"])
    args = parser.parse_args()
    with sync_playwright() as pw:
        versions = sorted(
            (Path.home() / "Library/Caches/ms-playwright").glob(
                "chromium_headless_shell-*/*/chrome-headless-shell"
            )
        )
        browser = (
            None
            if args.check
            else pw.chromium.launch(
                executable_path=str(versions[-1]) if versions else None,
                args=["--enable-gpu"] if args.gpu else ["--enable-unsafe-swiftshader"],
            )
        )
        for name in args.people:
            file = args.root / name / (args.clip + ".mp4" if args.clip else "take.mp4")
            if args.check:
                verify(file, args.rate, args.clip)
            else:
                render(browser, args, name, file)
        if browser:
            browser.close()


if __name__ == "__main__":
    main()
