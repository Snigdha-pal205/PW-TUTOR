"""Capture a live annotation run as a shareable terminal replay."""

import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def record(model):
    output = Path("output/workflow-recording.mp4")
    command = [
        "python3", "annotate.py", "inputs/question.png", "inputs/narration.mp3",
        "output/annotated-lesson.mp4", "--model", model,
    ]
    command_text = shlex.join(command)
    lines = ["$ " + command_text[:90], "  " + command_text[90:]]
    started = time.monotonic()
    events = [(0, list(lines))]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line.rstrip())
            events.append((time.monotonic() - started, list(lines)))
        if process.wait():
            raise SystemExit(process.returncode)

    font_path = "/System/Library/Fonts/Menlo.ttc"
    mono = ImageFont.truetype(font_path, 19)
    small = ImageFont.truetype(font_path, 16)
    with tempfile.TemporaryDirectory(prefix="pw-run-") as temp:
        directory = Path(temp)
        manifest = []
        for index, (timestamp, visible) in enumerate(events):
            frame = Image.new("RGB", (1280, 720), "#edeaf8")
            draw = ImageDraw.Draw(frame)
            draw.rounded_rectangle((49, 41, 1230, 679), radius=20, fill="#111928")
            draw.rounded_rectangle((49, 41, 1230, 101), radius=20, fill="#222c3f")
            for x, color in [(77, "#f47d83"), (97, "#f7c774"), (117, "#78d6ac")]:
                draw.ellipse((x, 66, x + 10, 76), fill=color)
            draw.text((142, 62), "AI Tutor / Live terminal capture", font=small, fill="#e2e8f4")
            draw.text((1090, 62), f"{timestamp:05.1f}s", font=small, fill="#afc0da")
            for row, line in enumerate(visible[-21:]):
                color = "#86f1c4" if line.startswith(("Saved", "$")) else "#dbe6f6"
                if line.startswith("["):
                    color = "#b7b8ff"
                draw.text((78, 127 + row * 25), line, font=mono, fill=color)
            name = f"frame-{index:03d}.png"
            frame.save(directory / name)
            hold = events[index + 1][0] - timestamp if index + 1 < len(events) else 3
            manifest.extend([f"file '{name}'", f"duration {max(1 / 30, hold):.4f}"])
        manifest.append(f"file '{name}'")
        timeline = directory / "timeline.txt"
        timeline.write_text("\n".join(manifest) + "\n")
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(timeline),
            "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output),
        ], check=True)
    print(f"Saved {output}")


if __name__ == "__main__":
    record(sys.argv[1] if len(sys.argv) > 1 else ".models/ggml-base.en.bin")
