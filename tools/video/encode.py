"""ffmpeg plumbing: write segments from numpy frames, decode clips into frames, and the final size-capped encode."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from style import FPS, H, W


def ffmpeg():
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def write_segment(path, frames, fps=FPS):
    """Encode an iterator of HxWx3 uint8 frames to a high-quality intermediate; returns the frame count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.mp4')
    cmd = [ffmpeg(), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps),
           '-i', '-', '-c:v', 'libx264', '-preset', 'fast', '-crf', '12', '-pix_fmt', 'yuv420p', str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = 0
    try:
        for f in frames:
            assert f.shape == (H, W, 3) and f.dtype == np.uint8, (f.shape, f.dtype)
            proc.stdin.write(f.tobytes())
            n += 1
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f'ffmpeg failed writing {path}')
    tmp.replace(path)
    return n


def read_clip(path, w, h, start=0.0, duration=None, speed=1.0, fps=FPS):
    """Decode a clip, scaled and centre-cropped to w x h, sped up by `speed`, as uint8 frames.

    The scaling happens in ffmpeg, so 4K sources never reach Python at full size.
    `duration` is in output seconds.
    """
    vf = (f'setpts=PTS/{speed},fps={fps},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,'
          f'crop={w}:{h}')
    cmd = [ffmpeg(), '-v', 'error', '-ss', f'{start}', '-i', str(path)]
    if duration is not None:
        cmd += ['-t', f'{duration * speed}']
    cmd += ['-vf', vf, '-an', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    n_max = None if duration is None else int(round(duration * fps))
    n = 0
    last = None
    try:
        while n_max is None or n < n_max:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            last = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            yield last
            n += 1
        # a clip a frame short of the request: hold its last frame
        while n_max is not None and n < n_max and last is not None:
            yield last
            n += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def probe(path):
    """ffprobe's view of a file (format and streams), or None without ffprobe."""
    exe = shutil.which('ffprobe')
    if exe is None:
        return None
    out = subprocess.run([exe, '-v', 'error', '-show_entries',
                          'format=duration,size:stream=width,height,r_frame_rate,codec_name',
                          '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def final_encode(segments, duration, out, work, target_mb=40.0, max_mb=50.0):
    """Concatenate the segment files (duration: their total, s) and encode two-pass to about target_mb; fail above max_mb."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    listing = work / 'segments.txt'
    listing.write_text(''.join(f"file '{Path(s).resolve()}'\n" for s in segments))
    joined = work / 'joined.mp4'
    subprocess.run([ffmpeg(), '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(listing),
                    '-c', 'copy', str(joined)], check=True)
    kbps = int(target_mb * 8e3 / duration * 0.97)  # leave room for the container
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    common = ['-c:v', 'libx264', '-preset', 'slow', '-b:v', f'{kbps}k', '-maxrate', f'{int(kbps * 1.6)}k',
              '-bufsize', f'{kbps * 3}k', '-pix_fmt', 'yuv420p', '-r', str(FPS), '-passlogfile', str(work / 'x264pass')]
    subprocess.run([ffmpeg(), '-v', 'error', '-y', '-i', str(joined), *common, '-pass', '1', '-an', '-f', 'mp4',
                    '/dev/null'], check=True)
    subprocess.run([ffmpeg(), '-v', 'error', '-y', '-i', str(joined), *common, '-pass', '2', '-an',
                    '-movflags', '+faststart', str(out)], check=True)
    mb = out.stat().st_size / 1e6
    print(f'[assemble] {out}: {duration:.1f} s, {mb:.1f} MB at {kbps} kb/s')
    if mb > max_mb:
        raise SystemExit(f'{out} is {mb:.1f} MB, over the {max_mb:g} MB limit; lower --target-mb')
    return out
