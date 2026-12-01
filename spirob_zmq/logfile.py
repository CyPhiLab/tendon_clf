"""Recording files: one JSON record per line, gzip-compressed when the name ends in .gz.

launch.py records <run>.jsonl.gz. Every reader goes through read_lines, so old plain .jsonl files
still work. A recorder that was killed leaves a gzip file without its end marker; read_lines stops
at the last complete record instead of raising.
"""

import gzip
import sys
import zlib
from pathlib import Path

SUFFIX = '.jsonl.gz'
SUFFIXES = ('.jsonl.gz', '.jsonl')


def open_log(path, mode='r'):
    """Open a recording as text, through gzip when the name ends in .gz."""
    if str(path).endswith('.gz'):
        return gzip.open(path, mode.replace('t', '') + 't', compresslevel=6, encoding='utf-8')
    return open(path, mode, encoding='utf-8')


def read_lines(path):
    """Yield the lines of a recording; a truncated gzip file ends at its last complete line."""
    with open_log(path) as f:
        last = None
        try:
            for line in f:
                if last is not None:
                    yield last
                last = line
        except (EOFError, zlib.error, gzip.BadGzipFile) as error:
            print(f'{path}: recording ends early ({error}); reading up to there', file=sys.stderr)
            if last is not None and not last.endswith('\n'):
                last = None  # cut off mid-record
        if last is not None:
            yield last


def run_name(path):
    """The run name: the file name without .jsonl.gz or .jsonl."""
    name = Path(path).name
    for suffix in SUFFIXES:
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return Path(path).stem


def find_logs(directory, pattern='*'):
    """Recordings in directory matching pattern (plain and compressed); a run present both ways is listed once, compressed."""
    found = {}
    for suffix in reversed(SUFFIXES):  # .jsonl first, so .jsonl.gz overrides it
        for path in Path(directory).glob(pattern + suffix):
            found[(path.parent, run_name(path))] = path
    return sorted(found.values())
