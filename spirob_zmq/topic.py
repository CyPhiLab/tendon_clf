"""echo / hz / record topics. record writes JSON lines, gzip-compressed when the output name ends in .gz."""

import argparse
import json
import time

import zmq

from spirob_zmq.core import SUB_ADDR, decode
from spirob_zmq.logfile import open_log

FLUSH_PERIOD_S = 1.0  # a killed recorder loses at most this much


def _socket(topics):
    sock = zmq.Context.instance().socket(zmq.SUB)
    sock.connect(SUB_ADDR)
    for topic in topics or ['']:
        sock.setsockopt(zmq.SUBSCRIBE, topic.encode())
    return sock


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p_echo = sub.add_parser('echo')
    p_echo.add_argument('topic')
    p_hz = sub.add_parser('hz')
    p_hz.add_argument('topic')
    p_rec = sub.add_parser('record')
    p_rec.add_argument('output')
    p_rec.add_argument('topics', nargs='*')
    args = parser.parse_args(argv)

    topics = [args.topic] if args.cmd in ('echo', 'hz') else args.topics
    sock = _socket(topics)
    wanted = set(topics)
    try:
        if args.cmd == 'echo':
            while True:
                topic, msg = decode(sock.recv_multipart())
                if topic in wanted:
                    print(json.dumps(msg), flush=True)
        elif args.cmd == 'hz':
            count, t0 = 0, time.monotonic()
            while True:
                if sock.poll(1000):
                    topic, _ = decode(sock.recv_multipart())
                    count += topic in wanted
                now = time.monotonic()
                if now - t0 >= 1.0:
                    print(f'{args.topic}: {count / (now - t0):.1f} Hz', flush=True)
                    count, t0 = 0, now
        else:
            with open_log(args.output, 'w') as f:
                last_flush = time.monotonic()
                try:
                    while True:
                        topic, msg = decode(sock.recv_multipart())
                        if not wanted or topic in wanted:
                            f.write(json.dumps({'t': time.time(), 'topic': topic, 'msg': msg}) + '\n')
                        if time.monotonic() - last_flush >= FLUSH_PERIOD_S:
                            f.flush()
                            last_flush = time.monotonic()
                except KeyboardInterrupt:
                    pass  # leave the with block normally, so a .gz file gets its end marker
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
