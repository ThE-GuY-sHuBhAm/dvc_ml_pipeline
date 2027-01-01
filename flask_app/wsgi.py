"""Single-process Waitress entry point and lightweight Docker readiness probe."""

from http.client import HTTPConnection, HTTPException
import logging
import os
import signal
import sys
from time import monotonic


def port():
    value = os.environ.get("PORT", "")
    if not (value.isascii() and value.isdecimal() and len(value) <= 5
            and 1024 <= int(value) <= 65535):
        raise SystemExit("Invalid or missing PORT")
    return int(value)


def probe():
    connection = HTTPConnection("127.0.0.1", port(), timeout=2)
    try:
        connection.request("GET", "/health/ready")
        return 0 if connection.getresponse().status == 200 else 1
    except (OSError, HTTPException):
        return 1
    finally:
        connection.close()


def serve():
    from waitress import create_server, wasyncore

    listen_port = port()
    for key in ("NLTK_DATA", "IMDB_SCHEMA_VERSION", "IMDB_PREPROCESSING_VERSION"):
        if not os.environ.get(key):
            raise SystemExit(f"Missing required setting {key}")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    # WP-09 initializes once, before the listener opens. Failed verification
    # retains liveness and 503 readiness without a second model lookup.
    from flask_app.app import app

    if stopping:
        return
    sockets = {}
    server = create_server(
        app, host="0.0.0.0", port=listen_port, map=sockets, threads=1,
        connection_limit=32, backlog=16, channel_timeout=30,
        max_request_header_size=16384, max_request_body_size=131072,
        expose_tracebacks=False, clear_untrusted_proxy_headers=True,
    )
    logging.info("listener_started port=%d threads=1", listen_port)

    def poll():
        wasyncore.loop(timeout=0.2, count=1, map=sockets)

    try:
        while not stopping:
            poll()
        # Continue pumping Waitress I/O while queued responses are flushed.
        server.accepting = False
        deadline = monotonic() + 8
        while any(channel.requests or channel.total_outbufs_len
                  for channel in list(server.active_channels.values())):
            if monotonic() >= deadline:
                logging.warning("drain_timeout")
                break
            poll()
    finally:
        server.task_dispatcher.shutdown(timeout=2)
        wasyncore.close_all(sockets)
        logging.info("listener_stopped")


if __name__ == "__main__":
    if sys.argv[1:] == ["--healthcheck"]:
        sys.exit(probe())
    if sys.argv[1:]:
        sys.exit("Unexpected server arguments")
    serve()
