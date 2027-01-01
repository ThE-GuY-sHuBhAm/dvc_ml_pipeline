"""In-container HTTP checks. The Docker tests pipe this file to Python over stdin."""

from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time


def request(path, body=None, media="application/json"):
    conn = HTTPConnection("127.0.0.1", int(os.environ["PORT"]), timeout=5)
    try:
        conn.request("GET" if body is None else "POST", path, body, {"Content-Type": media})
        response = conn.getresponse()
        assert response.getheader("Cache-Control") == "no-store"
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def age():
    ticks = int(Path("/proc/1/stat").read_text().split()[21])
    return round(float(Path("/proc/uptime").read_text().split()[0])
                 - ticks / os.sysconf("SC_CLK_TCK"), 3)


def worker_kib():
    fields = (line.split() for line in Path("/proc/1/status").read_text().splitlines())
    return {parts[0][:-1]: int(parts[1]) for parts in fields if parts[0] in ("VmRSS:", "VmHWM:")}


def main(ready):
    assert os.getuid() == os.getgid() == 10001
    assert os.statvfs("/app").f_flag & os.ST_RDONLY
    assert os.statvfs("/bundle").f_flag & os.ST_RDONLY
    assert not list(Path("/app").rglob("*.pkl"))
    deadline = time.monotonic() + 90
    while True:
        try:
            assert request("/health/live") == (200, {"status": "alive"})
            break
        except ConnectionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)

    results = {"live_s": age()}
    if not ready:
        assert request("/health/ready") == (503, {"status": "not_ready"})
        assert request("/predict", '{"review":"synthetic probe"}') == (
            503, {"error": {"code": "model_not_ready"}})
        return results

    assert request("/health/ready") == (200, {"status": "ready"})
    results.update(ready_s=age(), before_kib=worker_kib())
    for url, marker in (("/", b"Movie Sentiment Analysis"), ("/static/analyzer.js", b"fetch("),
                        ("/static/analyzer.css", b"@media"), ("/static/film.svg", b"<svg"),
                        ("/static/cinema.svg", b"<svg")):
        conn = HTTPConnection("127.0.0.1", int(os.environ["PORT"]), timeout=5)
        try:
            conn.request("GET", url)
            response = conn.getresponse()
            assert response.status == 200 and marker in response.read()
        finally:
            conn.close()
    for body, media, expected in (
        ("{", "application/json", (400, "invalid_json")),
        ("{}", "application/json", (400, "missing_review")),
        ('{"review":"  "}', "application/json", (400, "empty_review")),
        ("privateprobe", "text/plain", (415, "unsupported_media_type")),
        ("a" * 65537, "application/json", (413, "request_too_large")),
    ):
        assert request("/predict", body, media) == (expected[0], {"error": {"code": expected[1]}})

    samples = []
    for i in range(52):
        label = i % 2
        text = ("dull boring plot", "wonderful lively story")[label]
        start = time.perf_counter()
        status, answer = request("/predict", json.dumps({"review": text}))
        elapsed = (time.perf_counter() - start) * 1000
        assert status == 200 and answer["label"] == label
        assert answer["sentiment"] == ("negative", "positive")[label]
        positive = answer["positive_probability"]
        assert 0 <= positive <= 1
        assert math.isclose(answer["confidence"], positive if label else 1 - positive)
        if i >= 2:
            samples.append(elapsed)
    assert request("/health/live")[0] == request("/health/ready")[0] == 200
    results.update(after_kib=worker_kib(), requests=len(samples),
                   p50_ms=round(statistics.median(samples), 3),
                   p95_ms=round(sorted(samples)[math.ceil(0.95 * len(samples)) - 1], 3))
    return results


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] == "ready")))
