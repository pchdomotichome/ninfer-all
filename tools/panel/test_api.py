"""Self-checks for the guards between a client's input and the host's filesystem.

The panel listens on the LAN, so a path or a model name that arrives in a query
or a body is untrusted: it must never pick which file gets read or written.

    python3 test_api.py
"""

import contextlib
import io
import signal
import subprocess
import tempfile
import threading
import types
from pathlib import Path

import bench

from server import (API, MAX_BODY, MAX_STREAMS, BadField, Handler, Jobs, JsonlTail,
                    ProbeJob, atomic_write, int_field, report_name)


class Roots:
    """The API methods that decide what a convert source may be, without the rest."""

    convert_roots = API.convert_roots
    source_path = API.source_path
    convert_inspect = API.convert_inspect

    def __init__(self, roots):
        self.cfg = {"convert": {"roots": roots}}


def test_convert_sources_outside_the_roots_are_refused():
    """`?path=/etc/passwd` used to be enough to read any file the panel could read."""
    with tempfile.TemporaryDirectory() as tmp:
        inside = Path(tmp) / "m.gguf"
        inside.write_bytes(b"x")
        api = Roots([tmp])
        assert api.source_path(str(inside)) == inside.resolve()
        assert api.source_path("/etc/passwd") is None
        assert api.source_path(str(Path(tmp) / ".." / "etc" / "passwd")) is None
        assert api.convert_inspect({"path": ["/etc/passwd"]}) == (
            400, {"error": "path is outside the configured sources"})


def test_probe_reports_stay_inside_the_probe_directory():
    """A model name is the client's string: `../x` must not choose where the report lands."""
    assert report_name("dirk-27b") == "llmprobe-dirk-27b.json"
    for bad in ("", "..", "a/b", "../../etc/passwd"):
        name = report_name(bad)
        assert Path(name).name == name, name
        assert name.endswith(".json")


def test_only_one_probe_starts_when_requests_arrive_together():
    """Two POSTs at the same instant used to both pass the 'is it idle?' check and leave
    one llmprobe running with nothing tracking it."""
    with tempfile.TemporaryDirectory() as tmp:
        binp = Path(tmp) / "probe"
        binp.write_text("#!/bin/sh\nsleep 30\n")
        binp.chmod(0o755)
        job = ProbeJob()
        cfg = {"llmprobe": {"bin": str(binp), "dir": tmp}}
        got, gate = [], threading.Barrier(8)

        def go():
            gate.wait()
            got.append(job.start(cfg, "m")[0])

        threads = [threading.Thread(target=go) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(got) == [200] + [409] * 7, got
        job.proc.kill()
        job.proc.wait()


def test_a_non_numeric_field_answers_400():
    """Bare int() on a query used to raise out of the handler: no status, dead connection."""
    assert int_field("12", 0) == 12
    assert int_field(None, 30) == 30 and int_field("", 30) == 30
    for bad in ("abc", "1.5x", "  "):
        try:
            int_field(bad, 0)
        except BadField:
            continue
        raise AssertionError(f"int_field({bad!r}) did not raise")

    sent = []
    handler = object.__new__(Handler)
    handler._json = lambda payload, code=200: sent.append((code, payload))
    handler._route_get = lambda: int_field("abc", 30)
    handler.do_GET()
    assert sent[0][0] == 400, sent


def _body_of(headers, raw=b""):
    """Run the real do_POST catcher around a stubbed _route_post that parses the body."""
    handler = object.__new__(Handler)
    handler.headers = headers
    handler.rfile = io.BytesIO(raw)
    handler.close_connection = False
    handler.sent = []
    handler._json = lambda payload, code=200: handler.sent.append((code, payload))
    handler._route_post = lambda: handler._json({"got": handler._body()})
    handler.do_POST()
    return handler


def test_an_oversized_body_answers_413():
    """Content-Length was read unbounded: one POST could make the panel hold it all."""
    handler = _body_of({"Content-Length": str(MAX_BODY + 1)})
    assert handler.sent[0][0] == 413, handler.sent
    assert handler.close_connection is True      # the body was never read


def test_a_broken_body_answers_400():
    """`{}` for a body that did not parse turned into a misleading field error."""
    for headers, raw in (({"Content-Length": "abc"}, b""),
                         ({"Content-Length": "-3"}, b""),
                         ({"Content-Length": "5"}, b"{nope"),
                         ({"Content-Length": "5"}, b"[1,2]")):
        handler = _body_of(headers, raw)
        assert handler.sent[0][0] == 400, (headers, handler.sent)


def test_a_valid_body_still_parses():
    handler = _body_of({"Content-Length": "13"}, b'{"model":"m"}')
    assert handler.sent == [(200, {"got": {"model": "m"}})], handler.sent
    assert _body_of({}).sent == [(200, {"got": {}})]


def test_stopping_a_dead_process_does_not_raise():
    """poll() and getpgid are two steps, and the process can die in between: the
    ProcessLookupError used to escape the request and kill the connection."""
    gone = subprocess.Popen(["true"])
    gone.wait()                                  # reaped: its pid no longer exists

    class Dead:
        pid = gone.pid
        def poll(self):                          # says "running", then it is not
            return None

    runner = object.__new__(bench.Runner)
    runner.proc = Dead()
    runner.stop()


def test_the_run_is_marked_stopped_before_the_process_is_killed():
    """The watch thread reads that status to tell a Stop from a failure."""
    api = object.__new__(API)
    seen = []
    api.jobs = {"r": {"status": "running",
                      "runner": types.SimpleNamespace(
                          stop=lambda: seen.append(api.jobs["r"]["status"]))}}
    assert api.stop({"run_id": "r"}) == (200, {"run_id": "r", "status": "stopped"})
    assert seen == ["stopped"], seen


def test_a_failed_write_leaves_the_old_file_whole():
    """Half a preset or half a JSON was reachable: the panel wrote in place."""
    import server

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.json"
        atomic_write(path, '{"a": 1}')
        assert path.read_text() == '{"a": 1}'
        assert sorted(p.name for p in Path(tmp).iterdir()) == ["state.json"]

        real = server.os.replace

        def boom(*_a, **_kw):
            raise OSError("no space left on device")

        server.os.replace = boom
        try:
            try:
                atomic_write(path, '{"a": 2, "trunc')
            except OSError:
                pass
            else:
                raise AssertionError("the failed write did not raise")
        finally:
            server.os.replace = real
        assert path.read_text() == '{"a": 1}'


def test_an_unexpected_error_answers_500_and_leaves_a_trace():
    """A route that blows up used to kill the handler: the page saw the socket close
    and nothing said why. Now it gets a JSON 500 and the trace goes to the log."""
    handler = object.__new__(Handler)
    handler.sent = []
    handler._json = lambda payload, code=200: handler.sent.append((code, payload))
    handler._route_get = lambda: 1 / 0
    log = io.StringIO()
    with contextlib.redirect_stderr(log):
        handler.do_GET()
    assert handler.sent[0][0] == 500, handler.sent
    assert handler.sent[0][1]["error"].startswith("ZeroDivisionError"), handler.sent
    assert "ZeroDivisionError" in log.getvalue()


def test_jobs_are_pruned_but_a_running_one_stays():
    """Nothing removed them: the dict and every snapshot() grew with each run."""
    jobs = Jobs()
    for i in range(Jobs.MAX + 10):
        jobs.add(f"old-{i}", {"status": "done"})
    assert len(jobs.snapshot()) == Jobs.MAX
    assert jobs.get(f"old-{Jobs.MAX + 9}") is not None      # the newest survive
    assert jobs.get("old-0") is None

    jobs.add("live", {"status": "running"})
    for i in range(Jobs.MAX + 10):
        jobs.add(f"new-{i}", {"status": "failed"})
    assert jobs.get("live") is not None, "a running job was pruned"


def test_the_event_streams_are_capped():
    """Each stream holds a thread and a queue; nothing limited how many a tab could open."""
    api = object.__new__(API)
    api.hub = []
    api.hub_lock = threading.Lock()
    assert all(api.subscribe(lambda e: None) for _ in range(MAX_STREAMS))
    assert api.subscribe(lambda e: None) is False
    api.unsubscribe(api.hub[0])
    assert api.subscribe(lambda e: None) is True


def test_the_help_comes_from_the_binary_once():
    """Each recipe-form load spawned the binary: ~0.1 s per call, 30 s if it hangs."""
    import server

    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "ninfer-serve"
        binary.write_text("#!/bin/sh\n"
                          "echo '  --spec                          Enable speculative decoding.'\n")
        binary.chmod(0o755)
        api = object.__new__(API)
        api.cfg = {"ninfer": {"binary": str(binary)}}
        api._help_key, api._help_flags = None, []

        real = server.subprocess.run
        calls = []

        def counted(*a, **kw):
            calls.append(a[0])
            return real(*a, **kw)

        server.subprocess.run = counted
        try:
            first = api.help_flags()
            assert api.help_flags() == first
            assert len(calls) == 1, calls
            binary.write_text("#!/bin/sh\n"
                              "echo '  --spec                          Enable speculative decoding.'\n"
                              "echo '  --graft                         Load a graft.'\n")
            assert api.help_flags() != first
            assert len(calls) == 2, calls
        finally:
            server.subprocess.run = real


def test_the_aiperf_check_is_cached():
    """/api/config ran `aiperf --version` every time: 0.27 s per page load."""
    api = object.__new__(API)
    api.cfg = {}
    api._ready, api._ready_ts = (False, ""), 0.0
    calls = []
    real = bench.aiperf_ready
    bench.aiperf_ready = lambda cfg: (calls.append(cfg), (True, "aiperf 9.9"))[1]
    try:
        first, second = api.config(), api.config()
    finally:
        bench.aiperf_ready = real
    assert first["aiperf"]["ready"] is True and second["aiperf"]["why"] == "aiperf 9.9"
    assert len(calls) == 1, calls


def test_the_log_tail_reads_only_what_was_appended():
    """Re-reading the file each poll returned it whole; the tail must not duplicate."""
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.requests.jsonl"
        tail = JsonlTail()
        log.write_text('{"event":"request_done","i":1}\n{"event":"other"}\n')
        assert [e["i"] for e in tail.events(log)] == [1]

        with log.open("a") as fh:
            fh.write('{"event":"throughput","i":2}\n{"event":"request_done","i":3')
        assert [e["i"] for e in tail.events(log)] == [1, 2], "half a line counted"

        with log.open("a") as fh:
            fh.write('}\n')
        assert [e["i"] for e in tail.events(log)] == [1, 2, 3]

        log.write_text('{"event":"throughput","i":9}\n')      # truncated in place
        assert [e["i"] for e in tail.events(log)] == [9], "shrank and did not restart"


def test_shutdown_kills_the_children_it_started():
    """KillMode=mixed signals only the panel: a probe or a conversion would outlive it."""
    probe = subprocess.Popen(["sleep", "30"], start_new_session=True)
    convert = subprocess.Popen(["sleep", "30"], start_new_session=True)
    api = object.__new__(API)
    api.jobs = Jobs()
    api.jobs.add("c", {"status": "running", "proc": convert})
    api.probe = types.SimpleNamespace(proc=probe)
    api.shutdown()
    assert probe.wait(timeout=5) == -signal.SIGKILL
    assert convert.wait(timeout=5) == -signal.SIGKILL


def test_shutdown_leaves_a_finished_job_alone():
    proc = subprocess.Popen(["true"])
    proc.wait()
    api = object.__new__(API)
    api.jobs = Jobs()
    api.jobs.add("d", {"status": "done", "proc": proc})
    api.probe = types.SimpleNamespace(proc=None)
    api.shutdown()


def test_the_model_name_is_quoted_in_the_control_url():
    """A model id with a slash or a space used to become a different route."""
    import server

    api = object.__new__(API)
    api.cfg = {"ninfer": {"url": "http://127.0.0.1:9081"}}
    seen = []

    class Answer:
        def __enter__(self):
            return io.BytesIO(b'{"ok": true}')

        def __exit__(self, *_a):
            return False

    real = server.urllib.request.urlopen
    server.urllib.request.urlopen = lambda req, timeout=None: (seen.append(req.full_url)
                                                               or Answer())
    try:
        api.control({"action": "suspend", "model": "org/model x"})
    finally:
        server.urllib.request.urlopen = real
    assert seen == ["http://127.0.0.1:9081/v1/models/org%2Fmodel%20x/suspend"], seen


def test_a_dataset_that_is_not_the_profile_s_is_refused():
    """The form offers only the profile's datasets; a hand-made body could ask for any."""
    api = object.__new__(API)
    api.cfg = {"benchmarks": [{"id": "spec", "label": "Spec",
                               "datasets": ["spec_al_gsm8k", "spec_al_math500"]}]}
    api.config = lambda: {"aiperf": {"ready": True, "why": ""}}

    code, payload = api.start({"profile": "nope", "dataset": "spec_al_gsm8k"})
    assert code == 400 and "unknown profile" in payload["error"], payload

    code, payload = api.start({"profile": "spec", "dataset": "sharegpt"})
    assert code == 400 and "sharegpt" in payload["error"], payload
    assert "spec_al_gsm8k" in payload["error"], payload      # says what it does take


def test_the_run_sizes_are_bounded():
    """The form has min/max; a hand-made body could ask for concurrency 5000."""
    api = object.__new__(API)
    api.cfg = {"benchmarks": [{"id": "spec", "label": "Spec",
                               "datasets": ["spec_al_gsm8k"]}]}
    api.config = lambda: {"aiperf": {"ready": True, "why": ""}}
    for name, bad in (("concurrency", "5000"), ("concurrency", "0"),
                      ("requests", "0"), ("output_tokens", "9999999")):
        code, payload = api.start({"profile": "spec", "dataset": "spec_al_gsm8k",
                                   name: bad})
        assert code == 400 and name in payload["error"], (name, payload)


def test_a_recipe_the_convert_venv_does_not_have_is_refused():
    """The dropdown lists the venv's recipes; a hand-made body could name any string."""
    api = object.__new__(API)
    api.cfg = {"convert": {"venv": "", "out_dir": "/tmp"}}
    api.convert_recipes = lambda: {"ok": True,
                                   "recipes": {"qwen3_5_9b": "official_recipes"}}
    code, payload = api.convert_run({"model": "m", "recipe": "nope"})
    assert code == 400 and "nope" in payload["error"], payload


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("  ok ", name)
    print("api: todo ok")
