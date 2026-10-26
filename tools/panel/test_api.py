"""Self-checks for the guards between a client's input and the host's filesystem.

The panel listens on the LAN, so a path or a model name that arrives in a query
or a body is untrusted: it must never pick which file gets read or written.

    python3 test_api.py
"""

import tempfile
from pathlib import Path

from server import API, report_name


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


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("  ok ", name)
    print("api: todo ok")
