"""Fase 0 of the 2026-11-10 audit: the contract bugs, each with its own repro.

B1 (the duplicated --graft) is covered by test_help_flags.py's duplicate check;
these are the five server.py fixes. Every test builds an API with __new__ so no
thread, subprocess or state file of the real panel is touched, except the ones
the bug itself is about.

    python3 test_f0.py
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import server  # noqa: E402


def check(fails: list[str]):
    def check_(cond: bool, msg: str):
        if not cond:
            fails.append(msg)
    return check_


def bare_api() -> server.API:
    api = server.API.__new__(server.API)
    api.jobs = server.Jobs()
    return api


def a_sleeping_proc() -> subprocess.Popen:
    return subprocess.Popen(["sleep", "30"], start_new_session=True)


def test_stop_takes_a_proc_job_down(fails) -> None:
    """B2: convert/download jobs carry `proc`, not `runner`."""
    check_ = check(fails)
    api = bare_api()
    proc = a_sleeping_proc()
    api.jobs.add("convert-x", {"run_id": "convert-x", "proc": proc,
                               "status": "running"})
    try:
        code, out = api.stop({"run_id": "convert-x"})
        check_(code == 200, f"B2: stop() over a convert job returned {code}")
        check_(out.get("status") == "stopped",
               f"B2: stop() over a convert job returned {out}")
        proc.wait(timeout=5)
        check_(proc.returncode is not None,
               "B2: the convert process survived stop()")
    finally:
        if proc.poll() is None:
            proc.kill()


def test_drop_inbox_refuses_none(fails) -> None:
    """B3: a base-only conversion with delete_source passes model=None."""
    check_ = check(fails)
    api = server.API.__new__(server.API)
    with tempfile.TemporaryDirectory() as tmp:
        api.cfg = {"convert": {"out_dir": str(Path(tmp) / "artifacts")}}
        try:
            check_(api._drop_inbox(None) is False,
                   "B3: _drop_inbox(None) must refuse, not raise TypeError")
        except TypeError as e:
            fails.append(f"B3: _drop_inbox(None) raised TypeError: {e}")


def _registry(rows: list[dict]) -> str:
    return json.dumps({"a": 1}) and "\n".join(json.dumps(r) for r in rows)


def test_runs_sort_keeps_nulls_last(fails) -> None:
    """B4: dir=1 (default) put the 12 null rows first."""
    check_ = check(fails)
    api = server.API.__new__(server.API)
    with tempfile.TemporaryDirectory() as tmp:
        registry = Path(tmp) / "registry.jsonl"
        rows = [{"run_id": f"r{i}", "ts": i, "spec_decode_acceptance_length": None}
                for i in range(12)]
        rows += [{"run_id": "a", "ts": 20, "spec_decode_acceptance_length": 1.0},
                 {"run_id": "b", "ts": 21, "spec_decode_acceptance_length": 3.0},
                 {"run_id": "c", "ts": 22, "spec_decode_acceptance_length": 2.0}]
        registry.write_text(_registry(rows) + "\n")
        api.cfg = {"aiperf": {"registry": str(registry)}}
        for direction, want in (("1", ["b", "c", "a"]), ("0", ["a", "c", "b"])):
            out = api.runs({"sort": ["spec_decode_acceptance_length"],
                            "dir": [direction], "size": ["50"]})
            got = [r["run_id"] for r in out["runs"]]
            check_(got[:3] == want,
                   f"B4: dir={direction} sorted {got[:3]}, wanted {want}")
            check_(all(r.get("spec_decode_acceptance_length") is None
                       for r in out["runs"][3:]),
                   f"B4: dir={direction} the nulls are not all at the end")


def test_download_progress_only_counts_the_files_asked(fails) -> None:
    """B5: a second quant of the same repo jumped to 100% on the old files."""
    check_ = check(fails)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "inbox" / "acme--tiny"
        dest.mkdir(parents=True)
        old = dest / "Q2_K" / "old.gguf"
        old.parent.mkdir()
        old.write_bytes(b"x" * 8_000_000)        # 8 MiB already there
        asked = dest / "Q4_K_M" / "new.gguf"
        asked.parent.mkdir()
        asked.write_bytes(b"y" * 2_000_000)      # 2 MiB of the wanted file
        total = 10_000_000                        # 10 MiB wanted
        done, pct = server.API._download_done(dest, ["Q4_K_M/new.gguf"], total)
        check_(done == 2_000_000,
               f"B5: progress counted {done} bytes, wanted only 2_000_000")
        check_(pct == 20, f"B5: pct {pct}, wanted 20")


def test_convert_files_lists_every_source(fails) -> None:
    """B6: sources[-200:] silently hid 29 of the 229 real GGUFs."""
    check_ = check(fails)
    api = server.API.__new__(server.API)
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(205):
            (Path(tmp) / f"m{i}.gguf").write_bytes(b"\0")
        api.convert_roots = lambda: [tmp]     # test scope only
        out = api.convert_files()
        check_(len(out["sources"]) == 205,
               f"B6: convert_files returned {len(out['sources'])} sources, "
               "wanted all 205")


def main() -> int:
    fails: list[str] = []
    test_stop_takes_a_proc_job_down(fails)
    test_drop_inbox_refuses_none(fails)
    test_runs_sort_keeps_nulls_last(fails)
    test_download_progress_only_counts_the_files_asked(fails)
    test_convert_files_lists_every_source(fails)
    for f in fails:
        print("FAIL:", f)
    print("OK" if not fails else f"{len(fails)} FALLAS")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
