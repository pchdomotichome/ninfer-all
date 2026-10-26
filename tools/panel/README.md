# Panel ninfer

One page for the engine on this host: live state, benchmarks (AIPerf), probes,
conversions, the router preset and the alerts derived from the learned baseline.
`server.py` is a `ThreadingHTTPServer` from the standard library, with no
dependencies; the frontend is ES modules served as-is, no bundler.

    python3 server.py                  # http://0.0.0.0:9080, reads config.toml
    systemctl restart ninfer-panel    # the service that runs it on this host

Settings live in `config.toml` next to the code: `[panel]` host/port,
`[ninfer]` engine URL and request log, `[aiperf]` venv/runs/registry and
`max_run_seconds`, `[convert]` venv and allowed roots, `[router]` preset file.

## Tests

Every test is a script; no framework. Run them all from this directory:

    for t in test_*.py; do python3 "$t" || echo "FAIL $t"; done

`test_help_flags.py` parses the real `ninfer-serve --help` and skips when the
binary is absent; `test_bench.py` skips its AIPerf check when the venv is not
there. Both read the machine's own configuration, so a stale binary shows up as
a failure rather than as a passing test.

## Security

The panel has **no authentication**. It binds `0.0.0.0` by default and must only
listen on a trusted lab network. What it does defend on its own, because the port
is reachable from the LAN:

- every path and model name that arrives in a request is refused unless it stays
  inside the configured roots, and report names are stripped of anything
  path-like;
- request bodies are capped at 1 MiB, malformed ones answer 400, oversized ones
  413;
- the numbers a client sends are bounded (concurrency 1-32, requests 1-100000,
  output tokens 1-131072) and a dataset or recipe that does not belong to the
  chosen profile is refused before anything starts;
- at most 20 event streams and 50 finished jobs are kept, and a bench run that
  passes `[aiperf] max_run_seconds` is killed.

`test_api.py`, `test_convert.py` and `test_static.py` are the checks for those
boundaries: run them before trusting a change to `server.py`.
