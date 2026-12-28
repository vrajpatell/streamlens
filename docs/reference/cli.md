# Command line

`streamlens COMMAND --help` lists every option.

| Command | Purpose |
|---|---|
| `demo` | Offline demo with sample data |
| `init [DIRECTORY] --template NAME` | New project: `webcam`, `audio`, `text`, `benchmark`, or `custom` |
| `run APP.PY` | Serve the streams defined in a file |
| `serve` | Dashboard for recorded sessions |
| `sessions list`, `inspect`, `verify`, `delete`, `prune` | Manage recordings |
| `replay SESSION --app APP.PY [--stream NAME]` | Replay and compare with the original |
| `compare A B` | Compare two recordings, or with `--app` two streams on one source |
| `investigate A B [--app APP.PY]` | Look for the reason of a difference; with `--app`, test it |
| `benchmark APP.PY` | Measure a stream |
| `export SESSION`, `import FILE` | Portable `.slens` bundles |
| `mcp` | Read-only MCP server |
| `doctor` | Check the installation |
| `version` | Print the version |

Sessions are named by id, the start of an id, or name; for a name the newest session wins.

`run`, `replay`, `compare --app`, `investigate --app`, and `benchmark` execute the Python file you give them.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | The command failed |
| 2 | Wrong usage or configuration |
| 3 | The command worked and found a regression, nothing that could be compared, a difference with `--fail-on-change`, or damaged data |
| 130 | Interrupted |

## Machine-readable output

`--json` prints one JSON document on standard output. Messages and errors go to standard error.

```bash
streamlens replay baseline --app model.py --json | jq '.first_divergence.seq'
```

## Regression check in CI

```yaml
- run: streamlens import tests/data/baseline.slens
- run: streamlens replay baseline --app model.py --stream detect --latency 1.0 -o report.md
- if: failure()
  uses: actions/upload-artifact@v4
  with: { name: regression-report, path: report.md }
```

Shared CI machines vary in speed. `--latency 1.0` only fails when the median doubles.
