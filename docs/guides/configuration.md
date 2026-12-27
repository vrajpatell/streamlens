# Configuration

Settings come from, in increasing priority: defaults, `streamlens.toml` in the working directory
(or `--config FILE`), `STREAMLENS_*` environment variables, then arguments and command-line
options. A misspelled setting is an error that lists the valid names.

```toml
[runtime]
queue_size = 4
timeout = 5.0

[server]
port = 8000
max_sessions = 4
allowed_origins = ["https://app.example.com"]
```

```bash
STREAMLENS_PORT=8000 STREAMLENS_QUEUE_SIZE=4 streamlens run app.py
```

## Runtime

Apply to every stream; `@app.stream(..., name=value)` overrides them for one.

<!-- table: RuntimeConfig -->

## Server

<!-- table: ServerConfig -->

## Session store

`STREAMLENS_HOME` or `--store` sets the directory for recordings (default `~/.streamlens`).
