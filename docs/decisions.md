# Design decisions

Short records of choices that are not obvious from the code. New ones are added at the end.

### 1. Distribution name `streamlens-ml`

`streamlens` on PyPI is an unrelated project that also installs a module named `streamlens`, and
`streamlens` is taken on npm. We publish as `streamlens-ml` and `@streamlens/client`. The import
name stays `streamlens` as specified. Cost: the two PyPI projects cannot share an environment, and
the similar names can confuse people. Renaming the import before 1.0 remains possible.

### 2. Two required dependencies

NumPy and Pydantic. A library that only records and replays should not install a web server. SQLite
is part of Python.

### 3. The decorator returns the original function

Decorated functions stay testable and importable. The definition is kept in the application and in
an attribute that replay reads.

### 4. Results are awaited, not queued twice

One bounded queue sits in front of the processor. Sinks are awaited, so back pressure reaches the
source. A second hidden queue would hide overload and make memory use unpredictable.

### 5. Recordings contain data, never code

A pickled function would run on import and break between versions. A replay takes the function as an
argument; names and hashes record what was used originally.

### 6. Three verdicts

`regression` requires evidence: new failures, more drops, slower, or lower labelled accuracy. A
different output alone is `changed`, because it may be an improvement.

### 7. No one-way latency

Browser and server clocks differ by unknown amounts. We report round trips on one clock and server
durations on another, and never subtract across them.

### 8. Raw device data needs consent per recording

Enforced in the recorder, not in the user interface, so that every client is covered. Outputs that
are images or audio are withheld as well, since they can show the same person.

### 9. Pipelines receive converted inputs

`transformers` 5 no longer accepts NumPy arrays as images. Passing a pipeline directly, or
annotating a parameter as `PIL.Image.Image`, makes StreamLens convert. Guessing from the function
body was rejected as too surprising.

### 10. `session.step()` instead of `replay(mode="step")`

Stepping is a conversation, not a call with a result. A context manager with `seek`, `next`, and
`original` has a clear beginning and end.

### 11. Python models generate the TypeScript types

One source of truth for the protocol. The generated validator also checks messages at run time, so
a mismatch is a clear error and not `undefined` somewhere in the page.

### 12. WebSocket first, WebRTC through FastRTC

WebSocket delivers every frame, passes firewalls, and works on localhost without setup, which suits
debugging. FastRTC covers real networks. We do not maintain our own WebRTC stack.

### 13. Own charts and no web fonts

The dashboard needs line, bar, and strip charts with tens of thousands of points and must work
offline. Small SVG components cost less than a charting library.

### 14. The MCP server cannot act

It reads one store. Running models or commands from an agent would need an approval model we do not
have; the command line already does these things with the user watching.
