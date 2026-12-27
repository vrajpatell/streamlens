# Security policy

## Report a vulnerability

Please use [private vulnerability reporting](https://github.com/vrajpatell/streamlens/security/advisories/new)
on GitHub. Do not open a public issue. Include the version, what an attacker can do, and steps to
reproduce. Remove personal data from recordings before attaching them.

This is a young project without a dedicated security team. We aim to answer within a week and to agree on a
disclosure date with you. Only the latest release receives fixes.

## What StreamLens protects

Recorded sessions, live camera and microphone data, the code and files of the user, and
credentials on the machine.

## Threat model

| Threat | Protection | What remains |
|---|---|---|
| Another website contacts the local server through the browser | `Host` and `Origin` checks on state-changing requests and WebSockets; CORS only for origins you list | Local programs running as the same or another user can connect to localhost. Set `auth_token` on shared machines |
| Someone on the network connects | Binds to localhost. Other interfaces need `allow_public` and get a random token | The token grants full access to the application. Without TLS it can be read in transit |
| Oversized or malformed input exhausts memory | Limits on message size, uploads, image pixels, sessions, queues, and outboxes | A permitted user can keep all session slots and the CPU busy. There is no per-user rate limit |
| A malicious `.slens` file | Paths, entry count, sizes, compression ratio, and checksums are checked; JSON and media only, no pickle | Image and audio decoders (Pillow, PyAV) process its media. Keep them updated |
| A malicious model or dataset | Safetensors only and no repository code by default; code needs opt-in and a full commit hash | A model can still give harmful or wrong outputs |
| Stored script content (XSS) | React escapes text; a strict Content Security Policy; recorded data is never served as HTML or SVG | |
| Recording people without their knowledge | Raw device data is stored only with consent given for that recording | Predictions and transcripts are stored and can be personal too |
| Credentials in logs and recordings | Known patterns and secret-like names are redacted; tracebacks hold no local variables | Unknown formats pass. Outputs of your model are stored as they are |
| An AI agent is misled by recorded text | The MCP server only reads, returns no raw media, and labels results as data | Shortened outputs, notes, and errors reach the agent's model |
| Malicious plugin | Installed plugins stay inactive until the application enables them | An enabled plugin is ordinary Python code with all your rights |

Commands such as `streamlens run app.py` execute the file you name. That is their purpose; only
run files you trust.

## Local and public use

| | Local default | With `--allow-public` |
|---|---|---|
| Interface | `127.0.0.1` | The one you choose |
| Login | none | Token, generated if not set |
| `Host` check | loopback names only | only if a proxy or your configuration does it |
| `Origin` check | same origin | same origin |
| Recording over the network | yes | yes, unless `read_only` |

See the [deployment guide](docs/guides/deployment.md) for TLS and public demos.

## Known limitations

- Recordings are not encrypted at rest. Use disk encryption and file permissions.
- Deleting a session removes its files but does not overwrite the disk.
- Checksums detect damage, not deliberate forgery: a bundle is not signed.
