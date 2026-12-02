# hello: a toy task for the command harness

A task is a directory in the Harbor layout. Nacra versions each part on its own, so editing one
part marks exactly the trials whose evidence depends on it `STALE`:

| Path | What it is | Agent trials depend on it |
|---|---|---|
| `instruction.md` | what the agent is asked to do | yes |
| `task.toml` | configuration; `[metadata]` string values become task labels (`suite = "toy"`) | yes |
| `environment/` | what the trial runs in; here the toy agent program `agent.py` | yes |
| `tests/` | how the answer is checked; here `check.py` | yes |
| `solution/` | a reference solution (oracle trials); this task has none | no |

A `[metadata]` key is a label when its key is letters, digits, `.`, `_`, `/` and `-` (at most 63,
starting with a letter or digit) and its value a one-line string of at most 256 characters: quote
numbers (`level = "3"`, not `level = 3`), and quote a key that holds a dot (`"gpu.count" = "2"`:
unquoted, `gpu.count = "2"` is a TOML table, not a label). The import warns naming any other key,
which stays in `task.toml` but no label selector sees, such as a multi-line description; arrays and
tables (such as a `tags` list) are never labels. A one-line value with a control or bidirectional
character (an ESC, U+202E) is refused (`field: label`).

The example campaign runs `python3 environment/agent.py` with the `command` harness, in the staged
task directory. The program writes what it produced to `$NACRA_OUTPUT_DIR` and must end with
`$NACRA_OUTPUT_DIR/result.json`:

```json
{"status": "completed", "passed": true, "reward": 1.0, "metrics": {"model": "model-a"}}
```

`status` is `completed`, `error` or `timeout`; a missing or invalid file is an `error` outcome
(classified `infra`, retried up to `max_attempts`; then the trial is `failed` and
`nacra trials retry <trial>` runs it again). A program may also report its own `infra` or `void` reason
(a word such as `"quota"` or `"verifier-crash"`; a blank one fails the result as `infra/adapter-protocol`). The
outcome becomes a verdict proposal (`GENUINE_PASS` when passed); a confirm policy such as
`confirm_completed` ratifies it, otherwise a human runs `nacra verdict ratify <trial>`.

Import it with `nacra task import ./tasks/hello --name hello`.
