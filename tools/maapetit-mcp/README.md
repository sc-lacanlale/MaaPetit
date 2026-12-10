# MaaPetit MCP server

An [MCP](https://modelcontextprotocol.io) server that lets an AI assistant watch and drive
Petit Planet (HoYoverse, English global client) through MaaPetit on your Windows PC, and debug
MaaPetit's automation (Auto Quest, navigation, any task) in a loop: look at the screen, read the
quest tracker and the quest ring, press keys, run a MaaPetit task, read MaaPetit's logs and debug
frames, and record what happened.

- Python, official `mcp` SDK, streamable HTTP on `127.0.0.1` (or stdio).
- Uses MaaFramework's Win32 controller with the exact settings of MaaPetit's `interface.json`
  (FramePool capture with DXGI/ScreenDC/PrintWindow fallbacks, Seize mouse and keyboard, 720p frames).
- Remote access through a Cloudflare quick tunnel, protected by a bearer token.

This is separate from `ai/mcp_server.py`, the offline setup helper that only reads and edits
MaaPetit's configuration and never touches the game. The examples below register this server as
`maapetit-live` so both can be connected at once.

## Safety model

- **The game is only touched through screen capture and normal mouse/keyboard input**, the same way
  MaaPetit itself works. No memory reading, no packet capture, no injection. The server never opens
  the game process; it only finds the game window by class and title like MaaFramework does.
- **Game files are read-only.** `game_log_tail` / `game_files_info` only open log files for reading
  (Unity `Player.log` under `%USERPROFILE%\AppData\LocalLow\<publisher>\<product>` and `*.log` in the
  install folder). Other HoYoverse games' folders are listed by name, never read.
- **The HTTP server only binds to loopback** (`127.0.0.1` / `::1`); it refuses other addresses. The
  tunnel is what makes it reachable from outside.
- **Every request needs `Authorization: Bearer <token>`.** The token is a random 43-character string
  created on first run in `debug\mcp\token.txt` (or taken from `MAAPETIT_MCP_TOKEN`). Delete the file
  to rotate it. Only `GET /healthz` works without a token.
- **Host allow-list:** `localhost`, `127.0.0.1`, `::1`, `*.trycloudflare.com`, plus any `--public-host`.
  Anything else gets `421`, which blocks DNS-rebinding attacks from web pages.
- **Inputs only go to the game when it is the foreground window.** Input tools bring the game to the
  front first and refuse (sending nothing) if Windows does not allow it, so keys never land in your
  browser or chat window.

## Quick start (on the gaming PC)

Requirements: Windows 10/11 x64, Windows PowerShell 5.1 or PowerShell 7, internet access on the first
run, and MaaPetit with this folder at `<MaaPetit>\tools\maapetit-mcp` and
`<MaaPetit>\scripts\start-mcp.ps1`. No separate Python install is needed: the script falls back to
MaaPetit's own `python\python.exe` (see [Which Python is used](#which-python-is-used)).

1. Start Petit Planet (and MaaPetit, if you want to watch its tasks).
2. Open PowerShell in the MaaPetit folder and run:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\start-mcp.ps1
   ```

   Accept the administrator prompt. The game runs elevated, and Windows drops input sent from a
   non-elevated process to an elevated window, so the server must be elevated too.

   The first run installs the server's packages (a minute or two; later starts reuse them).
   If `cloudflared` is not installed, the script downloads the official Windows build to
   `tools\maapetit-mcp\bin\cloudflared.exe`.
3. The script prints something like:

   ```
   MaaPetit MCP is running.
     Local URL : http://127.0.0.1:8765/mcp
     Public URL: https://quiet-river-sample.trycloudflare.com/mcp
                 (a new URL every time the tunnel starts)
     URL file  : D:\Apps\MaaPetit-test\debug\mcp\tunnel-url.txt
     Token file: D:\Apps\MaaPetit-test\debug\mcp\token.txt
     Header    : Authorization: Bearer <token>
   ```

4. Give the assistant the public URL and the token (see below). Keep the window open; Ctrl+C stops
   the server and the tunnel. While the tunnel runs, `debug\mcp\tunnel-url.txt` holds the public MCP
   URL (it is deleted when the script stops). The script reads or creates `debug\mcp\token.txt` itself,
   so it does not depend on the elevated window's working folder.

Script options: `-Port 8765`, `-NoTunnel` (local only), `-Record` (start the recorder at launch),
`-GameDir "D:\Games\Petit Planet"` (repeatable; extra folder to scan for game logs), `-ShowToken`
(print the token), `-Reinstall` (reinstall the server's packages), `-Python C:\path\python.exe`
(use this interpreter instead of searching), `-NoElevate` (the window is already elevated),
`-Root <MaaPetit folder>`, `-ServerArgs @("--sse")` (extra server flags).

### Which Python is used

The server needs Python 3.12, the version MaaPetit ships. Without `-Python`, the script tries, in order:
`py -3.12`, `%LOCALAPPDATA%\Programs\Python\Python312\python.exe`,
`%ProgramFiles%\Python312\python.exe`, `python3.12`/`python` on `PATH`, then MaaPetit's
`python\python.exe`.

- **A full Python 3.12 (has `venv`):** the script creates `tools\maapetit-mcp\.venv` and installs
  `requirements.txt` there.
- **MaaPetit's embedded Python** (or any 3.12 without `venv`): the embeddable CPython build has no
  `venv` or pip, and its `python312._pth` file makes it ignore `PYTHONPATH`. MaaPetit's own
  `python` folder is never written to. Instead:
  - `get-pip.py` installs pip into `tools\maapetit-mcp\.pip`;
  - `pip install --target` puts the MCP SDK and uvicorn (`requirements-server.txt`) into
    `tools\maapetit-mcp\.deps`;
  - `embedded.py` adds both folders to `sys.path` and starts the server;
  - bytecode caches go to `tools\maapetit-mcp\.pycache` (`-X pycache_prefix`).

  The server uses MaaPetit's installed `maa` binding, numpy, OpenCV and scipy, with MaaFramework's
  DLLs from `<MaaPetit>\maafw` (the server sets `MAAFW_BINARY_PATH` the way `agent\main.py` does). If
  those packages are not importable, the pinned versions from `requirements.txt` (`maafw==5.14.2`
  and so on) are installed into `.deps` as well.
- **None of these:** if `uv` is installed, it creates the venv and downloads Python 3.12.

`-Reinstall` reinstalls the packages; deleting `.venv`, `.deps`, `.pip` and `.pycache` removes
everything the script installed.

## Connecting a client

The endpoint is `https://<name>.trycloudflare.com/mcp` with header `Authorization: Bearer <token>`.

Claude Code:

```bash
claude mcp add --transport http maapetit-live https://<name>.trycloudflare.com/mcp --header "Authorization: Bearer <token>"
```

Cursor (`.cursor/mcp.json` or `~/.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "maapetit-live": {
      "url": "https://<name>.trycloudflare.com/mcp",
      "headers": { "Authorization": "Bearer <token>" }
    }
  }
}
```

Clients that cannot send headers: start the server with `-ServerArgs @("--allow-query-token")` and
use `https://<name>.trycloudflare.com/mcp?token=<token>`. The token then appears in URLs (and possibly
logs), so rotate it afterwards by deleting `debug\mcp\token.txt`.

Local stdio client on the same PC (Claude Desktop `claude_desktop_config.json`); the client must run
elevated for input to reach the game:

```json
{
  "mcpServers": {
    "maapetit-live": {
      "command": "D:\\Apps\\MaaPetit-test\\tools\\maapetit-mcp\\.venv\\Scripts\\python.exe",
      "args": ["-m", "maapetit_mcp", "--transport", "stdio", "--root", "D:\\Apps\\MaaPetit-test"],
      "env": { "PYTHONPATH": "D:\\Apps\\MaaPetit-test\\tools\\maapetit-mcp" }
    }
  }
}
```

With MaaPetit's embedded Python (after `start-mcp.ps1` has installed `.deps` once), use
`"command": "D:\\Apps\\MaaPetit-test\\python\\python.exe"` and
`"args": ["D:\\Apps\\MaaPetit-test\\tools\\maapetit-mcp\\embedded.py", "serve", "--transport", "stdio", "--root", "D:\\Apps\\MaaPetit-test"]`
with no `env`.

**Why responses are JSON:** Cloudflare quick tunnels buffer Server-Sent Events, so the server answers
every request with plain JSON and returns `405` for the optional `GET /mcp` event stream (both allowed
by the streamable HTTP spec). Pass `--sse` for direct or named-tunnel use if you want streaming.

## Running it by hand

```powershell
cd D:\Apps\MaaPetit-test\tools\maapetit-mcp
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m maapetit_mcp --root D:\Apps\MaaPetit-test
cloudflared tunnel --url http://127.0.0.1:8765
```

With MaaPetit's embedded Python instead of a venv (download
[get-pip.py](https://bootstrap.pypa.io/get-pip.py) into this folder first):

```powershell
cd D:\Apps\MaaPetit-test\tools\maapetit-mcp
$py = "D:\Apps\MaaPetit-test\python\python.exe"
& $py -X pycache_prefix=.pycache get-pip.py --target .pip --no-setuptools --no-wheel
& $py embedded.py pip install --only-binary=:all: --target .deps -r requirements-server.txt
& $py embedded.py check
& $py embedded.py serve --root D:\Apps\MaaPetit-test
```

`embedded.py check` prints what it imported and from where. It exits with `3` when `maa`, numpy,
OpenCV, scipy or StrEnum are missing; install them with `-r requirements.txt` instead. It exits
with `4` when only the MCP SDK or uvicorn is missing.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--root` | two folders up | MaaPetit folder (`interface.json`, `resource`, `debug`, `config`) |
| `--transport` | `http` | `http` (streamable HTTP at `/mcp`) or `stdio` |
| `--host` / `--port` | `127.0.0.1` / `8765` | loopback address and port |
| `--backend` | `win32` | `win32` (the game) or `replay` (saved screenshots) |
| `--replay` | | image or folder of frames for `--backend replay` |
| `--data` | `<root>\data\CozyGameData` | datamine folder |
| `--game-dir` | from MXU settings | game install folder to scan for `*.log` (repeatable) |
| `--controller` | `petit_windows` | controller name in `interface.json` |
| `--record`, `--record-hz`, `--jpeg-every` | off, `1`, `5` | start the recorder at launch; snapshot rate; seconds between saved JPEGs (0 = none) |
| `--public-host` | | extra Host to accept, e.g. a named tunnel (`mcp.example.com` or `*.example.com`) |
| `--allow-query-token` | off | also accept `?token=` |
| `--sse` | off | stream responses as SSE |
| `--language` | `en_us` | label language for `list_tasks` and the agent |
| `--print-token` | | print the token (creating it if needed) and exit |

Logs: the script writes `debug\mcp\server-<time>.err.log` (server) and
`debug\mcp\cloudflared-<time>.log` (tunnel). Tasks started by the server write their agent output to
`debug\mcp\agent-<time>.log` and MaaFramework logs to `debug\mcp\maafw\`.

## Tools

All coordinates are in the 1280x720 game frame. `roi` is `[x, y, w, h]`.

### Connection

| Tool | What it does |
| --- | --- |
| `game_status()` | Server version, root, controller settings and connection state, window focus, recorder state, task state, datamine status. |
| `connect_game()` | Find the game window again and reopen the controller (after the game restarted). |
| `focus_game()` | Bring the game window to the foreground. |

### Vision

| Tool | What it does |
| --- | --- |
| `screenshot(roi?, scale=1, format="png", quality=85)` | Capture the game; returns the image plus `{frame, roi, scale, bytes, captured_at}`. `format` is `png` or `jpeg`; `scale` 0.05-2. |
| `ocr(roi?, min_score=0)` | MaaPetit's OCR model on the ROI (default full frame). Returns hits with text, score and frame-coordinate boxes, the joined text, and timing. |
| `detect_quest_marker(min_score=0.6, include_mask=true, include_overlay=false)` | Auto Quest's yellow quest-ring detector. Returns the chosen marker (x, y, radius, score, arrow angle, per-part scores), every candidate, the ring mask PNG, and optionally an overlay JPEG (green = chosen). |
| `read_quest_tracker()` | OCR of the top-left quest tracker: title and step lines (network ping removed), the objective, the matched neighbor (name, id, ranked candidates, name source) and, with the datamine, the quest match. |
| `classify_screen()` | `world`, `map`, `dialogue`, `menu`, `loading` or `unknown`, with the evidence (OCR words, HUD words, dialogue detector hit, brightness). |
| `get_position()` | Player `x`, `y`, `heading_deg`, `source` and `confidence`; see [Position](#position). |

#### Position

`get_position()` uses MaaPetit's own pose code (ported from upstream PR #54) on screen captures
only. It never writes MaaPetit's cache. Sources, best first:

1. `source: "task"`: an Auto Woodcutting or Island Map task is running and publishes its fused
   pose (M-map fixes plus motion) to `cache/runtime/minimap_state.json`. Used while that file is
   less than 3 s old. Works in the world view.
2. `source: "m_map"`: the M map is open. The orange player arrow gives the heading, and the island
   panorama that **Island Map Init** cached under `cache/islands/<island_id>/` places the arrow on
   the island. The result names the cached panorama it used (`panorama.island_id`, `built_at`).
   Zoom the M map out fully; the panorama is built at minimum zoom.

`x`/`y` are pixels of that cached north-up panorama (`frame: "island_panorama_px"`, +x east,
+y south) and `map` is the island id. `heading_deg` is clockwise from north (0 north, 90 east).

The world view without a running task has no whole-island map on screen, so a single frame gives
no position: the result is `available: false` with a `reason`. With the M map open but no cached
panorama, the result is `available: false` with the arrow's `heading_deg` and `screen_xy` and a
reason telling you to run Island Map Init first. The game's top-left HUD minimap is not used:
MaaPetit has no whole-island reference for it, and the ported pose code works on the M map only.
The floating minimap window in the MaaPetit app draws the cached panorama, not the HUD minimap.

### Input

Every input tool first makes sure the game is the foreground window, and every input is logged
(it appears in `get_state().inputs`).

| Tool | What it does |
| --- | --- |
| `press_key(key, action="tap", hold_ms=0)` | `key` is a key name (`F`, `M`, `Esc`, `Space`, `Tab`, `W`, `F2`, `Numpad1`...) or a MaaPetit game action (`interact`, `map`, `forward`, `left`, `backward`, `right`, `jump`, `phone`, `backpack`, `skip`...) resolved through your saved MaaPetit key settings. `action`: `tap`, `down`, `up` or `hold` (up to 10000 ms). |
| `click(x, y)` | Left click. |
| `swipe(x1, y1, x2, y2, duration_ms=300)` | Press, drag, release. |
| `mouse_move(dx?, dy?, x?, y?)` | Relative raw mouse motion (turns the camera in the world view) or an absolute move to hover UI. |
| `scroll(dy, dx=0)` | Mouse wheel; 120 is one notch. |
| `turn_camera(yaw_deg=0, pitch_deg=0)` | Turn the camera the way Auto Quest does (about 8 mouse pixels per degree). Positive yaw turns right; positive pitch looks down. |
| `turn_camera_px(dx=0, dy=0)` | Same with raw mouse pixels (Auto Quest's `camera_dx` units; 360 px is one search step). |
| `look_around(steps=8, step_deg=45, settle_ms=350, scale=0.4)` | Turn in steps and return a small screenshot plus the ring detection after each step. |

### MaaPetit tasks

| Tool | What it does |
| --- | --- |
| `list_tasks(group?, include_options=false)` | Tasks from `interface.json`: name, English label, pipeline entry, groups, options (with cases and defaults if requested). |
| `run_task(name, options?, global_options?, pipeline_override?, wait_s=0)` | Run a task by name (`follow_quest`, `auto_navigate`...), label, or pipeline entry through the resource bundle and MaaPetit's Python agent, like the MaaPetit app does. Options you do not pass use your saved MaaPetit settings, then defaults. `options` values: a case name, `true`/`false` for switches, a list for checkboxes, or `{input: value}` for inputs. `wait_s` blocks up to that long. Only one task at a time; do not run tasks from the MaaPetit app at the same time. |
| `stop_task()` | Stop the task this server started. |
| `task_status()` | This server's task (entry, id, state, elapsed, recent history) and what the MaaPetit app itself is running, from its logs (task, node, status, last error, last agent message). |

### Live state and recording

| Tool | What it does |
| --- | --- |
| `get_state(fresh=true)` | One snapshot (fields below). `fresh=false` returns the recorder's latest instead of capturing. |
| `get_recent_states(n=10)` | The last `n` snapshots in memory (from the recorder or `get_state`). |
| `start_recording(hz?, jpeg_every_s?, label?)` | Background recorder: one snapshot per `1/hz` seconds into `debug\mcp\sessions\<YYYYMMDD-HHMMSS[-label]>\state.jsonl`, a 640 px JPEG every `jpeg_every_s` into `frames\`, and `meta.json`. Defaults 1 Hz and 5 s. |
| `stop_recording()` | Stop it; returns the counts. |
| `list_sessions(limit=20)` | Recorded sessions, newest first. |
| `read_session(session, offset=0, limit=100, fields?)` | Rows from a session's `state.jsonl`; `fields` keeps only those keys (plus `seq`, `ts`). |
| `get_session_frame(session, frame, scale=1)` | A saved JPEG by file name (`000012.jpg`) or sequence number (nearest saved frame at or before it). |

Snapshot fields: `ts`, `t`, `seq` (recorder), `focus` (window exists / foreground / minimized),
`inputs` (inputs sent since the previous snapshot), `screen` and `screen_evidence`, `tracker`
(title, steps, objective, neighbor, neighbor_id, candidates), `dialogue_text`, `marker` and
`marker_found`, `quest` (datamine match: task, task_id, step_order, steps, chapter, next steps,
next tasks), `position` (same shape as `get_position`; the M-map match runs only when `screen` is `map`), `maapetit` (app task, task_id, task_status, node, last_error,
agent_message), `elapsed_ms`, and `frame` when a JPEG was saved. One snapshot takes one full-frame
OCR pass (about 0.25 s).

### Logs and debug frames

| Tool | What it does |
| --- | --- |
| `list_log_sources()` | Which logs exist, with paths, sizes and times. |
| `tail_log(source="maapetit", lines=100, contains?, regex?, min_level?)` | Last lines of a log. Sources: `maapetit` (MaaPetit app log `debug\YYYY-MM-DD-N.log`), `maafw` (`debug\maafw.log`), `mxu-tauri`, `agent` (agent stdout), `messages` (agent messages JSONL), `mcp-agent` / `mcp-maafw` (tasks started by this server). `contains` is case-insensitive; `min_level` is `debug`, `info`, `warn` or `error`. |
| `list_debug_frames(limit=30)` | Auto Quest debug frames in `debug\quest\` (enable "Save marker debug frames" on the Auto Quest task), newest first. |
| `get_debug_frame(name, scale=1)` | One of those images. |

### Datamine

Optional. Release packages of MaaPetit do not include the CozyGameData dump, so on a fresh install
`game_status().datamine.available` is `false` and the result lists the folders searched plus a hint.
Without it only `lookup_quest` and the `quest` match in `read_quest_tracker` / `get_state` are off;
`lookup_npc` and Auto Quest use the shipped `resource\data\neighbor_names.json`.

The server takes the first of these that contains `TextMap\TextMapEN.json`:

1. `--data <folder>`
2. the `MAAPETIT_DATAMINE` environment variable
3. `<MaaPetit>\data\CozyGameData` (for example `D:\Apps\MaaPetit-test\data\CozyGameData`)
4. `<MaaPetit>\CozyGameData`
5. `tools\maapetit-mcp\data\CozyGameData`

To enable it, copy this repository's `data\CozyGameData` folder to one of them. The whole folder is
about 800 MB; the server only reads `TextMap\TextMapEN.json`, `TextMap\TextMapCHS.json`,
`BinOutput\Json\Task\`, `ExcelBinOutput\BThemeSeasonStoryTaskCfg.json`, `ExcelBinOutput\BStoryCfg.json`
and `version.json` (about 65 MB), so copying just those keeps the same layout and is enough.

| Tool | What it does |
| --- | --- |
| `lookup_npc(name, limit=5)` | Fuzzy English/Chinese/Japanese neighbor name or id: id, names, identity, whether map navigation can reach them, match score. |
| `lookup_quest(text, limit=3)` | Quest title or step text: task (id, name), step order, chapter, season story or NPC story, next steps and next tasks. |

### Game files (read-only)

| Tool | What it does |
| --- | --- |
| `game_files_info()` | Where game logs were looked for and found: LocalLow folders, install folders (from `--game-dir` or MaaPetit's saved game path), log files with sizes and times. |
| `game_log_tail(name?, lines=200, contains?, regex?)` | Tail the Unity `Player.log` (default) or another found log by file name. |

## Debug loop example

1. `start_recording(label="auto quest")`, then `run_task("follow_quest", {"FollowQuest_DebugFrames": true})`.
2. Poll `get_recent_states(5)` and `task_status()`; when something looks wrong, `screenshot()`,
   `detect_quest_marker(include_overlay=true)` and `read_quest_tracker()`.
3. `tail_log("agent", contains="quest")`, `tail_log("maafw", min_level="error")`, `list_debug_frames()`.
4. `stop_task()`, `stop_recording()`, then `read_session(...)` / `get_session_frame(...)` to replay it.

## Replay mode (no game needed)

```bash
python -m maapetit_mcp --backend replay --replay ../../tests/fixtures/quest/first_day_dinner_720p.jpg --port 8765
```

Serves saved screenshots (a file or a folder) to the vision tools and records inputs without sending
them anywhere. `run_task` needs the live game.

## Tests

```bash
cd tools/maapetit-mcp
python -m unittest discover -s tests -v
```

The tests use a replay backend instead of the game controller and preset OCR results, except one test
that runs MaaPetit's real OCR model when it can load. They cover the auth middleware, token handling,
the controller config, every tool group, the recorder, log parsing, the datamine (skipped without
`data\CozyGameData`), read-only game log discovery, the embedded-Python launcher and `maafw` DLL lookup,
and an HTTP end-to-end run with uvicorn and the MCP client in both JSON and SSE modes.

## Troubleshooting

- **Keys or clicks do nothing:** run the server elevated (the script does), keep the game in the
  foreground, and check `game_status().backend.focus`.
- **"Petit Planet window not found":** start the game, then `connect_game()`.
- **The public URL stopped working:** quick tunnel URLs change every start and have no uptime
  guarantee; restart the script and send the new URL. A `429` from cloudflared means Cloudflare is
  rate limiting quick tunnels from your IP; wait and retry.
- **`No module named venv`:** that Python is an embeddable build. Update `scripts\start-mcp.ps1` and
  this folder; the script now handles it (see [Which Python is used](#which-python-is-used)).
- **`embedded.py check` failed:** the script prints its report. `maa: ...` lines usually mean
  `<MaaPetit>\maafw` is missing or from another MaaFramework version; `-Reinstall` retries the
  installs.
- **Port in use:** `-Port 8766`.
- **Rotate the token:** delete `debug\mcp\token.txt` and restart.
- **`datamine.available` is false:** see [Datamine](#datamine) for where to put `CozyGameData`.
