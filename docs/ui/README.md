# Desktop interface

MXU v2.7.1 is already vendored in `client/` (AGPL-3.0, see `licenses/MXU-AGPL-3.0.txt` and `THIRD_PARTY_NOTICES.md`). Stock MXU does not read a project theme or stylesheet from `interface.json`. It does read task groups, labels, descriptions, Lucide icon names, presets, and the welcome string. Those land in the install folder as plain files. Colors, icon rendering in the task picker, and the type scale are compiled into `MaaPetit.exe`.

Screenshots below are the English UI in the Vite preview (`client/`, light theme), with the browser-only connection banner hidden. The desktop window does not show that banner.

| | |
| --- | --- |
| Welcome, before | ![Welcome before](before-welcome.png) |
| Task list, before | ![Home before](before-home.png) |
| Add Task, before | ![Tasks before](before-tasks.png) |
| Welcome, after | ![Welcome after](after-welcome.png) |
| Task list, after | ![Home after](after-home.png) |
| Add Task, after | ![Tasks after](after-tasks.png) |

## What a file copy updates

Copy `interface.json`, `tasks/`, `options/`, and `resource/` (including `resource/i18n/`) into the install folder, for example `D:\Apps\MaaPetit-test`. Quit MaaPetit first. That updates:

- groups: Daily, Gameplay, Experimental (developer tools stay hidden)
- shorter task and preset names
- one-line descriptions
- the short welcome message
- the resource label, so it no longer truncates as "Simplified Chine..."

Icon names are in those files, but the current exe draws a plus on every task button and ignores the Lucide name. The green paper theme is also inside the exe.

## Windows build for the new exe

On a Windows machine, from the repository root, with the toolchain in `docs/en-us/develop/build.md` (Node 24.13.0, pnpm 10.28.0, the pinned Rust toolchain, Python 3.11+):

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -Action Build
```

That runs `pnpm --dir client run build:app`, which is `tauri build --no-bundle -- --locked`, and writes `client\src-tauri\target\release\mxu.exe`.

To package a release zip, use `-Action Package`. `scripts/release.py package` copies that exe to `MaaPetit.exe`. Pass `--executable` if the binary is somewhere else:

```powershell
python scripts\release.py package --executable client\src-tauri\target\release\mxu.exe --installer skip
```

To drop the new client onto a local checkout that already has a runtime:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -Action Local -Python D:\Apps\MaaPetit-test\python\python.exe
```

Close `MaaPetit.exe` first. The script backs up the previous exe, then replaces it.

Preview the same UI in a browser without Tauri:

```powershell
pnpm --dir client exec vite --host 127.0.0.1 --port 1420
```

`vite` serves `interface.json`, `tasks/`, `options/`, and `resource/i18n/` from the repo root.
