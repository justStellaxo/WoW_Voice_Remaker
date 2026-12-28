# WOW Voice Remaker Desktop App (Electron)

Sleek, local-first desktop frontend for **WOW Voice Remaker**, pairing an **Odysseus-style Hardware-Aware Model Cookbook & One-Click Hugging Face Provisioner** with all 7 production studio workflows (`First Run`, `Corpus`, `Voice Studio`, `Script Review`, `Generation Queue`, `Quality Review`, `Export & Install`).

## Architecture

- **Electron Main Process (`main.js`)**: Spawns the pure-Python stdlib loopback API server (`python3 -P -m wow_voice_remaker.server.api --host 127.0.0.1 --port 0`), reads its deterministic JSON bootstrap line (`{status, host, port, token}`), and proxies all renderer calls over IPC using `Authorization: Bearer <token>`.
- **Isolated Renderer (`renderer/`)**: Runs with `contextIsolation: true`, `nodeIntegration: false`, and `sandbox: true`, communicating solely through the typed `window.wvrApi` bridge exposed by `preload.js`.
- **Backend Facade (`wow_voice_remaker.server.api`)**: Wraps `StudioService`, hardware-aware cookbook matching (`cookbook/matcher.py`), and the atomic SHA-256 verified Hugging Face provisioner (`cookbook/downloader.py`).

## Prerequisites

- **Node.js 22.12+** for development and builds. CI uses Node.js 24.
- **Python 3.11+** on `PATH` (or override via `WVR_PYTHON=/path/to/python3`)
- **FFmpeg & FFprobe** on `PATH` for audio mastering and signal QC

## Local Development

```bash
cd desktop
npm ci
npm start
```

From the repository root, `node --test tests/desktop/main.test.cjs` checks
the main process without installing Electron. It exercises lifecycle events
with simulated windows and starts a real Python service in a temporary
directory matching the packaged layout. To run the renderer tests too,
install their isolated test dependencies with
`npm ci --prefix tests/desktop --ignore-scripts` and run
`node --test tests/desktop/*.test.cjs`. These tests use jsdom and the
real Python loopback service. They write to temporary workspaces and
simulate the AddOns folder.

On a desktop machine, `npm run test:native` from `desktop/` launches a
temporary Electron profile, checks the renderer process, loads the model
catalog through the preload bridge and closes the app. No models are loaded.

## Correcting a script

In Script Review, choose **Edit** beside a prepared line. The selected
source stays read-only. Save the new spoken text as a draft, check it
and choose **Approve this revision**. A stale edit keeps the unsaved
text visible so you can copy it before reloading. Rebuild the queue,
master the changed audio and run quality review before exporting.

## Building Cross-Platform Installers

```bash
cd desktop
npm run pack       # Unpacked local directory preview
npm run dist:win   # Windows NSIS installer (.exe)
npm run dist:linux # Linux AppImage + .deb packages
npm run dist:mac   # macOS disk image (.dmg)
```

Installers are written to `desktop/dist/`. All local build commands disable
publication. The release workflow verifies matching Python, desktop and tag
versions and publishes only after every platform build succeeds. A manual run
with an empty tag builds without publishing. For a tagged release, select an
existing tag containing the lockfile and matching package versions.

The Debian package declares Python 3.11+ and FFmpeg as dependencies.
On Linux systems that restrict user namespaces, use the installed Debian
package. The AppImage launcher can request an unsandboxed fallback under
those restrictions. Studio refuses to open the API or renderer in that mode.

## Security & Licensing Guarantees

- **Loopback-Only API**: Server binds strictly to `127.0.0.1` and requires a random per-session Bearer token on every endpoint except `/api/health`.
- **Safe External Links**: `shell:openExternal` strictly permits `https://` URLs only.
- **No Weights in Git**: Recipes contain reviewed metadata only. Every one-click Hugging Face download requires explicit upstream license (and, where applicable, remote-code) confirmation.
- **Secure HF Token Storage**: The studio uses the OS keyring when available. Otherwise new tokens stay in memory until the backend exits. Inherited environment settings remain unchanged.
