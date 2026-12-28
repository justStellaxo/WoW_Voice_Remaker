"use strict";

const { app, BrowserWindow, dialog, ipcMain, shell } = require("electron");
const { spawn } = require("child_process");
const fs = require("fs");
const http = require("http");
const path = require("path");

const { pathToFileURL } = require("node:url");

const BACKEND_BOOT_TIMEOUT_MS = 15000;
const BACKEND_STOP_TIMEOUT_MS = 3000;
const STUDIO_PAGE = path.join(__dirname, "renderer", "index.html");
const STUDIO_URL = pathToFileURL(STUDIO_PAGE).href;
// Some AppImage launchers add a fallback flag when Linux user namespaces
// are unavailable. Never open a renderer or a local API in that mode.
const sandboxDisabled = app.commandLine.hasSwitch("no-sandbox");
if (!sandboxDisabled) app.enableSandbox();

let mainWindow = null;
let backend = null;
let backendConnection = null;
let opening = null;
let quitting = false;

function resolveBackendPaths() {
  if (app.isPackaged) {
    const base = path.join(process.resourcesPath, "backend");
    return {
      srcDir: path.join(base, "src"),
      recipesDir: path.join(base, "recipes"),
    };
  }
  const repoRoot = path.resolve(__dirname, "..");
  return {
    srcDir: path.join(repoRoot, "src"),
    recipesDir: path.join(repoRoot, "recipes"),
  };
}

function getPythonCandidates() {
  const explicit = process.env.WVR_PYTHON && process.env.WVR_PYTHON.trim();
  if (explicit) {
    return [{ command: explicit, prefixArgs: [] }];
  }
  if (process.platform === "win32") {
    return [
      { command: "py", prefixArgs: ["-3"] },
      { command: "python", prefixArgs: [] },
      { command: "python3", prefixArgs: [] },
    ];
  }
  return [
    { command: "python3", prefixArgs: [] },
    { command: "python", prefixArgs: [] },
  ];
}

function trySpawnBackend(candidate, backendPaths) {
  return new Promise((resolve, reject) => {
    const args = [
      ...candidate.prefixArgs,
      "-P",
      "-m",
      "wow_voice_remaker.server.api",
      "--host",
      "127.0.0.1",
      "--port",
      "0",
      "--recipes-dir",
      backendPaths.recipesDir,
    ];

    const existingPyPath = process.env.PYTHONPATH || "";
    const pythonPath = existingPyPath
      ? `${backendPaths.srcDir}${path.delimiter}${existingPyPath}`
      : backendPaths.srcDir;

    const child = spawn(candidate.command, args, {
      env: {
        ...process.env,
        PYTHONPATH: pythonPath,
        PYTHONUTF8: "1",
        WOW_VR_RECIPES_DIR: backendPaths.recipesDir,
      },
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
    });

    let stdoutBuffer = "";
    let settled = false;
    let bootTimer;
    let forceTimer;
    let finish;
    const exited = new Promise((done) => { finish = done; });
    const instance = {
      stopping: false,
      exited,
      stop() {
        if (instance.stopping || backend !== instance) return exited;
        instance.stopping = true;
        backendConnection = null;
        clearTimeout(bootTimer);
        // ChildProcess.killed only means a signal was sent, not that Python exited.
        forceTimer = setTimeout(() => {
          if (backend === instance) child.kill("SIGKILL");
        }, BACKEND_STOP_TIMEOUT_MS);
        child.kill("SIGTERM");
        return exited;
      },
    };
    backend = instance;

    function fail(message) {
      if (settled) return;
      settled = true;
      clearTimeout(bootTimer);
      reject(new Error(message));
    }

    function onExit(code, signal) {
      clearTimeout(forceTimer);
      if (backend === instance) {
        backend = null;
        backendConnection = null;
      }
      fail(`Python API exited early (code=${code}, signal=${signal})`);
      finish();
    }

    bootTimer = setTimeout(() => {
      fail(`Timed out waiting for Python API bootstrap (${candidate.command})`);
      instance.stop();
    }, BACKEND_BOOT_TIMEOUT_MS);

    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (chunk) => {
      if (settled || instance.stopping) return;
      stdoutBuffer += chunk;
      const lines = stdoutBuffer.split(/\r?\n/);
      stdoutBuffer = (lines.pop() || "").slice(-65536);
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith("{")) continue;
        let parsed;
        try {
          parsed = JSON.parse(line);
        } catch (_err) {
          continue;
        }
        if (
          parsed.status === "ready" && parsed.host === "127.0.0.1" &&
          Number.isInteger(parsed.port) && parsed.port > 0 && parsed.port <= 65535 &&
          typeof parsed.token === "string" && /^[A-Za-z0-9_-]+$/.test(parsed.token)
        ) {
          settled = true;
          clearTimeout(bootTimer);
          backendConnection = { host: parsed.host, port: parsed.port, token: parsed.token };
          resolve();
          return;
        }
      }
    });

    // Drain diagnostics, but never forward process output or session tokens to the renderer.
    child.stderr.resume();
    child.on("error", (err) => {
      fail(`Python API process error (${err.code || "unknown"})`);
    });
    child.once("exit", onExit);
    // Failed spawns emit error and close without an exit event.
    child.once("close", onExit);
  });
}

async function startBackend() {
  const backendPaths = resolveBackendPaths();
  if (!fs.existsSync(backendPaths.srcDir)) {
    throw new Error(`Bundled Python backend not found at ${backendPaths.srcDir}`);
  }
  const errors = [];
  for (const candidate of getPythonCandidates()) {
    if (quitting) return;
    try {
      await trySpawnBackend(candidate, backendPaths);
      if (backendConnection) return;
      throw new Error("Python API stopped during startup");
    } catch (err) {
      errors.push(`${candidate.command}: ${err.message}`);
      if (backend) await backend.stop();
    }
  }
  throw new Error(
    `Failed to launch Python 3.11+ backend. Ensure Python 3.11+ is installed.\n${errors.join("\n")}`
  );
}

function callBackendApi({ method = "GET", endpoint = "/api/health", body = null }) {
  return new Promise((resolve, reject) => {
    if (!backendConnection) {
      reject(new Error("Local studio backend is not running."));
      return;
    }

    const safeMethod = String(method || "GET").toUpperCase();
    if (!["GET", "POST"].includes(safeMethod)) {
      reject(new Error(`Unsupported HTTP method: ${safeMethod}`));
      return;
    }

    const reqPath = String(endpoint || "");
    if (!reqPath.startsWith("/api/")) {
      reject(new Error(`Invalid API endpoint path: ${reqPath}`));
      return;
    }

    const payloadBytes =
      safeMethod === "POST" && body !== null && body !== undefined
        ? Buffer.from(JSON.stringify(body), "utf8")
        : null;

    const headers = {
      Accept: "application/json",
      Authorization: `Bearer ${backendConnection.token}`,
    };
    if (payloadBytes) {
      headers["Content-Type"] = "application/json; charset=utf-8";
      headers["Content-Length"] = String(payloadBytes.length);
    }

    const req = http.request(
      {
        hostname: backendConnection.host,
        port: backendConnection.port,
        path: reqPath,
        method: safeMethod,
        headers,
      },
      (res) => {
        const chunks = [];
        res.on("aborted", () => reject(new Error("Local studio response was interrupted.")));
        res.on("error", () => reject(new Error("Local studio response failed.")));
        res.on("data", (chunk) => chunks.push(chunk));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          let parsed = null;
          try {
            parsed = JSON.parse(text);
            if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
              throw new Error();
            }
          } catch (_err) {
            reject(new Error("Invalid JSON response from backend."));
            return;
          }
          resolve({
            status: res.statusCode || 500,
            ok: res.statusCode >= 200 && res.statusCode < 300 && parsed.ok !== false,
            data: parsed,
          });
        });
      }
    );

    req.on("error", (err) => {
      reject(new Error(`Loopback API request failed: ${err.message}`));
    });

    if (payloadBytes) {
      req.write(payloadBytes);
    }
    req.end();
  });
}

function isSafeHttpsUrl(rawUrl) {
  if (typeof rawUrl !== "string") {
    return false;
  }
  try {
    const parsed = new URL(rawUrl.trim());
    return parsed.protocol === "https:" && !parsed.username && !parsed.password;
  } catch (_err) {
    return false;
  }
}

function registerIpcHandlers() {
  function handle(channel, handler) {
    ipcMain.handle(channel, async (event, ...args) => {
      if (
        !mainWindow || mainWindow.isDestroyed() || event.sender !== mainWindow.webContents ||
        !event.senderFrame || event.senderFrame !== event.sender.mainFrame ||
        event.senderFrame.url !== STUDIO_URL
      ) {
        throw new Error("Only the Studio window may use this operation.");
      }
      return handler(event, ...args);
    });
  }

  handle("api:request", async (_event, params) => {
    return callBackendApi(params || {});
  });

  handle("dialog:pickDirectory", async (_event, options = {}) => {
    const result = await dialog.showOpenDialog(mainWindow, {
      title: options.title || "Select Folder",
      defaultPath: options.defaultPath || undefined,
      properties: ["openDirectory", "createDirectory"],
    });
    if (result.canceled || !result.filePaths.length) {
      return null;
    }
    return result.filePaths[0];
  });

  handle("dialog:pickFile", async (_event, options = {}) => {
    const result = await dialog.showOpenDialog(mainWindow, {
      title: options.title || "Select File",
      defaultPath: options.defaultPath || undefined,
      filters: Array.isArray(options.filters) ? options.filters : undefined,
      properties: ["openFile"],
    });
    if (result.canceled || !result.filePaths.length) {
      return null;
    }
    return result.filePaths[0];
  });

  handle("shell:openExternal", async (_event, rawUrl) => {
    if (!isSafeHttpsUrl(rawUrl)) {
      throw new Error("Blocked external URL: only https:// links are permitted.");
    }
    await shell.openExternal(rawUrl.trim());
    return true;
  });

  handle("app:getInfo", async () => {
    return {
      version: app.getVersion(),
      platform: process.platform,
      isPackaged: app.isPackaged,
      backendPort: backendConnection ? backendConnection.port : null,
    };
  });
}

function createMainWindow() {
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 1100,
    minHeight: 720,
    title: "WOW Voice Remaker — Local Studio & Model Cookbook",
    backgroundColor: "#0b0f18",
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      preload: path.join(__dirname, "preload.js"),
    },
  });

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (isSafeHttpsUrl(url)) {
      shell.openExternal(url);
    }
    return { action: "deny" };
  });

  mainWindow.webContents.on("will-navigate", (event, url) => {
    if (url !== STUDIO_URL) {
      event.preventDefault();
      if (isSafeHttpsUrl(url)) {
        shell.openExternal(url);
      }
    }
  });

  mainWindow.loadFile(STUDIO_PAGE);
  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

function openStudio() {
  if (sandboxDisabled || quitting || mainWindow || opening) return;
  opening = (async () => {
    if (backend?.stopping) await backend.exited;
    if (!backendConnection) await startBackend();
    if (!quitting && !mainWindow) createMainWindow();
  })().catch((err) => {
    if (!quitting) {
      dialog.showErrorBox("WOW Voice Remaker — Backend Startup Error", err.message);
      app.quit();
    }
  }).finally(() => { opening = null; });
}

app.whenReady().then(() => {
  if (sandboxDisabled) {
    dialog.showErrorBox(
      "WOW Voice Remaker — Sandbox unavailable",
      "Studio requires the Electron sandbox. On Linux, use the installed Debian package " +
      "or a system that supports sandboxed AppImages."
    );
    app.quit();
    return;
  }
  registerIpcHandlers();
  openStudio();
});

app.on("before-quit", (event) => {
  if (backend) {
    event.preventDefault();
    if (!quitting) backend.stop().then(() => app.quit());
  }
  quitting = true;
});

app.on("window-all-closed", () => {
  if (process.platform === "darwin") {
    backend?.stop();
  } else {
    app.quit();
  }
});

app.on("activate", () => {
  if (app.isReady()) openStudio();
});
