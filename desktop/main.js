"use strict";

const { app, BrowserWindow, dialog, ipcMain, shell } = require("electron");
const { spawn } = require("child_process");
const fs = require("fs");
const http = require("http");
const path = require("path");

const BACKEND_BOOT_TIMEOUT_MS = 15000;

let mainWindow = null;
let backendProcess = null;
let backendConnection = null;
let isShuttingDown = false;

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
    let stderrBuffer = "";
    let settled = false;

    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        child.kill();
        reject(new Error(`Timed out waiting for Python API bootstrap (${candidate.command})`));
      }
    }, BACKEND_BOOT_TIMEOUT_MS);

    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (chunk) => {
      if (settled) {
        return;
      }
      stdoutBuffer += chunk;
      const lines = stdoutBuffer.split(/\r?\n/);
      stdoutBuffer = lines.pop() || "";
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith("{")) {
          continue;
        }
        try {
          const parsed = JSON.parse(line);
          if (parsed && parsed.status === "ready" && parsed.port && parsed.token) {
            settled = true;
            clearTimeout(timer);
            resolve({
              process: child,
              host: parsed.host || "127.0.0.1",
              port: Number(parsed.port),
              token: String(parsed.token),
            });
            return;
          }
        } catch (_err) {
          // Ignore non-JSON preamble lines
        }
      }
    });

    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk) => {
      stderrBuffer = (stderrBuffer + chunk).slice(-4000);
    });

    child.on("error", (err) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(err);
      }
    });

    child.on("exit", (code, signal) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(
          new Error(
            `Python API exited early (code=${code}, signal=${signal}): ${stderrBuffer.trim()}`
          )
        );
      } else if (!isShuttingDown) {
        backendProcess = null;
        backendConnection = null;
      }
    });
  });
}

async function startBackend() {
  const backendPaths = resolveBackendPaths();
  if (!fs.existsSync(backendPaths.srcDir)) {
    throw new Error(`Bundled Python backend not found at ${backendPaths.srcDir}`);
  }

  const candidates = getPythonCandidates();
  const errors = [];
  for (const candidate of candidates) {
    try {
      const booted = await trySpawnBackend(candidate, backendPaths);
      backendProcess = booted.process;
      backendConnection = {
        host: booted.host,
        port: booted.port,
        token: booted.token,
      };
      return backendConnection;
    } catch (err) {
      errors.push(`${candidate.command}: ${err.message}`);
    }
  }
  throw new Error(
    `Failed to launch Python 3.11+ backend. Ensure Python 3.11+ is installed.\n${errors.join("\n")}`
  );
}

function stopBackend() {
  isShuttingDown = true;
  if (!backendProcess) {
    return;
  }
  const proc = backendProcess;
  backendProcess = null;
  backendConnection = null;

  try {
    proc.kill("SIGTERM");
  } catch (_err) {
    // Process may already have exited
  }

  const forceKillTimer = setTimeout(() => {
    try {
      if (!proc.killed) {
        proc.kill("SIGKILL");
      }
    } catch (_err) {
      // Ignore cleanup errors
    }
  }, 2000);
  forceKillTimer.unref();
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
        res.on("data", (chunk) => chunks.push(chunk));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          let parsed = null;
          try {
            parsed = text ? JSON.parse(text) : {};
          } catch (_err) {
            parsed = { ok: false, error: text || "Invalid JSON response from backend" };
          }
          resolve({
            status: res.statusCode || 500,
            ok: (res.statusCode || 500) >= 200 && (res.statusCode || 500) < 300,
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
    return parsed.protocol === "https:";
  } catch (_err) {
    return false;
  }
}

function registerIpcHandlers() {
  ipcMain.handle("api:request", async (_event, params) => {
    return callBackendApi(params || {});
  });

  ipcMain.handle("dialog:pickDirectory", async (_event, options = {}) => {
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

  ipcMain.handle("dialog:pickFile", async (_event, options = {}) => {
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

  ipcMain.handle("shell:openExternal", async (_event, rawUrl) => {
    if (!isSafeHttpsUrl(rawUrl)) {
      throw new Error("Blocked external URL: only https:// links are permitted.");
    }
    await shell.openExternal(rawUrl.trim());
    return true;
  });

  ipcMain.handle("app:getInfo", async () => {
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
    if (!url.startsWith("file://")) {
      event.preventDefault();
      if (isSafeHttpsUrl(url)) {
        shell.openExternal(url);
      }
    }
  });

  mainWindow.loadFile(path.join(__dirname, "renderer", "index.html"));
  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

app.whenReady().then(async () => {
  registerIpcHandlers();
  try {
    await startBackend();
    createMainWindow();
  } catch (err) {
    dialog.showErrorBox("WOW Voice Remaker — Backend Startup Error", err.message);
    app.quit();
  }
});

app.on("before-quit", () => {
  stopBackend();
});

app.on("window-all-closed", () => {
  stopBackend();
  if (process.platform !== "darwin") {
    app.quit();
  }
});

app.on("activate", async () => {
  if (BrowserWindow.getAllWindows().length === 0) {
    if (!backendConnection) {
      await startBackend();
    }
    createMainWindow();
  }
});
