"use strict";

// Run the actual Electron entry point with only the native window and OS process mocked.
const assert = require("node:assert/strict");
const { EventEmitter, once } = require("node:events");
const fs = require("node:fs");
const path = require("node:path");
const { PassThrough } = require("node:stream");
const vm = require("node:vm");
const { pathToFileURL } = require("node:url");

const desktop = process.env.WVR_TEST_DESKTOP || path.resolve(__dirname, "../../desktop");
const backend = process.env.WVR_TEST_BACKEND || path.resolve(desktop, "..");
const page = pathToFileURL(path.join(desktop, "renderer", "index.html")).href;

function studio({
  platform = "darwin", launch, http, resourcesPath, env = {}, sandboxDisabled = false
} = {}) {
  if (!resourcesPath && process.env.WVR_TEST_BACKEND) resourcesPath = path.dirname(backend);
  const app = new EventEmitter();
  const windows = new Set();
  const children = [];
  const handlers = {};
  const signals = [];
  const external = [];
  const errors = [];
  const timers = new Map();
  const loaded = new EventEmitter();
  const loadedWindow = once(loaded, "window").then(([win]) => win);
  app.isPackaged = Boolean(resourcesPath);
  app.commandLine = { hasSwitch(name) { return name === "no-sandbox" && sandboxDisabled; } };
  app.enableSandbox = () => { app.sandboxEnabled = true; };
  app.whenReady = () => Promise.resolve();
  app.isReady = () => true;
  app.getVersion = () => "test";
  app.quit = () => {
    let prevented = false;
    app.emit("before-quit", { preventDefault() { prevented = true; } });
    if (!prevented) app.emit("quit");
  };
  class BrowserWindow extends EventEmitter {
    static getAllWindows() { return Array.from(windows); }
    constructor() {
      super();
      windows.add(this);
      this.webContents = Object.assign(new EventEmitter(), {
        setWindowOpenHandler(handler) { this.open = handler; },
        mainFrame: { url: page },
        getURL() { return page; },
      });
    }
    loadFile() { loaded.emit("window", this); }
    close() {
      windows.delete(this);
      this.emit("closed");
      if (!windows.size) app.emit("window-all-closed");
    }
    isDestroyed() { return !windows.has(this); }
  }
  function spawn(...args) {
    if (launch) {
      const child = launch(...args);
      children.push(child);
      return child;
    }
    const child = Object.assign(new EventEmitter(), {
      stdout: new PassThrough(), stderr: new PassThrough(), killed: false,
      pid: 100 + children.length, exitCode: null, signalCode: null,
      kill(signal = "SIGTERM") {
        signals.push([this.pid, signal]);
        this.killed = true; // Node reports sent, even while the child is alive.
        return true;
      },
      exit(code = 0, signal = null) {
        this.exitCode = code;
        this.signalCode = signal;
        this.emit("exit", code, signal);
        this.emit("close", code, signal);
      },
      ready(port, host = "127.0.0.1") {
        this.stdout.write(JSON.stringify({ status: "ready", host, port, token: "test_session" }) + "\n");
      },
    });
    children.push(child);
    return child;
  }
  const electron = {
    app, BrowserWindow,
    ipcMain: { handle(key, fn) { handlers[key] = fn; } },
    dialog: { showErrorBox(_title, msg) { errors.push(msg); loaded.emit("error", new Error(msg)); } },
    shell: { async openExternal(url) { external.push(url); } },
  };
  vm.runInNewContext(fs.readFileSync(path.join(desktop, "main.js"), "utf8"), {
    require(id) {
      if (id === "electron") return electron;
      if (id === "child_process") return { spawn };
      if (id === "http" && http) return http;
      return require(id);
    },
    __dirname: desktop, Buffer, URL, process: { env, platform, resourcesPath }, console,
    setTimeout(fn, ms) {
      if (launch) return setTimeout(fn, ms);
      const key = { unref() {} };
      timers.set(key, { fn, ms });
      return key;
    },
    clearTimeout(key) { if (launch) clearTimeout(key); else timers.delete(key); },
  });
  const expire = () => {
    const [key, timer] = timers.entries().next().value || [];
    assert.ok(timer, "expected a pending timer");
    timers.delete(key);
    timer.fn();
  };
  const invoke = (win, name, args, frame = win.webContents.mainFrame) =>
    handlers[name]({ sender: win.webContents, senderFrame: frame }, args);
  return { app, children, windows, signals, external, errors, timers, loadedWindow, invoke, expire };
}

async function packagedStudio(t) {
  const temp = fs.mkdtempSync(path.join(require("node:os").tmpdir(), "studio-package-"));
  const resourcesPath = path.join(temp, "resources");
  t.after(() => fs.rmSync(temp, { recursive: true, force: true }));
  for (const folder of ["src/wow_voice_remaker", "fixtures", "recipes"]) {
    fs.cpSync(path.join(backend, folder), path.join(resourcesPath, "backend", folder), {
      recursive: true, filter: (name) => path.basename(name) !== "__pycache__",
    });
  }
  const s = studio({
    resourcesPath,
    platform: process.platform,
    env: {
      PATH: process.env.PATH, HOME: temp, USERPROFILE: temp, SYSTEMROOT: process.env.SYSTEMROOT,
      WVR_PYTHON: process.env.WVR_PYTHON || (process.platform === "win32" ? "python" : "python3"),
      PYTHONWARNINGS: "error", PYTHONDONTWRITEBYTECODE: "1",
    },
    launch(command, args, options) {
      return require("node:child_process").spawn(command, args, { ...options, cwd: temp });
    },
  });
  t.after(() => {
    for (const child of s.children) {
      if (child.exitCode == null && child.signalCode == null) child.kill("SIGKILL");
    }
  });
  const win = await s.loadedWindow;
  return { s, win, temp };
}

module.exports = { studio, packagedStudio, desktop, page };
