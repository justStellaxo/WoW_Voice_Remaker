"use strict";

// Run the actual Electron entry point with only the native window and OS process mocked.
const assert = require("node:assert/strict");
const { EventEmitter, once } = require("node:events");
const fs = require("node:fs");
const path = require("node:path");
const { PassThrough } = require("node:stream");
const { test } = require("node:test");
const { setImmediate: nextTurn } = require("node:timers/promises");
const vm = require("node:vm");
const { pathToFileURL } = require("node:url");

const desktop = path.resolve(__dirname, "../../desktop");
const page = pathToFileURL(path.join(desktop, "renderer", "index.html")).href;

function studio({ platform = "darwin", launch, http, resourcesPath, env = {} } = {}) {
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

async function boot(options) {
  const s = studio(options);
  await nextTurn();
  s.children[0].ready(3456);
  s.win = await s.loadedWindow;
  await nextTurn();
  return s;
}

test("activate while launching creates one backend and one window", async () => {
  const s = studio();
  await nextTurn();
  s.app.emit("activate");
  await nextTurn();
  assert.equal(s.children.length, 1);
  s.children[0].ready(1234);
  await s.loadedWindow;
  await nextTurn();
  assert.equal(s.windows.size, 1);
});

test("quit waits for actual exit and escalates after SIGTERM", async () => {
  const s = await boot();
  let quit = false;
  s.app.on("quit", () => { quit = true; });
  s.app.quit();
  await nextTurn();
  assert.equal(quit, false);
  assert.deepEqual(s.signals, [[100, "SIGTERM"]]);
  s.expire();
  assert.deepEqual(s.signals, [[100, "SIGTERM"], [100, "SIGKILL"]]);
  s.children[0].exit(null, "SIGKILL");
  await nextTurn();
  assert.equal(quit, true);
  assert.equal(s.timers.size, 0);
});

test("quit during bootstrap cannot orphan Python or start another candidate", async () => {
  const s = studio();
  await nextTurn();
  s.app.quit();
  await nextTurn();
  assert.deepEqual(s.signals, [[100, "SIGTERM"]]);
  s.children[0].exit(null, "SIGTERM");
  await nextTurn();
  assert.deepEqual(s.errors, []);
  assert.equal(s.children.length, 1);
  assert.equal(s.windows.size, 0);
});

test("window close, reactivation and later backend crash clear the right connection", async () => {
  const s = await boot();
  s.win.close();
  s.app.emit("activate");
  await nextTurn();
  s.children[0].exit();
  await nextTurn();
  s.children[1].ready(3457);
  await nextTurn();
  const [win] = s.windows;
  assert.equal((await s.invoke(win, "app:getInfo")).backendPort, 3457);
  s.children[1].exit(1);
  await nextTurn();
  assert.equal((await s.invoke(win, "app:getInfo")).backendPort, null);
});

test("timeout retires the failed candidate before accepting a new one", async () => {
  const s = studio();
  await nextTurn();
  s.expire();
  await nextTurn();
  assert.equal(s.children.length, 1);
  s.children[0].exit();
  await nextTurn();
  s.children[1].ready(3457);
  const win = await s.loadedWindow;
  assert.equal((await s.invoke(win, "app:getInfo")).backendPort, 3457);
});

test("bootstrap accepts only a valid loopback address and port", async () => {
  const s = studio();
  await nextTurn();
  const child = s.children[0];
  child.ready(0);
  child.ready(65536);
  child.ready(4000, "test.invalid");
  child.ready(3456);
  const win = await s.loadedWindow;
  assert.equal((await s.invoke(win, "app:getInfo")).backendPort, 3456);
});

test("only the top frame of the studio page invokes privileged operations", async () => {
  const s = await boot();
  await assert.rejects(s.invoke(s.win, "app:getInfo", null, { url: page }));
  let prevented = false;
  s.win.webContents.emit("will-navigate", { preventDefault() { prevented = true; } }, "file:///other");
  assert.ok(prevented);
  await s.invoke(s.win, "shell:openExternal", "https://example.org/");
  assert.deepEqual(s.external, ["https://example.org/"]);
});

test("invalid or interrupted API responses never report success", async () => {
  let interrupt = false;
  const http = {
    request(_options, callback) {
      return Object.assign(new EventEmitter(), {
        end() {
          const res = Object.assign(new EventEmitter(), { statusCode: 200 });
          callback(res);
          res.emit("data", Buffer.from("incomplete"));
          if (interrupt) res.emit("aborted");
          res.emit("end");
        },
      });
    },
  };
  const s = await boot({ http });
  await assert.rejects(s.invoke(s.win, "api:request"), /JSON/);
  interrupt = true;
  await assert.rejects(s.invoke(s.win, "api:request"), /interrupted/);
});

test("packaged layout boots a real Python service, loads catalogs and exits", { timeout: 30000 }, async (t) => {
  const temp = fs.mkdtempSync(path.join(require("node:os").tmpdir(), "studio-package-"));
  const resourcesPath = path.join(temp, "resources");
  t.after(() => fs.rmSync(temp, { recursive: true, force: true }));
  for (const folder of ["src/wow_voice_remaker", "fixtures", "recipes"]) {
    fs.cpSync(path.resolve(desktop, "..", folder), path.join(resourcesPath, "backend", folder), {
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
  const info = await s.invoke(win, "app:getInfo");
  assert.ok(info.backendPort > 0);
  assert.equal(info.token, undefined);
  const response = await s.invoke(win, "api:request", { endpoint: "/api/cookbook?cpu_only=true" });
  assert.equal(response.status, 200);
  assert.ok(response.data.models.length && response.data.presets.length);
  const quit = once(s.app, "quit");
  s.app.quit();
  await quit;
  if (process.platform !== "win32") assert.equal(s.children[0].exitCode, 0);
});
