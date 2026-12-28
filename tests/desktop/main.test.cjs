"use strict";

// Run the actual Electron entry point with only the native window and OS process mocked.
const assert = require("node:assert/strict");
const { EventEmitter, once } = require("node:events");
const { test } = require("node:test");
const { setImmediate: nextTurn } = require("node:timers/promises");

const { studio, packagedStudio, page } = require("./studio.cjs");

async function boot(options) {
  const s = studio(options);
  await nextTurn();
  s.children[0].ready(3456);
  s.win = await s.loadedWindow;
  await nextTurn();
  return s;
}

test("an unsandboxed launcher cannot start the local API or renderer", async () => {
  const s = studio({ platform: "linux", sandboxDisabled: true });
  const quit = once(s.app, "quit");
  await assert.rejects(s.loadedWindow, /requires the Electron sandbox/);
  await quit;
  s.app.emit("activate");
  await nextTurn();
  assert.equal(s.children.length, 0);
  assert.equal(s.windows.size, 0);
});

test("activate while launching creates one backend and one window", async () => {
  const s = studio();
  assert.equal(s.app.sandboxEnabled, true);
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
  const { s, win } = await packagedStudio(t);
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
