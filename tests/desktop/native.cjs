"use strict";

// Launch the ordinary desktop main process in a clean Electron profile.
// This entry point stays in the test tree and uses the public preload bridge.
const { app, dialog } = require("electron");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { setTimeout: delay } = require("node:timers/promises");

const profile = fs.mkdtempSync(path.join(os.tmpdir(), "wvr-native-"));
app.setPath("userData", profile);
let finished = false;
const deadline = setTimeout(() => fail(new Error("Studio did not load in time")), 45000);
function fail(error) {
  if (finished) return;
  finished = true;
  clearTimeout(deadline);
  console.error(error);
  app.once("will-quit", () => app.exit(1));
  app.quit();
}

// Report startup errors without leaving a modal dialog waiting in CI.
dialog.showErrorBox = (title, message) => fail(new Error(title + " " + message));
app.once("browser-window-created", (_event, win) => {
  const page = win.webContents;
  page.once("render-process-gone", (_sender, details) => fail(new Error(details.reason)));
  page.once("did-fail-load", (_sender, _code, reason) => fail(new Error(reason)));
  page.once("did-finish-load", async () => {
    try {
      const renderer = app.getAppMetrics().find((item) => item.pid === page.getOSProcessId());
      assert.ok(renderer && renderer.pid !== process.pid);
      if (process.platform !== "linux") assert.equal(renderer.sandboxed, true);
      const info = await page.executeJavaScript("window.wvrApi.getAppInfo()");
      assert.ok(info.backendPort > 0);
      assert.equal(await page.executeJavaScript("typeof require"), "undefined");
      assert.equal(await page.executeJavaScript("typeof process"), "undefined");
      let counts;
      for (let i = 0; i < 100; ++i) {
        counts = await page.executeJavaScript(`({
          presets: document.querySelectorAll("#preset-grid > *").length,
          models: document.querySelectorAll("#model-catalog-tbody tr").length,
          errors: document.querySelectorAll(".toast-error").length
        })`);
        if (counts.errors || (counts.presets > 1 && counts.models > 1)) break;
        await delay(100);
      }
      assert.equal(counts.errors, 0);
      assert.ok(counts.presets > 1 && counts.models > 1, JSON.stringify(counts));
      const result = JSON.stringify({ electron: process.versions.electron, ...counts });
      if (process.env.WVR_NATIVE_RESULT) {
        fs.writeFileSync(process.env.WVR_NATIVE_RESULT, result, { flag: "wx" });
      }
      console.log(result);
      finished = true;
      clearTimeout(deadline);
      app.quit();
    } catch (error) {
      fail(error);
    }
  });
});
require("../../desktop/main.js");
