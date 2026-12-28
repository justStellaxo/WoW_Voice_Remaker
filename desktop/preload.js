"use strict";

const { contextBridge, ipcRenderer } = require("electron");

/**
 * Minimal, typed renderer bridge to the Electron main process.
 * The per-session API bearer token stays strictly inside `main.js`.
 */
const wvrApi = Object.freeze({
  request(method, endpoint, body = null) {
    return ipcRenderer.invoke("api:request", { method, endpoint, body });
  },
  get(endpoint) {
    return ipcRenderer.invoke("api:request", { method: "GET", endpoint });
  },
  post(endpoint, body = {}) {
    return ipcRenderer.invoke("api:request", { method: "POST", endpoint, body });
  },
  pickDirectory(options = {}) {
    return ipcRenderer.invoke("dialog:pickDirectory", options);
  },
  pickFile(options = {}) {
    return ipcRenderer.invoke("dialog:pickFile", options);
  },
  openExternal(url) {
    return ipcRenderer.invoke("shell:openExternal", url);
  },
  getAppInfo() {
    return ipcRenderer.invoke("app:getInfo");
  },
});

contextBridge.exposeInMainWorld("wvrApi", wvrApi);
