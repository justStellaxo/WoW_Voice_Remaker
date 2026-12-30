"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { once } = require("node:events");
const { test } = require("node:test");
const { setImmediate: nextTurn } = require("node:timers/promises");
const vm = require("node:vm");
const { JSDOM } = require("jsdom");
const { packagedStudio, desktop, page } = require("./studio.cjs");

// Exercise the actual preload bridge and renderer without starting a native display.
async function render(t, invoke) {
  const renderer = path.join(desktop, "renderer");
  const dom = new JSDOM(fs.readFileSync(path.join(renderer, "index.html"), "utf8"), {
    url: page, runScripts: "outside-only",
  });
  const { window } = dom;
  const { document } = window;
  // jsdom 26 provides dialog elements without the native open/close methods.
  window.HTMLDialogElement.prototype.showModal ??= function () { this.open = true; };
  window.HTMLDialogElement.prototype.close ??= function () { this.open = false; };
  t.after(() => window.close());
  const pending = new Set();
  const calls = [];
  const electron = {
    contextBridge: { exposeInMainWorld(key, value) { window[key] = value; } },
    ipcRenderer: {
      invoke(name, params) {
        calls.push({ name, ...params });
        const task = Promise.resolve(invoke(name, params));
        pending.add(task);
        task.then(() => pending.delete(task), () => pending.delete(task));
        return task;
      },
    },
  };
  vm.runInNewContext(fs.readFileSync(path.join(desktop, "preload.js"), "utf8"), {
    require(id) { assert.equal(id, "electron"); return electron; },
  });
  window.eval(fs.readFileSync(path.join(renderer, "app.js"), "utf8"));
  const get = (id) => document.getElementById(id);
  async function idle() {
    do {
      await Promise.allSettled([...pending]);
      await nextTurn();
    } while (pending.size);
  }
  async function click(id) {
    assert.ok(!get(id).disabled, id);
    get(id).click();
    await idle();
    const errors = Array.from(document.querySelectorAll(".toast-error"), (el) => el.textContent);
    assert.deepEqual(errors, [], id + ": " + errors.join(", "));
    assert.doesNotMatch(get("toast-container").textContent, /undefined|NaN/);
  }
  await idle();
  return { document, get, click, idle, calls };
}

test("package, synthetic render and install via the actual UI and Python API", { timeout: 60000 }, async (t) => {
  const { s, win, temp } = await packagedStudio(t);
  const { get, click, calls, document, idle } = await render(t, (name, args) => s.invoke(win, name, args));
  assert.ok(get("preset-grid").children.length > 0);
  assert.ok(get("model-catalog-tbody").children.length > 0);
  const csv = path.join(temp, "speech.csv");
  const workspace = path.join(temp, "studio");
  const addons = path.join(temp, "Interface", "AddOns");
  fs.mkdirSync(addons, { recursive: true });
  fs.writeFileSync(csv, [
    "source,quest,text,display_id,race,sex,name,type,id",
    "accept,123,The crown is in the $Z castle.,90,human,male,Greg,creature,12",
    "complete,123,Thank you for your service.,90,human,male,Greg,creature,12",
  ].join("\n"));
  get("init-project-root").value = workspace;
  await click("btn-init-project");
  get("corpus-source-path").value = csv;
  await click("btn-corpus-inspect");
  await click("btn-corpus-apply");
  assert.match(get("btn-seed-voices").textContent, /approve/i);
  await click("btn-seed-voices");
  await click("btn-assign-voices");
  await click("btn-prepare-text");
  assert.equal(get("utterances-tbody").children.length, 2);
  assert.match(get("utterances-tbody").textContent, /approved/);
  const flagged = document.querySelector("button[data-review]").closest("tr");
  assert.match(flagged.textContent, /needs_review/);
  flagged.querySelector("button[data-edit]").click();
  assert.equal(get("script-editor").open, true);
  assert.match(get("script-source").textContent, /\$Z/);
  get("script-text").value = "The crown is in the castle.";
  await click("btn-save-script");
  assert.equal(get("script-editor").open, false);
  assert.equal(get("script-text").value, "");
  const edited = document.querySelector("button[data-review]").closest("tr");
  assert.match(edited.textContent, /draft/);
  assert.match(edited.cells[2].textContent, /\$Z/);
  assert.equal(edited.cells[3].textContent, "The crown is in the castle.");
  edited.querySelector("button[data-review]").click();
  await idle();
  assert.equal(document.querySelector("button[data-review]"), null);
  get("cpu-workers").value = "4";
  await click("btn-build-queue");
  await click("btn-run-queue");
  assert.equal(JSON.parse(get("queue-log-box").textContent).status.counts_by_state.succeeded, 2);
  await click("btn-master-audio");
  await click("btn-run-qc");
  await click("btn-approve-qc");
  assert.match(get("qc-tbody").textContent, /approved/);
  for (const endpoint of ["/api/queue/run", "/api/audio/master", "/api/qc/run"]) {
    assert.equal(calls.find((c) => c.endpoint === endpoint).body.max_workers, 4);
  }
  await click("btn-build-export");
  assert.ok(get("export-build-id").value);
  await click("btn-package-export");
  get("export-addons-dir").value = addons;
  await click("btn-install-export");
  assert.ok(fs.readdirSync(addons).some((name) => name.startsWith("AI_VoiceOver")));
  const quit = once(s.app, "quit");
  s.app.quit();
  await quit;
});

test("a stale editor keeps the unsaved text, and cancel clears it", async (t) => {
  const row = {
    id: "utt1", latest_revision_id: "r1", revision_approval_status: "needs_review",
    effective_source_text: "Meet $P.", latest_spoken_text: "Meet $P.",
  };
  const { document, get, click, idle, calls } = await render(t, async (_name, req) => {
    if (req.endpoint === "/api/utterances/edit") {
      return { ok: false, status: 400, data: { error: "Script changed." } };
    }
    if (req.endpoint === "/api/text/prepare") {
      return { ok: true, data: { result: { prepared_count: 1 } } };
    }
    if (req.endpoint.startsWith("/api/utterances?")) {
      return { ok: true, data: { utterances: [row] } };
    }
    return { ok: true, data: {} };
  });
  await click("btn-prepare-text");
  document.querySelector("button[data-edit]").click();
  get("script-text").value = "   ";
  get("btn-save-script").click();
  await idle();
  assert.equal(calls.filter((r) => r.endpoint === "/api/utterances/edit").length, 0);
  get("script-text").value = "Meet the captain.";
  get("btn-save-script").click();
  await idle();
  const sent = calls.find((r) => r.endpoint === "/api/utterances/edit");
  assert.equal(sent.body.utterance_id, "utt1");
  assert.equal(sent.body.revision_id, "r1");
  assert.equal(get("script-editor").open, true);
  assert.match(get("script-edit-error").textContent, /Script changed/);
  assert.equal(get("script-text").value, "Meet the captain.");
  get("btn-cancel-script").click();
  assert.equal(get("script-editor").open, false);
  assert.equal(get("script-text").value, "");
});

function fakeApi(custom) {
  return async (_name, req) => {
    const payload = await custom(req);
    return { ok: true, status: 200, data: payload ?? {} };
  };
}

function loaded(projectId) {
  return { project: { project_id: projectId, name: projectId }, paths: { root: projectId } };
}

test("a workspace switch clears the old selection, consents and late responses", async (t) => {
  let resume;
  const delayed = new Promise((resolve) => { resume = resolve; });
  const { get, document, click, idle } = await render(t, fakeApi((req) => {
    if (req.endpoint === "/api/project/open") return loaded(req.body.project_root);
    if (req.endpoint === "/api/exports") return delayed;
  }));
  get("open-project-root").value = "first";
  await click("btn-open-project");
  get("use-local-glimmer").checked = true;
  get("use-local-asr").checked = true;
  get("recheck-qc").checked = true;
  get("allow-partial-export").checked = true;
  get("skip-progress").checked = true;
  get("corpus-source-path").value = "first.csv";
  get("export-addons-dir").value = "game-one";
  get("export-build-id").value = "old";
  get("utterances-tbody").textContent = "first project";
  document.querySelector('[data-view="export"]').click();
  get("open-project-root").value = "second";
  get("btn-open-project").click();
  await nextTurn();
  assert.equal(get("workspace-name").textContent, "second");
  resume({ exports: [{ id: "late" }] });
  await idle();
  assert.equal(get("use-local-glimmer").checked, false);
  assert.equal(get("use-local-asr").checked, false);
  assert.equal(get("recheck-qc").checked, false);
  assert.equal(get("allow-partial-export").checked, false);
  assert.equal(get("skip-progress").checked, false);
  assert.equal(get("corpus-source-path").value, "");
  assert.equal(get("export-addons-dir").value, "");
  assert.equal(get("export-build-id").value, "");
  assert.doesNotMatch(get("exports-box").textContent, /late/);
  assert.doesNotMatch(get("utterances-tbody").textContent, /first project/);
});

test("quest progress lines are left out of the queue only on request", async (t) => {
  const { get, click, calls } = await render(t, fakeApi((req) => {
    if (req.endpoint === "/api/project/open") return loaded(req.body.project_root);
    if (req.endpoint === "/api/queue/build") {
      return { report: { created: 5, skipped_progress: req.body.skip_progress ? 3 : 0 } };
    }
  }));
  get("open-project-root").value = "first";
  await click("btn-open-project");
  await click("btn-build-queue");
  assert.doesNotMatch(get("toast-container").textContent, /Left out/);
  get("skip-progress").checked = true;
  await click("btn-build-queue");
  assert.match(get("toast-container").textContent, /Left out 3 quest progress lines/);
  const builds = calls.filter((c) => c.endpoint === "/api/queue/build");
  assert.deepEqual(builds.map((c) => c.body.skip_progress), [false, true]);
});

test("cannot switch workspace during a pending mutation", async (t) => {
  let resume;
  const delayed = new Promise((resolve) => { resume = resolve; });
  const { get, click, idle } = await render(t, fakeApi((req) => {
    if (req.endpoint === "/api/project/open") return loaded(req.body.project_root);
    if (req.endpoint === "/api/queue/build") return delayed;
  }));
  get("open-project-root").value = "first";
  await click("btn-open-project");
  get("btn-build-queue").click();
  await nextTurn();
  assert.equal(get("btn-open-project").disabled, true);
  assert.equal(get("btn-init-project").disabled, true);
  resume({ report: { created: 1 } });
  await idle();
  assert.equal(get("btn-open-project").disabled, false);
});

test("review shows full scripts and approves only draft revisions on this page", async (t) => {
  const full = "Stars shine across the lake. ".repeat(9) + "The last word.";
  const rows = Array.from({ length: 102 }, (_, i) => ({
    id: String(i), latest_revision_id: "r" + i, latest_spoken_text: full,
    revision_approval_status: i === 100 ? "needs_review" : "draft",
  }));
  const { get, document, click, idle, calls } = await render(t, fakeApi((req) => {
    const url = new URL(req.endpoint, "http://localhost");
    if (url.pathname === "/api/project/open") return loaded("first");
    if (url.pathname === "/api/utterances") {
      const first = Number(url.searchParams.get("offset") || 0);
      return { utterances: rows.slice(first, first + Number(url.searchParams.get("limit"))) };
    }
    if (url.pathname === "/api/utterances/approve") return { approved_count: 1 };
  }));
  get("open-project-root").value = "first";
  await click("btn-open-project");
  document.querySelector('[data-view="scripts"]').click();
  await idle();
  assert.equal(get("utterances-tbody").children.length, 100);
  assert.ok(get("utterances-tbody").textContent.includes(full));
  await click("btn-scripts-next");
  assert.equal(get("utterances-tbody").children.length, 2);
  assert.ok(get("btn-scripts-next").disabled);
  await click("btn-approve-scripts");
  const approve = calls.find((c) => c.endpoint === "/api/utterances/approve");
  assert.deepEqual(Array.from(approve.body.revision_ids), ["r101"]);
  assert.ok(!approve.body.include_needs_review);
  document.querySelector('button[data-review="r100"]').click();
  await idle();
  const review = calls.filter((c) => c.endpoint === "/api/utterances/approve")[1];
  assert.deepEqual(Array.from(review.body.revision_ids), ["r100"]);
  assert.equal(review.body.include_needs_review, true);
  await click("btn-scripts-prev");
  assert.equal(get("utterances-tbody").children.length, 100);
});

test("Approve Passing requires an explicit choice to include warnings", async (t) => {
  const { get, click, calls } = await render(t, fakeApi(() => ({ result: { approved_count: 0 } })));
  await click("btn-approve-qc");
  const approvals = () => calls.filter((c) => c.endpoint === "/api/qc/approve-passing");
  assert.equal(approvals()[0].body.allow_warning, false);
  get("allow-warning-qc").checked = true;
  await click("btn-approve-qc");
  assert.equal(approvals()[1].body.allow_warning, true);
  assert.equal(get("allow-warning-qc").checked, false);
});

test("local recognition is opt-in and transcript text cannot create markup", async (t) => {
  const { get, click, calls } = await render(t, fakeApi((req) => {
    if (req.endpoint === "/api/qc/run") return { result: { evaluated: 1, passed: 1 } };
    if (req.endpoint === "/api/qc/results") return { results: [{
      id: "fixture", format: "mp3", qc_status: "passed", approval_status: "draft",
      qc_summary: {
        asr_mode: "transcription", asr_model_id: "fixture", wer: 0.02,
        transcript: "Meet <img src='fixture'> later",
      },
    }] };
  }));
  await click("btn-run-qc");
  get("use-local-asr").checked = true;
  get("recheck-qc").checked = true;
  await click("btn-run-qc");
  assert.equal(get("use-local-asr").checked, false);
  assert.equal(get("recheck-qc").checked, false);
  const qc = calls.filter((c) => c.endpoint === "/api/qc/run");
  assert.deepEqual(qc.map((c) => c.body.use_local_asr), [false, true]);
  assert.deepEqual(qc.map((c) => c.body.include_already_checked), [false, true]);
  assert.match(get("qc-tbody").textContent, /Transcribed · 2.0% WER/);
  assert.match(get("qc-tbody").textContent, /Meet <img/);
  assert.equal(get("qc-tbody").querySelector("img"), null);
});

test("conflicts and missing work can be reviewed through the actual API", { timeout: 60000 }, async (t) => {
  const { s, win, temp } = await packagedStudio(t);
  const { get, click, document, idle } = await render(t, (name, args) => s.invoke(win, name, args));
  const change = async (id, value) => {
    get(id).value = value;
    get(id).dispatchEvent(new (document.defaultView.Event)("change"));
    await idle();
  };
  get("init-project-root").value = path.join(temp, "studio");
  get("init-game-flavor").value = "tbc_anniversary";
  await click("btn-init-project");
  for (const [adapter, file] of [
    ["voiceover_csv", "voiceover_tbc_sample.csv"],
    ["cmangos_extract", "cmangos_tbc_extract_sample.json"],
  ]) {
    get("corpus-adapter").value = adapter;
    get("corpus-source-path").value = path.join(__dirname, "../../fixtures/tbc_slice", file);
    await click("btn-corpus-apply");
  }
  assert.equal(get("conflict-page").textContent, "1–2 of 2");
  const subname = () => Array.from(get("conflicts-tbody").rows).find((r) => /subname/.test(r.textContent));
  assert.match(subname().textContent, /Lampwright Orsuun/);
  assert.match(subname().cells[2].textContent, /Warden of Lenses/);
  assert.match(subname().cells[3].textContent, /Keeper of the Last Lamp/);
  subname().cells[3].querySelector("button").click();
  await idle();
  assert.equal(get("conflict-page").textContent, "1–1 of 1");
  assert.equal(subname(), undefined);

  const group = (label) => Array.from(get("gaps-tbody").rows).find((r) => r.cells[0].textContent === label);
  assert.equal(group("Umbral Shelf").cells[1].textContent, "6");
  assert.equal(group("Total").cells[1].textContent, "14");
  await change("gap-group", "npc");
  await change("gap-missing", "speaker");
  assert.equal(group("Total").cells[1].textContent, "1");
  get("gaps-tbody").querySelector("button[data-gap]").click();
  await idle();
  assert.equal(get("gap-lines").classList.contains("hidden"), false);
  assert.equal(get("gap-line-page").textContent, "1–1 of 1");
  assert.match(get("gap-lines-tbody").textContent, /quest:9204.*Ring twice/s);
  await change("gap-group", "zone");
  assert.equal(get("gap-lines").classList.contains("hidden"), true);
  assert.equal(document.querySelectorAll(".toast-error").length, 0);
  const quit = once(s.app, "quit");
  s.app.quit();
  await quit;
});

test("culture voices are previewed, added as drafts and reviewed by a named person", { timeout: 60000 }, async (t) => {
  const { s, win, temp } = await packagedStudio(t);
  const { get, click, calls, document } = await render(t, (name, args) => s.invoke(win, name, args));
  const csv = path.join(temp, "cultures.csv");
  fs.writeFileSync(csv, [
    "source,quest,text,race,sex,name,type,id",
    "accept,1,Aye.,dwarf,male,Smith,creature,12",
    "accept,2,Hm.,,,<b>Nobody</b>,creature,13",
  ].join("\n"));
  get("init-project-root").value = path.join(temp, "studio");
  await click("btn-init-project");
  get("corpus-source-path").value = csv;
  await click("btn-corpus-apply");
  document.querySelector('.nav-item[data-view="voices"]').click();
  await click("btn-preview-cultures");
  assert.match(get("culture-preview").textContent, /1 speakers with 1 lines/);
  assert.equal(get("culture-voice").options.length, 0);
  await click("btn-seed-cultures");
  const row = get("cultures-tbody").rows[0];
  assert.match(row.textContent, /Dwarf/);
  assert.match(row.cells[5].textContent, /not achievable with this engine/);
  assert.match(row.cells[6].textContent, /0 by ear/);
  assert.equal(document.querySelector("#cultures-missing b"), null);
  assert.match(get("cultures-missing").textContent, /Nobody/);

  get("btn-confirm-accent").click();
  assert.equal(calls.some((c) => c.endpoint === "/api/voices/accent"), false);
  document.querySelectorAll(".toast-error").forEach((el) => el.remove());
  get("culture-reviewer").value = "Kim";
  await click("btn-confirm-accent");
  await click("btn-approve-culture-voice");
  assert.match(get("cultures-tbody").rows[0].cells[6].textContent, /1 by ear/);
  assert.match(get("cultures-tbody").rows[0].cells[3].textContent, /^1 of/);
  get("culture-speaker").value = "classic_era:creature:12";
  await click("btn-explain-culture");
  assert.match(get("culture-explanation").textContent, /race 'dwarf'/);
  const quit = once(s.app, "quit");
  s.app.quit();
  await quit;
});

test("long review lists are paged and source text cannot create markup", async (t) => {
  const { get, document, click, idle, calls } = await render(t, fakeApi((req) => {
    const url = new URL(req.endpoint, "http://localhost");
    const offset = Number(url.searchParams.get("offset"));
    if (url.pathname === "/api/project/open") return loaded(req.body.project_root);
    if (url.pathname === "/api/corpus/conflicts") {
      const all = Array.from({ length: 51 }, (_, i) => ({
        id: "c" + i, field_name: "source_text", speaker_key: "npc", existing_source_id: "a",
        incoming_source_id: "b", existing_value: "<img src='x'>", incoming_value: null,
      }));
      return { conflicts: all.slice(offset, offset + 50), total: 51 };
    }
    if (url.pathname === "/api/corpus/gaps") {
      const missing = { voice: 0, script: 0, audio: 0, speaker: 0 };
      return { groups: [], group_count: 0, totals: { lines: 0, ready: 0, excluded: 0, missing } };
    }
  }));
  get("open-project-root").value = "first";
  await click("btn-open-project");
  document.querySelector('[data-view="corpus"]').click();
  await idle();
  assert.equal(get("conflicts-tbody").rows.length, 50);
  assert.equal(get("conflicts-tbody").querySelector("img"), null);
  await click("btn-conflicts-next");
  assert.equal(get("conflict-page").textContent, "51–51 of 51");
  assert.ok(get("btn-conflicts-next").disabled);
  get("conflicts-tbody").querySelector('button[data-source="b"]').click();
  await idle();
  const sent = calls.find((c) => c.endpoint === "/api/corpus/conflicts/resolve");
  assert.deepEqual({ ...sent.body }, { conflict_id: "c50", winning_source_id: "b" });
  get("open-project-root").value = "second";
  await click("btn-open-project");
  assert.equal(get("conflicts-tbody").rows.length, 0);
});

test("a recording limit divides the export and is cleared with the workspace", async (t) => {
  const { get, click, idle, calls } = await render(t, fakeApi((req) => {
    if (req.endpoint === "/api/project/open") return loaded(req.body.project_root);
    if (req.endpoint === "/api/export/build") {
      return { build: { build_id: "exp-1", exported_count: 9, missing_count: 0, unplayed_progress_count: 4, module_names: ["A_P01", "A_P02"] } };
    }
    if (req.endpoint === "/api/export/install") {
      return { receipt: { installed_paths: ["/AddOns/A_P01", "/AddOns/A_P02"] } };
    }
  }));
  const builds = () => calls.filter((c) => c.endpoint === "/api/export/build").map((c) => ({ ...c.body }));
  get("open-project-root").value = "first";
  await click("btn-open-project");
  await click("btn-build-export");
  get("module-clips").value = "0";
  get("btn-build-export").click();
  await idle();
  assert.match(get("toast-container").textContent, /whole number of recordings/);
  get("toast-container").replaceChildren();
  assert.deepEqual(builds(), [{ allow_partial: false }]);
  get("module-clips").value = "500";
  await click("btn-build-export");
  assert.deepEqual(builds()[1], { allow_partial: false, max_module_clips: 500 });
  assert.match(get("toast-container").textContent, /9 lines in 2 modules.* 4 quest progress lines left out/);
  get("export-addons-dir").value = "/AddOns";
  await click("btn-install-export");
  assert.match(get("toast-container").textContent, /A_P01, .*A_P02/);
  get("open-project-root").value = "second";
  await click("btn-open-project");
  assert.equal(get("module-clips").value, "");
});
