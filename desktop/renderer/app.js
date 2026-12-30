"use strict";

(function () {
  const api = window.wvrApi;
  const scriptPageSize = 100;
  const reviewPageSize = 50;
  const workspaceRoutes = new Set(["/api/project/open", "/api/project/init"]);

  const state = {
    currentView: "cookbook",
    cookbook: null,
    catalogFilter: "all",
    activeProject: null,
    reads: new Map(),
    writes: new Set(),
    scriptOffset: 0,
    scriptRows: new Map(),
    editing: null,
    conflictOffset: 0,
    gapOffset: 0,
    gapSelection: null,
    draftIds: [],
    activeJobId: null,
    jobPollTimer: null,
    pendingInstall: null,
  };

  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(value) {
    return String(value === null || value === undefined ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, variant = "info") {
    const container = $("toast-container");
    const el = document.createElement("div");
    const variants = new Set(["success", "error", "warning"]);
    el.className = variants.has(variant) ? `toast toast-${variant}` : "toast";
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 4500);
  }

  async function apiGet(endpoint) {
    const res = await api.get(endpoint);
    if (!res.ok) {
      throw new Error((res.data && res.data.error) || `Request failed (${res.status})`);
    }
    return res.data;
  }

  async function readView(endpoint) {
    // Drop obsolete replies after a workspace change or a more recent page request.
    const key = endpoint.split("?")[0];
    const request = apiGet(endpoint);
    state.reads.set(key, request);
    try {
      const result = await request;
      return state.reads.get(key) === request ? result : null;
    } catch (err) {
      if (state.reads.get(key) === request) throw err;
      return null;
    } finally {
      if (state.reads.get(key) === request) state.reads.delete(key);
    }
  }

  async function apiPost(endpoint, body = {}) {
    if (
      state.writes.has(endpoint) ||
      (state.writes.size && workspaceRoutes.has(endpoint)) ||
      [...state.writes].some((route) => workspaceRoutes.has(route))
    ) {
      throw new Error("Wait for the current operation to finish.");
    }
    state.writes.add(endpoint);
    $("btn-init-project").disabled = $("btn-open-project").disabled = true;
    try {
      const res = await api.post(endpoint, body);
      if (!res.ok) {
        throw new Error((res.data && res.data.error) || `Request failed (${res.status})`);
      }
      return res.data;
    } finally {
      state.writes.delete(endpoint);
      $("btn-init-project").disabled = $("btn-open-project").disabled = state.writes.size > 0;
    }
  }

  function fitBadgeClass(fitStatus) {
    switch (fitStatus) {
      case "recommended":
        return "pill-green";
      case "compatible":
        return "pill-amber";
      case "cpu_ready":
        return "pill-blue";
      case "needs_more_vram":
      case "insufficient_disk":
        return "pill-red";
      default:
        return "pill-muted";
    }
  }

  function switchView(viewName) {
    state.currentView = viewName;
    document.querySelectorAll(".view").forEach((el) => {
      el.classList.toggle("active", el.id === `view-${viewName}`);
    });
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });

    if (viewName === "cookbook") {
      refreshCookbook();
    } else if (viewName === "first-run") {
      refreshDoctor();
    } else if (viewName === "corpus" && state.activeProject) {
      refreshCorpus();
    } else if (viewName === "voices" && state.activeProject) {
      refreshVoices();
      refreshCultures();
    } else if (viewName === "scripts" && state.activeProject) {
      refreshUtterances();
    } else if (viewName === "queue" && state.activeProject) {
      refreshQueue();
    } else if (viewName === "quality" && state.activeProject) {
      refreshQcResults();
    } else if (viewName === "export" && state.activeProject) {
      refreshExports();
    }
  }

  function updateWorkspaceBanner(project, paths) {
    if (paths || state.activeProject?.project_id !== project?.project_id) {
      state.reads.clear();
      state.scriptOffset = 0;
      state.scriptRows.clear();
      closeScriptEditor();
      state.draftIds = [];
      state.conflictOffset = state.gapOffset = 0;
      closeGapLines();
      for (const id of [
        "use-local-glimmer", "allow-partial-export", "allow-warning-qc", "use-local-asr", "recheck-qc",
        "skip-progress"
      ]) {
        $(id).checked = false;
      }
      for (const id of ["export-build-id", "export-addons-dir", "corpus-source-path", "module-clips", "culture-speaker"]) {
        $(id).value = "";
      }
      for (const id of [
        "corpus-report-box", "voices-tbody", "utterances-tbody", "queue-kpi-grid",
        "queue-log-box", "qc-tbody", "exports-box", "script-page", "toast-container",
        "conflicts-tbody", "conflict-page", "gaps-tbody", "gap-page", "cultures-tbody",
        "cultures-missing", "culture-preview", "culture-explanation", "culture-voice", "culture-engine"
      ]) {
        $(id).replaceChildren();
      }
      for (const id of [
        "btn-approve-scripts", "btn-scripts-prev", "btn-scripts-next", "btn-conflicts-prev",
        "btn-conflicts-next", "btn-gaps-prev", "btn-gaps-next", "btn-seed-cultures"
      ]) {
        $(id).disabled = true;
      }
      state.cookbook = null;
      $("preset-grid").replaceChildren();
      $("model-catalog-tbody").replaceChildren();
      refreshCookbook();
    }
    state.activeProject = project || null;
    if (!project) {
      $("workspace-name").textContent = "No workspace open";
      $("workspace-meta").textContent = "Open or initialize in First Run";
      return;
    }
    $("workspace-name").textContent = project.name || project.project_id;
    $("workspace-meta").textContent = `${project.game_flavor} · ${project.locale} · ${project.default_tts_provider}`;
    if (paths && paths.root) {
      $("open-project-root").value = paths.root;
    }
  }

  // ---------------------------------------------------------------------------
  // Cookbook View & One-Click Hugging Face Provisioner
  // ---------------------------------------------------------------------------

  async function refreshCookbook() {
    try {
      const data = await readView("/api/cookbook");
      if (!data) return;
      state.cookbook = data;
      renderHardwareStrip(data);
      renderPresetCards(data);
      renderModelCatalog(data);
    } catch (err) {
      showToast(`Failed to load cookbook: ${err.message}`, "error");
    }
  }

  function renderHardwareStrip(data) {
    const hw = data.hardware || {};
    const gpuText = hw.cpu_only ? "CPU-Only Mode" : hw.gpu_name || "CUDA GPU";
    $("hw-gpu-name").textContent = gpuText;
    $("footer-gpu").textContent = hw.cpu_only
      ? "CPU-Only"
      : `${hw.gpu_name || "GPU"} (${hw.vram_total_gb || 0} GB)`;

    $("hw-vram").textContent = hw.cpu_only
      ? "0 GB (CPU/Mock)"
      : `${hw.vram_free_gb ?? "?"} GB / ${hw.vram_total_gb ?? "?"} GB`;
    $("hw-disk").textContent = `${hw.disk_free_gb ?? 0} GB free`;
    $("hw-ffmpeg").textContent = hw.ffmpeg_available ? "Ready" : "Missing in PATH";

    const activeState = data.active_state;
    $("hw-active-stack").textContent =
      (activeState && (activeState.active_preset_title || activeState.tts_recipe_id)) ||
      "None selected";

    const hfBadge = $("footer-hf-status");
    if (data.hf_token_configured) {
      hfBadge.textContent = data.hf_token_persistent ? "OS keyring" : "Configured";
      hfBadge.className = "pill pill-green";
    } else {
      hfBadge.textContent = "Not set";
      hfBadge.className = "pill pill-muted";
    }
  }

  function renderPresetCards(data) {
    const grid = $("preset-grid");
    const activePresetId = data.active_state && data.active_state.active_preset_id;
    const presets = data.presets || [];

    grid.innerHTML = presets
      .map((match) => {
        const preset = match.preset || {};
        const lic = match.license_summary || {};
        const isActive = activePresetId && activePresetId === match.id;
        const recipes = match.recipes || [];
        const modelChips = recipes
          .map((r) => `<span class="pill pill-muted">${escapeHtml(r.task.toUpperCase())}: ${escapeHtml(r.display_name)}</span>`)
          .join("");
        const licPillClass = lic.has_conditional_terms ? "pill-amber" : "pill-gold";
        const licBadges = (lic.licenses || [])
          .map((l) => `<span class="pill ${licPillClass}">${escapeHtml(l)}</span>`)
          .join("");

        const actionLabel = match.installed
          ? isActive
            ? "Active Stack"
            : "Activate Stack"
          : "One-Click Install & Activate";
        const actionType = match.installed ? "activate-preset" : "install-preset";
        const btnDisabled = isActive ? "disabled" : "";

        return `
          <article class="preset-card fit-${escapeHtml(match.fit_status)} ${isActive ? "is-active" : ""}">
            <div class="preset-top">
              <div>
                <div class="preset-title">${escapeHtml(match.title)}</div>
                <span class="pill ${fitBadgeClass(match.fit_status)}">${escapeHtml(match.badge_text)}</span>
              </div>
              ${match.installed ? '<span class="pill pill-green">Installed</span>' : ""}
            </div>
            <p class="preset-tagline">${escapeHtml(preset.tagline || "")}</p>
            <div class="preset-specs">
              <div><span class="muted">VRAM Min / Rec:</span> <strong>${escapeHtml(match.vram_required_gb)} / ${escapeHtml(match.vram_recommended_gb)} GB</strong></div>
              <div><span class="muted">Disk Est.:</span> <strong>${escapeHtml(match.estimated_disk_gb)} GB</strong></div>
              <div><span class="muted">Headroom:</span> <strong>${match.vram_headroom_gb >= 0 ? "+" : ""}${escapeHtml(match.vram_headroom_gb)} GB</strong></div>
              <div><span class="muted">Mastering:</span> <strong>${escapeHtml(preset.mastering_preset_id || "")}</strong></div>
            </div>
            <div class="chip-row">${modelChips}</div>
            <div class="chip-row">${licBadges}</div>
            <div class="muted">${escapeHtml(preset.recommended_for || "")}</div>
            <div class="preset-footer">
              <span class="muted">${escapeHtml(lic.summary_text || "")}</span>
              <button
                class="btn ${match.installed ? "btn-secondary" : "btn-primary"} btn-sm"
                data-action="${actionType}"
                data-preset-id="${escapeHtml(match.id)}"
                ${btnDisabled}
              >
                ${escapeHtml(actionLabel)}
              </button>
            </div>
          </article>
        `;
      })
      .join("");
  }

  function renderModelCatalog(data) {
    const tbody = $("model-catalog-tbody");
    const models = (data.models || []).filter((m) => {
      if (state.catalogFilter === "all") {
        return true;
      }
      return m.recipe && m.recipe.task === state.catalogFilter;
    });

    tbody.innerHTML = models
      .map((match) => {
        const r = match.recipe || {};
        return `
          <tr>
            <td>
              <strong>${escapeHtml(match.title)}</strong>
              <div class="muted">${escapeHtml(r.model_identifier || "")}</div>
            </td>
            <td><span class="pill pill-muted">${escapeHtml((r.task || "").toUpperCase())}</span></td>
            <td>${escapeHtml(match.vram_required_gb)} GB</td>
            <td>${escapeHtml(r.license_id || "")}</td>
            <td><span class="pill ${fitBadgeClass(match.fit_status)}">${escapeHtml(match.badge_text)}</span></td>
            <td>${match.installed ? '<span class="pill pill-green">Installed</span>' : '<span class="pill pill-muted">Not installed</span>'}</td>
            <td>
              <button
                class="btn btn-secondary btn-sm"
                data-action="install-model"
                data-recipe-id="${escapeHtml(match.id)}"
              >
                ${match.installed ? "Re-verify" : "Install"}
              </button>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  // ---------------------------------------------------------------------------
  // Mandatory License Confirmation Modal
  // ---------------------------------------------------------------------------

  function openLicenseModal(installSpec) {
    state.pendingInstall = installSpec;
    const lic = installSpec.licenseSummary || {};
    const recipes = installSpec.recipes || [];

    $("license-modal-title").textContent = `License Review — ${installSpec.title}`;
    const repoRows = recipes
      .map((r) => {
        const safeUrl = r.upstream_repo && r.upstream_repo.startsWith("https://") ? r.upstream_repo : null;
        const repoPart = safeUrl
          ? `<button class="link-btn" data-external-url="${escapeHtml(safeUrl)}">${escapeHtml(safeUrl)}</button>`
          : escapeHtml(r.upstream_repo || "");
        return `<div><strong>${escapeHtml(r.display_name)}</strong> (${escapeHtml(r.license_id)}) — ${repoPart}</div>`;
      })
      .join("");

    const licLinks = (lic.license_urls || [])
      .filter((u) => u && u.startsWith("https://"))
      .map((u) => `<button class="link-btn" data-external-url="${escapeHtml(u)}">${escapeHtml(u)}</button>`)
      .join(" · ");

    $("license-meta-box").innerHTML = `
      ${repoRows}
      <div><strong>Commercial Use:</strong> ${lic.commercial_allowed ? "Allowed (subject to upstream terms)" : "Restricted / Non-Commercial"}</div>
      ${licLinks ? `<div><strong>License URLs:</strong> ${licLinks}</div>` : ""}
    `;

    const warnings = lic.disclosure_messages || [];
    const warningsBox = $("license-warnings-box");
    if (warnings.length) {
      warningsBox.innerHTML = warnings.map((w) => `<div>• ${escapeHtml(w)}</div>`).join("");
      warningsBox.classList.remove("hidden");
    } else {
      warningsBox.classList.add("hidden");
    }

    const chkAccept = $("chk-license-accept");
    const chkRemote = $("chk-remote-code");
    const rowRemote = $("row-remote-code");
    chkAccept.checked = false;
    chkRemote.checked = false;
    rowRemote.classList.toggle("hidden", !lic.requires_remote_code);
    $("btn-confirm-license").disabled = true;
    $("license-modal").classList.remove("hidden");
  }

  function syncLicenseConfirmButton() {
    const requiresRemote =
      state.pendingInstall &&
      state.pendingInstall.licenseSummary &&
      state.pendingInstall.licenseSummary.requires_remote_code;
    const accepted = $("chk-license-accept").checked;
    const remoteOk = !requiresRemote || $("chk-remote-code").checked;
    $("btn-confirm-license").disabled = !(accepted && remoteOk);
  }

  function closeLicenseModal() {
    $("license-modal").classList.add("hidden");
    state.pendingInstall = null;
  }

  async function confirmAndStartProvisioning() {
    if (!state.pendingInstall) {
      return;
    }
    const spec = state.pendingInstall;
    const payload = {
      license_accepted: $("chk-license-accept").checked,
      remote_code_acknowledged: $("chk-remote-code").checked,
      activate: true,
    };
    if (spec.presetId) {
      payload.preset_id = spec.presetId;
    } else if (spec.recipeId) {
      payload.recipe_id = spec.recipeId;
    }
    closeLicenseModal();

    try {
      const res = await apiPost("/api/cookbook/install", payload);
      startJobPolling(res.job_id, spec.title);
      showToast(`Started provisioning ${spec.title}`, "info");
    } catch (err) {
      showToast(`Provisioning failed: ${err.message}`, "error");
    }
  }

  function startJobPolling(jobId, title) {
    state.activeJobId = jobId;
    const panel = $("active-job-panel");
    panel.classList.remove("hidden");
    $("job-title").textContent = `Provisioning ${title}`;
    $("job-subtitle").textContent = "Connecting to Hugging Face Hub…";
    $("job-progress-bar").style.width = "0%";
    $("job-percent-meta").textContent = "0%";

    if (state.jobPollTimer) {
      clearInterval(state.jobPollTimer);
    }
    state.jobPollTimer = setInterval(async () => {
      try {
        const res = await apiGet(`/api/cookbook/jobs/${encodeURIComponent(jobId)}`);
        if (state.activeJobId !== jobId) return;
        const job = res.job || {};
        const prog = job.progress || {};
        const pct = Number(prog.percent || 0);
        $("job-progress-bar").style.width = `${Math.min(100, Math.max(0, pct))}%`;
        $("job-percent-meta").textContent = `${pct.toFixed(1)}%`;
        $("job-file-meta").textContent = `${prog.files_done || 0} / ${prog.files_total || 0} files`;
        $("job-subtitle").textContent = `${job.status}: ${prog.current_file || prog.status || ""}`;

        if (["completed", "failed", "cancelled"].includes(job.status)) {
          clearInterval(state.jobPollTimer);
          state.jobPollTimer = null;
          state.activeJobId = null;
          if (job.status === "completed") {
            const result = job.result || {};
            if (result.project && result.project.project_id === state.activeProject?.project_id) {
              updateWorkspaceBanner(result.project, null);
            }
            const setup = (result.results || []).find((item) => item.external_runtime_note);
            if (setup) {
              showToast(setup.external_runtime_note, "info");
            } else if (result.activation_skipped) {
              showToast(`Installed ${title}. ${result.activation_skipped}.`, "info");
            } else {
              showToast(`Provisioned ${title} successfully!`, "success");
            }
            setTimeout(() => {
              if (!state.activeJobId) panel.classList.add("hidden");
            }, 2500);
          } else if (job.status === "cancelled") {
            showToast(`Provisioning cancelled for ${title}.`, "info");
            panel.classList.add("hidden");
          } else {
            showToast(`Provisioning failed: ${job.error || "Unknown error"}`, "error");
          }
          refreshCookbook();
        }
      } catch (err) {
        if (state.activeJobId !== jobId) return;
        clearInterval(state.jobPollTimer);
        state.jobPollTimer = null;
        showToast(`Lost progress stream: ${err.message}`, "error");
      }
    }, 350);
  }

  async function cancelActiveJob() {
    if (!state.activeJobId) {
      return;
    }
    try {
      await apiPost(`/api/cookbook/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, {});
      showToast("Cancellation requested…", "info");
    } catch (err) {
      showToast(`Cancel failed: ${err.message}`, "error");
    }
  }

  async function activatePreset(presetId) {
    try {
      const res = await apiPost("/api/cookbook/activate", { preset_id: presetId });
      if (res.project && res.project.project_id === state.activeProject?.project_id) {
        updateWorkspaceBanner(res.project, null);
      }
      showToast(`Activated cookbook stack: ${presetId}`, "success");
      refreshCookbook();
    } catch (err) {
      showToast(`Activate failed: ${err.message}`, "error");
    }
  }

  // ---------------------------------------------------------------------------
  // Hugging Face Token Modal
  // ---------------------------------------------------------------------------

  function openHfModal() {
    $("input-hf-token").value = "";
    $("hf-token-modal").classList.remove("hidden");
  }

  function closeHfModal() {
    $("input-hf-token").value = "";
    $("hf-token-modal").classList.add("hidden");
  }

  async function saveHfToken() {
    const token = $("input-hf-token").value.trim();
    if (!token) {
      showToast("Enter a Hugging Face token first.", "error");
      return;
    }
    try {
      const result = await apiPost("/api/cookbook/hf-token", { token });
      closeHfModal();
      showToast(
        result.persistent ? "Token saved in your OS keyring." : "Token set for this session.",
        "success"
      );
      refreshCookbook();
    } catch (err) {
      showToast(`Failed to save token: ${err.message}`, "error");
    }
  }

  async function clearHfToken() {
    try {
      await apiPost("/api/cookbook/hf-token", { clear: true });
      closeHfModal();
      showToast("Cleared Hugging Face token from SecretStore.", "info");
      refreshCookbook();
    } catch (err) {
      showToast(`Failed to clear token: ${err.message}`, "error");
    }
  }

  // ---------------------------------------------------------------------------
  // Studio Views 1-7
  // ---------------------------------------------------------------------------

  async function refreshDoctor() {
    try {
      const res = await readView("/api/doctor");
      if (!res) return;
      $("doctor-report-box").textContent = JSON.stringify(res.doctor, null, 2);
      const list = $("wow-candidates-list");
      const candidates = (res.doctor && res.doctor.wow_install_candidates) || [];
      if (!candidates.length) {
        list.innerHTML = '<li class="muted">No WoW installations auto-detected.</li>';
      } else {
        list.innerHTML = candidates.map((p) => `<li>${escapeHtml(p)}</li>`).join("");
      }
    } catch (err) {
      showToast(`Doctor failed: ${err.message}`, "error");
    }
  }

  async function initProject() {
    const projectRoot = $("init-project-root").value.trim();
    if (!projectRoot) {
      showToast("Choose a workspace folder first.", "error");
      return;
    }
    try {
      const res = await apiPost("/api/project/init", {
        project_root: projectRoot,
        name: $("init-project-name").value.trim() || "Azeroth Voice Pack",
        game_flavor: $("init-game-flavor").value,
        locale: $("init-locale").value.trim() || "enUS",
        dynamic_var_policy: $("init-policy").value,
      });
      updateWorkspaceBanner(res.project, res.paths);
      showToast(`Initialized workspace: ${res.project.name}`, "success");
    } catch (err) {
      showToast(`Init workspace failed: ${err.message}`, "error");
    }
  }

  async function openProject() {
    const projectRoot = $("open-project-root").value.trim();
    if (!projectRoot) {
      showToast("Choose an existing workspace folder first.", "error");
      return;
    }
    try {
      const res = await apiPost("/api/project/open", { project_root: projectRoot });
      updateWorkspaceBanner(res.project, res.paths);
      showToast(`Opened workspace: ${res.project.name}`, "success");
    } catch (err) {
      showToast(`Open workspace failed: ${err.message}`, "error");
    }
  }

  function showPager(name, offset, count, total) {
    $(`btn-${name}s-prev`).disabled = offset === 0;
    $(`btn-${name}s-next`).disabled = offset + count >= total;
    $(`${name}-page`).textContent = count ? `${offset + 1}–${offset + count} of ${total}` : "0";
  }

  async function refreshConflicts(offset = state.conflictOffset) {
    try {
      const res = await readView(
        `/api/corpus/conflicts?limit=${reviewPageSize}&offset=${offset}`
      );
      if (!res) return;
      if (!res.conflicts.length && offset) {
        return refreshConflicts(Math.max(0, offset - reviewPageSize));
      }
      state.conflictOffset = offset;
      showPager("conflict", offset, res.conflicts.length, res.total);
      const choice = (row, side) => `
        <td>${escapeHtml(row[`${side}_value`] ?? "—")}
          <div class="muted">${escapeHtml(row[`${side}_source_name`] || row[`${side}_source_id`])}</div>
          <button class="btn btn-secondary btn-sm" data-conflict="${escapeHtml(row.id)}"
            data-source="${escapeHtml(row[`${side}_source_id`])}">Use this</button></td>`;
      $("conflicts-tbody").innerHTML = res.conflicts.map((row) => `
        <tr>
          <td>${escapeHtml(row.npc_name || row.speaker_key)}
            <div class="muted">${escapeHtml(row.source_identifier || row.speaker_key)}</div></td>
          <td>${escapeHtml(row.content_type || row.field_name)}</td>
          ${choice(row, "existing")}${choice(row, "incoming")}
        </tr>`).join("") || '<tr><td colspan="4" class="muted">No open conflicts.</td></tr>';
    } catch (err) {
      showToast(`Load conflicts failed: ${err.message}`, "error");
    }
  }

  async function resolveConflict(button) {
    const row = button.closest("tr");
    const buttons = row.querySelectorAll("button");
    buttons.forEach((b) => { b.disabled = true; });
    try {
      await apiPost("/api/corpus/conflicts/resolve", {
        conflict_id: button.dataset.conflict, winning_source_id: button.dataset.source,
      });
      showToast("Conflict resolved.", "success");
      await refreshCorpus();
    } catch (err) {
      buttons.forEach((b) => { b.disabled = false; });
      showToast(`Resolve failed: ${err.message}`, "error");
    }
  }

  function gapQuery(filters, offset) {
    const query = new URLSearchParams({ ...filters, limit: reviewPageSize, offset });
    if ($("gap-missing").value) query.set("missing", $("gap-missing").value);
    return query;
  }

  async function refreshGaps(offset = 0) {
    closeGapLines();
    const group = $("gap-group").value;
    try {
      const res = await readView(`/api/corpus/gaps?${gapQuery({ group_by: group }, offset)}`);
      if (!res) return;
      state.gapOffset = offset;
      showPager("gap", offset, res.groups.length, res.group_count);
      const counts = (row) => [
        row.lines, row.ready, row.excluded, row.missing.voice, row.missing.script,
        row.missing.audio, row.missing.speaker,
      ].map((n) => `<td>${escapeHtml(n)}</td>`).join("");
      const rows = res.groups.map((row) => `
        <tr><td>${escapeHtml(row.label)}</td>${counts(row)}
          <td><button class="btn btn-secondary btn-sm" data-gap="${escapeHtml(row.key)}"
            data-label="${escapeHtml(row.label)}">Show lines</button></td></tr>`).join("");
      $("gaps-tbody").innerHTML = rows
        ? `${rows}<tr><td><strong>Total</strong></td>${counts(res.totals)}<td></td></tr>`
        : '<tr><td colspan="9" class="muted">No matching lines.</td></tr>';
    } catch (err) {
      showToast(`Load missing work failed: ${err.message}`, "error");
    }
  }

  function closeGapLines() {
    state.gapSelection = null;
    $("gap-lines").classList.add("hidden");
    $("gap-lines-tbody").replaceChildren();
  }

  async function showGapLines(offset = 0) {
    const selected = state.gapSelection;
    if (!selected) return;
    const field = { zone: "zone", npc: "speaker_key", type: "content_type", source: "source_id" };
    const filters = { [field[$("gap-group").value]]: selected.key };
    try {
      const res = await readView(`/api/corpus/gaps/lines?${gapQuery(filters, offset)}`);
      if (!res || state.gapSelection !== selected) return;
      selected.offset = offset;
      showPager("gap-line", offset, res.lines.length, res.total);
      $("gap-lines-title").textContent = selected.label;
      $("gap-lines-tbody").innerHTML = res.lines.map((row) => `
        <tr>
          <td>${escapeHtml(row.npc_name || row.speaker_key)}</td>
          <td>${escapeHtml(row.content_type)} <span class="muted">${escapeHtml(row.source_identifier)}</span></td>
          <td>${escapeHtml(row.source_text)}</td>
          <td>${escapeHtml(row.missing.join(", "))}</td>
        </tr>`).join("") || '<tr><td colspan="4" class="muted">Nothing is missing here.</td></tr>';
      $("gap-lines").classList.remove("hidden");
    } catch (err) {
      showToast(`Load lines failed: ${err.message}`, "error");
    }
  }

  async function refreshCorpus() {
    refreshConflicts();
    refreshGaps();
    try {
      const res = await readView("/api/corpus/coverage");
      if (!res) return;
      $("corpus-report-box").textContent = JSON.stringify(res, null, 2);
    } catch (err) {
      $("corpus-report-box").textContent = err.message;
    }
  }

  async function runCorpusAction(endpoint) {
    const sourcePath = $("corpus-source-path").value.trim();
    if (!sourcePath) {
      showToast("Select a corpus source file first.", "error");
      return;
    }
    try {
      const res = await apiPost(endpoint, {
        adapter_id: $("corpus-adapter").value,
        source_path: sourcePath,
      });
      $("corpus-report-box").textContent = JSON.stringify(res.report, null, 2);
      if (endpoint.endsWith("apply")) {
        refreshConflicts();
        refreshGaps();
      }
      showToast(endpoint.endsWith("inspect") ? "Inspect complete." : "Corpus applied!", "success");
    } catch (err) {
      showToast(`Corpus action failed: ${err.message}`, "error");
    }
  }

  async function refreshVoices() {
    try {
      const res = await readView("/api/voices/profiles");
      if (!res) return;
      const tbody = $("voices-tbody");
      const profiles = res.profiles || [];
      if (!profiles.length) {
        tbody.innerHTML = '<tr><td colspan="6" class="muted">No voice profiles yet. Click Seed Fantasy Archetypes.</td></tr>';
        return;
      }
      tbody.innerHTML = profiles
        .map(
          (p) => `
          <tr>
            <td><strong>${escapeHtml(p.display_name)}</strong></td>
            <td>${escapeHtml(p.slug)}</td>
            <td>${escapeHtml(p.archetype_id || "—")}</td>
            <td>${escapeHtml(p.provider_id || "")}</td>
            <td>${escapeHtml(p.creation_method || "")}</td>
            <td><span class="pill pill-green">${escapeHtml(p.status || "")}</span></td>
          </tr>
        `
        )
        .join("");
    } catch (err) {
      showToast(`Load voices failed: ${err.message}`, "error");
    }
  }

  function accentText(support) {
    return `${support.achievable ? "" : "Accent not achievable with this engine: "}${support.explanation}`;
  }

  async function refreshCultures() {
    try {
      const res = await readView("/api/voices/cultures");
      if (!res) return;
      const { cultures, without_culture: missing, engine_id: engine, engine_note: note } = res.overview;
      const shown = cultures.filter((c) => c.npcs || c.voices_created);
      $("culture-engine").textContent = `Speech engine: ${engine}. ${note}`;
      $("cultures-tbody").innerHTML = shown
        .map((c) => {
          const checks = c.accent_checks;
          const wrong = c.accent_mismatches ? `, ${Number(c.accent_mismatches)} wrong` : "";
          return `
          <tr>
            <td title="${escapeHtml(c.evidence_note)}"><strong>${escapeHtml(c.name)}</strong><br><span class="muted">${escapeHtml(c.accent)}</span></td>
            <td>${Number(c.npcs)}</td>
            <td>${Number(c.lines)}</td>
            <td>${Number(c.voices_approved)} of ${c.voices.length}</td>
            <td>${Number(c.lines_without_approved_voice)}</td>
            <td><span class="pill ${c.accent_support.achievable ? "pill-muted" : "pill-red"}">${escapeHtml(accentText(c.accent_support))}</span></td>
            <td>${Number(checks.confirmed_by_ear || 0)} by ear, ${Number(checks.measured || 0)} measured${wrong}, ${Number(checks.unverified || 0)} unverified</td>
          </tr>`;
        })
        .join("") || '<tr><td colspan="7" class="muted">No speakers with a known culture yet.</td></tr>';
      $("cultures-missing").innerHTML = missing
        .map((group) => {
          const names = group.examples.slice(0, 5).map((e) => e.name).join(", ");
          return `<li>${Number(group.speakers)} speakers, ${Number(group.lines)} lines: ${escapeHtml(group.explanation)}${names ? ` (${escapeHtml(names)})` : ""}</li>`;
        })
        .join("") || '<li class="muted">None.</li>';
      const selected = $("culture-voice").value;
      $("culture-voice").replaceChildren(
        ...shown.flatMap((c) => c.voices.filter((v) => v.profile_id).map((v) => {
          const option = document.createElement("option");
          option.value = v.slug;
          option.dataset.profileId = v.profile_id;
          option.textContent = `${c.name}: ${v.name} (${v.status}, accent ${v.accent.status.replaceAll("_", " ")})`;
          option.selected = v.slug === selected;
          return option;
        }))
      );
    } catch (err) {
      showToast(`Load speech cultures failed: ${err.message}`, "error");
    }
  }

  async function reviewCultureVoice(endpoint, payload, message) {
    const option = $("culture-voice").selectedOptions[0];
    const reviewer = $("culture-reviewer").value.trim();
    if (!option || !reviewer) {
      showToast("Choose a voice and enter your name.", "error");
      return;
    }
    try {
      await apiPost(endpoint, payload(option, reviewer));
      showToast(message, "success");
      refreshVoices();
      refreshCultures();
    } catch (err) {
      showToast(`Review failed: ${err.message}`, "error");
    }
  }

  async function refreshUtterances(offset = state.scriptOffset) {
    state.draftIds = [];
    state.scriptRows.clear();
    $("btn-approve-scripts").disabled = true;
    const tbody = $("utterances-tbody");
    tbody.replaceChildren();
    try {
      const res = await readView(`/api/utterances?limit=${scriptPageSize + 1}&offset=${offset}`);
      if (!res) return;
      const rows = res.utterances.slice(0, scriptPageSize);
      if (!rows.length && offset) return refreshUtterances(0);
      state.scriptOffset = offset;
      $("btn-scripts-prev").disabled = offset === 0;
      $("btn-scripts-next").disabled = res.utterances.length <= scriptPageSize;
      $("script-page").textContent = rows.length ? `${offset + 1}–${offset + rows.length}` : "0";
      if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="5" class="muted">No utterances imported yet.</td></tr>';
        return;
      }
      for (const row of rows) {
        if (row.latest_revision_id && row.dynamic_var_status !== "excluded_dynamic") {
          state.scriptRows.set(row.latest_revision_id, row);
        }
      }
      state.draftIds = rows.filter((u) =>
        u.latest_revision_id && u.revision_approval_status === "draft" &&
        u.dynamic_var_status !== "excluded_dynamic"
      ).map((u) => u.latest_revision_id);
      $("btn-approve-scripts").disabled = !state.draftIds.length;
      tbody.innerHTML = rows
        .map((u) => {
          const canEdit = state.scriptRows.has(u.latest_revision_id);
          const canReview = canEdit && ["draft", "needs_review"].includes(u.revision_approval_status);
          const edit = canEdit
            ? `<button class="btn btn-secondary btn-sm" data-edit="${escapeHtml(u.latest_revision_id)}">Edit</button>`
            : "";
          const button = canReview
            ? `<button class="btn btn-secondary btn-sm" data-review="${escapeHtml(u.latest_revision_id)}">Approve this revision</button>`
            : "";
          return `
          <tr>
            <td>${escapeHtml(u.npc_name || u.speaker_key)}</td>
            <td><span class="pill pill-muted">${escapeHtml(u.content_type)}</span></td>
            <td>${escapeHtml(u.effective_source_text || u.source_text || "")}</td>
            <td>${escapeHtml(u.latest_spoken_text || "—")}</td>
            <td><span class="pill pill-blue">${escapeHtml(u.dynamic_var_status === "excluded_dynamic" ? "excluded" : u.revision_approval_status || "unprepared")}</span><div class="button-row">${edit}${button}</div></td>
          </tr>`;
        })
        .join("");
    } catch (err) {
      showToast(`Load utterances failed: ${err.message}`, "error");
    }
  }

  function openScriptEditor(id) {
    const row = state.scriptRows.get(id);
    if (!row) return;
    state.editing = row;
    $("script-source").textContent = row.effective_source_text || row.source_text || "";
    $("script-text").value = row.latest_spoken_text || "";
    $("script-edit-error").textContent = "";
    $("script-editor").showModal();
  }

  function closeScriptEditor() {
    state.editing = null;
    if ($("script-editor").open) $("script-editor").close();
    $("script-source").textContent = $("script-text").value = $("script-edit-error").textContent = "";
  }

  async function saveScriptDraft() {
    const row = state.editing;
    if (!row) return;
    const spoken = $("script-text").value.trim();
    if (!spoken || spoken === row.latest_spoken_text) {
      $("script-edit-error").textContent = "Enter revised spoken text before saving.";
      return;
    }
    const controls = [$("btn-save-script"), $("btn-cancel-script"), $("script-text")];
    controls.forEach((c) => { c.disabled = true; });
    try {
      const saved = await apiPost("/api/utterances/edit", {
        utterance_id: row.id, revision_id: row.latest_revision_id, spoken_text: spoken,
      });
      closeScriptEditor();
      showToast(saved.approval_status === "needs_review"
        ? "Draft saved. Check the remaining placeholders."
        : "Draft saved for review.", "success");
      await refreshUtterances();
    } catch (err) {
      $("script-edit-error").textContent = err.message;
    } finally {
      controls.forEach((c) => { c.disabled = false; });
    }
  }

  async function approveScripts(ids, includeNeedsReview = false) {
    if (!ids.length) return;
    try {
      const res = await apiPost("/api/utterances/approve", {
        reviewed_by: "studio-user", revision_ids: ids, include_needs_review: includeNeedsReview,
      });
      const stale = res.approved_count !== ids.length;
      showToast(
        stale ? "The selection changed. Review the refreshed revisions."
          : `Approved ${res.approved_count} revisions.`,
        stale ? "warning" : "success"
      );
      refreshUtterances();
    } catch (err) {
      showToast(`Approve failed: ${err.message}`, "error");
    }
  }

  function cpuWorkerOptions() {
    const value = $("cpu-workers").value;
    return value ? { max_workers: Number(value) } : {};
  }

  async function refreshQueue() {
    try {
      const res = await readView("/api/queue/status");
      if (!res) return;
      const st = res.status || {};
      const byState = st.counts_by_state || {};
      const keys = ["total", "pending", "running", "succeeded", "approved", "failed", "cancelled"];
      $("queue-kpi-grid").innerHTML = keys
        .map((k) => {
          const val = k === "total" ? (st.total ?? 0) : (byState[k] ?? 0);
          return `
          <div class="kpi-card">
            <div class="kpi-num">${escapeHtml(val)}</div>
            <div class="kpi-label">${escapeHtml(k)}</div>
          </div>
        `;
        })
        .join("");
      $("queue-log-box").textContent = JSON.stringify(res, null, 2);
    } catch (err) {
      $("queue-log-box").textContent = err.message;
    }
  }

  async function refreshQcResults() {
    try {
      const res = await readView("/api/qc/results");
      if (!res) return;
      const tbody = $("qc-tbody");
      const rows = res.results || [];
      if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="6" class="muted">No delivery artifacts mastered yet.</td></tr>';
        return;
      }
      tbody.innerHTML = rows
        .map(
          (a) => `
          <tr>
            <td>${escapeHtml(a.id)}</td>
            <td>${escapeHtml(a.format)}</td>
            <td>${escapeHtml(a.duration_ms ?? "—")}${a.qc_summary?.tempo ? `<br><small>Slowed to ${Math.round(a.qc_summary.tempo * 100)}%</small>` : ""}</td>
            <td><span class="pill ${a.qc_status === "passed" ? "pill-green" : a.qc_status === "failed" ? "pill-red" : "pill-amber"}">${escapeHtml(a.qc_status)}</span></td>
            <td>${a.qc_status === "pending" ? "Pending" : renderTranscript(a.qc_summary)}</td>
            <td><span class="pill pill-blue">${escapeHtml(a.approval_status)}</span></td>
          </tr>
        `
        )
        .join("");
    } catch (err) {
      showToast(`Load QC failed: ${err.message}`, "error");
    }
  }

  function renderTranscript(summary) {
    if (summary?.wer == null) return "Signal only";
    const mode = summary.asr_mode === "transcription" ? "Transcribed"
      : summary.asr_mode === "simulated" ? "Simulated" : "Unverified";
    return `<details><summary>${mode} · ${(summary.wer * 100).toFixed(1)}% WER</summary>
      <p>${escapeHtml(summary.transcript || "Empty transcript")}</p>
      <small>${escapeHtml(summary.asr_model_id || "")}</small></details>`;
  }

  async function refreshExports() {
    try {
      const res = await readView("/api/exports");
      if (!res) return;
      $("exports-box").textContent = JSON.stringify(res.exports || [], null, 2);
      if (res.exports && res.exports.length && !$("export-build-id").value) {
        $("export-build-id").value = res.exports[0].id;
      }
    } catch (err) {
      $("exports-box").textContent = err.message;
    }
  }

  // ---------------------------------------------------------------------------
  // Wire Event Listeners
  // ---------------------------------------------------------------------------

  function bindEvents() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });
    $("btn-jump-workspace").addEventListener("click", () => switchView("first-run"));

    // Cookbook controls
    $("btn-refresh-cookbook").addEventListener("click", refreshCookbook);
    $("btn-open-hf-modal").addEventListener("click", openHfModal);
    $("btn-cancel-job").addEventListener("click", cancelActiveJob);

    $("catalog-filter-tabs").addEventListener("click", (evt) => {
      const btn = evt.target.closest(".tab-btn");
      if (!btn) {
        return;
      }
      state.catalogFilter = btn.dataset.task || "all";
      document.querySelectorAll("#catalog-filter-tabs .tab-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      if (state.cookbook) {
        renderModelCatalog(state.cookbook);
      }
    });

    // Delegated preset / model install & activate clicks
    $("view-cookbook").addEventListener("click", (evt) => {
      const btn = evt.target.closest("button[data-action]");
      if (!btn || !state.cookbook) {
        return;
      }
      const action = btn.dataset.action;
      if (action === "install-preset") {
        const match = (state.cookbook.presets || []).find((p) => p.id === btn.dataset.presetId);
        if (match) {
          openLicenseModal({
            presetId: match.id,
            title: match.title,
            licenseSummary: match.license_summary,
            recipes: match.recipes,
          });
        }
      } else if (action === "activate-preset") {
        activatePreset(btn.dataset.presetId);
      } else if (action === "install-model") {
        const match = (state.cookbook.models || []).find((m) => m.id === btn.dataset.recipeId);
        if (match) {
          openLicenseModal({
            recipeId: match.id,
            title: match.title,
            licenseSummary: match.license_summary,
            recipes: match.recipes,
          });
        }
      }
    });

    // License Modal
    $("chk-license-accept").addEventListener("change", syncLicenseConfirmButton);
    $("chk-remote-code").addEventListener("change", syncLicenseConfirmButton);
    $("btn-close-license-modal").addEventListener("click", closeLicenseModal);
    $("btn-cancel-license").addEventListener("click", closeLicenseModal);
    $("btn-confirm-license").addEventListener("click", confirmAndStartProvisioning);
    $("license-modal").addEventListener("click", (evt) => {
      const linkBtn = evt.target.closest("button[data-external-url]");
      if (linkBtn) {
        api.openExternal(linkBtn.dataset.externalUrl).catch((err) => {
          showToast(err.message, "error");
        });
      }
    });

    // HF Token Modal
    $("btn-close-hf-modal").addEventListener("click", closeHfModal);
    $("btn-cancel-hf-modal").addEventListener("click", closeHfModal);
    $("btn-save-hf-token").addEventListener("click", saveHfToken);
    $("btn-clear-hf-token").addEventListener("click", clearHfToken);

    // First Run & Doctor
    $("btn-refresh-doctor").addEventListener("click", refreshDoctor);
    $("btn-pick-init-dir").addEventListener("click", async () => {
      const picked = await api.pickDirectory({ title: "Select New Workspace Folder" });
      if (picked) {
        $("init-project-root").value = picked;
      }
    });
    $("btn-pick-open-dir").addEventListener("click", async () => {
      const picked = await api.pickDirectory({ title: "Open Existing Workspace Folder" });
      if (picked) {
        $("open-project-root").value = picked;
      }
    });
    $("btn-init-project").addEventListener("click", initProject);
    $("btn-open-project").addEventListener("click", openProject);

    // Corpus
    $("btn-refresh-corpus").addEventListener("click", refreshCorpus);
    $("btn-pick-corpus-file").addEventListener("click", async () => {
      const picked = await api.pickFile({ title: "Select Corpus Snapshot" });
      if (picked) {
        $("corpus-source-path").value = picked;
      }
    });
    $("btn-corpus-inspect").addEventListener("click", () => runCorpusAction("/api/corpus/inspect"));
    $("btn-corpus-apply").addEventListener("click", () => runCorpusAction("/api/corpus/apply"));
    $("conflicts-tbody").addEventListener("click", (event) => {
      const button = event.target.closest("button[data-conflict]");
      if (button) resolveConflict(button);
    });
    $("btn-conflicts-prev").addEventListener("click", () => {
      refreshConflicts(Math.max(0, state.conflictOffset - reviewPageSize));
    });
    $("btn-conflicts-next").addEventListener("click", () => {
      refreshConflicts(state.conflictOffset + reviewPageSize);
    });
    $("gap-group").addEventListener("change", () => refreshGaps());
    $("gap-missing").addEventListener("change", () => refreshGaps());
    $("btn-gaps-prev").addEventListener("click", () => {
      refreshGaps(Math.max(0, state.gapOffset - reviewPageSize));
    });
    $("btn-gaps-next").addEventListener("click", () => refreshGaps(state.gapOffset + reviewPageSize));
    $("gaps-tbody").addEventListener("click", (event) => {
      const button = event.target.closest("button[data-gap]");
      if (!button) return;
      state.gapSelection = { key: button.dataset.gap, label: button.dataset.label, offset: 0 };
      showGapLines();
    });
    $("btn-gap-lines-prev").addEventListener("click", () => {
      showGapLines(Math.max(0, state.gapSelection.offset - reviewPageSize));
    });
    $("btn-gap-lines-next").addEventListener("click", () => {
      showGapLines(state.gapSelection.offset + reviewPageSize);
    });

    // Voices
    $("btn-seed-voices").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/voices/seed", { auto_approve: true });
        showToast(`Seeded ${res.seeded_count} fantasy voice profiles.`, "success");
        refreshVoices();
      } catch (err) {
        showToast(`Seed failed: ${err.message}`, "error");
      }
    });
    $("btn-assign-voices").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/voices/assign", {});
        showToast(`Resolved voices for ${res.assigned_count} NPCs.`, "success");
        refreshVoices();
      } catch (err) {
        showToast(`Assign failed: ${err.message}`, "error");
      }
    });
    $("btn-preview-cultures").addEventListener("click", async () => {
      const project = state.activeProject;
      try {
        const { report } = await apiPost("/api/voices/cultures/seed", { preview: true, used_only: true });
        if (project !== state.activeProject) return;
        $("culture-preview").textContent =
          `This adds ${report.created.length} draft voices. ${report.speakers_changed} speakers with ` +
          `${report.lines_changed} lines get another voice, ${report.lines_waiting_for_approval} of these ` +
          `lines then wait for its approval, and ${report.jobs_cancelled} render jobs are cancelled.` +
          (report.reworded.length
            ? ` ${report.reworded.length} voices nobody edited become new drafts, because descriptions now ` +
              "name accent, age and sex first. Voices with a recording stay as they are."
            : "");
        $("btn-seed-cultures").disabled = false;
      } catch (err) {
        showToast(`Preview failed: ${err.message}`, "error");
      }
    });
    $("btn-seed-cultures").addEventListener("click", async (event) => {
      event.currentTarget.disabled = true;
      try {
        const { report } = await apiPost("/api/voices/cultures/seed", { used_only: true });
        $("culture-preview").replaceChildren();
        showToast(`Added ${report.created.length} culture voices as drafts, updated ${report.updated.length}.`, "success");
        refreshVoices();
        refreshCultures();
      } catch (err) {
        showToast(`Adding culture voices failed: ${err.message}`, "error");
      }
    });
    $("btn-approve-culture-voice").addEventListener("click", () => reviewCultureVoice(
      "/api/voices/approve",
      (option, reviewer) => ({ profile_id: option.dataset.profileId, reviewed_by: reviewer }),
      "Voice approved."
    ));
    $("btn-confirm-accent").addEventListener("click", () => reviewCultureVoice(
      "/api/voices/accent",
      (option, reviewer) => ({ slug: option.value, status: "confirmed_by_ear", checked_by: reviewer }),
      "Accent confirmed by ear."
    ));
    $("btn-explain-culture").addEventListener("click", async () => {
      const box = $("culture-explanation");
      box.replaceChildren();
      const key = $("culture-speaker").value.trim();
      if (!key) {
        showToast("Enter a speaker key.", "error");
        return;
      }
      try {
        const res = await readView(`/api/voices/cultures/speaker?speaker_key=${encodeURIComponent(key)}`);
        if (!res) return;
        const { speaker } = res;
        const voice = speaker.voice;
        const lines = [
          speaker.name,
          `Culture: ${speaker.culture ? speaker.culture.name : "none"}`,
          `Because: ${speaker.explanation}`,
          voice ? `Voice: ${voice.name} (${voice.approved ? "approved" : "not approved"})` : "Voice: none"
        ];
        if (voice && voice.accent_support) {
          lines.push(
            `Accent: ${voice.accent.status.replaceAll("_", " ")}. ${accentText(voice.accent_support)}`
          );
        }
        box.textContent = lines.join("\n");
      } catch (err) {
        showToast(`Explain failed: ${err.message}`, "error");
      }
    });

    // Scripts
    $("btn-prepare-text").addEventListener("click", async (event) => {
      const button = event.currentTarget;
      button.disabled = true;
      try {
        const useLLM = $("use-local-glimmer").checked;
        const { result } = await apiPost("/api/text/prepare", {
          use_llm: useLLM, auto_approve_deterministic: !useLLM
        });
        const summary = useLLM
          ? `Glimmer drafts ${result.llm_applied}, rule-based fallback ${result.fallback_count}.`
          : `Prepared ${result.prepared_count} utterance revisions.`;
        showToast(summary, result.fallback_count ? "warning" : "success");
        refreshUtterances();
      } catch (err) {
        showToast(`Prepare text failed: ${err.message}`, "error");
      } finally {
        button.disabled = false;
      }
    });
    $("btn-scripts-prev").addEventListener("click", () =>
      refreshUtterances(Math.max(0, state.scriptOffset - scriptPageSize)));
    $("btn-scripts-next").addEventListener("click", () =>
      refreshUtterances(state.scriptOffset + scriptPageSize));
    $("btn-approve-scripts").addEventListener("click", () => approveScripts(state.draftIds));
    $("btn-cancel-script").addEventListener("click", closeScriptEditor);
    $("btn-save-script").addEventListener("click", saveScriptDraft);
    $("script-editor").addEventListener("cancel", (event) => {
      event.preventDefault();
      if (!$("btn-cancel-script").disabled) closeScriptEditor();
    });
    $("utterances-tbody").addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button) return;
      const { review, edit } = button.dataset;
      if (edit) openScriptEditor(edit);
      if (review) approveScripts([review], state.scriptRows.get(review)?.revision_approval_status === "needs_review");
    });

    // Queue
    $("btn-build-queue").addEventListener("click", async () => {
      try {
        const { report } = await apiPost("/api/queue/build", {
          skip_progress: $("skip-progress").checked,
        });
        const skipped = report.skipped_progress
          ? ` Left out ${report.skipped_progress} quest progress lines.` : "";
        showToast(`Created ${report.created} render jobs.${skipped}`, "success");
        refreshQueue();
      } catch (err) {
        showToast(`Build queue failed: ${err.message}`, "error");
      }
    });
    $("btn-run-queue").addEventListener("click", async () => {
      const button = $("btn-run-queue");
      button.disabled = true;
      button.textContent = "Rendering…";
      try {
        const { report } = await apiPost("/api/queue/run", {
          use_subprocess: true,
          batch_size: 16,
          ...(state.activeProject?.default_tts_provider === "synthetic-tts-local"
            ? cpuWorkerOptions() : { max_workers: 1 }),
        });
        showToast(
          `Rendered ${report.succeeded} jobs. ${report.failed} failed.`,
          report.failed ? "error" : "success"
        );
      } catch (err) {
        showToast(`Run queue failed: ${err.message}`, "error");
      } finally {
        button.disabled = false;
        button.textContent = "Run Batch";
        refreshQueue();
      }
    });

    // Quality Review
    $("btn-master-audio").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/audio/master", cpuWorkerOptions());
        showToast(`Mastered ${res.result.mastered_count} audio files.`, "success");
        refreshQcResults();
      } catch (err) {
        showToast(`Mastering failed: ${err.message}`, "error");
      }
    });
    $("btn-run-qc").addEventListener("click", async () => {
      const options = {
        ...cpuWorkerOptions(),
        use_local_asr: $("use-local-asr").checked,
        include_already_checked: $("recheck-qc").checked,
      };
      $("use-local-asr").checked = false;
      $("recheck-qc").checked = false;
      $("btn-run-qc").disabled = true;
      try {
        const res = await apiPost("/api/qc/run", options);
        showToast(`QC evaluated ${res.result.evaluated} artifacts (${res.result.passed} passed).`, "success");
        refreshQcResults();
      } catch (err) {
        showToast(`QC failed: ${err.message}`, "error");
      } finally {
        $("btn-run-qc").disabled = false;
      }
    });
    $("btn-approve-qc").addEventListener("click", async () => {
      try {
        const allowWarning = $("allow-warning-qc").checked;
        $("allow-warning-qc").checked = false;
        const res = await apiPost("/api/qc/approve-passing", {
          reviewed_by: "studio-user", allow_warning: allowWarning,
        });
        showToast(`Approved ${res.result.approved_count} passing artifacts.`, "success");
        refreshQcResults();
      } catch (err) {
        showToast(`Approve passing failed: ${err.message}`, "error");
      }
    });

    // Export & Install
    $("btn-build-export").addEventListener("click", async () => {
      try {
        $("export-build-id").value = "";
        const request = { allow_partial: $("allow-partial-export").checked };
        $("allow-partial-export").checked = false;
        if (!$("module-clips").checkValidity()) throw new Error("Enter a whole number of recordings.");
        if ($("module-clips").value) request.max_module_clips = Number($("module-clips").value);
        const { build } = await apiPost("/api/export/build", request);
        $("export-build-id").value = build.build_id;
        const count = build.module_names.length;
        const unplayed = build.unplayed_progress_count
          ? ` ${build.unplayed_progress_count} quest progress lines left out.` : "";
        showToast(
          `Exported ${build.exported_count} lines in ${count} module${count === 1 ? "" : "s"}. ` +
          `${build.missing_count} missing.${unplayed}`,
          build.missing_count ? "warning" : "success"
        );
        refreshExports();
      } catch (err) {
        showToast(`Export build failed: ${err.message}`, "error");
      }
    });
    $("btn-pick-addons-dir").addEventListener("click", async () => {
      const picked = await api.pickDirectory({ title: "Select WoW Interface/AddOns Folder" });
      if (picked) {
        $("export-addons-dir").value = picked;
      }
    });
    $("btn-package-export").addEventListener("click", async () => {
      const buildId = $("export-build-id").value.trim();
      if (!buildId) {
        showToast("Enter or build an Export Build ID first.", "error");
        return;
      }
      try {
        const res = await apiPost("/api/export/package", { build_id: buildId });
        showToast(`Packaged ZIP: ${res.zip_path}`, "success");
        refreshExports();
      } catch (err) {
        showToast(`Package failed: ${err.message}`, "error");
      }
    });
    $("btn-install-export").addEventListener("click", async () => {
      const buildId = $("export-build-id").value.trim();
      const addonsDir = $("export-addons-dir").value.trim();
      if (!buildId || !addonsDir) {
        showToast("Provide both Export Build ID and WoW AddOns Directory.", "error");
        return;
      }
      try {
        const res = await apiPost("/api/export/install", {
          build_id: buildId,
          addons_dir: addonsDir,
        });
        showToast(`Installed addon to ${res.receipt.installed_paths.join(", ")}`, "success");
      } catch (err) {
        showToast(`Install failed: ${err.message}`, "error");
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    refreshCookbook();
  });
})();
