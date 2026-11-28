/* Drone Monitoring AI - dashboard logic (plain JavaScript, no framework). */
const $ = (id) => document.getElementById(id);

const SOURCES = [
  { value: "data/raw/demo_eo.mp4", label: "Demo EO video (demo_eo.mp4)" },
  { value: "data/raw/demo_eo_drones.mp4", label: "Demo EO, drones from frame 0 (30 s excerpt)" },
  { value: "data/raw/demo_test_ir.mp4", label: "Demo IR video (demo_test_ir.mp4)" },
  { value: "data/raw/real_uav_cluster.mp4", label: "Real UAV cluster video" },
  { value: "camera:0", label: "Local camera 0" },
  { value: "custom", label: "Custom path (type below)" },
];

let modelClasses = [];
let selectedClasses = null;

function fillSources() {
  const sel = $("source");
  sel.innerHTML = "";
  SOURCES.forEach((s) => {
    const o = document.createElement("option");
    o.value = s.value; o.textContent = s.label;
    sel.appendChild(o);
  });
}

function showError(msg) {
  const el = $("error");
  el.textContent = msg || "";
  el.style.display = msg ? "block" : "none";
}

async function api(path, opts) {
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || ("request failed: " + res.status));
  return data;
}

async function tick() {
  try {
    const s = await api("/api/state");
    renderState(s);
  } catch (e) {
    showError("Cannot reach backend: " + e.message);
  }
}

function renderState(s) {
  showError(s.error || "");
  $("status-processing").textContent = s.status;
  $("status-source").textContent = s.source && s.source.source
    ? `${s.source.source} (${s.source.width}x${s.source.height} @ ${s.source.fps} fps, ${s.source.frame_count} frames)`
    : "-";
  const m = s.model || {};
  $("status-model").textContent = m.status + (m.error ? (" - " + m.error) : "");
  $("status-model").className = m.status === "loaded" ? "ok" : "error";
  $("mongo-status").textContent = s.mongodb && s.mongodb.reachable
    ? "connected" : ("not connected" + (s.mongodb && s.mongodb.error ? (" - " + s.mongodb.error) : ""));
  const met = s.metrics || {};
  $("m-fps").textContent = met.fps_mean != null ? met.fps_mean : "-";
  $("m-lat").textContent = met.latency_ms_mean != null ? met.latency_ms_mean + " ms" : "-";
  $("m-p95").textContent = met.latency_ms_p95 != null ? met.latency_ms_p95 + " ms" : "-";
  $("m-frames").textContent = s.frames_processed;
  $("m-det").textContent = met.detections_total != null ? met.detections_total : "-";
  $("m-tracks").textContent = met.max_simultaneous_tracks != null ? met.max_simultaneous_tracks : "-";
  const counts = met.per_class_counts || {};
  $("m-counts").textContent = Object.keys(counts).length
    ? Object.entries(counts).map(([k, v]) => `${k}: ${v}`).join("  |  ") : "-";
  $("conf-value").textContent = m.conf != null ? m.conf : "-";

  const rows = (s.ranked_tracks || []).map((t) =>
    `<tr><td>#${t.track_id}</td><td>${t.is_drone ? "drone" : "cls " + t.cls}</td>` +
    `<td>${t.threat != null ? t.threat.toFixed(2) : "-"}</td><td>${t.rank}</td>` +
    `<td>${t.time_to_reach_s != null ? t.time_to_reach_s + "s" : "-"}</td>` +
    `<td>${t.track_id === s.mother_id ? "MOTHER" : "-"}</td></tr>`).join("");
  $("tracks-body").innerHTML = rows || '<tr><td colspan="6">No active tracks</td></tr>';
  renderMother(s);
  renderThreat(s);
  renderCue(s);

  $("btn-start").disabled = s.status === "running";
  $("btn-stop").disabled = s.status !== "running";
  $("btn-reset").disabled = s.status === "running";

  if (m.classes && JSON.stringify(m.classes) !== JSON.stringify(modelClasses)) {
    modelClasses = m.classes;
    renderClassFilter();
  }
  if (s.session_id) $("session-id").textContent = s.session_id;
}

function renderMother(s) {
  const d = s.mother_detail;
  const verdict = $("mother-verdict");
  const body = $("mother-body");
  $("mother-threshold").textContent = (d && d.threshold != null) ? d.threshold : "0.55";
  if (!d || !d.scores || Object.keys(d.scores).length === 0) {
    verdict.textContent = "No tracks scored yet - mother scoring starts once at least 2 drone tracks have 8+ samples.";
    verdict.className = "";
    body.innerHTML = '<tr><td colspan="9">No tracks scored yet</td></tr>';
    return;
  }
  if (d.mother_id != null) {
    verdict.textContent = "Mother drone: Track " + d.mother_id + " (confidence " + d.confidence + ")";
    verdict.className = "mother-yes";
  } else {
    const why = d.reason ? " - " + d.reason : " - best eligible score is below the threshold.";
    verdict.textContent = "No mother drone" + why;
    verdict.className = "mother-no";
  }
  const rows = Object.entries(d.scores)
    .sort((a, b) => b[1].mother_score - a[1].mother_score)
    .map(([id, sc]) => {
      const isMother = Number(id) === d.mother_id;
      return `<tr${isMother ? ' class="mother-row"' : ""}><td>#${id}${isMother ? " MOTHER" : ""}</td>` +
        `<td>${sc.frames}</td><td>${sc.eligible ? "yes" : "no"}</td>` +
        `<td>${sc.follow}</td><td>${sc.stability}</td><td>${sc.centrality}</td>` +
        `<td>${sc.area}</td><td>${sc.conf}</td><td><b>${sc.mother_score}</b></td></tr>`;
    }).join("");
  body.innerHTML = rows;
}

function renderThreat(s) {
  const verdict = $("threat-verdict");
  const body = $("threat-body");
  const drones = (s.ranked_tracks || []).filter((t) => t.is_drone);
  if (drones.length === 0) {
    verdict.textContent = "No drone threats yet - threat scoring starts once drone tracks have velocity history.";
    verdict.className = "";
    body.innerHTML = '<tr><td colspan="8">No drone threats yet</td></tr>';
    return;
  }
  const top = drones[0];
  verdict.textContent = "Highest threat: Track " + top.track_id + " (threat " +
    (top.threat != null ? top.threat.toFixed(2) : "-") + ", priority " + top.rank +
    (top.time_to_reach_s != null ? ", reaches the defended point in ~" + top.time_to_reach_s + " s" : ", not closing on the defended point") + ")";
  verdict.className = "threat-yes";
  body.innerHTML = drones.map((t) =>
    `<tr${t.rank === 1 ? ' class="threat-top"' : ""}><td>#${t.track_id}</td><td>${t.rank}</td>` +
    `<td><b>${t.threat != null ? t.threat.toFixed(2) : "-"}</b></td>` +
    `<td>${t.heading_score != null ? t.heading_score.toFixed(2) : "-"}</td>` +
    `<td>${t.speed_score != null ? t.speed_score.toFixed(2) : "-"}</td>` +
    `<td>${t.ttr_score != null ? t.ttr_score.toFixed(2) : "-"}</td>` +
    `<td>${t.time_to_reach_s != null ? t.time_to_reach_s + " s" : "-"}</td>` +
    `<td>${t.speed != null ? t.speed + " px/s" : "-"}</td></tr>`).join("");
}

function renderCue(s) {
  const box = $("cue-latest");
  const cues = s.cues || [];
  if (cues.length === 0) {
    box.innerHTML = "No cue yet - cues appear while a session is running and drone threats are ranked.";
    return;
  }
  const c = cues[0];
  box.innerHTML = `<table>` +
    `<tr><th>Cue ID</th><td>${c.cue_id}</td></tr>` +
    `<tr><th>Target track</th><td>#${c.target_track_id} (${c.target_class})</td></tr>` +
    `<tr><th>Threat score</th><td>${c.threat_score != null ? c.threat_score.toFixed(2) : "-"}</td></tr>` +
    `<tr><th>Priority</th><td>${c.priority}</td></tr>` +
    `<tr><th>Time to reach</th><td>${c.time_to_reach_s != null ? c.time_to_reach_s + " s" : "-"}</td></tr>` +
    `<tr><th>Heading</th><td>${c.heading_deg != null ? c.heading_deg + "&deg;" : "-"}</td></tr>` +
    `<tr><th>Speed</th><td>${c.speed != null ? c.speed + " px/s" : "-"}</td></tr>` +
    `<tr><th>Mother drone</th><td>${c.mother_drone ? "yes - target is the swarm leader" : "no"}</td></tr>` +
    `<tr><th>Engagement</th><td><b>${c.engagement}</b></td></tr>` +
    `<tr><th>Action</th><td>${c.action}</td></tr>` +
    `<tr><th>Issued</th><td>${c.utc || "-"}</td></tr></table>`;
}

async function loadCueHistory() {
  try {
    const cues = await api("/cue/history");
    const box = $("cue-history");
    if (!cues || cues.length === 0) {
      box.innerHTML = "<small>No cues yet.</small>";
      return;
    }
    box.innerHTML = cues.slice(-5).reverse().map((c) =>
      `<div class="session-item"><b>${c.cue_id}</b> - target #${c.target_track_id}, ` +
      `priority ${c.priority}, threat ${c.threat_score != null ? c.threat_score.toFixed(2) : "-"}, ` +
      `TTR ${c.time_to_reach_s != null ? c.time_to_reach_s + " s" : "-"}<br>` +
      `<small>${c.utc || ""} | ${c.engagement} | ${c.action}</small></div>`).join("");
  } catch (e) {
    $("cue-history").innerHTML = "<small class='error'>Cue history unavailable.</small>";
  }
}

function renderClassFilter() {
  const box = $("class-filter");
  box.innerHTML = "";
  modelClasses.forEach((c) => {
    const lab = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox"; cb.checked = true; cb.value = c;
    cb.onchange = applyClassFilter;
    lab.appendChild(cb);
    lab.appendChild(document.createTextNode(" " + c));
    box.appendChild(lab);
  });
}

async function applyClassFilter() {
  const checked = [...document.querySelectorAll("#class-filter input:checked")].map((c) => c.value);
  try {
    await api("/api/display", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ classes: checked }),
    });
  } catch (e) { showError(e.message); }
}

async function doControl(action) {
  try {
    let body = { action };
    if (action === "start") {
      const srcSel = $("source").value;
      body.source = srcSel === "custom" ? $("custom-source").value.trim() : srcSel;
      body.conf = parseFloat($("conf").value);
      if (!body.source) throw new Error("Choose a video source first.");
    }
    const s = await api("/api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    renderState(s);
    if (action === "start") loadSessions();
  } catch (e) { showError(e.message); }
}

async function loadHealth() {
  try {
    const h = await api("/api/health");
    $("health").textContent = JSON.stringify(h, null, 1);
  } catch (e) { $("health").textContent = "health unavailable: " + e.message; }
}

async function loadSessions() {
  try {
    const d = await api("/api/sessions");
    const list = $("sessions");
    if (!d.sessions || d.sessions.length === 0) {
      list.innerHTML = "<small>No sessions recorded yet.</small>";
      return;
    }
    list.innerHTML = d.sessions.map((s) => {
      const video = s.annotated_video_path ? s.annotated_video_path.split(/[\\/]/).pop() : "";
      return `<div class="session-item"><b>${s.session_id}</b> - ${s.status}<br>` +
        `<small>${s.source || ""} | ${s.frames_processed || 0} frames | ` +
        `${(s.summary && s.summary.fps_mean) || "-"} fps | started ${s.started_at || "-"}</small><br>` +
        (video ? `<button onclick="playSession('${video}')">Play annotated video</button>` : "") +
        `<button onclick="exportSession('${s.session_id}','json')">Export JSON</button>` +
        `<button onclick="exportSession('${s.session_id}','csv')">Export CSV</button></div>`;
    }).join("");
  } catch (e) {
    $("sessions").innerHTML = "<small class='error'>Sessions unavailable (MongoDB not connected).</small>";
  }
}

function playSession(filename) {
  const v = $("playback");
  v.src = "/runs/" + filename;
  v.style.display = "block";
  v.play().catch(() => {});
  $("feed").style.display = "none";
  $("btn-live").style.display = "inline-block";
}

function backToLive() {
  $("playback").pause();
  $("playback").style.display = "none";
  $("feed").style.display = "block";
  $("btn-live").style.display = "none";
}

function exportSession(id, fmt) {
  window.open(`/api/session/${id}/export?format=${fmt}`, "_blank");
}

async function loadEvaluations() {
  try {
    const d = await api("/api/evaluations");
    const list = $("evaluations");
    if (!d.evaluations || d.evaluations.length === 0) {
      list.innerHTML = "<small>No evaluation reports yet. Run scripts/evaluate.py.</small>";
      return;
    }
    list.innerHTML = d.evaluations.map((e) => {
      const dr = (e.per_class && e.per_class.drone) || {};
      return `<div class="session-item"><b>${e.eval_id}</b><br>` +
        `<small>${e.video || ""} | drone P ${dr.precision} R ${dr.recall} F1 ${dr.f1} | ` +
        `frames ${e.frames_evaluated}</small><br>` +
        `<button onclick="window.open('/api/evaluation/${e.eval_id}/export?format=json','_blank')">Export JSON</button>` +
        `<button onclick="window.open('/api/evaluation/${e.eval_id}/export?format=csv','_blank')">Export CSV</button></div>`;
    }).join("");
  } catch (e) {
    $("evaluations").innerHTML = "<small class='error'>Evaluations unavailable (MongoDB not connected).</small>";
  }
}

window.addEventListener("load", () => {
  fillSources();
  $("btn-start").onclick = () => doControl("start");
  $("btn-stop").onclick = () => doControl("stop");
  $("btn-reset").onclick = () => doControl("reset");
  $("btn-live").onclick = backToLive;
  $("conf").oninput = (e) => { $("conf-value").textContent = e.target.value; };
  loadHealth();
  loadSessions();
  loadEvaluations();
  loadCueHistory();
  setInterval(tick, 500);
  setInterval(loadHealth, 10000);
  setInterval(loadCueHistory, 10000);
  tick();
});
