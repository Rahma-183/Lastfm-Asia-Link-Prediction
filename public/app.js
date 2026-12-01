const THEME_KEY = "lastfm_graph_theme";
let dashboardCache = null;

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const icon = document.getElementById("theme-icon");
  const label = document.getElementById("theme-label");
  if (theme === "light") {
    icon.textContent = "🌙";
    label.textContent = "Mode Gelap";
  } else {
    icon.textContent = "☀️";
    label.textContent = "Mode Terang";
  }
  localStorage.setItem(THEME_KEY, theme);
}

function initTheme() {
  const saved = localStorage.getItem(THEME_KEY) || "dark";
  applyTheme(saved);
  document.getElementById("theme-toggle").addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(current === "dark" ? "light" : "dark");
  });
}

function renderBenchmark(scenario) {
  if (!dashboardCache) return;
  const rows = dashboardCache.benchmark
    .filter((r) => r.Skenario === scenario)
    .sort((a, b) => b["AUC-ROC"] - a["AUC-ROC"]);

  const barsEl = document.getElementById("benchmark-bars");
  barsEl.innerHTML = rows
    .map(
      (r) => `
      <div class="bar-row">
        <span>${r.Model}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(r["AUC-ROC"] * 100).toFixed(1)}%"></div></div>
        <strong>${r["AUC-ROC"].toFixed(4)}</strong>
      </div>`
    )
    .join("");

  const tbody = document.querySelector("#benchmark-table tbody");
  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td>${r.Model}</td>
        <td><strong>${r["AUC-ROC"].toFixed(4)}</strong></td>
        <td>${r["Avg Precision"].toFixed(4)}</td>
        <td>${r["F1-Score"] === "" || r["F1-Score"] == null ? "—" : Number(r["F1-Score"]).toFixed(4)}</td>
      </tr>`
    )
    .join("");
}

function renderDashboard(data) {
  dashboardCache = data;
  const s = data.summary;
  document.getElementById("kpi-nodes").textContent = s.num_nodes.toLocaleString("id-ID");
  document.getElementById("kpi-edges").textContent = s.num_edges.toLocaleString("id-ID");
  document.getElementById("kpi-homophily").textContent = `${(s.homophily_ratio * 100).toFixed(2)}%`;
  document.getElementById("kpi-artists").textContent = s.num_artists.toLocaleString("id-ID");
  document.getElementById("best-model-pill").textContent = `Terbaik: ${s.best_model_name}`;

  renderBenchmark(document.getElementById("scenario-select").value);

  const impTop = data.feature_importance.slice(0, 10);
  const maxDrop = Math.max(...impTop.map((x) => Math.abs(x.RF_Perm_AUC_Drop)), 0.01);
  document.getElementById("importance-bars").innerHTML = impTop
    .map((x) => {
      const val = Math.max(0, x.RF_Perm_AUC_Drop);
      const pct = Math.min(100, (val / maxDrop) * 100);
      return `
      <div class="bar-row">
        <span>${x.Feature}</span>
        <div class="bar-track"><div class="bar-fill pos" style="width:${pct.toFixed(1)}%"></div></div>
        <strong>${val.toFixed(4)}</strong>
      </div>`;
    })
    .join("");

  const rfAbl = data.ablation.filter((r) => r.Model === "Random Forest");
  document.querySelector("#ablation-table tbody").innerHTML = rfAbl
    .map(
      (r) => `
      <tr>
        <td>${r.Tahap}</td>
        <td>${r.Num_Features}</td>
        <td>${Number(r.Random_Neg_AUC).toFixed(4)}</td>
        <td><strong>${Number(r.Hard_Neg_AUC).toFixed(4)}</strong></td>
      </tr>`
    )
    .join("");

  document.querySelector("#topk-table tbody").innerHTML = data.topk
    .map(
      (r) => `
      <tr>
        <td>${r.Model}</td>
        <td>${Number(r["Hits@5"]).toFixed(4)}</td>
        <td><strong>${Number(r["Hits@10"]).toFixed(4)}</strong></td>
        <td>${Number(r.MRR).toFixed(4)}</td>
        <td><strong>${Number(r["NDCG@10"]).toFixed(4)}</strong></td>
      </tr>`
    )
    .join("");
}

function drawEgoGraph(ego) {
  const svg = document.getElementById("ego-svg");
  const W = 560;
  const H = 410;
  const cx = W / 2;
  const cy = H / 2;

  const pos = {};
  const friends = ego.nodes.filter((n) => n.role === "friend");
  const recs = ego.nodes.filter((n) => n.role === "recommended");
  const target = ego.nodes.find((n) => n.role === "target");

  if (target) pos[target.id] = { x: cx, y: cy };

  friends.forEach((n, idx) => {
    const angle = (2 * Math.PI * idx) / Math.max(friends.length, 1);
    pos[n.id] = { x: cx + 105 * Math.cos(angle), y: cy + 88 * Math.sin(angle) };
  });

  recs.forEach((n, idx) => {
    const angle = (2 * Math.PI * idx) / Math.max(recs.length, 1) + 0.25;
    pos[n.id] = { x: cx + 205 * Math.cos(angle), y: cy + 162 * Math.sin(angle) };
  });

  let html = "";
  ego.edges.forEach((e) => {
    const p1 = pos[e.source];
    const p2 = pos[e.target];
    if (!p1 || !p2) return;
    if (e.kind === "predicted") {
      html += `<line x1="${p1.x}" y1="${p1.y}" x2="${p2.x}" y2="${p2.y}" stroke="#f59e0b" stroke-width="2.2" stroke-dasharray="6 4" opacity="0.9" />`;
    } else {
      html += `<line x1="${p1.x}" y1="${p1.y}" x2="${p2.x}" y2="${p2.y}" stroke="#64748b" stroke-width="1.1" opacity="0.45" />`;
    }
  });

  ego.nodes.forEach((n) => {
    const p = pos[n.id];
    if (!p) return;
    if (n.role === "target") {
      html += `<circle cx="${p.x}" cy="${p.y}" r="18" fill="#ef4444" stroke="#ffffff" stroke-width="2.5" />`;
      html += `<text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="#fff" font-size="10" font-weight="700">#${n.id}</text>`;
    } else if (n.role === "friend") {
      html += `<circle cx="${p.x}" cy="${p.y}" r="8" fill="#3b82f6" stroke="#fff" stroke-width="1.5"><title>Teman #${n.id} (Negara #${n.country})</title></circle>`;
    } else {
      html += `<circle cx="${p.x}" cy="${p.y}" r="12" fill="#10b981" stroke="#fff" stroke-width="2"><title>Rekomendasi #${n.id} (${(n.probability * 100).toFixed(1)}%)</title></circle>`;
      html += `<text x="${p.x}" y="${p.y - 15}" text-anchor="middle" fill="currentColor" font-size="10" font-weight="700">#${n.id}</text>`;
    }
  });

  svg.innerHTML = html;
}

async function loadRecommendations() {
  const uid = Number(document.getElementById("rec-uid").value || 1);
  const topN = Number(document.getElementById("rec-topn").value || 8);
  const sameC = document.getElementById("rec-same-country").checked;

  const listEl = document.getElementById("rec-list");
  listEl.innerHTML = "<p style='color:var(--text-muted)'>Menghitung fitur & prediksi graf...</p>";

  const res = await fetch(`/api/recommend/${uid}?top_n=${topN}&same_country=${sameC}`);
  const data = await res.json();
  if (!res.ok) {
    listEl.innerHTML = `<p style='color:var(--accent-red)'>${data.detail || "Gagal memuat rekomendasi"}</p>`;
    return;
  }

  const p = data.profile;
  document.getElementById("user-profile-strip").innerHTML = `
    <span class="pill purple">User #${p.user_id}</span>
    <span class="pill purple">Negara #${p.country}</span>
    <span class="pill purple">Komunitas Louvain C-${p.community}</span>
    <span class="pill purple">Teman Saat Ini: ${p.degree}</span>
    <span class="pill purple">Artis Disukai: ${p.num_artists}</span>
  `;

  drawEgoGraph(data.ego_graph);

  if (data.recommendations.length === 0) {
    listEl.innerHTML = "<p style='color:var(--text-muted)'>Tidak ada kandidat yang sesuai filter.</p>";
    return;
  }

  listEl.innerHTML = data.recommendations
    .map(
      (r) => `
      <div class="rec-item">
        <div>
          <strong>User #${r.candidate_id}</strong>
          <span class="pill" style="margin-left:8px;">${(r.probability * 100).toFixed(1)}%</span>
          <div class="meta">${r.reason}</div>
        </div>
        <button class="btn-pill inspect-jump" data-u="${p.user_id}" data-v="${r.candidate_id}" type="button">Inspeksi</button>
      </div>`
    )
    .join("");

  document.querySelectorAll(".inspect-jump").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("pair-u").value = btn.dataset.u;
      document.getElementById("pair-v").value = btn.dataset.v;
      loadPairExplanation();
      document.getElementById("inspeksi").scrollIntoView({ behavior: "smooth" });
    });
  });
}

async function loadPairExplanation() {
  const u = Number(document.getElementById("pair-u").value || 6876);
  const v = Number(document.getElementById("pair-v").value || 3632);
  const el = document.getElementById("pair-contributions");
  el.innerHTML = "<p style='color:var(--text-muted)'>Menganalisis fitur pasangan...</p>";

  const res = await fetch(`/api/explain?u=${u}&v=${v}`);
  const data = await res.json();
  if (!res.ok) {
    el.innerHTML = `<p style='color:var(--accent-red)'>${data.detail || "Gagal menganalisis pasangan"}</p>`;
    return;
  }

  document.getElementById("pair-metrics").innerHTML = `
    <span class="pill">${data.already_connected ? "Sudah Berteman" : "Belum Terhubung"}</span>
    <span class="pill purple">Probabilitas Prediksi: ${(data.probability * 100).toFixed(2)}%</span>
    <span class="pill purple">Mutual Friends: ${data.mutual_friends_count}</span>
    <span class="pill purple">Artis Sama: ${data.shared_artists_count}</span>
    <span class="pill purple">Negara: #${data.u_country} vs #${data.v_country}</span>
  `;

  const maxAbs = Math.max(...data.contributions.map((c) => Math.abs(c.contribution)), 0.1);
  el.innerHTML = data.contributions
    .map((c) => {
      const pct = Math.min(100, (Math.abs(c.contribution) / maxAbs) * 100);
      const cls = c.contribution >= 0 ? "pos" : "neg";
      const sign = c.contribution >= 0 ? "+" : "";
      return `
      <div class="bar-row">
        <span>${c.feature} <small style="color:var(--text-muted)">(${c.raw_value})</small></span>
        <div class="bar-track"><div class="bar-fill ${cls}" style="width:${pct.toFixed(1)}%"></div></div>
        <strong>${sign}${c.contribution.toFixed(3)}</strong>
      </div>`;
    })
    .join("");
}

async function bootstrap() {
  initTheme();
  try {
    const res = await fetch("/api/dashboard");
    const data = await res.json();
    renderDashboard(data);
  } catch (err) {
    console.error("Dashboard load error:", err);
  }

  document.getElementById("scenario-select").addEventListener("change", (e) => {
    renderBenchmark(e.target.value);
  });

  document.querySelectorAll(".preset-row .chip-btn[data-uid]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".preset-row .chip-btn[data-uid]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("rec-uid").value = btn.dataset.uid;
      loadRecommendations();
    });
  });

  document.getElementById("btn-recommend").addEventListener("click", loadRecommendations);
  document.getElementById("btn-explain").addEventListener("click", loadPairExplanation);

  await loadRecommendations();
  await loadPairExplanation();
}

document.addEventListener("DOMContentLoaded", bootstrap);
