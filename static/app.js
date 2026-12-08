const state = {
  mode: "sleep_now",
  profile: null,
  trendChart: null,
  clusterChart: null,
  simTimer: null,
  coachRequestId: 0,
};

async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

function showToast(message) {
  const toast = document.getElementById("toast");
  toast.textContent = message;
  toast.classList.remove("hidden");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => toast.classList.add("hidden"), 3200);
}

function resetHabitCoach() {
  state.coachRequestId += 1;
  document.getElementById("coach-results").classList.add("hidden");
  document.getElementById("coach-empty").classList.remove("hidden");
  const button = document.getElementById("coach-btn");
  button.disabled = false;
  button.innerHTML = 'Compare changes <span aria-hidden="true">→</span>';
}

function tierBadgeClass(tier) {
  if (tier === "Optimal") return "badge badge-optimal";
  if (tier === "Moderate") return "badge badge-moderate";
  return "badge badge-risk";
}

function initTabs() {
  const showTab = (name) => {
    document.querySelectorAll(".tab").forEach((button) => {
      const active = button.dataset.tab === name;
      button.classList.toggle("active", active);
      button.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${name}`);
    });
  };

  document.querySelectorAll(".tab").forEach((button) => {
    button.addEventListener("click", () => showTab(button.dataset.tab));
  });
  document.querySelectorAll("[data-go]").forEach((button) => {
    button.addEventListener("click", () => showTab(button.dataset.go));
  });
}

async function loadProfileAndWeather() {
  const profile = await apiFetch("/api/profile");
  state.profile = profile;
  document.getElementById("profile-summary").textContent =
    `${profile.name} · ${profile.city}`;
  document.querySelector(".avatar").textContent = profile.name.charAt(0).toUpperCase();
  document.getElementById("prof-name").value = profile.name;
  document.getElementById("prof-age").value = profile.age;
  document.getElementById("prof-city").value = profile.city;
  document.getElementById("prof-latency").value = profile.avg_latency_mins;
  document.getElementById("sim-latency").value = profile.avg_latency_mins;
  document.getElementById("log-latency").value = profile.avg_latency_mins;

  const weather = await apiFetch("/api/weather");
  const pill = document.getElementById("weather-pill");
  pill.replaceChildren(
    Object.assign(document.createElement("span"), { className: "weather-dot" }),
    document.createTextNode(
      weather.temp_c !== null
        ? `${weather.city}: ${weather.temp_c}°C`
        : `${weather.city}: Offline tip`
    )
  );
}

function initProfileDrawer() {
  const drawer = document.getElementById("profile-drawer");
  document.getElementById("profile-toggle-btn").addEventListener("click", () => {
    drawer.classList.toggle("hidden");
  });
  document.getElementById("profile-close-btn").addEventListener("click", () => {
    drawer.classList.add("hidden");
  });
  document.getElementById("profile-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await apiFetch("/api/profile", {
        method: "PUT",
        body: JSON.stringify({
          name: document.getElementById("prof-name").value,
          age: Number(document.getElementById("prof-age").value),
          city: document.getElementById("prof-city").value,
          avg_latency_mins: Number(document.getElementById("prof-latency").value),
        }),
      });
      drawer.classList.add("hidden");
      resetHabitCoach();
      await loadProfileAndWeather();
      await Promise.all([runPlanner(), runAnalytics(), runSimulation()]);
      showToast("Profile updated.");
    } catch (err) {
      showToast(err.message);
    }
  });
}

function initPlanner() {
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.mode = btn.dataset.mode;
      document
        .getElementById("wake-input-group")
        .classList.toggle("hidden", state.mode !== "wake_up");
    });
  });

  document.getElementById("planner-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await runPlanner();
  });
}

async function runPlanner() {
  const context = {
    caffeine_late: document.getElementById("plan-caffeine").checked,
    screen_mins: Number(document.getElementById("plan-screen").value),
    stress_level: Number(document.getElementById("plan-stress").value),
    exercised: document.getElementById("plan-exercised").checked,
  };

  try {
    const endpoint =
      state.mode === "sleep_now" ? "/api/recommend/sleep-now" : "/api/recommend/wake-up";
    if (state.mode === "wake_up") {
      context.wake_time = document.getElementById("plan-wake-time").value;
    }
    const data = await apiFetch(endpoint, {
      method: "POST",
      body: JSON.stringify(context),
    });

    const weatherBox = document.getElementById("weather-tip-box");
    weatherBox.textContent = data.weather.tip;
    weatherBox.classList.remove("hidden");

    const list = document.getElementById("recommendations-list");
    list.innerHTML = data.recommendations
      .map((rec, idx) => {
        const label =
          state.mode === "sleep_now"
            ? `Wake at ${rec.waketime_display}`
            : `Sleep at ${rec.bedtime_display}`;
        return `
          <div class="rec-card ${idx === 0 ? "top-pick" : ""}">
            <div class="rec-top">
              <span class="rec-time">${idx === 0 ? "★ Best Pick · " : ""}${label}</span>
              <span class="${tierBadgeClass(rec.recovery_tier)}">${rec.recovery_tier} · ${rec.predicted_mood.toFixed(2)}/5</span>
            </div>
            <div class="muted small-text">
              ${rec.cycles} sleep cycles (${rec.duration_hrs} hrs) · Bed ${rec.bedtime_display} → Wake ${rec.waketime_display}
            </div>
            <ul class="driver-list">
              ${rec.drivers.map((d) => `<li>${d}</li>`).join("")}
            </ul>
          </div>
        `;
      })
      .join("");
  } catch (err) {
    showToast(err.message);
  }
}

function initSimulator() {
  const inputs = [
    "sim-duration",
    "sim-bedtime",
    "sim-latency",
    "sim-screen",
    "sim-stress",
    "sim-caffeine",
    "sim-exercised",
  ];
  const syncLabels = () => {
    document.getElementById("sim-dur-val").textContent =
      `${Number(document.getElementById("sim-duration").value).toFixed(1)} hrs`;
    document.getElementById("sim-screen-val").textContent =
      `${document.getElementById("sim-screen").value} mins`;
    document.getElementById("sim-stress-val").textContent =
      `${document.getElementById("sim-stress").value} / 5`;
  };
  inputs.forEach((id) => {
    document.getElementById(id).addEventListener("input", () => {
      syncLabels();
      resetHabitCoach();
      clearTimeout(state.simTimer);
      state.simTimer = setTimeout(runSimulation, 150);
    });
  });
  syncLabels();
}

function initHabitCoach() {
  document.getElementById("coach-btn").addEventListener("click", runHabitCoach);
}

async function runHabitCoach() {
  const requestId = ++state.coachRequestId;
  const button = document.getElementById("coach-btn");
  button.disabled = true;
  button.textContent = "Comparing scenarios…";

  try {
    const data = await apiFetch("/api/ml/coach", {
      method: "POST",
      body: JSON.stringify({
        bedtime: document.getElementById("sim-bedtime").value,
        duration_hrs: Number(document.getElementById("sim-duration").value),
        sleep_latency_mins: Number(document.getElementById("sim-latency").value),
        screen_mins: Number(document.getElementById("sim-screen").value),
        stress_level: Number(document.getElementById("sim-stress").value),
        caffeine_late: document.getElementById("sim-caffeine").checked,
        exercised: document.getElementById("sim-exercised").checked,
      }),
    });
    if (requestId !== state.coachRequestId) return;

    document.getElementById("coach-empty").classList.add("hidden");
    document.getElementById("coach-results").classList.remove("hidden");
    document.getElementById("coach-baseline").textContent =
      data.baseline_predicted_mood.toFixed(2);
    const tier = document.getElementById("coach-tier");
    tier.textContent = data.baseline_recovery_tier;
    tier.className = tierBadgeClass(data.baseline_recovery_tier);
    document.getElementById("coach-personalization").textContent =
      `${data.personalization_mode} · ${data.personal_nights} personal nights in training`;

    const scenarios = document.getElementById("coach-scenarios");
    if (!data.scenarios.length) {
      scenarios.innerHTML = '<p class="muted">No comparison scenarios fit the current plan. Try adjusting the simulator inputs.</p>';
    } else {
      scenarios.innerHTML = data.scenarios
        .map((item) => {
          const delta = Number(item.mood_delta);
          const deltaLabel = `${delta > 0 ? "+" : ""}${delta.toFixed(2)}`;
          return `
            <article class="scenario-card">
              <div class="scenario-top">
                <span class="scenario-title">${item.title}</span>
                <span class="scenario-delta ${delta < 0 ? "negative" : ""}">${deltaLabel}</span>
              </div>
              <p>${item.change}<br/>Estimate: ${item.predicted_mood.toFixed(2)} / 5</p>
            </article>
          `;
        })
        .join("");
    }
    document.getElementById("coach-method").textContent = data.method_note;
  } catch (err) {
    if (requestId === state.coachRequestId) showToast(err.message);
  } finally {
    if (requestId === state.coachRequestId) {
      button.disabled = false;
      button.innerHTML = 'Compare changes <span aria-hidden="true">→</span>';
    }
  }
}

async function runSimulation() {
  try {
    const data = await apiFetch("/api/ml/simulate", {
      method: "POST",
      body: JSON.stringify({
        bedtime: document.getElementById("sim-bedtime").value,
        duration_hrs: Number(document.getElementById("sim-duration").value),
        sleep_latency_mins: Number(document.getElementById("sim-latency").value),
        screen_mins: Number(document.getElementById("sim-screen").value),
        stress_level: Number(document.getElementById("sim-stress").value),
        caffeine_late: document.getElementById("sim-caffeine").checked,
        exercised: document.getElementById("sim-exercised").checked,
      }),
    });

    document.getElementById("sim-mood").textContent = data.predicted_mood.toFixed(2);
    const tierEl = document.getElementById("sim-tier");
    tierEl.textContent = data.recovery_tier;
    tierEl.className = tierBadgeClass(data.recovery_tier);
    document.getElementById("sim-wake").textContent = data.waketime_display;

    const probsEl = document.getElementById("sim-probs");
    probsEl.innerHTML = Object.entries(data.risk_probabilities)
      .map(([label, prob]) => {
        const pct = Math.round(prob * 100);
        return `
          <div class="prob-row">
            <span>${label}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
            <span>${pct}%</span>
          </div>
        `;
      })
      .join("");

    document.getElementById("sim-drivers").innerHTML = data.drivers
      .map((d) => `<li>${d}</li>`)
      .join("");
  } catch (err) {
    showToast(err.message);
  }
}

function initLogForm() {
  document.getElementById("log-date").value = new Date().toISOString().slice(0, 10);

  document.getElementById("log-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const tempVal = document.getElementById("log-temp").value;
    try {
      await apiFetch("/api/logs", {
        method: "POST",
        body: JSON.stringify({
          log_date: document.getElementById("log-date").value,
          bedtime: document.getElementById("log-bedtime").value,
          waketime: document.getElementById("log-waketime").value,
          mood: Number(document.getElementById("log-mood").value),
          sleep_latency_mins: Number(document.getElementById("log-latency").value),
          screen_mins: Number(document.getElementById("log-screen").value),
          stress_level: Number(document.getElementById("log-stress").value),
          ambient_temp_c: tempVal === "" ? null : Number(tempVal),
          caffeine_late: document.getElementById("log-caffeine").checked,
          exercised: document.getElementById("log-exercised").checked,
          notes: document.getElementById("log-notes").value,
        }),
      });
      document.getElementById("log-notes").value = "";
      resetHabitCoach();
      await Promise.all([runAnalytics(), loadMLMetrics()]);
      showToast("Sleep session logged to SQLite.");
    } catch (err) {
      showToast(err.message);
    }
  });
}

async function deleteLog(id) {
  try {
    await apiFetch(`/api/logs/${id}`, { method: "DELETE" });
    resetHabitCoach();
    await Promise.all([runAnalytics(), loadMLMetrics()]);
    showToast("Sleep log removed.");
  } catch (err) {
    showToast(err.message);
  }
}

async function runAnalytics() {
  const data = await apiFetch("/api/analytics");
  const { summary, records, cluster_distribution, insights, count } = data;

  document.getElementById("logs-count-badge").textContent = `${count} nights`;
  document.getElementById("kpi-duration").textContent = `${summary.avg_duration} h`;
  document.getElementById("kpi-target").textContent = `Target: ${summary.target_duration} h`;
  document.getElementById("kpi-mood").textContent = `${summary.avg_mood} / 5`;
  document.getElementById("kpi-debt").textContent = `${summary.sleep_debt_7d} h`;
  document.getElementById("kpi-consistency").textContent = `${summary.circadian_consistency} / 100`;
  document.getElementById("kpi-anomalies").textContent = `${summary.anomaly_count} anomalies`;

  document.getElementById("analytics-insights").innerHTML = insights
    .map((msg) => `<li>${msg}</li>`)
    .join("");

  const tbody = document.getElementById("logs-tbody");
  if (!records.length) {
    tbody.innerHTML =
      '<tr><td colspan="6" class="muted center">No sleep logs yet. Log your first night!</td></tr>';
  } else {
    tbody.innerHTML = records
      .map(
        (r) => `
      <tr>
        <td>${r.log_date}</td>
        <td>${r.bedtime_display} → ${r.waketime_display}</td>
        <td>${r.duration_hrs}h</td>
        <td><strong>${r.mood}/5</strong></td>
        <td>
          <span class="badge badge-info">${r.archetype}</span>
          ${r.is_anomaly ? '<span class="badge badge-risk">Anomaly</span>' : ""}
        </td>
        <td><button class="btn-danger-sm" type="button" onclick="deleteLog(${r.id})">Delete</button></td>
      </tr>
    `
      )
      .join("");
  }

  renderCharts(records, cluster_distribution);
}

function renderCharts(records, clusterDist) {
  if (typeof Chart === "undefined") return;
  const chrono = [...records].reverse();

  const trendCtx = document.getElementById("trend-chart").getContext("2d");
  if (state.trendChart) state.trendChart.destroy();
  state.trendChart = new Chart(trendCtx, {
    type: "line",
    data: {
      labels: chrono.map((r) => r.log_date),
      datasets: [
        {
          label: "Duration (hrs)",
          data: chrono.map((r) => r.duration_hrs),
          borderColor: "#43806a",
          tension: 0.25,
          yAxisID: "y",
        },
        {
          label: "Mood (1–5)",
          data: chrono.map((r) => r.mood),
          borderColor: "#c58d68",
          tension: 0.25,
          yAxisID: "y1",
        },
        {
          label: "7-Day Sleep Debt (hrs)",
          data: chrono.map((r) => r.sleep_debt_7d),
          borderColor: "#8b7ba7",
          borderDash: [5, 4],
          tension: 0.25,
          yAxisID: "y",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { ticks: { color: "#829087" }, grid: { color: "rgba(130,144,135,0.12)" } },
        y: {
          position: "left",
          ticks: { color: "#829087" },
          grid: { color: "rgba(130,144,135,0.12)" },
        },
        y1: {
          position: "right",
          min: 1,
          max: 5,
          ticks: { color: "#638c75" },
          grid: { drawOnChartArea: false },
        },
      },
      plugins: { legend: { labels: { color: "#52645a" } } },
    },
  });

  const clusterCtx = document.getElementById("cluster-chart").getContext("2d");
  if (state.clusterChart) state.clusterChart.destroy();
  const labels = Object.keys(clusterDist);
  const values = Object.values(clusterDist);
  state.clusterChart = new Chart(clusterCtx, {
    type: "doughnut",
    data: {
      labels: labels.length ? labels : ["No data"],
      datasets: [
        {
          data: values.length ? values : [1],
          backgroundColor: ["#579775", "#d8ac72", "#8d83ac", "#c77e70"],
          borderWidth: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#52645a" } } },
    },
  });
}

async function loadMLMetrics() {
  const m = await apiFetch("/api/ml/metrics");
  document.getElementById("ml-mode-text").textContent =
    `${m.personalization_mode} · Training Set: ${m.total_training_samples} rows (${m.synthetic_samples} synthetic + ${m.user_samples} personal)`;

  const benchRows = Object.entries(m.regression_benchmarks)
    .map(([name, stats]) => {
      const selected = name === m.selected_regressor;
      return `
        <tr>
          <td><strong>${name}</strong> ${selected ? '<span class="badge badge-optimal">Active</span>' : ""}</td>
          <td>${stats.mae}</td>
          <td>${stats.rmse}</td>
          <td>${stats.r2}</td>
        </tr>
      `;
    })
    .join("");

  document.getElementById("ml-benchmarks").innerHTML = `
    <table>
      <thead><tr><th>Regressor</th><th>MAE</th><th>RMSE</th><th>R²</th></tr></thead>
      <tbody>${benchRows}</tbody>
    </table>
    <div class="callout" style="margin-top:12px;">
      <strong>Classifier (${m.classifier.model}):</strong> Accuracy ${m.classifier.accuracy} · F1-Macro ${m.classifier.f1_macro}<br/>
      <strong>Clustering (${m.clustering.model}):</strong> Silhouette Score ${m.clustering.silhouette_score}
    </div>
  `;

  const maxImp = Math.max(...Object.values(m.feature_importances), 0.01);
  document.getElementById("feature-importance-bars").innerHTML = Object.entries(
    m.feature_importances
  )
    .slice(0, 8)
    .map(([feat, val]) => {
      const pct = Math.round((val / maxImp) * 100);
      return `
        <div class="imp-row">
          <span>${feat}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
          <span>${(val * 100).toFixed(1)}%</span>
        </div>
      `;
    })
    .join("");
}

function initMLLab() {
  document.getElementById("retrain-btn").addEventListener("click", async () => {
    try {
      await apiFetch("/api/ml/retrain", { method: "POST" });
      resetHabitCoach();
      await Promise.all([loadMLMetrics(), runAnalytics(), runSimulation(), runPlanner()]);
      showToast("Models retrained on latest SQLite + bootstrap data.");
    } catch (err) {
      showToast(err.message);
    }
  });
}

window.deleteLog = deleteLog;

document.addEventListener("DOMContentLoaded", async () => {
  initTabs();
  initProfileDrawer();
  initPlanner();
  initSimulator();
  initHabitCoach();
  initLogForm();
  initMLLab();

  await loadProfileAndWeather();
  await Promise.all([runPlanner(), runSimulation(), runAnalytics(), loadMLMetrics()]);
});
