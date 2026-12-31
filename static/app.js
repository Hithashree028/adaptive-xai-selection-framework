/**
 * Application Frontend Logic for Cognitive-Utility-Aware Adaptive XAI Framework
 * Authors: Bhoomika G Juktimath, Hithashree H H, Jothi Sree V, Bhuvana Mohini, Souvik Ghosh
 * Dayananda Sagar University, Dept. of CSE (AI & ML)
 */

let currentApplicantData = null;
let currentPredictionResult = null;
let currentRequestId = null;
let currentSelectedCandidate = null;
let globalImportanceChartInstance = null;
let shapChartInstance = null;
let presetsCache = {};

// ---------------- Navigation ----------------
function switchTab(tabId) {
  document.querySelectorAll(".tab-pane").forEach(el => el.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach(el => el.classList.remove("active"));
  
  const targetSection = document.getElementById("tab-" + tabId);
  if (targetSection) targetSection.classList.add("active");
  
  const buttons = document.querySelectorAll(".nav-btn");
  buttons.forEach(btn => {
    if (btn.getAttribute("onclick") && btn.getAttribute("onclick").includes(tabId)) {
      btn.classList.add("active");
    }
  });

  if (tabId === "dashboard") {
    loadDashboardData();
  } else if (tabId === "personalization") {
    loadPreferencesAndHistory();
  } else if (tabId === "dataset") {
    loadDatasetAndMetrics();
  } else if (tabId === "modes") {
    executeModeRequest();
  } else if (tabId === "explanations") {
    generateAllExplanationsView();
  }
}

function showExplanationSubTab(subTabName) {
  document.querySelectorAll(".exp-subtab-pane").forEach(el => el.style.display = "none");
  document.querySelectorAll(".exp-tab-btn").forEach(el => el.classList.remove("active"));

  const targetPane = document.getElementById("exp-subtab-" + subTabName);
  if (targetPane) targetPane.style.display = "block";

  const btns = document.querySelectorAll(".exp-tab-btn");
  btns.forEach(btn => {
    if (btn.getAttribute("onclick") && btn.getAttribute("onclick").includes(subTabName)) {
      btn.classList.add("active");
    }
  });
}

function showToast(message) {
  const toast = document.getElementById("toastNotification");
  const msgEl = document.getElementById("toastMessage");
  if (!toast || !msgEl) return;
  msgEl.innerText = message;
  toast.style.display = "block";
  setTimeout(() => {
    toast.style.display = "none";
  }, 4000);
}

// ---------------- Initial Setup ----------------
document.addEventListener("DOMContentLoaded", async () => {
  try {
    await loadPresets();
    loadSelectedPreset();
  } catch (err) {
    console.error("Failed to load presets:", err);
  }

  // Run initial prediction with paper case preset immediately
  try {
    await runPrediction();
  } catch (err) {
    console.error("Initial prediction error:", err);
  }

  // Load remaining tabs non-blockingly
  loadDatasetAndMetrics().catch(console.error);
  loadPreferencesAndHistory().catch(console.error);
  loadDashboardData().catch(console.error);
});

// ---------------- Preset Handling ----------------
async function loadPresets() {
  try {
    const res = await fetch("/api/presets");
    presetsCache = await res.json();
  } catch (err) {
    console.error("Failed to load presets:", err);
  }
}

function loadSelectedPreset() {
  const select = document.getElementById("presetSelector");
  const presetKey = select ? select.value : "paper_case";
  const preset = presetsCache[presetKey];
  if (!preset || !preset.data) return;

  const d = preset.data;
  setInputValue("input_checking_status", d.checking_status);
  setInputValue("input_duration", d.duration);
  setInputValue("input_credit_amount", d.credit_amount);
  setInputValue("input_credit_history", d.credit_history);
  setInputValue("input_purpose", d.purpose);
  setInputValue("input_savings_status", d.savings_status);
  setInputValue("input_employment", d.employment);
  setInputValue("input_installment_commitment", d.installment_commitment);
  setInputValue("input_personal_status", d.personal_status);
  setInputValue("input_other_parties", d.other_parties);
  setInputValue("input_residence_since", d.residence_since);
  setInputValue("input_property_magnitude", d.property_magnitude);
  setInputValue("input_age", d.age);
  setInputValue("input_other_payment_plans", d.other_payment_plans);
  setInputValue("input_housing", d.housing);
  setInputValue("input_existing_credits", d.existing_credits);
  setInputValue("input_job", d.job);
  setInputValue("input_num_dependents", d.num_dependents);
  setInputValue("input_own_telephone", d.own_telephone);
  setInputValue("input_foreign_worker", d.foreign_worker);
}

function setInputValue(id, val) {
  const el = document.getElementById(id);
  if (el && val !== undefined) el.value = val;
}

function getApplicantFromForm() {
  return {
    checking_status: document.getElementById("input_checking_status").value,
    duration: parseInt(document.getElementById("input_duration").value) || 24,
    credit_amount: parseFloat(document.getElementById("input_credit_amount").value) || 3000,
    credit_history: document.getElementById("input_credit_history").value,
    purpose: document.getElementById("input_purpose").value,
    savings_status: document.getElementById("input_savings_status").value,
    employment: document.getElementById("input_employment").value,
    installment_commitment: parseInt(document.getElementById("input_installment_commitment").value) || 3,
    personal_status: document.getElementById("input_personal_status").value,
    other_parties: document.getElementById("input_other_parties").value,
    residence_since: parseInt(document.getElementById("input_residence_since").value) || 2,
    property_magnitude: document.getElementById("input_property_magnitude").value,
    age: parseInt(document.getElementById("input_age").value) || 30,
    other_payment_plans: document.getElementById("input_other_payment_plans").value,
    housing: document.getElementById("input_housing").value,
    existing_credits: parseInt(document.getElementById("input_existing_credits").value) || 1,
    job: document.getElementById("input_job").value,
    num_dependents: parseInt(document.getElementById("input_num_dependents").value) || 1,
    own_telephone: document.getElementById("input_own_telephone").value,
    foreign_worker: document.getElementById("input_foreign_worker").value
  };
}

// ---------------- Dataset & Metrics ----------------
async function loadDatasetAndMetrics() {
  try {
    const res = await fetch("/api/model/metrics");
    const data = await res.json();
    const live = data.live_metrics;
    const paper = data.paper_reported_metrics;
    const cm = live.confusion_matrix;

    document.getElementById("dispAccuracy").innerText = `${live.accuracy}%`;
    document.getElementById("dispPrecision").innerText = `${live.precision_good}%`;
    document.getElementById("dispRecall").innerText = `${live.recall_good}%`;
    document.getElementById("dispRocAuc").innerText = `${live.roc_auc}`;

    // Fill Confusion Matrix
    document.getElementById("cmBadBad").innerText = cm.bad_pred_bad;
    document.getElementById("cmBadGood").innerText = cm.bad_pred_good;
    document.getElementById("cmGoodBad").innerText = cm.good_pred_bad;
    document.getElementById("cmGoodGood").innerText = cm.good_pred_good;

    // Fill Comparison Table
    const tbody = document.getElementById("metricsComparisonTbody");
    tbody.innerHTML = `
      <tr>
        <td><strong>Holdout Cases</strong></td>
        <td>${paper.holdout_cases}</td>
        <td>${live.test_cases}</td>
        <td>0</td>
      </tr>
      <tr>
        <td><strong>Accuracy</strong></td>
        <td>${paper.accuracy}%</td>
        <td>${live.accuracy}%</td>
        <td style="color: ${live.accuracy >= paper.accuracy ? '#15803d' : '#b91c1c'}; font-weight: 600;">
          ${(live.accuracy - paper.accuracy).toFixed(1)}%
        </td>
      </tr>
      <tr>
        <td><strong>Precision (Good Risk)</strong></td>
        <td>${paper.precision_good}%</td>
        <td>${live.precision_good}%</td>
        <td style="color: ${live.precision_good >= paper.precision_good ? '#15803d' : '#b91c1c'}; font-weight: 600;">
          ${(live.precision_good - paper.precision_good).toFixed(1)}%
        </td>
      </tr>
      <tr>
        <td><strong>Recall (Good Risk)</strong></td>
        <td>${paper.recall_good}%</td>
        <td>${live.recall_good}%</td>
        <td style="color: ${live.recall_good >= paper.recall_good ? '#15803d' : '#b91c1c'}; font-weight: 600;">
          ${(live.recall_good - paper.recall_good).toFixed(1)}%
        </td>
      </tr>
      <tr>
        <td><strong>F1-score (Good Risk)</strong></td>
        <td>${paper.f1_good}%</td>
        <td>${live.f1_good}%</td>
        <td style="color: ${live.f1_good >= paper.f1_good ? '#15803d' : '#b91c1c'}; font-weight: 600;">
          ${(live.f1_good - paper.f1_good).toFixed(1)}%
        </td>
      </tr>
      <tr>
        <td><strong>ROC-AUC</strong></td>
        <td>${paper.roc_auc}</td>
        <td>${live.roc_auc}</td>
        <td style="color: ${live.roc_auc >= paper.roc_auc ? '#15803d' : '#b91c1c'}; font-weight: 600;">
          ${(live.roc_auc - paper.roc_auc).toFixed(3)}
        </td>
      </tr>
    `;

    // Render Global Importance Chart
    await renderGlobalImportanceChart();

  } catch (err) {
    console.error("Error loading metrics:", err);
  }
}

async function renderGlobalImportanceChart() {
  try {
    const res = await fetch("/api/model/features");
    const data = await res.json();
    const feats = data.global_importance.slice(0, 10);

    const labels = feats.map(f => f.feature);
    const vals = feats.map(f => f.importance_pct);

    const ctx = document.getElementById("globalImportanceChart");
    if (!ctx) return;

    if (globalImportanceChartInstance) {
      globalImportanceChartInstance.destroy();
    }

    globalImportanceChartInstance = new Chart(ctx, {
      type: "bar",
      data: {
        labels: labels,
        datasets: [{
          label: "Global Random Forest Gini Importance (%)",
          data: vals,
          backgroundColor: "#2563eb",
          borderRadius: 4
        }]
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (context) => ` ${context.parsed.x.toFixed(2)}% impurity reduction`
            }
          }
        },
        scales: {
          x: {
            title: { display: true, text: "Gini Feature Importance (%)" },
            beginAtZero: true
          }
        }
      }
    });
  } catch (err) {
    console.error("Error rendering importance chart:", err);
  }
}

// ---------------- Applicant Prediction ----------------
async function runPrediction() {
  currentApplicantData = getApplicantFromForm();
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ applicant_data: currentApplicantData })
    });
    const data = await res.json();
    currentPredictionResult = data;

    const badge = document.getElementById("predClassBadge");
    if (data.is_good_risk) {
      badge.className = "badge badge-good";
      badge.innerText = "Good Credit Risk";
    } else {
      badge.className = "badge badge-bad";
      badge.innerText = "Bad Credit Risk";
    }

    const pGoodPct = (data.prob_good * 100).toFixed(1);
    const pBadPct = (data.prob_bad * 100).toFixed(1);

    document.getElementById("probGoodVal").innerText = `${pGoodPct}%`;
    document.getElementById("probBadVal").innerText = `${pBadPct}%`;
    document.getElementById("probGoodBar").style.width = `${pGoodPct}%`;
    document.getElementById("probBadBar").style.width = `${pBadPct}%`;

    showToast(`Prediction: ${data.predicted_class} (P(Good)=${pGoodPct}%, P(Bad)=${pBadPct}%)`);

    // Also trigger explanation generation & mode execution
    await executeModeRequest();

  } catch (err) {
    console.error("Prediction error:", err);
  }
}

// ---------------- Research Modes Execution ----------------
async function executeModeRequest() {
  if (!currentApplicantData) {
    currentApplicantData = getApplicantFromForm();
  }
  const modeSelectEl = document.getElementById("modeSelector");
  const intentSelectEl = document.getElementById("intentSelector");
  const reqMode = modeSelectEl ? modeSelectEl.value : "ADAPTIVE";
  const reqIntent = intentSelectEl ? intentSelectEl.value : "why_prediction";

  try {
    const res = await fetch("/api/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        applicant_data: currentApplicantData,
        mode: reqMode,
        intent: reqIntent,
        user_id: "default_user"
      })
    });
    const data = await res.json();

    currentRequestId = data.request_id;
    currentSelectedCandidate = data.selected_candidate;

    const respMode = data.mode;
    const rankingContainer = document.getElementById("rankingTableContainer");
    const scoreBox = document.getElementById("modeScoreDisplay");
    const modeTitle = document.getElementById("modeSelectedTitle");
    const modeBadge = document.getElementById("modeSelectedBadge");
    const modeDesc = document.getElementById("modeSelectedDesc");
    const feedbackBox = document.getElementById("feedbackControlContainer");

    // 1. Configure UI according to research mode
    if (respMode === "STATIC") {
      // STATIC Mode: Fixed Feature Importance Policy
      if (modeBadge) {
        modeBadge.className = "badge badge-neutral";
        modeBadge.innerText = "STATIC Mode — Fixed Policy";
      }
      if (modeTitle) modeTitle.innerText = "Selected: Feature Importance";
      if (modeDesc) modeDesc.innerText = "STATIC Mode employs the predetermined, fixed Feature Importance policy. It always presents the same fixed explanation regardless of conversational intent or user preferences.";

      // Remove candidate ranking table from STATIC mode
      if (rankingContainer) rankingContainer.style.display = "none";

      // Do not display an adaptive rank or adaptive selection score in STATIC mode
      if (scoreBox) scoreBox.style.display = "none";

      // Feedback can still be recorded on Feature Importance, but will not change STATIC's fixed policy
      if (feedbackBox) {
        feedbackBox.style.display = "block";
        const fbHeader = feedbackBox.querySelector("div");
        if (fbHeader) fbHeader.innerText = "Record Feedback on Feature Importance (Persistent profile is updated, but STATIC mode policy remains strictly fixed):";
      }

    } else if (respMode === "FULL") {
      // FULL Mode: Display all six explanation candidates simultaneously without selected winner, rank, or score
      if (modeBadge) {
        modeBadge.className = "badge badge-primary";
        modeBadge.innerText = "FULL Mode — Multi-Candidate Baseline";
      }
      if (modeTitle) modeTitle.innerText = "All Six Eligible Explanation Candidates Presented (N = 6)";
      if (modeDesc) modeDesc.innerText = "FULL Mode simultaneously presents all 6 explanation candidates to demonstrate presentation burden and cognitive volume without selecting an individual candidate or assigning a single selection score.";

      if (scoreBox) scoreBox.style.display = "none";
      if (rankingContainer) rankingContainer.style.display = "none";
      if (feedbackBox) feedbackBox.style.display = "none";

    } else {
      // ADAPTIVE Mode: Multi-Objective Ranking & Personalization
      const topCandObj = (data.candidate_evaluations || []).find(c => c.candidate_type === data.selected_candidate);
      const winnerName = topCandObj ? topCandObj.name : (data.selected_explanation ? data.selected_explanation.title : (data.selected_candidate || "Explanation Candidate"));

      if (modeBadge) {
        modeBadge.className = "badge badge-good";
        modeBadge.innerText = "ADAPTIVE Mode — Personalized Selection";
      }
      if (modeTitle) modeTitle.innerText = `Selected: ${winnerName}`;
      if (modeDesc) modeDesc.innerText = data.mode_description || "Evaluated multi-objective trade-offs across task utility, fidelity, preference, cost, and complexity.";

      // Display normalized score
      if (scoreBox) {
        scoreBox.style.display = "block";
        const scoreValEl = document.getElementById("modeScoreVal");
        if (scoreValEl) scoreValEl.innerText = data.selected_score !== null && data.selected_score !== undefined ? Number(data.selected_score).toFixed(3) : "N/A";
      }

      // Display complete candidate ranking table
      if (rankingContainer) {
        rankingContainer.style.display = "block";
      }
      renderCandidateRankingTable(data.candidate_evaluations, data.selected_candidate);

      // Feedback controls
      if (feedbackBox) {
        feedbackBox.style.display = "block";
        const fbHeader = feedbackBox.querySelector("div");
        if (fbHeader) fbHeader.innerText = "Provide Explanation-Specific Feedback (Affects Future ADAPTIVE Choices):";
      }
    }

    // Render Selected Explanation Card below selection heading (or all 6 for FULL mode)
    renderModePresentationArea(data);

    // Populate the 6 explanations explorer tab as well
    populateAllExplanationsTab(data.presented_explanations || {});

  } catch (err) {
    console.error("Error executing mode request:", err);
  }
}

function renderModePresentationArea(data) {
  const container = document.getElementById("modePresentationArea");
  container.innerHTML = "";

  if (data.mode === "FULL") {
    // Show all presented explanations simultaneously
    let html = `<div class="banner-info" style="margin-bottom: 1.25rem;">
      <strong>FULL Mode (Simultaneous Presentation):</strong> All six functional explanation candidates are displayed below to demonstrate presentation burden and cognitive volume without selecting an individual winner or computing an adaptive score.
    </div>`;
    const order = ["simple_summary", "feature_importance", "shap", "lime", "counterfactual", "technical_explanation"];
    for (const cType of order) {
      if (data.presented_explanations && data.presented_explanations[cType]) {
        html += renderSingleExplanationCard(cType, data.presented_explanations[cType]);
      }
    }
    container.innerHTML = html;
  } else {
    // Single selected explanation
    const expData = data.selected_explanation;
    container.innerHTML = renderSingleExplanationCard(data.selected_candidate, expData);
    document.getElementById("feedbackControlContainer").style.display = "block";
  }
}

function renderSingleExplanationCard(cType, expData) {
  if (!expData) return "";

  if (cType === "simple_summary") {
    const factors = (expData.key_factors || []).map(f => `<li>${f}</li>`).join("");
    return `
      <div class="explanation-card highlighted">
        <h4 style="color: var(--primary); font-size: 1.05rem; margin-bottom: 0.5rem;">${expData.headline}</h4>
        <p style="font-size: 0.88rem; color: #334155; margin-bottom: 0.75rem;">${expData.summary_text}</p>
        <ul style="font-size: 0.82rem; padding-left: 1.25rem; color: #475569;">${factors}</ul>
        <div style="margin-top: 0.5rem; font-size: 0.75rem; color: var(--text-muted);">${expData.caveat}</div>
      </div>
    `;
  } else if (cType === "feature_importance") {
    const rows = (expData.top_features || []).slice(0, 5).map(f => `
      <tr>
        <td><strong>${f.feature}</strong></td>
        <td>${f.importance_pct}%</td>
        <td><span class="badge badge-neutral">${f.applicant_value}</span></td>
      </tr>
    `).join("");
    return `
      <div class="explanation-card highlighted">
        <h4 style="font-size: 1.05rem; margin-bottom: 0.5rem;">${expData.title}</h4>
        <div class="table-responsive">
          <table class="data-table">
            <thead><tr><th>Feature</th><th>Global Gini %</th><th>Applicant Value</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
        <div style="margin-top: 0.5rem; font-size: 0.75rem; color: var(--text-muted);">${expData.caveat}</div>
      </div>
    `;
  } else if (cType === "shap") {
    const topPos = (expData.positive_factors || []).map(f => `<li><strong>${f.feature}</strong> (${f.applicant_value}): +${f.attribution}</li>`).join("") || "<li>None</li>";
    const topNeg = (expData.negative_factors || []).map(f => `<li><strong>${f.feature}</strong> (${f.applicant_value}): ${f.attribution}</li>`).join("") || "<li>None</li>";
    return `
      <div class="explanation-card highlighted">
        <h4 style="font-size: 1.05rem; margin-bottom: 0.5rem;">${expData.title}</h4>
        <div style="font-size: 0.85rem; background: #f8fafc; padding: 0.5rem 0.75rem; border-radius: 4px; margin-bottom: 0.75rem;">
          Base ϕ₀: ${expData.base_value} | Reconstructed P(Good): ${expData.reconstructed_prob} | Error: ${expData.reconstruction_error}
        </div>
        <div class="grid-2" style="font-size: 0.82rem;">
          <div><strong style="color: #15803d;">Top Positive Features:</strong><ul style="padding-left: 1.25rem;">${topPos}</ul></div>
          <div><strong style="color: #b91c1c;">Top Negative Features:</strong><ul style="padding-left: 1.25rem;">${topNeg}</ul></div>
        </div>
        <div style="margin-top: 0.5rem; font-size: 0.75rem; color: var(--text-muted);">${expData.caveat}</div>
      </div>
    `;
  } else if (cType === "lime") {
    const rules = (expData.local_rules || []).slice(0, 5).map(r => `
      <tr><td>${r.rule}</td><td>${r.weight}</td><td>${r.impact}</td></tr>
    `).join("");
    return `
      <div class="explanation-card highlighted">
        <h4 style="font-size: 1.05rem; margin-bottom: 0.5rem;">${expData.title}</h4>
        <div style="font-size: 0.85rem; margin-bottom: 0.5rem;">Local Surrogate R²: <strong>${expData.local_r2}</strong> (Fidelity: ${expData.fidelity})</div>
        <table class="data-table"><thead><tr><th>Rule</th><th>Weight</th><th>Impact</th></tr></thead><tbody>${rules}</tbody></table>
        <div style="margin-top: 0.5rem; font-size: 0.75rem; color: var(--text-muted);">${expData.caveat}</div>
      </div>
    `;
  } else if (cType === "counterfactual") {
    const diffs = (expData.changed_features || []).map(d => `
      <tr><td><strong>${d.feature}</strong></td><td>${d.original_value}</td><td style="color: #15803d; font-weight: 700;">${d.counterfactual_value}</td></tr>
    `).join("");
    return `
      <div class="explanation-card highlighted">
        <h4 style="font-size: 1.05rem; margin-bottom: 0.5rem;">${expData.title}</h4>
        <div class="banner-info" style="margin-bottom: 0.5rem;">
          ${expData.valid_prediction_flip ? '✅ Pipeline Verified Class Flip: Prediction changed from <strong>' + expData.original_prediction + '</strong> to <strong>' + expData.counterfactual_prediction + '</strong>.' : '❌ No valid prediction flip found.'}
        </div>
        <table class="data-table"><thead><tr><th>Feature</th><th>Original</th><th>Counterfactual</th></tr></thead><tbody>${diffs}</tbody></table>
        <div style="margin-top: 0.5rem; font-size: 0.75rem; color: var(--text-muted);">${expData.caveat}</div>
      </div>
    `;
  } else if (cType === "technical_explanation") {
    return `
      <div class="explanation-card highlighted">
        <h4 style="font-size: 1.05rem; margin-bottom: 0.5rem;">${expData.title}</h4>
        <div class="grid-4" style="margin-bottom: 0.75rem;">
          <div class="metric-box"><div class="metric-val" style="font-size: 1.25rem;">${expData.tree_agreement_pct}%</div><div class="metric-lbl">Tree Agreement</div></div>
          <div class="metric-box"><div class="metric-val" style="font-size: 1.25rem;">${expData.tree_prob_variance}</div><div class="metric-lbl">Variance (σ²)</div></div>
          <div class="metric-box"><div class="metric-val" style="font-size: 1.25rem;">${expData.threshold_margin}</div><div class="metric-lbl">Margin</div></div>
          <div class="metric-box"><div class="metric-val" style="font-size: 1.25rem;">${expData.log_odds}</div><div class="metric-lbl">Log Odds</div></div>
        </div>
        <div style="font-size: 0.8rem; color: #475569;">Ensemble size: 50 trees • Bad Risk Votes: ${expData.bad_risk_votes} (${expData.bad_vote_pct}%) • Good Risk Votes: ${expData.good_risk_votes} (${expData.good_vote_pct}%)</div>
        <div style="margin-top: 0.5rem; font-size: 0.75rem; color: var(--text-muted);">${expData.caveat}</div>
      </div>
    `;
  }
  return "";
}

function renderCandidateRankingTable(evaluations, selectedType) {
  const tbody = document.getElementById("candidateRankingTbody");
  if (!tbody) return;
  tbody.innerHTML = "";

  if (!evaluations || evaluations.length === 0) {
    tbody.innerHTML = `<tr><td colspan="10" style="text-align: center; color: var(--text-muted); padding: 1.25rem;">No candidate evaluations found. Click "Execute Selector" to generate ranking.</td></tr>`;
    return;
  }

  evaluations.forEach(cand => {
    const isWinner = cand.candidate_type === selectedType;
    const tr = document.createElement("tr");
    if (isWinner) {
      tr.style.background = "#eff6ff";
    }

    const u = typeof cand.utility === "number" ? cand.utility.toFixed(2) : (cand.utility || "0.00");
    const f = typeof cand.fidelity === "number" ? cand.fidelity.toFixed(2) : (cand.fidelity || "0.00");
    const p = typeof cand.preference === "number" ? cand.preference.toFixed(2) : (cand.preference || "0.00");
    const c = typeof cand.cognitive_cost === "number" ? cand.cognitive_cost.toFixed(2) : (cand.cognitive_cost || "0.00");
    const k = typeof cand.complexity === "number" ? cand.complexity.toFixed(2) : (cand.complexity || "0.00");
    const raw = typeof cand.raw_score === "number" ? cand.raw_score.toFixed(3) : (cand.raw_score || "0.000");
    const norm = typeof cand.norm_score === "number" ? cand.norm_score.toFixed(3) : (cand.norm_score || "0.000");

    tr.innerHTML = `
      <td><strong>#${cand.rank_order}</strong> ${isWinner ? '👑' : ''}</td>
      <td><strong>${cand.name}</strong><br><span style="font-size: 0.72rem; color: var(--text-muted);">${cand.badge || ''}</span></td>
      <td>${u}</td>
      <td>${f}</td>
      <td>${p}</td>
      <td>${c}</td>
      <td>${k}</td>
      <td>${raw}</td>
      <td><strong style="color: ${isWinner ? 'var(--primary)' : 'inherit'};">${norm}</strong></td>
      <td>${cand.is_eligible ? '<span class="badge badge-good">Eligible</span>' : '<span class="badge badge-bad">Ineligible</span>'}</td>
    `;
    tbody.appendChild(tr);
  });
}

// ---------------- 6 Explanations Explorer ----------------
async function generateAllExplanationsView() {
  await executeModeRequest();
}

function populateAllExplanationsTab(explanations) {
  // 1. Simple Summary
  const s = explanations.simple_summary;
  if (s) {
    document.getElementById("summaryHeadline").innerText = s.headline;
    document.getElementById("summaryText").innerText = s.summary_text;
    const ul = document.getElementById("summaryFactorsList");
    ul.innerHTML = (s.key_factors || []).map(f => `<li>${f}</li>`).join("");
  }

  // 2. Feature Importance
  const fi = explanations.feature_importance;
  if (fi && fi.top_features) {
    const tbody = document.getElementById("fiApplicantTbody");
    tbody.innerHTML = fi.top_features.map((f, i) => `
      <tr>
        <td>#${i + 1}</td>
        <td><strong>${f.feature}</strong></td>
        <td>${f.importance_pct}%</td>
        <td><span class="badge badge-neutral">${f.applicant_value}</span></td>
      </tr>
    `).join("");
  }

  // 3. SHAP
  const sh = explanations.shap;
  if (sh) {
    document.getElementById("shapBaseVal").innerText = sh.base_value.toFixed(4);
    document.getElementById("shapReconVal").innerText = sh.reconstructed_prob.toFixed(4);
    document.getElementById("shapActualVal").innerText = sh.actual_model_prob.toFixed(4);
    document.getElementById("shapErrorVal").innerText = sh.reconstruction_error.toFixed(6);
    document.getElementById("shapFidVal").innerText = sh.fidelity.toFixed(3);

    document.getElementById("shapPosDrivers").innerHTML = (sh.positive_factors || []).map(f => `
      <li><strong>${f.feature}</strong>: +${f.attribution} (${f.applicant_value})</li>
    `).join("") || "<li>None</li>";

    document.getElementById("shapNegDrivers").innerHTML = (sh.negative_factors || []).map(f => `
      <li><strong>${f.feature}</strong>: ${f.attribution} (${f.applicant_value})</li>
    `).join("") || "<li>None</li>";

    renderShapChart(sh.top_attributions || []);
  }

  // 4. LIME
  const lm = explanations.lime;
  if (lm) {
    document.getElementById("limeLocalR2").innerText = lm.local_r2.toFixed(4);
    document.getElementById("limeFidelity").innerText = lm.fidelity.toFixed(4);
    const tbody = document.getElementById("limeRulesTbody");
    tbody.innerHTML = (lm.local_rules || []).map(r => `
      <tr>
        <td><strong>${r.rule}</strong></td>
        <td>${r.weight.toFixed(4)}</td>
        <td><span class="badge ${r.weight > 0 ? 'badge-good' : 'badge-bad'}">${r.impact}</span></td>
      </tr>
    `).join("");
  }

  // 5. Counterfactual
  const cf = explanations.counterfactual;
  if (cf) {
    const banner = document.getElementById("cfStatusBanner");
    if (cf.valid_prediction_flip) {
      banner.className = "banner-info";
      banner.innerHTML = `✅ <strong>Revalidated Prediction Flip Found:</strong> In ${cf.changed_feature_count} attribute change(s) across ${cf.attempts_used} attempts.`;
    } else {
      banner.className = "banner-warning";
      banner.innerHTML = `⚠️ <strong>No Valid Prediction Flip Found:</strong> Candidate could not flip prediction within allowable search bounds.`;
    }

    document.getElementById("cfOrigClass").innerText = cf.original_prediction;
    document.getElementById("cfOrigProb").innerText = `P(Good): ${(cf.original_prob_good * 100).toFixed(1)}%`;
    document.getElementById("cfFlippedClass").innerText = cf.counterfactual_prediction;
    document.getElementById("cfFlippedProb").innerText = `P(Good): ${(cf.counterfactual_prob_good * 100).toFixed(1)}%`;

    const tbody = document.getElementById("cfChangesTbody");
    tbody.innerHTML = (cf.changed_features || []).map(d => `
      <tr>
        <td><strong>${d.feature}</strong></td>
        <td>${d.original_value}</td>
        <td style="color: #15803d; font-weight: 700;">${d.counterfactual_value}</td>
      </tr>
    `).join("");
  }

  // 6. Technical
  const tech = explanations.technical_explanation;
  if (tech) {
    document.getElementById("techAgreement").innerText = `${tech.tree_agreement_pct}%`;
    document.getElementById("techVariance").innerText = `${tech.tree_prob_variance.toFixed(4)}`;
    document.getElementById("techMargin").innerText = `${tech.threshold_margin.toFixed(3)}`;
    document.getElementById("techLogOdds").innerText = `${tech.log_odds.toFixed(2)}`;

    document.getElementById("techBadVotes").innerText = tech.bad_risk_votes;
    document.getElementById("techBadVotePct").innerText = `${tech.bad_vote_pct}%`;
    document.getElementById("techGoodVotes").innerText = tech.good_risk_votes;
    document.getElementById("techGoodVotePct").innerText = `${tech.good_vote_pct}%`;
    document.getElementById("techDist").innerText = tech.threshold_margin.toFixed(3);
  }
}

function renderShapChart(attributions) {
  const ctx = document.getElementById("shapWaterfallChart");
  if (!ctx) return;

  const top10 = attributions.slice(0, 10).reverse();
  const labels = top10.map(a => `${a.feature} (${a.applicant_value})`);
  const values = top10.map(a => a.attribution);
  const colors = top10.map(a => a.attribution >= 0 ? '#10b981' : '#ef4444');

  if (shapChartInstance) shapChartInstance.destroy();

  shapChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: labels,
      datasets: [{
        label: "SHAP Local Attribution Value (P(Good Risk) scale)",
        data: values,
        backgroundColor: colors,
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (c) => ` Attribution: ${c.parsed.x > 0 ? '+' : ''}${c.parsed.x.toFixed(4)}`
          }
        }
      },
      scales: {
        x: {
          title: { display: true, text: "Attribution to Good Risk Probability" }
        }
      }
    }
  });
}

// ---------------- Feedback & Personalization ----------------
async function sendFeedback(action, forcedCandidate=null) {
  // Use forcedCandidate (e.g., during demo) if provided, otherwise fall back to currentSelectedCandidate
  const candidateToSend = forcedCandidate || currentSelectedCandidate;
  if (!currentRequestId || !candidateToSend) {
    showToast("Please run an explanation request first before submitting feedback.");
    return;
  }

  if (!currentRequestId || !currentSelectedCandidate) {
    showToast("Please run an explanation request first before submitting feedback.");
    return;
  }

  try {
    const res = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        request_id: currentRequestId,
        candidate_type: candidateToSend,
        action: action,
        user_id: "default_user"
      })
    });
    const data = await res.json();
    showToast(data.message);

    // Refresh preference meters & history
    await loadPreferencesAndHistory();

    // Re-run adaptive selector to display updated ranking immediately
    await executeModeRequest();

  } catch (err) {
    console.error("Feedback submission error:", err);
  }
}

async function loadPreferencesAndHistory() {
  try {
    const [prefRes, histRes] = await Promise.all([
      fetch("/api/preferences?user_id=default_user"),
      fetch("/api/feedback/history?user_id=default_user")
    ]);
    const prefData = await prefRes.json();
    const histData = await histRes.json();

    renderPreferenceMeters(prefData.preferences, prefData.specs);
    renderFeedbackHistoryTable(histData.history);

  } catch (err) {
    console.error("Error loading preferences/history:", err);
  }
}

function renderPreferenceMeters(prefs, specs) {
  const container = document.getElementById("preferencesGridContainer");
  if (!container) return;
  container.innerHTML = "";

  for (const [cType, score] of Object.entries(prefs || {})) {
    const sp = (specs || {})[cType] || { name: cType, badge: "" };
    const pct = (score * 100).toFixed(0);

    const card = document.createElement("div");
    card.className = "metric-box";
    card.style.textAlign = "left";
    card.innerHTML = `
      <div style="display: flex; justify-content: space-between; align-items: center;">
        <strong style="font-size: 0.88rem; color: #1e293b;">${sp.name}</strong>
        <span style="font-size: 0.85rem; font-weight: 700; color: var(--primary);">${score.toFixed(2)}</span>
      </div>
      <div class="progress-bar-bg" style="margin-top: 0.5rem;">
        <div class="progress-bar-fill" style="width: ${pct}%;"></div>
      </div>
      <div style="font-size: 0.7rem; color: var(--text-muted); margin-top: 0.35rem;">${sp.badge}</div>
    `;
    container.appendChild(card);
  }
}

function renderFeedbackHistoryTable(history) {
  const tbody = document.getElementById("feedbackHistoryTbody");
  if (!tbody) return;
  tbody.innerHTML = "";

  if (!history || history.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align: center; color: var(--text-muted);">No feedback records logged yet in SQLite.</td></tr>`;
    return;
  }

  history.forEach(r => {
    const delta = r.updated_preference - r.prior_preference;
    const deltaStr = delta > 0 ? `+${delta.toFixed(2)}` : delta < 0 ? `${delta.toFixed(2)}` : `0.00`;
    const deltaColor = delta > 0 ? '#15803d' : delta < 0 ? '#b91c1c' : '#64748b';

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>#${r.id}</td>
      <td style="font-size: 0.75rem; color: var(--text-muted);">${r.created_at}</td>
      <td><strong>${r.candidate_type}</strong></td>
      <td><span class="badge ${r.action === 'Useful' ? 'badge-good' : r.action === 'Not Useful' ? 'badge-bad' : 'badge-neutral'}">${r.action}</span></td>
      <td>${r.prior_preference.toFixed(2)}</td>
      <td><strong>${r.updated_preference.toFixed(2)}</strong></td>
      <td style="color: ${deltaColor}; font-weight: 700;">${deltaStr}</td>
    `;
    tbody.appendChild(tr);
  });
}

async function resetUserPreferencesAction() {
  try {
    const res = await fetch("/api/preferences/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: "default_user" })
    });
    const data = await res.json();
    showToast(data.message);
    await loadPreferencesAndHistory();
    await executeModeRequest();
  } catch (err) {
    console.error("Error resetting preferences:", err);
  }
}

async function demonstrateRankingShift() {
  showToast("Demonstrating ranking shift: Applying 3 Not Useful votes to Simple Summary & 3 Useful votes to SHAP...");
  
  if (!currentApplicantData) {
    currentApplicantData = getApplicantFromForm();
  }
  if (!currentRequestId) {
    try {
      const predRes = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ applicant_data: currentApplicantData })
      });
      const predData = await predRes.json();
      currentRequestId = predData.prediction_id || "demo_req";
    } catch(e) {
      currentRequestId = "demo_req";
    }
  }

  // Submit 3 negative feedback on simple_summary (-0.18 each)
  for (let i = 0; i < 3; i++) {
    await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        request_id: currentRequestId || "demo_req",
        candidate_type: "simple_summary",
        action: "Not Useful",
        user_id: "default_user"
      })
    });
  }

  // Submit 3 positive feedback on shap (+0.18 each)
  for (let i = 0; i < 3; i++) {
    await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        request_id: currentRequestId || "demo_req",
        candidate_type: "shap",
        action: "Useful",
        user_id: "default_user"
      })
    });
  }

  // Refresh preference meters & history
  await loadPreferencesAndHistory();

  // Ensure mode selector is ADAPTIVE and run executeModeRequest
  const modeSel = document.getElementById("modeSelector");
  if (modeSel) modeSel.value = "ADAPTIVE";
  await executeModeRequest();
  switchTab("modes");

  showToast("Ranking shift demonstration complete! Ranking table updated with new preference weights.");
}

// ---------------- Research Dashboard ----------------
async function loadDashboardData() {
  try {
    const res = await fetch("/api/dashboard");
    const data = await res.json();
    const live = data.current_implementation_live;

    document.getElementById("dashLivePreds").innerText = live.predictions_evaluated;
    document.getElementById("dashLiveCands").innerText = live.candidate_records;
    document.getElementById("dashLiveFeedback").innerText = live.recorded_feedback_ratings;
    document.getElementById("dashLiveRequests").innerText = live.tracked_selector_requests;

    document.getElementById("dashLiveAdaptive").innerText = `${live.adaptive_requests}`;
    document.getElementById("dashLiveStatic").innerText = `${live.static_requests}`;
    document.getElementById("dashLiveFull").innerText = `${live.full_requests}`;

    document.getElementById("dashLiveAdaptiveScore").innerText = live.adaptive_mean_objective !== null ? live.adaptive_mean_objective.toFixed(3) : "N/A";
    document.getElementById("dashLiveStaticScore").innerText = live.static_mean_objective !== null ? live.static_mean_objective.toFixed(3) : "N/A";

  } catch (err) {
    console.error("Error loading dashboard data:", err);
  }
}
