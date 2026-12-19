/*
 * Sales Intelligence & AI Forecasting Platform (v3.0)
 * Enterprise Dashboard Modules:
 *  - Deep Analytics (Sub-categories, Segments, Shipping, States, Discount Elasticity, Loss Products)
 *  - Customer RFM Segmentation Suite & VIP Explorer
 *  - Interactive What-If Scenario Simulator
 *  - Auto-Insights & Z-Score Anomaly Detector
 *  - Model Feature Importance & Forecast Breakdown
 */

(function () {
  const charts = {};
  let cachedCustomers = [];
  const loadedViews = new Set();

  function money(v) {
    const n = Number(v) || 0;
    const sign = n < 0 ? "-" : "";
    return `${sign}$${Math.abs(n).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  }

  function compactMoney(v) {
    const n = Number(v) || 0;
    const sign = n < 0 ? "-" : "";
    const a = Math.abs(n);
    if (a >= 1e6) return `${sign}$${(a / 1e6).toFixed(2)}M`;
    if (a >= 1e3) return `${sign}$${(a / 1e3).toFixed(1)}K`;
    return `${sign}$${a.toFixed(0)}`;
  }

  function destroyChart(key) {
    if (charts[key]) {
      charts[key].destroy();
      charts[key] = null;
    }
  }

  function resizeChart(key) {
    if (charts[key]) charts[key].resize();
  }

  // ------------------------------------------------------------------
  // 1. DEEP ANALYTICS SUITE
  // ------------------------------------------------------------------
  async function loadDeepAnalytics(force = false) {
    if (loadedViews.has("deep") && !force) return;

    const reg = document.getElementById("deep-filter-region")?.value || "";
    const cat = document.getElementById("deep-filter-category")?.value || "";
    const yr = document.getElementById("deep-filter-year")?.value || "";
    const params = new URLSearchParams();
    if (reg) params.set("region", reg);
    if (cat) params.set("category", cat);
    if (yr) params.set("year", yr);
    const qs = params.toString() ? `?${params.toString()}` : "";

    try {
      const [subcats, segments, statesShip, discounts] = await Promise.all([
        fetch(`/api/analytics/subcategories${qs}`).then(r => r.json()),
        fetch(`/api/analytics/segments${qs}`).then(r => r.json()),
        fetch(`/api/analytics/states${qs}`).then(r => r.json()),
        fetch(`/api/analytics/discounts${qs}`).then(r => r.json()),
      ]);

      // KPI Strip
      document.getElementById("deep-kpi-loss").innerText = money(discounts.total_loss_amount);
      document.getElementById("deep-kpi-loss-orders").innerText = `${discounts.loss_orders.toLocaleString()} orders (${discounts.loss_lines_pct}% lines)`;
      document.getElementById("deep-kpi-subcats").innerText = subcats.length;
      const topSub = subcats[0];
      document.getElementById("deep-kpi-top-sub").innerText = topSub ? `${topSub.sub_category} (${compactMoney(topSub.sales)})` : "-";
      const fastShip = [...statesShip.shipping_modes].sort((a, b) => a.avg_ship_days - b.avg_ship_days)[0];
      document.getElementById("deep-kpi-fast-ship").innerText = fastShip ? `${fastShip.ship_mode}` : "-";
      document.getElementById("deep-kpi-fast-days").innerText = fastShip ? `${fastShip.avg_ship_days} avg days` : "-";

      // Sub-Category Horizontal Bar Chart
      destroyChart("subcat");
      const scCtx = document.getElementById("chart-subcategories").getContext("2d");
      charts.subcat = new Chart(scCtx, {
        type: "bar",
        data: {
          labels: subcats.map(s => s.sub_category),
          datasets: [
            { label: "Sales ($)", data: subcats.map(s => s.sales), backgroundColor: "rgba(37, 99, 235, 0.85)", borderRadius: 4 },
            { label: "Profit ($)", data: subcats.map(s => s.profit), backgroundColor: subcats.map(s => s.profit >= 0 ? "rgba(16, 185, 129, 0.85)" : "rgba(239, 68, 68, 0.85)"), borderRadius: 4 },
          ],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "top" } },
          scales: { x: { ticks: { callback: v => compactMoney(v) } } },
        },
      });

      // Discount Elasticity Chart
      destroyChart("discount");
      const dCtx = document.getElementById("chart-discounts").getContext("2d");
      charts.discount = new Chart(dCtx, {
        type: "bar",
        data: {
          labels: discounts.bands.map(b => b.band),
          datasets: [
            { label: "Profit ($)", data: discounts.bands.map(b => b.profit), backgroundColor: discounts.bands.map(b => b.profit >= 0 ? "rgba(16, 185, 129, 0.85)" : "rgba(239, 68, 68, 0.85)"), borderRadius: 6, yAxisID: "y" },
            { label: "Margin %", data: discounts.bands.map(b => b.margin_pct), type: "line", borderColor: "#f59e0b", backgroundColor: "#f59e0b", tension: 0.3, yAxisID: "y1" },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: { position: "left", ticks: { callback: v => compactMoney(v) } },
            y1: { position: "right", grid: { drawOnChartArea: false }, ticks: { callback: v => `${v}%` } },
          },
        },
      });

      // Segment Donut Chart
      destroyChart("segment");
      const segCtx = document.getElementById("chart-segments").getContext("2d");
      charts.segment = new Chart(segCtx, {
        type: "doughnut",
        data: {
          labels: segments.map(s => `${s.segment} (${s.sales_share_pct}%)`),
          datasets: [{ data: segments.map(s => s.sales), backgroundColor: ["#2563eb", "#10b981", "#8b5cf6"], borderWidth: 2 }],
        },
        options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "bottom" } } },
      });

      // Shipping Mode Table
      const shipBody = document.getElementById("shipping-table-body");
      shipBody.innerHTML = statesShip.shipping_modes.map(m => `
        <tr class="hover:bg-slate-50">
          <td class="py-2.5 px-3 font-bold text-slate-800">${m.ship_mode}</td>
          <td class="py-2.5 px-3 text-right">${m.orders.toLocaleString()}</td>
          <td class="py-2.5 px-3 text-right">${m.avg_ship_days} d</td>
          <td class="py-2.5 px-3 text-right">${money(m.sales)}</td>
          <td class="py-2.5 px-3 text-right font-semibold ${m.margin_pct >= 12 ? "text-emerald-600" : "text-amber-600"}">${m.margin_pct}%</td>
        </tr>
      `).join("");

      // Top States Table
      const stBody = document.getElementById("states-table-body");
      stBody.innerHTML = statesShip.top_states.map(s => `
        <tr class="hover:bg-slate-50">
          <td class="py-2.5 px-3 font-bold text-slate-800">${s.state}</td>
          <td class="py-2.5 px-3 text-slate-500">${s.region}</td>
          <td class="py-2.5 px-3 text-right">${money(s.sales)}</td>
          <td class="py-2.5 px-3 text-right font-semibold ${s.profit >= 0 ? "text-emerald-600" : "text-red-600"}">${money(s.profit)}</td>
          <td class="py-2.5 px-3 text-right">${s.margin_pct}%</td>
        </tr>
      `).join("");

      // Loss-Making Products Table
      const lossBody = document.getElementById("loss-products-body");
      lossBody.innerHTML = discounts.top_loss_products.map(p => `
        <tr class="hover:bg-red-50/40">
          <td class="py-2.5 px-3 font-semibold text-slate-800 max-w-xs truncate" title="${p.product_name}">${p.product_name}</td>
          <td class="py-2.5 px-3 text-slate-500">${p.sub_category}</td>
          <td class="py-2.5 px-3 text-right">${money(p.sales)}</td>
          <td class="py-2.5 px-3 text-right font-bold text-red-600">${money(p.profit)}</td>
          <td class="py-2.5 px-3 text-right"><span class="px-2 py-0.5 rounded bg-red-100 text-red-700 font-bold">${p.avg_discount_pct}%</span></td>
        </tr>
      `).join("");

      loadedViews.add("deep");
    } catch (err) {
      console.error("Deep analytics load failed:", err);
    }
  }

  // ------------------------------------------------------------------
  // 2. CUSTOMER RFM SEGMENTATION SUITE
  // ------------------------------------------------------------------
  function renderCustomerRows(list) {
    const body = document.getElementById("rfm-customers-body");
    const badgeMap = {
      "Champions": "bg-emerald-100 text-emerald-800",
      "Loyal Customers": "bg-blue-100 text-blue-800",
      "Potential Loyalists": "bg-indigo-100 text-indigo-800",
      "At Risk": "bg-amber-100 text-amber-800",
      "Hibernating": "bg-red-100 text-red-800",
      "Needs Attention": "bg-slate-200 text-slate-700",
    };
    body.innerHTML = list.map(c => `
      <tr class="hover:bg-slate-50">
        <td class="py-2.5 px-3 font-bold text-slate-800">${c.customer_name}</td>
        <td class="py-2.5 px-3 text-slate-500">${c.segment}</td>
        <td class="py-2.5 px-3"><span class="px-2 py-0.5 rounded-full text-[10px] font-extrabold ${badgeMap[c.rfm_segment] || badgeMap["Needs Attention"]}">${c.rfm_segment}</span></td>
        <td class="py-2.5 px-3 text-right">${c.recency_days} d</td>
        <td class="py-2.5 px-3 text-right">${c.frequency}</td>
        <td class="py-2.5 px-3 text-right font-bold text-slate-900">${money(c.monetary)}</td>
        <td class="py-2.5 px-3 text-right font-semibold ${c.profit >= 0 ? "text-emerald-600" : "text-red-600"}">${money(c.profit)}</td>
        <td class="py-2.5 px-3 text-center"><span class="font-mono font-bold bg-slate-100 px-2 py-0.5 rounded">${c.rfm_score}/12</span></td>
      </tr>
    `).join("");
  }

  async function loadCustomerRFM(force = false) {
    if (loadedViews.has("rfm") && !force) return;
    try {
      const data = await fetch("/api/analytics/customers?top_n=50").then(r => r.json());
      cachedCustomers = data.top_customers || [];

      document.getElementById("rfm-total-customers").innerText = (data.total_customers || 0).toLocaleString();
      document.getElementById("rfm-avg-ltv").innerText = money(data.avg_ltv);
      document.getElementById("rfm-avg-orders").innerText = data.avg_orders_per_customer;
      const champs = data.segments.find(s => s.rfm_segment === "Champions");
      document.getElementById("rfm-champions-count").innerText = champs ? `${champs.customers} (${champs.share_pct}%)` : "0";

      destroyChart("rfmCount");
      charts.rfmCount = new Chart(document.getElementById("chart-rfm-count").getContext("2d"), {
        type: "doughnut",
        data: {
          labels: data.segments.map(s => `${s.rfm_segment} (${s.customers})`),
          datasets: [{ data: data.segments.map(s => s.customers), backgroundColor: ["#10b981", "#2563eb", "#6366f1", "#f59e0b", "#ef4444", "#94a3b8"] }],
        },
        options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "bottom" } } },
      });

      destroyChart("rfmRev");
      charts.rfmRev = new Chart(document.getElementById("chart-rfm-revenue").getContext("2d"), {
        type: "bar",
        data: {
          labels: data.segments.map(s => s.rfm_segment),
          datasets: [
            { label: "Revenue ($)", data: data.segments.map(s => s.revenue), backgroundColor: "rgba(37, 99, 235, 0.85)", borderRadius: 6 },
            { label: "Profit ($)", data: data.segments.map(s => s.profit), backgroundColor: "rgba(16, 185, 129, 0.85)", borderRadius: 6 },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: { y: { ticks: { callback: v => compactMoney(v) } } },
        },
      });

      renderCustomerRows(cachedCustomers.slice(0, 25));
      loadedViews.add("rfm");
    } catch (err) {
      console.error("RFM load failed:", err);
    }
  }

  function filterCustomers() {
    const q = (document.getElementById("rfm-search-input")?.value || "").toLowerCase().trim();
    const list = q
      ? cachedCustomers.filter(c => c.customer_name.toLowerCase().includes(q) || c.rfm_segment.toLowerCase().includes(q) || c.segment.toLowerCase().includes(q))
      : cachedCustomers.slice(0, 25);
    renderCustomerRows(list);
  }

  // ------------------------------------------------------------------
  // 3. WHAT-IF SCENARIO SIMULATOR
  // ------------------------------------------------------------------
  async function runSimulator() {
    const year = parseInt(document.getElementById("sim-year").value, 10);
    const growth = parseFloat(document.getElementById("sim-growth").value);
    const discount = parseFloat(document.getElementById("sim-discount").value);
    const q4 = parseFloat(document.getElementById("sim-q4").value);
    const margin = parseFloat(document.getElementById("sim-margin").value);

    document.getElementById("sim-growth-val").innerText = `${growth >= 0 ? "+" : ""}${growth}%`;
    document.getElementById("sim-discount-val").innerText = `${discount >= 0 ? "+" : ""}${discount}%`;
    document.getElementById("sim-q4-val").innerText = `${q4 >= 0 ? "+" : ""}${q4}%`;
    document.getElementById("sim-margin-val").innerText = `${margin >= 0 ? "+" : ""}${margin} pts`;

    try {
      const res = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_year: year,
          growth_rate_pct: growth,
          discount_delta_pct: discount,
          q4_boost_pct: q4,
          margin_shift_pct: margin,
        }),
      });
      const data = await res.json();
      const s = data.summary;

      document.getElementById("sim-base-sales").innerText = money(s.baseline_sales);
      document.getElementById("sim-scen-sales").innerText = money(s.scenario_sales);
      const sdEl = document.getElementById("sim-sales-delta");
      sdEl.innerText = `${s.sales_delta >= 0 ? "+" : ""}${money(s.sales_delta)} (${s.sales_delta_pct >= 0 ? "+" : ""}${s.sales_delta_pct}%)`;
      sdEl.className = `text-xs font-bold mt-1 ${s.sales_delta >= 0 ? "text-emerald-600" : "text-red-600"}`;

      document.getElementById("sim-scen-profit").innerText = money(s.scenario_profit);
      const pdEl = document.getElementById("sim-profit-delta");
      pdEl.innerText = `${s.profit_delta >= 0 ? "+" : ""}${money(s.profit_delta)} (${s.profit_delta_pct >= 0 ? "+" : ""}${s.profit_delta_pct}%)`;
      pdEl.className = `text-xs font-bold mt-1 ${s.profit_delta >= 0 ? "text-emerald-600" : "text-red-600"}`;

      document.getElementById("sim-scen-margin").innerText = `${s.scenario_margin_pct}%`;

      destroyChart("sim");
      charts.sim = new Chart(document.getElementById("chart-simulator").getContext("2d"), {
        type: "line",
        data: {
          labels: data.monthly.map(m => m.month),
          datasets: [
            { label: `Baseline Sales (${year})`, data: data.monthly.map(m => m.baseline_sales), borderColor: "#94a3b8", borderDash: [5, 5], tension: 0.3, fill: false },
            { label: `Scenario Sales (${year})`, data: data.monthly.map(m => m.scenario_sales), borderColor: "#2563eb", backgroundColor: "rgba(37, 99, 235, 0.12)", tension: 0.3, fill: true },
            { label: `Scenario Profit (${year})`, data: data.monthly.map(m => m.scenario_profit), borderColor: "#10b981", tension: 0.3, fill: false },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: { y: { ticks: { callback: v => compactMoney(v) } } },
        },
      });
      loadedViews.add("sim");
    } catch (err) {
      console.error("Simulation failed:", err);
    }
  }

  function resetSimulator() {
    document.getElementById("sim-year").value = "2019";
    document.getElementById("sim-growth").value = "12";
    document.getElementById("sim-discount").value = "0";
    document.getElementById("sim-q4").value = "0";
    document.getElementById("sim-margin").value = "0";
    runSimulator();
  }

  // ------------------------------------------------------------------
  // 4. AUTO-INSIGHTS & ANOMALY DETECTOR
  // ------------------------------------------------------------------
  async function loadInsightsAndAnomalies() {
    const z = parseFloat(document.getElementById("anom-z-slider")?.value || "2.0");
    document.getElementById("anom-z-val").innerText = `${z.toFixed(1)}σ`;

    try {
      const [insights, anom] = await Promise.all([
        fetch("/api/analytics/insights").then(r => r.json()),
        fetch(`/api/analytics/anomalies?z_threshold=${z}`).then(r => r.json()),
      ]);

      const toneStyles = {
        positive: "bg-emerald-50 border-emerald-200 text-emerald-950",
        danger: "bg-red-50 border-red-200 text-red-950",
        warning: "bg-amber-50 border-amber-200 text-amber-950",
        info: "bg-blue-50 border-blue-200 text-blue-950",
      };
      const iconMap = {
        positive: "fa-arrow-trend-up text-emerald-600",
        danger: "fa-triangle-exclamation text-red-600",
        warning: "fa-bolt text-amber-600",
        info: "fa-circle-info text-blue-600",
      };

      document.getElementById("insights-grid").innerHTML = insights.map(i => `
        <div class="rounded-xl p-4 border ${toneStyles[i.tone] || toneStyles.info}">
          <div class="flex items-center gap-2 text-xs font-extrabold uppercase tracking-wide opacity-75">
            <i class="fa-solid ${iconMap[i.tone] || iconMap.info}"></i>
            <span>${i.category}</span>
          </div>
          <h4 class="font-black text-sm mt-1.5">${i.title}</h4>
          <p class="text-xs opacity-85 mt-1 leading-relaxed">${i.detail}</p>
        </div>
      `).join("");

      document.getElementById("anom-daily-count").innerText = anom.daily_stats.anomaly_count;
      document.getElementById("anom-monthly-count").innerText = anom.monthly_stats.anomaly_count;
      document.getElementById("anom-daily-mean").innerText = money(anom.daily_stats.mean_sales);

      const dailyList = anom.daily_anomalies || [];
      document.getElementById("anomalies-table-body").innerHTML = dailyList.length
        ? dailyList.map(a => `
          <tr class="hover:bg-slate-50">
            <td class="py-2.5 px-3 font-mono font-bold text-slate-800">${a.period}</td>
            <td class="py-2.5 px-3"><span class="px-2 py-0.5 rounded-full text-[10px] font-extrabold ${a.type === "Spike" ? "bg-emerald-100 text-emerald-800" : "bg-red-100 text-red-800"}">${a.type}</span></td>
            <td class="py-2.5 px-3 text-right font-bold">${money(a.sales)}</td>
            <td class="py-2.5 px-3 text-right ${a.profit >= 0 ? "text-emerald-600" : "text-red-600"}">${money(a.profit)}</td>
            <td class="py-2.5 px-3 text-right">${a.orders}</td>
            <td class="py-2.5 px-3 text-right font-mono font-bold">${a.z_score > 0 ? "+" : ""}${a.z_score}σ</td>
            <td class="py-2.5 px-3 text-right"><span class="text-[10px] font-bold uppercase ${a.severity === "Critical" ? "text-red-600" : "text-amber-600"}">${a.severity}</span></td>
          </tr>
        `).join("")
        : `<tr><td colspan="7" class="py-6 text-center text-slate-400">No anomalies detected at ${z.toFixed(1)}σ threshold.</td></tr>`;

      destroyChart("anomalies");
      charts.anomalies = new Chart(document.getElementById("chart-anomalies").getContext("2d"), {
        type: "bar",
        data: {
          labels: dailyList.slice(0, 15).map(a => a.period),
          datasets: [{
            label: "Anomaly Sales ($)",
            data: dailyList.slice(0, 15).map(a => a.sales),
            backgroundColor: dailyList.slice(0, 15).map(a => a.severity === "Critical" ? "rgba(239, 68, 68, 0.85)" : "rgba(245, 158, 11, 0.85)"),
            borderRadius: 6,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: { y: { ticks: { callback: v => compactMoney(v) } } },
        },
      });
      loadedViews.add("insights");
    } catch (err) {
      console.error("Insights/Anomalies load failed:", err);
    }
  }

  // ------------------------------------------------------------------
  // 5. FORECAST BREAKDOWN (CATEGORY & REGION) IN MODELS TAB
  // ------------------------------------------------------------------
  async function loadForecastBreakdown() {
    const year = parseInt(document.getElementById("breakdown-year")?.value || "2019", 10);
    try {
      const data = await fetch("/api/forecast/breakdown", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ year }),
      }).then(r => r.json());

      document.getElementById("breakdown-total-label").innerText = `${data.period}: ${money(data.total_sales)} projected sales | ${money(data.total_profit)} projected profit`;

      destroyChart("bdCat");
      charts.bdCat = new Chart(document.getElementById("chart-breakdown-cat").getContext("2d"), {
        type: "bar",
        data: {
          labels: data.by_category.map(c => `${c.name} (${c.share_pct}%)`),
          datasets: [
            { label: "Projected Sales", data: data.by_category.map(c => c.sales), backgroundColor: "rgba(37, 99, 235, 0.85)", borderRadius: 6 },
            { label: "Projected Profit", data: data.by_category.map(c => c.profit), backgroundColor: "rgba(16, 185, 129, 0.85)", borderRadius: 6 },
          ],
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { ticks: { callback: v => compactMoney(v) } } } },
      });

      destroyChart("bdReg");
      charts.bdReg = new Chart(document.getElementById("chart-breakdown-reg").getContext("2d"), {
        type: "bar",
        data: {
          labels: data.by_region.map(r => `${r.name} (${r.share_pct}%)`),
          datasets: [
            { label: "Projected Sales", data: data.by_region.map(r => r.sales), backgroundColor: "rgba(99, 102, 241, 0.85)", borderRadius: 6 },
            { label: "Projected Profit", data: data.by_region.map(r => r.profit), backgroundColor: "rgba(16, 185, 129, 0.85)", borderRadius: 6 },
          ],
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { ticks: { callback: v => compactMoney(v) } } } },
      });
    } catch (err) {
      console.error("Forecast breakdown failed:", err);
    }
  }

  // Expose handlers globally
  window.enterprise = {
    loadDeepAnalytics,
    loadCustomerRFM,
    filterCustomers,
    runSimulator,
    resetSimulator,
    loadInsightsAndAnomalies,
    loadForecastBreakdown,
    resizeAll() {
      Object.keys(charts).forEach(resizeChart);
    },
  };
})();
