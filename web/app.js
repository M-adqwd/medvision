/* MedVision 前端 —— 无框架单页。
   原则：每次渲染都从服务端重取，不维护本地缓存；所有错误走后端统一信封。
*/
(function () {
  "use strict";

  const S = {
    route: "overview",
    datasets: [],
    splits: {},
    runs: [],
    models: [],
    curDataset: null,
    curRun: null,
    curModel: null,
    timer: null,
  };

  /* ---------------- 基础工具 ---------------- */
  const $ = (sel, root) => (root || document).querySelector(sel);
  const esc = (s) =>
    String(s == null ? "" : s).replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
    );
  const pct = (v, d) => (v == null || isNaN(v) ? "—" : (v * 100).toFixed(d == null ? 1 : d) + "%");
  const num = (v) => (v == null ? "—" : Number(v).toLocaleString("zh-CN"));
  const fixed = (v, n) => (v == null || isNaN(v) ? "—" : Number(v).toFixed(n == null ? 3 : n));

  async function api(method, path, body) {
    const opt = { method, headers: {} };
    if (body !== undefined) {
      opt.headers["Content-Type"] = "application/json";
      opt.body = JSON.stringify(body);
    }
    const r = await fetch(path, opt);
    if (r.status === 401) { location.href = "/login"; throw new Error("未登录"); }
    let data = null;
    try { data = await r.json(); } catch (e) { data = null; }
    if (!r.ok) {
      const err = (data && data.error) || { code: "E" + r.status, message: "请求失败", hint: "" };
      toast(err, true);
      throw new Error(err.message);
    }
    return data;
  }

  function toast(err, bad) {
    const box = $("#toast");
    const el = document.createElement("div");
    el.className = "toast" + (bad ? " bad" : "");
    el.innerHTML =
      (err.code ? `<div class="code">${esc(err.code)}</div>` : "") +
      `<div class="msg">${esc(err.message || err)}</div>` +
      (err.hint ? `<div class="hint">${esc(err.hint)}</div>` : "");
    box.appendChild(el);
    setTimeout(() => el.remove(), bad ? 7000 : 3200);
  }

  const TAGS = {
    pass: "ok", production: "solid", done: "ok", candidate: "",
    warn: "warn", running: "warn", needs_fix: "bad", blocked: "bad",
    failed: "bad", rejected: "bad", archived: "", pending: "", queued: "",
  };
  const tag = (text, kind) =>
    `<span class="tag ${TAGS[kind || text] || ""}">${esc(text)}</span>`;

  /* ---------------- 路由 ---------------- */
  const TITLES = {
    overview: ["概览", "数据集 · 训练 · 评估 · 发布 全链路状态"],
    data: ["数据集", "索引 → 画像 → 门禁 → 切分"],
    train: ["训练", "训练准入 → 微调 → 测试集评估"],
    eval: ["评估", "混淆矩阵 · 分类指标 · 基线对照"],
    models: ["模型", "发布门 → 模型包 → 推理"],
  };

  function go(route) {
    S.route = route;
    document.querySelectorAll("#nav a").forEach((a) =>
      a.classList.toggle("on", a.dataset.r === route));
    const [t, sub] = TITLES[route] || ["", ""];
    $("#page-title").textContent = t;
    $("#page-meta").textContent = sub;
    render();
  }

  async function refreshCounts() {
    try {
      const o = await api("GET", "/api/overview");
      $("#n-ds").textContent = o.datasets || "";
      $("#n-run").textContent = o.runs || "";
      $("#n-mdl").textContent = o.models || "";
      $("#f-status").textContent = "在线";
      return o;
    } catch (e) {
      $("#f-status").textContent = "离线";
      return null;
    }
  }

  /* ---------------- 渲染入口 ---------------- */
  async function render() {
    const view = $("#view");
    try {
      if (S.route === "overview") await viewOverview(view);
      else if (S.route === "data") await viewData(view);
      else if (S.route === "train") await viewTrain(view);
      else if (S.route === "eval") await viewEval(view);
      else if (S.route === "models") await viewModels(view);
    } catch (e) {
      view.innerHTML = `<div class="empty">加载失败：${esc(e.message)}</div>`;
    }
    refreshCounts();
  }

  /* ================= 概览 ================= */
  async function viewOverview(view) {
    const o = await api("GET", "/api/overview");
    const ds = o.recent_datasets || [];
    view.innerHTML = `
      <p class="eyebrow">System Status</p>
      <h3 class="sec">平台概览</h3>
      <p class="lede">医学影像模型的完整链路：数据进来先做索引与画像，画像不过门禁不进训练；切分按患者分组隔离，测试集只用于最终评估；发布必须同时满足主指标下限与阳性召回下限。</p>
      <div class="grid-stats">
        <div class="stat"><div class="k">数据集</div><div class="v">${num(o.datasets)}</div>
          <div class="s">${num(o.samples)} 张影像</div></div>
        <div class="stat"><div class="k">训练任务</div><div class="v">${num(o.runs)}</div>
          <div class="s">${o.runs_running ? o.runs_running + " 个运行中" : "全部结束"}</div></div>
        <div class="stat"><div class="k">模型</div><div class="v">${num(o.models)}</div>
          <div class="s">${num(o.production)} 个生产</div></div>
        <div class="stat"><div class="k">算力</div><div class="v">CPU</div>
          <div class="s">20 逻辑核 · 无 GPU</div></div>
      </div>
      <hr class="rule">
      <p class="eyebrow">Recent Runs</p>
      <h3 class="sec">最近训练</h3>
      ${o.recent_runs && o.recent_runs.length ? runsTable(o.recent_runs) :
        `<div class="empty">还没有训练任务。先到「数据集」确认门禁，再切分训练。</div>`}
      <hr class="rule">
      <p class="eyebrow">Datasets</p>
      <h3 class="sec">数据集</h3>
      ${ds.length ? datasetsTable(ds) : `<div class="empty">还没有数据集</div>`}
    `;
    bindRunRows(view);
  }

  /* ================= 数据集 ================= */
  function datasetsTable(list) {
    return `<table class="t"><thead><tr>
      <th>名称</th><th>任务</th><th class="num">样本</th><th class="num">类别</th>
      <th>门禁</th><th>创建时间</th></tr></thead><tbody>
      ${list.map((d) => `<tr data-ds="${d.id}" style="cursor:pointer">
        <td>${esc(d.name)}<div class="s" style="font-family:var(--mono);font-size:10.5px;color:var(--ink-3)">${esc(d.id)}</div></td>
        <td>${esc(d.task || "")}</td>
        <td class="num">${num(d.n_samples)}</td>
        <td class="num">${num(d.n_classes)}</td>
        <td>${tag(d.gate_status || "pending")}</td>
        <td class="num">${esc((d.created_at || "").slice(0, 16))}</td>
      </tr>`).join("")}
    </tbody></table>`;
  }

  async function viewData(view) {
    S.datasets = await api("GET", "/api/datasets");
    let unified = [];
    try { unified = await api("GET", "/api/unified"); } catch (e) { /* 旧版本无此接口 */ }
    view.innerHTML = `
      <p class="eyebrow">G0 · Ingest</p>
      <h3 class="sec">数据集</h3>
      <p class="lede">登记后立即扫描全量文件：魔数校验、损坏检测、内容哈希去重（含增广副本识别）、患者 ID 抽取、类别分布画像。门禁不通过的数据集不允许训练。</p>
      <div class="form-row" style="grid-template-columns:1fr 1fr 1.4fr 1.4fr auto;align-items:end;margin-bottom:8px">
        <div class="field"><label>名称</label><input id="ds-name" type="text" placeholder="肺炎 Chest X-Ray"></div>
        <div class="field"><label>任务</label>
          <select id="ds-task">
            <option value="image_classification">图像分类</option>
            <option value="image_multilabel">多标签分类</option>
          </select></div>
        <div class="field"><label>图像根目录（类别名/图片）</label><input id="ds-path" type="text" placeholder="D:/data/chest_xray"></div>
        <div class="field"><label>manifest.csv（可选，带 patient_id）</label><input id="ds-manifest" type="text" placeholder="D:/data/chest_xray/manifest.csv"></div>
        <div><button class="btn" id="ds-add">登记并扫描</button></div>
      </div>

      <hr class="rule">
      <p class="eyebrow">Preprocess · Unified Contract v1.0</p>
      <h3 class="sec">统一中间层</h3>
      <p class="lede">任意结构数据集 → 统一训练就绪产物（images + manifest + split + profile）。full 路线走九道工序（清洗/去重/降档/裁边/模态灰度/患者级切分），ready 路线只校验不动像素。产物可一键导入平台直接训练。</p>
      <div class="form-row" style="grid-template-columns:1fr 0.9fr 1.5fr 0.9fr 0.7fr auto;align-items:end;margin-bottom:8px">
        <div class="field"><label>产物名称</label><input id="uf-name" type="text" placeholder="nih_cxr"></div>
        <div class="field"><label>来源类型</label>
          <select id="uf-kind">
            <option value="directory">类别目录</option>
            <option value="manifest">manifest.csv</option>
            <option value="official_split">官方切分目录</option>
            <option value="zip">zip 包</option>
            <option value="npz">MedMNIST npz</option>
          </select></div>
        <div class="field"><label>源路径</label><input id="uf-path" type="text" placeholder="D:/data/..."></div>
        <div class="field"><label>模态</label>
          <select id="uf-modality">
            <option value="xray">X 光</option>
            <option value="dermoscopy">皮肤镜</option>
            <option value="fundus">眼底</option>
            <option value="ct_slice">CT</option>
            <option value="mri_slice">MRI</option>
            <option value="ultrasound">超声</option>
            <option value="microscopy">显微</option>
            <option value="photo">其他/照片</option>
          </select></div>
        <div class="field"><label>路线</label>
          <select id="uf-route">
            <option value="full">full 完整处理</option>
            <option value="ready">ready 直用</option>
          </select></div>
        <div><button class="btn" id="uf-build">构建</button></div>
      </div>
      <div id="uf-joblog" class="mono" style="font-size:11px;color:var(--ink-3);white-space:pre-wrap;display:none;max-height:180px;overflow:auto;margin:6px 0"></div>
      ${unified.length ? unifiedTable(unified) : `<div class="empty">还没有 unified 产物</div>`}

      <div style="margin-top:26px">${S.datasets.length ? datasetsTable(S.datasets) :
        `<div class="empty">还没有数据集</div>`}</div>
      <div id="ds-detail"></div>
    `;
    $("#ds-add").onclick = async () => {
      const name = $("#ds-name").value.trim();
      const path = $("#ds-path").value.trim();
      const manifest = $("#ds-manifest").value.trim();
      if (!name || !path) return toast({ message: "名称和路径都要填" }, true);
      const btn = $("#ds-add");
      btn.disabled = true; btn.textContent = "扫描中…";
      try {
        const r = await api("POST", "/api/datasets",
          { name, path, task: $("#ds-task").value, manifest: manifest || null });
        toast({ message: `登记完成：${r.n_samples} 张，门禁 ${r.gate_status}` });
        await viewData(view);
        openDataset(r.id);
      } catch (e) {
        btn.disabled = false; btn.textContent = "登记并扫描";
      }
    };
    $("#uf-build").onclick = async () => {
      const name = $("#uf-name").value.trim();
      const path = $("#uf-path").value.trim();
      if (!name || !path) return toast({ message: "产物名称和源路径都要填" }, true);
      const btn = $("#uf-build");
      btn.disabled = true; btn.textContent = "构建中…";
      const logbox = $("#uf-joblog");
      logbox.style.display = "block"; logbox.textContent = "提交构建…";
      try {
        const j = await api("POST", "/api/unified", {
          name, path, kind: $("#uf-kind").value,
          modality: $("#uf-modality").value, route: $("#uf-route").value });
        const poll = async () => {
          try {
            const st = await api("GET", "/api/unified/jobs/" + j.id);
            logbox.textContent = (st.log || []).slice(-30).join("\n") ||
              (st.status === "running" ? "运行中…" : "");
            if (st.status === "running") { setTimeout(poll, 3000); return; }
            if (st.status === "done") {
              toast({ message: `unified「${name}」构建完成` });
              await viewData(view);
            } else {
              toast({ message: `构建失败：${st.error && st.error.code}` }, true);
              btn.disabled = false; btn.textContent = "构建";
            }
          } catch (e) { setTimeout(poll, 3000); }
        };
        setTimeout(poll, 2000);
      } catch (e) {
        btn.disabled = false; btn.textContent = "构建";
        logbox.textContent = "提交失败";
      }
    };
    view.querySelectorAll("[data-uf-import]").forEach((b) =>
      b.addEventListener("click", async () => {
        b.disabled = true; b.textContent = "导入中…";
        try {
          const r = await api("POST", `/api/unified/${b.dataset.ufImport}:import`, {});
          toast({ message: `已导入：${r.counts.train}/${r.counts.val}/${r.counts.test}（train/val/test），可在训练页直接使用` });
          await viewData(view);
        } catch (e) {
          b.disabled = false; b.textContent = "导入平台";
        }
      }));
    view.querySelectorAll("tr[data-ds]").forEach((tr) =>
      tr.addEventListener("click", () => openDataset(tr.dataset.ds)));
  }

  function unifiedTable(list) {
    return `<table class="t"><thead><tr>
      <th>产物</th><th>路线/模态</th><th class="num">样本</th><th class="num">类别</th>
      <th>清洗</th><th>门禁</th><th></th></tr></thead><tbody>
      ${list.map((u) => {
        const c = u.cleaning || {};
        const clean = ["exact", "near"].map((k) => c[`n_${k}_dup_removed`] ?
          `${c[`n_${k}_dup_removed`]} ${k === "exact" ? "精确" : "近"}重复` : null)
          .filter(Boolean).join(" · ") || "—";
        return `<tr>
        <td>${esc(u.name)}<div class="s" style="font-size:10.5px;color:var(--ink-3)">契约 v${esc(u.contract_version || "1.0")}${u.imported ? " · 已导入" : ""}</div></td>
        <td>${esc(u.route)} · ${esc(u.modality || "?")}</td>
        <td class="num">${num(u.n_samples)}</td>
        <td class="num">${num(u.n_classes)}</td>
        <td>${esc(clean)}</td>
        <td>${tag(u.gate_status || "?")}</td>
        <td>${u.imported ? `<span class="s">已导入</span>` :
          `<button class="btn" data-uf-import="${esc(u.name)}">导入平台</button>`}</td>
      </tr>`; }).join("")}
      </tbody></table>`;
  }

  async function openDataset(did) {
    const box = $("#ds-detail");
    box.innerHTML = `<hr class="rule"><div class="empty">读取中…</div>`;
    const d = await api("GET", "/api/datasets/" + did);
    S.curDataset = d;
    const prof = d.profile || {};
    const gate = d.gate || { status: d.gate_status, issues: [] };
    const cc = d.class_counts || {};
    const total = Object.values(cc).reduce((a, b) => a + b, 0) || 1;
    const greys = ["#121212", "#3a3a38", "#5c5a56", "#807d77", "#a3a09a", "#c4c1bb", "#e0ddd7"];

    box.innerHTML = `
      <hr class="rule">
      <p class="eyebrow">${esc(d.id)}</p>
      <h3 class="sec">${esc(d.name)}</h3>
      <p class="lede">${esc(d.image_root)}</p>
      <div class="grid-stats">
        <div class="stat"><div class="k">有效样本</div><div class="v">${num(d.n_samples)}</div>
          <div class="s">原始 ${num(prof.n_files)} 个文件</div></div>
        <div class="stat"><div class="k">类别</div><div class="v">${num(d.n_classes)}</div>
          <div class="s">${esc(Object.keys(cc).join(" / "))}</div></div>
        <div class="stat"><div class="k">患者</div><div class="v">${num(prof.n_patients)}</div>
          <div class="s">切分按患者隔离</div></div>
        <div class="stat"><div class="k">去重</div><div class="v">${num(prof.n_duplicate_files)}</div>
          <div class="s">重复文件 · ${num((prof.dedup || {}).n_aug_copies)} 增广副本</div></div>
      </div>

      <div class="dist">
        ${Object.entries(cc).map(([k, v], i) =>
          `<div style="width:${(v / total) * 100}%;background:${greys[i % greys.length]}"
             title="${esc(k)} ${v}">${(v / total * 100).toFixed(0)}%</div>`).join("")}
      </div>
      <div class="dist-legend">
        ${Object.entries(cc).map(([k, v], i) =>
          `<span><i style="background:${greys[i % greys.length]}"></i>${esc(k)} · ${num(v)}</span>`).join("")}
      </div>

      <hr class="rule">
      <p class="eyebrow">G0/G1 · Gate</p>
      <h3 class="sec">画像门禁 ${tag(gate.status)}</h3>
      ${(gate.issues || []).length ? `<div class="gate-list">
        ${gate.issues.map((i) => `<div class="gate-item">
          <div class="code">${esc(i.code)}<br>${tag(i.level)}</div>
          <div><div class="msg">${esc(i.message)}</div>
            ${i.hint ? `<div class="hint">${esc(i.hint)}</div>` : ""}</div>
        </div>`).join("")}
      </div>` : `<p class="lede">没有发现阻断项。</p>`}

      <hr class="rule">
      <p class="eyebrow">Samples</p>
      <h3 class="sec">样本预览</h3>
      <div class="thumbs" id="ds-thumbs"><div class="empty" style="grid-column:1/-1">读取中…</div></div>

      <hr class="rule">
      <p class="eyebrow">G2 · Split</p>
      <h3 class="sec">数据切分</h3>
      <p class="lede">默认按患者分组、7:1.5:1.5 分层。预览会给出每折每类数量与泄漏检查，通过门禁才能固化。</p>
      <div class="form-row" style="grid-template-columns:repeat(3,120px) auto auto;align-items:end">
        <div class="field"><label>训练</label><input id="sp-train" type="number" step="0.05" value="0.7"></div>
        <div class="field"><label>验证</label><input id="sp-val" type="number" step="0.05" value="0.15"></div>
        <div class="field"><label>测试</label><input id="sp-test" type="number" step="0.05" value="0.15"></div>
        <div><button class="btn ghost" id="sp-preview">预览</button></div>
        <div><button class="btn" id="sp-apply">固化切分</button></div>
      </div>
      <div id="sp-out" style="margin-top:20px"></div>

      <div style="margin-top:26px">
        <p class="eyebrow">Split History</p>
        ${(d.splits || []).length ? `<table class="t"><thead><tr>
          <th>切分 ID</th><th>策略</th><th class="num">train</th><th class="num">val</th>
          <th class="num">test</th><th>门禁</th><th>时间</th></tr></thead><tbody>
          ${d.splits.map((s) => `<tr>
            <td style="font-family:var(--mono);font-size:11.5px">${esc(s.id)}</td>
            <td>${esc(s.strategy)}</td>
            <td class="num">${num((s.counts || {}).train)}</td>
            <td class="num">${num((s.counts || {}).val)}</td>
            <td class="num">${num((s.counts || {}).test)}</td>
            <td>${tag((s.gate || {}).status || "pass")}</td>
            <td class="num">${esc((s.created_at || "").slice(0, 16))}</td></tr>`).join("")}
        </tbody></table>` : `<div class="empty">还没有固化过切分</div>`}
      </div>
    `;

    // 缩略图
    try {
      const sm = await api("GET", `/api/datasets/${did}/samples?n=12`);
      $("#ds-thumbs").innerHTML = (sm.samples || []).map((s) =>
        `<div class="thumb">
          <img loading="lazy" src="/api/datasets/${did}/image?path=${encodeURIComponent(s.filepath)}" alt="">
          <div class="cap" title="${esc(s.filepath)}">${esc(s.label)}</div>
        </div>`).join("") || `<div class="empty" style="grid-column:1/-1">无样本</div>`;
    } catch (e) { /* 忽略缩略图失败 */ }

    const fracs = () => {
      const t = +$("#sp-train").value, v = +$("#sp-val").value, s = +$("#sp-test").value;
      const sum = t + v + s;
      if (Math.abs(sum - 1) > 1e-6) toast({ message: `比例之和为 ${sum.toFixed(2)}，需等于 1` }, true);
      return { train: t, val: v, test: s };
    };
    $("#sp-preview").onclick = async () => {
      const out = $("#sp-out");
      out.innerHTML = `<div class="empty">计算中…</div>`;
      const p = await api("POST", `/api/datasets/${did}/split`, { fracs: fracs() });
      out.innerHTML = splitBlock(p);
    };
    $("#sp-apply").onclick = async () => {
      const out = $("#sp-out");
      if (!confirm("固化后该切分将作为训练依据，确定？")) return;
      out.innerHTML = `<div class="empty">固化中…</div>`;
      const p = await api("POST", `/api/datasets/${did}/split:apply`, { fracs: fracs() });
      out.innerHTML = splitBlock(p) + `<p class="lede" style="margin-top:12px">已固化：<code style="font-family:var(--mono)">${esc(p.split_id)}</code></p>`;
      toast({ message: "切分已固化" });
    };
  }

  function splitBlock(p) {
    const per = p.per_class || {};
    const classes = Object.keys(per.train || {});
    const g = p.gate || { status: "pass", issues: [] };
    return `
      <div class="grid-stats" style="margin-bottom:16px">
        ${["train", "val", "test"].map((f) => `<div class="stat" style="border-right:1px solid var(--line-2)">
          <div class="k">${f}</div><div class="v">${num((p.counts || {})[f])}</div>
          <div class="s">${pct((p.fracs || {})[f], 0)} 目标</div></div>`).join("")}
        <div class="stat"><div class="k">门禁</div><div class="v" style="font-size:18px;padding-top:6px">${tag(g.status)}</div>
          <div class="s">${esc(p.strategy || "")}</div></div>
      </div>
      <table class="t"><thead><tr><th>类别</th><th class="num">train</th><th class="num">val</th>
        <th class="num">test</th><th class="num">合计</th></tr></thead><tbody>
        ${classes.map((c) => {
          const t = per.train[c] || 0, v = (per.val || {})[c] || 0, s = (per.test || {})[c] || 0;
          return `<tr><td>${esc(c)}</td><td class="num">${t}</td><td class="num">${v}</td>
            <td class="num">${s}</td><td class="num">${t + v + s}</td></tr>`;
        }).join("")}
      </tbody></table>
      ${(g.issues || []).length ? `<div class="gate-list">
        ${g.issues.map((i) => `<div class="gate-item">
          <div class="code">${esc(i.code)}<br>${tag(i.level)}</div>
          <div><div class="msg">${esc(i.message)}</div>
          ${i.hint ? `<div class="hint">${esc(i.hint)}</div>` : ""}</div></div>`).join("")}
      </div>` : ""}
      ${(p.notes || []).length ? `<div class="dist-legend" style="margin-top:10px">
        ${p.notes.map((n) => `<span>· ${esc(n)}</span>`).join("")}</div>` : ""}
    `;
  }

  /* ================= 训练 ================= */
  function runsTable(list, withAction) {
    return `<table class="t"><thead><tr>
      <th>任务</th><th>数据集</th><th>配置</th><th>状态</th><th class="num">进度</th>
      <th class="num">测试准确率</th><th class="num">开始</th>${withAction ? "<th></th>" : ""}
    </tr></thead><tbody>
    ${list.map((r) => {
      const m = (r.metrics || {}).test || r.metrics || {};
      const cfg = r.config || {};
      return `<tr data-run="${esc(r.id)}" style="cursor:pointer">
        <td style="font-family:var(--mono);font-size:11.5px">${esc(r.id)}</td>
        <td>${esc(r.dataset_id)}</td>
        <td style="font-family:var(--mono);font-size:11px">${esc(cfg.backbone || "")} · ${esc(cfg.img_size || "")}px · ${esc(cfg.epochs || "")}e</td>
        <td>${tag(r.status)}<div style="font-size:10.5px;color:var(--ink-3)">${esc(r.stage || "")}</div></td>
        <td class="num">${pct(r.progress, 0)}</td>
        <td class="num">${m.accuracy != null ? pct(m.accuracy) : "—"}</td>
        <td class="num">${esc((r.started_at || r.created_at || "").slice(5, 16))}</td>
        ${withAction ? `<td><button class="btn ghost sm" data-goeval="${esc(r.id)}">评估</button></td>` : ""}
      </tr>`;
    }).join("")}
    </tbody></table>`;
  }

  function bindRunRows(root) {
    root.querySelectorAll("tr[data-run]").forEach((tr) =>
      tr.addEventListener("click", (ev) => {
        if (ev.target.dataset.goeval) return;
        S.curRun = tr.dataset.run;
        go("eval");
      }));
    root.querySelectorAll("[data-goeval]").forEach((b) =>
      b.addEventListener("click", () => { S.curRun = b.dataset.goeval; go("eval"); }));
  }

  async function viewTrain(view) {
    S.datasets = await api("GET", "/api/datasets");
    S.runs = await api("GET", "/api/runs");
    const ready = S.datasets.filter((d) => d.gate_status !== "needs_fix");
    view.innerHTML = `
      <p class="eyebrow">G3 · Train</p>
      <h3 class="sec">训练</h3>
      <p class="lede">先冻结主干只训分类头，再全量微调；优化器用 cosine + warmup，按验证集 macro-F1 早停。测试集只在最后评估一次。</p>

      <div class="form-row" style="grid-template-columns:repeat(3,1fr);align-items:end">
        <div class="field"><label>数据集</label>
          <select id="tr-ds">${ready.map((d) =>
            `<option value="${d.id}">${esc(d.name)}（${d.n_samples} 张）</option>`).join("") ||
            `<option value="">无可用数据集</option>`}</select></div>
        <div class="field"><label>切分方案</label>
          <select id="tr-sp"><option value="">先选择数据集</option></select></div>
        <div class="field"><label>主干网络</label>
          <select id="tr-bb">
            <option value="resnet18">ResNet-18</option>
            <option value="resnet34">ResNet-34</option>
            <option value="mobilenet_v3_large">MobileNetV3-Large</option>
          </select></div>
      </div>
      <div class="form-row" style="grid-template-columns:repeat(5,1fr);margin-top:18px;align-items:end">
        <div class="field"><label>输入尺寸</label><input id="tr-size" type="number" value="256"></div>
        <div class="field"><label>轮次</label><input id="tr-epochs" type="number" value="5"></div>
        <div class="field"><label>冻结轮次</label><input id="tr-freeze" type="number" value="1"></div>
        <div class="field"><label>batch</label><input id="tr-batch" type="number" value="32"></div>
        <div class="field"><label>学习率</label><input id="tr-lr" type="number" step="0.0001" value="0.0003"></div>
      </div>
      <div style="margin-top:18px"><button class="btn" id="tr-start">开始训练</button></div>

      <hr class="rule">
      <p class="eyebrow">Runs</p>
      <h3 class="sec">训练任务</h3>
      <div id="run-wrap">${S.runs.length ? runsTable(S.runs, true) : `<div class="empty">还没有训练任务</div>`}</div>
      <div id="run-detail"></div>
    `;

    async function fillSplits() {
      const did = $("#tr-ds").value;
      const sel = $("#tr-sp");
      if (!did) { sel.innerHTML = `<option value="">无</option>`; return; }
      sel.innerHTML = `<option value="">读取中…</option>`;
      try {
        const d = await api("GET", "/api/datasets/" + did);
        const sp = (d.splits || []).filter((s) => (s.gate || {}).status !== "blocked");
        sel.innerHTML = sp.length
          ? sp.map((s) => `<option value="${s.id}">${s.id} · ${(s.counts || {}).train}/${(s.counts || {}).val}/${(s.counts || {}).test}</option>`).join("")
          : `<option value="">无可用切分（请先固化切分）</option>`;
      } catch (e) { sel.innerHTML = `<option value="">读取失败</option>`; }
    }
    $("#tr-ds").onchange = fillSplits;
    fillSplits();
    bindRunRows(view);

    $("#tr-start").onclick = async () => {
      const did = $("#tr-ds").value, sid = $("#tr-sp").value;
      if (!did || !sid) return toast({ message: "需要数据集与已固化的切分方案", hint: "到「数据集」页固化切分" }, true);
      const btn = $("#tr-start");
      btn.disabled = true; btn.textContent = "提交中…";
      try {
        const r = await api("POST", "/api/runs", {
          dataset_id: did, split_id: sid,
          config: {
            backbone: $("#tr-bb").value, img_size: +$("#tr-size").value,
            epochs: +$("#tr-epochs").value, freeze_epochs: +$("#tr-freeze").value,
            batch: +$("#tr-batch").value, lr: +$("#tr-lr").value,
          },
        });
        toast({ message: `任务已排队：${r.id}` });
        S.curRun = r.id;
        await viewTrain(view);
        watchRun(r.id);
      } finally {
        btn.disabled = false; btn.textContent = "开始训练";
      }
    };
  }

  function watchRun(rid) {
    if (S.timer) clearInterval(S.timer);
    S.timer = setInterval(async () => {
      try {
        const r = await api("GET", "/api/runs/" + rid);
        const box = $("#run-detail");
        if (box) box.innerHTML = runDetail(r);
        if (r.status === "done" || r.status === "failed") {
          clearInterval(S.timer); S.timer = null;
          if (r.status === "done") toast({ message: "训练完成" });
          else toast({ code: "E5xxx", message: "训练失败", hint: r.error || "" }, true);
        }
      } catch (e) { clearInterval(S.timer); S.timer = null; }
    }, 4000);
  }

  /* ================= 评估 ================= */
  async function viewEval(view) {
    S.runs = await api("GET", "/api/runs");
    const done = S.runs.filter((r) => r.status === "done");
    if (!S.curRun && done.length) S.curRun = done[0].id;
    view.innerHTML = `
      <p class="eyebrow">G4 · Evaluate</p>
      <h3 class="sec">测试集评估</h3>
      <p class="lede">主指标永远对照多数类基线。二分类同时给出 Youden 阈值与「敏感度 95%」工作点——医学场景宁可多报也不能漏诊。</p>
      <div class="form-row" style="grid-template-columns:360px auto;align-items:end">
        <div class="field"><label>训练任务</label>
          <select id="ev-run">${S.runs.map((r) =>
            `<option value="${r.id}" ${r.id === S.curRun ? "selected" : ""}>${r.id} · ${r.status}</option>`).join("") ||
            `<option value="">没有训练任务</option>`}</select></div>
        <div><button class="btn ghost" id="ev-load">刷新</button></div>
      </div>
      <div id="ev-body" style="margin-top:26px"></div>
    `;
    $("#ev-load").onclick = () => { S.curRun = $("#ev-run").value; viewEval(view); };
    $("#ev-run").onchange = () => { S.curRun = $("#ev-run").value; viewEval(view); };
    if (S.curRun) {
      const r = await api("GET", "/api/runs/" + S.curRun);
      $("#ev-body").innerHTML = runDetail(r, true);
      if (r.status === "running") watchRun(S.curRun);
    }
  }

  function runDetail(r, full) {
    const m = (r.metrics || {}).test || r.metrics || {};
    const hist = r.history || [];
    const base = m.baseline || {};
    const thr = m.threshold || {};
    if (r.status === "failed")
      return `<div class="empty">任务失败：${esc(r.error || "未知错误")}</div>`;
    if (!hist.length)
      return `<div class="empty">${esc(r.status)} · ${esc(r.stage || "等待")} · ${pct(r.progress, 0)}</div>`;

    const chart = lineChart(hist);
    const cm = m.confusion_matrix || [];
    const pcl = m.per_class || [];
    return `
      <div style="margin-bottom:8px">${tag(r.status)} <span style="font-family:var(--mono);font-size:11px;color:var(--ink-3)">${esc(r.id)} · ${esc((r.config || {}).backbone || "")} ${esc((r.config || {}).img_size || "")}px</span></div>
      ${chart}
      ${m.accuracy != null ? `
      <div class="grid-stats" style="margin-top:18px">
        <div class="stat"><div class="k">测试准确率</div><div class="v">${pct(m.accuracy)}</div>
          <div class="s">基线 ${pct(base.accuracy)}</div></div>
        <div class="stat"><div class="k">macro-F1</div><div class="v">${fixed(m.macro_f1)}</div>
          <div class="s">基线 ${fixed(base.macro_f1)}</div></div>
        <div class="stat"><div class="k">AUC</div><div class="v">${fixed(m.auc)}</div>
          <div class="s">${esc(m.auc_type || "阳性类 AUC")}</div></div>
        <div class="stat"><div class="k">平衡准确率</div><div class="v">${pct(m.balanced_accuracy)}</div>
          <div class="s">${num(m.n)} 例测试</div></div>
      </div>
      ${thr.threshold != null ? `
      <p class="eyebrow" style="margin-top:26px">Operating Point</p>
      <table class="t"><thead><tr><th>工作点</th><th class="num">阈值</th>
        <th class="num">敏感度</th><th class="num">特异度</th></tr></thead><tbody>
        <tr><td>Youden J 最优</td><td class="num">${fixed(thr.threshold, 3)}</td>
          <td class="num">${pct(thr.sensitivity)}</td><td class="num">${pct(thr.specificity)}</td></tr>
        ${thr.recall95 ? `<tr><td>敏感度 95% 工作点</td><td class="num">${fixed(thr.recall95.threshold, 3)}</td>
          <td class="num">${pct(thr.recall95.sensitivity)}</td><td class="num">${pct(thr.recall95.specificity)}</td></tr>` : ""}
      </tbody></table>` : ""}

      <p class="eyebrow" style="margin-top:26px">Per Class</p>
      <table class="t"><thead><tr><th>类别</th><th class="num">precision</th>
        <th class="num">recall</th><th class="num">F1</th><th class="num">support</th></tr></thead><tbody>
        ${pcl.map((c) => `<tr><td>${esc(c.class)}</td>
          <td class="num">${fixed(c.precision)}</td><td class="num">${fixed(c.recall)}</td>
          <td class="num">${fixed(c.f1)}</td><td class="num">${num(c.support)}</td></tr>`).join("")}
      </tbody></table>

      ${cm.length ? `<p class="eyebrow" style="margin-top:26px">Confusion Matrix</p>
      <table class="cm"><thead><tr><th></th>
        ${(m.classes || []).map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>
        ${cm.map((row, i) => `<tr><th style="text-align:right;padding-right:10px">${esc((m.classes || [])[i])}</th>
          ${row.map((v, j) => {
            const mx = Math.max(...cm.flat()) || 1;
            const t = v / mx;
            return `<td class="${i === j ? "diag" : ""}" style="background:rgba(18,18,18,${(t * 0.82).toFixed(3)});color:${t > 0.5 ? "#fff" : "var(--ink)"}">${v}</td>`;
          }).join("")}</tr>`).join("")}
      </tbody></table>` : ""}
      ` : `<div class="empty">训练进行中 · ${esc(r.stage || "")} · ${pct(r.progress, 0)}</div>`}
      ${full && hist.length ? `<p class="eyebrow" style="margin-top:26px">Training Log</p>
        <pre class="log" id="ev-log">读取中…</pre>` : ""}
    `;
  }

  function lineChart(hist) {
    const W = 640, H = 190, P = 30;
    const keys = [
      { k: "train_acc", label: "train acc", dash: "4 3" },
      { k: "val_acc", label: "val acc" },
      { k: "val_macro_f1", label: "val F1", dash: "1 3" },
    ];
    const xs = hist.map((h, i) => i);
    const x = (i) => P + (i / Math.max(1, xs.length - 1)) * (W - P - 10);
    const y = (v) => H - P - Math.max(0, Math.min(1, v)) * (H - P * 2);
    const path = (k) => hist.map((h, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(h[k] || 0).toFixed(1)}`).join(" ");
    return `<svg class="chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
      ${[0, 0.25, 0.5, 0.75, 1].map((t) =>
        `<line class="grid" x1="${P}" x2="${W - 10}" y1="${y(t)}" y2="${y(t)}"/>
         <text x="${P - 6}" y="${y(t) + 3}" text-anchor="end">${(t * 100).toFixed(0)}</text>`).join("")}
      <line class="axis" x1="${P}" x2="${W - 10}" y1="${H - P}" y2="${H - P}"/>
      ${keys.map((kk) =>
        `<path d="${path(kk.k)}" fill="none" stroke="#121212" stroke-width="1.6"
           stroke-dasharray="${kk.dash || ""}" opacity="${kk.k === "val_acc" ? 1 : 0.55}"/>`).join("")}
      ${hist.map((h, i) => `<text x="${x(i)}" y="${H - P + 14}" text-anchor="middle">e${h.epoch}</text>`).join("")}
    </svg>
    <div class="dist-legend" style="margin-top:-4px">
      <span><i style="background:#121212"></i>val accuracy</span>
      <span><i style="background:#8c8a85"></i>train accuracy</span>
      <span><i style="background:#c4c1bb"></i>val macro-F1</span>
      <span>最后一轮：val ${pct(hist[hist.length - 1].val_acc)} · F1 ${fixed(hist[hist.length - 1].val_macro_f1)}</span>
    </div>`;
  }

  /* ================= 模型 ================= */
  async function viewModels(view) {
    S.models = await api("GET", "/api/models?include_archived=true");
    view.innerHTML = `
      <p class="eyebrow">G5/G6 · Release</p>
      <h3 class="sec">模型</h3>
      <p class="lede">发布门同时校验：主指标下限、阳性类召回下限、测试集独立性、切分门禁、模型包可生成。任一项不过就拒绝进生产，不做「先上线再说」。</p>
      ${S.models.length ? `<table class="t"><thead><tr>
        <th>模型</th><th>数据集</th><th>阶段</th><th class="num">测试准确率</th>
        <th class="num">AUC</th><th class="num">版本</th><th></th></tr></thead><tbody>
        ${S.models.map((m) => {
          const met = (m.metrics || {}).test || m.metrics || {};
          return `<tr>
            <td>${esc(m.name)}<div style="font-family:var(--mono);font-size:10.5px;color:var(--ink-3)">${esc(m.id)}</div></td>
            <td>${esc(m.dataset_id || "")}</td>
            <td>${tag(m.stage)}</td>
            <td class="num">${met.accuracy != null ? pct(met.accuracy) : "—"}</td>
            <td class="num">${fixed(met.auc)}</td>
            <td class="num">v${esc(m.version)}</td>
            <td style="white-space:nowrap">
              <button class="btn ghost sm" data-act="card" data-m="${m.id}">模型卡</button>
              <button class="btn ghost sm" data-act="release" data-m="${m.id}">发布</button>
              <a class="btn ghost sm" href="/api/models/${m.id}/bundle">下载</a>
            </td></tr>`;
        }).join("")}
      </tbody></table>` : `<div class="empty">还没有模型。完成一次训练后会自动登记为 candidate。</div>`}
      <div id="mdl-detail"></div>
    `;
    view.querySelectorAll("[data-act]").forEach((b) =>
      b.addEventListener("click", async () => {
        const id = b.dataset.m;
        if (b.dataset.act === "card") {
          const r = await api("GET", `/api/models/${id}/card`);
          $("#mdl-detail").innerHTML = `<hr class="rule">
            <p class="eyebrow">Model Card</p>
            <div class="card-md">${mdToHtml(r.markdown)}</div>`;
        } else if (b.dataset.act === "release") {
          try {
            const r = await api("POST", `/api/models/${id}:release`, {});
            toast({ message: "发布通过，已进入生产" });
            $("#mdl-detail").innerHTML = checksBlock(r.checks);
            await viewModels(view);
          } catch (e) {
            $("#mdl-detail").innerHTML = e.blocks ? checksBlock(e.blocks) : "";
          }
        }
      }));
  }

  function checksBlock(list) {
    if (!list || !list.length) return "";
    return `<hr class="rule"><p class="eyebrow">Release Checks</p><div class="gate-list">
      ${list.map((c) => `<div class="gate-item">
        <div class="code">${c.pass === false ? tag("fail", "bad") : c.pass ? tag("pass", "ok") : ""}</div>
        <div><div class="msg">${esc(c.message || c.metric)} ${c.value != null && c.metric ? "= " + esc(c.value) : ""}</div>
        ${c.hint ? `<div class="hint">${esc(c.hint)}</div>` : ""}</div></div>`).join("")}
    </div>`;
  }

  function mdToHtml(md) {
    const lines = String(md || "").split(/\r?\n/);
    const out = [];
    let inList = false, inTable = false;
    const inline = (s) => esc(s)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`(.+?)`/g, "<code>$1</code>");
    for (const ln of lines) {
      const t = ln.trim();
      if (/^\|/.test(t)) {
        const cells = t.split("|").slice(1, -1).map((c) => c.trim());
        if (/^[\s|:-]+$/.test(t)) continue;
        if (!inTable) { out.push("<table>"); inTable = true; }
        out.push("<tr>" + cells.map((c) => `<td>${inline(c)}</td>`).join("") + "</tr>");
        continue;
      } else if (inTable) { out.push("</table>"); inTable = false; }
      if (/^[-*]\s+/.test(t)) {
        if (!inList) { out.push("<ul>"); inList = true; }
        out.push(`<li>${inline(t.replace(/^[-*]\s+/, ""))}</li>`);
        continue;
      } else if (inList) { out.push("</ul>"); inList = false; }
      if (/^###\s/.test(t)) out.push(`<h2>${inline(t.slice(4))}</h2>`);
      else if (/^##\s/.test(t)) out.push(`<h2>${inline(t.slice(3))}</h2>`);
      else if (/^#\s/.test(t)) out.push(`<h1>${inline(t.slice(2))}</h1>`);
      else if (t) out.push(`<p>${inline(t)}</p>`);
    }
    if (inList) out.push("</ul>");
    if (inTable) out.push("</table>");
    return out.join("");
  }

  /* ---------------- 启动 ---------------- */
  document.querySelectorAll("#nav a").forEach((a) =>
    a.addEventListener("click", () => go(a.dataset.r)));

  // 支持 #data 这类深链：刷新后停在当前页
  const routes = Object.keys(TITLES);
  const out = $("#logout");
  if (out) {
    out.addEventListener("click", async (e) => {
      e.preventDefault();
      try { await fetch("/api/logout", { method: "POST" }); } catch (err) {}
      location.href = "/login";
    });
  }
  go(routes.includes(location.hash.slice(1)) ? location.hash.slice(1) : "overview");
  window.addEventListener("hashchange", () => {
    const r = location.hash.slice(1);
    if (routes.includes(r) && r !== S.route) go(r);
  });
  setInterval(() => {
    refreshCounts();
    if (S.route === "train" && !S.timer) {
      // 训练页自动刷新进度
      api("GET", "/api/runs").then((rs) => {
        S.runs = rs;
        const w = $("#run-wrap");
        if (w) { w.innerHTML = runsTable(rs, true); bindRunRows($("#view")); }
      }).catch(() => {});
    }
  }, 8000);
})();
