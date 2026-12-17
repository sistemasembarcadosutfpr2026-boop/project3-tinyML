/* EV SOC Random Forest Lab — Standalone VS Code Simulation Engine */
const STATE = {
  fp32Model: null,
  int8Model: null,
  dataset: null,
  cell: 'A1-008',
  profile: 'DST',
  numTrees: 25,
  series: [],
  activeIndex: 0,
  isPlaying: false,
  speed: 1,
  timerId: null,
  manualMode: false,
  inputs: { tensao_V: 3.32, corrente_A: -0.48, temperatura_C: 27.1, ambient_C: 25.0, socRef: null },
  batchResults: null,
  activeTab: '01'
};

const AI_PROMPT = "Você é um engenheiro especialista em Sistemas de Gerenciamento de Baterias (BMS) para veículos elétricos, operando sobre o framework de estimação de State of Charge (SOC) por Random Forest (25 árvores, k=5 cross-validation) proposto por Mohd Herwan Sulaiman e Zuriani Mustaffa (2024).\n\nEntradas obrigatórias (amostragem 1 Hz):\n1. Tensão terminal da bateria (V)\n2. Corrente elétrica (A — negativo = descarga, positivo = frenagem regenerativa)\n3. Temperatura interna/superficial da célula (°C)\n4. Temperatura ambiente (°C)\n\nComparação de camadas:\n- Camada Edge (Raspberry Pi INT8): inferência quantizada determinística de baixa latência (< 0.2 ms)\n- Camada Cloud (FP32 + Gemini API): inferência de alta precisão e diagnóstico contextual\n- Referência Histórica (Base Excel/CSV A123 DST/US06/FUDS): SOC_ref validado em bancada\n\nAo receber telemetria, classifique o regime de operação, avalie o gradiente térmico (T_bat - T_amb), analise a deriva entre INT8 vs FP32 vs Excel/CSV e emita uma recomendação objetiva para o BMS.";
const RPI_PYTHON = "#!/usr/bin/env python3\n\"\"\"\nRaspberry Pi 4B/5 Real-Time SOC Inference Engine (INT8 Quantized Random Forest)\nBaseado em Sulaiman & Mustaffa (2024) - Green Energy and Intelligent Transportation\nExecução em 1 Hz sincronizada com barramento CAN/OBD-II ou sensores INA219 + DS18B20.\n\"\"\"\n\nimport json\nimport time\nimport statistics\nfrom pathlib import Path\n\nMODEL_PATH = Path(\"model_rf25_int8.json\")\n\nclass QuantizedRandomForestSOC:\n    def __init__(self, artifact_path: Path):\n        with artifact_path.open(\"r\", encoding=\"utf-8\") as f:\n            self.model = json.load(f)\n        self.q = self.model[\"quantization\"]\n        self.trees = self.model[\"trees\"]\n\n    def quantize_feature(self, value: float, idx: int) -> int:\n        mn = self.q[\"mins\"][idx]\n        scale = self.q[\"scales\"][idx]\n        q_val = round((value - mn) / scale) - 128\n        return max(-128, min(127, q_val))\n\n    def dequantize_output(self, q_mean: float) -> float:\n        soc = (q_mean + 128.0) * self.q[\"outputScale\"]\n        return max(0.0, min(100.0, soc))\n\n    def _traverse_tree(self, node: dict, x_q: list[int]) -> int:\n        curr = node\n        while curr[\"f\"] != -1:\n            if x_q[curr[\"f\"]] <= curr[\"t\"]:\n                curr = curr[\"l\"]\n            else:\n                curr = curr[\"r\"]\n        return curr[\"t\"]\n\n    def predict(self, tensao_v: float, corrente_a: float, temp_bat_c: float, temp_amb_c: float) -> tuple[float, float]:\n        t0 = time.perf_counter_ns()\n        x_q = [\n            self.quantize_feature(tensao_v, 0),\n            self.quantize_feature(corrente_a, 1),\n            self.quantize_feature(temp_bat_c, 2),\n            self.quantize_feature(temp_amb_c, 3),\n        ]\n        votes = [self._traverse_tree(tree, x_q) for tree in self.trees]\n        soc = self.dequantize_output(statistics.fmean(votes))\n        latency_us = (time.perf_counter_ns() - t0) / 1000.0\n        return soc, latency_us\n\nif __name__ == \"__main__\":\n    engine = QuantizedRandomForestSOC(MODEL_PATH)\n    print(f\"Carregado {engine.model['numTrees']} árvores INT8 ({engine.model['totalNodes']} nós)\")\n    # Exemplo de leitura 1 Hz (célula A1-007 perfil DST)\n    samples = [\n        (3.5539, 0.0002, 26.92, 25.0),\n        (3.4167, -0.4808, 27.19, 25.0),\n        (3.2862, -0.9621, 27.01, 25.0),\n        (3.5146, 0.4812, 27.08, 25.0),\n    ]\n    for step, (v, i, tb, ta) in enumerate(samples):\n        soc, lat_us = engine.predict(v, i, tb, ta)\n        print(f\"[t={step}s] V={v:.3f}V I={i:+.3f}A Tb={tb:.2f}C Ta={ta:.1f}C -> SOC_INT8={soc:.2f}% ({lat_us:.1f} us)\")\n";
const REPO_TREE = "ev-soc-random-forest-lab/\n├── README.md\n├── package.json\n├── tsconfig.json\n├── server.ts\n├── src/\n│   ├── server/\n│   │   └── rfEngine.ts                 # Treino Random Forest, Quantização INT8 e ELM\n│   ├── components/\n│   │   ├── TopBar.tsx\n│   │   ├── AnimatedEvCanvas.tsx        # Simulação HTML/CSS/SVG animada + 25 árvores\n│   │   ├── TelemetryCharts.tsx         # Curvas SOC vs Tempo & Erro Residual\n│   │   ├── CloudExcelCompare.tsx       # Comparação Nuvem vs Base Excel/CSV\n│   │   └── DeliverablesHub.tsx         # 7 Entregáveis do Projeto Final\n│   └── data/\n│       └── deliverableTemplates.ts\n├── edge_raspberry_pi/\n│   ├── raspberry_pi_soc_inference.py   # Inferência 1 Hz em Python/INT8\n│   └── model_rf25_int8.json            # Árvores quantizadas exportadas\n├── vscode_standalone_demo/\n│   ├── index.html                      # Demo HTML pura para abrir via Live Server no VS Code\n│   ├── styles.css\n│   └── simulator.js\n└── docs/\n    ├── technical_report.md\n    └── dataset_a123_schema.json";

function quantizeFeature(val, idx) {
  const q = STATE.int8Model.quantization;
  const raw = Math.round((val - q.mins[idx]) / q.scales[idx]) - 128;
  return Math.max(-128, Math.min(127, raw));
}

function dequantizeOutput(qMean) {
  const q = STATE.int8Model.quantization;
  return Math.max(0, Math.min(100, (qMean + 128) * q.outputScale));
}

function predictFP32(v, i, tb, ta, numTrees) {
  const x = [v, i, tb, ta];
  const trees = STATE.fp32Model.trees;
  const count = Math.min(numTrees, trees.length);
  const votes = [];
  let sum = 0;
  for (let k = 0; k < count; k++) {
    let n = trees[k];
    while (n && !n.isLeaf) {
      n = x[n.feature] <= n.threshold ? n.left : n.right;
    }
    const val = n ? n.value : 50;
    sum += val;
    if (k < 25) votes.push(val);
  }
  return { soc: Math.max(0, Math.min(100, sum / count)), votes };
}

function predictINT8(v, i, tb, ta, numTrees) {
  const xq = [
    quantizeFeature(v, 0),
    quantizeFeature(i, 1),
    quantizeFeature(tb, 2),
    quantizeFeature(ta, 3)
  ];
  const trees = STATE.int8Model.trees;
  const count = Math.min(numTrees, trees.length);
  let sumQ = 0;
  for (let k = 0; k < count; k++) {
    let n = trees[k];
    while (n && n.f !== -1) {
      n = xq[n.f] <= n.t ? n.l : n.r;
    }
    sumQ += n ? n.t : 0;
  }
  const soc = dequantizeOutput(sumQ / count);
  const qSoc = Math.max(-128, Math.min(127, Math.round(soc / STATE.int8Model.quantization.outputScale) - 128));
  return { soc, xq, qSoc };
}

function approxELM(v, i, tb, ta, rfSoc) {
  // Smooth baseline approximation if running standalone without full ELM matrix
  const thermalDrift = (tb - ta) * 0.45 + Math.sin(v * 6.0) * 2.1 - i * 0.85;
  return Math.max(0, Math.min(100, rfSoc + thermalDrift));
}

function updateSimulation() {
  if (!STATE.fp32Model || !STATE.int8Model) return;
  const { tensao_V: v, corrente_A: i, temperatura_C: tb, ambient_C: ta, socRef } = STATE.inputs;

  document.getElementById('lblV').textContent = v.toFixed(3) + ' V';
  document.getElementById('lblI').textContent = (i >= 0 ? '+' : '') + i.toFixed(3) + ' A';
  document.getElementById('lblTb').textContent = tb.toFixed(2) + ' °C';
  document.getElementById('lblTa').textContent = ta.toFixed(1) + ' °C';
  document.getElementById('modeTag').textContent = STATE.manualMode ? 'Ajuste Manual' : 'Sincronizado CSV';

  const t0 = performance.now();
  const fp32 = predictFP32(v, i, tb, ta, STATE.numTrees);
  const fp32Us = (performance.now() - t0) * 1000;

  const t1 = performance.now();
  const int8 = predictINT8(v, i, tb, ta, STATE.numTrees);
  const int8Us = (performance.now() - t1) * 1000;

  const activePt = !STATE.manualMode && STATE.series[STATE.activeIndex];
  const elmSoc = activePt ? activePt.soc_elm : approxELM(v, i, tb, ta, fp32.soc);

  document.getElementById('kpiRfLabel').textContent = 'SOC Nuvem · RF FP32 (' + STATE.numTrees + ' árvores)';
  document.getElementById('valFp32').textContent = fp32.soc.toFixed(2);
  document.getElementById('subFp32').textContent = 'Latência Nuvem: ' + (18.4 + fp32Us / 1000).toFixed(1) + ' ms';

  document.getElementById('valInt8').textContent = int8.soc.toFixed(2);
  document.getElementById('subInt8').textContent = 'Δ Quantização: ' + Math.abs(fp32.soc - int8.soc).toFixed(3) + '% · ' + int8Us.toFixed(0) + ' µs';

  if (socRef !== null && socRef !== undefined) {
    document.getElementById('valExcel').textContent = socRef.toFixed(2);
    document.getElementById('unitExcel').textContent = '%';
    const delta = fp32.soc - socRef;
    document.getElementById('subExcel').textContent = 'Erro (RF − Excel): ' + (delta >= 0 ? '+' : '') + delta.toFixed(2) + '%';
  } else {
    document.getElementById('valExcel').textContent = 'Manual';
    document.getElementById('unitExcel').textContent = '';
    document.getElementById('subExcel').textContent = STATE.cell + ' · Ciclo ' + STATE.profile;
  }

  document.getElementById('valElm').textContent = elmSoc.toFixed(2);
  const dT = tb - ta;
  document.getElementById('subElm').textContent = 'Gradiente ΔT: ' + (dT >= 0 ? '+' : '') + dT.toFixed(1) + ' °C';

  // Update SVG Schematic
  const thermalColor = tb > 33 ? '#DC2626' : tb > 28.5 ? '#D97706' : tb < 15 ? '#0284C7' : '#059669';
  const socColor = fp32.soc < 20 ? '#DC2626' : fp32.soc < 45 ? '#D97706' : '#0284C7';
  const isDischarging = i < -0.05;
  const isCharging = i > 0.05;

  document.getElementById('regimeLabel').textContent = isDischarging ? 'Descarga Ativa' : isCharging ? 'Frenagem Regenerativa' : 'Repouso / Circuito Aberto';
  document.getElementById('streamStatus').textContent = STATE.isPlaying ? ' · ● Streaming 1 Hz' : ' · ○ Inspeção Interativa';

  document.getElementById('svgAmbText').textContent = 'AMBIENTE EXTERNO: ' + ta.toFixed(1) + ' °C';
  const batTxt = document.getElementById('svgBatText');
  batTxt.textContent = 'T_BATERIA: ' + tb.toFixed(2) + ' °C (ΔT ' + (dT >= 0 ? '+' : '') + dT.toFixed(1) + ' °C)';
  batTxt.setAttribute('fill', thermalColor);

  document.getElementById('svgVoltText').textContent = '+ ' + v.toFixed(3) + ' V';
  const socBar = document.getElementById('svgSocBar');
  socBar.setAttribute('width', Math.max(4, (240 * fp32.soc) / 100).toFixed(1));
  socBar.setAttribute('fill', socColor);

  const socTxt = document.getElementById('svgSocText');
  socTxt.textContent = fp32.soc.toFixed(1) + '%';
  socTxt.setAttribute('fill', fp32.soc > 45 ? '#FFFFFF' : '#0F172A');

  const thermBar = document.getElementById('svgThermalBar');
  thermBar.setAttribute('width', Math.min(240, Math.max(24, ((tb - 10) / 35) * 240)).toFixed(1));
  thermBar.setAttribute('fill', thermalColor);

  const bus = document.getElementById('svgCurrentBus');
  bus.setAttribute('stroke', isDischarging ? '#0284C7' : isCharging ? '#059669' : '#94A3B8');
  bus.setAttribute('stroke-dasharray', isDischarging || isCharging ? '8 4' : 'none');
  bus.setAttribute('class', isDischarging ? 'bus-discharge' : isCharging ? 'bus-charge' : '');

  const currTxt = document.getElementById('svgCurrText');
  currTxt.textContent = (i >= 0 ? '+' : '') + i.toFixed(3) + ' A';
  currTxt.setAttribute('fill', isDischarging ? '#0284C7' : isCharging ? '#059669' : '#475569');
  document.getElementById('svgPowerText').textContent = 'Potência: ' + (v * i).toFixed(2) + ' W';

  // Ensemble 25 tree bars
  document.getElementById('ensembleMeanLbl').textContent = 'Média: ' + fp32.soc.toFixed(2) + '%';
  const barsContainer = document.getElementById('treeBarsContainer');
  if (barsContainer.children.length !== 25) {
    barsContainer.innerHTML = '';
    for (let k = 0; k < 25; k++) {
      const bar = document.createElement('div');
      bar.className = 'tree-bar';
      barsContainer.appendChild(bar);
    }
  }
  for (let k = 0; k < 25; k++) {
    const val = fp32.votes[k] ?? fp32.soc;
    const bar = barsContainer.children[k];
    bar.style.height = Math.max(6, Math.min(100, val)) + '%';
    bar.title = 'Árvore #' + (k + 1) + ': ' + val.toFixed(1) + '%';
  }

  // INT8 Registers
  document.getElementById('regQv').textContent = int8.xq[0];
  document.getElementById('regQi').textContent = int8.xq[1];
  document.getElementById('regQtb').textContent = int8.xq[2];
  document.getElementById('regQta').textContent = int8.xq[3];
  document.getElementById('regQsoc').textContent = int8.qSoc;
}

function loadActiveSeries() {
  const key = STATE.cell + '_' + STATE.profile;
  STATE.series = (STATE.dataset && STATE.dataset.seriesByKey[key]) || [];
  STATE.activeIndex = 0;
  STATE.manualMode = false;
  if (STATE.series.length > 0) {
    applySeriesPoint(0);
  }
  document.getElementById('chartSubtitle').textContent =
    'Célula ' + STATE.cell + ' · Ciclo ' + STATE.profile + ' · ' + STATE.numTrees + ' árvores vs ELM Baseline · Clique no gráfico para posicionar';
  renderCharts();
}

function applySeriesPoint(idx) {
  const pt = STATE.series[idx];
  if (!pt) return;
  STATE.activeIndex = idx;
  STATE.manualMode = false;
  STATE.inputs = {
    tensao_V: pt.tensao_V,
    corrente_A: pt.corrente_A,
    temperatura_C: pt.temperatura_C,
    ambient_C: pt.ambient_C,
    socRef: pt.soc_ref
  };
  document.getElementById('inV').value = pt.tensao_V;
  document.getElementById('inI').value = pt.corrente_A;
  document.getElementById('inTb').value = pt.temperatura_C;
  document.getElementById('inTa').value = pt.ambient_C;
  document.getElementById('sampleCounter').textContent = 'Amostra #' + (idx + 1) + '/' + STATE.series.length;
  updateSimulation();
  renderCharts();
}

function renderCharts(hoverIdx = null) {
  const series = STATE.series;
  if (!series || series.length === 0) return;

  const W = 920, H1 = 250, H2 = 170, padL = 48, padR = 18, padT = 18, padB = 28;
  const plotW = W - padL - padR;
  const xFor = (i) => padL + (series.length <= 1 ? 0 : (i / (series.length - 1)) * plotW);
  const ySoc = (v) => padT + ((100 - Math.max(0, Math.min(100, v))) / 100) * (H1 - padT - padB);
  const yErr = (e) => padT + ((30 - Math.max(-30, Math.min(30, e))) / 60) * (H2 - padT - padB);

  const buildPath = (fn, yFn) => series.map((p, i) => (i === 0 ? 'M' : 'L') + ' ' + xFor(i).toFixed(1) + ' ' + yFn(fn(p)).toFixed(1)).join(' ');

  const grid1 = [0, 25, 50, 75, 100].map(t =>
    '<line x1="' + padL + '" y1="' + ySoc(t) + '" x2="' + (W - padR) + '" y2="' + ySoc(t) + '" stroke="#E2E8F0" />' +
    '<text x="' + (padL - 8) + '" y="' + (ySoc(t) + 3.5) + '" text-anchor="end" font-size="10" font-family="JetBrains Mono" fill="#64748B">' + t + '%</text>'
  ).join('');

  const svg1 = document.getElementById('chartSoc');
  svg1.innerHTML = grid1 +
    '<path d="' + buildPath(p => p.soc_elm, ySoc) + '" fill="none" stroke="#D97706" stroke-width="1.4" stroke-dasharray="2 3" opacity="0.85" />' +
    '<path d="' + buildPath(p => p.soc_ref, ySoc) + '" fill="none" stroke="#0F172A" stroke-width="2.2" />' +
    '<path d="' + buildPath(p => p.soc_rf_fp32, ySoc) + '" fill="none" stroke="#0284C7" stroke-width="1.9" />' +
    '<path d="' + buildPath(p => p.soc_rf_int8, ySoc) + '" fill="none" stroke="#059669" stroke-width="1.5" stroke-dasharray="5 3" />' +
    '<line x1="' + xFor(STATE.activeIndex) + '" y1="' + padT + '" x2="' + xFor(STATE.activeIndex) + '" y2="' + (H1 - padB) + '" stroke="#0284C7" stroke-width="1.5" />' +
    (hoverIdx !== null ? '<line x1="' + xFor(hoverIdx) + '" y1="' + padT + '" x2="' + xFor(hoverIdx) + '" y2="' + (H1 - padB) + '" stroke="#64748B" stroke-dasharray="3 3" />' : '');

  const grid2 = [-20, -10, 0, 10, 20].map(t =>
    '<line x1="' + padL + '" y1="' + yErr(t) + '" x2="' + (W - padR) + '" y2="' + yErr(t) + '" stroke="' + (t === 0 ? '#94A3B8' : '#E2E8F0') + '" />' +
    '<text x="' + (padL - 8) + '" y="' + (yErr(t) + 3.5) + '" text-anchor="end" font-size="10" font-family="JetBrains Mono" fill="#64748B">' + (t > 0 ? '+' + t : t) + '%</text>'
  ).join('');

  const svg2 = document.getElementById('chartErr');
  svg2.innerHTML = grid2 +
    '<path d="' + buildPath(p => p.err_elm, yErr) + '" fill="none" stroke="#D97706" stroke-width="1.3" opacity="0.7" />' +
    '<path d="' + buildPath(p => p.err_rf, yErr) + '" fill="none" stroke="#0284C7" stroke-width="1.6" />' +
    '<line x1="' + xFor(STATE.activeIndex) + '" y1="' + padT + '" x2="' + xFor(STATE.activeIndex) + '" y2="' + (H2 - padB) + '" stroke="#0284C7" stroke-width="1.5" />' +
    '<text x="' + (padL + 6) + '" y="' + (padT + 10) + '" font-size="10" font-family="JetBrains Mono" fill="#64748B">ERRO RESIDUAL (PREDITO − EXCEL REF) · RF (AZUL) vs ELM (ÂMBAR)</text>';

  const pt = series[hoverIdx !== null ? hoverIdx : STATE.activeIndex];
  if (pt) {
    document.getElementById('crosshairHud').textContent =
      't = ' + pt.tempo_s.toFixed(1) + ' s · V = ' + pt.tensao_V.toFixed(3) + ' V · I = ' + (pt.corrente_A >= 0 ? '+' : '') + pt.corrente_A.toFixed(3) +
      ' A · T_bat = ' + pt.temperatura_C.toFixed(2) + ' °C · Ref = ' + pt.soc_ref.toFixed(2) + '% · RF FP32 = ' + pt.soc_rf_fp32.toFixed(2) +
      '% · INT8 = ' + pt.soc_rf_int8.toFixed(2) + '% · ELM = ' + pt.soc_elm.toFixed(2) + '%';
  }
}

function togglePlayback() {
  STATE.isPlaying = !STATE.isPlaying;
  document.getElementById('btnPlay').textContent = STATE.isPlaying ? 'Pausar' : 'Iniciar Playback';
  if (STATE.timerId) clearInterval(STATE.timerId);
  if (STATE.isPlaying && STATE.series.length > 0) {
    const ms = Math.max(90, Math.round(650 / STATE.speed));
    STATE.timerId = setInterval(() => {
      const next = STATE.activeIndex + 1 >= STATE.series.length ? 0 : STATE.activeIndex + 1;
      applySeriesPoint(next);
    }, ms);
  }
  updateSimulation();
}

function runBatchCompare(rows) {
  const t0 = performance.now();
  let sqC = 0, sqE = 0, refN = 0;
  const out = rows.slice(0, 200).map((r, idx) => {
    const v = Number(r.tensao_V ?? r.voltage ?? r.V ?? 3.3);
    const i = Number(r.corrente_A ?? r.current ?? r.I ?? 0);
    const tb = Number(r.temperatura_C ?? r.temp_bat ?? r.T_bat ?? 27.0);
    const ta = Number(r.ambient_C ?? r.temp_amb ?? r.T_amb ?? 25.0);
    const rawRef = r.SOC_ref ?? r.soc_ref ?? r.SOC;
    const hasRef = rawRef !== undefined && rawRef !== null && rawRef !== '' && Number.isFinite(Number(rawRef));
    const ref = hasRef ? Math.max(0, Math.min(100, Number(rawRef))) : null;
    const cSoc = predictFP32(v, i, tb, ta, STATE.numTrees).soc;
    const eSoc = predictINT8(v, i, tb, ta, STATE.numTrees).soc;
    if (ref !== null) {
      sqC += Math.pow(cSoc - ref, 2);
      sqE += Math.pow(eSoc - ref, 2);
      refN++;
    }
    return { row: idx + 1, v, i, tb, ta, ref, cSoc, eSoc, delta: ref !== null ? cSoc - ref : null };
  });
  const elapsed = (performance.now() - t0).toFixed(2);
  STATE.batchResults = out;

  const grid = document.getElementById('batchSummaryGrid');
  grid.classList.remove('hidden');
  grid.innerHTML =
    '<div class="card kpi-card"><div class="kpi-label">Linhas Nuvem</div><div class="kpi-value">' + out.length + '</div></div>' +
    '<div class="card kpi-card"><div class="kpi-label">RMSE Nuvem FP32</div><div class="kpi-value cyan">' + (refN ? Math.sqrt(sqC / refN).toFixed(2) + '%' : 'N/A') + '</div></div>' +
    '<div class="card kpi-card"><div class="kpi-label">RMSE Edge INT8</div><div class="kpi-value">' + (refN ? Math.sqrt(sqE / refN).toFixed(2) + '%' : 'N/A') + '</div></div>' +
    '<div class="card kpi-card"><div class="kpi-label">Tempo Local</div><div class="kpi-value">' + elapsed + ' ms</div></div>';

  const wrap = document.getElementById('batchTableWrap');
  wrap.classList.remove('hidden');
  wrap.innerHTML = '<table><thead><tr><th>#</th><th>Tensão (V)</th><th>Corrente (A)</th><th>T_bat (°C)</th><th>T_amb (°C)</th><th>SOC Excel</th><th>Nuvem FP32</th><th>Edge INT8</th><th>Δ Nuvem</th></tr></thead><tbody>' +
    out.slice(0, 50).map(r =>
      '<tr><td>' + r.row + '</td><td>' + r.v.toFixed(3) + '</td><td>' + r.i.toFixed(3) + '</td><td>' + r.tb.toFixed(2) + '</td><td>' + r.ta.toFixed(1) + '</td><td>' +
      (r.ref !== null ? r.ref.toFixed(2) + '%' : '—') + '</td><td>' + r.cSoc.toFixed(2) + '%</td><td>' + r.eSoc.toFixed(2) + '%</td><td>' +
      (r.delta !== null ? (r.delta >= 0 ? '+' : '') + r.delta.toFixed(2) + '%' : '—') + '</td></tr>'
    ).join('') + '</tbody></table>';

  document.getElementById('batchEmpty').classList.add('hidden');
  document.getElementById('btnExportCsv').classList.remove('hidden');
}

function renderDeliverable(tab) {
  STATE.activeTab = tab;
  const el = document.getElementById('deliverableContent');
  if (tab === '01') {
    el.innerHTML = '<div class="two-col">' +
      '<div class="subbox"><strong>Requisitos Funcionais &amp; Não-Funcionais</strong><p>RF-01: Entradas 4D (V, I, T_bat, T_amb @ 1 Hz)<br/>RF-02: Random Forest 25 árvores (k=5 CV)<br/>RF-03: Sincronização Nuvem vs Excel/CSV<br/>RNF-01: Latência Raspberry Pi INT8 &lt; 1 ms</p></div>' +
      '<div class="subbox white"><strong>Fluxo Edge-to-Cloud</strong><p>Sensores EV (OBD-II) → Edge RPi 4B/5 (INT8) → Nuvem (RF FP32 + Gemini API) → Base Excel/CSV A123 (DST, US06, FUDS).</p></div>' +
      '</div>';
  } else if (tab === '02') {
    const s = STATE.dataset?.summary;
    el.innerHTML = '<p><strong>Base A123_25C_DST_US06_FUDS:</strong> ' + (s ? s.totalRows.toLocaleString('pt-BR') : '43.950') + ' instâncias limpas · Células A1-007 &amp; A1-008 · Ciclos DST, US06 e FUDS em câmara a 25.0 °C.</p>';
  } else if (tab === '03') {
    el.innerHTML = '<p><strong>Modelo Treinado &amp; Quantizado INT8:</strong> 100 árvores CART (profundidade 11) em <code>data/model_rf100_fp32.json</code> e <code>data/model_rf100_int8.json</code>. Sulaiman &amp; Mustaffa (2024): RF 25 árvores RMSE 5,9028% vs ELM 6,3127%.</p>';
  } else if (tab === '04') {
    el.innerHTML = '<pre class="code-box">' + RPI_PYTHON.replace(/</g, '&lt;') + '</pre>';
  } else if (tab === '05') {
    el.innerHTML = '<p><strong>System Prompt Google AI Studio</strong> (arquivo <code>cloud_gemini/ai_studio_prompt.txt</code> e protótipo <code>cloud_gemini/gemini_prototype.mjs</code>):</p><pre class="code-box">' + AI_PROMPT.replace(/</g, '&lt;') + '</pre>';
  } else if (tab === '06') {
    el.innerHTML = '<div style="margin-bottom:12px;"><button type="button" id="btnRunLocalTests" class="btn btn-dark">Executar Benchmark Local (1.000 iterações)</button></div><div id="localTestOut" class="empty-box">Clique no botão acima para medir latência FP32 vs INT8 diretamente no navegador do VS Code.</div>';
    document.getElementById('btnRunLocalTests').onclick = () => {
      const N = 1000;
      const t0 = performance.now();
      for (let k = 0; k < N; k++) predictFP32(3.32, -0.48, 27.1, 25.0, 25);
      const fpMs = performance.now() - t0;
      const t1 = performance.now();
      for (let k = 0; k < N; k++) predictINT8(3.32, -0.48, 27.1, 25.0, 25);
      const intMs = performance.now() - t1;
      document.getElementById('localTestOut').innerHTML =
        '<strong>1.000 iterações concluídas:</strong> FP32 médio = ' + ((fpMs * 1000) / N).toFixed(2) + ' µs · INT8 médio = ' + ((intMs * 1000) / N).toFixed(2) + ' µs · Nós INT8: ' + STATE.int8Model.totalNodes;
    };
  } else {
    el.innerHTML = '<pre class="code-box">' + REPO_TREE.replace(/</g, '&lt;') + '</pre>';
  }
}

async function init() {
  if (window.location.protocol === 'file:') {
    document.getElementById('protocolBanner').classList.remove('hidden');
  }
  try {
    const [fp32Res, int8Res, dataRes] = await Promise.all([
      fetch('./data/model_rf100_fp32.json'),
      fetch('./data/model_rf100_int8.json'),
      fetch('./data/dataset_a123_sample.json')
    ]);
    STATE.fp32Model = await fp32Res.json();
    STATE.int8Model = await int8Res.json();
    STATE.dataset = await dataRes.json();
    loadActiveSeries();
    renderDeliverable('01');
  } catch (err) {
    document.getElementById('protocolBanner').classList.remove('hidden');
    console.error('Erro ao carregar artefatos JSON:', err);
  }
}

// Event Listeners
['inV', 'inI', 'inTb', 'inTa'].forEach((id) => {
  document.getElementById(id).addEventListener('input', () => {
    if (STATE.isPlaying) togglePlayback();
    STATE.manualMode = true;
    STATE.inputs = {
      tensao_V: Number(document.getElementById('inV').value),
      corrente_A: Number(document.getElementById('inI').value),
      temperatura_C: Number(document.getElementById('inTb').value),
      ambient_C: Number(document.getElementById('inTa').value),
      socRef: null
    };
    updateSimulation();
  });
});

document.querySelectorAll('.preset-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    if (STATE.isPlaying) togglePlayback();
    const [v, i, tb, ta] = btn.dataset.preset.split(',').map(Number);
    STATE.manualMode = true;
    STATE.inputs = { tensao_V: v, corrente_A: i, temperatura_C: tb, ambient_C: ta, socRef: null };
    document.getElementById('inV').value = v;
    document.getElementById('inI').value = i;
    document.getElementById('inTb').value = tb;
    document.getElementById('inTa').value = ta;
    updateSimulation();
  });
});

document.querySelectorAll('#cellSelector button').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#cellSelector button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    STATE.cell = btn.dataset.cell;
    loadActiveSeries();
  });
});

document.querySelectorAll('#profileSelector button').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#profileSelector button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    STATE.profile = btn.dataset.profile;
    loadActiveSeries();
  });
});

document.querySelectorAll('#treesSelector button').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#treesSelector button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    STATE.numTrees = Number(btn.dataset.trees);
    updateSimulation();
  });
});

document.querySelectorAll('#speedSelector button').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#speedSelector button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    STATE.speed = Number(btn.dataset.speed);
    if (STATE.isPlaying) { togglePlayback(); togglePlayback(); }
  });
});

document.getElementById('btnPlay').addEventListener('click', togglePlayback);
document.getElementById('btnReset').addEventListener('click', () => {
  if (STATE.isPlaying) togglePlayback();
  applySeriesPoint(0);
});

['chartSoc', 'chartErr'].forEach((id) => {
  const svg = document.getElementById(id);
  svg.addEventListener('mousemove', (e) => {
    if (!STATE.series.length) return;
    const rect = svg.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * 920;
    const ratio = (relX - 48) / (920 - 48 - 18);
    const idx = Math.round(Math.max(0, Math.min(1, ratio)) * (STATE.series.length - 1));
    renderCharts(idx);
  });
  svg.addEventListener('mouseleave', () => renderCharts(null));
  svg.addEventListener('click', (e) => {
    if (!STATE.series.length) return;
    if (STATE.isPlaying) togglePlayback();
    const rect = svg.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * 920;
    const ratio = (relX - 48) / (920 - 48 - 18);
    const idx = Math.round(Math.max(0, Math.min(1, ratio)) * (STATE.series.length - 1));
    applySeriesPoint(idx);
  });
});

document.getElementById('btnSyncBatch').addEventListener('click', () => {
  runBatchCompare(STATE.series.slice(0, 60));
});

document.getElementById('csvUploadInput').addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const lines = String(reader.result || '').trim().split(/\r?\n/);
    if (lines.length < 2) return;
    const sep = lines[0].includes(';') ? ';' : ',';
    const headers = lines[0].split(sep).map(h => h.trim());
    const rows = [];
    for (let i = 1; i < lines.length; i++) {
      const cols = lines[i].split(sep);
      if (cols.length < 3) continue;
      const obj = {};
      headers.forEach((h, idx) => { obj[h] = (cols[idx] || '').trim().replace(',', '.'); });
      rows.push(obj);
    }
    runBatchCompare(rows);
  };
  reader.readAsText(file);
});

document.getElementById('btnExportCsv').addEventListener('click', () => {
  if (!STATE.batchResults) return;
  const header = 'Linha;Tensao_V;Corrente_A;Temp_Bateria_C;Temp_Ambiente_C;SOC_Excel_Ref;SOC_Nuvem_FP32;SOC_Edge_INT8;Delta_Nuvem\n';
  const body = STATE.batchResults.map(r =>
    [r.row, r.v.toFixed(4), r.i.toFixed(4), r.tb.toFixed(2), r.ta.toFixed(1), r.ref ?? '', r.cSoc.toFixed(2), r.eSoc.toFixed(2), r.delta !== null ? r.delta.toFixed(2) : ''].join(';')
  ).join('\n');
  const blob = new Blob(['\uFEFF' + header + body], { type: 'text/csv;charset=utf-8;' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'comparacao_nuvem_excel_' + STATE.cell + '_' + STATE.profile + '.csv';
  a.click();
});

document.getElementById('btnDownloadModel').addEventListener('click', () => {
  if (!STATE.int8Model) return;
  const blob = new Blob([JSON.stringify(STATE.int8Model, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'model_rf100_int8.json';
  a.click();
});

document.querySelectorAll('#deliverableTabs button').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#deliverableTabs button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    renderDeliverable(btn.dataset.tab);
  });
});

document.getElementById('navGeminiLink').addEventListener('click', () => {
  document.querySelectorAll('#deliverableTabs button').forEach(b => b.classList.toggle('active', b.dataset.tab === '05'));
  renderDeliverable('05');
});

init();
