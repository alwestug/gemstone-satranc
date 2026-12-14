/* Satranç Koçu — tarayıcı arayüzü (bağımlılıksız) */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const UNICODE = {
    P: "♙", N: "♘", B: "♗", R: "♖", Q: "♕", K: "♔",
    p: "♟", n: "♞", b: "♝", r: "♜", q: "♛", k: "♚",
  };
  const FILES = "abcdefgh";

  let lastState = null;
  let boardKey = "";
  let editMode = false;
  let editGrid = null;
  let editTurn = "w";
  let selectedPiece = "P";
  let calPoints = [];
  let calNatural = { w: 0, h: 0 };
  let collectSquare = null;
  let trainTimer = null;
  let toastTimer = null;

  // ------------------------------------------------------------------ yardımcılar
  function toast(message, type = "") {
    const el = $("#toast");
    el.textContent = message;
    el.className = "toast " + type;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 3800);
  }

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    let data = null;
    try { data = await res.json(); } catch (_) { /* boş yanıt */ }
    if (!res.ok || (data && data.ok === false)) {
      throw new Error((data && data.error) || `HTTP ${res.status}`);
    }
    return data || {};
  }

  function squareToRC(square, orientation) {
    const file = FILES.indexOf(square[0]);
    const rank = parseInt(square[1], 10);
    if (orientation === "white") return [8 - rank, file];
    return [rank - 1, 7 - file];
  }

  function rcToSquare(row, col, orientation) {
    if (orientation === "white") return FILES[col] + (8 - row);
    return FILES[7 - col] + (row + 1);
  }

  function pieceClass(label) {
    return label && label === label.toUpperCase() ? "white" : "black";
  }

  function formatEval(scoreCp, mateIn) {
    if (mateIn !== null && mateIn !== undefined) {
      return mateIn > 0 ? `Mat ${mateIn}` : `Rakip mat ${Math.abs(mateIn)}`;
    }
    const value = (scoreCp || 0) / 100;
    return (value >= 0 ? "+" : "") + value.toFixed(2);
  }

  function userPerspective(state, analysis) {
    const userWhite = state.user_color === "white";
    let score = analysis.score_cp || 0;
    let mate = analysis.mate_in;
    if (!userWhite) {
      score = -score;
      if (mate !== null && mate !== undefined) mate = -mate;
    }
    return { score, mate };
  }

  function gridToFen(grid, orientation, turn) {
    const at = (square) => {
      const [r, c] = squareToRC(square, orientation);
      return grid[r] ? grid[r][c] : ".";
    };
    const ranks = [];
    for (let rank = 8; rank >= 1; rank--) {
      let empty = 0;
      let chunk = "";
      for (let f = 0; f < 8; f++) {
        const label = at(FILES[f] + rank);
        if (!label || label === "." || label === "?") {
          empty++;
        } else {
          if (empty) { chunk += empty; empty = 0; }
          chunk += label;
        }
      }
      if (empty) chunk += empty;
      ranks.push(chunk);
    }
    let castling = "";
    if (at("e1") === "K" && at("h1") === "R") castling += "K";
    if (at("e1") === "K" && at("a1") === "R") castling += "Q";
    if (at("e8") === "k" && at("h8") === "r") castling += "k";
    if (at("e8") === "k" && at("a8") === "r") castling += "q";
    return `${ranks.join("/")} ${turn} ${castling || "-"} - 0 1`;
  }

  // ------------------------------------------------------------------ tahta
  function buildBoardGrid(state) {
    const grid = editMode && editGrid ? editGrid : state.grid;
    const orientation = state.orientation;
    const board = $("#board");
    board.innerHTML = "";
    const last = state.last_move ? new Set(state.last_move) : new Set();
    const analysis = state.analysis && state.analysis.fen === state.fen ? state.analysis : null;
    let bestFrom = null, bestTo = null;
    if (analysis && analysis.best_uci && analysis.best_uci.length >= 4) {
      bestFrom = analysis.best_uci.slice(0, 2);
      bestTo = analysis.best_uci.slice(2, 4);
    }

    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const sq = document.createElement("div");
        const square = rcToSquare(r, c, orientation);
        sq.className = "sq " + ((r + c) % 2 === 0 ? "light" : "dark");
        sq.dataset.square = square;
        if (last.has(square)) sq.classList.add("last");
        if (editMode) sq.classList.add("editable");
        if (square === bestFrom || square === bestTo) sq.classList.add("best");

        const label = grid && grid[r] ? grid[r][c] : ".";
        if (label && label !== "." && label !== "?") {
          const piece = document.createElement("span");
          piece.className = "piece " + pieceClass(label);
          piece.textContent = UNICODE[label] || "";
          sq.appendChild(piece);
        }

        if (c === 0) {
          const coord = document.createElement("span");
          coord.className = "coord rank";
          coord.textContent = square[1];
          sq.appendChild(coord);
        }
        if (r === 7) {
          const coord = document.createElement("span");
          coord.className = "coord file";
          coord.textContent = square[0];
          sq.appendChild(coord);
        }

        if (editMode) {
          sq.addEventListener("click", () => {
            if (!editGrid) return;
            const [er, ec] = squareToRC(square, orientation);
            editGrid[er][ec] = selectedPiece;
            boardKey = "";
            refreshView();
          });
        }
        board.appendChild(sq);
      }
    }
  }

  function drawArrow(state) {
    const line = $("#arrow-line");
    const outline = $("#arrow-outline");
    const analysis = state.analysis && state.analysis.fen === state.fen ? state.analysis : null;
    if (!analysis || !analysis.best_uci || analysis.best_uci.length < 4 || state.game_over) {
      line.style.display = "none";
      outline.style.display = "none";
      return;
    }
    const from = analysis.best_uci.slice(0, 2);
    const to = analysis.best_uci.slice(2, 4);
    const [r1, c1] = squareToRC(from, state.orientation);
    const [r2, c2] = squareToRC(to, state.orientation);
    const x1 = c1 + 0.5, y1 = r1 + 0.5, x2 = c2 + 0.5, y2 = r2 + 0.5;
    for (const el of [line, outline]) {
      el.setAttribute("x1", x1);
      el.setAttribute("y1", y1);
      el.setAttribute("x2", x2);
      el.setAttribute("y2", y2);
      el.style.display = "";
    }
  }

  // ------------------------------------------------------------------ paneller
  function renderPills(state) {
    const sourcePill = $("#pill-source");
    const sourceNames = { camera: "Kamera", screen: "Ekran", demo: "Demo", image: "Görüntü" };
    sourcePill.innerHTML = `<i></i>${sourceNames[state.source] || state.source}`;
    sourcePill.className = "pill " + (state.source ? "ok" : "");

    const boardPill = $("#pill-board");
    boardPill.innerHTML = `<i></i>${state.calibration_ready ? "Tahta hazır" : "Tahta yok"}`;
    boardPill.className = "pill " + (state.calibration_ready ? "ok" : "bad");

    const turnPill = $("#pill-turn");
    turnPill.innerHTML = `<i></i>Sıra: ${state.turn === "white" ? "Beyaz" : "Siyah"}`;
    turnPill.className = "pill " + (state.user_turn ? "ok" : "warn");

    const enginePill = $("#pill-engine");
    enginePill.innerHTML = `<i></i>${state.analysis_running ? "Motor düşünüyor" : "Motor hazır"}`;
    enginePill.className = "pill " + (state.analysis_running ? "warn" : "ok");
  }

  function renderAnalysis(state) {
    const analysis = state.analysis && state.analysis.fen === state.fen ? state.analysis : null;
    const bestSan = $("#best-san");
    const bestEval = $("#best-eval");
    const explanation = $("#best-explanation");
    const pv = $("#pv");
    const alts = $("#alts");
    const fill = $("#eval-fill");
    const status = $("#analysis-status");
    const engineInfo = $("#engine-info");
    const banner = $("#turn-banner");

    if (state.game_over) {
      banner.textContent = "Oyun bitti";
      banner.className = "turn-banner opponent";
    } else if (state.user_turn) {
      banner.textContent = state.analysis_running ? "Sıra sende · koç düşünüyor…" : "Sıra sende";
      banner.className = "turn-banner";
    } else {
      banner.textContent = "Rakip oynuyor · kamera hamleyi bekliyor";
      banner.className = "turn-banner opponent";
    }

    if (state.analysis_running) {
      status.textContent = "Analiz ediliyor…";
    } else if (analysis) {
      status.textContent = analysis.game_over || "Öneri hazır";
    } else {
      status.textContent = state.status || "Hazır";
    }

    if (!analysis || !analysis.best_san) {
      bestSan.textContent = "—";
      bestEval.textContent = "0.00";
      bestEval.className = "eval";
      explanation.textContent = state.status || "Tahtayı göster, koç konumu okusun.";
      pv.textContent = "—";
      alts.innerHTML = "";
      fill.style.width = "50%";
      engineInfo.textContent = "Derinlik — · Düğüm — · Süre —";
      return;
    }

    const { score, mate } = userPerspective(state, analysis);
    bestSan.textContent = analysis.best_san;
    bestEval.textContent = formatEval(score, mate);
    bestEval.className = "eval" + (score < 0 ? " negative" : "");
    explanation.textContent = analysis.explanation || "";
    pv.textContent = (analysis.pv_san && analysis.pv_san.length) ? analysis.pv_san.slice(0, 8).join(" ") : "—";
    let percent = 50 + 50 * Math.tanh(score / 500);
    if (mate !== null && mate !== undefined) percent = mate > 0 ? 96 : 4;
    fill.style.width = Math.max(4, Math.min(96, percent)).toFixed(1) + "%";

    alts.innerHTML = "";
    (analysis.alternatives || []).slice(0, 4).forEach((alt, index) => {
      const row = document.createElement("div");
      row.className = "alt";
      const left = document.createElement("span");
      left.innerHTML = index === 0
        ? `<b>${alt.san}</b> <span class="muted">en iyi</span>`
        : `<b>${alt.san}</b>`;
      const right = document.createElement("span");
      right.className = "alt-score";
      let altScore = alt.score_cp || 0;
      let altMate = alt.mate_in;
      if (state.user_color !== "white") {
        altScore = -altScore;
        if (altMate !== null && altMate !== undefined) altMate = -altMate;
      }
      right.textContent = formatEval(altScore, altMate);
      row.appendChild(left);
      row.appendChild(right);
      alts.appendChild(row);
    });

    engineInfo.textContent = `Derinlik ${analysis.depth || "—"} · ${(analysis.nodes || 0).toLocaleString("tr-TR")} düğüm · ${analysis.time_ms || 0} ms · ${analysis.engine || ""}`;
  }

  function renderTemplates(state) {
    const counts = state.template_counts || {};
    const total = Object.values(counts).reduce((a, b) => a + b, 0);
    $("#template-total").textContent = `${total} örnek`;
    const box = $("#template-counts");
    box.innerHTML = "";
    const order = ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k", "."];
    order.forEach((label) => {
      const n = counts[label] || 0;
      const chip = document.createElement("span");
      chip.className = "tcount";
      chip.innerHTML = `<span>${label === "." ? "×" : (UNICODE[label] || label)}</span><b>${n}</b>`;
      box.appendChild(chip);
    });
    const collectBox = $("#collect-counts");
    if (collectBox) collectBox.innerHTML = box.innerHTML;
  }

  function renderMoves(state) {
    const moves = state.move_log || [];
    const box = $("#moves");
    if (!moves.length) {
      box.textContent = "Henüz hamle yok.";
      return;
    }
    box.innerHTML = "";
    moves.forEach((m, i) => {
      const span = document.createElement("span");
      span.className = "move";
      span.textContent = (i % 2 === 0 ? `${Math.floor(i / 2) + 1}. ` : "") + m;
      box.appendChild(span);
    });
    box.scrollTop = box.scrollHeight;
  }

  function renderCameraNote(state) {
    const note = $("#camera-note");
    const status = $("#camera-status");
    status.textContent = state.status || "";
    if (state.source === "demo") {
      note.textContent = "Demo tahtası · gerçek kamera yok";
    } else if (!state.calibration_ready) {
      note.textContent = "Tahta bulunamadı · otomatik bul veya 4 köşe kalibre et";
    } else if (state.status_code === "uncertain") {
      note.textContent = "Tanıma belirsiz · taşları kontrol et";
    } else if (state.analysis_running) {
      note.textContent = "Koç düşünüyor…";
    } else {
      note.textContent = state.status || "Canlı";
    }
  }

  function refreshView() {
    if (!lastState) return;
    const state = lastState;
    const key = JSON.stringify([
      state.fen, state.orientation, state.last_move,
      state.analysis ? state.analysis.best_uci : null,
      state.analysis ? state.analysis.fen : null,
      editMode, editGrid,
    ]);
    if (key !== boardKey) {
      buildBoardGrid(state);
      boardKey = key;
    }
    drawArrow(state);
    renderPills(state);
    renderAnalysis(state);
    renderTemplates(state);
    renderMoves(state);
    renderCameraNote(state);
  }

  async function refresh() {
    try {
      const data = await api("/api/state");
      lastState = data;
      refreshView();
    } catch (err) {
      $("#camera-status").textContent = "Sunucuya ulaşılamadı";
    }
  }

  // ------------------------------------------------------------------ kalibrasyon
  function openModal(id) { $("#" + id).classList.remove("hidden"); }
  function closeModal(id) { $("#" + id).classList.add("hidden"); }

  async function openCalibration() {
    calPoints = [];
    $("#cal-points").innerHTML = "";
    $("#cal-count").textContent = "0 / 4 köşe";
    $("#btn-cal-save").disabled = true;
    openModal("modal-calibrate");
    try {
      const res = await fetch("/api/snapshot");
      if (!res.ok) throw new Error("Kamera karesi yok. Önce kamerayı başlat.");
      const blob = await res.blob();
      const img = $("#cal-img");
      img.src = URL.createObjectURL(blob);
      img.onload = () => {
        calNatural = { w: img.naturalWidth, h: img.naturalHeight };
      };
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function renderCalPoints() {
    const box = $("#cal-points");
    box.innerHTML = "";
    calPoints.forEach((p, i) => {
      const dot = document.createElement("div");
      dot.className = "cal-dot";
      dot.style.left = (100 * p[0] / (calNatural.w || 1)) + "%";
      dot.style.top = (100 * p[1] / (calNatural.h || 1)) + "%";
      dot.textContent = String(i + 1);
      box.appendChild(dot);
    });
    $("#cal-count").textContent = `${calPoints.length} / 4 köşe`;
    $("#btn-cal-save").disabled = calPoints.length !== 4;
  }

  $("#cal-wrap")?.addEventListener("click", (event) => {
    if (calPoints.length >= 4) return;
    const img = $("#cal-img");
    const rect = img.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const x = (event.clientX - rect.left) * (img.naturalWidth / rect.width);
    const y = (event.clientY - rect.top) * (img.naturalHeight / rect.height);
    if (x < 0 || y < 0 || x > img.naturalWidth || y > img.naturalHeight) return;
    calPoints.push([Math.round(x), Math.round(y)]);
    renderCalPoints();
  });

  $("#btn-cal-reset")?.addEventListener("click", () => {
    calPoints = [];
    renderCalPoints();
  });

  $("#btn-cal-auto")?.addEventListener("click", async () => {
    try {
      const data = await api("/api/autocalibrate", { method: "POST", body: "{}" });
      toast(data.message || "Tahta bulundu", "ok");
      closeModal("modal-calibrate");
      refresh();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  $("#btn-cal-save")?.addEventListener("click", async () => {
    try {
      const data = await api("/api/calibrate", {
        method: "POST",
        body: JSON.stringify({ corners: calPoints }),
      });
      toast(data.message || "Kalibrasyon kaydedildi", "ok");
      closeModal("modal-calibrate");
      refresh();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  // ------------------------------------------------------------------ taş toplama
  const COLLECT_LABELS = ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k", "."];

  function buildPalette(container, onSelect) {
    container.innerHTML = "";
    COLLECT_LABELS.forEach((label) => {
      const btn = document.createElement("button");
      btn.className = "pal-btn" + (label === "." ? " erase" : (pieceClass(label) === "black" ? " black-piece" : ""));
      btn.textContent = label === "." ? "×" : UNICODE[label];
      btn.title = label === "." ? "Boş kare" : label;
      btn.addEventListener("click", () => {
        $$(".pal-btn", container).forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        onSelect(label);
      });
      container.appendChild(btn);
    });
  }

  function buildCollectCells() {
    const box = $("#collect-cells");
    box.innerHTML = "";
    const orientation = lastState ? lastState.orientation : "white";
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const cell = document.createElement("div");
        cell.className = "ccell";
        cell.dataset.square = rcToSquare(r, c, orientation);
        cell.addEventListener("click", () => {
          collectSquare = cell.dataset.square;
          $$(".ccell", box).forEach((x) => x.classList.toggle("selected", x === cell));
          $("#collect-square").textContent = collectSquare;
          $("#collect-status").textContent = `${collectSquare} seçildi · taşı seç`;
        });
        box.appendChild(cell);
      }
    }
  }

  async function openCollect() {
    openModal("modal-collect");
    collectSquare = null;
    $("#collect-square").textContent = "—";
    $("#collect-status").textContent = "Kare seç";
    buildCollectCells();
    try {
      const res = await fetch("/api/warped");
      if (!res.ok) throw new Error("Tahta görüntüsü yok. Önce kamerayı aç ve tahtayı kalibre et.");
      const blob = await res.blob();
      $("#collect-img").src = URL.createObjectURL(blob);
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------ ayarlar
  function fillSettings(state) {
    const s = state.settings || {};
    $("#set-source").value = state.source || "camera";
    $("#set-camera").value = s.camera_index ?? 0;
    $("#set-monitor").value = s.screen_monitor ?? 1;
    $("#set-image").value = s.image_path || "";
    $("#set-user-color").value = state.user_color || "white";
    $("#set-orientation").value = state.orientation || "white";
    $("#set-backend").value = s.backend || "auto";
    $("#set-engine-time").value = s.engine_time_ms || 900;
    $("#set-engine-depth").value = s.engine_depth || 4;
    $("#set-stability").value = s.stability_frames || 2;
    $("#set-auto").checked = !!s.auto_advise;
    $("#set-overlay").checked = s.show_overlay !== false;
  }

  async function saveSettings() {
    const payload = {
      source: $("#set-source").value,
      camera_index: parseInt($("#set-camera").value, 10) || 0,
      screen_monitor: parseInt($("#set-monitor").value, 10) || 1,
      image_path: $("#set-image").value.trim(),
      user_color: $("#set-user-color").value,
      orientation: $("#set-orientation").value,
      backend: $("#set-backend").value,
      engine_time_ms: parseInt($("#set-engine-time").value, 10) || 900,
      engine_depth: parseInt($("#set-engine-depth").value, 10) || 4,
      stability_frames: parseInt($("#set-stability").value, 10) || 2,
      auto_advise: $("#set-auto").checked,
      show_overlay: $("#set-overlay").checked,
    };
    try {
      const data = await api("/api/settings", { method: "POST", body: JSON.stringify(payload) });
      toast(data.message || "Ayarlar kaydedildi", "ok");
      closeModal("modal-settings");
      refresh();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------ eğitim
  async function startTraining() {
    const log = $("#train-log");
    log.classList.remove("hidden");
    log.textContent = "Eğitim başlatılıyor…\n";
    try {
      const data = await api("/api/train", {
        method: "POST",
        body: JSON.stringify({ epochs: 8, samples: 220 }),
      });
      toast(data.message || "Eğitim başladı", "ok");
      if (trainTimer) clearInterval(trainTimer);
      trainTimer = setInterval(pollTraining, 1600);
    } catch (err) {
      log.textContent += "HATA: " + err.message + "\n";
      toast(err.message, "error");
    }
  }

  async function pollTraining() {
    try {
      const data = await api("/api/train/status");
      const t = data.training || {};
      $("#train-log").textContent = t.log || "";
      $("#train-log").scrollTop = $("#train-log").scrollHeight;
      if (!t.running) {
        clearInterval(trainTimer);
        trainTimer = null;
        if (t.error) {
          toast("Eğitim hatası: " + t.error, "error");
        } else if (t.result) {
          toast(`Eğitim bitti · doğruluk ${(100 * (t.result.accuracy || 0)).toFixed(1)}%`, "ok");
          refresh();
        }
      }
    } catch (err) {
      clearInterval(trainTimer);
      trainTimer = null;
      toast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------ olaylar
  function bind() {
    $("#btn-help").addEventListener("click", () => openModal("modal-help"));
    $("#btn-settings").addEventListener("click", () => {
      if (lastState) fillSettings(lastState);
      openModal("modal-settings");
    });
    $("#btn-settings-save").addEventListener("click", saveSettings);

    $("#btn-autocal").addEventListener("click", async () => {
      try {
        const data = await api("/api/autocalibrate", { method: "POST", body: "{}" });
        toast(data.message || "Tahta bulundu", "ok");
        refresh();
      } catch (err) { toast(err.message, "error"); }
    });
    $("#btn-calibrate").addEventListener("click", openCalibration);
    $("#btn-snapshot").addEventListener("click", openCalibration);

    $("#btn-recommend").addEventListener("click", async () => {
      try {
        const data = await api("/api/recommend", { method: "POST", body: JSON.stringify({ force: true }) });
        toast(data.message || "Analiz başladı", "ok");
        refresh();
      } catch (err) { toast(err.message, "error"); }
    });
    $("#btn-play").addEventListener("click", async () => {
      try {
        const data = await api("/api/demo/play", { method: "POST", body: "{}" });
        toast(data.message || "Hamle oynandı", "ok");
        refresh();
      } catch (err) { toast(err.message, "error"); }
    });
    $("#btn-demo-opponent").addEventListener("click", async () => {
      try {
        const data = await api("/api/demo/opponent", { method: "POST", body: "{}" });
        toast(data.message || "Rakip oynadı", "ok");
        refresh();
      } catch (err) { toast(err.message, "error"); }
    });
    $("#btn-demo-reset").addEventListener("click", async () => {
      try {
        await api("/api/reset", { method: "POST", body: "{}" });
        toast("Yeni oyun", "ok");
        refresh();
      } catch (err) { toast(err.message, "error"); }
    });

    $("#btn-flip").addEventListener("click", async () => {
      const next = lastState && lastState.orientation === "white" ? "black" : "white";
      try {
        await api("/api/orientation", { method: "POST", body: JSON.stringify({ orientation: next }) });
        refresh();
      } catch (err) { toast(err.message, "error"); }
    });
    $("#btn-undo").addEventListener("click", async () => {
      try {
        const data = await api("/api/undo", { method: "POST", body: "{}" });
        toast(data.message || "Geri alındı", "ok");
        refresh();
      } catch (err) { toast(err.message, "error"); }
    });

    $("#btn-edit").addEventListener("click", async () => {
      if (editMode) {
        cancelEdit();
        return;
      }
      if (!lastState) return;
      editMode = true;
      editGrid = lastState.grid.map((row) => row.slice());
      editTurn = lastState.turn === "white" ? "w" : "b";
      selectedPiece = "P";
      $("#editor").classList.remove("hidden");
      $("#btn-edit").textContent = "Düzenlemeyi bitir";
      $$("#edit-turn button").forEach((b) => b.classList.toggle("active", b.dataset.turn === editTurn));
      buildPalette($("#palette"), (label) => { selectedPiece = label; });
      $$("#palette .pal-btn")[0]?.classList.add("active");
      try { await api("/api/editing", { method: "POST", body: JSON.stringify({ editing: true }) }); } catch (_) {}
      boardKey = "";
      refreshView();
    });

    $$("#edit-turn button").forEach((btn) => {
      btn.addEventListener("click", () => {
        editTurn = btn.dataset.turn;
        $$("#edit-turn button").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    $("#btn-editor-apply").addEventListener("click", async () => {
      if (!editGrid || !lastState) return;
      const fen = gridToFen(editGrid, lastState.orientation, editTurn);
      try {
        await api("/api/position", { method: "POST", body: JSON.stringify({ fen }) });
        await api("/api/editing", { method: "POST", body: JSON.stringify({ editing: false }) });
        editMode = false;
        editGrid = null;
        $("#editor").classList.add("hidden");
        $("#btn-edit").textContent = "Tahta düzenle";
        boardKey = "";
        toast("Konum uygulandı", "ok");
        refresh();
      } catch (err) { toast(err.message, "error"); }
    });
    $("#btn-editor-cancel").addEventListener("click", cancelEdit);

    $("#btn-copy-fen").addEventListener("click", async () => {
      if (!lastState) return;
      try {
        await navigator.clipboard.writeText(lastState.fen);
        toast("FEN kopyalandı", "ok");
      } catch (_) {
        toast(lastState.fen);
      }
    });
    $("#btn-fen").addEventListener("click", async () => {
      const fen = $("#fen-input").value.trim();
      if (!fen) return;
      try {
        await api("/api/position", { method: "POST", body: JSON.stringify({ fen }) });
        toast("Konum uygulandı", "ok");
        refresh();
      } catch (err) { toast(err.message, "error"); }
    });

    $("#btn-collect").addEventListener("click", openCollect);
    $("#btn-train").addEventListener("click", startTraining);

    $$("[data-close]").forEach((btn) => {
      btn.addEventListener("click", () => closeModal(btn.dataset.close));
    });
    $$(".modal").forEach((modal) => {
      modal.addEventListener("click", (event) => {
        if (event.target === modal) modal.classList.add("hidden");
      });
    });
  }

  function cancelEdit() {
    editMode = false;
    editGrid = null;
    $("#editor").classList.add("hidden");
    $("#btn-edit").textContent = "Tahta düzenle";
    api("/api/editing", { method: "POST", body: JSON.stringify({ editing: false }) }).catch(() => {});
    boardKey = "";
    refreshView();
  }

  // ------------------------------------------------------------------ başlat
  bind();
  buildPalette($("#collect-palette"), async (label) => {
    if (!collectSquare) {
      toast("Önce tahtada bir kare seç", "error");
      return;
    }
    try {
      const data = await api("/api/template", {
        method: "POST",
        body: JSON.stringify({ square: collectSquare, label }),
      });
      $("#collect-status").textContent = data.message || "Şablon kaydedildi";
      toast(data.message || "Şablon kaydedildi", "ok");
      refresh();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  refresh();
  setInterval(refresh, 800);
})();
