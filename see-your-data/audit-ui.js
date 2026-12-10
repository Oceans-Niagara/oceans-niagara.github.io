import initWasm, { audit_bytes_with_policy_json, audit_diff_bytes_with_policy_json } from "./pkg/linkguard_wasm.js";

let wasmReady = null;
let renderOpticsCb = null;
let lastReportJson = "";
let uploadedBytesA = null;
let uploadedBytesB = null;

const el = (id) => document.getElementById(id);

function ensureWasm() {
  if (!wasmReady) wasmReady = initWasm();
  return wasmReady;
}

function bytesToHex(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

function parseInput(mode, text, uploaded) {
  if (mode === "file") {
    if (!uploaded) throw new Error("Choose a binary file first.");
    return uploaded;
  }
  const clean = (text || "").trim();
  if (!clean) return new Uint8Array(0);
  if (mode === "hex") {
    const hex = clean.replace(/0x/gi, "").replace(/[\s,:\-;{}\[\]]+/g, "");
    if (hex.length % 2 !== 0 || /[^0-9a-f]/i.test(hex)) {
      throw new Error("Invalid hex string (must be even-length 0-9a-f).");
    }
    const out = new Uint8Array(hex.length / 2);
    for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(2 * i, 2 * i + 2), 16);
    return out;
  }
  if (mode === "base64") {
    let b64 = clean.replace(/\s+/g, "").replace(/-/g, "+").replace(/_/g, "/");
    if (b64.length % 4 === 1) throw new Error("Invalid Base64 input length.");
    while (b64.length % 4 !== 0) b64 += "=";
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  return new TextEncoder().encode(text);
}

function genXorshift64(n) {
  let x = 0x9e3779b97f4a7c15n;
  const mask = 0xffffffffffffffffn;
  const mul = 0x2545f4914f6cdd1dn;
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    x ^= (x >> 12n);
    x ^= ((x << 25n) & mask);
    x ^= (x >> 27n);
    out[i] = Number(((x * mul) & mask) >> 56n);
  }
  return out;
}

function genWeakLcg(n) {
  let s = 1337 >>> 0;
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1103515245) + 12345) >>> 0;
    out[i] = s & 0xff;
  }
  return out;
}

function buildBitAperture(bytes, strideBits, pAdj) {
  const w = 256, h = 256;
  const aperture = new Float32Array(w * h);
  if (!bytes || bytes.length === 0) return { aperture, height: h, width: w, meta: { orig_size: [w, h] } };
  const totalBits = bytes.length * 8;
  const snapStride = strideBits && strideBits >= 8 && strideBits <= 256 && pAdj < 0.01 ? strideBits : 256;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const bitIdx = (y * snapStride + (x % snapStride)) % totalBits;
      const bit = (bytes[bitIdx >> 3] >> (7 - (bitIdx & 7))) & 1;
      aperture[y * w + x] = bit;
    }
  }
  return {
    aperture,
    height: h,
    width: w,
    meta: { orig_size: [w, h], stride_snapped_bits: snapStride, bytes: bytes.length },
  };
}

function computeOverall(report) {
  if (!report || !report.gates) return "inconclusive";
  if (report.gates.some((g) => g.verdict === "fail")) return "fail";
  if (report.gates.some((g) => g.verdict === "inconclusive")) return "inconclusive";
  return "pass";
}

function verdictLabel(v) {
  if (v === "pass") return "PASS";
  if (v === "fail") return "FAIL";
  return "INCONCLUSIVE";
}

function flashBtn(btn, msg) {
  const orig = btn.textContent;
  btn.textContent = msg;
  setTimeout(() => { btn.textContent = orig; }, 1200);
}

export async function runAuditView() {
  const errBox = el("audit-error");
  errBox.classList.add("hidden");

  let bytesA, bytesB = null;
  const modeA = el("audit-format-a").value;
  const diffOn = el("audit-diff-enable").checked;
  const modeB = el("audit-format-b").value;

  try {
    bytesA = parseInput(modeA, el("audit-input-a").value, uploadedBytesA);
    if (diffOn) {
      bytesB = parseInput(modeB, el("audit-input-b").value, uploadedBytesB);
    }
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
    return;
  }

  await ensureWasm();

  let report, diffObj = null;
  let visualBytes = bytesA;
  if (diffOn && bytesB && bytesB.length > 0) {
    const pol = el("audit-policy").value;
    const raw = audit_diff_bytes_with_policy_json(bytesA, bytesB, pol);
    diffObj = JSON.parse(raw);
    lastReportJson = JSON.stringify(diffObj, null, 2);
    report = diffObj.xor_report;
    const n = Math.min(bytesA.length, bytesB.length);
    const xor = new Uint8Array(n);
    for (let i = 0; i < n; i++) xor[i] = bytesA[i] ^ bytesB[i];
    visualBytes = xor;
  } else {
    const pol = el("audit-policy").value;
    const raw = audit_bytes_with_policy_json(bytesA, pol);
    report = JSON.parse(raw);
    lastReportJson = JSON.stringify(report, null, 2);
  }

  const overall = computeOverall(report);
  const pill = el("audit-verdict-pill");
  pill.textContent = `Verdict: ${verdictLabel(overall)}`;
  pill.className = `verdict-pill ${overall}`;

  el("audit-meta-line").textContent =
    `Policy: ${report.policy} | Tier: ${report.tier.toUpperCase()} | ${report.input_len.toLocaleString()} B | SHA-256: ${(report.input_sha256 || "-").slice(0, 16)}...`;

  el("a-min-ent").textContent =
    report.min_entropy_bpb != null ? `${report.min_entropy_bpb.toFixed(3)} b/B` : "n/a (<64 B)";
  el("a-pq-margin").textContent =
    report.pq_margin_bits != null ? `${report.pq_margin_bits.toFixed(1)} bits` : "n/a (<64 B)";
  el("a-sweep").textContent = report.sweep
    ? `${report.sweep.worst_stride_bits}b / ${report.sweep.peak_snr_db.toFixed(1)} dB`
    : "n/a (<64 B)";
  el("a-diff-nmi").textContent = diffObj ? `${diffObj.nmi.toFixed(4)}` : "—";

  const tbody = el("audit-gates-body");
  tbody.innerHTML = "";
  for (const g of report.gates) {
    const tr = document.createElement("tr");
    const padj = g.p_adjusted != null ? g.p_adjusted.toExponential(2) : "—";
    tr.innerHTML = `
      <td class="mono">${g.id}</td>
      <td><span class="verdict-badge ${g.verdict}">${verdictLabel(g.verdict)}</span></td>
      <td class="mono">${g.metric.toFixed(4)}</td>
      <td class="mono">${g.threshold.toFixed(4)}</td>
      <td class="mono">${padj}</td>
      <td>${g.note}</td>
    `;
    tbody.appendChild(tr);
  }

  el("audit-json-preview").textContent = lastReportJson;

  if (renderOpticsCb && visualBytes.length > 0) {
    const stride = report.sweep ? report.sweep.worst_stride_bits : 256;
    const pAdj = report.sweep ? report.sweep.p_adjusted : 1.0;
    const imgObj = buildBitAperture(visualBytes, stride, pAdj);
    await renderOpticsCb(imgObj, el("audit-aperture-canvas"), el("audit-light-canvas"));
    const snapped = stride && pAdj < 0.01 ? `snapped to worst stride ${stride} bits` : "256-bit wrap";
    el("audit-optics-cap").textContent = diffObj
      ? `XOR(A, B) optical field (${snapped}) — plaintext patterns emerge if a nonce was reused.`
      : `Payload optical field (${snapped}) — periodic leaks create bright spikes/bars.`;
  }
}

export function initAuditUi({ renderAuditOptics }) {
  renderOpticsCb = renderAuditOptics;

  const setPreset = (preset) => {
    uploadedBytesA = null;
    uploadedBytesB = null;
    el("audit-file-a").value = "";
    el("audit-file-b").value = "";
    el("audit-format-a").value = "hex";
    el("audit-format-b").value = "hex";
    el("audit-file-wrap-a").classList.add("hidden");
    el("audit-file-wrap-b").classList.add("hidden");

    if (preset === "weak_lcg") {
      el("audit-diff-enable").checked = false;
      el("audit-diff-box").classList.add("hidden");
      el("audit-policy").value = "default";
      el("audit-input-a").value = bytesToHex(genWeakLcg(4096));
    } else if (preset === "csprng") {
      el("audit-diff-enable").checked = false;
      el("audit-diff-box").classList.add("hidden");
      el("audit-policy").value = "default";
      const rng = new Uint8Array(4096);
      crypto.getRandomValues(rng);
      el("audit-input-a").value = bytesToHex(rng);
    } else if (preset === "reused_nonce") {
      const ks = genXorshift64(1024);
      const p1 = new TextEncoder().encode("HEADER_FRAME_001:telemetry_ok____".repeat(32));
      const p2 = new TextEncoder().encode("SECRET_SESSION_KEY=ADMIN_TOKEN_99".repeat(32));
      const c1 = new Uint8Array(1024);
      const c2 = new Uint8Array(1024);
      for (let i = 0; i < 1024; i++) { c1[i] = ks[i] ^ p1[i]; c2[i] = ks[i] ^ p2[i]; }
      el("audit-diff-enable").checked = true;
      el("audit-diff-box").classList.remove("hidden");
      el("audit-policy").value = "default";
      el("audit-input-a").value = bytesToHex(c1);
      el("audit-input-b").value = bytesToHex(c2);
    } else if (preset === "ml_kem") {
      el("audit-diff-enable").checked = false;
      el("audit-diff-box").classList.add("hidden");
      el("audit-policy").value = "ml-kem-ciphertext";
      el("audit-input-a").value = bytesToHex(genXorshift64(1088));
    } else if (preset === "tiny_key") {
      el("audit-diff-enable").checked = false;
      el("audit-diff-box").classList.add("hidden");
      el("audit-policy").value = "pqc-key-material";
      el("audit-input-a").value = bytesToHex(genXorshift64(32));
    }
    runAuditView();
  };

  document.querySelectorAll("[data-audit-preset]").forEach((btn) => {
    btn.addEventListener("click", () => setPreset(btn.dataset.auditPreset));
  });

  el("audit-format-a").addEventListener("change", () => {
    el("audit-file-wrap-a").classList.toggle("hidden", el("audit-format-a").value !== "file");
    runAuditView();
  });
  el("audit-format-b").addEventListener("change", () => {
    el("audit-file-wrap-b").classList.toggle("hidden", el("audit-format-b").value !== "file");
    runAuditView();
  });

  el("audit-file-a").addEventListener("change", async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    uploadedBytesA = new Uint8Array(await f.arrayBuffer());
    el("audit-file-info-a").textContent = `${f.name} (${uploadedBytesA.length.toLocaleString()} B)`;
    runAuditView();
  });

  el("audit-file-b").addEventListener("change", async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    uploadedBytesB = new Uint8Array(await f.arrayBuffer());
    el("audit-file-info-b").textContent = `${f.name} (${uploadedBytesB.length.toLocaleString()} B)`;
    runAuditView();
  });

  el("audit-policy").addEventListener("change", runAuditView);

  el("audit-diff-enable").addEventListener("change", () => {
    el("audit-diff-box").classList.toggle("hidden", !el("audit-diff-enable").checked);
    runAuditView();
  });

  let t;
  const debouncedRun = () => { clearTimeout(t); t = setTimeout(runAuditView, 180); };
  el("audit-input-a").addEventListener("input", debouncedRun);
  el("audit-input-b").addEventListener("input", debouncedRun);

  el("audit-copy-json").addEventListener("click", async (e) => {
    await navigator.clipboard.writeText(lastReportJson || "{}");
    flashBtn(e.target, "Copied!");
  });

  el("audit-copy-cli").addEventListener("click", async (e) => {
    const cmd = el("audit-diff-enable").checked
      ? `gardawg audit payload_a.bin --diff payload_b.bin --policy ${el("audit-policy").value} --format sarif --output audit.sarif`
      : `gardawg audit payload.bin --policy ${el("audit-policy").value} --format sarif --output audit.sarif`;
    await navigator.clipboard.writeText(cmd);
    flashBtn(e.target, "Copied!");
  });

  el("audit-copy-gh").addEventListener("click", async (e) => {
    const yaml = `- uses: Oceans-Niagara/gardawg-action@v1
  with:
    path: ./artifacts/firmware.bin
    policy: ${el("audit-policy").value}`;
    await navigator.clipboard.writeText(yaml);
    flashBtn(e.target, "Copied!");
  });

  setPreset("weak_lcg");
}