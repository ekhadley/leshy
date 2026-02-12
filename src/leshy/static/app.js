// Leshy - Interactive token explorer
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const tooltip = document.getElementById("tooltip");
const btnTop = document.getElementById("btn-top");
const btnSample = document.getElementById("btn-sample");
const btnSampleUntilBranch = document.getElementById("btn-sample-until-branch");
const inputProbCutoff = document.getElementById("input-prob-cutoff");
const inputMaxLength = document.getElementById("input-max-length");
const preview = document.getElementById("preview");
const previewText = document.getElementById("preview-text");
const previewTokens = document.getElementById("preview-tokens");
const btnTheme = document.getElementById("btn-theme");
const btnSort = document.getElementById("btn-sort");
const inputTopK = document.getElementById("input-topk");
let numTopTokens = 5;

inputTopK.addEventListener("change", () => {
  numTopTokens = Math.max(1, Math.min(20, parseInt(inputTopK.value) || 5));
  inputTopK.value = numTopTokens;
  updatePreview();
});

// --- Theme ---
const themes = {
  dark:  { bg: "#1a1a2e", fg: "#e0e0e0", panel: "#16213e", border: "#0f3460", accent: "#e94560", hover: "#1a1a3e", selected: "#0f3460" },
  light: { bg: "#f0f0f4", fg: "#222",     panel: "#fff",    border: "#bbb",    accent: "#c0213e", hover: "#e8e8ee", selected: "#d0d0e0" },
};
let theme = themes.dark;

btnTheme.addEventListener("click", () => {
  const isLight = document.body.classList.toggle("light");
  theme = isLight ? themes.light : themes.dark;
  btnTheme.innerHTML = isLight ? "&#9728;" : "&#9790;";
  draw();
});

// --- Layout constants ---
const TILE_H = 22;
const PAD_X = 1;
const GAP_X = 0;
const GAP_Y = 4;

// --- State ---
let tree = null;
let layoutNodes = []; // flat list of {id, x, y, w, h, node}
let cam = { x: 0, y: 0, zoom: 1 };
let selectedId = null;
let hoveredId = null;
let dragging = false;
let dragStart = { x: 0, y: 0 };
let camStart = { x: 0, y: 0 };

// --- Canvas resize ---
function resize() {
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;
  draw();
}
window.addEventListener("resize", resize);

// --- API ---
async function fetchTree() {
  const res = await fetch("/api/tree");
  tree = await res.json();
  layout();
  draw();
}

async function apiPost(endpoint, body) {
  btnTop.disabled = true;
  btnSample.disabled = true;
  btnSampleUntilBranch.disabled = true;
  try {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error(`Server error: ${res.status}`);
    const data = await res.json();
    tree = data.tree;
    selectedId = data.new_node_id;
    layout();
    scrollToSelected();
    draw();
  } catch (e) {
    console.error("apiPost failed:", e);
  } finally {
    updateButtons();
    updatePreview();
  }
}

// --- Layout: assign (x, y) to each node ---
// Tree is rendered left-to-right. Branches split vertically.
function layout() {
  layoutNodes = [];
  if (!tree) return;
  layoutSubtree(tree, 0, 0, 0);
}

function layoutSubtree(node, x, y, depth) {
  ctx.font = "13px Consolas, Monaco, monospace";
  const textW = ctx.measureText(displayToken(node.token_str)).width;
  const w = textW + PAD_X * 2;
  const h = TILE_H;

  layoutNodes.push({ id: node.id, x, y, w, h, node });

  if (node.children.length === 0) {
    return { minY: y, maxY: y + h };
  }

  if (node.children.length === 1) {
    return layoutSubtree(node.children[0], x + w + GAP_X, y, depth + 1);
  }

  // Multiple children: stack vertically
  let curY = y;
  let globalMin = Infinity, globalMax = -Infinity;
  for (let i = 0; i < node.children.length; i++) {
    const bounds = layoutSubtree(node.children[i], x + w + GAP_X, curY, depth + 1);
    globalMin = Math.min(globalMin, bounds.minY);
    globalMax = Math.max(globalMax, bounds.maxY);
    curY = bounds.maxY + GAP_Y;
  }
  return { minY: globalMin, maxY: globalMax };
}

function displayToken(s) {
  return s.replace(/\n/g, "\\n").replace(/\t/g, "\\t");
}

// --- Drawing ---
function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.save();
  ctx.translate(canvas.width / 2, canvas.height / 2);
  ctx.scale(cam.zoom, cam.zoom);
  ctx.translate(-cam.x, -cam.y);

  // Draw nodes
  ctx.font = "13px Consolas, Monaco, monospace";
  ctx.textBaseline = "middle";
  for (const ln of layoutNodes) {
    const isHovered = ln.id === hoveredId;
    const eColor = entropyColor(ln.node.top5);
    ctx.fillStyle = isHovered ? brighten(eColor, 0.15) : eColor;
    ctx.fillRect(ln.x, ln.y, ln.w, ln.h);
    ctx.fillStyle = "#fff";
    ctx.textAlign = "center";
    ctx.fillText(displayToken(ln.node.token_str), ln.x + ln.w / 2, ln.y + ln.h / 2);
  }

  // Selection border drawn last so it's on top of all tiles
  const sel = layoutNodes.find(ln => ln.id === selectedId);
  if (sel) {
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2;
    ctx.strokeRect(sel.x, sel.y, sel.w, sel.h);
  }

  ctx.restore();
}

// --- Entropy color coding ---
// Entropy of top-5 probs (renormalized). Maps [0, log(5)] to hue [220 (blue), 0 (red)].
// Uses muted saturation/lightness so tokens work as filled backgrounds with white text.
function entropyColor(top5) {
  if (!top5 || top5.length === 0) return theme.border;
  const sum = top5.reduce((s, p) => s + p.prob, 0);
  if (sum === 0) return theme.border;
  let H = 0;
  for (const p of top5) {
    const q = p.prob / sum;
    if (q > 0) H -= q * Math.log(q);
  }
  const maxH = Math.log(top5.length);
  const t = Math.min(H / maxH, 1);    // 0 = certain, 1 = uniform
  const hue = 220 * (1 - t);          // 220 (blue) → 0 (red)
  return `hsl(${hue}, 55%, 38%)`;
}

function brighten(hslStr, amount) {
  const m = hslStr.match(/hsl\(([^,]+),\s*([^,]+)%,\s*([^)]+)%\)/);
  if (!m) return hslStr;
  const l = Math.min(100, parseFloat(m[3]) + amount * 100);
  return `hsl(${m[1]}, ${m[2]}%, ${l}%)`;
}

// --- Hit testing ---
function screenToWorld(sx, sy) {
  return {
    x: (sx - canvas.width / 2) / cam.zoom + cam.x,
    y: (sy - canvas.height / 2) / cam.zoom + cam.y,
  };
}

function hitTest(sx, sy) {
  const { x, y } = screenToWorld(sx, sy);
  for (let i = layoutNodes.length - 1; i >= 0; i--) {
    const ln = layoutNodes[i];
    if (x >= ln.x && x <= ln.x + ln.w && y >= ln.y && y <= ln.y + ln.h) {
      return ln;
    }
  }
  return null;
}

// --- Tooltip ---
function showTooltip(ln, sx, sy) {
  const node = ln.node;
  if (!node.top5 || node.top5.length === 0) {
    tooltip.style.display = "none";
    return;
  }
  let html = '<div style="margin-bottom:6px;color:#888;">Next token predictions:</div>';
  for (const p of node.top5.slice(0, numTopTokens)) {
    const prob = (p.prob * 100).toFixed(1);
    const logit = p.logit.toFixed(2);
    html += `<div class="pred-row clickable" data-node-id="${node.id}" data-token-id="${p.token_id}">`;
    html += `<span class="pred-tok">${escHtml(displayToken(p.token_str))}</span>`;
    html += `<span><span class="pred-prob">${prob}%</span> <span class="pred-logit">(${logit})</span></span>`;
    html += `</div>`;
  }
  tooltip.innerHTML = html;
  tooltip.style.display = "block";
  tooltip.style.pointerEvents = "auto";

  // Position tooltip
  let tx = sx + 16, ty = sy + 16;
  const rect = tooltip.getBoundingClientRect();
  if (tx + rect.width > window.innerWidth - 10) tx = sx - rect.width - 10;
  if (ty + rect.height > window.innerHeight - 10) ty = sy - rect.height - 10;
  tooltip.style.left = tx + "px";
  tooltip.style.top = ty + "px";

  // Click handlers for predictions
  tooltip.querySelectorAll(".pred-row.clickable").forEach(row => {
    row.onclick = (e) => {
      e.stopPropagation();
      const nid = parseInt(row.dataset.nodeId);
      const tid = parseInt(row.dataset.tokenId);
      tooltip.style.display = "none";
      apiPost("/api/append_token", { node_id: nid, token_id: tid });
    };
  });
}

function escHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

// --- Input handling ---
canvas.addEventListener("mousedown", (e) => {
  dragging = true;
  dragStart = { x: e.clientX, y: e.clientY };
  camStart = { x: cam.x, y: cam.y };
});

canvas.addEventListener("mousemove", (e) => {
  if (dragging) {
    cam.x = camStart.x - (e.clientX - dragStart.x) / cam.zoom;
    cam.y = camStart.y - (e.clientY - dragStart.y) / cam.zoom;
    tooltip.style.display = "none";
    draw();
    return;
  }

  const ln = hitTest(e.clientX, e.clientY);
  const newHovered = ln ? ln.id : null;
  if (newHovered !== hoveredId) {
    hoveredId = newHovered;
    draw();
  }
  if (ln) {
    showTooltip(ln, e.clientX, e.clientY);
    canvas.style.cursor = "pointer";
  } else {
    tooltip.style.display = "none";
    canvas.style.cursor = "grab";
  }
});

canvas.addEventListener("mouseup", (e) => {
  const wasDrag = Math.abs(e.clientX - dragStart.x) > 3 || Math.abs(e.clientY - dragStart.y) > 3;
  dragging = false;

  if (!wasDrag) {
    const ln = hitTest(e.clientX, e.clientY);
    if (ln) {
      selectedId = ln.id;
      updateButtons();
      updatePreview();
      draw();
    }
  }
});

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const factor = e.deltaY > 0 ? 0.9 : 1.1;
  // Zoom toward mouse position
  const wp = screenToWorld(e.clientX, e.clientY);
  cam.zoom *= factor;
  cam.zoom = Math.max(0.1, Math.min(5, cam.zoom));
  // Adjust cam so world point under mouse stays fixed
  cam.x = wp.x - (e.clientX - canvas.width / 2) / cam.zoom;
  cam.y = wp.y - (e.clientY - canvas.height / 2) / cam.zoom;
  draw();
}, { passive: false });

// --- Preview ---
function getBranchPath(nodeId) {
  const nodeMap = {};
  const parentMap = {};
  function index(n, parentId) {
    nodeMap[n.id] = n;
    parentMap[n.id] = parentId;
    for (const c of n.children) index(c, n.id);
  }
  index(tree, null);
  const parts = [];
  let nid = nodeId;
  while (nid != null) { parts.push(nodeMap[nid].token_str); nid = parentMap[nid]; }
  parts.reverse();
  return { text: parts.join(""), depth: parts.length - 1 };
}

function getBranchString(nodeId) {
  return getBranchPath(nodeId).text;
}

function updatePreview() {
  if (selectedId === null || !tree) {
    preview.classList.remove("active");
    return;
  }
  preview.classList.add("active");
  const path = getBranchPath(selectedId);
  previewText.textContent = path.text;

  // Build top-tokens table for the selected node
  const node = findNode(tree, selectedId);
  if (!node || !node.top5 || node.top5.length === 0) {
    previewTokens.innerHTML = '<div class="pt-header">No predictions</div>';
    return;
  }
  let html = `<div class="pt-header">Current token [${path.depth}]: "${escHtml(displayToken(node.token_str))}"</div><table>`;
  for (const p of node.top5.slice(0, numTopTokens)) {
    const prob = (p.prob * 100).toFixed(1);
    const logit = p.logit.toFixed(2);
    html += `<tr data-node-id="${node.id}" data-token-id="${p.token_id}">`;
    html += `<td class="pt-tok">${escHtml(displayToken(p.token_str))}</td>`;
    html += `<td class="pt-prob">${prob}%</td>`;
    html += `<td class="pt-logit">${logit}</td>`;
    html += `</tr>`;
  }
  html += '</table>';
  previewTokens.innerHTML = html;
  previewTokens.querySelectorAll("tr").forEach(row => {
    row.onclick = () => {
      const nid = parseInt(row.dataset.nodeId);
      const tid = parseInt(row.dataset.tokenId);
      apiPost("/api/append_token", { node_id: nid, token_id: tid });
    };
  });
}

function findNode(node, id) {
  if (node.id === id) return node;
  for (const c of node.children) {
    const found = findNode(c, id);
    if (found) return found;
  }
  return null;
}

// --- Buttons ---
function updateButtons() {
  const enabled = selectedId !== null && tree !== null;
  btnTop.disabled = !enabled;
  btnSample.disabled = !enabled;
  btnSampleUntilBranch.disabled = !enabled;
}

btnTop.addEventListener("click", () => {
  if (selectedId === null) return;
  apiPost("/api/append_top", { node_id: selectedId });
});

btnSample.addEventListener("click", () => {
  if (selectedId === null) return;
  apiPost("/api/sample", { node_id: selectedId });
});

btnSampleUntilBranch.addEventListener("click", () => {
  if (selectedId === null) return;
  const probCutoff = parseFloat(inputProbCutoff.value) || 0.9;
  const maxLength = parseInt(inputMaxLength.value) || 50;
  apiPost("/api/sample_until_branch", { node_id: selectedId, prob_cutoff: probCutoff, max_length: maxLength });
});

// --- Sort tree: earliest divergence closest to trunk ---
function subtreeDepth(node) {
  if (!node.children || node.children.length === 0) return 0;
  return 1 + Math.max(...node.children.map(subtreeDepth));
}

function sortTree(node) {
  if (!node.children || node.children.length <= 1) {
    if (node.children && node.children.length === 1) sortTree(node.children[0]);
    return;
  }
  for (const child of node.children) sortTree(child);
  // Trunk = deepest subtree, stays first. Rest sorted ascending (shallowest nearest trunk).
  node.children.sort((a, b) => subtreeDepth(b) - subtreeDepth(a));
  const trunk = node.children[0];
  const rest = node.children.slice(1).sort((a, b) => subtreeDepth(a) - subtreeDepth(b));
  node.children = [trunk, ...rest];
}

btnSort.addEventListener("click", () => {
  if (!tree) return;
  sortTree(tree);
  layout();
  draw();
});

// --- Init ---
resize();
fetchTree().then(() => {
  // Select the last node in the initial sequence and center on it
  if (layoutNodes.length > 0) {
    const last = layoutNodes[layoutNodes.length - 1];
    selectedId = last.id;
    cam.x = last.x + last.w / 2;
    cam.y = last.y + last.h / 2;
    updateButtons();
    updatePreview();
    draw();
  }
});
