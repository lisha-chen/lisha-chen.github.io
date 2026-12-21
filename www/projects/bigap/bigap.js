// Adapted from Liuyuan Jiang's liuyuan-research-site, dist/assets/bigap/.
// Each demo includes its model so the page works over file:// as well as HTTP.

// Keep TeX labels above the canvas so they can use the same fonts as the article.
function plotFormula(ctx, tex, x, y, color = '#183451', align = 'center') {
  const canvas = ctx.canvas;
  const panel = canvas.parentElement;
  let label = [...panel.querySelectorAll('.plot-formula')].find(el => el.dataset.tex === tex);
  if (!label) {
    label = document.createElement('span');
    label.className = 'plot-formula';
    label.dataset.tex = tex;
    label.setAttribute('aria-hidden', 'true');
    katex.render(tex, label);
    panel.append(label);
  }
  label.style.left = (canvas.offsetLeft + x) + 'px';
  label.style.top = (canvas.offsetTop + y) + 'px';
  label.style.color = color;
  label.style.transform = align === 'left' ? 'translateY(-80%)' : 'translate(-50%, -80%)';
}

// boundary
(() => {
'use strict';
// A small netlist with one five-pin net and seven two-pin nets.
const cells = [
  [-0.76, 0.57], [-0.78, -0.41], [-0.42, 0.36], [-0.27, -0.37], [-0.12, 0.06],
  [0.13, 0.43], [0.24, -0.21], [0.46, 0.16], [0.73, 0.55], [0.73, -0.46],
];

const cutBudget = 4;
const largeNet = [2, 3, 4, 5, 6];
const smallNets = [[0, 2], [1, 3], [5, 8], [6, 7], [6, 9], [7, 8], [7, 9]];

const largeNetPairs = largeNet.flatMap((i, index) => largeNet.slice(index + 1).map(j => [i, j]));
const edges = [...largeNetPairs, ...smallNets].map(([i, j], index) => {
  const [dx, dy] = cells[i].map((coordinate, axis) => coordinate - cells[j][axis]);
  return {i, j, large: index < largeNetPairs.length, weight: Math.exp(-(dx * dx + dy * dy) / 0.12)};
});

const labelings = Array.from({length: 2 ** cells.length}, (_, mask) => {
  const labels = cells.map((_, i) => (mask >> i) & 1);
  let largeCuts = 0;
  let edgeCost = 0;
  for (const {i, j, large, weight} of edges) {
    if (labels[i] === labels[j]) continue;
    edgeCost += weight;
    if (large) largeCuts++;
  }
  return {labels, largeCuts, edgeCost};
});

function boundaryPartition(n1, n2, b, enforceBudget) {
  const scores = cells.map(([r1, r2]) => n1 * r1 + n2 * r2 - b);
  const preferred = scores.map(score => score > 1e-10 ? 1 : 0);
  let optimum;
  let lowest = Infinity;
  for (const candidate of labelings) {
    if (enforceBudget && candidate.largeCuts > cutBudget) continue;
    // q_i^1(x) − q_i^0(x) = −90 s_i(x). The sum of q_i^0(x) is common to all labelings.
    const energy = candidate.labels.reduce((cost, label, i) => cost - 90 * scores[i] * label, candidate.edgeCost);
    if (energy < lowest) {
      optimum = candidate;
      lowest = energy;
    }
  }
  const preferredCuts = largeNetPairs.filter(([i, j]) => preferred[i] !== preferred[j]).length;
  const changed = optimum.labels.map((label, i) => Math.abs(scores[i]) > 1e-10 && label !== preferred[i]);
  return {scores, preferred, preferredCuts, changed, ...optimum};
}

const figure = document.querySelector('[data-boundary-demo]');
const controls = ['n1', 'n2', 'b'].map(name => figure.querySelector('#bigap-boundary-' + name));
const budget = figure.querySelector('[data-boundary-budget]');
const plots = [...figure.querySelectorAll('canvas')];
const text = name => figure.querySelector('[data-boundary-' + name + ']');
const palette = {
  zero: '#2853a3',
  one: '#087468',
  disconnected: '#a9531f',
  outline: '#784b26',
};
const plotCorners = [[-1, -1], [1, -1], [1, 1], [-1, 1]];

function splitPlot(score) {
  const positive = [];
  const crossings = [];
  for (const [i, a] of plotCorners.entries()) {
    const b = plotCorners[(i + 1) % plotCorners.length];
    const sa = score(a);
    const sb = score(b);
    if (sa >= 0) positive.push(a);
    if ((sa >= 0) !== (sb >= 0)) {
      const fraction = sa / (sa - sb);
      const point = a.map((value, axis) => value + fraction * (b[axis] - value));
      positive.push(point);
      crossings.push(point);
    }
  }
  return {positive, crossings};
}

function drawPlot(canvas, score, labels, changed) {
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const scale = Math.min((width - 22) / 2, (height - 18) / 2);
  const point = ([r1, r2]) => [width / 2 + r1 * scale, height / 2 - r2 * scale];
  const path = positions => {
    ctx.beginPath();
    ctx.moveTo(...point(positions[0]));
    for (const position of positions.slice(1)) ctx.lineTo(...point(position));
  };

  const {positive, crossings} = splitPlot(score);
  ctx.fillStyle = '#f8fafc';
  ctx.fillRect(0, 0, width, height);
  path(plotCorners);
  ctx.closePath();
  ctx.fillStyle = '#eaf0fc';
  ctx.fill();
  if (positive.length > 2) {
    path(positive);
    ctx.closePath();
    ctx.fillStyle = '#e4f2ee';
    ctx.fill();
  }
  ctx.strokeStyle = '#bdcad8';
  ctx.lineWidth = 1;
  path(plotCorners);
  ctx.closePath();
  ctx.stroke();

  if (crossings.length === 2) {
    path(crossings);
    ctx.strokeStyle = '#303d4f';
    ctx.lineWidth = 1.8;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  for (const {i, j, large} of edges) {
    const cut = labels[i] !== labels[j];
    path([cells[i], cells[j]]);
    ctx.strokeStyle = cut && large ? palette.disconnected : large ? '#8e9bb0' : '#bdc7d5';
    ctx.lineWidth = cut && large ? 1.8 : 1;
    ctx.stroke();
  }

  for (const [i, position] of cells.entries()) {
    const [x, y] = point(position);
    if (changed?.[i]) {
      ctx.beginPath();
      ctx.arc(x, y, 9, 0, 2 * Math.PI);
      ctx.strokeStyle = palette.outline;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.fillStyle = labels[i] ? palette.one : palette.zero;
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    if (labels[i]) {
      ctx.moveTo(x, y - 6);
      ctx.lineTo(x + 6, y);
      ctx.lineTo(x, y + 6);
      ctx.lineTo(x - 6, y);
      ctx.closePath();
    } else {
      ctx.arc(x, y, 5.5, 0, 2 * Math.PI);
    }
    ctx.fill();
    ctx.stroke();
  }
}

function render() {
  const [n1, n2, b] = controls.map(input => input.valueAsNumber);
  for (const input of controls) {
    figure.querySelector('output[for="' + input.id + '"]').value = input.valueAsNumber.toFixed(2).replace('-', '−');
  }

  const partition = boundaryPartition(n1, n2, b, budget.checked);
  const score = ([r1, r2]) => n1 * r1 + n2 * r2 - b;
  drawPlot(plots[0], score, partition.preferred);
  drawPlot(plots[1], score, partition.labels, partition.changed);

  const die1 = labels => labels.reduce((sum, label) => sum + label, 0);
  text('preferred-count').textContent = die1(partition.preferred) + ' of 10 cells favor die 1';
  text('solved-count').textContent = die1(partition.labels) + ' of 10 cells assigned to die 1';
  text('preferred-cuts').textContent = partition.preferredCuts + ' separated pairs in the five-pin net';
  text('solved-cuts').textContent = partition.largeCuts + ' separated pairs in the five-pin net';
  const count = partition.changed.filter(Boolean).length;
  const comparison = count === 0
    ? 'Every cell with a strict preference stays on its preferred die.'
    : count === 1
      ? 'One cell switches from its preferred die in the graph partition.'
      : count + ' cells switch from their preferred dies in the graph partition.';
  const boundaryNote = n1 === 0 && n2 === 0
    ? b === 0 ? ' All boundary scores are zero.' : ' All cells have the same boundary score.'
    : '';
  const status = comparison + boundaryNote + (budget.checked ? ' Cut budget: ' + partition.largeCuts + ' of ' + cutBudget + ' pairs used.' : ' Cut budget off.');
  if (text('status').textContent !== status) text('status').textContent = status;
}

for (const input of [...controls, budget]) input.addEventListener('input', render);
figure.querySelector('button').addEventListener('click', () => {
  for (const input of controls) input.value = input.defaultValue;
  budget.checked = budget.defaultChecked;
  render();
});
figure.hidden = false;
new ResizeObserver(render).observe(figure);
render();
})();

// sizing
(() => {
'use strict';
// Cell _509_ in the prepared OpenROAD gcd instance linked on the project page.
// The remaining cells stay at xref with their X1 or fixed library variant.
const cell = {
  "name": "_509_",
  "variants": [
    "NOR2_X1",
    "NOR2_X2"
  ],
  "reference": [
    23.085,
    10.5
  ],
  "min": 9.5,
  "max": 11.5,
  "epsilon": 0.02,
  "intrinsicDelay": [
    0.0190992384467009,
    0.019108843434746867
  ],
  "resistance": [
    0.004019850040578048,
    0.002009402584172492
  ],
  "baseCapacitance": 0.00704396,
  "timingWeight": 1.0,
  "area": [
    0.798,
    1.33
  ],
  "leakage": [
    21.199545,
    42.399074
  ],
  "normalizers": {
    "timing": 20.817270086768254,
    "area": 274.512,
    "leakage": 6250.093398000001
  },
  "costWeights": {
    "area": 0.01,
    "leakage": 0.01
  },
  "receivers": [
    {
      "name": "_511_",
      "position": [
        24.225,
        14.7
      ],
      "wireCapacitance": 0.05225615,
      "pinCapacitance": 1.664199
    },
    {
      "name": "_510_",
      "position": [
        23.56,
        14.7
      ],
      "wireCapacitance": 0.05225615,
      "pinCapacitance": 1.676853
    }
  ],
  "incoming": [
    {
      "resistance": 0.0027798433184596264,
      "weight": 1.0,
      "pinCapacitance": [
        1.714471,
        3.293307
      ]
    },
    {
      "resistance": 0.0013891713813190601,
      "weight": 1.0,
      "pinCapacitance": [
        1.651345,
        3.346923
      ]
    }
  ]
};

function sizeAt(position) {
  const wireLoad = cell.receivers.reduce((sum, receiver) => {
    // Equation (49): smooth Manhattan length between the centers.
    const length = Math.hypot(cell.reference[0] - receiver.position[0], cell.epsilon)
      + Math.hypot(position - receiver.position[1], cell.epsilon);
    return sum + receiver.wireCapacitance * length;
  }, 0);
  const outputLoad = wireLoad + cell.baseCapacitance
    + cell.receivers.reduce((sum, receiver) => sum + receiver.pinCapacitance, 0);
  const delays = cell.intrinsicDelay.map((delay, label) => delay + cell.resistance[label] * outputLoad);

  // Equation (50) also charges a larger input capacitance to the upstream drivers.
  const upstreamDelayChange = cell.incoming.reduce((sum, input) =>
    sum + input.weight * input.resistance * (input.pinCapacitance[1] - input.pinCapacitance[0]), 0);
  const timingChange = (cell.timingWeight * (delays[1] - delays[0]) + upstreamDelayChange)
    / cell.normalizers.timing;
  const resourceChange = cell.costWeights.area * (cell.area[1] - cell.area[0]) / cell.normalizers.area
    + cell.costWeights.leakage * (cell.leakage[1] - cell.leakage[0]) / cell.normalizers.leakage;
  const costChange = timingChange + resourceChange;
  const choice = Math.abs(costChange) < 1e-12 ? null : Number(costChange < 0);
  return {wireLoad, delays, timingChange, resourceChange, costChange, choice};
}

const demo = document.querySelector('[data-sizing-demo]');
const slider = demo.querySelector('input[type="range"]');
const positionLabel = demo.querySelector('output');
const [placement, chart] = demo.querySelectorAll('canvas');
const handle = demo.querySelector('[data-sizing-handle]');
const wireLabel = demo.querySelector('[data-size-wire]');
const gapLabel = demo.querySelector('[data-size-gap]');
const result = demo.querySelector('[data-size-result]');
const color = {x1: '#195998', x2: '#087468', axis: '#617286', line: '#aabbc9', ink: '#203548'};
const domain = [cell.min, cell.max];
const curve = Array.from({length: 101}, (_, i) => {
  const position = domain[0] + (domain[1] - domain[0]) * i / 100;
  return [position, sizeAt(position).costChange * 1e6];
});
const ticks = [-10, 0, 10, 20];
const switchPosition = findSizeSwitch();
const switchColor = '#69457f';
const switchLabel = switchPosition.toFixed(3) + ' µm';
renderProjectMath(demo.querySelector('[data-size-switch]'),
  '\\(x_{i2}\\approx ' + switchPosition.toFixed(3) + '\\,\\mu\\mathrm{m}\\)');

let rail;
let drag;

function findSizeSwitch() {
  // Both receivers are above the track, so raising the gate shortens the wire
  // and increases the cost of X2 relative to X1 throughout this interval.
  let lower = cell.min;
  let upper = cell.max;
  while (upper - lower > 1e-9) {
    const center = (lower + upper) / 2;
    if (sizeAt(center).costChange < 0) lower = center;
    else upper = center;
  }
  return (lower + upper) / 2;
}

function prepareCanvas(canvas) {
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.font = '13px system-ui, sans-serif';
  return {ctx, width, height};
}

function line(ctx, points, stroke, width = 1) {
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const point of points.slice(1)) ctx.lineTo(...point);
  ctx.strokeStyle = stroke;
  ctx.lineWidth = width;
  ctx.stroke();
}

function dot(ctx, x, y, radius, fill) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fillStyle = fill;
  ctx.fill();
}

function label(ctx, text, x, y, alignment = 'center', fill = color.ink) {
  ctx.textAlign = alignment;
  ctx.fillStyle = fill;
  ctx.fillText(text, x, y);
}

function drawPlacement(position, selectedColor, sizeLabel) {
  const view = prepareCanvas(placement);
  if (!view) return;
  const {ctx, width, height} = view;
  const railBottom = height - 34;
  const railTop = 76;
  const scale = (railBottom - railTop) / (cell.max - cell.min);
  const mapY = y => railBottom - (y - cell.min) * scale;
  const mapX = x => width / 2 - 12 + (x - cell.reference[0]) * scale;
  const railX = mapX(cell.reference[0]);
  const gateY = mapY(position);
  const switchY = mapY(switchPosition);
  rail = {bottom: railBottom, scale, gateY};
  handle.style.left = railX + 'px';
  handle.style.top = gateY + 'px';
  ctx.fillStyle = '#f3f7fb';
  ctx.fillRect(0, 0, width, height);
  ctx.setLineDash([4, 4]);
  line(ctx, [[railX, mapY(cell.min)], [railX, switchY]], color.x2);
  line(ctx, [[railX, switchY], [railX, mapY(cell.max)]], color.x1);
  ctx.setLineDash([]);

  for (const receiver of cell.receivers) {
    const x = mapX(receiver.position[0]);
    // Leave room to drag by giving the legal travel more vertical space.
    const y = railTop + (cell.max - receiver.position[1]) * 12;
    line(ctx, [[railX, gateY], [x, y]], color.line, 2);
    dot(ctx, x, y, 4, color.ink);
  }
  label(ctx, 'Two fixed receivers', width / 2 + 7, 20);
  ctx.setLineDash([4, 3]);
  line(ctx, [[railX - 33, switchY], [railX + 32, switchY]], switchColor);
  ctx.setLineDash([]);
  dot(ctx, railX, switchY, 6.5, switchColor);
  dot(ctx, railX, switchY, 4.5, '#fff');
  label(ctx, 'Equal cost', railX + 36, switchY - 3, 'left', switchColor);
  label(ctx, switchLabel, railX + 36, switchY + 12, 'left', switchColor);

  const gateWidth = sizeLabel === 'X2' ? 47 : 36;
  ctx.fillStyle = selectedColor;
  ctx.fillRect(railX - gateWidth / 2, gateY - 11, gateWidth, 22);
  label(ctx, sizeLabel, railX, gateY + 4.5, 'center', '#fff');
  label(ctx, 'Movable NOR gate', width / 2, height - 8);
}

function drawChart(position, reading, selectedColor) {
  const view = prepareCanvas(chart);
  if (!view) return;
  const {ctx, width, height} = view;
  const left = 39;
  const right = width - 17;
  const top = 23;
  const bottom = height - 37;
  const mapX = x => left + (x - domain[0]) / (domain[1] - domain[0]) * (right - left);
  const mapY = v => bottom - (v - ticks[0]) / (ticks.at(-1) - ticks[0]) * (bottom - top);
  const zero = mapY(0);
  const switchX = mapX(switchPosition);
  ctx.fillStyle = '#e8f3f0';
  ctx.fillRect(left, top, switchX - left, bottom - top);
  ctx.fillStyle = '#eaf2fb';
  ctx.fillRect(switchX, top, right - switchX, bottom - top);
  for (const tick of ticks) {
    const y = mapY(tick);
    line(ctx, [[left, y], [right, y]], tick === 0 ? color.axis : '#cfdae6');
    label(ctx, String(tick).replace('-', '−'), left - 5, y + 4, 'right');
  }
  const plotPoints = curve.map(([position, value]) => [mapX(position), mapY(value)]);
  line(ctx, plotPoints, color.ink, 2);
  const pointX = mapX(position);
  line(ctx, [[pointX, top], [pointX, bottom]], color.axis);
  ctx.setLineDash([4, 3]);
  line(ctx, [[switchX, top], [switchX, bottom]], switchColor);
  ctx.setLineDash([]);
  dot(ctx, pointX, mapY(reading.costChange * 1e6), 5, selectedColor);
  dot(ctx, switchX, zero, 6.5, switchColor);
  dot(ctx, switchX, zero, 4.5, '#fff');
  label(ctx, 'Equal cost', switchX + 9, zero + 16, 'left', switchColor);
  label(ctx, switchLabel, switchX + 9, zero + 31, 'left', switchColor);
  label(ctx, 'X2', (left + switchX) / 2, top + 16, 'center', color.x2);
  label(ctx, 'X1', (switchX + right) / 2, top + 16, 'center', color.x1);
  for (const x of [domain[0], cell.reference[1], domain[1]]) {
    label(ctx, x.toFixed(1), mapX(x), bottom + 16);
  }
  plotFormula(ctx, '\\text{Cost difference }(\\times 10^{-6})', left, 15, color.axis, 'left');
  plotFormula(ctx, 'x_{i2}\\,(\\mu\\mathrm m)', (left + right) / 2, height - 4);
}

function render() {
  const position = slider.valueAsNumber;
  const reading = sizeAt(position);
  const {choice} = reading;
  const sizeLabel = choice === null ? 'Tie' : choice === 1 ? 'X2' : 'X1';
  const selectedColor = choice === null ? color.axis : choice === 1 ? color.x2 : color.x1;
  positionLabel.value = position.toFixed(2) + ' µm';
  wireLabel.textContent = reading.wireLoad.toFixed(3) + ' fF';
  const gap = reading.costChange * 1e6;
  renderProjectMath(gapLabel, '\\(' + gap.toFixed(2) + '\\times 10^{-6}\\)');
  const status = choice === 1
    ? 'Selected NOR2_X2 (\\(y_i=1\\)). The timing savings outweigh the extra area and leakage.'
    : choice === 0
      ? 'Selected NOR2_X1 (\\(y_i=0\\)). The timing savings from X2 are too small to offset its extra cost.'
      : 'Both sizes have the same lower-level cost.';
  renderProjectMath(result, status);
  result.style.setProperty('--sizing-choice', selectedColor);
  drawPlacement(position, selectedColor, sizeLabel);
  drawChart(position, reading, selectedColor);
}

handle.addEventListener('pointerdown', event => {
  if (event.button !== 0 || drag) return;
  const offset = event.clientY - placement.getBoundingClientRect().top - rail.gateY;
  drag = {pointerId: event.pointerId, offset};
  handle.setPointerCapture(event.pointerId);
  handle.setAttribute('data-dragging', '');
});

handle.addEventListener('pointermove', event => {
  if (event.pointerId !== drag?.pointerId) return;
  const y = event.clientY - placement.getBoundingClientRect().top - drag.offset;
  const position = cell.min + (rail.bottom - y) / rail.scale;
  slider.value = String(position);
  render();
});

handle.addEventListener('lostpointercapture', event => {
  if (event.pointerId !== drag?.pointerId) return;
  drag = undefined;
  handle.removeAttribute('data-dragging');
});

slider.addEventListener('input', render);
for (const button of demo.querySelectorAll('[data-size-position]')) {
  button.addEventListener('click', () => {
    slider.value = button.dataset.sizePosition === 'far' ? cell.min : cell.max;
    render();
  });
}
demo.hidden = false;
new ResizeObserver(render).observe(demo);
render();
})();

// smoothing
(() => {
'use strict';
// Section 5.1 inverse cut, x_2 = -0.2, and its local query disks.
// On this region L_2 > L_3, and corridor 1 minimizes f + gamma*g.
const x0 = [0.3, -0.5];
const x2 = -0.2;
const gamma = 0.35;
const slice = [-0.34, -0.06];
const eta = 0.05;
const designBox = [[-0.6, 0.6], [-0.6, -0.2]];

function penalty(x1) {
  return ((x1 - x0[0]) ** 2 + (x2 - x0[1]) ** 2) / 2
    + 2 * gamma * Math.max(0, x1 - x2);
}

// CDF of one coordinate of a uniform point in the two-dimensional unit disk.
function diskCDF(t) {
  if (t <= -1) return 0;
  if (t >= 1) return 1;
  return 0.5 + (Math.asin(t) + t * Math.sqrt(1 - t * t)) / Math.PI;
}

function smoothedPenalty(x1, rho) {
  if (rho === 0) return penalty(x1);

  const offset = x1 - x2;
  const radius = Math.SQRT2 * rho;
  const t = offset / radius;
  let averagedPositivePart = Math.max(0, offset);

  if (Math.abs(t) < 1) {
    averagedPositivePart = offset * diskCDF(t)
      + 2 * radius / (3 * Math.PI) * (1 - t * t) ** 1.5;
  }

  // E ||w||^2 = 1/2 for w uniform on the unit disk.
  return ((x1 - x0[0]) ** 2 + (x2 - x0[1]) ** 2) / 2
    + rho * rho / 4 + 2 * gamma * averagedPositivePart;
}

// The first and second components of the gradient of the disk average.
function smoothedGradient(x1, rho) {
  if (rho === 0 && x1 === x2) return null;
  const fraction = rho === 0 ? Number(x1 > x2)
    : diskCDF((x1 - x2) / (Math.SQRT2 * rho));
  return [x1 - x0[0] + 2 * gamma * fraction, x2 - x0[1] - 2 * gamma * fraction];
}

// Use the paper's box projection and the stated illustrative step size.
function projectedGradientNorm(x1, rho) {
  if (rho === 0) return null;
  const gradient = smoothedGradient(x1, rho);
  const x = [x1, x2];
  const mapping = x.map((coordinate, i) => {
    const [lower, upper] = designBox[i];
    const projected = Math.max(lower, Math.min(upper, coordinate - eta * gradient[i]));
    return (coordinate - projected) / eta;
  });
  return Math.hypot(...mapping);
}

function sliceMinimum(rho) {
  if (rho === 0) return x2;

  // The averaged penalty is strictly convex on the slice.
  let lower = slice[0];
  let upper = slice[1];
  while (upper - lower > 1e-10) {
    const center = (lower + upper) / 2;
    const [derivative] = smoothedGradient(center, rho);
    if (derivative < 0) lower = center;
    else upper = center;
  }
  return (lower + upper) / 2;
}

const demo = document.querySelector('[data-smoothing-demo]');
const radiusSlider = demo.querySelector('#bigap-smoothing-radius');
const positionSlider = demo.querySelector('#bigap-smoothing-x1');
const disk = demo.querySelector('[data-smoothing-disk]');
const chart = demo.querySelector('[data-smoothing-curve]');
const gradientChart = demo.querySelector('[data-smoothing-gradient]');
const colors = {
  raw: '#617286', smooth: '#087468', second: '#354ac6', switch: '#69457f',
  grid: '#d8e0eb', ink: '#203548'
};
const format = (v, digits = 3) => v.toFixed(digits).replace('-', '−');

function canvasView(canvas) {
  const {width, height} = canvas.getBoundingClientRect();
  if (width === 0 || height === 0) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.font = '12px system-ui, sans-serif';
  return {ctx, width, height};
}

function line(ctx, points, stroke, width = 1, dash = []) {
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const point of points.slice(1)) ctx.lineTo(...point);
  ctx.strokeStyle = stroke;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.stroke();
  ctx.setLineDash([]);
}

function dot(ctx, x, y, radius, fill, stroke) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

function label(ctx, text, x, y, align = 'center', fill = colors.ink) {
  ctx.textAlign = align;
  ctx.fillStyle = fill;
  ctx.fillText(text, x, y);
}

function drawDisk(position, rho) {
  const view = canvasView(disk);
  if (!view) return;
  const {ctx, width, height} = view;
  const xMin = -0.46, xMax = 0.05, yMin = -0.35, yMax = -0.05;
  const unit = Math.min((width - 47) / (xMax - xMin), (height - 50) / (yMax - yMin));
  const left = 36 + Math.max(0, (width - 47 - unit * (xMax - xMin)) / 2);
  const top = 20 + Math.max(0, (height - 50 - unit * (yMax - yMin)) / 2);
  const right = left + unit * (xMax - xMin);
  const bottom = top + unit * (yMax - yMin);
  const X = v => left + (v - xMin) * unit;
  const Y = v => bottom - (v - yMin) * unit;

  ctx.fillStyle = '#fbf2e2';
  ctx.fillRect(left, top, right - left, bottom - top);
  ctx.fillStyle = '#e6f3ef';
  ctx.beginPath();
  ctx.moveTo(left, top);
  ctx.lineTo(X(yMax), top);
  ctx.lineTo(X(yMin), bottom);
  ctx.lineTo(left, bottom);
  ctx.closePath();
  ctx.fill();

  for (const v of [-0.4, -0.2, 0]) {
    line(ctx, [[X(v), top], [X(v), bottom]], colors.grid);
    label(ctx, format(v, 1), X(v), bottom + 16);
  }
  for (const v of [-0.3, -0.2, -0.1]) {
    line(ctx, [[left, Y(v)], [right, Y(v)]], colors.grid);
    label(ctx, format(v, 1), left - 4, Y(v) + 4, 'right');
  }
  line(ctx, [[X(yMin), bottom], [X(yMax), top]], colors.switch, 1.5, [5, 3]);
  line(ctx, [[left, Y(x2)], [right, Y(x2)]], colors.raw, 1, [2, 4]);
  label(ctx, 'Corridor 1', X(-0.37), Y(-0.08), 'center', colors.smooth);
  label(ctx, 'Corridor 3', X(-0.04), Y(-0.32), 'center', '#925b16');
  plotFormula(ctx, 'x_1=x_2', X(-0.05) + 4, top - 6, colors.switch);

  if (rho > 0) {
    ctx.beginPath();
    ctx.arc(X(position), Y(x2), rho * unit, 0, 2 * Math.PI);
    ctx.fillStyle = 'rgba(53, 74, 198, .13)';
    ctx.fill();
    ctx.strokeStyle = '#354ac6';
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  dot(ctx, X(position), Y(x2), 4.5, '#354ac6', '#fff');
  plotFormula(ctx, 'x', X(position) + 8, Y(x2) - 7, '#354ac6', 'left');
  plotFormula(ctx, 'x_1', (left + right) / 2, height - 4);
  plotFormula(ctx, 'x_2', left, top - 6, colors.ink, 'left');
}

function sliceAxes(canvas, position, rho, low, high, yTicks, title, digits) {
  const view = canvasView(canvas);
  if (!view) return;
  const {ctx, width, height} = view;
  const left = 40, right = width - 14, top = 20, bottom = height - 36;
  const X = v => left + (v - slice[0]) / (slice[1] - slice[0]) * (right - left);
  const Y = v => bottom - (v - low) / (high - low) * (bottom - top);

  // The disk intersects both response regions over this range of centers.
  const halfWidth = Math.SQRT2 * rho;
  ctx.fillStyle = '#f3eef8';
  const bandLeft = Math.max(slice[0], x2 - halfWidth);
  const bandRight = Math.min(slice[1], x2 + halfWidth);
  ctx.fillRect(X(bandLeft), top, X(bandRight) - X(bandLeft), bottom - top);
  for (const value of yTicks) {
    const isZero = value === 0;
    line(ctx, [[left, Y(value)], [right, Y(value)]], isZero ? colors.raw : colors.grid, isZero ? 1.4 : 1);
    label(ctx, format(value, digits), left - 5, Y(value) + 4, 'right');
  }
  line(ctx, [[left, bottom], [right, bottom]], colors.raw);
  line(ctx, [[X(x2), top], [X(x2), bottom]], colors.switch, 1.2, [4, 3]);
  label(ctx, 'Cut switch', X(x2), top - 5, 'center', colors.switch);
  line(ctx, [[X(position), top], [X(position), bottom]], colors.grid);
  for (const v of [slice[0], x2, slice[1]]) {
    label(ctx, format(v, 2), X(v), bottom + 16);
  }
  plotFormula(ctx, 'x_1', (left + right) / 2, height - 4);
  label(ctx, title, left, top - 5, 'left');
  return {ctx, X, Y};
}

function drawCurve(position, rho, minimum) {
  const axes = sliceAxes(chart, position, rho, 0.15, 0.26,
    [0.16, 0.18, 0.20, 0.22, 0.24, 0.26], 'Penalty', 2);
  if (!axes) return;
  const {ctx, X, Y} = axes;
  const positions = Array.from({length: 141}, (_, i) => slice[0] + i / 140 * (slice[1] - slice[0]));
  line(ctx, positions.map(v => [X(v), Y(smoothedPenalty(v, rho))]), colors.smooth, 2.6);
  line(ctx, positions.map(v => [X(v), Y(penalty(v))]), colors.raw, 1.6, [5, 4]);
  dot(ctx, X(position), Y(penalty(position)), 3, colors.raw);
  dot(ctx, X(position), Y(smoothedPenalty(position, rho)), 4.5, colors.smooth, '#fff');
  dot(ctx, X(minimum), Y(smoothedPenalty(minimum, rho)), 5.5, '#fff', colors.smooth);
}

function drawGradient(position, rho, minimum) {
  const axes = sliceAxes(gradientChart, position, rho, -0.7, 0.4,
    [-0.6, -0.4, -0.2, 0, 0.2, 0.4], 'Slope', 1);
  if (!axes) return;
  const {ctx, X, Y} = axes;
  const positions = Array.from({length: 141}, (_, i) => slice[0] + i / 140 * (slice[1] - slice[0]));
  const current = smoothedGradient(position, rho);

  for (const [component, stroke] of [colors.smooth, colors.second].entries()) {
    if (rho > 0) {
      line(ctx, positions.map(v => [X(v), Y(smoothedGradient(v, rho)[component])]), stroke, 2.4);
    } else {
      // Open endpoints show the left and right derivatives at the kink.
      for (const [left, right, sign] of [[slice[0], x2, -1], [x2, slice[1], 1]]) {
        const points = Array.from({length: 71}, (_, i) => left + i / 70 * (right - left));
        const limit = smoothedGradient(x2 + sign * Number.EPSILON, 0)[component];
        const coordinates = points.map(v => {
          const value = Math.abs(v - x2) < 1e-12 ? limit : smoothedGradient(v, 0)[component];
          return [X(v), Y(value)];
        });
        line(ctx, coordinates, stroke, 2.4);
        dot(ctx, X(x2), Y(limit), 4.5, '#fff', stroke);
      }
    }
    if (current !== null) dot(ctx, X(position), Y(current[component]), 4.5, stroke, '#fff');
  }
  if (rho > 0) dot(ctx, X(minimum), Y(0), 5.5, '#fff', colors.smooth);
}

function updateGradientReadings(position, rho) {
  const current = smoothedGradient(position, rho);
  const norm = projectedGradientNorm(position, rho);
  const [first, second] = current ?? [null, null];
  demo.querySelector('[data-smoothing-gradient-first]').textContent = first === null ? 'Undefined' : format(first, 4);
  demo.querySelector('[data-smoothing-gradient-second]').textContent = second === null ? 'Undefined' : format(second, 4);
  demo.querySelector('[data-smoothing-mapping]').textContent = norm === null ? '—' : format(norm, 4);
  const status = demo.querySelector('[data-smoothing-gradient-status]');
  let description = 'Choose a positive smoothing radius to evaluate the projected-gradient norm used in the theorem.';
  if (rho === 0 && current === null) {
    description = 'At the cut switch with zero smoothing, the slopes approaching the switch from the left and right are different. The gradient is undefined there.';
  } else if (rho > 0) {
    const direction = second < 0
      ? 'A descent step would increase \\(x_2\\), so projection fixes it at \\(-0.2\\).'
      : 'A descent step can decrease \\(x_2\\) within the design box.';
    description = direction + ' A small projected-gradient norm means the feasible step barely moves the design.';
  }
  renderProjectMath(status, description);
}

function render() {
  const rho = radiusSlider.valueAsNumber;
  const position = positionSlider.valueAsNumber;
  const minimum = sliceMinimum(rho);
  demo.querySelector('output[for="bigap-smoothing-radius"]').value = format(rho);
  demo.querySelector('output[for="bigap-smoothing-x1"]').value = format(position);
  demo.querySelector('[data-smoothing-raw]').textContent = format(penalty(position), 5);
  demo.querySelector('[data-smoothing-value]').textContent = format(smoothedPenalty(position, rho), 5);
  demo.querySelector('[data-smoothing-minimum]').textContent = format(minimum, 4);
  const status = demo.querySelector('[data-smoothing-status]');
  let description = 'At \\(\\varrho=0\\), the two curves coincide and the penalty has a kink at the cut switch.';
  if (rho > 0) {
    const intersects = Math.abs(position - x2) < Math.SQRT2 * rho;
    const region = intersects ? 'The disk spans both cut regions.' : 'The disk lies on one side of the cut switch.';
    description = region + ' The shaded interval on the penalty plot shows the positions whose disks cross the switch.';
  }
  renderProjectMath(status, description);
  drawDisk(position, rho);
  drawCurve(position, rho, minimum);
  drawGradient(position, rho, minimum);
  updateGradientReadings(position, rho);
}

demo.hidden = false;
for (const slider of [radiusSlider, positionSlider]) slider.addEventListener('input', render);
new ResizeObserver(render).observe(demo);
render();
})();

// cut
(() => {
'use strict';
const demo = document.querySelector('[data-bigap-demo]');
const x1 = demo.querySelector('#bigap-x1');
const x2 = demo.querySelector('#bigap-x2');
const lengths = [...demo.querySelectorAll('[data-length]')];
const result = demo.querySelector('[data-cut-result]');
const optimum = demo.querySelector('[data-bigap-optimum]');

function showCut() {
  // Use hundredths so exact ties are stable at all slider positions.
  const first = Math.round(100 * x1.valueAsNumber);
  const second = Math.round(100 * x2.valueAsNumber);
  const costs = [400 + 2 * first, 400 - 2 * first, 400 + 2 * second];
  const lowest = Math.min(...costs);
  const winners = [];
  for (const [i, cost] of costs.entries()) {
    const isMinimum = cost === lowest;
    lengths[i].textContent = (cost / 100).toFixed(2);
    lengths[i].parentElement.classList.toggle('minimum', isMinimum);
    if (isMinimum) winners.push(i + 1);
  }
  for (const input of [x1, x2]) {
    demo.querySelector('output[for="' + input.id + '"]').value = input.valueAsNumber.toFixed(2).replace('-', '−');
  }
  if (winners.length === 1) {
    result.textContent = 'Corridor ' + winners[0] + ' is the unique minimum cut.';
  } else {
    const target = winners.includes(1) ? ' The upper level selects the target, corridor 1.' : '';
    result.textContent = 'Corridors ' + winners.join(' and ') + ' tie for the minimum cut.' + target;
  }
}

for (const input of [x1, x2]) input.addEventListener('input', showCut);
optimum.addEventListener('click', () => {
  x1.value = '-0.2';
  x2.value = '-0.2';
  showCut();
});
showCut();
demo.querySelector('.bigap-controls').hidden = false;
optimum.hidden = false;
})();
