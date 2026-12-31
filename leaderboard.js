(async () => {
  const FAMILIES = {
    magic: ["#2a78d6", "Metadifferentiation"],
    influence: ["#eb6834", "Influence function"],
    projected: ["#1baf7a", "Projected influence function"],
    rawgrad: ["#eda100", "Gradient"],
    nongrad: ["#4a3aa7", "Gradient-free baseline"],
  };
  const LDS = {key: "lds", label: "LDS", shape: "circle"};
  const QLD = [
    {key: "qld", label: "Per-sequence QLD", shape: "circle"},
    {key: "token", label: "Per-token QLD", shape: "circle", open: true},
    {key: "span_natural", label: "Per-span QLD (natural spans)", shape: "diamond"},
    {key: "span_64", label: "Per-span QLD (64-token spans)", shape: "diamond", open: true},
  ];
  const METRICS = [LDS, ...QLD];
  const LANE = 21;

  const {methods} = await (await fetch("data.json")).json();
  const $ = id => document.getElementById(id);
  const families = new Set(Object.keys(FAMILIES));
  const series = new Set(QLD.map(s => s.key));
  let sort = {key: "lds", ascending: false};

  const make = (tag, attrs = {}, parent, text) => {
    const svg = ["svg", "g", "line", "path", "rect", "text"].includes(tag);
    const e = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    parent?.append(e);
    return e;
  };
  const interval = ([x, lo, hi]) => `${x.toFixed(3)} [${lo.toFixed(3)}, ${hi.toFixed(3)}]`;

  function marker(parent, x, y, s, color) {
    const d = s.shape === "circle"
      ? `M${x - 4.5},${y}a4.5,4.5 0 1 0 9,0a4.5,4.5 0 1 0 -9,0Z`
      : `M${x},${y - 5.5}l5.5,5.5l-5.5,5.5l-5.5,-5.5Z`;
    make("path", {d, fill: s.open ? "var(--surface)" : color, stroke: color, "stroke-width": 1.6}, parent);
  }

  function toggles(parent, items, on) {
    for (const {key, label, icon} of items) {
      const button = make("button", {type: "button", "aria-pressed": "true"}, parent);
      icon(make("svg", {width: 12, height: 12, "aria-hidden": "true"}, button));
      button.append(label);
      button.addEventListener("click", () => {
        on.has(key) ? on.delete(key) : on.add(key);
        button.setAttribute("aria-pressed", on.has(key));
        draw();
      });
    }
  }

  function showTip(m, x, y) {
    const tip = $("tip");
    tip.replaceChildren();
    make("strong", {}, tip, m.name);
    const table = make("table", {}, tip);
    for (const s of METRICS.filter(s => m[s.key])) {
      const tr = make("tr", {}, table);
      make("td", {}, tr, s.label);
      make("td", {}, tr, interval(m[s.key]));
    }
    tip.hidden = false;
    tip.style.left = `${Math.max(8, Math.min(x + 14, innerWidth - tip.offsetWidth - 8))}px`;
    tip.style.top = `${y + 14 + tip.offsetHeight > innerHeight ? y - tip.offsetHeight - 10 : y + 14}px`;
  }
  const hideTip = () => { $("tip").hidden = true; };

  function chart(node, shown, title, {domain, ticks, log}) {
    node.replaceChildren();
    const rows = methods
      .filter(m => families.has(m.family))
      .map(m => ({m, lanes: shown.filter(s => m[s.key])}))
      .filter(r => r.lanes.length)
      .sort((a, b) => shown.indexOf(a.lanes[0]) - shown.indexOf(b.lanes[0])
        || b.m[b.lanes[0].key][0] - a.m[a.lanes[0].key][0]);
    const width = node.clientWidth, narrow = width < 760;
    const left = narrow ? 8 : 470, right = 52, top = 4;
    const heights = rows.map(r => Math.max(r.lanes.length, 1) * LANE + (narrow ? 22 : 5));
    const bottom = top + heights.reduce((a, h) => a + h, 0);
    const scale = log ? Math.log : v => v;
    const [lo, hi] = domain.map(scale);
    const px = v => left + (scale(v) - lo) / (hi - lo) * (width - left - right);
    const svg = make("svg", {width, height: bottom + 48, role: "group", "aria-label": title}, node);
    for (const t of ticks) {
      make("line", {x1: px(t), x2: px(t), y1: top, y2: bottom, class: "grid"}, svg);
      make("text", {x: px(t), y: bottom + 18, "text-anchor": "middle", class: "tick"}, svg, t);
    }
    make("text", {x: (left + width - right) / 2, y: bottom + 40, "text-anchor": "middle", class: "axis"}, svg, title);
    let y = top;
    rows.forEach(({m, lanes}, i) => {
      const color = FAMILIES[m.family][0], h = heights[i];
      const label = `${m.name}: ${lanes.map(s => `${s.label} ${interval(m[s.key])}`).join(", ")}`;
      const row = make("g", {class: "row", tabindex: 0, role: "img", "aria-label": label}, svg);
      make("rect", {x: 0, y, width, height: h, class: "hit"}, row);
      make("text", narrow ? {x: left, y: y + 15, class: "name"}
        : {x: left - 14, y: y + h / 2 + 4.5, "text-anchor": "end", class: "name"}, row, m.label);
      lanes.forEach((s, k) => {
        const cy = y + (narrow ? 20 : 2.5) + (k + 0.5) * LANE;
        const [v, a, b] = m[s.key];
        make("path", {d: `M${px(a)},${cy}H${px(b)}M${px(a)},${cy - 3.5}v7M${px(b)},${cy - 3.5}v7`,
          stroke: color, "stroke-width": 1.6}, row);
        marker(row, px(v), cy, s, color);
        make("text", {x: Math.max(px(b), px(v) + 5) + 6, y: cy + 4, class: "value"}, row, v.toFixed(3));
      });
      row.addEventListener("pointermove", e => showTip(m, e.clientX, e.clientY));
      row.addEventListener("pointerleave", hideTip);
      row.addEventListener("focus", () => {
        if (!row.matches(":focus-visible")) return;
        const box = row.getBoundingClientRect();
        showTip(m, box.left + left, box.bottom - 14);
      });
      row.addEventListener("blur", hideTip);
      y += h;
    });
  }

  function table() {
    const node = document.querySelector("#table div");
    node.replaceChildren();
    const t = make("table", {}, node);
    const header = make("tr", {}, make("thead", {}, t));
    for (const [key, label] of [["name", "Method"], ...METRICS.map(s => [s.key, s.label])]) {
      const direction = sort.ascending ? "ascending" : "descending";
      const th = make("th", {"aria-sort": sort.key === key ? direction : "none"}, header);
      const arrow = sort.key === key ? (sort.ascending ? " ↑" : " ↓") : "";
      make("button", {type: "button"}, th, label + arrow).addEventListener("click", () => {
        sort = {key, ascending: sort.key === key ? !sort.ascending : key === "name"};
        table();
      });
    }
    const body = make("tbody", {}, t);
    const sign = sort.ascending ? 1 : -1;
    const rows = methods.filter(m => families.has(m.family)).sort((a, b) =>
      sort.key === "name" ? sign * a.name.localeCompare(b.name)
        : !a[sort.key] || !b[sort.key] ? !a[sort.key] - !b[sort.key]
        : sign * (a[sort.key][0] - b[sort.key][0]));
    for (const m of rows) {
      const tr = make("tr", {}, body);
      make("td", {}, tr, m.name);
      for (const s of METRICS) make("td", {}, tr, m[s.key] ? interval(m[s.key]) : "");
    }
  }

  const duration = s => s >= 60 ? `${(s / 60).toFixed(s < 600 ? 1 : 0)} min` : s >= 10 ? `${s.toFixed(0)} s` : `${Number(s.toPrecision(2))} s`;

  async function times() {
    const {hardware, rows} = await (await fetch("timings.json")).json();
    const t = make("table", {}, $("times"));
    make("caption", {}, t, `Run time (${hardware})`);
    const header = make("tr", {}, make("thead", {}, t));
    for (const label of ["Method", "LDS", "One-off", "Per query"]) make("th", {}, header, label);
    const body = make("tbody", {}, t);
    for (const r of rows) {
      const tr = make("tr", {}, body);
      const m = methods.find(m => m.name === r.name);
      make("td", {}, tr, r.label ?? m.label);
      make("td", {}, tr, m.lds[0].toFixed(3));
      for (const key of ["one_off", "per_query"]) make("td", {}, tr, r[key] === undefined ? "" : duration(r[key]));
    }
  }

  function draw() {
    hideTip();
    chart($("lds"), [LDS], "LDS (95% CI)", {domain: [0, 1], ticks: [0, 0.2, 0.4, 0.6, 0.8, 1]});
    const shown = QLD.filter(s => series.has(s.key));
    // Fixed by the visible series, so family filters don't move the dots
    const values = methods.flatMap(m => shown.flatMap(s => m[s.key]?.slice(1) ?? []));
    const domain = values.length ? [Math.min(...values) / 1.1, Math.max(...values) * 1.1] : [0.01, 1];
    const ticks = [0.01, 0.03, 0.1, 0.3, 1].filter(t => t >= domain[0] && t <= domain[1]);
    chart($("qld"), shown, "Proponent QLD (95% CI, log scale)", {domain, ticks, log: true});
    table();
  }

  toggles($("families"), Object.entries(FAMILIES).map(([key, [color, label]]) => ({
    key, label, icon: svg => make("rect", {width: 12, height: 12, rx: 2, fill: color}, svg),
  })), families);
  toggles($("qld-series"), QLD.map(s => ({
    key: s.key, label: s.label, icon: svg => marker(svg, 6, 6, s, "#6f6d67"),
  })), series);
  draw();
  times();
  let width = $("lds").clientWidth;
  new ResizeObserver(() => {
    if ($("lds").clientWidth !== width) {
      width = $("lds").clientWidth;
      draw();
    }
  }).observe($("lds"));
})();
