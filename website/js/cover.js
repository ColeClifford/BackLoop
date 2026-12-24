// Portfolio illustration with a single reader-controlled parameter.
(() => {
  const range = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join("");
  const svg = (body, box = "0 0 400 300") =>
    `<svg viewBox="${box}" fill="none" aria-hidden="true" stroke="currentColor" stroke-linejoin="round" stroke-linecap="round">${body}</svg>`;
  const path = (d, attrs = "") => `<path d="${d}" ${attrs}/>`;
  const dot = (x, y, r, c = "currentColor", attrs = "") =>
    `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="none" ${attrs}/>`;
  const highlight = "var(--accent)",
    paper = "var(--bg)",
    ink = "var(--ink)";

  const slider = document.querySelector(".scrub input");
  const value = document.querySelector(".scrub output");
  const drawing = document.querySelector(".drawing");

  function render() {
    const phase = slider.valueAsNumber;
    let out = "";
    const p = (x, y, h = 0) => [200 + (x - y) * 17, 40 + (x + y) * 9 - h].join(",");
    const line = (a, b) => path("M" + p(...a) + " L" + p(...b));
    const poly = (pts, fill, opacity = 1) =>
      path("M" + pts.map((a) => p(...a)).join("L") + "Z", `fill="${fill}" opacity="${opacity}"`);
    out += `<g opacity=".32">${range(15, (i) => range(15, (j) => dot(...p(i - 1, j - 1).split(","), 0.85)))}</g>`;
    out += `<g opacity=".2" stroke-width=".65">${range(11, (i) => line([1, i + 1], [11, i + 1]) + line([i + 1, 1], [i + 1, 11]))}</g>`;
    function wall(x, y, w, d, h) {
      let A = [x, y, h],
        B = [x + w, y, h],
        C = [x + w, y + d, h],
        D = [x, y + d, h];
      out +=
        poly([D, C, [x + w, y + d], [x, y + d]], paper) +
        poly([D, C, [x + w, y + d], [x, y + d]], ink, 0.12);
      out +=
        poly([C, B, [x + w, y], [x + w, y + d]], paper) +
        poly([C, B, [x + w, y], [x + w, y + d]], ink, 0.39);
      out += `<g opacity=".55" stroke-width=".8">${range(w * 6, (i) => line([x + i / 6, y + d, 0], [x + i / 6, y + d, h]))}${range(d * 6, (i) => line([x + w, y + i / 6, 0], [x + w, y + i / 6, h]))}</g>`;
      out += poly([A, B, C, D], paper);
    }
    wall(2, 2, 7, 1, 34);
    wall(2, 3, 1, 5, 34);
    const route = [
      [1, 9],
      [3, 9],
      [5, 9],
      [7, 9],
      [9, 9],
      [10, 8],
      [10, 6],
      [10, 4],
      [8, 4],
      [6, 4],
      [5, 4],
      [5, 5],
    ];
    out += path("M" + route.map((a) => p(...a)).join("L"), 'opacity=".36" stroke-dasharray="2 5"');
    out += path("M" + route.slice(11-phase).map((a) => p(...a)).join("L"), `stroke="${highlight}" stroke-width="3"`);
    out += route
      .map((a, i) =>
        dot(
          ...p(...a).split(","),
          i === 0 ? 6 : 3.7,
          i >= 11 - phase ? highlight : ink,
          `style="stroke:${paper};stroke-width:1.25"`,
        ),
      )
      .join("");
    const [tx, ty] = p(5, 5).split(",").map(Number);
    out += range(
      4,
      (i) =>
        `<ellipse cx="${tx}" cy="${ty}" rx="${10 + 7 * i}" ry="${5 + 3.5 * i}" stroke="${highlight}" opacity="${0.86 - 0.18 * i}"/>`,
    );
    out += path(
      `M${tx} ${ty}v-34l18 6 -18 6`,
      `fill="${highlight}" stroke="${highlight}" stroke-width="1.8"`,
    );
    wall(7, 6, 1, 2, 17);
    wall(3, 7, 4, 1, 17);
    wall(7, 10, 4, 1, 12);
    drawing.innerHTML = svg(out);
    value.textContent = phase + " / 11";
    slider.setAttribute("aria-valuetext", phase + " of 11 moves traced from the goal");
  }
  slider.addEventListener("input", render);
  render();
})();
