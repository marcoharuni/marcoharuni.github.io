// The week as a flat grid. Each square is one posting time (columns: days, rows: times).
// Colour: how likely a post there is to do great. Faded or solid: how sure VIX is.
import { mean } from "./learn.js";

export function heatmap(el, calm) {
  const cells = [], heads = [], rows = [];
  el.replaceChildren(Object.assign(document.createElement("span"), { className: "h" }));
  for (let d = 0; d < 7; d++) heads.push(el.appendChild(Object.assign(document.createElement("span"), { className: "h" })));
  for (let r = 0; r < 7; r++) {
    rows.push(el.appendChild(Object.assign(document.createElement("span"), { className: "t" })));
    for (let d = 0; d < 7; d++) cells[d * 7 + r] = el.appendChild(Object.assign(document.createElement("i"), { className: "cell" }));
  }
  const line = el.appendChild(Object.assign(document.createElement("p"), { className: "best-line" }));

  return {
    names(days, times) { days.forEach((n, k) => { heads[k].textContent = n; }); times.forEach((n, k) => { rows[k].textContent = n; }); },
    show(week, top, name) {
      week.cells.forEach((b, i) => {
        const m = mean(b), v = Math.min(1, Math.max(0, (m - 0.12) / 0.6)), s = b.n / (b.n + 1.6);
        cells[i].style.setProperty("--v", v.toFixed(3)); cells[i].style.setProperty("--s", s.toFixed(3));
        cells[i].classList.toggle("best", Boolean(week.posts) && i === top);
        cells[i].title = `${Math.round(m * 100)}%`;
      });
      line.replaceChildren(document.createTextNode(week.posts ? "★" : ""), Object.assign(document.createElement("b"), { textContent: week.posts ? name : "" }));
      line.hidden = !week.posts;
    },
    drop(i) {
      if (calm) return;
      const c = cells[i]; c.classList.remove("hit"); void c.offsetWidth; c.classList.add("hit");
    },
  };
}
