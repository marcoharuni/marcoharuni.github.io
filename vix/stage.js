// The look of the page: its colours, the small week, the before and after picture, and the wall of posters.
// The colours always come from the product that is being sold.
import { SAMPLES } from "./words.js";
import { mean } from "./learn.js";
import { price } from "./offline.js";
import { paint } from "./poster.js";

const $ = (id) => document.getElementById(id);
const root = document.documentElement;

// ---------- colours ----------

export function theme(accent, tint) {
  root.style.setProperty("--ac", accent);
  root.style.setProperty("--tint", tint);
}

// ---------- the product on show ----------

export function show(index) {
  const sample = SAMPLES[index];
  $("quote").textContent = sample.r.sw.replace("TZS ", "TZS ");
  if (!sample.cut) return;
  $("before").src = sample.src;
  $("after").src = sample.cut;
}

// ---------- the small week: darker squares are better times ----------

export function smallWeek(week, best) {
  const averages = week.cells.map(mean);
  const low = Math.min(...averages);
  const high = Math.max(...averages);
  const squares = [];
  for (let time = 0; time < 7; time++) {
    for (let day = 0; day < 7; day++) {
      const index = day * 7 + time;
      const square = document.createElement("i");
      const strength = (averages[index] - low) / (high - low || 1);
      square.style.setProperty("--v", strength.toFixed(2));
      square.classList.toggle("best", index === best);
      squares.push(square);
    }
  }
  $("mini").replaceChildren(...squares);
}

// ---------- before and after ----------

$("slide").oninput = (event) => $("split").style.setProperty("--p", `${event.target.value}%`);

// ---------- the wall of finished posters ----------

export function wall(load, onPick) {
  const boards = SAMPLES.map((sample, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-label", sample.said.en);
    button.append(document.createElement("canvas"));
    button.onclick = () => onPick(index);
    return button;
  });
  $("wall").replaceChildren(...boards);

  const drawOne = async (board, index) => {
    const sample = SAMPLES[index];
    const canvas = board.firstChild;
    const [photo, cut] = await load(index);
    const sharp = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(canvas.clientWidth * sharp);
    canvas.height = Math.round(canvas.clientHeight * sharp);
    const box = cut && { x: sample.box[0], y: sample.box[1], w: sample.box[2], h: sample.box[3] };
    paint(canvas.getContext("2d"), canvas.width, canvas.height, {
      photo,
      cut,
      box,
      pos: sample.pos,
      ac: sample.ac,
      tint: sample.tint,
      word: sample.r.word,
      price: price(sample.said.en),
      shop: "Afrique Clothing",
      a: 1,
      b: 1,
      t: 0,
    });
  };

  const drawAll = async () => {
    await document.fonts?.load("900 100px Mona");
    boards.forEach((board, index) => drawOne(board, index).catch(() => {}));
  };

  // Draw only when the visitor gets close, to save data on a phone.
  const watcher = new IntersectionObserver(
    ([entry]) => {
      if (!entry.isIntersecting) return;
      watcher.disconnect();
      drawAll();
      addEventListener("resize", drawAll);
    },
    { rootMargin: "600px" },
  );
  watcher.observe($("wall"));
}
