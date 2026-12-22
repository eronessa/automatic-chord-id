import "./style.css";

type Method = "A" | "B" | "C";
interface AnalyzeResponse { best: number; runner_up: number; residuals: number[] }
interface Segment { start: number; end: number; chord: string }

const NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const chordName = (c: number): string => NOTES[c % 12] + (c < 12 ? "" : "m");
const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

// states
let ctx: AudioContext | null = null;
let analyser: AnalyserNode | null = null;
let stream: MediaStream | null = null;
let timer: number | undefined;
let busy = false;                              // one request in flight at a time
let votes: number[] = [];                      // last w raw predictions (majority filter)
let history: number[] = [];                    // smoothed chords for the strip
let last = { x: new Array<number>(12).fill(0), fit: new Array<number>(24).fill(0), p: -1 };

const setStatus = (t: string) => { $("status").textContent = t; };
const method = () => $<HTMLSelectElement>("method").value as Method;
const val = (id: string) => Number($<HTMLInputElement>(id).value);

// audio to chroma
function chroma(): { x: number[]; rms: number } {
  const a = analyser!, c = ctx!;
  const db = new Float32Array(a.frequencyBinCount);
  a.getFloatFrequencyData(db);
  const td = new Float32Array(a.fftSize);
  a.getFloatTimeDomainData(td);
  const rms = Math.sqrt(td.reduce((s, v) => s + v * v, 0) / td.length);

  const bw = c.sampleRate / a.fftSize;
  const lo = Math.ceil(80 / bw), hi = Math.floor(2000 / bw);
  let mx = -Infinity;
  for (let b = lo; b <= hi; b++) mx = Math.max(mx, db[b]);

  const x = new Array<number>(12).fill(0);
  for (let b = lo; b <= hi; b++) {
    if (db[b] < mx - 35) continue;                           // drop the noise floor
    const midi = Math.round(12 * Math.log2((b * bw) / 440) + 69);
    x[((midi % 12) + 12) % 12] += Math.pow(10, db[b] / 10);  // power folded into pitch class
  }
  const n = Math.hypot(...x) || 1;
  return { x: x.map((v) => v / n), rms };
}

// backedn calls
async function analyze(x: number[]): Promise<AnalyzeResponse> {
  const r = await fetch("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ chroma: x, method: method(), k: val("k") }),
  });
  if (!r.ok) throw new Error(`backend ${r.status}`);
  return r.json();
}

async function tick(): Promise<void> {
  if (busy || !analyser) return;
  const { x, rms } = chroma();
  if (rms < 0.006) {                                         // silence gate
    $("chord").textContent = "–"; $("detail").textContent = "(quiet)";
    last = { x: new Array(12).fill(0), fit: new Array(24).fill(0), p: -1 };
    votes = []; draw(); return;
  }
  busy = true;
  try {
    const res = await analyze(x);
    votes.push(res.best);
    while (votes.length > val("w")) votes.shift();
    const cnt = new Array<number>(24).fill(0);
    votes.forEach((c) => cnt[c]++);
    const smooth = cnt.indexOf(Math.max(...cnt));
    history.push(smooth); if (history.length > 80) history.shift();
    const fit = res.residuals.map((r) => 1 - r);
    last = { x, fit, p: smooth };
    $("chord").textContent = chordName(smooth);
    $("detail").textContent =
      `residual ${res.residuals[smooth].toFixed(3)} · runner-up ${chordName(res.runner_up)} ` +
      `(${res.residuals[res.runner_up].toFixed(3)})`;
    draw();
  } catch (e) {
    setStatus("Backend not reachable. Is `uvicorn app:app` running?");
  } finally { busy = false; }
}

// start stop
function ensureAudio(): void {
  ctx = ctx ?? new AudioContext();
  analyser = ctx.createAnalyser();
  analyser.fftSize = 8192; analyser.smoothingTimeConstant = 0; analyser.minDecibels = -120;
}
function stop(): void {
  window.clearInterval(timer); timer = undefined;
  stream?.getTracks().forEach((t) => t.stop()); stream = null;
  setStatus("Stopped.");
}
$("mic").onclick = async () => {
  stop();
  try {
    ensureAudio(); await ctx!.resume();
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    ctx!.createMediaStreamSource(stream).connect(analyser!);
    votes = []; history = [];
    timer = window.setInterval(tick, 100);
    setStatus("Listening to the microphone…");
  } catch (e) {
    setStatus("Microphone unavailable. Use “Analyze audio file” instead.");
  }
};
$("stop").onclick = stop;

$<HTMLInputElement>("file").onchange = async (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (!f) return;
  stop(); setStatus(`Uploading ${f.name}…`);
  const body = new FormData(); body.append("audio", f);
  const q = new URLSearchParams({ method: method(), k: String(val("k")), window: String(val("w") + 1) });
  try {
    const r = await fetch(`/api/file?${q}`, { method: "POST", body });
    if (!r.ok) throw new Error((await r.json()).detail ?? r.statusText);
    const { segments } = (await r.json()) as { segments: Segment[] };
    $("segs").innerHTML = segments
      .map((s) => `<li>${s.start.toFixed(1)}s – ${s.end.toFixed(1)}s: <b>${s.chord}</b></li>`).join("");
    $("segcard").hidden = false;
    setStatus(`Done: ${f.name}`);
  } catch (err) { setStatus(`File analysis failed: ${(err as Error).message}`); }
};
const TIPS: Record<Method, { k: number; text: string }> = {
  C: { k: 1, text: "Baseline: the best overall in my tests (98.7% clean, 83.8% at medium noise, 59.0% at heavy noise). It has no k to tune." },
  B: { k: 1, text: "Best setting: k = 1 (98.6% / 83.4% / 57.7%). Larger k did not help overall. It only helped organ-like sounds under heavy noise." },
  A: { k: 1, text: "k = 1 is identical to the baseline. Larger k got worse: 86.4% (k=2), 93.5% (k=3), 76.4% (k=4) on clean audio, because neighboring chords' subspaces overlap. Shown for comparison only." },
};
function updateTip(): void {
  $("tip").textContent = TIPS[method()].text + " Smoothing was only tested at about 0.65 s (7 frames).";
}
$("method").addEventListener("change", updateTip);
$("rec").onclick = () => {
  $<HTMLInputElement>("k").value = String(TIPS[method()].k);
  $("kv").textContent = String(TIPS[method()].k);
};
updateTip();
(["k", "w"] as const).forEach((id) => {
  $(id).oninput = () => { $(id === "k" ? "kv" : "wv").textContent = String(val(id)); };
});

// draw
const css = (v: string) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
function canvas(id: string) {
  const c = $<HTMLCanvasElement>(id), r = devicePixelRatio || 1;
  c.width = c.clientWidth * r; c.height = c.clientHeight * r;
  const g = c.getContext("2d")!; g.scale(r, r);
  g.font = "11px system-ui"; g.textAlign = "center";
  return { g, w: c.clientWidth, h: c.clientHeight };
}
function bars(id: string, vals: number[], labels: string[], hi: number, normalize: boolean): void {
  const { g, w, h } = canvas(id), bw = w / vals.length, mx = normalize ? Math.max(...vals, 1e-9) : 1;
  vals.forEach((v, i) => {
    const bh = (h - 16) * (v / mx);
    g.globalAlpha = i === hi ? 1 : 0.65;
    g.fillStyle = css(i === hi ? "--hi" : "--ac");
    g.fillRect(i * bw + 2, h - 16 - bh, bw - 4, bh);
    g.globalAlpha = 1; g.fillStyle = css("--mut");
    g.fillText(labels[i], i * bw + bw / 2, h - 3);
  });
}
function draw(): void {
  bars("cv1", last.x, NOTES, -1, true);
  bars("cv2", last.fit, Array.from({ length: 24 }, (_, i) => chordName(i)), last.p, false);
  const { g, w, h } = canvas("cv3"), n = 80, cw = w / n;
  history.forEach((c, i) => {
    const x0 = (n - history.length + i) * cw;
    g.fillStyle = `hsl(${(c % 12) * 30},${c < 12 ? 65 : 40}%,${c < 12 ? 55 : 42}%)`;
    g.fillRect(x0, 0, cw + 0.5, h);
    if (i === 0 || history[i - 1] !== c) { g.fillStyle = "#fff"; g.textAlign = "left"; g.fillText(chordName(c), x0 + 3, h / 2 + 4); }
  });
}
window.addEventListener("resize", draw);
draw();
