// Nonogram solver: exact line DP + probing + belief-propagation-guided DFS. Deterministic, work-budgeted.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const U = 0, F = 1, E = 2;
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let work = 0;
const GB = 900000;
function RP(text) {
const ls = text.trim().split('\n');
const [w, h] = ls[0].split(' ').map(Number);
const cl = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
return { w, h, R: ls.slice(1, 1 + h).map(cl), C: ls.slice(1 + h, 1 + h + w).map(cl) };
}
function MS(p) {
const W = p.w, H = p.h, R = p.R, C = p.C;
let mK = 0;
for (const c of R) mK = Math.max(mK, c.length);
for (const c of C) mK = Math.max(mK, c.length);
const mL = Math.max(W, H);
const eb = new Int32Array(mL + 1), fb = new Int32Array(mL + 1);
const fw = new Uint8Array((mK + 1) * (mL + 1)), bw = new Uint8Array((mK + 1) * (mL + 2));
const cE = new Uint8Array(mL), mk = new Int32Array(mL + 1);
const rB = new Int8Array(W), rO = new Int8Array(W), cB = new Int8Array(H), cO = new Int8Array(H);
const qR = [], qC = [], iR = new Uint8Array(H), iC = new Uint8Array(W);
function SL(line, clue, out) {
const L = line.length, k = clue.length;
for (let i = 0; i < L; i++) { eb[i + 1] = eb[i] + (line[i] === E ? 1 : 0); fb[i + 1] = fb[i] + (line[i] === F ? 1 : 0); }
const W1 = L + 1;
for (let i = 0; i <= L; i++) fw[i] = fb[i] === 0 ? 1 : 0;
for (let j = 1; j <= k; j++) {
const len = clue[j - 1]; fw[j * W1] = 0;
for (let i = 1; i <= L; i++) {
let ok = fw[j * W1 + i - 1] === 1 && line[i - 1] !== F;
const s = i - len;
if (!ok && s >= 0 && eb[i] - eb[s] === 0) ok = j === 1 ? fw[s] === 1 : (s >= 1 && line[s - 1] !== F && fw[(j - 1) * W1 + s - 1] === 1);
fw[j * W1 + i] = ok ? 1 : 0;
}
}
if (fw[k * W1 + L] !== 1) return false;
const W2 = L + 2;
for (let i = 0; i <= L; i++) bw[k * W2 + i] = fb[L] - fb[i] === 0 ? 1 : 0;
for (let j = k - 1; j >= 0; j--) {
const len = clue[j]; bw[j * W2 + L] = 0;
for (let i = L - 1; i >= 0; i--) {
let ok = line[i] !== F && bw[j * W2 + i + 1] === 1;
const e = i + len;
if (!ok && e <= L && eb[e] - eb[i] === 0) ok = j === k - 1 ? bw[k * W2 + e] === 1 : (e < L && line[e] !== F && bw[(j + 1) * W2 + e + 1] === 1);
bw[j * W2 + i] = ok ? 1 : 0;
}
}
for (let c = 0; c < L; c++) {
cE[c] = 0; mk[c] = 0;
if (line[c] === F) continue;
for (let j = 0; j <= k; j++) if (fw[j * W1 + c] === 1 && bw[j * W2 + c + 1] === 1) { cE[c] = 1; break; }
}
mk[L] = 0;
for (let j = 0; j < k; j++) {
const len = clue[j];
for (let s = 0; s + len <= L; s++) {
if (eb[s + len] - eb[s] !== 0) continue;
const lf = j === 0 ? fw[s] === 1 : (s >= 1 && line[s - 1] !== F && fw[j * W1 + s - 1] === 1);
if (!lf) continue;
const e = s + len;
const rt = j === k - 1 ? bw[k * W2 + e] === 1 : (e < L && line[e] !== F && bw[(j + 1) * W2 + e + 1] === 1);
if (!rt) continue;
mk[s]++; mk[e]--;
}
}
let run = 0;
for (let c = 0; c < L; c++) {
run += mk[c];
const f = run > 0, e = cE[c] === 1;
if (!f && !e) return false;
out[c] = f && e ? U : f ? F : E;
}
return true;
}
function VF(g) {
const cl = (cs) => { const o = []; let r = 0; for (const c of cs) { if (c === F) r++; else if (r) { o.push(r); r = 0; } } if (r) o.push(r); return o; };
const sm = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
for (let y = 0; y < H; y++) if (!sm(cl(g.subarray(y * W, (y + 1) * W)), R[y])) return false;
for (let x = 0; x < W; x++) { const co = []; for (let y = 0; y < H; y++) co.push(g[y * W + x]); if (!sm(cl(co), C[x])) return false; }
return true;
}
function LS(g, dR, dC, bud) {
qR.length = 0; qC.length = 0; iR.fill(0); iC.fill(0);
for (let y = 0; y < H; y++) if (dR[y]) { qR.push(y); iR[y] = 1; }
for (let x = 0; x < W; x++) if (dC[x]) { qC.push(x); iC[x] = 1; }
while (qR.length || qC.length) {
while (qR.length) {
const y = qR.pop(); iR[y] = 0;
let un = 0;
for (let x = 0; x < W; x++) { rB[x] = g[y * W + x]; if (rB[x] === U) un++; }
if (!un) continue;
if (++work > bud) return 1;
if (!SL(rB, R[y], rO)) return 2;
for (let x = 0; x < W; x++) if (rO[x] !== rB[x]) { g[y * W + x] = rO[x]; if (!iC[x]) { qC.push(x); iC[x] = 1; } }
}
while (qC.length) {
const x = qC.pop(); iC[x] = 0;
let un = 0;
for (let y = 0; y < H; y++) { cB[y] = g[y * W + x]; if (cB[y] === U) un++; }
if (!un) continue;
if (++work > bud) return 1;
if (!SL(cB, C[x], cO)) return 2;
for (let y = 0; y < H; y++) if (cO[y] !== cB[y]) { g[y * W + x] = cO[y]; if (!iR[y]) { qR.push(y); iR[y] = 1; } }
}
}
for (let i = 0; i < g.length; i++) if (g[i] === U) return 1;
return VF(g) ? 0 : 2;
}
const aR = () => new Uint8Array(H).fill(1);
const aC = () => new Uint8Array(W).fill(1);
function CU(g) { let n = 0; for (const c of g) if (c === U) n++; return n; }
function PP(g, bud) {
let st = LS(g, aR(), aC(), bud);
if (st !== 1) return st;
let mv = true;
while (mv) {
mv = false;
for (let cell = 0; cell < g.length; cell++) {
if (g[cell] !== U) continue;
const rs = [];
for (const v of [F, E]) {
const gg = g.slice(); gg[cell] = v;
const dr = new Uint8Array(H), dc = new Uint8Array(W);
dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
const ss = LS(gg, dr, dc, bud);
rs.push({ gg, s: ss });
if (work > bud) return 1;
if (ss === 0) { g.set(gg); return 0; }
}
const a = rs[0], b = rs[1];
if (a.s === 2 && b.s === 2) return 2;
let ch = false;
if (a.s === 2) { g.set(b.gg); ch = true; }
else if (b.s === 2) { g.set(a.gg); ch = true; }
else {
for (let i = 0; i < g.length; i++) if (g[i] === U && a.gg[i] !== U && a.gg[i] === b.gg[i]) { g[i] = a.gg[i]; ch = true; }
if (ch) { st = LS(g, aR(), aC(), bud); if (st !== 1) return st; }
}
if (ch) mv = true;
if (work > bud) return 1;
}
}
return 1;
}
function LB(b, clue) {
const L = b.length, k = clue.length;
const off = []; let acc = 0;
for (let j = 0; j < k; j++) { off.push(acc); acc += clue[j] + 1; }
off.push(acc);
const nS = acc + 1;
const id = (j, r) => off[j] + r;
const t0 = new Int32Array(nS).fill(-1), t1 = new Int32Array(nS).fill(-1);
for (let j = 0; j <= k; j++) {
const rm = j < k ? clue[j] : 0;
for (let r = 0; r <= rm; r++) {
const st = id(j, r);
if (r === 0) t0[st] = id(j, 0);
else if (r === clue[j]) t0[st] = id(j + 1, 0);
if (r === 0) { if (j < k) t1[st] = id(j, 1); }
else if (r < clue[j]) t1[st] = id(j, r + 1);
}
}
const w0 = new Float64Array(L), w1 = new Float64Array(L);
for (let i = 0; i < L; i++) {
const e = Math.exp(-Math.abs(b[i]));
if (b[i] >= 0) { w1[i] = 1 / (1 + e); w0[i] = e / (1 + e); }
else { w1[i] = e / (1 + e); w0[i] = 1 / (1 + e); }
}
const Fw = new Float64Array((L + 1) * nS), Bw = new Float64Array((L + 1) * nS);
Fw[id(0, 0)] = 1;
for (let i = 0; i < L; i++) {
for (let st = 0; st < nS; st++) {
const v = Fw[i * nS + st]; if (!v) continue;
if (t0[st] >= 0) Fw[(i + 1) * nS + t0[st]] += v * w0[i];
if (t1[st] >= 0) Fw[(i + 1) * nS + t1[st]] += v * w1[i];
}
let mx = 0; for (let st = 0; st < nS; st++) mx = Math.max(mx, Fw[(i + 1) * nS + st]);
if (mx > 0) for (let st = 0; st < nS; st++) Fw[(i + 1) * nS + st] /= mx;
}
Bw[L * nS + id(k, 0)] = 1;
if (k > 0) Bw[L * nS + id(k - 1, clue[k - 1])] = 1;
for (let i = L - 1; i >= 0; i--) {
for (let st = 0; st < nS; st++) {
let v = 0;
if (t0[st] >= 0) v += w0[i] * Bw[(i + 1) * nS + t0[st]];
if (t1[st] >= 0) v += w1[i] * Bw[(i + 1) * nS + t1[st]];
Bw[i * nS + st] = v;
}
let mx = 0; for (let st = 0; st < nS; st++) mx = Math.max(mx, Bw[i * nS + st]);
if (mx > 0) for (let st = 0; st < nS; st++) Bw[i * nS + st] /= mx;
}
const out = new Float64Array(L);
for (let i = 0; i < L; i++) {
let p1 = 0, p0 = 0;
for (let st = 0; st < nS; st++) {
const fv = Fw[i * nS + st]; if (!fv) continue;
if (t1[st] >= 0) p1 += fv * Bw[(i + 1) * nS + t1[st]];
if (t0[st] >= 0) p0 += fv * Bw[(i + 1) * nS + t0[st]];
}
out[i] = Math.log((p1 + 1e-300) / (p0 + 1e-300));
}
return out;
}
function CB(fx, iters) {
const rM = Array.from({ length: H }, () => new Float64Array(W));
const cM = Array.from({ length: W }, () => new Float64Array(H));
for (let it = 0; it < iters; it++) {
for (let y = 0; y < H; y++) {
const b = new Float64Array(W);
for (let x = 0; x < W; x++) { const c = fx[y * W + x]; b[x] = c === F ? 30 : c === E ? -30 : cM[x][y]; }
const out = LB(b, R[y]);
for (let x = 0; x < W; x++) rM[y][x] = 0.5 * rM[y][x] + 0.5 * out[x];
}
for (let x = 0; x < W; x++) {
const b = new Float64Array(H);
for (let y = 0; y < H; y++) { const c = fx[y * W + x]; b[y] = c === F ? 30 : c === E ? -30 : rM[y][x]; }
const out = LB(b, C[x]);
for (let y = 0; y < H; y++) cM[x][y] = 0.5 * cM[x][y] + 0.5 * out[y];
}
}
const bl = new Float64Array(W * H);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) bl[y * W + x] = rM[y][x] + cM[x][y];
return bl;
}
function DF(root, bud, pick, ord) {
const stk = [];
const push = (g) => {
const un = CU(g);
if (un === 0) return VF(g) ? g : 'dead';
if (un <= 800) {
const st = PP(g, bud);
if (work > bud) return 'out';
if (st === 0) return g;
if (st === 2) return 'dead';
}
const cell = pick(g);
if (cell < 0) return VF(g) ? g : 'dead';
const tr = [];
for (const v of ord(g, cell)) {
const gg = g.slice(); gg[cell] = v;
const dr = new Uint8Array(H), dc = new Uint8Array(W);
dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
const st = LS(gg, dr, dc, bud);
if (work > bud) return 'out';
tr.push({ gg, st });
}
stk.push({ tr, nx: 0 });
return null;
};
let r = push(root);
if (r === 'out') return null;
if (r && r !== 'dead') return r;
while (stk.length) {
const fr = stk[stk.length - 1];
if (fr.nx >= fr.tr.length) { stk.pop(); continue; }
const t = fr.tr[fr.nx++];
if (t.st === 2) continue;
if (t.st === 0) return t.gg;
if (work > bud) return null;
r = push(t.gg);
if (r === 'out') return null;
if (r && r !== 'dead') return r;
if (work > bud) return null;
}
return null;
}
function solve(bud) {
const g = new Int8Array(W * H);
let st = LS(g, aR(), aC(), bud);
if (st === 0 || st === 2) return g;
const bl = CB(g, 40);
const pickBP = (gg) => {
let cell = -1, bv = -1;
for (let i = 0; i < gg.length; i++) if (gg[i] === U) { const v = Math.abs(bl[i]); if (v > bv) { bv = v; cell = i; } }
return cell;
};
let sol = DF(g, bud, pickBP, (gg, cell) => (bl[cell] > 0 ? [F, E] : [E, F]));
if (sol) return sol;
if (work > bud) return g;
const g2 = new Int8Array(W * H);
st = PP(g2, bud);
if (st === 0) return g2;
if (st === 2 || work > bud) return g;
const pickG = (gg) => {
const ru = new Int32Array(H), cu = new Int32Array(W);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (gg[y * W + x] === U) { ru[y]++; cu[x]++; }
let best = -1, bs = 1e9;
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (gg[y * W + x] === U) { const s = ru[y] + cu[x]; if (s < bs) { bs = s; best = y * W + x; } }
return best;
};
sol = DF(g2, bud, pickG, () => [F, E]);
return sol ?? g;
}
return { solve };
}
for (const id of readdirSync(I).sort()) {
const pz = RP(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
const grid = MS(pz).solve(Math.min(GB, work + 350000));
const out = [];
for (let y = 0; y < pz.h; y++) {
let row = '';
for (let x = 0; x < pz.w; x++) row += grid[y * pz.w + x] === F ? '#' : '.';
out.push(row);
}
mkdirSync(join(O, id), { recursive: true });
writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
