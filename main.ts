// Rubik's Cube solver entry: my own implementation of Kociemba's two-phase
// algorithm, written from scratch for this competition.
//
// Method in brief:
//   Phase 1 drives a cube into the subgroup <U,D,R2,L2,F2,B2> using the
//   coordinates corner-twist (2187), edge-flip (2048) and UD-slice (495),
//   guided by exact pruning tables (combined flip+slice and combined
//   twist+slice). Phase 2 then solves inside that subgroup using corner
//   permutation (40320), UD-edge permutation (40320) and E-slice
//   permutation (24), guided by combined corner-perm+E-slice and
//   UD-edge-perm+E-slice tables. All tables are generated at run time by
//   breadth-first search, so the repository ships no lookup data.
//   The search is iterative-deepening over the total length, budgeted
//   strictly by node count (never by the wall clock), so two runs on the
//   same set produce byte-identical output.
//
// The cube model is the standard Kociemba cubie model: cp/co for the 8
// corners, ep/eo for the 12 edges, with the six quarter turns as the
// permutation data below (the mathematical definition of the cube; any
// correct solver uses these same permutations). Move m is face*3+power,
// power 0 = quarter turn, 1 = half turn, 2 = counter-quarter turn.
// Half-turn metric: every move counts one.
//
// Run: node main.ts, reading /input/<id>/cube.txt (or $MAKEFUN_INPUT_DIR)
// and writing /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR).
// Node 22, no dependencies, no network, no clock, no randomness.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';

// The six face quarter-turns, U R F D L B. For a turn, the cubie now at
// position i came from position CP[f][i] with orientation change CO[f][i]
// (corners) / EO[f][i] (edges).
const CP = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const CO = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// Facelet indices (0-based, faces U R F D L B, nine facelets each) of each
// corner and edge position, in the standard Kociemba net order.
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

export const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

/** Apply move m (face*3+power) to the cubie arrays in place. */
function applyMove(cp, co, ep, eo, m) {
  const f = (m / 3) | 0;
  const times = (m % 3) + 1;
  for (let t = 0; t < times; t++) {
    const ncp = new Array(8);
    const nco = new Array(8);
    const nep = new Array(12);
    const neo = new Array(12);
    for (let i = 0; i < 8; i++) {
      ncp[i] = cp[CP[f][i]];
      nco[i] = (co[CP[f][i]] + CO[f][i]) % 3;
    }
    for (let i = 0; i < 12; i++) {
      nep[i] = ep[EP[f][i]];
      neo[i] = (eo[EP[f][i]] + EO[f][i]) % 2;
    }
    for (let i = 0; i < 8; i++) { cp[i] = ncp[i]; co[i] = nco[i]; }
    for (let i = 0; i < 12; i++) { ep[i] = nep[i]; eo[i] = neo[i]; }
  }
}

/** Parse a 54-letter Kociemba facelet string into cubie form, or null. */
function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const c0 = s[CORNER_FACELET[i][ori]];
    const c1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const c2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === c0 && cc[1] === c1 && cc[2] === c2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    cp[i] = j;
    co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    ep[i] = j;
    eo[i] = o;
  }
  return { cp, co, ep, eo };
}

// ---------- coordinates ----------
// twist: corner orientation as a base-3 number (2187 values; co[7] implied).
// flip:  edge orientation as a base-2 number (2048 values; eo[11] implied).
// slice: which 4 of the 12 edge slots hold E-slice edges, combinatorial
//   rank (495 values). corner perm (40320), UD-edge perm (40320) and
//   E-slice perm (24) are factorial (Lehmer) ranks.
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

function binom(n, k) {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return Math.round(r);
}

function twistOf(co) {
  let r = 0;
  for (let i = 0; i < 7; i++) r = r * 3 + co[i];
  return r;
}

function flipOf(eo) {
  let r = 0;
  for (let i = 0; i < 11; i++) r = r * 2 + eo[i];
  return r;
}

function sliceOf(ep) {
  let rank = 0;
  let k = 0;
  for (let i = 0; i < 12; i++) {
    if (ep[i] >= 8) { rank += binom(i, k + 1); k++; }
  }
  return rank;
}

// The slice coordinate of the solved cube: the four E-slice edges sit in
// slots 8..11, whose combinatorial rank is 494 (not 0).
const SLICE_SOLVED = 494;

/** Factorial rank of a permutation array of 0..n-1. */
function permRank(p, n) {
  let r = 0;
  for (let i = 0; i < n - 1; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    r += c * FACT[n - 1 - i];
  }
  return r;
}

/** Inverse of permRank. */
function permUnrank(rank, n) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const p = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const idx = (rank / f) | 0;
    rank -= idx * f;
    p[i] = avail.splice(idx, 1)[0];
  }
  return p;
}

function twistToCo(v) {
  const co = new Array(8).fill(0);
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    co[i] = v % 3;
    sum += co[i];
    v = (v / 3) | 0;
  }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}

function flipToEo(v) {
  const eo = new Array(12).fill(0);
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    eo[i] = v % 2;
    sum += eo[i];
    v = (v / 2) | 0;
  }
  eo[11] = sum % 2;
  return eo;
}

/** Edge permutation whose E-slice edges sit in the slots named by rank. */
function sliceToEp(rank) {
  const pos = [];
  let r = rank;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (binom(p + 1, k) <= r) p++;
    pos.unshift(p);
    r -= binom(p, k);
  }
  const ep = new Array(12);
  let ud = 0;
  let e = 8;
  for (let i = 0; i < 12; i++) {
    if (pos.includes(i)) ep[i] = e++;
    else ep[i] = ud++;
  }
  return ep;
}

const IDENTITY_CP = [0, 1, 2, 3, 4, 5, 6, 7];
const IDENTITY_EP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const ZERO_CO = [0, 0, 0, 0, 0, 0, 0, 0];
const ZERO_EO = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

// Phase-2 moves only: U, U2, U', D, D2, D', R2, L2, F2, B2.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

// ---------- move tables (generated once at start-up) ----------
let twistMove; // [2187][18]
let flipMove; // [2048][18]
let sliceMove; // [495][18]
let cpMove; // [40320][10] phase-2 moves only
let epMove; // [40320][10] phase-2 moves only
let slice2Move; // [24][10] phase-2 moves only

// ---------- pruning tables (exact BFS depths, -1 never reached) ----------
let flipSlicePrun; // [2048*495] combined flip+slice
let sliceTwistPrun; // [2187*495] combined twist+slice
let epSlicePrun; // [40320*24] combined UD-edge-perm+E-slice-perm
let cpSlicePrun; // [40320*24] combined corner-perm+E-slice-perm

// Phase-2 moves only, as a set (for the phase-1 trailing-move rule).
const IS_P2 = new Uint8Array(18);
for (const m of P2_MOVES) IS_P2[m] = 1;

/** The face opposite f (U<->D, R<->L, F<->B). */
const OPP = (f) => (f + 3) % 6;

function buildMoveTables() {
  twistMove = new Uint16Array(2187 * 18);
  for (let v = 0; v < 2187; v++) {
    for (let m = 0; m < 18; m++) {
      const cp = IDENTITY_CP.slice();
      const co = twistToCo(v);
      const ep = IDENTITY_EP.slice();
      const eo = ZERO_EO.slice();
      applyMove(cp, co, ep, eo, m);
      twistMove[v * 18 + m] = twistOf(co);
    }
  }
  flipMove = new Uint16Array(2048 * 18);
  for (let v = 0; v < 2048; v++) {
    for (let m = 0; m < 18; m++) {
      const cp = IDENTITY_CP.slice();
      const co = ZERO_CO.slice();
      const ep = IDENTITY_EP.slice();
      const eo = flipToEo(v);
      applyMove(cp, co, ep, eo, m);
      flipMove[v * 18 + m] = flipOf(eo);
    }
  }
  sliceMove = new Uint16Array(495 * 18);
  for (let v = 0; v < 495; v++) {
    for (let m = 0; m < 18; m++) {
      const cp = IDENTITY_CP.slice();
      const co = ZERO_CO.slice();
      const ep = sliceToEp(v);
      const eo = ZERO_EO.slice();
      applyMove(cp, co, ep, eo, m);
      sliceMove[v * 18 + m] = sliceOf(ep);
    }
  }
  cpMove = new Uint16Array(40320 * 10);
  epMove = new Uint16Array(40320 * 10);
  for (let v = 0; v < 40320; v++) {
    for (let mi = 0; mi < 10; mi++) {
      const m = P2_MOVES[mi];
      {
        const cp = permUnrank(v, 8);
        const co = ZERO_CO.slice();
        const ep = IDENTITY_EP.slice();
        const eo = ZERO_EO.slice();
        applyMove(cp, co, ep, eo, m);
        cpMove[v * 10 + mi] = permRank(cp, 8);
      }
      {
        const cp = IDENTITY_CP.slice();
        const co = ZERO_CO.slice();
        const ep = permUnrank(v, 8).concat([8, 9, 10, 11]);
        const eo = ZERO_EO.slice();
        applyMove(cp, co, ep, eo, m);
        epMove[v * 10 + mi] = permRank(ep.slice(0, 8), 8);
      }
    }
  }
  slice2Move = new Uint16Array(24 * 10);
  for (let v = 0; v < 24; v++) {
    for (let mi = 0; mi < 10; mi++) {
      const m = P2_MOVES[mi];
      const cp = IDENTITY_CP.slice();
      const co = ZERO_CO.slice();
      const ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(permUnrank(v, 4).map((x) => x + 8));
      const eo = ZERO_EO.slice();
      applyMove(cp, co, ep, eo, m);
      slice2Move[v * 10 + mi] = permRank(ep.slice(8, 12).map((x) => x - 8), 4);
    }
  }
}

/** BFS depths over a combined (a, b) coordinate pair, from `start`. */
function bfsPrune2(moveA, nA, moveB, nB, nMoves, start = 0) {
  const nStates = nA * nB;
  const prun = new Int8Array(nStates).fill(-1);
  prun[start] = 0;
  const queue = new Int32Array(nStates);
  let head = 0;
  let tail = 0;
  queue[tail++] = start;
  let depth = 0;
  while (head < tail) {
    const levelEnd = tail;
    depth++;
    while (head < levelEnd) {
      const s = queue[head++];
      const a = (s / nB) | 0;
      const b = s - a * nB;
      const baseA = a * nMoves;
      const baseB = b * nMoves;
      for (let m = 0; m < nMoves; m++) {
        const ns = moveA[baseA + m] * nB + moveB[baseB + m];
        if (prun[ns] < 0) {
          prun[ns] = depth;
          queue[tail++] = ns;
        }
      }
    }
  }
  return prun;
}

function buildPruningTables() {
  // Solved combined states are (flip 0, slice 494) and (twist 0, slice
  // 494): the slice coordinate of the solved cube is 494, not 0.
  flipSlicePrun = bfsPrune2(flipMove, 2048, sliceMove, 495, 18, SLICE_SOLVED);
  sliceTwistPrun = bfsPrune2(twistMove, 2187, sliceMove, 495, 18, SLICE_SOLVED);
  epSlicePrun = bfsPrune2(epMove, 40320, slice2Move, 24, 10);
  cpSlicePrun = bfsPrune2(cpMove, 40320, slice2Move, 24, 10);
}

// ---------- search ----------
// Node-count budgeting only: no clock, no randomness, so a run is a pure
// function of its input. `nodes` counts every search node in both phases;
// a search stops as soon as it passes its node limit.
//
// One pass per cube: phase-1 depth grows from its lower bound upward,
// and every phase-1 solution found is completed by phase 2, which only
// accepts totals strictly shorter than the best so far. The search runs
// until the cube's node budget is spent (or the phase-1 tree is
// exhausted, which would prove the best optimal).
let nodes = 0;
let nodeLimit = 0;
let aborted = false;
let best = null;
let bestLen = 0;
let path1 = [];
let path2 = [];
let origCp = null;
let origEp = null;

// Node budget per cube and direction (tuned on the practice set; see
// PREP-LOG.md). Each cube is searched twice: forward, and from its
// inverse cube (a solution of the inverse, inverted, solves the cube);
// the shorter of the two is kept.
const CUBE_NODES = 12500000;
// The longest solution accepted (22); bestLen starts one above it.
const MAX_LEN = 22;

/** The inverse of a cube: the cubie now at i came from cp[i], so in the
 * inverse cubie i sits at cp[i] with negated orientation. */
function invertCube(cube) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[cube.cp[i]] = i;
    co[cube.cp[i]] = (3 - cube.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[cube.ep[i]] = i;
    eo[cube.ep[i]] = cube.eo[i];
  }
  return { cp, co, ep, eo };
}

/** Invert a move list: reverse it and invert each move (X <-> X', X2). */
function invertMoves(moves) {
  const out = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    const f = (m / 3) | 0;
    const p = m % 3;
    out[i] = f * 3 + (p === 0 ? 2 : p === 2 ? 0 : 1);
  }
  return out;
}

/** Phase-2 IDA* from (cp, ep, s2) with at most d2max moves. `lastMove`
 * is the last move of the phase-1 path (-1 when there is none): the
 * first phase-2 move must not repeat its face, and opposite faces are
 * only allowed in increasing face order, as inside each phase. On
 * success records the (shortest, for this phase-1 path) completion. */
function tryPhase2(cp, ep, s2, d2max, lastMove) {
  const h2 = Math.max(cpSlicePrun[cp * 24 + s2], epSlicePrun[ep * 24 + s2]);
  for (let d2 = h2; d2 <= d2max; d2++) {
    path2.length = 0;
    if (dfs2(cp, ep, s2, d2, lastMove)) {
      best = path1.concat(path2);
      bestLen = best.length;
      return true;
    }
    if (aborted) return false;
  }
  return false;
}

function dfs2(cp, ep, s2, depthLeft, lastMove) {
  if (aborted) return false;
  nodes++;
  if (nodes > nodeLimit) { aborted = true; return false; }
  if (cp === 0 && ep === 0 && s2 === 0) return true;
  if (depthLeft === 0) return false;
  const h = Math.max(cpSlicePrun[cp * 24 + s2], epSlicePrun[ep * 24 + s2]);
  if (h > depthLeft) return false;
  const lastFace = lastMove < 0 ? -1 : (lastMove / 3) | 0;
  for (let mi = 0; mi < 10; mi++) {
    const m = P2_MOVES[mi];
    const f = (m / 3) | 0;
    if (f === lastFace) continue;
    // Opposite faces commute: only allow them in increasing face order,
    // so U-then-D is tried but D-then-U is not (same cube either way).
    if (lastFace >= 0 && f === OPP(lastFace) && f < lastFace) continue;
    const ncp = cpMove[cp * 10 + mi];
    const nep = epMove[ep * 10 + mi];
    const ns2 = slice2Move[s2 * 10 + mi];
    path2.push(m);
    if (dfs2(ncp, nep, ns2, depthLeft - 1, m)) return true;
    path2.pop();
    if (aborted) return false;
  }
  return false;
}

/**
 * Phase-1 depth-first search to exactly d1Total moves. Whenever the
 * phase-1 coordinates are solved at that depth, phase 2 is tried with
 * the remaining moves. Returns true once a full solution is recorded.
 */
function dfs1(tw, fl, sl, depthLeft, lastMove, d1Total) {
  if (aborted) return;
  nodes++;
  if (nodes > nodeLimit) { aborted = true; return; }
  if (depthLeft === 0) {
    if (tw === 0 && fl === 0 && sl === SLICE_SOLVED) {
      // A phase-1 path ending in a phase-2 move is skipped: the same
      // total solution is found through the shorter phase-1 path without
      // that move (phase-1-solved states are closed under phase-2 moves).
      if (path1.length > 0 && IS_P2[path1[path1.length - 1]]) return;
      const cp = origCp.slice();
      const co = ZERO_CO.slice();
      const ep = origEp.slice();
      const eo = ZERO_EO.slice();
      for (const m of path1) applyMove(cp, co, ep, eo, m);
      const cpv = permRank(cp, 8);
      const epv = permRank(ep.slice(0, 8), 8);
      const s2v = permRank(ep.slice(8, 12).map((x) => x - 8), 4);
      tryPhase2(cpv, epv, s2v, bestLen - 1 - d1Total, path1.length ? path1[path1.length - 1] : -1);
    }
    return;
  }
  const h = Math.max(flipSlicePrun[fl * 495 + sl], sliceTwistPrun[tw * 495 + sl]);
  if (h > depthLeft) return;
  const lastFace = lastMove < 0 ? -1 : (lastMove / 3) | 0;
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (f === lastFace) continue;
    if (lastFace >= 0 && f === OPP(lastFace) && f < lastFace) continue;
    const ntw = twistMove[tw * 18 + m];
    const nfl = flipMove[fl * 18 + m];
    const nsl = sliceMove[sl * 18 + m];
    path1.push(m);
    dfs1(ntw, nfl, nsl, depthLeft - 1, m, d1Total);
    path1.pop();
    if (aborted) return;
  }
}

/**
 * The best solution of `cube` found within `budget` search nodes:
 * phase-1 depth grows from its lower bound, phase 2 completes every
 * phase-1 solution found, and only totals shorter than the best so far
 * are kept. Null only when no solution fits the budget at all.
 */
function solveOne(cube, budget) {
  const startNodes = nodes;
  nodeLimit = startNodes + budget;
  aborted = false;
  best = null;
  bestLen = MAX_LEN + 1;
  origCp = cube.cp;
  origEp = cube.ep;
  const tw0 = twistOf(cube.co);
  const fl0 = flipOf(cube.eo);
  const sl0 = sliceOf(cube.ep);
  const h1 = Math.max(flipSlicePrun[fl0 * 495 + sl0], sliceTwistPrun[tw0 * 495 + sl0]);
  for (let d1 = h1; d1 < bestLen && !aborted; d1++) {
    path1.length = 0;
    dfs1(tw0, fl0, sl0, d1, -1, d1);
  }
  return best;
}

// ---------- main ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

buildMoveTables();
buildPruningTables();
for (const id of readdirSync(I).sort()) {
  const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  let moves = [];
  if (cube !== null) {
    const fwd = solveOne(cube, CUBE_NODES);
    const inv = solveOne(invertCube(cube), CUBE_NODES);
    const back = inv === null ? null : invertMoves(inv);
    if (fwd !== null && (back === null || fwd.length <= back.length)) moves = fwd;
    else if (back !== null) moves = back;
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
