/**
 * Pure-JavaScript BackLoop Engine (Real Trained Factorized 1-Step Critic E_theta)
 *
 * Exact browser port of:
 *   - src/backloop/models.py  (base_pair_features_jax, rel_wall_features_jax, factorized GELU MLPs)
 *   - src/backloop/planner.py (run_backward_wave, strictly local truncated goal cloud, +Surp kernel)
 *   - src/backloop/envs.py    (step_state, _resolve_aabb_collisions, run_sys1_macro)
 *
 * Zero external dependencies (~95 KB float16 weights, ~15 ms per replan in browser).
 */
(function (globalScope) {
  "use strict";

  const ARENA_BOUND = 1.0;
  const AGENT_RADIUS = 0.04;
  const BOX_RADIUS = 0.18;
  const GOAL_RADIUS = 0.14;
  const MAX_STEP = 0.20;
  const SUBSTEPS = 4;
  const MACRO_MICRO_STEPS = 6;
  const MAX_MACRO_REACH = 0.62;

  const DEFAULT_CFG = {
    kMax: 12,
    gamma: 0.88,
    edgeThresh: 0.62,
    haltThresh: 0.12,
    goalSigma: 0.14,
    goalTruncMult: 2.2,
    truncateGoal: true,
    inhibitSrcSigma: 0.18,
    inhibitDstSigma: 0.22,
    inhibitStrength: 0.95,
  };

  // --- IEEE-754 float16 -> float32 decoding ---
  function f16ToF32(h) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) {
      return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    }
    if (e === 0x1f) {
      return f ? NaN : (s ? -Infinity : Infinity);
    }
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  function decodeBase64F16(b64) {
    let bytes;
    if (typeof Buffer !== "undefined") {
      bytes = Buffer.from(b64, "base64");
    } else {
      const bin = atob(b64);
      bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    }
    const n = bytes.length >> 1;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const lo = bytes[2 * i];
      const hi = bytes[2 * i + 1];
      out[i] = f16ToF32(lo | (hi << 8));
    }
    return out;
  }

  function unpackMLP(layerSpecs) {
    return layerSpecs.map((spec) => {
      const din = spec.shape[0];
      const dout = spec.shape[1];
      const w = decodeBase64F16(spec.w_f16_b64);
      const b = decodeBase64F16(spec.b_f16_b64);
      // Transpose (din, dout) -> row-major (dout, din) for cache-friendly JS dot products
      const wT = new Float32Array(dout * din);
      for (let i = 0; i < din; i++) {
        for (let j = 0; j < dout; j++) {
          wT[j * din + i] = w[i * dout + j];
        }
      }
      return { din, dout, wT, b };
    });
  }

  function loadCriticModel(payload) {
    return {
      meta: payload.meta,
      base: unpackMLP(payload.base),
      wall: unpackMLP(payload.wall),
      parityCases: payload.parity_cases || [],
    };
  }

  // --- Math primitives (matching JAX defaults) ---
  const SQRT_2_OVER_PI = 0.7978845608028654;

  function geluApprox(x) {
    return 0.5 * x * (1.0 + Math.tanh(SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)));
  }

  function logSigmoid(x) {
    return x >= 0 ? -Math.log1p(Math.exp(-x)) : x - Math.log1p(Math.exp(x));
  }

  // Reusable scratch buffers to keep GC near zero during interactive replanning
  const SCRATCH_A = new Float32Array(256);
  const SCRATCH_B = new Float32Array(256);
  const FEAT_BUF = new Float32Array(17);

  function forwardMLP17(layers, x17) {
    let cur = x17;
    let nextBuf = SCRATCH_A;
    for (let li = 0; li < layers.length; li++) {
      const { din, dout, wT, b } = layers[li];
      const isLast = li === layers.length - 1;
      for (let j = 0; j < dout; j++) {
        let sum = b[j];
        const row = j * din;
        for (let i = 0; i < din; i++) {
          sum += cur[i] * wT[row + i];
        }
        nextBuf[j] = isLast ? sum : geluApprox(sum);
      }
      cur = nextBuf;
      nextBuf = nextBuf === SCRATCH_A ? SCRATCH_B : SCRATCH_A;
    }
    return cur[0];
  }

  // --- Exact feature builders matching src/backloop/models.py ---
  function fillBaseFeatures(si, sj, out) {
    const bon = si[4];
    const d0 = sj[0] - si[0];
    const d1 = sj[1] - si[1];
    const d2 = sj[2] - si[2];
    const d3 = sj[3] - si[3];
    const aDist = Math.sqrt(d0 * d0 + d1 * d1 + 1e-6);
    const bDist = Math.sqrt(d2 * d2 + d3 * d3 + 1e-6) * bon;
    const ab0 = (si[2] - si[0]) * bon;
    const ab1 = (si[3] - si[1]) * bon;
    const dAb = Math.sqrt(ab0 * ab0 + ab1 * ab1 + 1e-6) * bon;
    const vLen2 = d0 * d0 + d1 * d1 + 1e-6;
    let tProj = ((si[2] - si[0]) * d0 + (si[3] - si[1]) * d1) / vLen2;
    if (tProj < 0) tProj = 0;
    else if (tProj > 1) tProj = 1;
    const ca0 = si[0] + tProj * d0 - si[2];
    const ca1 = si[1] + tProj * d1 - si[3];
    const segBoxDist = Math.sqrt(ca0 * ca0 + ca1 * ca1 + 1e-6) * bon;

    out[0] = d0;
    out[1] = d1;
    out[2] = d2;
    out[3] = d3;
    out[4] = aDist;
    out[5] = bDist;
    out[6] = ab0;
    out[7] = ab1;
    out[8] = dAb;
    out[9] = segBoxDist;
    out[10] = Math.abs(si[0]);
    out[11] = Math.abs(si[1]);
    out[12] = Math.abs(sj[0]);
    out[13] = Math.abs(sj[1]);
    out[14] = Math.abs(sj[2]) * bon;
    out[15] = Math.abs(sj[3]) * bon;
    out[16] = bon;
  }

  function fillWallFeatures(si, sj, wall, out) {
    const wc0 = wall[0];
    const wc1 = wall[1];
    const wh0 = wall[2];
    const wh1 = wall[3];
    const bon = si[4];
    const ai0 = si[0], ai1 = si[1];
    const aj0 = sj[0], aj1 = sj[1];
    const bi0 = si[2], bi1 = si[3];
    const bj0 = sj[2], bj1 = sj[3];

    out[0] = ai0 - wc0;
    out[1] = ai1 - wc1;
    out[2] = aj0 - wc0;
    out[3] = aj1 - wc1;
    out[4] = 0.5 * (ai0 + aj0) - wc0;
    out[5] = 0.5 * (ai1 + aj1) - wc1;
    out[6] = aj0 - ai0;
    out[7] = aj1 - ai1;
    out[8] = wh0;
    out[9] = wh1;
    out[10] = (bi0 - wc0) * bon;
    out[11] = (bi1 - wc1) * bon;
    out[12] = (bj0 - wc0) * bon;
    out[13] = (bj1 - wc1) * bon;
    out[14] = (bj0 - bi0) * bon;
    out[15] = (bj1 - bi1) * bon;
    out[16] = bon;
  }

  function evalFeasibilityPair(model, si, sj, walls) {
    fillBaseFeatures(si, sj, FEAT_BUF);
    let logP = logSigmoid(forwardMLP17(model.base, FEAT_BUF));
    for (let m = 0; m < walls.length; m++) {
      const w = walls[m];
      if (w[4] < 0.5) continue;
      fillWallFeatures(si, sj, w, FEAT_BUF);
      logP += logSigmoid(forwardMLP17(model.wall, FEAT_BUF));
    }
    return Math.exp(logP);
  }

  function evalFeasibilityMatrix(model, nodes, walls) {
    const n = nodes.length;
    const E = new Float64Array(n * n);
    const activeWalls = walls.filter((w) => w[4] > 0.5);
    const reachLim = MAX_MACRO_REACH + 0.05;
    let evalEdges = 0;

    for (let i = 0; i < n; i++) {
      const si = nodes[i];
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const sj = nodes[j];
        const da = Math.sqrt((sj[0] - si[0]) ** 2 + (sj[1] - si[1]) ** 2 + 1e-6);
        if (da > reachLim) continue;
        const db = Math.sqrt((sj[2] - si[2]) ** 2 + (sj[3] - si[3]) ** 2 + 1e-6) * si[4];
        if (db > 0.55) continue;

        fillBaseFeatures(si, sj, FEAT_BUF);
        let logP = logSigmoid(forwardMLP17(model.base, FEAT_BUF));
        for (let m = 0; m < activeWalls.length; m++) {
          if (logP < -4.0) break; // monotone product of sigmoids: already < 0.018 (far below tau_E=0.62)
          fillWallFeatures(si, sj, activeWalls[m], FEAT_BUF);
          logP += logSigmoid(forwardMLP17(model.wall, FEAT_BUF));
        }
        E[i * n + j] = Math.exp(logP);
        evalEdges++;
      }
    }
    return { E, evalEdges };
  }

  // --- Exact continuous physics & System-1 controller (src/backloop/envs.py) ---
  function isInCollision(x, y, walls, margin = AGENT_RADIUS) {
    const lim = ARENA_BOUND - margin;
    if (Math.abs(x) > lim || Math.abs(y) > lim) return true;
    for (let i = 0; i < walls.length; i++) {
      const w = walls[i];
      if (w[4] < 0.5) continue;
      if (Math.abs(x - w[0]) < w[2] + margin && Math.abs(y - w[1]) < w[3] + margin) {
        return true;
      }
    }
    return false;
  }

  function resolveAabb(x, y, walls, radius) {
    const lim = ARENA_BOUND - radius;
    x = Math.min(Math.max(x, -lim), lim);
    y = Math.min(Math.max(y, -lim), lim);
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 0; i < walls.length; i++) {
        const w = walls[i];
        if (w[4] < 0.5) continue;
        const ehx = w[2] + radius;
        const ehy = w[3] + radius;
        const dx = x - w[0];
        const dy = y - w[1];
        const px = ehx - Math.abs(dx);
        const py = ehy - Math.abs(dy);
        if (px > 0 && py > 0) {
          if (px < py) {
            x = dx >= 0 ? w[0] + ehx : w[0] - ehx;
          } else {
            y = dy >= 0 ? w[1] + ehy : w[1] - ehy;
          }
        }
      }
      x = Math.min(Math.max(x, -lim), lim);
      y = Math.min(Math.max(y, -lim), lim);
    }
    return [x, y];
  }

  function stepState2D(state, ax, ay, trueWalls) {
    const norm = Math.hypot(ax, ay);
    if (norm > 1.0) {
      ax /= norm;
      ay /= norm;
    }
    const dx = (MAX_STEP / SUBSTEPS) * ax;
    const dy = (MAX_STEP / SUBSTEPS) * ay;
    let x = state[0];
    let y = state[1];
    for (let s = 0; s < SUBSTEPS; s++) {
      [x, y] = resolveAabb(x + dx, y + dy, trueWalls, AGENT_RADIUS);
    }
    return [x, y, state[2], state[3], state[4]];
  }

  function runSys1Macro(state, subgoal, trueWalls) {
    let cur = state.slice();
    const trail = [[cur[0], cur[1]]];
    for (let step = 0; step < MACRO_MICRO_STEPS; step++) {
      const ex = subgoal[0] - cur[0];
      const ey = subgoal[1] - cur[1];
      const dist = Math.hypot(ex, ey);
      if (dist < 0.06) break;
      const mag = Math.min(1.0, dist / MAX_STEP);
      const ax = (ex / Math.max(dist, 1e-6)) * mag;
      const ay = (ey / Math.max(dist, 1e-6)) * mag;
      cur = stepState2D(cur, ax, ay, trueWalls);
      trail.push([cur[0], cur[1]]);
    }
    return { nextState: cur, trail };
  }

  // Deterministic PRNG (Mulberry32) so presets & clouds feel crisp and reproducible
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /**
   * Build continuous collision-free state cloud (node 0 = s_now, node 1 = goal,
   * plus jittered 6x6 + uniform collision-free samples against observed walls).
   */
  function buildContinuousCloud(state, goalXY, obsWalls, seed, nSpatial = 44) {
    const rand = mulberry32(seed);
    const pts = [];
    const margin = AGENT_RADIUS + 0.015;

    // 6x6 lightly jittered lattice for reliable coverage of narrow corridors
    for (let ix = 0; ix < 6; ix++) {
      for (let iy = 0; iy < 6; iy++) {
        const gx = -0.82 + (ix * 1.64) / 5 + (rand() - 0.5) * 0.10;
        const gy = -0.82 + (iy * 1.64) / 5 + (rand() - 0.5) * 0.10;
        const x = Math.min(Math.max(gx, -0.88), 0.88);
        const y = Math.min(Math.max(gy, -0.88), 0.88);
        if (!isInCollision(x, y, obsWalls, margin)) {
          pts.push([x, y]);
        }
      }
    }

    // Fill remainder with uniform collision-free continuous PRM samples
    let tries = 0;
    while (pts.length < nSpatial && tries < 600) {
      tries++;
      const x = -0.88 + rand() * 1.76;
      const y = -0.88 + rand() * 1.76;
      if (!isInCollision(x, y, obsWalls, margin)) {
        pts.push([x, y]);
      }
    }

    const nodes = [
      [state[0], state[1], 0, 0, 0],
      [goalXY[0], goalXY[1], 0, 0, 0],
    ];
    for (let i = 0; i < Math.min(pts.length, nSpatial); i++) {
      nodes.push([pts[i][0], pts[i][1], 0, 0, 0]);
    }
    return nodes;
  }

  /**
   * Exact port of run_backward_wave (src/backloop/planner.py).
   * Returns full pass history so the UI can animate the real backward wave V^(k)!
   */
  function runBackwardWave(model, nodes, state, goalXY, obsWalls, failedEdges, userCfg) {
    const cfg = Object.assign({}, DEFAULT_CFG, userCfg || {});
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    const n = nodes.length;
    const { E, evalEdges } = evalFeasibilityMatrix(model, nodes, obsWalls);

    // Apply continuous +Surp Gaussian inhibition kernel across all newly proposed edges
    if (failedEdges && failedEdges.length > 0) {
      const inv2Src = 0.5 / (cfg.inhibitSrcSigma * cfg.inhibitSrcSigma);
      const inv2Dst = 0.5 / (cfg.inhibitDstSigma * cfg.inhibitDstSigma);
      const dSrc = new Float64Array(n);
      const dDst = new Float64Array(n);
      for (let f = 0; f < failedEdges.length; f++) {
        const fs = failedEdges[f].src;
        const fd = failedEdges[f].dst;
        for (let i = 0; i < n; i++) {
          const ni = nodes[i];
          dSrc[i] = Math.exp(-((ni[0] - fs[0]) ** 2 + (ni[1] - fs[1]) ** 2) * inv2Src);
          dDst[i] = Math.exp(-((ni[0] - fd[0]) ** 2 + (ni[1] - fd[1]) ** 2) * inv2Dst);
        }
        for (let i = 0; i < n; i++) {
          const rowOff = i * n;
          const es = dSrc[i];
          if (es < 1e-4) continue;
          for (let j = 0; j < n; j++) {
            const val = E[rowOff + j];
            if (val <= 0) continue;
            E[rowOff + j] = val * (1.0 - cfg.inhibitStrength * es * dDst[j]);
          }
        }
      }
    }

    const Eclean = new Float64Array(n * n);
    for (let idx = 0; idx < E.length; idx++) {
      Eclean[idx] = E[idx] >= cfg.edgeThresh ? E[idx] : 0.0;
    }

    // Strictly local truncated goal cloud V^(0)
    const V = new Float64Array(n);
    const inv2G = 0.5 / (cfg.goalSigma * cfg.goalSigma);
    const truncR2 = (cfg.goalTruncMult * cfg.goalSigma) ** 2;
    for (let i = 0; i < n; i++) {
      const d2 = (nodes[i][0] - goalXY[0]) ** 2 + (nodes[i][1] - goalXY[1]) ** 2;
      if (!cfg.truncateGoal || d2 <= truncR2) {
        V[i] = Math.exp(-d2 * inv2G);
      }
    }

    let Vprev = V.slice();
    const history = [V.slice()];
    let loopsUsed = cfg.kMax;

    for (let k = 1; k <= cfg.kMax; k++) {
      Vprev = V.slice();
      for (let i = 0; i < n; i++) {
        let best = Vprev[i];
        const rowOff = i * n;
        for (let j = 0; j < n; j++) {
          const cand = cfg.gamma * Eclean[rowOff + j] * Vprev[j];
          if (cand > best) best = cand;
        }
        V[i] = best;
      }
      history.push(V.slice());
      if (V[0] > cfg.haltThresh) {
        loopsUsed = k;
        break;
      }
    }

    // Select 1-hop subgoal j* = argmax_j E_clean[0, j] * Vprev[j]
    let bestJ = -1;
    let bestScore = -1;
    for (let j = 1; j < n; j++) {
      const sc = Eclean[j] * Vprev[j];
      if (sc > bestScore) {
        bestScore = sc;
        bestJ = j;
      }
    }
    let fallback = false;
    if (bestScore <= 1e-6) {
      bestScore = -1;
      for (let j = 1; j < n; j++) {
        const sc = E[j] * Vprev[j];
        if (sc > bestScore) {
          bestScore = sc;
          bestJ = j;
        }
      }
      if (bestScore <= 1e-6) {
        fallback = true;
      }
    }

    const subgoal = fallback ? [goalXY[0], goalXY[1], 0, 0, 0] : nodes[bestJ].slice();

    // Trace greedy planned preview path from node 0 along V for visualization
    const plannedPath = [[nodes[0][0], nodes[0][1]]];
    if (!fallback && bestJ >= 0) {
      let cur = bestJ;
      const visited = new Set([0, cur]);
      plannedPath.push([nodes[cur][0], nodes[cur][1]]);
      for (let hop = 0; hop < 10; hop++) {
        if (Math.hypot(nodes[cur][0] - goalXY[0], nodes[cur][1] - goalXY[1]) <= GOAL_RADIUS) break;
        let nextNode = -1;
        let nextScore = 0;
        const rowOff = cur * n;
        for (let j = 0; j < n; j++) {
          if (visited.has(j)) continue;
          const sc = Eclean[rowOff + j] * V[j];
          if (sc > nextScore) {
            nextScore = sc;
            nextNode = j;
          }
        }
        if (nextNode < 0 || V[nextNode] <= V[cur] * 0.98) break;
        visited.add(nextNode);
        plannedPath.push([nodes[nextNode][0], nodes[nextNode][1]]);
        cur = nextNode;
      }
    }

    const elapsedMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
    return {
      subgoal,
      bestJ,
      loopsUsed,
      startVal: V[0],
      history,
      V,
      plannedPath,
      fallback,
      evalEdges,
      elapsedMs,
    };
  }

  function detectStall(sPre, sSub, sPost) {
    const err = Math.hypot(sPost[0] - sSub[0], sPost[1] - sSub[1]);
    const moved = Math.hypot(sPost[0] - sPre[0], sPost[1] - sPre[1]);
    return err > 0.22 || moved < 0.04;
  }

  const api = {
    ARENA_BOUND,
    AGENT_RADIUS,
    GOAL_RADIUS,
    DEFAULT_CFG,
    loadCriticModel,
    evalFeasibilityPair,
    evalFeasibilityMatrix,
    isInCollision,
    resolveAabb,
    runSys1Macro,
    buildContinuousCloud,
    runBackwardWave,
    detectStall,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (globalScope) {
    globalScope.BackLoopEngine = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
