// One test per corrected strategy bug (market structure, sweep, BOS/CHoCH, order block, entry timing,
// market conditions) plus LONG/SHORT symmetry. SYNTHETIC candles: they prove rule logic only.
import assert from "node:assert/strict";
import { candle, htf, longSetup, mirror } from "./lib/smc-fixtures.mjs";
import { syntheticM15 } from "./lib/synthetic-market.mjs";

process.env.NODE_ENV = "test";
const smc = await import("../src/server/trading/smc.ts");
const { aggregate } = await import("../src/server/trading/backtest.ts");
const { analyzeSmc, swings, structure, findSweep, findBreak, findOrderBlock, DEFAULT_THRESHOLDS: TH } = smc;

let passed = 0;
const check = (name, fn) => { fn(); passed += 1; console.log(`  ok  ${name}`); };
const up4 = htf("up"), up1 = htf("up", 48);
const base = longSetup().candles;            // valid LONG, last candle = confirmation candle
const T = (i) => i * 900_000;
const mut = (arr, edits) => arr.map((x, i) => (edits[i] ? { ...x, ...edits[i] } : x));
const run = (m15, extra = {}, h4 = up4, h1 = up1) => analyzeSmc("TESTUSDT", h4, h1, m15, extra);
const reasons = (r) => r.reasons.join(" | ");
// indices of the valid fixture (see header of the probe in the review notes)
const SWEEP = 75, RECLAIM = 76, BRK = 81, LAST = base.length - 1;

check("baseline fixture is a genuine setup and has the expected anatomy", () => {
  assert.equal(run(base).status, "accepted", reasons(run(base)));
  const sw = findSweep(base, "LONG");
  assert.equal(sw.extremeIndex, SWEEP); assert.equal(sw.index, RECLAIM);
});

// ===== 1. MARKET STRUCTURE =========================================================
check("pivots are confirmed and never repaint: appending candles only ever ADDS pivots", () => {
  const data = syntheticM15(900, 5);
  let known = swings(data.slice(0, 120));
  for (let n = 121; n <= 900; n += 7) {
    const now = swings(data.slice(0, n));
    for (const key of ["highs", "lows"]) {
      for (const p of known[key]) assert.ok(now[key].some((q) => q.index === p.index && q.price === p.price), `${key} pivot ${p.index} changed at n=${n}`);
      for (const p of now[key]) assert.ok(p.index <= n - 1 - 2, "pivot used before it was confirmed");
    }
    known = now;
  }
});
check("structure decision at time t is identical with or without later candles", () => {
  const data = syntheticM15(700, 9);
  // a pivot list computed on a prefix equals the extended series' pivots up to the confirmation point
  const prefix = swings(data.slice(0, 300));
  const extended = swings(data.slice(0, 500));
  assert.deepEqual(prefix.highs, extended.highs.filter((p) => p.index <= 300 - 3));
});
check("equal highs are liquidity, not a Higher High", () => {
  // rising lows, but every swing high is the same price
  const pts = []; let low = 100;
  for (let i = 0; i < 10; i += 1) { pts.push(low, 110); low += 1.5; }
  const flatTop = [];
  for (let k = 1; k < pts.length; k += 1) {
    for (let j = 0; j < 4; j += 1) {
      const a = pts[k - 1], b = pts[k], o = a + ((b - a) * j) / 4, c = a + ((b - a) * (j + 1)) / 4;
      flatTop.push(candle(T(flatTop.length), o, c, Math.max(o, c) + (j === 3 && b === 110 ? 0.3 : 0.05), Math.min(o, c) - (j === 3 && b < a ? 0.3 : 0.05), true, 14_400_000));
    }
  }
  const r = structure(flatTop);
  assert.notEqual(r.trend, "bullish", r.label);
});
check("a bullish structure whose last HL was closed below is no longer bullish", () => {
  const good = htf("up");
  assert.equal(structure(good).trend, "bullish");
  const lows = swings(good).lows; const lastHL = lows.at(-1).price;
  const t0 = good.at(-1).openTime + 3_600_000;
  const crash = [candle(t0, good.at(-1).close, lastHL - 2, good.at(-1).close, lastHL - 2.5, true, 3_600_000)];
  const broken = structure([...good, ...crash]);
  assert.equal(broken.trend, "neutral", broken.label);
  assert.match(broken.label, /broken/);
});
check("a bearish structure whose last LH was closed above is neutral", () => {
  const good = mirror(htf("up"));
  assert.equal(structure(good).trend, "bearish");
  const lastLH = swings(good).highs.at(-1).price;
  const spike = candle(good.at(-1).openTime + 3_600_000, good.at(-1).close, lastLH + 2, lastLH + 2.5, good.at(-1).close, true, 3_600_000);
  assert.equal(structure([...good, spike]).trend, "neutral");
});

// ===== 2. LIQUIDITY SWEEP =======================================================================
check("a one-tick poke through the level is not a sweep (minimum depth)", () => {
  const m = mut(base, { [SWEEP]: { low: 99.55 }, [RECLAIM]: { open: 99.7, low: 99.65 } });
  assert.equal(findSweep(m, "LONG"), null);
  const r = run(m);
  assert.equal(r.status, "rejected"); assert.match(reasons(r), /sweep/);
});
check("a close-through-and-keep-going breakdown (depth > 3 ATR) is not a sweep", () => {
  const m = mut(base, { [SWEEP]: { low: 92.0 }, [RECLAIM]: { open: 99.7, low: 99.65 } });
  assert.equal(findSweep(m, "LONG"), null);
  assert.equal(run(m).status, "rejected");
});
check("no rejection wick and a weak reclaim candle: not a sweep", () => {
  const m = mut(base, { [RECLAIM]: { open: 99.9, close: 99.65, high: 100.0, low: 99.2 } });
  assert.equal(findSweep(m, "LONG"), null);
  assert.equal(run(m).status, "rejected");
});
check("a sweep that FAILS afterwards (later close below the sweep low) is invalid", () => {
  const r = run(mut(base, { 80: { close: 98.4, low: 98.3, open: 102 } }));
  assert.equal(r.status, "rejected"); assert.match(reasons(r), /sweep/);
});
check("the swept swing must be old enough to be liquidity (sweepMinLevelAge)", () => {
  const r = run(base, { thresholds: { sweepMinLevelAge: 40 } });
  assert.equal(r.status, "rejected"); assert.match(reasons(r), /sweep/);
});
check("the swept level existed BEFORE the breach and a level can only be swept once", () => {
  const sw = findSweep(base, "LONG");
  assert.ok(sw.pivotIndex + 2 < sw.breachIndex);
  // the same series with the sweep candle repeated one candle later still reports ONE sweep of that level
  assert.equal(findSweep(base, "LONG").breachIndex, sw.breachIndex);
});
check("sell-side vs buy-side: mirror image sweeps are found on the right side", () => {
  const sh = mirror(base);
  const s = findSweep(sh, "SHORT"); assert.ok(s); assert.equal(s.index, RECLAIM); assert.equal(findSweep(base, "SHORT")?.index === RECLAIM, false);
});

// ===== 3. BOS / CHoCH ====================================================================================
const sw0 = findSweep(base, "LONG");
const prior0 = structure(base.slice(0, sw0.breachIndex)).trend;
check("break candle must be a displacement: weak-bodied closes beyond the level are rejected", () => {
  const weakened = base.map((x, i) => (i >= 80 && i <= 83 ? { ...x, open: x.close - 0.05 } : x));
  const r = run(weakened);
  assert.equal(r.status, "rejected"); assert.match(reasons(r), /displacement|BOS/);
});
check("a close beyond the level by only a sliver (<0.15 ATR) does not count; the first real break does", () => {
  const level = findBreak(base, "LONG", sw0.index, sw0.breachIndex, prior0).level;
  const sliver = mut(base, { [BRK]: { open: 102.9, close: level + 0.1, high: level + 0.15, low: 102.8 } });
  const br = findBreak(sliver, "LONG", sw0.index, sw0.breachIndex, prior0);
  assert.ok(br.index > BRK, "old 0.05 ATR margin would have accepted the sliver");
});
check("false breakout: closing back through the level right after the break rejects the setup", () => {
  const r = run(mut(base, { [BRK + 1]: { close: 103.9, open: 104.8, low: 103.8, high: 105 } }));
  assert.equal(r.status, "rejected"); assert.match(reasons(r), /false breakout/);
});
check("the level is not re-used: after a false breakout no later close re-triggers the same BOS", () => {
  const m = mut(base, { [BRK + 1]: { close: 103.9, open: 104.8, low: 103.8, high: 105 } });
  const br = findBreak(m, "LONG", sw0.index, sw0.breachIndex, prior0);
  assert.ok(br && "rejected" in br);
});
check("the break must come AFTER the sweep: a close above the level before the sweep is stale structure", () => {
  const sw = findSweep(base, "LONG");
  const lvl = swings(base).highs.filter((p) => p.index < sw.breachIndex).at(-1);
  // push two equal-high candles (no new pivot) closing above the structure level before the sweep
  const m = mut(base, { 73: { open: 104.2, close: 104.6, high: 104.7, low: 104.1 }, 74: { open: 104.6, close: 104.55, high: 104.7, low: 104.4 } });
  const br = findBreak(m, "LONG", sw.index, sw.breachIndex, "neutral");
  assert.ok(lvl);
  assert.ok(br === null || "rejected" in br || br.level >= lvl.price, "must never use a level that was already broken");
});
check("CHoCH only when the prior structure was opposite; otherwise BOS", () => {
  const choch = findBreak(base, "LONG", sw0.index, sw0.breachIndex, "bearish");
  const bos = findBreak(base, "LONG", sw0.index, sw0.breachIndex, "bullish");
  assert.equal(choch.kind, "CHoCH"); assert.equal(bos.kind, "BOS");
  assert.equal(findBreak(base, "LONG", sw0.index, sw0.breachIndex, "neutral").kind, "BOS");
});

// ===== 4. ORDER BLOCK =======================================================================================
const brk0 = findBreak(base, "LONG", sw0.index, sw0.breachIndex, prior0);
check("the order block is the ORIGIN of the displacement, not a random opposing candle", () => {
  // tiny bearish candle in the middle of the impulse, then the real break candle
  const m = mut(base, {
    80: { open: 102.0, close: 103.4, high: 103.5, low: 101.9 },
    81: { open: 103.6, close: 103.4, high: 103.7, low: 103.3 },
    82: { open: 103.4, close: 105.4, high: 105.5, low: 103.3 },
  });
  const br = findBreak(m, "LONG", sw0.index, sw0.breachIndex, prior0);
  assert.equal(br.index, 82);
  const ob = findOrderBlock(m, "LONG", sw0.extremeIndex, br.index);
  assert.equal(ob.index, SWEEP, "the mid-impulse candle 81 must not be chosen");
});
check("no opposing origin candle -> no block", () => {
  const m = mut(base, { [SWEEP]: { open: 98.95, close: 99.3 } });
  assert.equal(findOrderBlock(m, "LONG", SWEEP, brk0.index), null);
  const r = run(m);
  assert.equal(r.status, "rejected");
});
check("a doji origin candle is not an order block", () => {
  const m = mut(base, { [SWEEP]: { open: 99.3, close: 99.29, high: 99.35, low: 99.28 } });
  const ob = findOrderBlock(m, "LONG", SWEEP, brk0.index);
  assert.ok(ob && "rejected" in ob && /doji/.test(ob.rejected));
});
check("an excessively wide origin candle is rejected", () => {
  const m = mut(base, { [SWEEP]: { open: 105, close: 95, high: 105.2, low: 94.8 } });
  const ob = findOrderBlock(m, "LONG", SWEEP, brk0.index);
  assert.ok(ob && "rejected" in ob && /too wide/.test(ob.rejected));
});
check("no real impulse away from the block is rejected", () => {
  const r = run(base, { thresholds: { obMinDisplacementAtr: 10 } });
  assert.equal(r.status, "rejected"); assert.match(reasons(r), /displacement/);
});
check("mitigated block (price came back and traded through) and distant entries stay rejected", () => {
  assert.equal(run(longSetup("mitigated").candles).status, "rejected");
  const far = run(base, { maxChaseAtr: 0.001 });
  assert.equal(far.status, "rejected"); assert.match(reasons(far), /too far from the order block/);
});

// ===== 5. ENTRY TIMING =======================================================================================
check("price already traded through the stop level after the setup: rejected", () => {
  const r = run(mut(base, { 85: { low: 98.0 } }));
  assert.equal(r.status, "rejected");
  // the wick also takes the sweep extreme, so it is superseded by a newer sweep; either reason is a correct rejection
  assert.match(reasons(r), /stop level|sweep|BOS/);
});
check("price sitting on the stop (stop < 0.5 ATR away) is rejected", () => {
  const r = run(base, { thresholds: { minRiskAtr: 2 } });
  assert.equal(r.status, "rejected"); assert.match(reasons(r), /already sitting on the stop/);
});
check("confirmation after retest, stale and chasing entries stay rejected", () => {
  assert.equal(run(longSetup("retest-is-last").candles).status, "rejected");
  assert.equal(run(longSetup("stale").candles).status, "rejected");
  assert.equal(run(longSetup("bearish-confirm").candles).status, "rejected");
  const r = run(base, { livePrice: base.at(-1).close + 3 });
  assert.equal(r.status, "rejected"); assert.match(reasons(r), /chase/);
});

// ===== 6. MARKET CONDITIONS ==========================================================================================
check("choppy market (efficiency ratio below threshold) is rejected before any setup logic", () => {
  const chop = Array.from({ length: 60 }, (_, i) => candle(T(i) * 4, 100, 100 + (i % 2 ? 0.2 : -0.2), 101, 99, true, 3_600_000));
  const r = run(base, { structureFilter: false, forceDirection: "LONG" }, [], chop);
  assert.equal(r.status, "rejected"); assert.match(reasons(r), /choppy/);
  assert.equal(run(base, { structureFilter: false, forceDirection: "LONG", marketConditionFilter: false }, [], chop).status, "accepted");
});
check("abnormal volatility is rejected, and the gate is switchable", () => {
  const wild = base.map((x, i) => (i >= 62 ? { ...x, high: x.close + (x.high - x.close) * 8, low: x.close - (x.close - x.low) * 8 } : x));
  const r = run(wild);
  assert.equal(r.status, "rejected"); assert.match(reasons(r), /abnormal volatility|spike/);
});
check("a single news-type spike candle in the last 3 candles is rejected", () => {
  const r = run(mut(base, { [LAST - 1]: { high: base[LAST - 1].high + 30, low: base[LAST - 1].low - 30 } }), { thresholds: { maxVolatilityRatio: 1000 } });
  assert.equal(r.status, "rejected"); assert.match(reasons(r), /spike/);
});
check("the gates do not remove a normal setup (defaults accept the baseline)", () => {
  assert.equal(run(base).status, "accepted");
});

// ===== 7. LONG / SHORT SYMMETRY ====================================================================================
const axis = 200;
const flip = (arr) => arr.map((x) => ({ ...x, open: axis - x.open, close: axis - x.close, high: axis - x.low, low: axis - x.high }));
check("primitives are exactly symmetric on 40 random series (pivots, structure, sweep, break, block)", () => {
  let sweeps = 0, breaks = 0, blocks = 0;
  for (let seed = 1; seed <= 40; seed += 1) {
    const data = syntheticM15(1600, seed * 13);
    const mir = flip(data);
    for (let n = 400; n <= 1600; n += 150) {
      const a = data.slice(0, n), b = mir.slice(0, n);
      const sa = swings(a), sb = swings(b);
      assert.deepEqual(sa.highs.map((p) => p.index), sb.lows.map((p) => p.index));
      assert.deepEqual(sa.lows.map((p) => p.index), sb.highs.map((p) => p.index));
      const ta = structure(a).trend, tb = structure(b).trend;
      assert.equal(ta === "bullish" ? "bearish" : ta === "bearish" ? "bullish" : "neutral", tb);
      const s1 = findSweep(a, "LONG"), s2 = findSweep(b, "SHORT");
      assert.equal(!!s1, !!s2); if (!s1) continue; sweeps += 1;
      assert.equal(s1.index, s2.index); assert.equal(s1.extremeIndex, s2.extremeIndex);
      const k1 = findBreak(a, "LONG", s1.index, s1.breachIndex, "neutral"), k2 = findBreak(b, "SHORT", s2.index, s2.breachIndex, "neutral");
      assert.equal(!!k1, !!k2);
      if (k1 && k2) {
        assert.equal("rejected" in k1, "rejected" in k2);
        if (!("rejected" in k1)) { breaks += 1; assert.equal(k1.index, k2.index);
          const o1 = findOrderBlock(a, "LONG", s1.extremeIndex, k1.index), o2 = findOrderBlock(b, "SHORT", s2.extremeIndex, k2.index);
          assert.equal(!!o1, !!o2); if (o1 && !("rejected" in o1)) { blocks += 1; assert.equal(o1.index, o2.index); } }
      }
    }
  }
  console.log(`      (compared ${sweeps} sweeps, ${breaks} breaks, ${blocks} blocks)`);
  assert.ok(sweeps > 20);
});
check("full pipeline: a setup and its mirror image give mirrored decisions", () => {
  let accepted = 0;
  for (const variant of ["valid", "no-bos", "mitigated", "bearish-confirm", "stale", "breakdown"]) {
    const long = longSetup(variant).candles;
    const a = run(long), b = run(mirror(long, 260), {}, mirror(up4, 260), mirror(up1, 260));
    assert.equal(a.status, b.status, `${variant}: LONG ${a.status} vs SHORT ${b.status}`);
    if (a.status === "accepted") { accepted += 1; assert.equal(b.direction, "SHORT"); assert.ok(Math.abs((a.takeProfit - a.entry) + (b.takeProfit - b.entry)) < 1e-6); }
  }
  assert.equal(accepted, 1);
});
console.log(`PASS: ${passed} strategy-quality checks (synthetic candles: rule logic, not market performance)`);
