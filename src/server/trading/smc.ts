import type { Candle, SignalRecord } from "./types";

/**
 * Pure SMC analysis (no database, no network, no clock). Every decision uses CLOSED candles
 * only and indexes strictly <= the latest closed candle, so a result computed at time t never
 * changes when later candles arrive (no look-ahead, no repainting). The same function drives
 * the live scanner and the backtester.
 *
 * Required sequence (setup timeframe unless noted):
 *   HTF (4H) structure -> 1H confirmation -> market-condition gate -> liquidity sweep (wick
 *   through a confirmed swing that existed beforehand, close back through it, rejection, not
 *   failed afterwards) -> BOS/CHoCH AFTER the sweep (close beyond an intact pre-sweep swing with
 *   displacement, and it holds) -> order block = origin candle of that displacement -> first
 *   retest -> confirmation candle that closes AFTER the retest -> entry that is not chasing and
 *   not already near/through the stop.
 *
 * Swing points are confirmed pivots: a pivot is only known `SPAN` candles after it formed, and
 * its significance is judged with the ATR measured AT ITS CONFIRMATION, never with a later ATR,
 * so the set of known pivots can only grow as candles are appended; it never changes retroactively.
 */

export type TradeDirection = "LONG" | "SHORT";
type Trend = "bullish" | "bearish" | "neutral";

/** All tunable thresholds. Defaults are principled starting points, NOT values fitted to data. */
export interface SmcThresholds {
  /** A swing must stand out from its neighbourhood by this fraction of ATR. */
  swingAtrFraction: number;
  /** HH/HL/LH/LL must exceed the previous swing by this many ATR; closer = equal (liquidity, not structure). */
  equalToleranceAtr: number;
  sweepMaxAge: number;
  /** Penetration beyond the swept level, in ATR: below min = a tick, above max = a breakdown. */
  sweepMinDepthAtr: number;
  sweepMaxDepthAtr: number;
  /** Rejection wick share of the extreme candle's range (or a strong reclaim candle instead). */
  sweepMinWickRatio: number;
  /** The swept swing must be at least this many candles old (a level that just formed is not liquidity). */
  sweepMinLevelAge: number;
  /** Close must clear the broken swing by this many ATR. */
  breakMarginAtr: number;
  /** Break candle displacement: body in ATR and body share of its own range. */
  breakMinBodyAtr: number;
  breakMinBodyRatio: number;
  breakMaxLag: number;
  /** A close back through the broken level within this many candles of the break = false breakout. */
  breakHoldCandles: number;
  breakMaxAge: number;
  obMinHeightAtr: number;
  obMaxHeightAtr: number;
  /** The move away from the block must extend at least this many ATR. */
  obMinDisplacementAtr: number;
  retestWindow: number;
  maxChaseAtr: number;
  /** Stop distance floor in ATR: closer stops are noise-sized. */
  minRiskAtr: number;
  /** Choppy-market gate: Kaufman efficiency ratio over `chopWindow` confirmation-timeframe closes. */
  minEfficiency: number;
  chopWindow: number;
  /** Abnormal volatility gate: current ATR over the median ATR of the recent past. */
  maxVolatilityRatio: number;
  /** A single recent candle larger than this many median-ATRs is a news-type spike. */
  maxSpikeAtr: number;
}

export const DEFAULT_THRESHOLDS: SmcThresholds = {
  swingAtrFraction: 0.4,
  equalToleranceAtr: 0.1,
  sweepMaxAge: 30,
  sweepMinDepthAtr: 0.1,
  sweepMaxDepthAtr: 3,
  sweepMinWickRatio: 0.3,
  sweepMinLevelAge: 5,
  breakMarginAtr: 0.15,
  breakMinBodyAtr: 0.6,
  breakMinBodyRatio: 0.55,
  breakMaxLag: 20,
  breakHoldCandles: 2,
  breakMaxAge: 25,
  obMinHeightAtr: 0.15,
  obMaxHeightAtr: 3,
  obMinDisplacementAtr: 1,
  retestWindow: 3,
  maxChaseAtr: 1,
  minRiskAtr: 0.5,
  minEfficiency: 0.07,
  chopWindow: 48,
  maxVolatilityRatio: 2.5,
  maxSpikeAtr: 5,
};

export interface SmcOptions {
  directionTimeframe?: string;
  confirmationTimeframe?: string;
  setupTimeframe?: string;
  /** Single Take Profit as a multiple of the entry-to-SL risk (default 2R). */
  takeProfitRR?: number;
  /** HTF (4H + mandatory 1H) structure requirement. Default true. */
  structureFilter?: boolean;
  orderBlockFilter?: boolean;
  liquiditySweepFilter?: boolean;
  /** Latest traded price, used ONLY to reject entries after price already ran away. */
  livePrice?: number;
  /** Maximum distance between live price and the confirmation close, in multiples of risk. */
  maxDriftR?: number;
  /** Maximum distance of the entry beyond the order block, in ATRs. */
  maxChaseAtr?: number;
  minRiskPct?: number;
  maxRiskPct?: number;
  /** Overrides for any rule threshold (see SmcThresholds). */
  thresholds?: Partial<SmcThresholds>;
  /** Disable the choppy/volatility gate (diagnostics and A/B backtests only). */
  marketConditionFilter?: boolean;
  /** Internal: used when the HTF structure filter is off and both directions are tried. */
  forceDirection?: TradeDirection;
}

export interface SmcResult extends Omit<SignalRecord, "id" | "createdAt"> {
  /** Stable identity of the setup (sweep candle + break candle) used to de-duplicate signals. */
  setupKey?: string;
  /** Open time of the confirmation candle that produced the signal (backtester entry time). */
  signalTime?: number;
}

export interface Pivot { index: number; price: number }

const SPAN = 2;

/** ATR over the `period` candles ending at index `end` (inclusive). Uses no candle after `end`. */
export function atrAt(candles: Candle[], end: number, period = 14): number {
  const last = Math.min(end, candles.length - 1);
  if (last < 1) return 0;
  const start = Math.max(1, last - period + 1);
  let sum = 0;
  let count = 0;
  for (let i = start; i <= last; i += 1) {
    const c = candles[i]!;
    const prev = candles[i - 1]!.close;
    sum += Math.max(c.high - c.low, Math.abs(c.high - prev), Math.abs(c.low - prev));
    count += 1;
  }
  return count ? sum / count : 0;
}

export function atr(candles: Candle[], period = 14): number {
  return atrAt(candles, candles.length - 1, period);
}

/**
 * Confirmed swing points. A pivot at index i is only known once `span` candles followed it, and
 * its significance filter uses the ATR at that confirmation moment, so appending candles can add
 * pivots but can never add, remove or alter an earlier one.
 */
export function swings(candles: Candle[], span = SPAN, minAtrFraction = DEFAULT_THRESHOLDS.swingAtrFraction): { highs: Pivot[]; lows: Pivot[] } {
  const highs: Pivot[] = [];
  const lows: Pivot[] = [];
  for (let i = span; i < candles.length - span; i += 1) {
    const c = candles[i]!;
    let isHigh = true;
    let isLow = true;
    let lowestAround = c.low;
    let highestAround = c.high;
    for (let k = i - span; k <= i + span; k += 1) {
      if (k === i) continue;
      const o = candles[k]!;
      if (!(c.high > o.high)) isHigh = false;
      if (!(c.low < o.low)) isLow = false;
      lowestAround = Math.min(lowestAround, o.low);
      highestAround = Math.max(highestAround, o.high);
    }
    if (!isHigh && !isLow) continue;
    const typical = atrAt(candles, i + span);
    if (isHigh && c.high - lowestAround >= typical * minAtrFraction) highs.push({ index: i, price: c.high });
    if (isLow && highestAround - c.low >= typical * minAtrFraction) lows.push({ index: i, price: c.low });
  }
  return { highs, lows };
}

/**
 * Market structure from the last two confirmed swing highs and lows. HH+HL = bullish, LH+LL =
 * bearish. Swings within `equalToleranceAtr` of each other are EQUAL (liquidity), not HH/LL.
 * A structure is void once price has closed beyond its latest protected swing (the last HL of a
 * bullish structure, the last LH of a bearish one): that is a structure break, so it is neutral.
 */
export function structure(candles: Candle[], equalToleranceAtr = DEFAULT_THRESHOLDS.equalToleranceAtr): { trend: Trend; label: string } {
  if (candles.length < 20) return { trend: "neutral", label: "insufficient data" };
  const { highs, lows } = swings(candles);
  if (highs.length < 2 || lows.length < 2) return { trend: "neutral", label: "not enough swings" };
  const [h1, h2] = highs.slice(-2) as [Pivot, Pivot];
  const [l1, l2] = lows.slice(-2) as [Pivot, Pivot];
  const tol = equalToleranceAtr * atrAt(candles, Math.max(h2.index, l2.index) + SPAN);
  const hh = h2.price > h1.price + tol;
  const lh = h2.price < h1.price - tol;
  const hl = l2.price > l1.price + tol;
  const ll = l2.price < l1.price - tol;
  const lastClose = candles[candles.length - 1]!.close;
  if (hh && hl) {
    if (lastClose < l2.price) return { trend: "neutral", label: "HH + HL, but the last HL was closed below (structure broken)" };
    return { trend: "bullish", label: "HH + HL" };
  }
  if (lh && ll) {
    if (lastClose > h2.price) return { trend: "neutral", label: "LH + LL, but the last LH was closed above (structure broken)" };
    return { trend: "bearish", label: "LH + LL" };
  }
  const high = hh ? "HH" : lh ? "LH" : "EQH";
  const low = hl ? "HL" : ll ? "LL" : "EQL";
  return { trend: "neutral", label: `${high} + ${low} (mixed)` };
}

function ema(candles: Candle[], period: number): number {
  const k = 2 / (period + 1);
  let value = candles[0]!.close;
  for (let i = 1; i < candles.length; i += 1) value = candles[i]!.close * k + value * (1 - k);
  return value;
}

/** Kaufman efficiency ratio of the last `window` closes: ~0 = chop, ~1 = straight trend. */
export function efficiencyRatio(candles: Candle[], window: number): number {
  const slice = candles.slice(-window);
  if (slice.length < 10) return 1;
  let path = 0;
  for (let i = 1; i < slice.length; i += 1) path += Math.abs(slice[i]!.close - slice[i - 1]!.close);
  return path > 0 ? Math.abs(slice[slice.length - 1]!.close - slice[0]!.close) / path : 0;
}

/** Current ATR relative to the median ATR sampled over the preceding ~100 candles. */
export function volatilityRatio(candles: Candle[]): { ratio: number; medianAtr: number } {
  const last = candles.length - 1;
  const samples: number[] = [];
  for (let end = last - 14; end >= 20 && samples.length < 12; end -= 8) samples.push(atrAt(candles, end));
  if (samples.length < 4) return { ratio: 1, medianAtr: atrAt(candles, last) };
  samples.sort((a, b) => a - b);
  const median = samples[Math.floor(samples.length / 2)]!;
  return { ratio: median > 0 ? atrAt(candles, last) / median : 1, medianAtr: median };
}

export interface Sweep {
  /** Index of the candle that closed back through the level (the sweep is "complete" here). */
  index: number;
  breachIndex: number;
  extremeIndex: number;
  level: number;
  extreme: number;
  pivotIndex: number;
  depthAtr: number;
}

/**
 * Most recent genuine liquidity sweep of a swing that existed BEFORE the breach:
 *  - only the FIRST breach of a swing can be a sweep (a level cannot be swept twice);
 *  - the swing must be at least `sweepMinLevelAge` candles old;
 *  - penetration between `sweepMinDepthAtr` (not a tick) and `sweepMaxDepthAtr` (not a breakdown);
 *  - a candle CLOSES back on the original side within 3 candles;
 *  - wick rejection on the extreme candle, or a strong directional reclaim candle;
 *  - the sweep must not have failed since (no later close beyond the sweep extreme).
 */
export function findSweep(c: Candle[], direction: TradeDirection, th: SmcThresholds = DEFAULT_THRESHOLDS): Sweep | null {
  const last = c.length - 1;
  const long = direction === "LONG";
  const { highs, lows } = swings(c, SPAN, th.swingAtrFraction);
  const pool = long ? lows : highs;
  let best: Sweep | null = null;
  for (const pivot of pool.slice(-10)) {
    const level = pivot.price;
    let breach = -1;
    for (let j = pivot.index + SPAN + 1; j <= last; j += 1) {
      const candle = c[j]!;
      if (long ? candle.low < level : candle.high > level) { breach = j; break; }
    }
    if (breach < 0 || breach - pivot.index < th.sweepMinLevelAge) continue;
    let reclaim = -1;
    let extreme = long ? Infinity : -Infinity;
    let extremeIndex = breach;
    for (let k = breach; k <= Math.min(last, breach + 2); k += 1) {
      const candle = c[k]!;
      if (long ? candle.low < extreme : candle.high > extreme) { extreme = long ? candle.low : candle.high; extremeIndex = k; }
      if (long ? candle.close > level : candle.close < level) { reclaim = k; break; }
    }
    if (reclaim < 0 || reclaim < last - th.sweepMaxAge) continue;
    const a = atrAt(c, breach);
    const depth = long ? level - extreme : extreme - level;
    if (!(a > 0) || depth < th.sweepMinDepthAtr * a || depth > th.sweepMaxDepthAtr * a) continue;
    const ex = c[extremeIndex]!;
    const exRange = ex.high - ex.low;
    const wick = long ? Math.min(ex.open, ex.close) - ex.low : ex.high - Math.max(ex.open, ex.close);
    const wickOk = exRange > 0 && wick / exRange >= th.sweepMinWickRatio;
    const rc = c[reclaim]!;
    const rcRange = rc.high - rc.low;
    const strongReclaim = rcRange > 0
      && (long ? rc.close > rc.open && (rc.close - rc.low) / rcRange >= 0.6 : rc.close < rc.open && (rc.high - rc.close) / rcRange >= 0.6);
    if (!wickOk && !strongReclaim) continue;
    let failed = false;
    for (let k = reclaim + 1; k <= last; k += 1) {
      if (long ? c[k]!.close < extreme : c[k]!.close > extreme) { failed = true; break; }
    }
    if (failed) continue;
    if (!best || reclaim > best.index) {
      best = { index: reclaim, breachIndex: breach, extremeIndex, level, extreme, pivotIndex: pivot.index, depthAtr: depth / a };
    }
  }
  return best;
}

export interface Break { kind: "BOS" | "CHoCH"; index: number; level: number; bodyAtr: number }
export type BreakResult = Break | { rejected: string } | null;

/**
 * Structure break after the sweep. The broken level is the latest confirmed swing (high for
 * LONG, low for SHORT) that formed BEFORE the sweep breach and is still intact (no close beyond
 * it since). The first candle that closes beyond it by `breakMarginAtr` ATR with real
 * displacement (directional, body >= `breakMinBodyAtr` ATR and >= `breakMinBodyRatio` of its
 * range) is the break. A break that is closed back through within `breakHoldCandles` candles is a
 * false breakout (inducement) and kills the setup. Later retracement into the order block is
 * normal and allowed; a close beyond the sweep extreme still invalidates via the sweep check.
 */
export function findBreak(
  c: Candle[],
  direction: TradeDirection,
  after: number,
  beforeIndex: number,
  priorTrend: Trend,
  th: SmcThresholds = DEFAULT_THRESHOLDS,
): BreakResult {
  const long = direction === "LONG";
  const last = c.length - 1;
  const { highs, lows } = swings(c, SPAN, th.swingAtrFraction);
  const pool = (long ? highs : lows).filter((p) => p.index < beforeIndex);
  const pivot = pool.at(-1);
  if (!pivot) return null;
  for (let k = pivot.index + 1; k <= after; k += 1) {
    if (long ? c[k]!.close > pivot.price : c[k]!.close < pivot.price) {
      return { rejected: `the structure level ${pivot.price} was already closed through before the sweep completed; stale structure.` };
    }
  }
  let weak = false;
  for (let e = after + 1; e <= Math.min(last, after + th.breakMaxLag); e += 1) {
    const x = c[e]!;
    const a = atrAt(c, e - 1);
    const beyond = long ? x.close - pivot.price : pivot.price - x.close;
    if (!(a > 0) || beyond < th.breakMarginAtr * a) continue;
    const body = Math.abs(x.close - x.open);
    const range = x.high - x.low;
    const directional = long ? x.close > x.open : x.close < x.open;
    if (!directional || body < th.breakMinBodyAtr * a || range <= 0 || body / range < th.breakMinBodyRatio) { weak = true; continue; }
    for (let k = e + 1; k <= Math.min(last, e + th.breakHoldCandles); k += 1) {
      if (long ? c[k]!.close < pivot.price : c[k]!.close > pivot.price) {
        return { rejected: `false breakout: the break of ${pivot.price} was closed back through; the level is not re-used.` };
      }
    }
    const reversal = long ? priorTrend === "bearish" : priorTrend === "bullish";
    return { kind: reversal ? "CHoCH" : "BOS", index: e, level: pivot.price, bodyAtr: body / a };
  }
  return weak ? { rejected: "the close beyond the structure level lacks displacement (weak body or wrong colour); not a genuine BOS/CHoCH." } : null;
}

export interface Block { index: number; low: number; high: number; displacementAtr: number }
export type BlockResult = Block | { rejected: string } | null;

/**
 * Order block = ORIGIN of the displacement that produced the break: starting at the sweep
 * extreme, find the first displacement candle (directional, strong body); the block is the last
 * opposing candle at or before it (back to the extreme). No opposing origin = no block. The
 * block must be a sensible size and the move away from it must extend >= `obMinDisplacementAtr`.
 */
export function findOrderBlock(
  c: Candle[],
  direction: TradeDirection,
  extremeIndex: number,
  event: number,
  th: SmcThresholds = DEFAULT_THRESHOLDS,
): BlockResult {
  const long = direction === "LONG";
  const a = atrAt(c, event);
  if (!(a > 0)) return null;
  let displacement = -1;
  for (let j = extremeIndex + 1; j <= event; j += 1) {
    const x = c[j]!;
    const body = Math.abs(x.close - x.open);
    const range = x.high - x.low;
    const directional = long ? x.close > x.open : x.close < x.open;
    if (directional && body >= th.breakMinBodyAtr * a && range > 0 && body / range >= 0.5) { displacement = j; break; }
  }
  if (displacement < 0) return null;
  let origin = -1;
  for (let i = displacement - 1; i >= Math.max(0, extremeIndex); i -= 1) {
    const x = c[i]!;
    if (long ? x.close < x.open : x.close > x.open) { origin = i; break; }
  }
  if (origin < 0) return null;
  const candle = c[origin]!;
  const height = candle.high - candle.low;
  if (height < th.obMinHeightAtr * a) return { rejected: `the order block origin candle is only ${(height / a).toFixed(2)} ATR tall (a doji is not an order block).` };
  if (height > th.obMaxHeightAtr * a) return { rejected: `the order block origin candle is ${(height / a).toFixed(1)} ATR tall; the zone is too wide to trade.` };
  let extension = 0;
  for (let k = displacement; k <= event; k += 1) {
    extension = Math.max(extension, long ? c[k]!.high - candle.high : candle.low - c[k]!.low);
  }
  if (extension < th.obMinDisplacementAtr * a) return { rejected: `displacement away from the order block is only ${(extension / a).toFixed(2)} ATR; no real impulse.` };
  return { index: origin, low: candle.low, high: candle.high, displacementAtr: extension / a };
}

function resolveRR(value: unknown): number {
  return Number.isFinite(value) && Number(value) > 0 ? Number(value) : 2;
}

const isRejected = <T extends object>(value: T | { rejected: string } | null): value is { rejected: string } =>
  value !== null && "rejected" in value;

export function analyzeSmc(
  symbol: string,
  fourHourInput: Candle[],
  oneHourInput: Candle[],
  setupInput: Candle[],
  options: SmcOptions = {},
): SmcResult {
  if (options.structureFilter === false && !options.forceDirection) {
    const long = analyzeSmc(symbol, fourHourInput, oneHourInput, setupInput, { ...options, forceDirection: "LONG" });
    if (long.status === "accepted") return long;
    const short = analyzeSmc(symbol, fourHourInput, oneHourInput, setupInput, { ...options, forceDirection: "SHORT" });
    return short.status === "accepted" ? short : long;
  }
  const th: SmcThresholds = {
    ...DEFAULT_THRESHOLDS,
    ...(options.thresholds ?? {}),
    ...(options.maxChaseAtr !== undefined ? { maxChaseAtr: options.maxChaseAtr } : {}),
  };
  const dirTf = (options.directionTimeframe ?? "4h").toUpperCase();
  const confTf = (options.confirmationTimeframe ?? "1h").toUpperCase();
  const setupTf = (options.setupTimeframe ?? "15m").toUpperCase();
  const needStructure = options.structureFilter !== false;
  const needBlock = options.orderBlockFilter !== false;
  const needSweep = options.liquiditySweepFilter !== false;
  const four = fourHourInput.filter((x) => x.closed);
  const one = oneHourInput.filter((x) => x.closed);
  const c = setupInput.filter((x) => x.closed);
  const reasons: string[] = [];
  const confirmations: string[] = [];
  const timeframe = `${dirTf} / ${confTf} / ${setupTf}`;
  const rr = resolveRR(options.takeProfitRR);
  const lastClose = c.at(-1)?.close ?? four.at(-1)?.close ?? 0;
  const reject = (direction: TradeDirection, message: string): SmcResult => {
    reasons.push(`Rejected: ${message}`);
    return { symbol, direction, status: "rejected", entry: lastClose, stopLoss: lastClose, takeProfit: null, timeframe, confirmations, reasons };
  };

  // ---- A. 4H direction ---------------------------------------------------------------
  let direction: TradeDirection = options.forceDirection ?? "LONG";
  if (needStructure) {
    if (four.length < 30) return reject(direction, `only ${four.length} closed ${dirTf} candles are available; 30 are required for structure analysis.`);
    const h4 = structure(four, th.equalToleranceAtr);
    if (h4.trend === "neutral") return reject(direction, `${dirTf} market structure is unclear (${h4.label}); no trade against unclear direction.`);
    direction = h4.trend === "bullish" ? "LONG" : "SHORT";
    confirmations.push(`${dirTf} market structure is ${h4.trend} (${h4.label}).`);

    // ---- B. 1H confirmation (mandatory) ----------------------------------------------
    if (one.length < 30) return reject(direction, `only ${one.length} closed ${confTf} candles are available; ${confTf} confirmation is mandatory (30 required).`);
    const h1 = structure(one, th.equalToleranceAtr);
    const want: Trend = direction === "LONG" ? "bullish" : "bearish";
    if (h1.trend !== "neutral" && h1.trend !== want) {
      return reject(direction, `${confTf} structure is ${h1.trend} (${h1.label}) and contradicts the ${dirTf} ${want} direction.`);
    }
    if (h1.trend === want) {
      confirmations.push(`${confTf} structure confirms the ${direction.toLowerCase()} direction (${h1.label}).`);
    } else {
      const mean = ema(one, 21);
      const side = one.at(-1)!.close;
      const ok = direction === "LONG" ? side > mean : side < mean;
      if (!ok) return reject(direction, `${confTf} structure is mixed (${h1.label}) and price is on the wrong side of the ${confTf} EMA21; confirmation missing.`);
      confirmations.push(`${confTf} structure is mixed (${h1.label}) but price holds the right side of the ${confTf} EMA21.`);
    }
  } else {
    reasons.push("Context: HTF structure filter is disabled; direction follows the setup-timeframe break.");
  }

  if (c.length < 60) return reject(direction, `only ${c.length} closed ${setupTf} candles are available; 60 are required.`);
  const last = c.length - 1;
  const typical = atr(c);
  if (!(typical > 0)) return reject(direction, `${setupTf} volatility could not be measured.`);

  // ---- Market-condition gate: chop and abnormal volatility ------------------------------
  if (options.marketConditionFilter !== false) {
    if (one.length >= Math.min(th.chopWindow, 30)) {
      const er = efficiencyRatio(one, th.chopWindow);
      if (er < th.minEfficiency) {
        return reject(direction, `choppy market: ${confTf} efficiency ratio ${er.toFixed(3)} is below ${th.minEfficiency}; no clean directional movement.`);
      }
    }
    const vol = volatilityRatio(c);
    if (vol.ratio > th.maxVolatilityRatio) {
      return reject(direction, `abnormal volatility: ${setupTf} ATR is ${vol.ratio.toFixed(2)}x its recent median (limit ${th.maxVolatilityRatio}x).`);
    }
    if (vol.medianAtr > 0) {
      for (let k = Math.max(0, last - 2); k <= last; k += 1) {
        if ((c[k]!.high - c[k]!.low) / vol.medianAtr > th.maxSpikeAtr) {
          return reject(direction, `a ${setupTf} spike candle of ${((c[k]!.high - c[k]!.low) / vol.medianAtr).toFixed(1)}x normal range printed in the last 3 candles; waiting for volatility to normalise.`);
        }
      }
    }
  }

  // ---- C. Liquidity sweep ------------------------------------------------------------
  const sweep = findSweep(c, direction, th);
  if (sweep) {
    confirmations.push(`${setupTf} ${direction === "LONG" ? "sell-side" : "buy-side"} liquidity sweep: wick through ${sweep.level} (${sweep.depthAtr.toFixed(2)} ATR deep) and a candle closed back through it.`);
  } else if (needSweep) {
    return reject(direction, `no genuine closed-candle ${direction === "LONG" ? "sell-side" : "buy-side"} liquidity sweep in the last ${th.sweepMaxAge} ${setupTf} candles (needs a pre-existing swing, real depth, rejection, and no later failure).`);
  }

  // ---- D. BOS / CHoCH AFTER the sweep ------------------------------------------------
  const anchor = sweep ? sweep.index : Math.max(SPAN + 1, last - 25);
  const before = sweep ? sweep.breachIndex : anchor;
  const priorTrend = structure(c.slice(0, before), th.equalToleranceAtr).trend;
  const broke = findBreak(c, direction, anchor, before, priorTrend, th);
  if (isRejected(broke)) return reject(direction, broke.rejected);
  if (!broke) return reject(direction, `no ${direction === "LONG" ? "bullish" : "bearish"} BOS/CHoCH closed after the sweep.`);
  const event = broke;
  if (event.index < last - th.breakMaxAge) return reject(direction, `the ${event.kind} is ${last - event.index} candles old; outdated structure break.`);
  confirmations.push(`${setupTf} ${event.kind} confirmed after the sweep (displacement close beyond ${event.level}, body ${event.bodyAtr.toFixed(2)} ATR).`);

  // ---- E. Order block, mitigation and retest -----------------------------------------
  let extremeIndex: number;
  if (sweep) {
    extremeIndex = sweep.extremeIndex;
  } else {
    extremeIndex = Math.max(0, event.index - 12);
    for (let i = extremeIndex; i < event.index; i += 1) {
      if (direction === "LONG" ? c[i]!.low < c[extremeIndex]!.low : c[i]!.high > c[extremeIndex]!.high) extremeIndex = i;
    }
  }
  const found = findOrderBlock(c, direction, extremeIndex, event.index, th);
  if (isRejected(found)) return reject(direction, found.rejected);
  const block = found;
  let entryIndexRetest = -1;
  let signalCandle = c[last]!;
  if (block) {
    for (let i = block.index + 1; i <= last; i += 1) {
      if (direction === "LONG" ? c[i]!.close < block.low : c[i]!.close > block.high) {
        return reject(direction, `the order block (${block.low}-${block.high}) was invalidated by a close through it.`);
      }
    }
    for (let i = event.index + 1; i <= last; i += 1) {
      if (direction === "LONG" ? c[i]!.low <= block.high : c[i]!.high >= block.low) { entryIndexRetest = i; break; }
    }
    if (entryIndexRetest < 0) return reject(direction, "price has not returned to the order block yet.");
    if (entryIndexRetest === last) return reject(direction, "order block is being retested; waiting for the confirmation candle to close.");
    if (last - entryIndexRetest > th.retestWindow) return reject(direction, `the order block was first retested ${last - entryIndexRetest} candles ago; it is mitigated or the entry is stale.`);
    const retest = c[entryIndexRetest]!;
    signalCandle = c[last]!;
    const mid = (block.low + block.high) / 2;
    const directional = direction === "LONG" ? signalCandle.close > signalCandle.open : signalCandle.close < signalCandle.open;
    const holds = direction === "LONG" ? signalCandle.close >= mid : signalCandle.close <= mid;
    if (!directional || !holds) return reject(direction, `the last closed ${setupTf} candle (after the retest) does not confirm the ${direction.toLowerCase()} entry.`);
    if (direction === "LONG" ? retest.close < block.low : retest.close > block.high) {
      return reject(direction, "the retest candle closed through the order block.");
    }
    confirmations.push(`Valid unmitigated ${setupTf} order block ${block.low}-${block.high} (origin of the displacement, ${block.displacementAtr.toFixed(2)} ATR impulse); retested once and confirmed by a later closed candle.`);
  } else if (needBlock) {
    return reject(direction, `no valid order block: no opposing origin candle before the ${event.kind} displacement.`);
  } else if (event.index < last - 3) {
    return reject(direction, "the structure break is no longer fresh and no order block is required to wait for.");
  }

  // ---- F. Entry, risk, "moved too far", "already near the stop" ----------------------
  const entry = signalCandle.close;
  const pad = Math.max(typical * 0.1, entry * 0.0005);
  const structuralLow = block ? block.low : (sweep ? sweep.extreme : c.slice(-10).reduce((m, x) => Math.min(m, x.low), Infinity));
  const structuralHigh = block ? block.high : (sweep ? sweep.extreme : c.slice(-10).reduce((m, x) => Math.max(m, x.high), -Infinity));
  const stopLoss = direction === "LONG"
    ? Math.min(structuralLow, sweep ? sweep.extreme : structuralLow) - pad
    : Math.max(structuralHigh, sweep ? sweep.extreme : structuralHigh) + pad;
  const risk = Math.abs(entry - stopLoss);
  const riskPct = (risk / entry) * 100;
  if (direction === "LONG" ? stopLoss >= entry : stopLoss <= entry) return reject(direction, "stop loss is not on the protective side of the entry.");
  for (let i = event.index + 1; i <= last; i += 1) {
    if (direction === "LONG" ? c[i]!.low <= stopLoss : c[i]!.high >= stopLoss) {
      return reject(direction, "price already traded through the stop level after the setup formed; the setup is invalid.");
    }
  }
  if (riskPct < (options.minRiskPct ?? 0.1)) return reject(direction, `risk distance ${riskPct.toFixed(3)}% is too small to be tradable after fees and slippage.`);
  if (risk < typical * th.minRiskAtr) return reject(direction, `stop distance is only ${(risk / typical).toFixed(2)} ATR: price is already sitting on the stop, normal noise would hit it.`);
  if (riskPct > (options.maxRiskPct ?? 3)) return reject(direction, `risk distance ${riskPct.toFixed(2)}% is excessive; the entry is too far from structure.`);
  if (block) {
    const beyond = direction === "LONG" ? entry - block.high : block.low - entry;
    if (beyond > typical * th.maxChaseAtr) return reject(direction, "price already moved too far from the order block before confirmation.");
  }
  if (Number.isFinite(options.livePrice) && Number(options.livePrice) > 0) {
    const live = Number(options.livePrice);
    const drift = Math.abs(live - entry);
    if (drift > risk * (options.maxDriftR ?? 0.35)) return reject(direction, `live price is ${(drift / risk).toFixed(2)}R away from the confirmation close; entering now would chase the move.`);
  }

  const takeProfit = direction === "LONG" ? entry + risk * rr : entry - risk * rr;
  reasons.push("Accepted: all mandatory SMC conditions passed on closed candles.");
  return {
    symbol,
    direction,
    status: "accepted",
    entry,
    stopLoss,
    takeProfit,
    timeframe,
    confirmations,
    reasons,
    setupKey: [symbol, direction, sweep ? c[sweep.index]!.openTime : "x", c[event.index]!.openTime].join(":"),
    signalTime: signalCandle.openTime,
  };
}
