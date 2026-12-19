import { analyzeSmc, atr, type SmcOptions } from "./smc";
import { computePerformance, type ClosedTradeRow, type PerformanceStats } from "./performance-math";
import type { Candle } from "./types";

/**
 * Pure, deterministic backtester. It drives the SAME analyzeSmc() the live scanner uses.
 * No look-ahead: at 15m candle i the strategy only sees candles whose closeTime <= candle i's
 * closeTime; the trade is entered at the OPEN of candle i+1 with adverse slippage and taker fees.
 * Nothing here is tuned on the data; the in-sample/out-of-sample split is a plain time split.
 */

export interface BacktestOptions {
  riskPct: number;
  startEquity: number;
  leverage: number;
  takerFeePct: number;
  slippagePct: number;
  /** Funding rate per 8h in percent, used for every funding time not present in `funding` (positive: longs pay). */
  fundingRatePer8hPct: number;
  /** Real historical funding events (time in ms, rate as a fraction), when available. */
  funding?: Array<{ time: number; rate: number }>;
  takeProfitRR: number;
  breakEvenR: number;
  lockR: number;
  maxDriftR: number;
  inSampleFraction: number;
  warmupCandles: number;
  smc: SmcOptions;
}

export const DEFAULT_BACKTEST: BacktestOptions = {
  riskPct: 1, startEquity: 1000, leverage: 10,
  takerFeePct: 0.04, slippagePct: 0.02, fundingRatePer8hPct: 0.01,
  takeProfitRR: 2, breakEvenR: 1, lockR: 1.5, maxDriftR: 0.35,
  inSampleFraction: 0.7, warmupCandles: 200, smc: {},
};

export type ExitReason = "TP" | "SL" | "BE" | "LOCK" | "END";
export type Regime = "trending" | "ranging" | "volatile";

export interface BacktestTrade {
  symbol: string;
  direction: "LONG" | "SHORT";
  setupKey: string;
  entryTime: number;
  exitTime: number;
  entry: number;
  stop: number;
  takeProfit: number;
  exit: number;
  exitReason: ExitReason;
  quantity: number;
  gross: number;
  fees: number;
  /** Funding paid (positive) or received (negative) while the position was open. */
  funding: number;
  pnl: number;
  rMultiple: number;
  bars: number;
  regime: Regime;
  sample: "in" | "out";
}

export interface SimulatedExit {
  exitIndex: number;
  exit: number;
  reason: ExitReason;
}

/** Aggregates closed 15m (or any finer) candles into a coarser UTC-aligned timeframe. */
export function aggregate(candles: Candle[], intervalMs: number): Candle[] {
  const out: Candle[] = [];
  let current: Candle | null = null;
  let bucketStart = -1;
  let parts = 0;
  const expected = candles.length > 1 ? Math.round(intervalMs / (candles[1].openTime - candles[0].openTime)) : 0;
  for (const c of candles) {
    const start = Math.floor(c.openTime / intervalMs) * intervalMs;
    if (start !== bucketStart) {
      if (current && parts === expected) out.push(current);
      bucketStart = start;
      parts = 0;
      current = { openTime: start, open: c.open, high: c.high, low: c.low, close: c.close, volume: 0, closeTime: start + intervalMs - 1, closed: true };
    }
    if (!current) continue;
    current.high = Math.max(current.high, c.high);
    current.low = Math.min(current.low, c.low);
    current.close = c.close;
    current.volume += c.volume;
    parts += 1;
  }
  if (current && parts === expected) out.push(current);
  return out;
}

/**
 * Walks forward from `startIndex` (the entry candle: entry happened at its open) and returns
 * the exit. Rules, all conservative:
 *  - SL and TP in the same candle -> SL (the order inside a candle is unknown).
 *  - A gap beyond the stop fills at the open (worse than the stop), a gap beyond the TP at the TP.
 *  - Break Even (TP1 milestone) and the TP2 lock move the stop only AFTER the candle that
 *    reached them, so they can never act inside the candle that triggered them.
 */
export function simulateTrade(
  candles: Candle[],
  startIndex: number,
  direction: "LONG" | "SHORT",
  entry: number,
  stop: number,
  takeProfit: number,
  options: Pick<BacktestOptions, "breakEvenR" | "lockR">,
): SimulatedExit {
  const long = direction === "LONG";
  const risk = Math.abs(entry - stop);
  let sl = stop;
  let stage: 0 | 1 | 2 = 0;
  for (let k = startIndex; k < candles.length; k += 1) {
    const c = candles[k];
    const slHit = long ? c.low <= sl : c.high >= sl;
    const tpHit = long ? c.high >= takeProfit : c.low <= takeProfit;
    if (slHit) {
      const gap = long ? Math.min(c.open, sl) : Math.max(c.open, sl);
      return { exitIndex: k, exit: k > startIndex ? gap : sl, reason: stage === 0 ? "SL" : stage === 1 ? "BE" : "LOCK" };
    }
    if (tpHit) return { exitIndex: k, exit: takeProfit, reason: "TP" };
    const favorable = long ? c.high - entry : entry - c.low;
    if (stage < 1 && favorable >= risk * options.breakEvenR) { sl = entry; stage = 1; }
    if (stage < 2 && favorable >= risk * options.lockR) {
      sl = long ? entry + risk * options.breakEvenR : entry - risk * options.breakEvenR;
      stage = 2;
    }
  }
  const last = candles.length - 1;
  return { exitIndex: last, exit: candles[last].close, reason: "END" };
}

const FUNDING_MS = 8 * 3_600_000;

/**
 * Funding paid (positive) or received (negative) by a position held through candles
 * [fromIndex..toIndex]: settles at 00:00/08:00/16:00 UTC on the mark price (approximated by the
 * open of the candle starting at that instant). Longs pay a positive rate, shorts receive it.
 */
export function fundingCost(
  candles: Candle[],
  fromIndex: number,
  toIndex: number,
  long: boolean,
  quantity: number,
  rates: Map<number, number>,
  defaultRate: number,
): number {
  let total = 0;
  for (let k = Math.max(0, fromIndex); k <= toIndex && k < candles.length; k += 1) {
    const at = candles[k]!;
    if (at.openTime % FUNDING_MS !== 0) continue;
    total += (long ? 1 : -1) * (rates.get(at.openTime) ?? defaultRate) * quantity * at.open;
  }
  return total;
}

/** Market regime from closed 1H candles only: volatile / trending / ranging. */
export function regimeAt(h1: Candle[]): Regime {
  const window = h1.slice(-100);
  if (window.length < 30) return "ranging";
  const now = atr(window, 14);
  const earlier = atr(window.slice(0, -14), 14);
  if (earlier > 0 && now / earlier > 1.3) return "volatile";
  let path = 0;
  for (let i = 1; i < window.length; i += 1) path += Math.abs(window[i].close - window[i - 1].close);
  const efficiency = path > 0 ? Math.abs(window[window.length - 1].close - window[0].close) / path : 0;
  return efficiency >= 0.12 ? "trending" : "ranging";
}

export interface BacktestResult {
  symbol: string;
  trades: BacktestTrade[];
  candles: number;
  from: number;
  to: number;
  splitTime: number;
  endingEquity: number;
  skipped: { chased: number; stopCrossed: number; duplicateSetup: number };
  /** Why candles were rejected (reason text with numbers masked), most frequent first: shows which gate removes setups. */
  rejections: Array<{ reason: string; count: number }>;
}

export function runBacktest(
  symbol: string,
  m15: Candle[],
  partial: Partial<BacktestOptions> = {},
): BacktestResult {
  const options: BacktestOptions = { ...DEFAULT_BACKTEST, ...partial };
  const candles = m15.filter((c) => c.closed !== false);
  const h1All = aggregate(candles, 3_600_000);
  const h4All = aggregate(candles, 14_400_000);
  const splitTime = candles.length
    ? candles[Math.min(candles.length - 1, Math.floor(candles.length * options.inSampleFraction))].openTime
    : 0;
  const trades: BacktestTrade[] = [];
  const seen = new Set<string>();
  const skipped = { chased: 0, stopCrossed: 0, duplicateSetup: 0 };
  const slip = options.slippagePct / 100;
  const fee = options.takerFeePct / 100;
  const rejectionCounts = new Map<string, number>();
  const fundingByTime = new Map((options.funding ?? []).map((f) => [f.time, f.rate]));
  let equity = options.startEquity;
  let h1End = 0;
  let h4End = 0;

  let i = Math.max(options.warmupCandles, 50);
  while (i < candles.length - 1) {
    const now = candles[i];
    while (h1End < h1All.length && h1All[h1End].closeTime <= now.closeTime) h1End += 1;
    while (h4End < h4All.length && h4All[h4End].closeTime <= now.closeTime) h4End += 1;
    const result = analyzeSmc(
      symbol,
      h4All.slice(Math.max(0, h4End - 150), h4End),
      h1All.slice(Math.max(0, h1End - 150), h1End),
      candles.slice(Math.max(0, i - 199), i + 1),
      { ...options.smc, takeProfitRR: options.takeProfitRR, maxDriftR: options.maxDriftR },
    );
    if (result.status !== "accepted" || !result.setupKey) {
      const why = (result.reasons.at(-1) ?? "unknown").replace(/^Rejected: /, "").replace(/-?\d+(\.\d+)?/g, "#");
      rejectionCounts.set(why, (rejectionCounts.get(why) ?? 0) + 1);
      i += 1;
      continue;
    }
    if (seen.has(result.setupKey)) { skipped.duplicateSetup += 1; i += 1; continue; }
    seen.add(result.setupKey);

    const long = result.direction === "LONG";
    const next = candles[i + 1];
    const entry = next.open * (long ? 1 + slip : 1 - slip);
    const stop = result.stopLoss;
    if (long ? entry <= stop : entry >= stop) { skipped.stopCrossed += 1; i += 1; continue; }
    const planned = Math.abs(result.entry - stop);
    const chase = long ? entry - result.entry : result.entry - entry;
    if (chase > planned * options.maxDriftR) { skipped.chased += 1; i += 1; continue; }

    const risk = Math.abs(entry - stop);
    const takeProfit = long ? entry + risk * options.takeProfitRR : entry - risk * options.takeProfitRR;
    const exit = simulateTrade(candles, i + 1, result.direction, entry, stop, takeProfit, options);
    // Every exit is a market order: adverse slippage, except a TP fill which is taken at its trigger.
    const exitPrice = exit.reason === "TP" || exit.reason === "END"
      ? exit.exit
      : exit.exit * (long ? 1 - slip : 1 + slip);
    const riskAmount = (equity * options.riskPct) / 100;
    const quantity = Math.min(riskAmount / risk, (equity * options.leverage) / entry);
    const gross = (long ? exitPrice - entry : entry - exitPrice) * quantity;
    const fees = fee * (entry + exitPrice) * quantity;
    const funding = fundingCost(candles, i + 2, exit.exitIndex, long, quantity, fundingByTime, options.fundingRatePer8hPct / 100);
    const pnl = gross - fees - funding;
    equity += pnl;
    trades.push({
      symbol, direction: result.direction, setupKey: result.setupKey,
      entryTime: next.openTime, exitTime: candles[exit.exitIndex].closeTime,
      entry, stop, takeProfit, exit: exitPrice, exitReason: exit.reason,
      quantity, gross, fees, funding, pnl, rMultiple: riskAmount > 0 ? pnl / riskAmount : 0,
      bars: exit.exitIndex - i, regime: regimeAt(h1All.slice(Math.max(0, h1End - 100), h1End)),
      sample: next.openTime < splitTime ? "in" : "out",
    });
    i = Math.max(i + 1, exit.exitIndex);
  }
  return {
    symbol, trades, candles: candles.length,
    from: candles[0]?.openTime ?? 0, to: candles[candles.length - 1]?.closeTime ?? 0,
    splitTime, endingEquity: equity, skipped,
    rejections: [...rejectionCounts].map(([reason, count]) => ({ reason, count })).sort((a, b) => b.count - a.count),
  };
}

export function tradesToRows(trades: BacktestTrade[]): ClosedTradeRow[] {
  return trades.map((t, id) => ({
    id, symbol: t.symbol, direction: t.direction, pnl: t.pnl, fees: t.fees,
    closed_at: new Date(t.exitTime).toISOString(), pnl_confirmed: 1,
  }));
}

export interface BacktestReport {
  total: PerformanceStats;
  inSample: PerformanceStats;
  outOfSample: PerformanceStats;
  byRegime: Record<Regime, PerformanceStats>;
  /** LONG and SHORT measured separately inside each market regime. */
  byDirectionRegime: Record<"LONG" | "SHORT", Record<Regime, PerformanceStats>>;
  exitsByDirection: Record<"LONG" | "SHORT", Record<ExitReason, number>>;
  fundingTotal: number;
  exits: Record<ExitReason, number>;
  tradeTarget: number;
  meetsTradeTarget: boolean;
  /** Plain-language caveats that must accompany any figure from this report. */
  notes: string[];
}

export function buildReport(
  trades: BacktestTrade[],
  startEquity: number,
  target = 200,
): BacktestReport {
  const ordered = [...trades].sort((a, b) => a.exitTime - b.exitTime);
  const stats = (list: BacktestTrade[]) => computePerformance(tradesToRows(list), { startingEquity: startEquity });
  const exits: Record<ExitReason, number> = { TP: 0, SL: 0, BE: 0, LOCK: 0, END: 0 };
  const exitsByDirection = {
    LONG: { TP: 0, SL: 0, BE: 0, LOCK: 0, END: 0 } as Record<ExitReason, number>,
    SHORT: { TP: 0, SL: 0, BE: 0, LOCK: 0, END: 0 } as Record<ExitReason, number>,
  };
  for (const t of ordered) { exits[t.exitReason] += 1; exitsByDirection[t.direction][t.exitReason] += 1; }
  const regimes: Regime[] = ["trending", "ranging", "volatile"];
  const sideRegime = (side: "LONG" | "SHORT") => Object.fromEntries(
    regimes.map((r) => [r, stats(ordered.filter((t) => t.direction === side && t.regime === r))]),
  ) as Record<Regime, PerformanceStats>;
  const notes = [
    "Measured on the supplied candles only; past results do not predict future results and nothing here is a profit guarantee.",
    "Fees, slippage and (unless real funding history was supplied) funding are modelled assumptions, not exchange fills.",
    "SL/TP inside one candle are resolved pessimistically (stop first). Real fills can differ.",
    "No parameter was tuned on this data; in-sample/out-of-sample is a plain chronological split of the same history.",
  ];
  if (ordered.length < target) notes.push(`Only ${ordered.length} trades: below the ${target}-trade target, so the statistics are not reliable. More history or more symbols are needed.`);
  return {
    total: stats(ordered),
    inSample: stats(ordered.filter((t) => t.sample === "in")),
    outOfSample: stats(ordered.filter((t) => t.sample === "out")),
    byRegime: {
      trending: stats(ordered.filter((t) => t.regime === "trending")),
      ranging: stats(ordered.filter((t) => t.regime === "ranging")),
      volatile: stats(ordered.filter((t) => t.regime === "volatile")),
    },
    byDirectionRegime: { LONG: sideRegime("LONG"), SHORT: sideRegime("SHORT") },
    exitsByDirection,
    fundingTotal: ordered.reduce((sum, t) => sum + t.funding, 0),
    exits, tradeTarget: target, meetsTradeTarget: ordered.length >= target, notes,
  };
}
