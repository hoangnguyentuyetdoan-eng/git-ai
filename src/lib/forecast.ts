import { ForecastPoint, ForecastResult, HistoricalPrice } from './constants';

/**
 * ====================================================
 * Crypto Price Forecast Engine
 * ====================================================
 *
 * Uses a combination of:
 * 1. Exponential Moving Average (EMA) for trend detection
 * 2. Linear Regression for baseline forecast
 * 3. Volatility-based confidence bands
 *
 * This is a placeholder model. For production, replace with
 * a trained LSTM / Transformer model served via TensorFlow.js
 * or a backend inference API.
 * ====================================================
 */

/**
 * Compute Exponential Moving Average
 */
function computeEMA(prices: number[], period: number): number[] {
  const k = 2 / (period + 1);
  const ema: number[] = [prices[0]];

  for (let i = 1; i < prices.length; i++) {
    ema.push(prices[i] * k + ema[i - 1] * (1 - k));
  }

  return ema;
}

/**
 * Simple Linear Regression
 * Returns slope (m) and intercept (b) where y = mx + b
 */
function linearRegression(values: number[]): { slope: number; intercept: number; r2: number } {
  const n = values.length;
  let sumX = 0, sumY = 0, sumXY = 0, sumX2 = 0, sumY2 = 0;

  for (let i = 0; i < n; i++) {
    sumX += i;
    sumY += values[i];
    sumXY += i * values[i];
    sumX2 += i * i;
    sumY2 += values[i] * values[i];
  }

  const slope = (n * sumXY - sumX * sumY) / (n * sumX2 - sumX * sumX);
  const intercept = (sumY - slope * sumX) / n;

  // R-squared for confidence
  const ssRes = values.reduce((sum, y, i) => {
    const pred = slope * i + intercept;
    return sum + (y - pred) ** 2;
  }, 0);
  const ssTot = values.reduce((sum, y) => {
    return sum + (y - sumY / n) ** 2;
  }, 0);
  const r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;

  return { slope, intercept, r2 };
}

/**
 * Compute standard deviation of an array
 */
function stdDev(arr: number[]): number {
  const mean = arr.reduce((s, v) => s + v, 0) / arr.length;
  const variance = arr.reduce((s, v) => s + (v - mean) ** 2, 0) / arr.length;
  return Math.sqrt(variance);
}

/**
 * Generate price forecasts for a given coin.
 *
 * @param coinId     CoinGecko coin ID
 * @param history    Array of historical price points
 * @param horizons   Array of forecast horizons in hours [1, 4, 8, 24]
 */
export function generateForecast(
  coinId: string,
  history: HistoricalPrice[],
  horizons: number[] = [1, 4, 8, 24]
): ForecastResult {
  if (history.length < 10) {
    // Not enough data – return flat forecast
    const lastPrice = history[history.length - 1]?.price || 0;
    return {
      coinId,
      currentPrice: lastPrice,
      forecasts: horizons.map((h) => ({
        timestamp: Date.now() + h * 3600_000,
        price: lastPrice,
        lower: lastPrice * 0.98,
        upper: lastPrice * 1.02,
      })),
      trend: 'neutral',
      confidence: 0,
      modelName: 'Insufficient Data',
    };
  }

  const prices = history.map((h) => h.price);
  const currentPrice = prices[prices.length - 1];

  // Compute EMAs
  const ema12 = computeEMA(prices, 12);
  const ema26 = computeEMA(prices, 26);

  // MACD-like trend signal
  const latestEma12 = ema12[ema12.length - 1];
  const latestEma26 = ema26[ema26.length - 1];
  const trendSignal = (latestEma12 - latestEma26) / latestEma26;

  // Linear regression on recent data (last 48 points for hourly data)
  const recentPrices = prices.slice(-Math.min(48, prices.length));
  const { slope, intercept, r2 } = linearRegression(recentPrices);

  // Volatility (standard deviation of recent returns)
  const returns: number[] = [];
  for (let i = 1; i < recentPrices.length; i++) {
    returns.push((recentPrices[i] - recentPrices[i - 1]) / recentPrices[i - 1]);
  }
  const volatility = stdDev(returns);

  // Compute time interval between data points (in hours)
  const avgInterval =
    history.length > 1
      ? (history[history.length - 1].timestamp - history[0].timestamp) /
        (history.length - 1) /
        3600_000
      : 1;

  // Generate forecast points
  const lastIdx = recentPrices.length - 1;
  const forecasts: ForecastPoint[] = horizons.map((hours) => {
    const stepsAhead = hours / Math.max(avgInterval, 0.1);

    // Linear regression prediction
    const lrPred = slope * (lastIdx + stepsAhead) + intercept;

    // EMA trend adjustment: blend LR prediction with trend momentum
    const trendAdjustment = currentPrice * trendSignal * (hours / 24) * 0.3;
    const predicted = lrPred + trendAdjustment;

    // Mean-reversion: pull extreme predictions back toward current price
    const maxDeviation = currentPrice * volatility * Math.sqrt(hours) * 3;
    const clampedPred = Math.max(
      currentPrice - maxDeviation,
      Math.min(currentPrice + maxDeviation, predicted)
    );

    // Confidence bands based on volatility
    const bandWidth = currentPrice * volatility * Math.sqrt(hours) * 1.5;

    return {
      timestamp: Date.now() + hours * 3600_000,
      price: Math.max(0, clampedPred),
      lower: Math.max(0, clampedPred - bandWidth),
      upper: clampedPred + bandWidth,
    };
  });

  // Determine trend
  const shortTermTrend = (forecasts[0].price ?? 0) > currentPrice ? 1 : -1;
  const longTermTrend =
    (forecasts[forecasts.length - 1].price ?? 0) > currentPrice ? 1 : -1;

  let trend: 'bullish' | 'bearish' | 'neutral' = 'neutral';
  if (shortTermTrend + longTermTrend >= 1) trend = 'bullish';
  else if (shortTermTrend + longTermTrend <= -1) trend = 'bearish';

  // Confidence score (0-100) based on R² and volatility
  const confidence = Math.max(0, Math.min(100, r2 * 80 + (1 - volatility * 10) * 20));

  return {
    coinId,
    currentPrice,
    forecasts,
    trend,
    confidence: Math.round(confidence),
    modelName: 'EMA+LR Ensemble v1',
  };
}

/**
 * Quick forecast for sparkline data (used on dashboard cards).
 * Takes sparkline prices (usually 7-day hourly) and returns
 * short-term forecasts (1h, 4h, 24h).
 */
export function quickForecast(
  coinId: string,
  sparklinePrices: number[],
  currentPrice: number
): ForecastResult {
  const history: HistoricalPrice[] = sparklinePrices.map((price, i) => ({
    timestamp: Date.now() - (sparklinePrices.length - i) * 3600_000,
    price,
  }));

  return generateForecast(coinId, history, [1, 4, 24]);
}
