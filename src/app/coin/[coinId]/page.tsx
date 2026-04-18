'use client';

import { useEffect, useState, useCallback } from 'react';
import { useParams, useRouter } from 'next/navigation';
import ForecastChart from '@/components/ForecastChart';
import { formatPrice, formatChange, formatCompact } from '@/lib/api';
import { PROTOCOLS, HistoricalPrice } from '@/lib/constants';

interface ForecastItem {
  day?: number;
  label?: string;
  predicted_price?: number;
  change_percent?: number;
  direction?: string;
  // Legacy format support
  timestamp?: number;
  price?: number;
  lower?: number;
  upper?: number;
}

interface DetailData {
  coinId: string;
  currentPrice: number;
  forecasts: ForecastItem[];
  trend: string;
  confidence: number;
  modelName: string;
  history: HistoricalPrice[];
  evaluation?: {
    MSE?: number;
    RMSE?: number;
    MAE?: number;
    MAPE?: number;
    R2_Score?: number;
  };
}

interface CoinMarketData {
  id: string;
  name: string;
  symbol: string;
  image: string;
  current_price: number;
  price_change_percentage_24h: number;
  market_cap: number;
  market_cap_rank: number;
  total_volume: number;
  high_24h: number;
  low_24h: number;
  circulating_supply: number;
  color: string;
}

// Map time range labels to API days parameter
const TIME_RANGE_TO_DAYS: Record<string, number> = {
  '24h': 1,
  '7d': 7,
  '30d': 30,
};

export default function CoinDetailPage() {
  const params = useParams();
  const router = useRouter();
  const coinId = params.coinId as string;

  const [marketData, setMarketData] = useState<CoinMarketData | null>(null);
  const [forecastData, setForecastData] = useState<DetailData | null>(null);
  const [loading, setLoading] = useState(true);
  const [chartLoading, setChartLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [source, setSource] = useState<string>('');
  const [timeRange, setTimeRange] = useState<string>('7d');

  const protocol = PROTOCOLS.find((p) => p.id === coinId);

  // Fetch chart data for a specific time range (history + forecasts)
  const fetchChartHistory = useCallback(async (range: string) => {
    const days = TIME_RANGE_TO_DAYS[range] || 7;
    try {
      const res = await fetch(`/api/forecast?coinId=${coinId}&days=${days}`);
      const json = await res.json();
      if (json.success && json.data) {
        setForecastData((prev) => {
          if (prev) {
            return {
              ...prev,
              // Update history AND reset forecasts for the new range
              // Without this, old 7-day forecast corrupts 24H view
              history: json.data.history || [],
              forecasts: json.data.forecasts || prev.forecasts,
            };
          }
          return json.data;
        });
        setSource(json.source || 'unknown');
      }
    } catch (err) {
      console.warn('Failed to fetch chart history:', err);
    }
  }, [coinId]);

  // Initial full data load
  useEffect(() => {
    async function loadInitialData() {
      setLoading(true);
      try {
        // Fetch market data + forecast in parallel
        const days = TIME_RANGE_TO_DAYS[timeRange] || 7;
        const [pricesRes, forecastRes] = await Promise.all([
          fetch('/api/prices'),
          fetch(`/api/forecast?coinId=${coinId}&days=${days}`),
        ]);
        const [pricesJson, forecastJson] = await Promise.all([
          pricesRes.json(),
          forecastRes.json(),
        ]);

        if (pricesJson.success) {
          const coin = pricesJson.data.find(
            (c: CoinMarketData) => c.id === coinId
          );
          if (coin) setMarketData(coin);
        }
        if (forecastJson.success) {
          setForecastData(forecastJson.data);
          setSource(forecastJson.source || 'unknown');
        }
        setError(null);
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : 'Failed to load data';
        setError(msg);
      } finally {
        setLoading(false);
      }
    }

    // Auto-refresh chỉ cập nhật GIÁ (market data), KHÔNG refresh forecast
    // để tránh spam CoinGecko → rate-limit
    async function refreshMarketPrice() {
      try {
        const pricesRes = await fetch('/api/prices');
        const pricesJson = await pricesRes.json();
        if (pricesJson.success) {
          const coin = pricesJson.data.find(
            (c: CoinMarketData) => c.id === coinId
          );
          if (coin) setMarketData(coin);
        }
      } catch {
        // Silent fail — keep existing market data
      }
    }

    loadInitialData();
    // Chỉ refresh giá mỗi 5 phút (300s) — backend đã cache 5 phút
    const interval = setInterval(refreshMarketPrice, 300_000);
    return () => clearInterval(interval);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [coinId]);

  // Handle time range change — re-fetch history with new days/interval
  const handleTimeRangeChange = useCallback(async (range: string) => {
    if (range === timeRange) return;
    setTimeRange(range);
    setChartLoading(true);
    try {
      await fetchChartHistory(range);
    } finally {
      setChartLoading(false);
    }
  }, [timeRange, fetchChartHistory]);

  if (loading) {
    return (
      <div className="loading-page">
        <div className="spinner" />
        <div className="loading-text">
          Loading {protocol?.name || coinId} forecast data...
        </div>
      </div>
    );
  }

  if (error || !marketData) {
    return (
      <div className="detail-page">
        <button className="back-btn" onClick={() => router.push('/')} id="back-button">
          ← Back to Dashboard
        </button>
        <div className="error-state">
          <div className="error-icon">⚠️</div>
          <h3 className="error-title">Error Loading {coinId}</h3>
          <p className="error-message">{error || 'Coin not found'}</p>
        </div>
      </div>
    );
  }

  const isPositive = (marketData.price_change_percentage_24h ?? 0) >= 0;
  const isPythonBackend = source === 'python-lstm';

  // Tạo forecast points phù hợp với từng time range
  // Model LSTM chỉ predict ngày+1, ngày+3, ngày+7
  // → Cần interpolate/extrapolate cho 24H và 30D để chart nhìn đúng ý nghĩa
  const historyEndTime = forecastData?.history?.length
    ? forecastData.history[forecastData.history.length - 1].timestamp
    : Date.now();

  const rawForecasts = (forecastData?.forecasts || []).map((f) => {
    const price = f.predicted_price ?? f.price ?? 0;
    const timestamp = f.timestamp ?? (historyEndTime + (f.day || 1) * 86400_000);
    return {
      timestamp,
      price,
      lower: f.lower ?? price * 0.97,
      upper: f.upper ?? price * 1.03,
    };
  });

  const currentPrice = forecastData?.history?.length
    ? forecastData.history[forecastData.history.length - 1].price
    : (marketData?.current_price ?? 0);

  const chartForecasts = (() => {
    if (rawForecasts.length === 0) return [];

    if (timeRange === '24h') {
      // 24H: interpolate từ giá hiện tại → dự báo ngày+1, chia thành 24 điểm theo giờ
      const day1 = rawForecasts[0];
      const result = [];
      for (let h = 1; h <= 24; h++) {
        const ratio = h / 24;
        result.push({
          timestamp: historyEndTime + h * 3600_000,
          price:  currentPrice + (day1.price  - currentPrice)  * ratio,
          lower:  currentPrice + (day1.lower  - currentPrice)  * ratio,
          upper:  currentPrice + (day1.upper  - currentPrice)  * ratio,
        });
      }
      return result;

    } else if (timeRange === '7d') {
      // 7D: dùng đúng 3 điểm LSTM: ngày+1, ngày+3, ngày+7
      return rawForecasts;

    } else {
      // 30D: extrapolate trend từ ngày+7 ra đến ngày+28
      const day1  = rawForecasts[0];
      const day7  = rawForecasts[rawForecasts.length - 1] ?? day1;
      // Slope giá mỗi ngày (từ ngày+1 → ngày+7)
      const span  = (day7.timestamp - day1.timestamp) / 86400_000 || 6;
      const slope = (day7.price - day1.price) / span;

      const extra = [14, 21, 28].map((daysAhead) => {
        const extraDays = daysAhead - 7;
        const price = day7.price + slope * extraDays;
        const band  = price * 0.05 * (extraDays / 7); // uncertainty tăng dần
        return {
          timestamp: historyEndTime + daysAhead * 86400_000,
          price,
          lower: price - band,
          upper: price + band,
        };
      });
      return [...rawForecasts, ...extra];
    }
  })();

  return (
    <div className="detail-page fade-in">
      {/* Back Button */}
      <button className="back-btn" onClick={() => router.push('/')} id="back-button">
        ← Back to Dashboard
      </button>

      {/* Source Badge */}
      <div style={{
        display: 'inline-flex', alignItems: 'center', gap: 8,
        padding: '6px 14px', borderRadius: 20, marginBottom: 20,
        background: isPythonBackend ? 'rgba(34,197,94,0.1)' : 'rgba(245,158,11,0.1)',
        border: `1px solid ${isPythonBackend ? 'rgba(34,197,94,0.3)' : 'rgba(245,158,11,0.3)'}`,
        fontSize: '0.75rem', fontWeight: 600,
        color: isPythonBackend ? 'var(--green)' : 'var(--accent-amber)',
      }}>
        {isPythonBackend ? '🧠 LSTM Deep Learning' : '⚡ Statistical Fallback'}
      </div>

      {/* Coin Header */}
      <div className="detail-header">
        <div className="detail-coin">
          <img
            src={marketData.image}
            alt={marketData.name}
            className="detail-coin-icon"
          />
          <div>
            <h1 className="detail-coin-name">{marketData.name}</h1>
            <span className="detail-coin-symbol">
              {marketData.symbol.toUpperCase()} • Rank #{marketData.market_cap_rank}
            </span>
          </div>
        </div>
        <div className="detail-price-info">
          <div className="detail-price">
            {formatPrice(marketData.current_price)}
          </div>
          <div className={`detail-change ${isPositive ? 'positive' : 'negative'}`}>
            {isPositive ? '▲' : '▼'}{' '}
            {formatChange(marketData.price_change_percentage_24h)} (24h)
          </div>
        </div>
      </div>

      {/* Stats Grid */}
      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-card-label">Market Cap</div>
          <div className="stat-card-value">{formatCompact(marketData.market_cap)}</div>
        </div>
        <div className="stat-card">
          <div className="stat-card-label">24h Volume</div>
          <div className="stat-card-value">{formatCompact(marketData.total_volume)}</div>
        </div>
        <div className="stat-card">
          <div className="stat-card-label">24h High</div>
          <div className="stat-card-value">{formatPrice(marketData.high_24h)}</div>
        </div>
        <div className="stat-card">
          <div className="stat-card-label">24h Low</div>
          <div className="stat-card-value">{formatPrice(marketData.low_24h)}</div>
        </div>
        <div className="stat-card">
          <div className="stat-card-label">AI Trend</div>
          <div className="stat-card-value" style={{
            color: forecastData?.trend === 'bullish' ? 'var(--green)'
              : forecastData?.trend === 'bearish' ? 'var(--red)' : 'var(--text-secondary)',
          }}>
            {forecastData?.trend === 'bullish' ? '🟢 Bullish'
              : forecastData?.trend === 'bearish' ? '🔴 Bearish' : '⚪ Neutral'}
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-card-label">Model R²</div>
          <div className="stat-card-value">
            {forecastData?.confidence ? `${(forecastData.confidence * 100).toFixed(1)}%` : 'N/A'}
          </div>
        </div>
      </div>

      {/* Evaluation Metrics (from Python backend) */}
      {forecastData?.evaluation && Object.keys(forecastData.evaluation).length > 0 && (
        <div className="stats-grid" style={{ marginBottom: 24 }}>
          {forecastData.evaluation.RMSE != null && (
            <div className="stat-card">
              <div className="stat-card-label">RMSE</div>
              <div className="stat-card-value">${forecastData.evaluation.RMSE.toLocaleString()}</div>
            </div>
          )}
          {forecastData.evaluation.MAE != null && (
            <div className="stat-card">
              <div className="stat-card-label">MAE</div>
              <div className="stat-card-value">${forecastData.evaluation.MAE.toLocaleString()}</div>
            </div>
          )}
          {forecastData.evaluation.MAPE != null && (
            <div className="stat-card">
              <div className="stat-card-label">MAPE</div>
              <div className="stat-card-value">{forecastData.evaluation.MAPE.toFixed(2)}%</div>
            </div>
          )}
          {forecastData.evaluation.R2_Score != null && (
            <div className="stat-card">
              <div className="stat-card-label">R² Score</div>
              <div className="stat-card-value">{forecastData.evaluation.R2_Score.toFixed(4)}</div>
            </div>
          )}
        </div>
      )}

      {/* Main Chart */}
      {forecastData && forecastData.history && (
        <ForecastChart
          historicalPrices={forecastData.history}
          forecasts={chartForecasts}
          coinColor={protocol?.color || '#3b82f6'}
          timeRange={timeRange}
          onTimeRangeChange={handleTimeRangeChange}
          loading={chartLoading}
        />
      )}

      {/* Forecast Detail Grid */}
      {forecastData && forecastData.forecasts.length > 0 && (
        <div className="forecast-section">
          <div className="chart-section-header">
            <h3 className="chart-title">
              <span className="icon">🔮</span>
              AI Price Predictions
            </h3>
            <span style={{
              fontSize: '0.75rem',
              color: 'var(--text-muted)',
              fontFamily: 'var(--font-mono)',
            }}>
              Model: {forecastData.modelName}
            </span>
          </div>

          <div className="forecast-grid">
            {forecastData.forecasts.map((f, i) => {
              const price = f.predicted_price ?? f.price ?? 0;
              const label = f.label ?? `${f.day ?? i + 1} Day${(f.day ?? 0) > 1 ? 's' : ''}`;
              const pctChange = f.change_percent ??
                ((price - marketData.current_price) / marketData.current_price) * 100;
              const isUp = pctChange >= 0;

              return (
                <div className="forecast-detail-card" key={i}>
                  <div className="forecast-detail-time">{label}</div>
                  <div className="forecast-detail-price">{formatPrice(price)}</div>
                  <div className={`forecast-detail-change ${isUp ? 'up' : 'down'}`}>
                    {isUp ? '↑ +' : '↓ '}{pctChange.toFixed(2)}%
                  </div>
                </div>
              );
            })}
          </div>

          {/* Model Info */}
          <div className="model-info">
            <div className="model-info-icon">🧠</div>
            <div className="model-info-text">
              <strong>{forecastData.modelName}</strong> —{' '}
              {isPythonBackend ? (
                <>
                  This forecast uses a <strong>Long Short-Term Memory (LSTM)</strong> deep learning
                  model trained on {protocol?.name || coinId} historical price data.
                  The model processes 60-day sequences to predict future prices using
                  stacked LSTM layers with dropout regularization.
                  Predictions are served via the Python FastAPI backend.
                </>
              ) : (
                <>
                  Python ML backend is offline. Currently showing fallback statistical predictions.
                  Start the backend: <code>cd backend && python -m uvicorn app.main:app --port 8000</code>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
