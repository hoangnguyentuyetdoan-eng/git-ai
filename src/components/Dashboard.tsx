'use client';

import { useEffect, useState, useCallback } from 'react';
import PriceCard from './PriceCard';
import { formatCompact } from '@/lib/api';
import { REFRESH_INTERVAL, ForecastResult, PriceData } from '@/lib/constants';

interface EnrichedPrice extends PriceData {
  color: string;
  forecast: ForecastResult | null;
}

export default function Dashboard() {
  const [prices, setPrices] = useState<EnrichedPrice[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [lastUpdate, setLastUpdate] = useState<number>(0);

  const fetchPrices = useCallback(async () => {
    try {
      const res = await fetch('/api/prices');
      const data = await res.json();

      if (data.success && data.data) {
        setPrices(data.data);
        setLastUpdate(data.timestamp);
        setError(data.warning || null); // Show warning but NOT as fatal error
      } else if (res.status === 429) {
        // Rate limited — keep old data, show gentle warning
        if (prices.length > 0) {
          setError('⏳ Rate limited by CoinGecko. Data will refresh soon...');
        } else {
          setError('Rate limited by CoinGecko. Please wait 60s and refresh.');
        }
      } else {
        throw new Error(data.error || 'Unknown error');
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Network error';
      // Only show error if we have NO data at all
      if (prices.length === 0) {
        setError(msg);
      }
    } finally {
      setLoading(false);
    }
  }, [prices.length]);

  useEffect(() => {
    fetchPrices();
    const interval = setInterval(fetchPrices, REFRESH_INTERVAL);
    return () => clearInterval(interval);
  }, [fetchPrices]);

  // Market stats
  const totalMarketCap = prices.reduce((s, p) => s + (p.market_cap || 0), 0);
  const totalVolume = prices.reduce((s, p) => s + (p.total_volume || 0), 0);
  const avgChange =
    prices.length > 0
      ? prices.reduce((s, p) => s + (p.price_change_percentage_24h || 0), 0) /
        prices.length
      : 0;
  const bullishCount = prices.filter(
    (p) => p.forecast?.trend === 'bullish'
  ).length;

  if (loading) {
    return (
      <div className="loading-page">
        <div className="spinner" />
        <div className="loading-text">
          Fetching real-time data & generating forecasts...
        </div>
      </div>
    );
  }

  if (error && prices.length === 0) {
    return (
      <div className="error-state">
        <div className="error-icon">⚠️</div>
        <h3 className="error-title">Unable to Load Data</h3>
        <p className="error-message">{error}</p>
        <button className="retry-btn" onClick={fetchPrices} id="retry-button">
          Try Again
        </button>
      </div>
    );
  }

  return (
    <>
      {/* Hero Section */}
      <section className="hero">
        <h1>
          Real-Time <span className="gradient-text">AI Price Forecast</span>
        </h1>
        <p className="hero-subtitle">
          Machine learning-powered predictions for the top 4 crypto protocols.
          Updated every minute with live market data.
        </p>
      </section>

      {/* Market Overview Bar */}
      <div className="market-overview fade-in">
        <div className="market-stat">
          <span className="market-stat-label">Total Market Cap</span>
          <span className="market-stat-value">
            {formatCompact(totalMarketCap)}
          </span>
        </div>
        <div className="market-stat">
          <span className="market-stat-label">24h Volume</span>
          <span className="market-stat-value">
            {formatCompact(totalVolume)}
          </span>
        </div>
        <div className="market-stat">
          <span className="market-stat-label">Avg Change 24h</span>
          <span
            className={`market-stat-value ${avgChange >= 0 ? 'positive' : 'negative'}`}
          >
            {avgChange >= 0 ? '+' : ''}
            {avgChange.toFixed(2)}%
          </span>
        </div>
        <div className="market-stat">
          <span className="market-stat-label">AI Bullish</span>
          <span className="market-stat-value positive">
            {bullishCount}/{prices.length}
          </span>
        </div>
      </div>

      {/* Cards Grid */}
      <div className="cards-grid">
        {prices.slice(0, 4).map((coin, index) => (
          <PriceCard
            key={coin.id}
            id={coin.id}
            name={coin.name}
            symbol={coin.symbol}
            image={coin.image}
            currentPrice={coin.current_price}
            change24h={coin.price_change_percentage_24h}
            marketCapRank={coin.market_cap_rank}
            sparkline={coin.sparkline_in_7d?.price || []}
            color={coin.color}
            forecast={coin.forecast}
            index={index}
          />
        ))}
      </div>
    </>
  );
}
