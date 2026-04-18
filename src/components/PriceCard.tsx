'use client';

import Link from 'next/link';
import SparklineChart from './SparklineChart';
import { formatPrice, formatChange } from '@/lib/api';
import { ForecastResult } from '@/lib/constants';

interface PriceCardProps {
  id: string;
  name: string;
  symbol: string;
  image: string;
  currentPrice: number;
  change24h: number | null;
  marketCapRank: number;
  sparkline: number[];
  color: string;
  forecast: ForecastResult | null;
  index: number;
}

export default function PriceCard({
  id,
  name,
  symbol,
  image,
  currentPrice,
  change24h,
  marketCapRank,
  sparkline,
  color,
  forecast,
  index,
}: PriceCardProps) {
  const safeChange = change24h ?? 0;
  const isPositive = safeChange >= 0;

  return (
    <Link href={`/coin/${id}`}>
      <div
        className="price-card fade-in-up"
        style={{ animationDelay: `${index * 0.05}s`, opacity: 0 }}
        id={`price-card-${id}`}
      >
        {/* Card Header */}
        <div className="card-header">
          <div className="card-coin-info">
            <img src={image} alt={name} className="coin-icon" loading="lazy" />
            <div>
              <div className="coin-name">{name}</div>
              <div className="coin-symbol">{symbol}</div>
            </div>
          </div>
          <span className="card-rank">#{marketCapRank}</span>
        </div>

        {/* Price Row */}
        <div className="card-price-row">
          <span className="card-price">{formatPrice(currentPrice)}</span>
          <span className={`card-change ${isPositive ? 'positive' : 'negative'}`}>
            {isPositive ? '▲' : '▼'} {formatChange(safeChange)}
          </span>
        </div>

        {/* Sparkline Chart */}
        {sparkline.length > 0 && (
          <div className="card-chart-container">
            <SparklineChart
              data={sparkline}
              color={color}
              positive={isPositive}
              height={80}
            />
          </div>
        )}

        {/* Forecast Section */}
        {forecast && forecast.forecasts && forecast.forecasts.length > 0 && (
          <div className="card-forecast">
            <div className="forecast-label">
              <span className="icon">🔮</span>
              {forecast.modelName || 'AI Forecast'} •{' '}
              {typeof forecast.confidence_r2 === 'number'
                ? `R² ${(forecast.confidence_r2 * 100).toFixed(0)}%`
                : `${forecast.confidence || 0}% confidence`}
            </div>
            <div className="forecast-values">
              {forecast.forecasts.slice(0, 3).map((f: Record<string, unknown>, i: number) => {
                const price = (f.predicted_price ?? f.price ?? 0) as number;
                const label = (f.label ?? ['1D', '3D', '7D'][i] ?? `${i + 1}D`) as string;
                const pctChange = (f.change_percent as number) ??
                  ((price - currentPrice) / currentPrice) * 100;
                const isUp = pctChange >= 0;
                return (
                  <div className="forecast-item" key={i}>
                    <div className="forecast-time">{label}</div>
                    <div className="forecast-price">{formatPrice(price)}</div>
                    <div
                      className={`forecast-direction ${isUp ? 'up' : 'down'}`}
                    >
                      {isUp ? '↑' : '↓'}{' '}
                      {isUp ? '+' : ''}
                      {pctChange.toFixed(2)}%
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </Link>
  );
}
