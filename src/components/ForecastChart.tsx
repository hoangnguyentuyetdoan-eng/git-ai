'use client';

import { useEffect, useRef } from 'react';
import {
  Chart,
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  TimeScale,
  Filler,
  Tooltip,
  Legend,
} from 'chart.js';
import 'chartjs-adapter-date-fns';

Chart.register(
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  TimeScale,
  Filler,
  Tooltip,
  Legend
);

interface ForecastChartProps {
  historicalPrices: { timestamp: number; price: number }[];
  forecasts: {
    timestamp: number;
    price: number;
    lower: number;
    upper: number;
  }[];
  coinColor: string;
  timeRange: string;
  onTimeRangeChange: (range: string) => void;
  loading?: boolean;
}

export default function ForecastChart({
  historicalPrices,
  forecasts,
  coinColor,
  timeRange,
  onTimeRangeChange,
  loading = false,
}: ForecastChartProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const chartRef = useRef<Chart | null>(null);

  useEffect(() => {
    if (!canvasRef.current) return;

    if (chartRef.current) {
      chartRef.current.destroy();
    }

    const ctx = canvasRef.current.getContext('2d');
    if (!ctx) return;

    // Use ALL historical data — parent already fetched the correct range
    const histData = historicalPrices.map((p) => ({
      x: p.timestamp,
      y: p.price,
    }));

    // Forecast data points (connect from last historical point)
    const lastHistPoint =
      historicalPrices.length > 0
        ? {
            x: historicalPrices[historicalPrices.length - 1].timestamp,
            y: historicalPrices[historicalPrices.length - 1].price,
          }
        : null;

    const forecastData = [
      ...(lastHistPoint ? [lastHistPoint] : []),
      ...forecasts.map((f) => ({ x: f.timestamp, y: f.price })),
    ];

    const upperBand = [
      ...(lastHistPoint ? [lastHistPoint] : []),
      ...forecasts.map((f) => ({ x: f.timestamp, y: f.upper })),
    ];

    const lowerBand = [
      ...(lastHistPoint ? [lastHistPoint] : []),
      ...forecasts.map((f) => ({ x: f.timestamp, y: f.lower })),
    ];

    // Create gradients
    const histGradient = ctx.createLinearGradient(0, 0, 0, 400);
    histGradient.addColorStop(0, `${coinColor}33`);
    histGradient.addColorStop(1, `${coinColor}00`);

    const forecastGradient = ctx.createLinearGradient(0, 0, 0, 400);
    forecastGradient.addColorStop(0, 'rgba(139, 92, 246, 0.15)');
    forecastGradient.addColorStop(1, 'rgba(139, 92, 246, 0)');

    chartRef.current = new Chart(ctx, {
      type: 'line',
      data: {
        datasets: [
          {
            label: 'Price',
            data: histData,
            borderColor: coinColor,
            borderWidth: 2.5,
            fill: true,
            backgroundColor: histGradient,
            pointRadius: 0,
            pointHoverRadius: 4,
            pointHoverBackgroundColor: coinColor,
            tension: 0.3,
            order: 2,
          },
          {
            label: 'Forecast',
            data: forecastData,
            borderColor: '#8b5cf6',
            borderWidth: 2.5,
            borderDash: [8, 4],
            fill: true,
            backgroundColor: forecastGradient,
            pointRadius: 4,
            pointBackgroundColor: '#8b5cf6',
            pointBorderColor: '#0a0e17',
            pointBorderWidth: 2,
            tension: 0.3,
            order: 1,
          },
          {
            label: 'Upper Band',
            data: upperBand,
            borderColor: 'rgba(139, 92, 246, 0.2)',
            borderWidth: 1,
            borderDash: [4, 4],
            fill: false,
            pointRadius: 0,
            tension: 0.3,
            order: 3,
          },
          {
            label: 'Lower Band',
            data: lowerBand,
            borderColor: 'rgba(139, 92, 246, 0.2)',
            borderWidth: 1,
            borderDash: [4, 4],
            fill: '-1',
            backgroundColor: 'rgba(139, 92, 246, 0.05)',
            pointRadius: 0,
            tension: 0.3,
            order: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: {
          mode: 'index',
          intersect: false,
        },
        plugins: {
          legend: {
            display: true,
            position: 'top',
            align: 'end',
            labels: {
              color: '#94a3b8',
              font: { family: 'Inter', size: 11 },
              usePointStyle: true,
              pointStyle: 'circle',
              padding: 16,
              filter: (item) =>
                item.text === 'Price' || item.text === 'Forecast',
            },
          },
          tooltip: {
            backgroundColor: 'rgba(15, 23, 42, 0.95)',
            titleColor: '#f1f5f9',
            bodyColor: '#94a3b8',
            borderColor: 'rgba(255,255,255,0.1)',
            borderWidth: 1,
            padding: 12,
            cornerRadius: 8,
            titleFont: { family: 'Inter', weight: 600 },
            bodyFont: { family: 'JetBrains Mono', size: 12 },
            callbacks: {
              title: (items) => {
                const x = items[0]?.parsed?.x;
                if (x == null) return '';
                const date = new Date(x);
                return date.toLocaleString();
              },
              label: (item) => {
                const value = item.parsed?.y ?? 0;
                return ` ${item.dataset.label}: $${value.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
              },
            },
          },
        },
        scales: {
          x: {
            type: 'time',
            // Đặt min/max từ data thực để chart KHÔNG tự scale sai
            min: historicalPrices.length > 0 ? historicalPrices[0].timestamp : undefined,
            max: (() => {
              // Lấy max từ cả history lẫn forecast (nếu có)
              const histMax = historicalPrices.length > 0
                ? historicalPrices[historicalPrices.length - 1].timestamp
                : 0;
              const forecastMax = forecasts.length > 0
                ? forecasts[forecasts.length - 1].timestamp
                : 0;
              return Math.max(histMax, forecastMax) || undefined;
            })(),
            time: {
              // 24H → theo giờ | 7D → theo ngày | 30D → theo ngày (không phải tuần)
              unit:
                timeRange === '24h'
                  ? 'hour'
                  : 'day',
              displayFormats: {
                hour: 'HH:mm',
                day: 'MMM dd',
              },
              // 30D: hiện mỗi 5 ngày để không bị chật
              stepSize: timeRange === '30d' ? 5 : 1,
            },
            grid: {
              color: 'rgba(255,255,255,0.03)',
            },
            ticks: {
              color: '#64748b',
              font: { family: 'JetBrains Mono', size: 10 },
              maxTicksLimit: timeRange === '24h' ? 12 : timeRange === '7d' ? 8 : 7,
            },
            border: {
              color: 'rgba(255,255,255,0.06)',
            },
          },
          y: {
            position: 'right',
            grid: {
              color: 'rgba(255,255,255,0.03)',
            },
            ticks: {
              color: '#64748b',
              font: { family: 'JetBrains Mono', size: 10 },
              callback: (value) => {
                const num = Number(value);
                if (num >= 1000) return `$${(num / 1000).toFixed(1)}K`;
                return `$${num.toFixed(2)}`;
              },
            },
            border: {
              color: 'rgba(255,255,255,0.06)',
            },
          },
        },
        animation: {
          duration: 1200,
          easing: 'easeInOutQuart',
        },
      },
    });

    return () => {
      if (chartRef.current) {
        chartRef.current.destroy();
        chartRef.current = null;
      }
    };
  }, [historicalPrices, forecasts, coinColor, timeRange]);

  return (
    <div className="chart-section">
      <div className="chart-section-header">
        <h3 className="chart-title">
          <span className="icon">📊</span>
          Price History & AI Forecast
        </h3>
        <div className="time-range-btns">
          {['24h', '7d', '30d'].map((range) => (
            <button
              key={range}
              className={`time-range-btn ${timeRange === range ? 'active' : ''}`}
              onClick={() => onTimeRangeChange(range)}
              id={`time-range-${range}`}
              disabled={loading}
            >
              {loading && timeRange === range ? '...' : range.toUpperCase()}
            </button>
          ))}
        </div>
      </div>
      <div className="chart-container" style={{ position: 'relative' }}>
        {loading && (
          <div style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            background: 'rgba(10, 14, 23, 0.7)',
            zIndex: 10,
            borderRadius: 12,
            backdropFilter: 'blur(4px)',
          }}>
            <div className="spinner" />
          </div>
        )}
        <canvas ref={canvasRef} />
      </div>
    </div>
  );
}
