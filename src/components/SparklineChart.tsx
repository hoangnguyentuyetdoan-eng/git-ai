'use client';

import { useEffect, useRef } from 'react';
import {
  Chart,
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  CategoryScale,
  Filler,
  Tooltip,
} from 'chart.js';

Chart.register(
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  CategoryScale,
  Filler,
  Tooltip
);

interface SparklineChartProps {
  data: number[];
  color: string;
  positive: boolean;
  height?: number;
}

export default function SparklineChart({
  data,
  color,
  positive,
  height = 80,
}: SparklineChartProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const chartRef = useRef<Chart | null>(null);

  useEffect(() => {
    if (!canvasRef.current || !data.length) return;

    // Destroy previous chart
    if (chartRef.current) {
      chartRef.current.destroy();
    }

    const ctx = canvasRef.current.getContext('2d');
    if (!ctx) return;

    // Create gradient fill
    const gradient = ctx.createLinearGradient(0, 0, 0, height);
    const baseColor = positive ? '34, 197, 94' : '239, 68, 68';
    gradient.addColorStop(0, `rgba(${baseColor}, 0.2)`);
    gradient.addColorStop(1, `rgba(${baseColor}, 0)`);

    // Sample data if too many points
    const sampleData =
      data.length > 50
        ? data.filter((_, i) => i % Math.ceil(data.length / 50) === 0)
        : data;

    chartRef.current = new Chart(ctx, {
      type: 'line',
      data: {
        labels: sampleData.map((_, i) => i.toString()),
        datasets: [
          {
            data: sampleData,
            borderColor: color,
            borderWidth: 2,
            fill: true,
            backgroundColor: gradient,
            pointRadius: 0,
            pointHoverRadius: 0,
            tension: 0.4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: { enabled: false },
        },
        scales: {
          x: { display: false },
          y: { display: false },
        },
        animation: {
          duration: 1000,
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
  }, [data, color, positive, height]);

  return (
    <div style={{ height: `${height}px`, width: '100%' }}>
      <canvas ref={canvasRef} />
    </div>
  );
}
