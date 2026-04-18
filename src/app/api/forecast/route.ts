import { NextResponse } from 'next/server';

export const dynamic = 'force-dynamic';
export const revalidate = 0;

const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000';

/**
 * GET /api/forecast?coinId=bitcoin&days=30
 *
 * Proxy to Python ML backend for LSTM forecast.
 */
export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);
  const coinId = searchParams.get('coinId');
  const days = searchParams.get('days') || '30';

  if (!coinId) {
    return NextResponse.json(
      { error: 'coinId query parameter is required' },
      { status: 400 }
    );
  }

  try {
    // Try Python backend
    const backendRes = await fetch(
      `${BACKEND_URL}/api/forecast/${coinId}?days=${days}`,
      {
        signal: AbortSignal.timeout(15000),
        cache: 'no-store',
      }
    );

    if (backendRes.ok) {
      const data = await backendRes.json();
      return NextResponse.json({
        ...data,
        source: 'python-lstm',
      });
    }
  } catch {
    console.warn(`[/api/forecast] Python backend unavailable for ${coinId}`);
  }

  // Fallback: Return historical data only (no ML forecast)
  try {
    const numDays = Number(days);
    // 24h (days=1): không set interval → CoinGecko tự trả data 5-min granular
    // 7d, 30d: dùng interval=daily
    const interval = numDays > 1 ? '&interval=daily' : '';
    const url = `https://api.coingecko.com/api/v3/coins/${coinId}/market_chart?vs_currency=usd&days=${days}${interval}`;
    const res = await fetch(url, {
      headers: { Accept: 'application/json' },
    });

    if (!res.ok) throw new Error(`CoinGecko error: ${res.status}`);

    const cgData = await res.json();
    const allHistory = (cgData.prices as [number, number][]).map(([ts, p]) => ({
      timestamp: ts,
      price: p,
    }));

    // Giới hạn số điểm theo range: 24h → 288 (5min), 7d → 9, 30d → 32
    const maxPoints = numDays <= 1 ? 288 : numDays + 2;
    const history = allHistory.slice(-maxPoints);

    return NextResponse.json({
      success: true,
      data: {
        coinId,
        currentPrice: history[history.length - 1]?.price || 0,
        history,
        days: numDays,
        modelName: 'N/A — Python Backend Offline',
        confidence: 0,
        trend: 'neutral',
        forecasts: [],
        evaluation: {},
      },
      source: 'coingecko-fallback',
      warning: 'LSTM predictions unavailable. Start Python backend: cd backend && python -m uvicorn app.main:app --port 8000',
    });
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : 'Unknown error';
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
