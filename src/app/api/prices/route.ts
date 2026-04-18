import { NextResponse } from 'next/server';

export const dynamic = 'force-dynamic';
export const revalidate = 0;

const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000';
const COINGECKO_API = 'https://api.coingecko.com/api/v3';

// Simple in-memory cache for rate limit protection
let priceCache: { data: unknown; timestamp: number } | null = null;
const CACHE_TTL = 30_000; // 30 seconds

/**
 * GET /api/prices
 */
export async function GET() {
  // Return cache if fresh (avoid rate limits)
  if (priceCache && Date.now() - priceCache.timestamp < CACHE_TTL) {
    return NextResponse.json(priceCache.data);
  }

  // Strategy 1: Try Python backend
  try {
    const backendRes = await fetch(`${BACKEND_URL}/api/prices`, {
      signal: AbortSignal.timeout(12000),
      cache: 'no-store',
    });

    if (backendRes.ok) {
      const data = await backendRes.json();
      const response = { ...data, source: 'python-lstm' };
      priceCache = { data: response, timestamp: Date.now() };
      return NextResponse.json(response);
    }

    // If Python backend returns 502 (CoinGecko rate limit), fall through
    if (backendRes.status === 502) {
      console.warn('[/api/prices] Python backend got rate limited by CoinGecko');
    }
  } catch {
    console.warn('[/api/prices] Python backend unavailable');
  }

  // Strategy 2: CoinGecko direct
  try {
    const ids = 'bitcoin,ethereum,binancecoin,solana,ripple,cardano,avalanche-2,polkadot,chainlink,matic-network';
    const url = `${COINGECKO_API}/coins/markets?vs_currency=usd&ids=${ids}&order=market_cap_desc&per_page=10&page=1&sparkline=true&price_change_percentage=24h`;

    const res = await fetch(url, {
      headers: { Accept: 'application/json' },
      signal: AbortSignal.timeout(10000),
    });

    if (res.status === 429) {
      // Rate limited — return cached data if available
      if (priceCache) {
        return NextResponse.json({
          ...(priceCache.data as Record<string, unknown>),
          warning: 'Rate limited. Showing cached data.',
        });
      }
      return NextResponse.json(
        { error: 'Rate limited by CoinGecko. Please wait 60 seconds and try again.', success: false },
        { status: 429 }
      );
    }

    if (!res.ok) throw new Error(`CoinGecko error: ${res.status}`);

    const coins = await res.json();
    const COLORS: Record<string, string> = {
      'bitcoin': '#f7931a', 'ethereum': '#627eea', 'binancecoin': '#f3ba2f',
      'solana': '#00ffa3', 'ripple': '#00aae4', 'cardano': '#0033ad',
      'avalanche-2': '#e84142', 'polkadot': '#e6007a', 'chainlink': '#2a5ada',
      'matic-network': '#8247e5',
    };

    const enriched = coins.map((coin: Record<string, unknown>) => ({
      ...coin,
      color: COLORS[coin.id as string] || '#3b82f6',
      forecast: null,
    }));

    const response = {
      success: true,
      data: enriched,
      timestamp: Date.now(),
      source: 'coingecko-fallback',
    };

    priceCache = { data: response, timestamp: Date.now() };
    return NextResponse.json(response);
  } catch {
    // Strategy 3: Return stale cache
    if (priceCache) {
      return NextResponse.json({
        ...(priceCache.data as Record<string, unknown>),
        warning: 'Showing cached data. Both backends temporarily unavailable.',
      });
    }

    return NextResponse.json(
      { error: 'Both Python backend and CoinGecko are currently unavailable. Please try again in 60 seconds.', success: false },
      { status: 503 }
    );
  }
}
