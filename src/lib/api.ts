import { COINGECKO_API, PROTOCOLS, PriceData, HistoricalPrice } from './constants';

// Python backend URL (FastAPI)
const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000';

/**
 * Fetch prices + forecasts from the Python ML backend.
 * Falls back to CoinGecko direct if backend is unavailable.
 */
export async function fetchPricesFromBackend(): Promise<{ data: PriceData[]; source: string }> {
  try {
    const res = await fetch(`${BACKEND_URL}/api/prices`, {
      cache: 'no-store',
      signal: AbortSignal.timeout(10000),
    });

    if (res.ok) {
      const json = await res.json();
      if (json.success) {
        return { data: json.data, source: 'python-lstm' };
      }
    }
  } catch {
    console.warn('Python backend unavailable, falling back to CoinGecko direct');
  }

  // Fallback: call CoinGecko directly (no ML forecast)
  const data = await fetchCurrentPrices();
  return { data: data.map(d => ({ ...d, color: '#3b82f6', forecast: null })) as PriceData[], source: 'coingecko-direct' };
}

/**
 * Fetch detailed forecast from the Python ML backend.
 */
export async function fetchForecastFromBackend(
  coinId: string,
  days: number = 30
): Promise<{ success: boolean; data: Record<string, unknown> | null; source: string }> {
  try {
    const res = await fetch(`${BACKEND_URL}/api/forecast/${coinId}?days=${days}`, {
      cache: 'no-store',
      signal: AbortSignal.timeout(15000),
    });

    if (res.ok) {
      const json = await res.json();
      if (json.success) {
        return { success: true, data: json.data, source: 'python-lstm' };
      }
    }
  } catch {
    console.warn('Python backend unavailable for forecast');
  }

  return { success: false, data: null, source: 'unavailable' };
}

/**
 * Check Python backend health status.
 */
export async function checkBackendHealth(): Promise<{
  healthy: boolean;
  modelsLoaded: number;
  tfVersion: string;
} | null> {
  try {
    const res = await fetch(`${BACKEND_URL}/api/health`, {
      cache: 'no-store',
      signal: AbortSignal.timeout(5000),
    });
    if (res.ok) {
      const data = await res.json();
      return {
        healthy: data.status === 'healthy',
        modelsLoaded: data.models_loaded,
        tfVersion: data.tensorflow_version,
      };
    }
  } catch {
    // Backend not available
  }
  return null;
}

/**
 * Fetch current prices for all tracked protocols (CoinGecko direct).
 */
export async function fetchCurrentPrices(): Promise<PriceData[]> {
  const ids = PROTOCOLS.map((p) => p.id).join(',');
  const url = `${COINGECKO_API}/coins/markets?vs_currency=usd&ids=${ids}&order=market_cap_desc&per_page=10&page=1&sparkline=true&price_change_percentage=24h`;

  const res = await fetch(url, {
    next: { revalidate: 30 },
    headers: { Accept: 'application/json' },
  });

  if (!res.ok) {
    throw new Error(`CoinGecko API error: ${res.status} ${res.statusText}`);
  }

  return res.json();
}

/**
 * Fetch historical price data for a specific coin.
 */
export async function fetchHistoricalPrices(
  coinId: string,
  days: number = 30
): Promise<HistoricalPrice[]> {
  const url = `${COINGECKO_API}/coins/${coinId}/market_chart?vs_currency=usd&days=${days}&interval=${days <= 1 ? '' : 'daily'}`;

  const res = await fetch(url, {
    next: { revalidate: 60 },
    headers: { Accept: 'application/json' },
  });

  if (!res.ok) {
    throw new Error(`CoinGecko API error: ${res.status}`);
  }

  const data = await res.json();

  return (data.prices as [number, number][]).map(([timestamp, price]) => ({
    timestamp,
    price,
  }));
}

/**
 * Format a number as USD currency string
 */
export function formatPrice(price: number): string {
  if (price >= 1) {
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency: 'USD',
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    }).format(price);
  }
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 4,
    maximumFractionDigits: 6,
  }).format(price);
}

/**
 * Format large numbers into compact form
 */
export function formatCompact(num: number): string {
  if (num >= 1e12) return `$${(num / 1e12).toFixed(2)}T`;
  if (num >= 1e9) return `$${(num / 1e9).toFixed(2)}B`;
  if (num >= 1e6) return `$${(num / 1e6).toFixed(2)}M`;
  if (num >= 1e3) return `$${(num / 1e3).toFixed(2)}K`;
  return `$${num.toFixed(2)}`;
}

/**
 * Format percentage change with + prefix
 */
export function formatChange(pct: number | null | undefined): string {
  if (pct == null) return '0.00%';
  const sign = pct >= 0 ? '+' : '';
  return `${sign}${pct.toFixed(2)}%`;
}
