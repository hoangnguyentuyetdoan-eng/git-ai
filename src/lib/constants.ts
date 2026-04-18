// Top 10 protocols to track
export const PROTOCOLS = [
  { id: 'bitcoin', symbol: 'BTC', name: 'Bitcoin', color: '#f7931a' },
  { id: 'ethereum', symbol: 'ETH', name: 'Ethereum', color: '#627eea' },
  { id: 'binancecoin', symbol: 'BNB', name: 'BNB', color: '#f3ba2f' },
  { id: 'solana', symbol: 'SOL', name: 'Solana', color: '#00ffa3' },
  { id: 'ripple', symbol: 'XRP', name: 'XRP', color: '#00aae4' },
  { id: 'cardano', symbol: 'ADA', name: 'Cardano', color: '#0033ad' },
  { id: 'avalanche-2', symbol: 'AVAX', name: 'Avalanche', color: '#e84142' },
  { id: 'polkadot', symbol: 'DOT', name: 'Polkadot', color: '#e6007a' },
  { id: 'chainlink', symbol: 'LINK', name: 'Chainlink', color: '#2a5ada' },
  { id: 'matic-network', symbol: 'MATIC', name: 'Polygon', color: '#8247e5' },
] as const;

export type Protocol = (typeof PROTOCOLS)[number];

export interface PriceData {
  id: string;
  symbol: string;
  name: string;
  image: string;
  current_price: number;
  price_change_percentage_24h: number;
  market_cap: number;
  market_cap_rank: number;
  total_volume: number;
  high_24h: number;
  low_24h: number;
  circulating_supply: number;
  sparkline_in_7d?: { price: number[] };
}

export interface HistoricalPrice {
  timestamp: number;
  price: number;
}

export interface ForecastPoint {
  // Legacy format (statistical model)
  timestamp?: number;
  price?: number;
  lower?: number;
  upper?: number;
  // Python LSTM backend format
  day?: number;
  label?: string;
  predicted_price?: number;
  change_percent?: number;
  direction?: string;
  [key: string]: unknown; // Allow additional properties
}

export interface ForecastResult {
  coinId?: string;
  coin_id?: string;
  currentPrice?: number;
  current_price?: number;
  forecasts: ForecastPoint[];
  trend: 'bullish' | 'bearish' | 'neutral';
  confidence?: number;
  confidence_r2?: number;
  modelName?: string;
  model_name?: string;
}

// CoinGecko free API base (no API key needed)
export const COINGECKO_API = 'https://api.coingecko.com/api/v3';

// Refresh interval in ms (60s for free tier rate limits)
export const REFRESH_INTERVAL = 60_000;
