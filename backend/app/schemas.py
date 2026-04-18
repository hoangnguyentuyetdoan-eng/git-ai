"""
====================================
Pydantic Schemas cho API
====================================
"""

from pydantic import BaseModel
from typing import Optional


class PricePoint(BaseModel):
    """Một điểm giá theo thời gian."""
    timestamp: int
    price: float
    date: Optional[str] = None


class ForecastPoint(BaseModel):
    """Một điểm dự đoán giá."""
    day: int                  # Ngày thứ N trong tương lai
    label: str                # "1 Day", "3 Days", "7 Days"
    predicted_price: float    # Giá dự đoán
    change_percent: float     # % thay đổi so với giá hiện tại
    direction: str            # "up" hoặc "down"


class CoinForecast(BaseModel):
    """Kết quả forecast cho 1 coin."""
    coin_id: str
    symbol: str
    name: str
    current_price: float
    model_name: str
    confidence_r2: float
    trend: str                          # "bullish" | "bearish" | "neutral"
    forecasts: list[ForecastPoint]
    recent_prices: list[float]          # 60 giá gần nhất (dùng cho chart)


class CoinMarketData(BaseModel):
    """Dữ liệu thị trường hiện tại cho 1 coin."""
    id: str
    symbol: str
    name: str
    image: str
    current_price: float
    price_change_percentage_24h: Optional[float] = 0.0
    market_cap: float
    market_cap_rank: int
    total_volume: float
    high_24h: float
    low_24h: float
    sparkline_in_7d: Optional[dict] = None
    color: str
    forecast: Optional[CoinForecast] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    models_loaded: int
    total_protocols: int
    tensorflow_version: str
    timestamp: str
