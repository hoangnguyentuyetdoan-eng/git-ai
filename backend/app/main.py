"""
====================================================
FASTAPI SERVER — CryptoForecast AI Backend
====================================================

Server chính cung cấp API cho frontend Next.js:
  - GET /api/health       — Kiểm tra trạng thái server
  - GET /api/prices       — Lấy giá hiện tại + forecast cho 10 coins
  - GET /api/forecast/{id}— Lấy forecast chi tiết cho 1 coin
  - GET /api/models       — Thông tin các mô hình đã train

Cách chạy:
    cd backend
    python -m uvicorn app.main:app --reload --port 8000

Hoặc:
    python app/main.py
"""

import os
import sys
import time
import requests
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Any, Dict, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Thêm thư mục gốc vào path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .config import (
    COINGECKO_BASE_URL,
    PROTOCOLS,
    API_HOST,
    API_PORT,
)
from .model_service import model_service
from .schemas import HealthResponse

# ====================================
# SIMPLE IN-MEMORY CACHE (TTL-based)
# Prevents CoinGecko rate-limiting from
# repeated auto-refresh calls
# ====================================
_cache: Dict[str, Tuple[float, Any]] = {}  # key → (expires_at, data)
PRICES_TTL   = 300   # cache /api/prices  5 phút
FORECAST_TTL = 300   # cache /api/forecast 5 phút

def cache_get(key: str) -> Any | None:
    """Trả về data nếu còn hạn, None nếu hết hạn."""
    entry = _cache.get(key)
    if entry and time.time() < entry[0]:
        return entry[1]
    return None

def cache_set(key: str, data: Any, ttl: int) -> None:
    """Lưu data vào cache với TTL giây."""
    _cache[key] = (time.time() + ttl, data)


# ====================================
# COLORS cho từng protocol
# ====================================
PROTOCOL_COLORS = {
    "bitcoin": "#f7931a",
    "ethereum": "#627eea",
    "binancecoin": "#f3ba2f",
    "solana": "#00ffa3",
    "ripple": "#00aae4",
    "cardano": "#0033ad",
    "avalanche-2": "#e84142",
    "polkadot": "#e6007a",
    "chainlink": "#2a5ada",
    "matic-network": "#8247e5",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle: Tải models khi server khởi động.
    """
    print("\n🚀 Starting CryptoForecast AI Backend...")
    model_service.load_all_models()
    yield
    print("\n👋 Shutting down...")


# ====================================
# KHỞI TẠO FASTAPI APP
# ====================================
app = FastAPI(
    title="CryptoForecast AI — Backend",
    description="Python ML/DL Backend cho dự đoán giá crypto bằng LSTM",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS: cho phép Next.js frontend truy cập
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Trong production, đổi thành domain cụ thể
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ====================================
# API ENDPOINTS
# ====================================


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """
    Kiểm tra trạng thái server và số models đã tải.
    """
    import keras

    return HealthResponse(
        status="healthy",
        models_loaded=model_service.loaded_count,
        total_protocols=len(PROTOCOLS),
        tensorflow_version=f"Keras {keras.__version__}",
        timestamp=datetime.now().isoformat(),
    )


@app.get("/api/prices")
async def get_prices():
    """
    Lấy giá hiện tại từ CoinGecko + forecast từ LSTM cho tất cả coins.

    Response:
    {
        "success": true,
        "data": [
            {
                "id": "bitcoin",
                "current_price": 71000,
                ...
                "forecast": {
                    "model_name": "LSTM (Deep Learning)",
                    "forecasts": [...]
                }
            }
        ],
        "timestamp": 123456789
    }
    """
    # --- Cache check ---
    cached = cache_get("prices")
    if cached is not None:
        print("[/api/prices] ✅ Serving from cache")
        return cached

    try:
        # 1. Fetch giá hiện tại từ CoinGecko
        ids = ",".join([p["id"] for p in PROTOCOLS])
        url = f"{COINGECKO_BASE_URL}/coins/markets"
        params = {
            "vs_currency": "usd",
            "ids": ids,
            "order": "market_cap_desc",
            "per_page": 10,
            "page": 1,
            "sparkline": "true",
            "price_change_percentage": "24h",
        }

        response = requests.get(url, params=params, timeout=15)

        if response.status_code == 429:
            print("[/api/prices] Python backend got rate limited by CoinGecko")
            raise HTTPException(status_code=429, detail="CoinGecko rate limited")

        if response.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"CoinGecko API error: {response.status_code}",
            )

        coins = response.json()

        # 2. Thêm forecast cho từng coin
        enriched = []
        for coin in coins:
            coin_id = coin["id"]
            color = PROTOCOL_COLORS.get(coin_id, "#3b82f6")

            # Lấy sparkline prices để dùng cho prediction
            sparkline_prices = []
            if coin.get("sparkline_in_7d") and coin["sparkline_in_7d"].get("price"):
                sparkline_prices = coin["sparkline_in_7d"]["price"]

            # Chạy LSTM forecast
            forecast = None
            if coin_id in model_service.models and len(sparkline_prices) >= 60:
                try:
                    recent = model_service.get_recent_prices_from_csv(coin_id)
                    if len(recent) >= 60:
                        forecast_data = model_service.predict(coin_id, recent)
                        protocol = next(
                            (p for p in PROTOCOLS if p["id"] == coin_id), None
                        )
                        forecast = {
                            "coin_id": coin_id,
                            "symbol": protocol["symbol"] if protocol else coin["symbol"].upper(),
                            "name": protocol["name"] if protocol else coin["name"],
                            "current_price": coin["current_price"],
                            "model_name": forecast_data["model_name"],
                            "confidence_r2": forecast_data["confidence_r2"],
                            "trend": forecast_data["trend"],
                            "forecasts": forecast_data["forecasts"],
                            "recent_prices": recent[-60:],
                        }
                except Exception as e:
                    print(f"⚠️ Forecast error for {coin_id}: {e}")

            enriched.append({
                **coin,
                "color": color,
                "forecast": forecast,
            })

        result = {
            "success": True,
            "data": enriched,
            "timestamp": int(time.time() * 1000),
        }
        cache_set("prices", result, PRICES_TTL)
        return result

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Prices API error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/forecast/{coin_id}")
async def get_forecast(coin_id: str, days: int = 30):
    """
    Lấy forecast chi tiết cho 1 coin.

    Path params:
        coin_id: CoinGecko coin ID (vd: bitcoin)

    Query params:
        days: Số ngày lịch sử để hiển thị trên chart (mặc định: 30)

    Response bao gồm:
        - Lịch sử giá (cho chart)
        - Dự đoán LSTM cho 1, 3, 7 ngày
        - Metrics đánh giá model
    """
    # Kiểm tra coin_id hợp lệ
    protocol = next((p for p in PROTOCOLS if p["id"] == coin_id), None)
    if not protocol:
        raise HTTPException(status_code=404, detail=f"Unknown coin: {coin_id}")

    # --- Cache check (key theo cả coin_id lẫn days) ---
    cache_key = f"forecast:{coin_id}:{days}"
    cached = cache_get(cache_key)
    if cached is not None:
        print(f"[/api/forecast/{coin_id}] ✅ Serving days={days} from cache")
        return cached

    try:
        # 1. Lấy lịch sử giá từ CoinGecko (cho chart)
        # - 24h (days=1)  → không set interval → CoinGecko tự trả hourly/5min data
        # - 7d  (days=7)  → interval=daily
        # - 30d (days=30) → interval=daily
        url = f"{COINGECKO_BASE_URL}/coins/{coin_id}/market_chart"
        if days <= 1:
            params = {"vs_currency": "usd", "days": 1}
        else:
            params = {"vs_currency": "usd", "days": days, "interval": "daily"}

        response = requests.get(url, params=params, timeout=15)

        if response.status_code == 429:
            raise HTTPException(status_code=429, detail="CoinGecko rate limited — try again in 60s")

        if response.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"CoinGecko API error: {response.status_code}",
            )

        chart_data = response.json()
        history = [
            {"timestamp": int(p[0]), "price": p[1]}
            for p in chart_data.get("prices", [])
        ]

        # Giới hạn điểm dữ liệu hợp lý theo từng range
        max_points = 288 if days <= 1 else (days + 2)
        history = history[-max_points:]

        # 2. LSTM Forecast
        forecast_data = None
        if coin_id in model_service.models:
            recent = model_service.get_recent_prices_from_csv(coin_id)
            if len(recent) >= 60:
                forecast_data = model_service.predict(coin_id, recent)

        # 3. Lấy evaluation metrics
        eval_metrics = model_service.eval_metrics.get(coin_id, {})

        result = {
            "success": True,
            "data": {
                "coinId": coin_id,
                "symbol": protocol["symbol"],
                "name": protocol["name"],
                "currentPrice": history[-1]["price"] if history else 0,
                "history": history,
                "days": days,
                "modelName": "LSTM (Deep Learning)",
                "confidence": forecast_data["confidence_r2"] if forecast_data else 0,
                "trend": forecast_data["trend"] if forecast_data else "neutral",
                "forecasts": forecast_data["forecasts"] if forecast_data else [],
                "evaluation": eval_metrics.get("metrics", {}),
            },
        }
        cache_set(cache_key, result, FORECAST_TTL)
        return result

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Forecast API error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/models")
async def get_models_info():
    """
    Lấy thông tin tất cả models đã train.
    Hữu ích cho phần báo cáo.
    """
    models_info = []

    for protocol in PROTOCOLS:
        coin_id = protocol["id"]
        is_loaded = coin_id in model_service.models
        meta = model_service.metadata.get(coin_id, {})
        eval_m = model_service.eval_metrics.get(coin_id, {})

        models_info.append({
            "coin_id": coin_id,
            "symbol": protocol["symbol"],
            "name": protocol["name"],
            "is_loaded": is_loaded,
            "training_metadata": meta,
            "evaluation_metrics": eval_m.get("metrics", {}),
        })

    return {
        "success": True,
        "total_loaded": model_service.loaded_count,
        "total_protocols": len(PROTOCOLS),
        "models": models_info,
    }


# ====================================
# RUN SERVER
# ====================================

if __name__ == "__main__":
    import uvicorn

    print("🚀 Starting CryptoForecast AI Backend...")
    print(f"📡 Server: http://{API_HOST}:{API_PORT}")
    print(f"📖 API Docs: http://localhost:{API_PORT}/docs")

    uvicorn.run(
        "app.main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True,
    )
