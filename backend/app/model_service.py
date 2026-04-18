"""
====================================================
MODEL SERVICE — Tải & sử dụng mô hình LSTM
====================================================

Service này chịu trách nhiệm:
1. Tải tất cả mô hình LSTM đã train khi server khởi động
2. Tải scaler để chuyển đổi giá
3. Thực hiện dự đoán (inference) cho từng coin
4. Dự đoán nhiều bước (multi-step) cho 1, 3, 7 ngày

Đây là cầu nối giữa API endpoints và mô hình ML.
"""

import os
import json
import numpy as np
import joblib
from datetime import datetime
from typing import Optional

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["KERAS_BACKEND"] = "tensorflow"
from keras.models import load_model

from .config import (
    MODELS_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    EVAL_DIR,
    PROTOCOLS,
    SEQUENCE_LENGTH,
    FORECAST_DAYS,
)


class ModelService:
    """
    Service quản lý tất cả mô hình LSTM.

    Attributes:
        models: Dict chứa mô hình Keras cho từng coin
        scalers: Dict chứa MinMaxScaler cho từng coin
        metadata: Dict chứa metadata training cho từng coin
    """

    def __init__(self):
        self.models = {}       # {coin_id: keras.Model}
        self.scalers = {}      # {coin_id: MinMaxScaler}
        self.metadata = {}     # {coin_id: dict}
        self.eval_metrics = {} # {coin_id: dict}
        self._loaded = False

    def load_all_models(self):
        """
        Tải tất cả mô hình đã train.
        Gọi 1 lần khi server khởi động.
        """
        print("=" * 50)
        print("🧠 Loading LSTM Models...")
        print("=" * 50)

        for protocol in PROTOCOLS:
            coin_id = protocol["id"]
            symbol = protocol["symbol"]

            model_path = os.path.join(MODELS_DIR, f"{coin_id}_model.keras")
            scaler_path = os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_scaler.pkl")
            meta_path = os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_metadata.json")
            eval_path = os.path.join(EVAL_DIR, f"{coin_id}_metrics.json")

            if not os.path.exists(model_path):
                print(f"  ⚠️ {symbol}: Model not found, skipping")
                continue

            try:
                # Tải model
                self.models[coin_id] = load_model(model_path)

                # Tải scaler
                if os.path.exists(scaler_path):
                    self.scalers[coin_id] = joblib.load(scaler_path)

                # Tải metadata
                if os.path.exists(meta_path):
                    with open(meta_path, "r") as f:
                        self.metadata[coin_id] = json.load(f)

                # Tải evaluation metrics
                if os.path.exists(eval_path):
                    with open(eval_path, "r") as f:
                        self.eval_metrics[coin_id] = json.load(f)

                print(f"  ✅ {symbol}: Model loaded ({model_path})")

            except Exception as e:
                print(f"  ❌ {symbol}: Error loading - {e}")

        self._loaded = True
        print(f"\n📊 Total models loaded: {len(self.models)}/{len(PROTOCOLS)}")

    def predict(self, coin_id: str, recent_prices: list[float]) -> dict:
        """
        Dự đoán giá cho 1, 3, 7 ngày tới.

        Sử dụng kỹ thuật recursive multi-step prediction:
        - Dùng 60 giá gần nhất để dự đoán ngày 1
        - Thêm giá dự đoán ngày 1 vào input, dự đoán ngày 2
        - Lặp lại cho đến hết các horizons

        Parameters:
            coin_id (str): ID coin
            recent_prices (list): Ít nhất 60 giá gần nhất

        Returns:
            dict: Kết quả dự đoán
        """
        if coin_id not in self.models:
            raise ValueError(f"Model for {coin_id} not loaded")

        if len(recent_prices) < SEQUENCE_LENGTH:
            raise ValueError(
                f"Need at least {SEQUENCE_LENGTH} prices, got {len(recent_prices)}"
            )

        model = self.models[coin_id]
        scaler = self.scalers[coin_id]

        # Lấy 60 giá gần nhất
        last_prices = np.array(recent_prices[-SEQUENCE_LENGTH:]).reshape(-1, 1)

        # Chuẩn hóa
        scaled_prices = scaler.transform(last_prices)

        # Recursive prediction cho nhiều ngày
        current_sequence = scaled_prices.flatten().tolist()
        predictions = []

        max_days = max(FORECAST_DAYS)

        for day in range(1, max_days + 1):
            # Tạo input: 60 giá gần nhất
            input_seq = np.array(current_sequence[-SEQUENCE_LENGTH:])
            input_seq = input_seq.reshape(1, SEQUENCE_LENGTH, 1)

            # Dự đoán
            pred_scaled = model.predict(input_seq, verbose=0)[0, 0]

            # Inverse transform
            pred_price = scaler.inverse_transform([[pred_scaled]])[0, 0]

            # Thêm vào kết quả nếu nằm trong horizons
            if day in FORECAST_DAYS:
                current_price = recent_prices[-1]
                change_pct = ((pred_price - current_price) / current_price) * 100

                predictions.append({
                    "day": day,
                    "label": f"{day} Day{'s' if day > 1 else ''}",
                    "predicted_price": round(float(pred_price), 2),
                    "change_percent": round(float(change_pct), 2),
                    "direction": "up" if change_pct >= 0 else "down",
                })

            # Thêm giá dự đoán vào sequence cho bước tiếp theo
            current_sequence.append(pred_scaled)

        # Xác định trend
        if len(predictions) >= 2:
            short_term = predictions[0]["direction"]
            long_term = predictions[-1]["direction"]
            if short_term == "up" and long_term == "up":
                trend = "bullish"
            elif short_term == "down" and long_term == "down":
                trend = "bearish"
            else:
                trend = "neutral"
        else:
            trend = "neutral"

        # R² score từ evaluation
        r2 = 0.0
        if coin_id in self.eval_metrics:
            r2 = self.eval_metrics[coin_id].get("metrics", {}).get("R2_Score", 0.0)

        return {
            "coin_id": coin_id,
            "model_name": "LSTM (Deep Learning)",
            "confidence_r2": r2,
            "trend": trend,
            "forecasts": predictions,
        }

    def get_recent_prices_from_csv(self, coin_id: str) -> list[float]:
        """
        Đọc 60 giá gần nhất từ file CSV đã thu thập.

        Parameters:
            coin_id: ID coin

        Returns:
            list: 60 giá gần nhất
        """
        csv_path = os.path.join(DATA_RAW_DIR, f"{coin_id}.csv")
        if not os.path.exists(csv_path):
            return []

        import pandas as pd
        df = pd.read_csv(csv_path)
        prices = df["price"].tolist()
        return prices[-SEQUENCE_LENGTH:]

    @property
    def loaded_count(self) -> int:
        return len(self.models)

    @property
    def is_loaded(self) -> bool:
        return self._loaded


# Singleton instance
model_service = ModelService()
