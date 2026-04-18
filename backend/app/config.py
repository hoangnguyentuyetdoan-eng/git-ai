"""
====================================
CryptoForecast AI — Configuration
====================================
Cấu hình chung cho toàn bộ pipeline ML.
"""

import os

# ====================================
# ĐƯỜNG DẪN THƯ MỤC
# ====================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Thư mục dữ liệu thô (CSV từ CoinGecko)
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")

# Thư mục dữ liệu đã xử lý (sequences cho LSTM)
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

# Thư mục lưu model đã train
MODELS_DIR = os.path.join(BASE_DIR, "models", "saved")

# Thư mục lưu evaluation results
EVAL_DIR = os.path.join(BASE_DIR, "models", "evaluation")

# ====================================
# 10 PROTOCOLS HÀNG ĐẦU
# ====================================
PROTOCOLS = [
    {"id": "bitcoin",       "symbol": "BTC",  "name": "Bitcoin"},
    {"id": "ethereum",      "symbol": "ETH",  "name": "Ethereum"},
    {"id": "binancecoin",   "symbol": "BNB",  "name": "BNB"},
    {"id": "solana",        "symbol": "SOL",  "name": "Solana"},
    {"id": "ripple",        "symbol": "XRP",  "name": "XRP"},
    {"id": "cardano",       "symbol": "ADA",  "name": "Cardano"},
    {"id": "avalanche-2",   "symbol": "AVAX", "name": "Avalanche"},
    {"id": "polkadot",      "symbol": "DOT",  "name": "Polkadot"},
    {"id": "chainlink",     "symbol": "LINK", "name": "Chainlink"},
    {"id": "matic-network", "symbol": "MATIC","name": "Polygon"},
]

# ====================================
# COINGECKO API
# ====================================
COINGECKO_BASE_URL = "https://api.coingecko.com/api/v3"

# Số ngày lịch sử để thu thập (365 ngày = 1 năm)
HISTORY_DAYS = 365

# ====================================
# LSTM MODEL HYPERPARAMETERS
# ====================================

# Số bước thời gian quá khứ dùng làm input (60 ngày)
SEQUENCE_LENGTH = 60

# Tỷ lệ train/test split
TRAIN_RATIO = 0.8

# LSTM architecture
LSTM_UNITS_1 = 128      # Số neurons LSTM layer 1
LSTM_UNITS_2 = 64       # Số neurons LSTM layer 2
DROPOUT_RATE = 0.2      # Tỷ lệ dropout để tránh overfitting
DENSE_UNITS = 32        # Neurons ở Dense layer

# Training params
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# ====================================
# FORECAST HORIZONS
# ====================================
# Dự đoán bao nhiêu ngày trong tương lai
FORECAST_DAYS = [1, 3, 7]  # 1 ngày, 3 ngày, 7 ngày

# ====================================
# FASTAPI SERVER
# ====================================
API_HOST = "0.0.0.0"
API_PORT = 8000
