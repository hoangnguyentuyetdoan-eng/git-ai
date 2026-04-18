# CryptoForecast AI — Python ML Backend

## 📁 Cấu trúc thư mục

```
backend/
├── requirements.txt              # Thư viện Python cần cài
├── README.md                     # File này
│
├── app/                          # FastAPI server
│   ├── __init__.py
│   ├── config.py                 # Cấu hình (paths, hyperparameters)
│   ├── main.py                   # Server chính (API endpoints)
│   ├── model_service.py          # Service tải & sử dụng LSTM models
│   └── schemas.py                # Pydantic schemas
│
├── scripts/                      # Pipeline ML (chạy theo thứ tự)
│   ├── 01_collect_data.py        # Bước 1: Thu thập dữ liệu
│   ├── 02_preprocess.py          # Bước 2: Tiền xử lý
│   ├── 03_train_model.py         # Bước 3: Huấn luyện LSTM
│   └── 04_evaluate.py            # Bước 4: Đánh giá model
│
├── data/                         # Dữ liệu (tự tạo khi chạy scripts)
│   ├── raw/                      # CSV gốc từ CoinGecko
│   └── processed/                # Dữ liệu đã xử lý (numpy arrays)
│
└── models/                       # Models đã train (tự tạo khi chạy)
    ├── saved/                    # File .keras (LSTM models)
    └── evaluation/               # Kết quả đánh giá + biểu đồ
```

## 🚀 Hướng dẫn chạy

### 1. Cài đặt thư viện

```bash
cd backend
pip install -r requirements.txt
```

### 2. Chạy pipeline ML (theo thứ tự)

```bash
# Bước 1: Thu thập dữ liệu lịch sử 365 ngày cho 10 coins
python scripts/01_collect_data.py

# Bước 2: Tiền xử lý (chuẩn hóa, tạo sequences)
python scripts/02_preprocess.py

# Bước 3: Huấn luyện LSTM (có thể mất 10-30 phút tùy máy)
python scripts/03_train_model.py

# Bước 4: Đánh giá model (tính RMSE, MAE, R², vẽ chart)
python scripts/04_evaluate.py
```

### 3. Chạy FastAPI server

```bash
cd backend
python -m uvicorn app.main:app --reload --port 8000
```

API docs tại: http://localhost:8000/docs

### 4. Chạy frontend (terminal khác)

```bash
cd ..
npm run dev
```

Frontend tại: http://localhost:3000

## 📊 API Endpoints

| Method | Endpoint | Mô tả |
|--------|----------|--------|
| GET | `/api/health` | Kiểm tra trạng thái server |
| GET | `/api/prices` | Giá hiện tại + LSTM forecast |
| GET | `/api/forecast/{coin_id}` | Forecast chi tiết cho 1 coin |
| GET | `/api/models` | Thông tin tất cả models |
