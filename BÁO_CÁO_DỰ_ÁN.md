# BÁO CÁO DỰ ÁN: HỆ THỐNG DỰ ĐOÁN GIÁ CRYPTO BẰNG DEEP LEARNING

## CryptoForecast AI — Real-Time Price Predictions

---

> **Tóm tắt:** Hệ thống ứng dụng mô hình **LSTM (Long Short-Term Memory)** — một kiến trúc mạng nơ-ron hồi quy (Recurrent Neural Network) — để dự đoán giá của 10 đồng tiền mã hóa (cryptocurrency) hàng đầu thị trường. Hệ thống được xây dựng theo kiến trúc Full-Stack hiện đại với **Python FastAPI** (backend ML) và **Next.js React** (frontend), cung cấp giao diện real-time với biểu đồ tương tác và dự đoán giá cho 1, 3, 7 ngày tới.

---

## Mục lục

1. [Giới thiệu bài toán](#1-giới-thiệu-bài-toán)
2. [Kiến trúc hệ thống](#2-kiến-trúc-hệ-thống)
3. [Nguồn dữ liệu](#3-nguồn-dữ-liệu)
4. [Pipeline xử lý dữ liệu](#4-pipeline-xử-lý-dữ-liệu)
5. [Mô hình LSTM — Lý thuyết & Kiến trúc](#5-mô-hình-lstm--lý-thuyết--kiến-trúc)
6. [Quá trình huấn luyện](#6-quá-trình-huấn-luyện)
7. [Đánh giá mô hình](#7-đánh-giá-mô-hình)
8. [Hệ thống dự đoán (Inference)](#8-hệ-thống-dự-đoán-inference)
9. [Frontend & Giao diện người dùng](#9-frontend--giao-diện-người-dùng)
10. [API Endpoints](#10-api-endpoints)
11. [Công nghệ sử dụng](#11-công-nghệ-sử-dụng)
12. [Cấu trúc dự án](#12-cấu-trúc-dự-án)
13. [Hướng dẫn triển khai](#13-hướng-dẫn-triển-khai)
14. [Hạn chế & Hướng phát triển](#14-hạn-chế--hướng-phát-triển)

---

## 1. Giới thiệu bài toán

### 1.1. Bối cảnh

Thị trường tiền mã hóa (cryptocurrency) là một thị trường tài chính hoạt động **24/7**, có tính biến động cao (high volatility) và chịu ảnh hưởng bởi nhiều yếu tố phức tạp: tâm lý thị trường, tin tức vĩ mô, khối lượng giao dịch, và hành vi đám đông. Việc dự đoán giá crypto là bài toán **hồi quy chuỗi thời gian (Time Series Regression)** — một lĩnh vực nghiên cứu quan trọng trong Machine Learning.

### 1.2. Mục tiêu

| Mục tiêu | Mô tả |
|---|---|
| **Dự đoán giá** | Dự đoán giá 10 đồng crypto hàng đầu cho 1, 3, 7 ngày tới |
| **Real-time** | Cập nhật dữ liệu thị trường mỗi 60 giây |
| **Trực quan hóa** | Biểu đồ tương tác hiển thị lịch sử giá + dự đoán |
| **Đánh giá chất lượng** | Đo lường chính xác bằng MSE, RMSE, MAE, MAPE, R² |

### 1.3. Danh sách 10 Protocols được theo dõi

| # | Tên | Symbol | CoinGecko ID |
|---|---|---|---|
| 1 | Bitcoin | BTC | `bitcoin` |
| 2 | Ethereum | ETH | `ethereum` |
| 3 | BNB | BNB | `binancecoin` |
| 4 | Solana | SOL | `solana` |
| 5 | XRP | XRP | `ripple` |
| 6 | Cardano | ADA | `cardano` |
| 7 | Avalanche | AVAX | `avalanche-2` |
| 8 | Polkadot | DOT | `polkadot` |
| 9 | Chainlink | LINK | `chainlink` |
| 10 | Polygon | MATIC | `matic-network` |

---

## 2. Kiến trúc hệ thống

Hệ thống được thiết kế theo kiến trúc **Microservice** gồm 2 thành phần chính:

```
┌──────────────────────────────────────────────────────────┐
│                      CLIENT (Browser)                     │
│                    Next.js React Frontend                 │
│   ┌──────────┐  ┌──────────┐  ┌────────────────────┐     │
│   │Dashboard │  │CoinDetail│  │  ForecastChart.tsx  │     │
│   │  Page    │  │   Page   │  │    (Chart.js)       │     │
│   └────┬─────┘  └────┬─────┘  └────────────────────┘     │
│        │              │                                    │
│   ┌────▼──────────────▼──────────────────────────────┐    │
│   │           Next.js API Routes (Proxy)              │    │
│   │   /api/prices    /api/forecast    /api/health     │    │
│   └─────────┬───────────────┬────────────────────────┘    │
└─────────────┼───────────────┼────────────────────────────┘
              │               │
         HTTP │          HTTP │
              │               │
┌─────────────▼───────────────▼────────────────────────────┐
│              PYTHON ML BACKEND (FastAPI)                   │
│   ┌───────────────────────────────────────────────┐       │
│   │              ModelService (Singleton)           │       │
│   │  ┌─────────┐  ┌─────────┐  ┌──────────────┐  │       │
│   │  │  LSTM   │  │ MinMax  │  │  Evaluation   │  │       │
│   │  │ Models  │  │ Scalers │  │   Metrics     │  │       │
│   │  │(Keras)  │  │(sklearn)│  │  (JSON)       │  │       │
│   │  └─────────┘  └─────────┘  └──────────────┘  │       │
│   └───────────────────────────────────────────────┘       │
│                                                            │
│   ┌───────────────────────────────────────────────┐       │
│   │              CoinGecko API Client              │       │
│   │         (Giá real-time + Lịch sử giá)          │       │
│   └──────────────────────┬────────────────────────┘       │
└──────────────────────────┼────────────────────────────────┘
                           │
                    HTTPS   │
                           │
              ┌────────────▼──────────────┐
              │    CoinGecko Public API    │
              │   (Free, no API key)       │
              └───────────────────────────┘
```

### Luồng dữ liệu chính:

1. **Frontend** gửi request tới **Next.js API Route** (proxy)
2. **Next.js proxy** chuyển tiếp tới **Python FastAPI backend**
3. **FastAPI** lấy giá real-time từ **CoinGecko**, kết hợp với **LSTM prediction**
4. Kết quả trả về cho frontend hiển thị trên **biểu đồ Chart.js**

### Cơ chế Fallback:

Khi Python backend không khả dụng, Next.js tự gọi trực tiếp CoinGecko API và dùng **mô hình thống kê fallback** (EMA + Linear Regression) để duy trì dự đoán cơ bản.

---

## 3. Nguồn dữ liệu

### 3.1. CoinGecko API

- **URL:** `https://api.coingecko.com/api/v3`
- **Loại:** Public API miễn phí (không cần API key)
- **Rate Limit:** ~10-30 requests/phút (free tier)

### 3.2. Dữ liệu thu thập

Dữ liệu lịch sử **365 ngày** (1 năm) cho mỗi coin, bao gồm:

| Trường | Mô tả | Ví dụ |
|---|---|---|
| `timestamp` | Thời gian Unix (ms) | `1712620800000` |
| `date` | Ngày tháng | `2025-04-09` |
| `price` | Giá USD | `71,107.00` |
| `market_cap` | Vốn hóa thị trường | `1.42T` |
| `volume` | Khối lượng giao dịch 24h | `31.76B` |

### 3.3. Script thu thập: `01_collect_data.py`

```python
# Gọi CoinGecko API cho từng coin
url = f"{COINGECKO_BASE_URL}/coins/{coin_id}/market_chart"
params = {
    "vs_currency": "usd",
    "days": 365,          # 1 năm lịch sử
    "interval": "daily",  # Độ phân giải: 1 ngày
}
```

**Output:** 10 file CSV trong `data/raw/` (mỗi coin 1 file, ~365 dòng)

---

## 4. Pipeline xử lý dữ liệu

### 4.1. Tổng quan Pipeline

```
📥 Thu thập dữ liệu     →  🔧 Tiền xử lý     →  🧠 Huấn luyện     →  📊 Đánh giá
01_collect_data.py          02_preprocess.py       03_train_model.py     04_evaluate.py
     ↓                          ↓                       ↓                     ↓
  data/raw/*.csv           data/processed/         models/saved/        models/evaluation/
                           ├── *_X_train.npy       ├── *_model.keras    ├── *_metrics.json
                           ├── *_y_train.npy       └── *_history.json   └── *_prediction.png
                           ├── *_X_test.npy
                           ├── *_y_test.npy
                           ├── *_scaler.pkl
                           └── *_metadata.json
```

### 4.2. Bước 2: Tiền xử lý (`02_preprocess.py`)

#### a) Làm sạch dữ liệu (Data Cleaning)

```python
# Loại bỏ dòng trùng lặp theo ngày
df = df.drop_duplicates(subset=["date"], keep="last")

# Loại bỏ giá trị missing
df = df.dropna(subset=["price"])

# Loại bỏ giá = 0 (dữ liệu lỗi)  
df = df[df["price"] > 0]

# Sắp xếp theo thời gian tăng dần
df = df.sort_values("timestamp").reset_index(drop=True)
```

#### b) Chuẩn hóa dữ liệu (Normalization)

Sử dụng **MinMaxScaler** để chuẩn hóa giá về khoảng **[0, 1]**:

$$x_{scaled} = \frac{x - x_{min}}{x_{max} - x_{min}}$$

```python
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_prices = scaler.fit_transform(prices.reshape(-1, 1))
```

**Lý do:** Mạng LSTM hoạt động hiệu quả nhất khi input nằm trong khoảng [0, 1]. Sau khi dự đoán, dùng `scaler.inverse_transform()` để chuyển ngược về giá thực.

#### c) Tạo chuỗi thời gian (Sliding Window / Time Series Sequences)

Chuyển đổi dữ liệu giá thành dạng **supervised learning** bằng kỹ thuật **sliding window** với `window_size = 60`:

```
Ngày 1  → Ngày 60   ⟹  Dự đoán Ngày 61
Ngày 2  → Ngày 61   ⟹  Dự đoán Ngày 62  
Ngày 3  → Ngày 62   ⟹  Dự đoán Ngày 63
...
```

```python
SEQUENCE_LENGTH = 60  # Dùng 60 ngày quá khứ

for i in range(SEQUENCE_LENGTH, len(data)):
    X.append(data[i - SEQUENCE_LENGTH : i, 0])  # 60 giá quá khứ (input)
    y.append(data[i, 0])                         # Giá ngày tiếp theo (target)

# Reshape cho LSTM: (samples, timesteps, features)
X = X.reshape(X.shape[0], X.shape[1], 1)
# Kết quả: X.shape = (n_samples, 60, 1)
```

#### d) Chia tập Train/Test

```python
TRAIN_RATIO = 0.8  # 80% train, 20% test

split_idx = int(len(X) * TRAIN_RATIO)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]
```

> **Lưu ý quan trọng:** Với dữ liệu chuỗi thời gian, **KHÔNG** được shuffle (xáo trộn). Dữ liệu phải giữ nguyên thứ tự thời gian: dữ liệu cũ → train, dữ liệu mới → test. Nếu shuffle, model sẽ "nhìn trước tương lai" → overfitting nghiêm trọng.

---

## 5. Mô hình LSTM — Lý thuyết & Kiến trúc

### 5.1. Tại sao chọn LSTM?

**LSTM (Long Short-Term Memory)** là một biến thể nâng cao của **RNN (Recurrent Neural Network)**, được thiết kế đặc biệt để giải quyết bài toán **vanishing gradient** — vấn đề khiến RNN thông thường không thể học được các phụ thuộc dài hạn (long-term dependencies) trong chuỗi thời gian.

| Đặc điểm | RNN thường | LSTM |
|---|---|---|
| Nhớ ngắn hạn |  Tốt |  Tốt |
| Nhớ dài hạn |  Yếu (vanishing gradient) |  Mạnh |
| Điều khiển thông tin |  Không có |  3 cổng (gates) |
| Phù hợp time series |  Hạn chế |  Rất phù hợp |

### 5.2. Cấu trúc một ô LSTM (LSTM Cell)

Mỗi ô LSTM có **3 cổng (gates)** điều khiển luồng thông tin:

```
                    ┌──────────────────────────────┐
                    │         LSTM Cell              │
  ┌──────┐          │                                │
  │ x(t) │──────────┤  ┌─────────┐                  │
  │input │          │  │ Forget   │  f(t) = σ(Wf·[h(t-1), x(t)] + bf)
  └──────┘          │  │  Gate    │  → Quyết định QUÊN thông tin cũ
                    │  └────┬────┘                   │
  ┌──────┐          │       │                        │
  │h(t-1)│──────────┤  ┌────▼────┐                  │
  │hidden│          │  │ Input   │  i(t) = σ(Wi·[h(t-1), x(t)] + bi)
  │state │          │  │  Gate   │  → Quyết định LƯU thông tin mới
  └──────┘          │  └────┬────┘                   │
                    │       │                        │
  ┌──────┐          │  ┌────▼────┐                  │   ┌──────┐
  │C(t-1)│──────────┤  │ Cell    │  C(t) = f(t)·C(t-1) + i(t)·C̃(t)──→│ C(t) │
  │cell  │          │  │ State   │  → Bộ nhớ dài hạn│   │cell  │
  │state │          │  └────┬────┘                  │   │state │
  └──────┘          │       │                        │   └──────┘
                    │  ┌────▼────┐                  │
                    │  │ Output  │  o(t) = σ(Wo·[h(t-1), x(t)] + bo)
                    │  │  Gate   │  → Quyết định OUTPUT│
                    │  └────┬────┘                  │   ┌──────┐
                    │       │                        │──→│ h(t) │
                    │       └── h(t) = o(t)·tanh(C(t))  │hidden│
                    └──────────────────────────────┘   └──────┘
```

**Ba cổng LSTM giải thích:**

| Cổng | Hàm kích hoạt | Chức năng |
|---|---|---|
| **Forget Gate** (f) | Sigmoid σ | Quyết định thông tin nào từ cell state cũ sẽ bị **xóa bỏ** |
| **Input Gate** (i) | Sigmoid σ | Quyết định thông tin mới nào sẽ được **lưu trữ** vào cell state |
| **Output Gate** (o) | Sigmoid σ | Quyết định phần nào của cell state sẽ được **xuất ra** làm output |

### 5.3. Kiến trúc mạng trong dự án

```
           ┌─────────────────────────────────────────────┐
           │            Model Architecture                │
           │                                              │
  Input    │  ┌────────────────────────────────────────┐  │
  (60, 1)  │  │  Input Layer                            │  │
           │  │  shape = (60, 1)                        │  │
           │  └──────────────┬─────────────────────────┘  │
           │                 │                             │
           │  ┌──────────────▼─────────────────────────┐  │
           │  │  LSTM Layer 1                           │  │
           │  │  128 neurons, return_sequences=True     │  │
           │  │  → Trích xuất đặc trưng thời gian      │  │
           │  └──────────────┬─────────────────────────┘  │
           │                 │                             │
           │  ┌──────────────▼─────────────────────────┐  │
           │  │  Dropout Layer 1                        │  │
           │  │  rate = 0.2 (bỏ ngẫu nhiên 20% neuron) │  │
           │  │  → Chống overfitting                    │  │
           │  └──────────────┬─────────────────────────┘  │
           │                 │                             │
           │  ┌──────────────▼─────────────────────────┐  │
           │  │  LSTM Layer 2                           │  │
           │  │  64 neurons, return_sequences=False     │  │
           │  │  → Tổng hợp đặc trưng                  │  │
           │  └──────────────┬─────────────────────────┘  │
           │                 │                             │
           │  ┌──────────────▼─────────────────────────┐  │
           │  │  Dropout Layer 2                        │  │
           │  │  rate = 0.2                             │  │
           │  └──────────────┬─────────────────────────┘  │
           │                 │                             │
           │  ┌──────────────▼─────────────────────────┐  │
           │  │  Dense Layer                            │  │
           │  │  32 neurons, activation='relu'          │  │
           │  │  → Chuyển đổi phi tuyến                │  │
           │  └──────────────┬─────────────────────────┘  │
           │                 │                             │
           │  ┌──────────────▼─────────────────────────┐  │
  Output   │  │  Output Layer                           │  │
  (1,)     │  │  1 neuron (giá dự đoán)                │  │
           │  └────────────────────────────────────────┘  │
           └─────────────────────────────────────────────┘
```

### 5.4. Giải thích kiến trúc

| Thành phần | Cấu hình | Giải thích |
|---|---|---|
| **Input** | shape `(60, 1)` | 60 ngày giá quá khứ, 1 feature (price) |
| **LSTM 1** | 128 units, `return_sequences=True` | Layer đầu xuất toàn bộ chuỗi → truyền cho LSTM 2 |
| **LSTM 2** | 64 units, `return_sequences=False` | Layer cuối chỉ xuất hidden state cuối cùng |
| **Dropout** | rate = 0.2 | Ngẫu nhiên tắt 20% neuron mỗi lần train → chống overfitting |
| **Dense** | 32 units, ReLU | Lớp fully-connected chuyển đổi phi tuyến |
| **Output** | 1 unit, linear | Xuất 1 giá trị: giá dự đoán ngày tiếp theo |

---

## 6. Quá trình huấn luyện

### 6.1. Hyperparameters

| Parameter | Giá trị | Giải thích |
|---|---|---|
| **Sequence Length** | 60 | Dùng 60 ngày quá khứ để dự đoán |
| **LSTM Units 1** | 128 | Số neuron ở lớp LSTM thứ nhất |
| **LSTM Units 2** | 64 | Số neuron ở lớp LSTM thứ hai |
| **Dropout Rate** | 0.2 | Tỷ lệ dropout (20%) |
| **Dense Units** | 32 | Số neuron ở lớp Dense |
| **Learning Rate** | 0.001 | Tốc độ học ban đầu |
| **Optimizer** | Adam | Adaptive Moment Estimation |
| **Loss Function** | MSE | Mean Squared Error |
| **Batch Size** | 32 | Số mẫu mỗi batch |
| **Max Epochs** | 50 | Số epoch tối đa |
| **Train/Test Split** | 80/20 | Tỷ lệ chia dữ liệu |

### 6.2. Hàm mất mát (Loss Function)

Sử dụng **Mean Squared Error (MSE)**:

$$MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

Trong đó:
- $y_i$: Giá thực tế
- $\hat{y}_i$: Giá dự đoán
- $n$: Số mẫu

MSE phù hợp cho bài toán **regression** vì nó phạt nặng các dự đoán sai lệch lớn (do bình phương).

### 6.3. Thuật toán tối ưu: Adam

**Adam (Adaptive Moment Estimation)** kết hợp ưu điểm của Momentum và RMSProp:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t \quad \text{(Momentum)}$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \quad \text{(RMSProp)}$$
$$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

- Learning rate ban đầu: `0.001`
- Tự động điều chỉnh learning rate cho từng parameter

### 6.4. Callbacks

| Callback | Cấu hình | Mục đích |
|---|---|---|
| **EarlyStopping** | `patience=10`, `restore_best_weights=True` | Dừng sớm nếu `val_loss` không giảm sau 10 epoch, khôi phục weights tốt nhất |
| **ReduceLROnPlateau** | `factor=0.5`, `patience=5`, `min_lr=1e-6` | Giảm learning rate xuống 50% nếu `val_loss` không giảm sau 5 epoch |

### 6.5. Code huấn luyện chính

```python
model = Sequential([
    Input(shape=(60, 1)),
    LSTM(128, return_sequences=True, name="lstm_layer_1"),
    Dropout(0.2, name="dropout_1"),
    LSTM(64, return_sequences=False, name="lstm_layer_2"),
    Dropout(0.2, name="dropout_2"),
    Dense(32, activation="relu", name="dense_layer"),
    Dense(1, name="output_layer"),
])

optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss="mean_squared_error", metrics=["mae"])

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stopping, reduce_lr],
)
```

---

## 7. Đánh giá mô hình

### 7.1. Các chỉ số đánh giá (Evaluation Metrics)

| Metric | Công thức | Ý nghĩa |
|---|---|---|
| **MSE** | $\frac{1}{n}\sum(y_i - \hat{y}_i)^2$ | Trung bình bình phương sai số. Càng nhỏ càng tốt |
| **RMSE** | $\sqrt{MSE}$ | Căn bậc hai MSE — cùng đơn vị với giá (USD) |
| **MAE** | $\frac{1}{n}\sum\|y_i - \hat{y}_i\|$ | Trung bình giá trị tuyệt đối sai số. Ít nhạy với outlier hơn MSE |
| **MAPE** | $\frac{100\%}{n}\sum\frac{\|y_i - \hat{y}_i\|}{y_i}$ | Sai số phần trăm trung bình. Dễ hiểu: "sai bao nhiêu %?" |
| **R² Score** | $1 - \frac{SS_{res}}{SS_{tot}}$ | Hệ số xác định. R²=1 là hoàn hảo, R²=0 là tệ như dự đoán trung bình |

### 7.2. Quy trình đánh giá

```python
# 1. Dự đoán trên tập test
y_pred_scaled = model.predict(X_test)

# 2. Chuyển về giá thực (inverse transform)
y_test_actual = scaler.inverse_transform(y_test)
y_pred_actual = scaler.inverse_transform(y_pred_scaled)

# 3. Tính metrics
mse  = mean_squared_error(y_test_actual, y_pred_actual)
rmse = sqrt(mse)
mae  = mean_absolute_error(y_test_actual, y_pred_actual)
mape = mean(|y_true - y_pred| / |y_true|) × 100
r2   = r2_score(y_test_actual, y_pred_actual)
```

### 7.3. Biểu đồ đánh giá

Script `04_evaluate.py` tự động sinh 2 loại biểu đồ cho mỗi coin:

1. **Actual vs Predicted:** Biểu đồ đường so sánh giá thực và giá dự đoán trên tập test
2. **Prediction Error:** Biểu đồ cột thể hiện sai số dự đoán (Actual - Predicted) theo thời gian

Các biểu đồ được lưu tại `models/evaluation/{coin_id}_prediction.png`

---

## 8. Hệ thống dự đoán (Inference)

### 8.1. Kỹ thuật dự đoán nhiều bước (Recursive Multi-Step Prediction)

Mô hình LSTM được train để dự đoán **1 ngày tiếp theo**. Để dự đoán **3 ngày** và **7 ngày**, sử dụng kỹ thuật **recursive** (đệ quy):

```
Bước 1: Input [Ngày 1 → Ngày 60]  →  Dự đoán Ngày 61 ✓
Bước 2: Input [Ngày 2 → Ngày 61*] →  Dự đoán Ngày 62
Bước 3: Input [Ngày 3 → Ngày 62*] →  Dự đoán Ngày 63 ✓
  ...
Bước 7: Input [Ngày 7 → Ngày 66*] →  Dự đoán Ngày 67 ✓

(* = giá dự đoán từ bước trước, không phải giá thực)
```

```python
current_sequence = scaled_prices[-60:]  # 60 giá gần nhất

for day in range(1, 8):  # Dự đoán 7 ngày
    input_seq = current_sequence[-60:]
    input_seq = input_seq.reshape(1, 60, 1)
    
    pred_scaled = model.predict(input_seq)[0, 0]
    pred_price = scaler.inverse_transform([[pred_scaled]])[0, 0]
    
    if day in [1, 3, 7]:  # Lưu kết quả cho các mốc cần dự đoán
        predictions.append({
            "day": day,
            "predicted_price": pred_price,
            "change_percent": ((pred_price - current_price) / current_price) * 100,
            "direction": "up" if pred_price >= current_price else "down",
        })
    
    # Thêm giá dự đoán vào sequence cho bước tiếp theo
    current_sequence.append(pred_scaled)
```

### 8.2. Xác định xu hướng (Trend Detection)

```python
if short_term == "up" AND long_term == "up":
    trend = "bullish"   # 🟢 Tăng giá
elif short_term == "down" AND long_term == "down":
    trend = "bearish"   # 🔴 Giảm giá
else:
    trend = "neutral"   # ⚪ Đi ngang
```

### 8.3. ModelService — Singleton Pattern

```python
class ModelService:
    """Quản lý tất cả mô hình LSTM."""
    
    def __init__(self):
        self.models = {}       # {coin_id: keras_model}
        self.scalers = {}      # {coin_id: MinMaxScaler}
        self.metadata = {}     # {coin_id: training_info}
        self.eval_metrics = {} # {coin_id: evaluation_results}
    
    def load_all_models(self):
        """Tải tất cả 10 models khi server khởi động."""
        for protocol in PROTOCOLS:
            model = load_model(f"models/saved/{coin_id}_model.keras")
            scaler = joblib.load(f"data/processed/{coin_id}_scaler.pkl")
            ...
    
    def predict(self, coin_id, recent_prices):
        """Dự đoán giá cho 1, 3, 7 ngày tới."""
        ...

# Singleton instance — chỉ tải model 1 lần
model_service = ModelService()
```

---

## 9. Frontend & Giao diện người dùng

### 9.1. Trang chủ — Dashboard

| Thành phần | Mô tả |
|---|---|
| **Hero Section** | Tiêu đề + giới thiệu ngắn |
| **Market Overview Bar** | Tổng market cap, volume 24h, % thay đổi trung bình, số coin bullish |
| **Cards Grid** | 10 card hiển thị giá real-time + sparkline 7 ngày + dự đoán LSTM |

Mỗi **PriceCard** hiển thị:
- Logo + tên coin + symbol + rank
- Giá hiện tại + % thay đổi 24h
- Biểu đồ sparkline 7 ngày (Chart.js)
- Dự đoán AI: giá 1 ngày, 3 ngày, 7 ngày + confidence R²

### 9.2. Trang chi tiết — Coin Detail

| Thành phần | Mô tả |
|---|---|
| **Source Badge** | Hiển thị "🧠 LSTM Deep Learning" hoặc "⚡ Statistical Fallback" |
| **Coin Header** | Logo + tên + rank + giá hiện tại + % thay đổi |
| **Stats Grid** | Market Cap, Volume, High/Low 24h, AI Trend, Model R² |
| **Evaluation Metrics** | RMSE, MAE, MAPE, R² Score (nếu có) |
| **Main Chart** | Biểu đồ giá lịch sử + dự đoán AI + confidence bands |
| **Forecast Grid** | Bảng dự đoán chi tiết cho từng ngày |
| **Model Info** | Mô tả về mô hình đang sử dụng |

### 9.3. Biểu đồ tương tác (ForecastChart)

- **24H:** Dữ liệu hourly (5 phút/điểm) — granularity cao
- **7D:** Dữ liệu daily 7 ngày — mặc định
- **30D:** Dữ liệu daily 30 ngày — tổng quan dài hạn

Khi đổi time range → **re-fetch API** với `days` phù hợp (1, 7, 30) và interval tự động điều chỉnh.

Biểu đồ hiển thị:
- **Đường cam:** Giá lịch sử (historical price)
- **Đường tím nét đứt:** Giá dự đoán AI (forecast)
- **Vùng tím nhạt:** Khoảng tin cậy (confidence bands ±3%)

---

## 10. API Endpoints

### 10.1. Python Backend (FastAPI — Port 8000)

| Method | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/api/health` | Kiểm tra trạng thái server + số models loaded |
| `GET` | `/api/prices` | Giá real-time 10 coins + LSTM forecast |
| `GET` | `/api/forecast/{coin_id}?days=30` | Forecast chi tiết + lịch sử giá cho chart |
| `GET` | `/api/models` | Thông tin tất cả models (metadata, metrics) |
| `GET` | `/docs` | Swagger UI tự động (FastAPI built-in) |

### 10.2. Next.js API Routes (Proxy — Port 3000)

| Method | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/api/prices` | Proxy tới Python backend, fallback CoinGecko trực tiếp |
| `GET` | `/api/forecast?coinId=bitcoin&days=30` | Proxy tới Python forecast API |

**Cơ chế caching:** API prices có in-memory cache 30 giây để tránh rate limit CoinGecko.

---

## 11. Công nghệ sử dụng

### 11.1. Backend (Python ML)

| Công nghệ | Version | Vai trò |
|---|---|---|
| **Python** | 3.10+ | Ngôn ngữ chính cho ML |
| **TensorFlow** | 2.16.1 | Backend cho Keras (GPU/CPU) |
| **Keras** | 3.4.1 | Framework Deep Learning (xây dựng LSTM) |
| **FastAPI** | 0.115.0 | Web framework cho API (async, high performance) |
| **scikit-learn** | 1.5.1 | MinMaxScaler, metrics đánh giá |
| **pandas** | 2.2.2 | Xử lý dữ liệu tabular (CSV) |
| **NumPy** | 1.26.4 | Tính toán ma trận, mảng số |
| **joblib** | 1.4.2 | Lưu/tải scaler objects |
| **Uvicorn** | 0.30.0 | ASGI server cho FastAPI |
| **Matplotlib** | — | Vẽ biểu đồ đánh giá |

### 11.2. Frontend (Web)

| Công nghệ | Version | Vai trò |
|---|---|---|
| **Next.js** | 16.2.3 | React framework (SSR, API Routes) |
| **React** | 19.2.4 | UI library |
| **TypeScript** | 5.x | Type-safe JavaScript |
| **Chart.js** | 4.5.1 | Thư viện biểu đồ tương tác |
| **chartjs-adapter-date-fns** | 3.0.0 | Plugin time scale cho Chart.js |
| **date-fns** | 4.1.0 | Thư viện xử lý ngày tháng |

### 11.3. API bên ngoài

| Service | Mô tả |
|---|---|
| **CoinGecko API** | Dữ liệu giá crypto real-time + lịch sử (miễn phí) |

---

## 12. Cấu trúc dự án

```
crypto-forecast/
├── 📄 BÁO_CÁO_DỰ_ÁN.md          ← File này
├── 📄 package.json                 ← Dependencies frontend (Next.js)
├── 📄 tsconfig.json                ← TypeScript config
│
├── 📂 src/                         ← SOURCE CODE FRONTEND
│   ├── 📂 app/                     ← Next.js App Router
│   │   ├── 📄 layout.tsx           ← Layout chung (Header, Footer, SEO)
│   │   ├── 📄 page.tsx             ← Trang chủ → Dashboard
│   │   ├── 📄 globals.css          ← CSS toàn cục (Dark theme, animations)
│   │   ├── 📂 api/                 ← Next.js API Routes (Proxy)
│   │   │   ├── 📂 prices/route.ts  ← GET /api/prices
│   │   │   └── 📂 forecast/route.ts← GET /api/forecast
│   │   └── 📂 coin/[coinId]/       ← Dynamic route
│   │       └── 📄 page.tsx         ← Trang chi tiết coin
│   │
│   ├── 📂 components/              ← React Components
│   │   ├── 📄 Dashboard.tsx        ← Dashboard chính
│   │   ├── 📄 PriceCard.tsx        ← Card hiển thị giá + forecast
│   │   ├── 📄 SparklineChart.tsx   ← Biểu đồ mini sparkline
│   │   ├── 📄 ForecastChart.tsx    ← Biểu đồ chính (lịch sử + dự đoán)
│   │   └── 📄 Header.tsx           ← Header (logo, thời gian live)
│   │
│   └── 📂 lib/                     ← Shared Libraries
│       ├── 📄 constants.ts         ← Protocols, Types, Interfaces
│       ├── 📄 api.ts               ← API helper functions
│       └── 📄 forecast.ts          ← Statistical fallback model (EMA+LR)
│
├── 📂 backend/                     ← SOURCE CODE BACKEND (Python ML)
│   ├── 📄 requirements.txt         ← Python dependencies
│   ├── 📂 app/                     ← FastAPI Application
│   │   ├── 📄 main.py              ← Server chính + API endpoints
│   │   ├── 📄 config.py            ← Cấu hình (hyperparams, paths)
│   │   ├── 📄 model_service.py     ← Service tải + inference models
│   │   └── 📄 schemas.py           ← Pydantic schemas cho API
│   │
│   ├── 📂 scripts/                 ← Pipeline ML (chạy lần lượt)
│   │   ├── 📄 01_collect_data.py   ← Bước 1: Thu thập dữ liệu
│   │   ├── 📄 02_preprocess.py     ← Bước 2: Tiền xử lý dữ liệu
│   │   ├── 📄 03_train_model.py    ← Bước 3: Huấn luyện LSTM
│   │   └── 📄 04_evaluate.py       ← Bước 4: Đánh giá mô hình
│   │
│   ├── 📂 data/                    ← Dữ liệu
│   │   ├── 📂 raw/                 ← CSV thô từ CoinGecko
│   │   └── 📂 processed/           ← Sequences + Scalers đã xử lý
│   │
│   └── 📂 models/                  ← Mô hình đã train
│       ├── 📂 saved/               ← .keras model files + training history
│       └── 📂 evaluation/          ← Metrics JSON + Biểu đồ PNG
```

---

## 13. Hướng dẫn triển khai

### 13.1. Yêu cầu hệ thống

- **Python** ≥ 3.10
- **Node.js** ≥ 18
- **RAM** ≥ 8GB (cho TensorFlow)
- **GPU** (tùy chọn, giúp train nhanh hơn, CPU cũng được)

### 13.2. Cài đặt & Chạy

```bash
# === BƯỚC 1: Backend Python ===
cd backend
pip install -r requirements.txt

# Chạy pipeline ML (chỉ cần 1 lần):
python scripts/01_collect_data.py    # Thu thập dữ liệu (~2 phút)
python scripts/02_preprocess.py      # Tiền xử lý (~30 giây)
python scripts/03_train_model.py     # Huấn luyện (~10-30 phút tùy GPU/CPU)
python scripts/04_evaluate.py        # Đánh giá (~2 phút)

# Khởi động API server:
python -m uvicorn app.main:app --reload --port 8000

# === BƯỚC 2: Frontend Next.js ===
cd ..   # Quay về thư mục gốc crypto-forecast
npm install
npm run dev   # → http://localhost:3000
```

### 13.3. Mô hình Fallback (Statistical)

Khi Python backend offline, hệ thống tự động chuyển sang mô hình thống kê gồm:
- **EMA (Exponential Moving Average):** Phát hiện xu hướng ngắn/dài hạn
- **Linear Regression:** Dự đoán baseline
- **Volatility bands:** Khoảng tin cậy dựa trên độ lệch chuẩn

---

## 14. Hạn chế & Hướng phát triển

### 14.1. Hạn chế hiện tại

| # | Hạn chế | Giải thích |
|---|---|---|
| 1 | **Chỉ dùng 1 feature (giá)** | Chưa sử dụng volume, market cap, sentiment, on-chain data |
| 2 | **Dữ liệu 1 năm** | Có thể không đủ cho một số pattern dài hạn |
| 3 | **Recursive multi-step** | Sai số tích lũy qua từng bước → dự đoán 7 ngày kém chính xác hơn 1 ngày |
| 4 | **CoinGecko rate limit** | Free API bị giới hạn → ảnh hưởng tần suất cập nhật |
| 5 | **Chưa tính yếu tố ngoại sinh** | Tin tức, quy định pháp luật, halving events, v.v. |

### 14.2. Hướng phát triển

| # | Cải tiến | Mô tả |
|---|---|---|
| 1 | **Multi-feature LSTM** | Thêm volume, RSI, MACD, Bollinger Bands làm input |
| 2 | **Transformer / Attention** | Thay LSTM bằng Temporal Fusion Transformer |
| 3 | **Ensemble Models** | Kết hợp LSTM + XGBoost + Prophet cho dự đoán đa mô hình |
| 4 | **Sentiment Analysis** | Phân tích cảm xúc từ Twitter/Reddit → thêm feature |
| 5 | **On-chain data** | Tích hợp dữ liệu blockchain: hash rate, active addresses, whale movements |
| 6 | **Auto-retrain** | Tự động train lại model khi có dữ liệu mới (scheduled) |
| 7 | **Multi-step direct** | Thay recursive bằng direct multi-output prediction |

---

## Tài liệu tham khảo

1. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation, 9(8), 1735–1780.
2. CoinGecko API Documentation — https://docs.coingecko.com/
3. Keras Documentation — https://keras.io/
4. Next.js Documentation — https://nextjs.org/docs
5. Chart.js Documentation — https://www.chartjs.org/docs/

---

> **Disclaimer / Tuyên bố miễn trừ:**  
> Các dự đoán giá trong hệ thống này chỉ mang tính **tham khảo** và **giáo dục**. Thị trường tiền mã hóa có tính biến động cao và không thể dự đoán hoàn toàn chính xác. Không nên sử dụng kết quả dự đoán này làm cơ sở duy nhất cho quyết định đầu tư tài chính.

---

*Được tạo bởi CryptoForecast AI Team — Cập nhật lần cuối: Tháng 4/2026*
