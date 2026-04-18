"""
====================================================
BƯỚC 2: TIỀN XỬ LÝ DỮ LIỆU (PREPROCESSING)
====================================================

Script này sẽ:
1. Đọc dữ liệu thô từ data/raw/*.csv
2. Xử lý missing values
3. Chuẩn hóa dữ liệu bằng MinMaxScaler (scale về [0, 1])
4. Tạo chuỗi thời gian (sequences) cho LSTM:
   - Input X: 60 ngày giá quá khứ
   - Output y: giá ngày tiếp theo
5. Chia train/test (80/20)
6. Lưu kết quả vào data/processed/

Output cho mỗi coin:
    data/processed/{coin_id}_X_train.npy   — Input train
    data/processed/{coin_id}_y_train.npy   — Label train
    data/processed/{coin_id}_X_test.npy    — Input test
    data/processed/{coin_id}_y_test.npy    — Label test
    data/processed/{coin_id}_scaler.pkl    — Scaler object (để inverse transform)
    data/processed/{coin_id}_metadata.json — Thông tin metadata

Cách chạy:
    python scripts/02_preprocess.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler

# Thêm thư mục gốc vào path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.config import (
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    PROTOCOLS,
    SEQUENCE_LENGTH,
    TRAIN_RATIO,
)


def load_raw_data(coin_id: str) -> pd.DataFrame:
    """
    Đọc file CSV dữ liệu thô.

    Parameters:
        coin_id (str): ID của coin

    Returns:
        pd.DataFrame: Dữ liệu thô
    """
    filepath = os.path.join(DATA_RAW_DIR, f"{coin_id}.csv")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Không tìm thấy file: {filepath}")

    df = pd.read_csv(filepath)
    print(f"  📄 Đọc file: {filepath}")
    print(f"     Số dòng: {len(df)}, Số cột: {len(df.columns)}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Xử lý dữ liệu: loại bỏ missing values, duplicates.

    Parameters:
        df (pd.DataFrame): Dữ liệu thô

    Returns:
        pd.DataFrame: Dữ liệu đã làm sạch
    """
    original_len = len(df)

    # Loại bỏ dòng trùng lặp theo ngày
    df = df.drop_duplicates(subset=["date"], keep="last")

    # Loại bỏ missing values
    df = df.dropna(subset=["price"])

    # Loại bỏ giá = 0 (dữ liệu lỗi)
    df = df[df["price"] > 0]

    # Sắp xếp theo thời gian
    df = df.sort_values("timestamp").reset_index(drop=True)

    removed = original_len - len(df)
    if removed > 0:
        print(f"  🧹 Đã loại bỏ {removed} dòng dữ liệu lỗi/trùng")
    else:
        print(f"  ✅ Dữ liệu sạch, không có lỗi")

    return df


def normalize_data(prices: np.ndarray) -> tuple:
    """
    Chuẩn hóa giá về khoảng [0, 1] bằng MinMaxScaler.

    Lý do: LSTM hoạt động tốt nhất với giá trị trong khoảng [0, 1].
    Sau khi dự đoán, sẽ dùng scaler.inverse_transform() để đổi lại giá thật.

    Parameters:
        prices (np.ndarray): Mảng giá gốc (1D)

    Returns:
        tuple: (scaled_prices, scaler)
            - scaled_prices: Giá đã chuẩn hóa
            - scaler: MinMaxScaler object (cần lưu lại để inverse transform)
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(prices.reshape(-1, 1))

    print(f"  📏 MinMaxScaler: giá gốc [{prices.min():.2f}, {prices.max():.2f}]")
    print(f"     → giá chuẩn hóa [{scaled.min():.4f}, {scaled.max():.4f}]")

    return scaled, scaler


def create_sequences(data: np.ndarray, seq_length: int) -> tuple:
    """
    Tạo chuỗi thời gian (sequences) cho LSTM.

    Ví dụ với seq_length=60:
        X[0] = [giá_ngày_1, giá_ngày_2, ..., giá_ngày_60]    → y[0] = giá_ngày_61
        X[1] = [giá_ngày_2, giá_ngày_3, ..., giá_ngày_61]    → y[1] = giá_ngày_62
        ...

    Parameters:
        data (np.ndarray): Dữ liệu đã chuẩn hóa (2D: [n_samples, 1])
        seq_length (int): Số bước thời gian quá khứ (mặc định: 60)

    Returns:
        tuple: (X, y)
            - X: Input shape (n_samples, seq_length, 1)
            - y: Output shape (n_samples, 1)
    """
    X, y = [], []

    for i in range(seq_length, len(data)):
        X.append(data[i - seq_length : i, 0])  # 60 giá quá khứ
        y.append(data[i, 0])                     # Giá ngày tiếp theo

    X = np.array(X)
    y = np.array(y)

    # Reshape X thành 3D cho LSTM: (samples, timesteps, features)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    print(f"  🔢 Tạo sequences:")
    print(f"     Sequence length: {seq_length} (dùng {seq_length} ngày để dự đoán 1 ngày)")
    print(f"     Tổng số mẫu: {len(X)}")
    print(f"     X shape: {X.shape}  (samples, timesteps, features)")
    print(f"     y shape: {y.shape}  (samples,)")

    return X, y


def split_train_test(X: np.ndarray, y: np.ndarray, ratio: float) -> dict:
    """
    Chia dữ liệu thành tập train và test.

    Lưu ý: KHÔNG shuffle vì đây là dữ liệu chuỗi thời gian.
    Dữ liệu cũ dùng train, dữ liệu mới dùng test.

    Parameters:
        X (np.ndarray): Input data
        y (np.ndarray): Labels
        ratio (float): Tỷ lệ train (0.8 = 80%)

    Returns:
        dict: {X_train, y_train, X_test, y_test, split_index}
    """
    split_idx = int(len(X) * ratio)

    result = {
        "X_train": X[:split_idx],
        "y_train": y[:split_idx],
        "X_test": X[split_idx:],
        "y_test": y[split_idx:],
        "split_index": split_idx,
    }

    print(f"  ✂️ Train/Test split (ratio={ratio}):")
    print(f"     Train: {len(result['X_train'])} mẫu")
    print(f"     Test:  {len(result['X_test'])} mẫu")

    return result


def process_coin(coin_id: str, symbol: str, name: str) -> dict:
    """
    Xử lý toàn bộ pipeline tiền xử lý cho 1 coin.

    Parameters:
        coin_id, symbol, name: Thông tin coin

    Returns:
        dict: Metadata của quá trình xử lý
    """
    print(f"\n{'─' * 50}")
    print(f"🪙 {name} ({symbol})")
    print(f"{'─' * 50}")

    # 1. Đọc dữ liệu thô
    df = load_raw_data(coin_id)

    # 2. Làm sạch dữ liệu
    df = clean_data(df)

    # 3. Trích xuất cột giá
    prices = df["price"].values

    # 4. Chuẩn hóa
    scaled_prices, scaler = normalize_data(prices)

    # 5. Tạo sequences
    X, y = create_sequences(scaled_prices, SEQUENCE_LENGTH)

    # 6. Chia train/test
    splits = split_train_test(X, y, TRAIN_RATIO)

    # 7. Lưu kết quả
    print(f"\n  💾 Lưu dữ liệu đã xử lý:")

    np.save(os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_X_train.npy"), splits["X_train"])
    np.save(os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_y_train.npy"), splits["y_train"])
    np.save(os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_X_test.npy"), splits["X_test"])
    np.save(os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_y_test.npy"), splits["y_test"])

    scaler_path = os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_scaler.pkl")
    joblib.dump(scaler, scaler_path)

    # Metadata
    metadata = {
        "coin_id": coin_id,
        "symbol": symbol,
        "name": name,
        "processed_at": datetime.now().isoformat(),
        "raw_data_rows": len(df),
        "date_range": f"{df['date'].iloc[0]} → {df['date'].iloc[-1]}",
        "price_range": f"${prices.min():.2f} - ${prices.max():.2f}",
        "sequence_length": SEQUENCE_LENGTH,
        "total_sequences": len(X),
        "train_samples": len(splits["X_train"]),
        "test_samples": len(splits["X_test"]),
        "train_ratio": TRAIN_RATIO,
        "scaler_type": "MinMaxScaler",
        "scaler_min": float(scaler.data_min_[0]),
        "scaler_max": float(scaler.data_max_[0]),
    }

    meta_path = os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    files_saved = [
        f"{coin_id}_X_train.npy",
        f"{coin_id}_y_train.npy",
        f"{coin_id}_X_test.npy",
        f"{coin_id}_y_test.npy",
        f"{coin_id}_scaler.pkl",
        f"{coin_id}_metadata.json",
    ]
    for fname in files_saved:
        fpath = os.path.join(DATA_PROCESSED_DIR, fname)
        size = os.path.getsize(fpath) / 1024
        print(f"     {fname:40s} ({size:.1f} KB)")

    return metadata


def main():
    """
    Hàm chính: Tiền xử lý dữ liệu cho tất cả 10 protocols.
    """
    print("=" * 60)
    print("🔧 BƯỚC 2: TIỀN XỬ LÝ DỮ LIỆU (PREPROCESSING)")
    print("=" * 60)
    print(f"📅 Thời gian chạy: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📊 Sequence length: {SEQUENCE_LENGTH} ngày")
    print(f"📊 Train ratio: {TRAIN_RATIO * 100:.0f}%")
    print(f"📁 Input: {DATA_RAW_DIR}")
    print(f"📁 Output: {DATA_PROCESSED_DIR}")

    # Tạo thư mục output
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)

    all_metadata = []

    for i, protocol in enumerate(PROTOCOLS, 1):
        try:
            meta = process_coin(
                protocol["id"], protocol["symbol"], protocol["name"]
            )
            all_metadata.append(meta)
        except Exception as e:
            print(f"\n  ❌ Lỗi xử lý {protocol['name']}: {e}")

    # Tổng kết
    print("\n" + "=" * 60)
    print("📋 TỔNG KẾT TIỀN XỬ LÝ")
    print("=" * 60)

    for meta in all_metadata:
        print(
            f"  {meta['symbol']:6s} | "
            f"Train: {meta['train_samples']:4d} | "
            f"Test: {meta['test_samples']:3d} | "
            f"{meta['date_range']} | "
            f"{meta['price_range']}"
        )

    print(f"\n✅ Hoàn thành: {len(all_metadata)}/{len(PROTOCOLS)} coins")
    print(f"📁 Dữ liệu đã xử lý tại: {DATA_PROCESSED_DIR}")

    # Lưu summary
    summary_path = os.path.join(DATA_PROCESSED_DIR, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)
    print(f"📄 Summary: {summary_path}")


if __name__ == "__main__":
    main()
