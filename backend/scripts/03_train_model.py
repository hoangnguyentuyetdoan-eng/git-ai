"""
====================================================
BƯỚC 3: HUẤN LUYỆN MÔ HÌNH LSTM (DEEP LEARNING)
====================================================

Script này sẽ:
1. Đọc dữ liệu đã xử lý từ data/processed/
2. Xây dựng mô hình LSTM (Long Short-Term Memory)
3. Huấn luyện mô hình cho từng protocol
4. Lưu mô hình đã train vào models/saved/

Kiến trúc mô hình LSTM:
    Input (60, 1)
        ↓
    LSTM(128 units, return_sequences=True)
        ↓
    Dropout(0.2)
        ↓
    LSTM(64 units, return_sequences=False)
        ↓
    Dropout(0.2)
        ↓
    Dense(32, activation='relu')
        ↓
    Dense(1)  ← Giá dự đoán

Output:
    models/saved/{coin_id}_model.keras     — Mô hình LSTM đã train
    models/saved/{coin_id}_history.json    — Lịch sử training (loss, val_loss)

Cách chạy:
    python scripts/03_train_model.py
"""

import os
import sys
import json
import numpy as np
from datetime import datetime

# Thêm thư mục gốc vào path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.config import (
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    PROTOCOLS,
    SEQUENCE_LENGTH,
    LSTM_UNITS_1,
    LSTM_UNITS_2,
    DROPOUT_RATE,
    DENSE_UNITS,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
)

# Import Keras 3 (standalone) + TensorFlow backend
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Giảm log TensorFlow
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout, Input
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ReduceLROnPlateau


def build_lstm_model(seq_length: int, n_features: int = 1) -> keras.Model:
    """
    Xây dựng mô hình LSTM cho dự đoán giá crypto.

    Kiến trúc:
    - 2 lớp LSTM xếp chồng (stacked LSTM)
    - Dropout giữa các lớp để tránh overfitting
    - Dense layer cuối để output giá trị

    Parameters:
        seq_length (int): Số bước thời gian input (mặc định: 60)
        n_features (int): Số features (1 = chỉ dùng giá)

    Returns:
        keras.Model: Mô hình LSTM đã compile
    """
    model = Sequential([
        # Input layer
        Input(shape=(seq_length, n_features)),

        # LSTM Layer 1: 128 neurons
        # return_sequences=True vì cần truyền toàn bộ output cho LSTM layer 2
        LSTM(
            units=LSTM_UNITS_1,
            return_sequences=True,
            name="lstm_layer_1"
        ),
        Dropout(DROPOUT_RATE, name="dropout_1"),

        # LSTM Layer 2: 64 neurons
        # return_sequences=False vì chỉ cần output cuối cùng
        LSTM(
            units=LSTM_UNITS_2,
            return_sequences=False,
            name="lstm_layer_2"
        ),
        Dropout(DROPOUT_RATE, name="dropout_2"),

        # Dense Layer: Chuyển đổi phi tuyến
        Dense(DENSE_UNITS, activation="relu", name="dense_layer"),

        # Output Layer: Dự đoán 1 giá trị (giá ngày tiếp theo)
        Dense(1, name="output_layer"),
    ])

    # Compile model
    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss="mean_squared_error",  # MSE loss cho bài toán regression
        metrics=["mae"],            # Mean Absolute Error để theo dõi
    )

    return model


def train_coin_model(coin_id: str, symbol: str, name: str) -> dict:
    """
    Huấn luyện mô hình LSTM cho 1 coin cụ thể.

    Parameters:
        coin_id, symbol, name: Thông tin coin

    Returns:
        dict: Kết quả training (loss, epochs, thời gian, ...)
    """
    print(f"\n{'─' * 60}")
    print(f"🪙 TRAINING: {name} ({symbol})")
    print(f"{'─' * 60}")

    # 1. Đọc dữ liệu đã tiền xử lý
    print(f"  📂 Đọc dữ liệu từ: {DATA_PROCESSED_DIR}")
    X_train = np.load(os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_X_train.npy"))
    y_train = np.load(os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_y_train.npy"))
    X_test = np.load(os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_X_test.npy"))
    y_test = np.load(os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_y_test.npy"))

    print(f"  📊 Train: X={X_train.shape}, y={y_train.shape}")
    print(f"  📊 Test:  X={X_test.shape}, y={y_test.shape}")

    # 2. Xây dựng mô hình
    print(f"\n  🏗️ Xây dựng mô hình LSTM:")
    model = build_lstm_model(SEQUENCE_LENGTH)

    # In kiến trúc model
    model.summary(print_fn=lambda x: print(f"     {x}"))

    print(f"\n  ⚙️ Hyperparameters:")
    print(f"     LSTM Layer 1: {LSTM_UNITS_1} units")
    print(f"     LSTM Layer 2: {LSTM_UNITS_2} units")
    print(f"     Dropout: {DROPOUT_RATE}")
    print(f"     Dense: {DENSE_UNITS} units")
    print(f"     Learning Rate: {LEARNING_RATE}")
    print(f"     Epochs: {EPOCHS}")
    print(f"     Batch Size: {BATCH_SIZE}")

    # 3. Callbacks
    callbacks = [
        # Early Stopping: Dừng sớm nếu val_loss không giảm sau 10 epoch
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        # Reduce LR: Giảm learning rate nếu val_loss không giảm sau 5 epoch
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # 4. HUẤN LUYỆN
    print(f"\n  🚀 Bắt đầu training...")
    start_time = datetime.now()

    history = model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        verbose=1,
    )

    training_time = (datetime.now() - start_time).total_seconds()

    # 5. Đánh giá trên tập test
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n  📈 Kết quả đánh giá trên tập test:")
    print(f"     Test Loss (MSE): {test_loss:.6f}")
    print(f"     Test MAE:        {test_mae:.6f}")

    # 6. Lưu mô hình
    os.makedirs(MODELS_DIR, exist_ok=True)

    model_path = os.path.join(MODELS_DIR, f"{coin_id}_model.keras")
    model.save(model_path)
    model_size = os.path.getsize(model_path) / (1024 * 1024)
    print(f"\n  💾 Lưu mô hình:")
    print(f"     {model_path}")
    print(f"     Dung lượng: {model_size:.2f} MB")

    # 7. Lưu lịch sử training
    history_data = {
        "coin_id": coin_id,
        "symbol": symbol,
        "name": name,
        "trained_at": datetime.now().isoformat(),
        "training_time_seconds": training_time,
        "epochs_run": len(history.history["loss"]),
        "final_train_loss": float(history.history["loss"][-1]),
        "final_val_loss": float(history.history["val_loss"][-1]),
        "best_val_loss": float(min(history.history["val_loss"])),
        "test_loss_mse": float(test_loss),
        "test_mae": float(test_mae),
        "hyperparameters": {
            "sequence_length": SEQUENCE_LENGTH,
            "lstm_units_1": LSTM_UNITS_1,
            "lstm_units_2": LSTM_UNITS_2,
            "dropout_rate": DROPOUT_RATE,
            "dense_units": DENSE_UNITS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "max_epochs": EPOCHS,
        },
        "loss_history": [float(x) for x in history.history["loss"]],
        "val_loss_history": [float(x) for x in history.history["val_loss"]],
        "mae_history": [float(x) for x in history.history["mae"]],
        "val_mae_history": [float(x) for x in history.history["val_mae"]],
    }

    history_path = os.path.join(MODELS_DIR, f"{coin_id}_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_data, f, indent=2, ensure_ascii=False)

    print(f"     {history_path}")

    return history_data


def main():
    """
    Hàm chính: Huấn luyện mô hình LSTM cho tất cả 10 protocols.
    """
    print("=" * 60)
    print("🧠 BƯỚC 3: HUẤN LUYỆN MÔ HÌNH LSTM (DEEP LEARNING)")
    print("=" * 60)
    print(f"📅 Thời gian: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🖥️ Keras version: {keras.__version__}")
    try:
        import tensorflow as tf
        print(f"🖥️ TensorFlow version: {tf.__version__}")
        print(f"🖥️ GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
    except Exception:
        print(f"🖥️ TensorFlow backend")

    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            print(f"   GPU: {gpus[0].name}")
        else:
            print(f"   ⚠️ Không có GPU, sẽ dùng CPU (chậm hơn)")
    except Exception:
        print(f"   ⚠️ Không thể kiểm tra GPU")

    print(f"📁 Input: {DATA_PROCESSED_DIR}")
    print(f"📁 Output: {MODELS_DIR}")

    os.makedirs(MODELS_DIR, exist_ok=True)

    results = []

    for i, protocol in enumerate(PROTOCOLS, 1):
        print(f"\n{'=' * 60}")
        print(f"[{i}/{len(PROTOCOLS)}] Training {protocol['name']}")
        print(f"{'=' * 60}")

        try:
            result = train_coin_model(
                protocol["id"], protocol["symbol"], protocol["name"]
            )
            results.append(result)
        except Exception as e:
            print(f"\n  ❌ Lỗi training {protocol['name']}: {e}")
            import traceback
            traceback.print_exc()

    # Tổng kết
    print("\n" + "=" * 60)
    print("📋 TỔNG KẾT HUẤN LUYỆN")
    print("=" * 60)

    for r in results:
        print(
            f"  {r['symbol']:6s} | "
            f"Epochs: {r['epochs_run']:3d} | "
            f"Train Loss: {r['final_train_loss']:.6f} | "
            f"Val Loss: {r['final_val_loss']:.6f} | "
            f"Test MAE: {r['test_mae']:.6f} | "
            f"Time: {r['training_time_seconds']:.0f}s"
        )

    print(f"\n✅ Hoàn thành: {len(results)}/{len(PROTOCOLS)} models")
    print(f"📁 Models lưu tại: {MODELS_DIR}")

    # Lưu summary
    summary_path = os.path.join(MODELS_DIR, "training_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"📄 Summary: {summary_path}")


if __name__ == "__main__":
    main()
