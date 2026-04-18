"""
====================================================
BƯỚC 4: ĐÁNH GIÁ MÔ HÌNH (EVALUATION)
====================================================

Script này sẽ:
1. Tải mô hình LSTM đã train từ models/saved/
2. Dự đoán trên tập test
3. Tính các metrics đánh giá:
   - MSE (Mean Squared Error)
   - RMSE (Root Mean Squared Error)
   - MAE (Mean Absolute Error)
   - MAPE (Mean Absolute Percentage Error)
   - R² Score
4. Vẽ biểu đồ so sánh giá thực vs giá dự đoán
5. Lưu kết quả đánh giá vào models/evaluation/

Output:
    models/evaluation/{coin_id}_metrics.json    — Các chỉ số đánh giá
    models/evaluation/{coin_id}_prediction.png  — Biểu đồ so sánh
    models/evaluation/evaluation_summary.json   — Tổng kết tất cả coins

Cách chạy:
    python scripts/04_evaluate.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

# Thêm thư mục gốc vào path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    MODELS_DIR,
    EVAL_DIR,
    PROTOCOLS,
    SEQUENCE_LENGTH,
)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["KERAS_BACKEND"] = "tensorflow"
from keras.models import load_model

# Kiểm tra matplotlib
try:
    import matplotlib
    matplotlib.use("Agg")  # Backend không cần GUI
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("⚠️ matplotlib chưa cài. Chạy: pip install matplotlib")


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Tính Mean Absolute Percentage Error (MAPE).

    MAPE = (1/n) * Σ|y_true - y_pred| / |y_true| * 100%

    Parameters:
        y_true: Giá trị thực
        y_pred: Giá trị dự đoán

    Returns:
        float: MAPE (%)
    """
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate_coin(coin_id: str, symbol: str, name: str) -> dict:
    """
    Đánh giá mô hình LSTM cho 1 coin.
    """
    print(f"\n{'─' * 50}")
    print(f"🪙 EVALUATE: {name} ({symbol})")
    print(f"{'─' * 50}")

    # 1. Tải dữ liệu test
    X_test = np.load(os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_X_test.npy"))
    y_test = np.load(os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_y_test.npy"))
    scaler = joblib.load(os.path.join(DATA_PROCESSED_DIR, f"{coin_id}_scaler.pkl"))

    print(f"  📊 Test data: {X_test.shape[0]} samples")

    # 2. Tải mô hình
    model_path = os.path.join(MODELS_DIR, f"{coin_id}_model.keras")
    model = load_model(model_path)
    print(f"  🧠 Model loaded: {model_path}")

    # 3. Dự đoán
    y_pred_scaled = model.predict(X_test, verbose=0)

    # 4. Inverse transform (đổi từ [0,1] về giá thực)
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_pred_actual = scaler.inverse_transform(y_pred_scaled).flatten()

    # 5. Tính metrics
    mse = mean_squared_error(y_test_actual, y_pred_actual)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_actual, y_pred_actual)
    mape = calculate_mape(y_test_actual, y_pred_actual)
    r2 = r2_score(y_test_actual, y_pred_actual)

    metrics = {
        "coin_id": coin_id,
        "symbol": symbol,
        "name": name,
        "evaluated_at": datetime.now().isoformat(),
        "test_samples": len(y_test),
        "metrics": {
            "MSE": round(float(mse), 4),
            "RMSE": round(float(rmse), 4),
            "MAE": round(float(mae), 4),
            "MAPE": round(float(mape), 4),
            "R2_Score": round(float(r2), 6),
        },
        "price_stats": {
            "actual_mean": round(float(y_test_actual.mean()), 2),
            "actual_std": round(float(y_test_actual.std()), 2),
            "predicted_mean": round(float(y_pred_actual.mean()), 2),
            "predicted_std": round(float(y_pred_actual.std()), 2),
        },
    }

    print(f"\n  📈 Kết quả đánh giá:")
    print(f"     MSE  (Mean Squared Error):          {mse:,.4f}")
    print(f"     RMSE (Root Mean Squared Error):      ${rmse:,.2f}")
    print(f"     MAE  (Mean Absolute Error):          ${mae:,.2f}")
    print(f"     MAPE (Mean Abs Percentage Error):    {mape:.2f}%")
    print(f"     R²   (Coefficient of Determination): {r2:.6f}")

    # 6. Lưu metrics
    metrics_path = os.path.join(EVAL_DIR, f"{coin_id}_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\n  💾 Metrics: {metrics_path}")

    # 7. Vẽ biểu đồ
    if HAS_MATPLOTLIB:
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))

        # --- Subplot 1: Actual vs Predicted ---
        axes[0].plot(y_test_actual, label="Actual Price", color="#3b82f6", linewidth=1.5)
        axes[0].plot(y_pred_actual, label="Predicted Price", color="#f43f5e", linewidth=1.5, linestyle="--")
        axes[0].set_title(f"{name} ({symbol}) — Actual vs Predicted Price", fontsize=14, fontweight="bold")
        axes[0].set_xlabel("Time Step")
        axes[0].set_ylabel("Price (USD)")
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)

        # Thêm thông tin metrics
        textstr = f"RMSE: ${rmse:,.2f}  |  MAE: ${mae:,.2f}  |  MAPE: {mape:.2f}%  |  R²: {r2:.4f}"
        axes[0].text(
            0.02, 0.95, textstr,
            transform=axes[0].transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

        # --- Subplot 2: Prediction Error ---
        errors = y_test_actual - y_pred_actual
        axes[1].bar(
            range(len(errors)), errors,
            color=["#22c55e" if e >= 0 else "#ef4444" for e in errors],
            alpha=0.6, width=1.0,
        )
        axes[1].axhline(y=0, color="black", linewidth=0.5)
        axes[1].set_title("Prediction Error (Actual - Predicted)", fontsize=14, fontweight="bold")
        axes[1].set_xlabel("Time Step")
        axes[1].set_ylabel("Error (USD)")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        plot_path = os.path.join(EVAL_DIR, f"{coin_id}_prediction.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  📊 Chart: {plot_path}")

    return metrics


def main():
    """
    Hàm chính: Đánh giá tất cả các mô hình.
    """
    print("=" * 60)
    print("📊 BƯỚC 4: ĐÁNH GIÁ MÔ HÌNH (EVALUATION)")
    print("=" * 60)
    print(f"📅 Thời gian: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📁 Models: {MODELS_DIR}")
    print(f"📁 Output: {EVAL_DIR}")

    os.makedirs(EVAL_DIR, exist_ok=True)

    all_metrics = []

    for i, protocol in enumerate(PROTOCOLS, 1):
        try:
            coin_id = protocol["id"]
            model_path = os.path.join(MODELS_DIR, f"{coin_id}_model.keras")

            if not os.path.exists(model_path):
                print(f"\n  ⚠️ Bỏ qua {protocol['name']}: chưa có model")
                continue

            metrics = evaluate_coin(
                protocol["id"], protocol["symbol"], protocol["name"]
            )
            all_metrics.append(metrics)

        except Exception as e:
            print(f"\n  ❌ Lỗi evaluate {protocol['name']}: {e}")
            import traceback
            traceback.print_exc()

    # Tổng kết
    print("\n" + "=" * 60)
    print("📋 TỔNG KẾT ĐÁNH GIÁ")
    print("=" * 60)
    print(f"{'Coin':8s} | {'RMSE':>12s} | {'MAE':>12s} | {'MAPE':>8s} | {'R²':>10s}")
    print("─" * 60)

    for m in all_metrics:
        met = m["metrics"]
        print(
            f"  {m['symbol']:6s} | "
            f"${met['RMSE']:>10,.2f} | "
            f"${met['MAE']:>10,.2f} | "
            f"{met['MAPE']:>6.2f}% | "
            f"{met['R2_Score']:>9.6f}"
        )

    # Average metrics
    if all_metrics:
        avg_mape = np.mean([m["metrics"]["MAPE"] for m in all_metrics])
        avg_r2 = np.mean([m["metrics"]["R2_Score"] for m in all_metrics])
        print("─" * 60)
        print(f"  {'AVG':6s} | {'':>12s} | {'':>12s} | {avg_mape:>6.2f}% | {avg_r2:>9.6f}")

    print(f"\n✅ Hoàn thành: {len(all_metrics)}/{len(PROTOCOLS)} evaluations")

    # Lưu summary
    summary_path = os.path.join(EVAL_DIR, "evaluation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)
    print(f"📄 Summary: {summary_path}")


if __name__ == "__main__":
    main()
