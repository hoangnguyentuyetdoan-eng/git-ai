"""
====================================================
BƯỚC 1: THU THẬP DỮ LIỆU TỪ COINGECKO API
====================================================

Script này sẽ:
1. Kết nối tới CoinGecko API (miễn phí, không cần API key)
2. Tải dữ liệu giá lịch sử cho 10 protocols
3. Lưu mỗi protocol thành 1 file CSV riêng trong thư mục data/raw/

Output:
    data/raw/bitcoin.csv
    data/raw/ethereum.csv
    data/raw/binancecoin.csv
    ... (10 files)

Mỗi file CSV chứa các cột:
    - timestamp: Thời gian (Unix ms)
    - date: Ngày tháng (YYYY-MM-DD)
    - price: Giá USD
    - market_cap: Vốn hóa thị trường
    - volume: Khối lượng giao dịch 24h

Cách chạy:
    python scripts/01_collect_data.py
"""

import os
import sys
import time
import requests
import pandas as pd
from datetime import datetime

# Thêm thư mục gốc vào path để import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.config import (
    COINGECKO_BASE_URL,
    DATA_RAW_DIR,
    PROTOCOLS,
    HISTORY_DAYS,
)


def fetch_historical_data(coin_id: str, days: int = 365) -> pd.DataFrame:
    """
    Gọi CoinGecko API để lấy dữ liệu giá lịch sử.

    Parameters:
        coin_id (str): ID của coin trên CoinGecko (vd: 'bitcoin')
        days (int): Số ngày lịch sử cần lấy

    Returns:
        pd.DataFrame: DataFrame chứa timestamp, date, price, market_cap, volume
    """
    url = f"{COINGECKO_BASE_URL}/coins/{coin_id}/market_chart"
    params = {
        "vs_currency": "usd",
        "days": days,
        "interval": "daily",
    }

    print(f"  📡 Đang gọi API: {url}")
    print(f"     Params: vs_currency=usd, days={days}, interval=daily")

    response = requests.get(url, params=params, timeout=30)

    if response.status_code == 429:
        # Rate limited — đợi và thử lại
        print(f"  ⏳ Rate limited! Đợi 60 giây...")
        time.sleep(60)
        response = requests.get(url, params=params, timeout=30)

    if response.status_code != 200:
        raise Exception(
            f"API Error {response.status_code}: {response.text[:200]}"
        )

    data = response.json()

    # Parse dữ liệu từ API response
    prices = data.get("prices", [])
    market_caps = data.get("market_caps", [])
    volumes = data.get("total_volumes", [])

    # Tạo DataFrame
    df = pd.DataFrame(prices, columns=["timestamp", "price"])
    df["market_cap"] = [mc[1] for mc in market_caps[: len(df)]]
    df["volume"] = [v[1] for v in volumes[: len(df)]]

    # Chuyển timestamp sang datetime
    df["date"] = pd.to_datetime(df["timestamp"], unit="ms").dt.strftime(
        "%Y-%m-%d"
    )

    # Sắp xếp theo thời gian
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df


def save_to_csv(df: pd.DataFrame, coin_id: str) -> str:
    """
    Lưu DataFrame thành file CSV.

    Parameters:
        df (pd.DataFrame): Dữ liệu cần lưu
        coin_id (str): ID của coin (dùng làm tên file)

    Returns:
        str: Đường dẫn file CSV đã lưu
    """
    filepath = os.path.join(DATA_RAW_DIR, f"{coin_id}.csv")
    df.to_csv(filepath, index=False)
    return filepath


def main():
    """
    Hàm chính: Thu thập dữ liệu cho tất cả 10 protocols.
    """
    print("=" * 60)
    print("🚀 BƯỚC 1: THU THẬP DỮ LIỆU TỪ COINGECKO API")
    print("=" * 60)
    print(f"📅 Thời gian chạy: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📊 Số protocols: {len(PROTOCOLS)}")
    print(f"📆 Số ngày lịch sử: {HISTORY_DAYS}")
    print(f"📁 Thư mục lưu: {DATA_RAW_DIR}")
    print()

    # Tạo thư mục nếu chưa có
    os.makedirs(DATA_RAW_DIR, exist_ok=True)

    results = []

    for i, protocol in enumerate(PROTOCOLS, 1):
        coin_id = protocol["id"]
        symbol = protocol["symbol"]
        name = protocol["name"]

        print(f"[{i}/{len(PROTOCOLS)}] 🪙 {name} ({symbol})")
        print(f"  CoinGecko ID: {coin_id}")

        try:
            # Thu thập dữ liệu
            df = fetch_historical_data(coin_id, HISTORY_DAYS)

            # Lưu CSV
            filepath = save_to_csv(df, coin_id)

            # Thống kê
            print(f"  ✅ Thành công!")
            print(f"     Số dòng dữ liệu: {len(df)}")
            print(f"     Khoảng thời gian: {df['date'].iloc[0]} → {df['date'].iloc[-1]}")
            print(f"     Giá mới nhất: ${df['price'].iloc[-1]:,.2f}")
            print(f"     Giá cao nhất: ${df['price'].max():,.2f}")
            print(f"     Giá thấp nhất: ${df['price'].min():,.2f}")
            print(f"     File: {filepath}")
            print(f"     Dung lượng: {os.path.getsize(filepath) / 1024:.1f} KB")

            results.append({
                "coin": name,
                "symbol": symbol,
                "rows": len(df),
                "status": "✅ OK",
            })

        except Exception as e:
            print(f"  ❌ Lỗi: {e}")
            results.append({
                "coin": name,
                "symbol": symbol,
                "rows": 0,
                "status": f"❌ {e}",
            })

        # Đợi 1.5 giây giữa các request để tránh rate limit
        if i < len(PROTOCOLS):
            print(f"  ⏳ Đợi 1.5s (tránh rate limit)...")
            time.sleep(1.5)

        print()

    # Tổng kết
    print("=" * 60)
    print("📋 TỔNG KẾT THU THẬP DỮ LIỆU")
    print("=" * 60)
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    print()

    success_count = sum(1 for r in results if r["status"] == "✅ OK")
    print(f"✅ Thành công: {success_count}/{len(PROTOCOLS)}")
    print(f"📁 Dữ liệu lưu tại: {DATA_RAW_DIR}")
    print()

    # Liệt kê các file đã tạo
    print("📄 Danh sách file CSV:")
    for f in sorted(os.listdir(DATA_RAW_DIR)):
        if f.endswith(".csv"):
            fpath = os.path.join(DATA_RAW_DIR, f)
            size = os.path.getsize(fpath) / 1024
            print(f"   {f:30s} ({size:.1f} KB)")


if __name__ == "__main__":
    main()
