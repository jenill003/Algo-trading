"""
INCOME MACHINE — Zerodha Kite Data Downloader
===============================================
This script authenticates with Zerodha and downloads authentic
tick-by-tick / 15-minute data for backtesting.

It does NOT execute trades.
"""

import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
from loguru import logger
from dotenv import load_dotenv

try:
    from kiteconnect import KiteConnect
except ImportError:
    print("Please install kiteconnect: pip install kiteconnect")
    sys.exit(1)

# Load environment variables
dotenv_path = Path(__file__).resolve().parent.parent / '.env'
load_dotenv(dotenv_path)

API_KEY = os.getenv("KITE_API_KEY")
API_SECRET = os.getenv("KITE_API_SECRET")

if not API_KEY or not API_SECRET or API_SECRET == "INSERT_YOUR_SECRET_HERE":
    logger.error("API Key or Secret missing in .env file!")
    sys.exit(1)

def authenticate_kite() -> KiteConnect:
    """Handles the login flow and returns an authenticated KiteConnect instance."""
    kite = KiteConnect(api_key=API_KEY)
    
    # Generate the login URL
    login_url = kite.login_url()
    
    print("\n" + "="*60)
    print("🔐 ZERODHA LOGIN REQUIRED")
    print("="*60)
    print(f"1. Click this link: {login_url}")
    print("2. Log in with your Client ID, Password, and Mobile App OTP")
    print("3. Your browser will redirect to an empty page (127.0.0.1)")
    print("4. Look at the URL bar in your browser. It will look like this:")
    print("   http://127.0.0.1:5000/?request_token=YOUR_TOKEN_HERE&action=login\n")
    
    try:
        request_token = input("Copy Paste ONLY the YOUR_TOKEN_HERE part and press Enter: ").strip()
        
        # Generate session using the request token
        data = kite.generate_session(request_token, api_secret=API_SECRET)
        kite.set_access_token(data["access_token"])
        logger.info(f"✅ Successfully authenticated as {data.get('user_id', 'Unknown')}")
        return kite
        
    except Exception as e:
        logger.error(f"❌ Authentication failed: {e}")
        sys.exit(1)

def fetch_historical_data(kite: KiteConnect, instrument_token: int, name: str, days: int = 700):
    """
    Downloads historical 5m data in chunks (since Zerodha limits 5m to 100 days per request).
    """
    logger.info(f"Downloading historical data for {name} (Token: {instrument_token})...")
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    all_data = []
    
    # We must chunk it in 80-day intervals to avoid hitting API limits for 5-min data
    current_start = start_date
    while current_start < end_date:
        current_end = min(current_start + timedelta(days=80), end_date)
        logger.info(f"  Fetching: {current_start.date()} to {current_end.date()}")
        
        try:
            records = kite.historical_data(
                instrument_token,
                from_date=current_start.strftime("%Y-%m-%d"),
                to_date=current_end.strftime("%Y-%m-%d"),
                interval="15minute",
                continuous=False,
                oi=False
            )
            all_data.extend(records)
        except Exception as e:
            logger.error(f"Error fetching chunk: {e}")
        
        current_start = current_end + timedelta(days=1)
    
    if not all_data:
        logger.error(f"Failed to fetch any data for {name}.")
        return
        
    df = pd.DataFrame(all_data)
    df.set_index("date", inplace=True)
    
    # Format to match our engine's expectations
    df.rename(columns={
        "open": "Open", 
        "high": "High", 
        "low": "Low", 
        "close": "Close", 
        "volume": "Volume"
    }, inplace=True)
    
    # Save to CSV
    data_dir = Path(__file__).resolve().parent.parent / "data" / "zerodha"
    data_dir.mkdir(parents=True, exist_ok=True)
    
    save_path = data_dir / f"{name}_15m.csv"
    df.to_csv(save_path)
    logger.info(f"✅ Saved {len(df)} candles to {save_path}")
    return df

if __name__ == "__main__":
    # 1. Authenticate
    kite = authenticate_kite()
    
    # 2. Fetch Instruments
    # 260105 is the NSE Index token for NIFTY BANK
    fetch_historical_data(kite, instrument_token=260105, name="BANKNIFTY", days=2500)
    fetch_historical_data(kite, instrument_token=256265, name="NIFTY50", days=2500)
    
    # 265 is the BSE token for SENSEX
    fetch_historical_data(kite, instrument_token=265, name="SENSEX", days=2500)
    
    logger.info("Data download complete! You can now run the backtester.")
