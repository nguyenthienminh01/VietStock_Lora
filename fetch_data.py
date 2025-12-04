import os
from vnstock import Vnstock
import pandas as pd
from datetime import datetime, timedelta

# Configuration
SYMBOLS = [
    "VNM", "VIC", "VCB", "VHM", "BID", "CTG", "TCB", "VPB", "HPG", "MBB", "FPT", "GAS", "LPB", "ACB", "MWG", 
    "MSN", "VJC", "HDB", "HVN", "STB", "BSR", "GVR", "KSF", "SSI", "BCM", "VRE", "VIB", "SAB", "SSB", "SHB", 
    "AAA", "APG", "CTS", "CVT", "DBC", "DBT", "DC4", "FIT", "NHA", "PHC", "SCR", "SHA", "TCT", "VCG", "VIX", 
    "VND", "DCM", "CHP", "DGC", "AAM", "ABT", "ACC", "ACL", "AGR", "ANV", "ASM", "ASP", "BBC", "BCE", "BIC", 
    "BMC", "BMI", "BMP", "BSI", "BVH", "CII", "CMG", "CTD", "DIG", "DPM", "DXG", "EIB", "GMD", "HAG", "HCM", 
    "HDC", "HDG", "HSG", "HT1", "IMP", "KBC", "KDC", "KDH", "NKG", "NLG", "NT2", "PAN", "PDR", "PHR", "PNJ", 
    "PPC", "PTB", "PVD", "PVT", "REE", "SBT", "SJS", "TLG", "VHC", "VSC", "HHV", "TCH", "PC1", "FTS", "PLX", 
    "DGW", "SCS", "VCI", "BWE", "VPI", "KOS", "CTR", "GEX", "POW", "FRT", "TPB", "EVF", "SZC", "VGC", "OCB", 
    "MSB", "DXS", "SIP", "NAB", "VTP"
]
START_DATE = "2023-01-01"
END_DATE = datetime.now().strftime("%Y-%m-%d")
OUTPUT_DIR = "d:/FinGPT/data/raw"

def fetch_and_save_data(symbol):
    print(f"Fetching data for {symbol}...")
    try:
        stock = Vnstock().stock(symbol=symbol, source='VCI')
        df = stock.quote.history(start=START_DATE, end=END_DATE)
        
        if df is not None and not df.empty:
            output_path = os.path.join(OUTPUT_DIR, f"{symbol}.csv")
            df.to_csv(output_path, index=False)
            print(f"Saved {symbol} data to {output_path}")
        else:
            print(f"No data found for {symbol}")
            
    except Exception as e:
        print(f"Error fetching {symbol}: {e}")

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    for symbol in SYMBOLS:
        fetch_and_save_data(symbol)

if __name__ == "__main__":
    main()
