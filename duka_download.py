#!/usr/bin/env python3
# duka_download.py
# Laddar ner historisk data från Dukascopy och sparar som parquet.
# Kör med: python3 duka_download.py
# Krav: pip install duka pandas pyarrow

import sys
import subprocess
from pathlib import Path
from datetime import date

# ─────────────────────────────────────────────────────────────────
# INSTÄLLNINGAR – ändra här
# ─────────────────────────────────────────────────────────────────
DATA_DIR = Path.home() / 'duka_data'

SYMBOLS = [
    'EURUSD',
    'GBPUSD',
    'AUDUSD',
    'USDJPY',
]

TIMEFRAMES = [
    'M5',
    'M1',
    'S15',
]

START_YEAR = 2018
END_YEAR   = 2025

# ─────────────────────────────────────────────────────────────────
# Installera beroenden om de saknas
# ─────────────────────────────────────────────────────────────────
def ensure_deps():
    for pkg in ['duka', 'pandas', 'pyarrow']:
        try:
            __import__(pkg)
        except ImportError:
            print(f'Installerar {pkg}...')
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg, '-q'])

ensure_deps()

import pandas as pd
from duka.app import app as duka_app

# ─────────────────────────────────────────────────────────────────
# Timeframe-mappning
# ─────────────────────────────────────────────────────────────────
TF_MAP = {
    'M1':  ('M1',  'M1'),
    'M5':  ('M5',  'M5'),
    'S15': ('S15', 'S15'),
    'H1':  ('H1',  'H1'),
    'D1':  ('D1',  'D1'),
}

# ─────────────────────────────────────────────────────────────────
# Ladda ett år
# ─────────────────────────────────────────────────────────────────
def download_year(symbol, tf_key, year):
    if tf_key not in TF_MAP:
        print(f'  Okänd timeframe: {tf_key}')
        return

    duka_tf, file_tf = TF_MAP[tf_key]
    out_dir  = DATA_DIR / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{symbol}_{file_tf}_{year}.parquet'

    if out_path.exists():
        print(f'  Finns redan: {out_path.name} – hoppar över.')
        return

    start = date(year, 1, 1)
    end   = date(year, 12, 31)

    print(f'  Laddar ner {symbol} {tf_key} {year}...')
    try:
        duka_app(
            symbols=[symbol],
            start=start,
            end=end,
            threads=4,
            timeframe=duka_tf,
            folder=str(out_dir),
            header=True,
        )

        # Hitta CSV som duka skapade
        candidates = sorted(out_dir.glob(f'{symbol}*.csv'))
        if not candidates:
            print(f'  Ingen CSV hittades för {symbol} {tf_key} {year}')
            return

        csv_path = candidates[-1]
        df = pd.read_csv(csv_path)

        # Normalisera kolumnnamn
        df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]

        # Hitta timestamp-kolumn
        for col in ['time', 'timestamp', 'date', 'datetime']:
            if col in df.columns:
                df = df.rename(columns={col: 'timestamp'})
                break

        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
        df = df.sort_values('timestamp').drop_duplicates('timestamp').reset_index(drop=True)

        # Normalisera OHLC-kolumnnamn
        for col in ['open', 'high', 'low', 'close']:
            if col not in df.columns and col.upper() in df.columns:
                df = df.rename(columns={col.upper(): col})

        df.to_parquet(out_path, index=False)
        csv_path.unlink(missing_ok=True)
        print(f'  Sparad: {out_path.name} ({len(df):,} rader)')

    except Exception as e:
        print(f'  Fel för {symbol} {tf_key} {year}: {e}')

# ─────────────────────────────────────────────────────────────────
# Huvud
# ─────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print(f'Data sparas till: {DATA_DIR}')
    print(f'Symboler:   {SYMBOLS}')
    print(f'Timeframes: {TIMEFRAMES}')
    print(f'Period:     {START_YEAR}-{END_YEAR}')
    print('-' * 50)

    total = len(SYMBOLS) * len(TIMEFRAMES) * (END_YEAR - START_YEAR + 1)
    done  = 0

    for sym in SYMBOLS:
        for tf in TIMEFRAMES:
            for yr in range(START_YEAR, END_YEAR + 1):
                print(f'\n[{done+1}/{total}] {sym} {tf} {yr}')
                download_year(sym, tf, yr)
                done += 1

    print('\n' + '-' * 50)
    print(f'Klart! {done} filer behandlade.')
    print(f'Data ligger i: {DATA_DIR}')
