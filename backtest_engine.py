# backtest_engine.py
# Delad backtest-motor för LC1 (ob_robot.py) och Direct (ob_robot_fix6.py)

import pandas as pd
import numpy as np
from pathlib import Path
from zoneinfo import ZoneInfo
from datetime import datetime, date

LOCAL_TZ = ZoneInfo('Europe/Stockholm')

# ─────────────────────────────────────────────────────────────────
# HJÄLPFUNKTIONER
# ─────────────────────────────────────────────────────────────────

def pip_size(symbol):
    return 0.01 if 'USDJPY' in symbol else 0.0001

def get_session(dt_utc):
    h = dt_utc.hour
    if 7  <= h < 12: return 'London'
    if 12 <= h < 16: return 'London-NY'
    if 16 <= h < 21: return 'New York'
    return 'Asian'

def trading_time_ok(dt_utc, cfg):
    """Kontrollerar om tidpunkt är tillåten för trading baserat på cfg."""
    loc = dt_utc.astimezone(LOCAL_TZ)
    wd  = loc.weekday()  # 0=mån, 6=sön
    hm  = loc.hour * 60 + loc.minute

    # Helg
    if wd in (5, 6): return False
    # Fredag kväll
    if wd == 4 and hm >= 21 * 60 + 55: return False
    # Vardagskväll
    if hm >= 21 * 60 + 55: return False
    # Natt
    if hm < 1 * 60: return False

    # Veckodagsfilter
    allowed_days = cfg.get('allowed_weekdays', [0,1,2,3,4])
    if wd not in allowed_days: return False

    # Sessionsfilter
    allowed_sessions = cfg.get('allowed_sessions', ['London','London-NY','New York','Asian'])
    if get_session(dt_utc) not in allowed_sessions: return False

    return True

def add_indicators(df, cfg):
    """Lägger till tekniska indikatorer på M5-data."""
    close = df['close'].values if 'close' in df.columns else (df['high'].values + df['low'].values) / 2

    # Bollinger Bands
    bb_period = cfg.get('bb_period', 20)
    bb_std    = cfg.get('bb_std', 2.0)
    s = pd.Series(close)
    df['bb_mid']   = s.rolling(bb_period).mean()
    df['bb_upper'] = df['bb_mid'] + bb_std * s.rolling(bb_period).std()
    df['bb_lower'] = df['bb_mid'] - bb_std * s.rolling(bb_period).std()

    # RSI
    rsi_period = cfg.get('rsi_period', 14)
    delta = s.diff()
    gain  = delta.clip(lower=0).rolling(rsi_period).mean()
    loss  = (-delta.clip(upper=0)).rolling(rsi_period).mean()
    rs    = gain / loss.replace(0, np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))

    # ADX
    adx_period = cfg.get('adx_period', 14)
    h = df['high'].values
    l = df['low'].values
    tr  = np.maximum(h[1:] - l[1:],
          np.maximum(np.abs(h[1:] - close[:-1]),
                     np.abs(l[1:] - close[:-1])))
    dmp = np.where(h[1:] - h[:-1] > l[:-1] - l[1:], np.maximum(h[1:] - h[:-1], 0), 0)
    dmn = np.where(l[:-1] - l[1:] > h[1:] - h[:-1], np.maximum(l[:-1] - l[1:], 0), 0)
    tr_s  = pd.Series(np.concatenate([[np.nan], tr])).rolling(adx_period).mean()
    dmp_s = pd.Series(np.concatenate([[np.nan], dmp])).rolling(adx_period).mean()
    dmn_s = pd.Series(np.concatenate([[np.nan], dmn])).rolling(adx_period).mean()
    dip   = 100 * dmp_s / tr_s.replace(0, np.nan)
    din   = 100 * dmn_s / tr_s.replace(0, np.nan)
    dx    = 100 * np.abs(dip - din) / (dip + din).replace(0, np.nan)
    df['adx'] = dx.rolling(adx_period).mean()
    df['dip'] = dip
    df['din'] = din

    return df

def indicator_filter_ok(ob_type, row_idx, df, cfg):
    """Returnerar True om indikatorer godkänner trade vid given M5-index."""
    if row_idx >= len(df): return True

    row = df.iloc[row_idx]

    # Bollinger Bands – ta bara trades i riktning mot mitten
    if cfg.get('use_bb', False):
        mid = row.get('bb_mid', np.nan)
        if not np.isnan(mid):
            price = (row['high'] + row['low']) / 2
            if ob_type == 'bull' and price > mid:
                return False  # pris ovanför mitten → inte undervärdering
            if ob_type == 'bear' and price < mid:
                return False

    # RSI-filter
    if cfg.get('use_rsi', False):
        rsi = row.get('rsi', np.nan)
        if not np.isnan(rsi):
            rsi_low  = cfg.get('rsi_low', 30)
            rsi_high = cfg.get('rsi_high', 70)
            if ob_type == 'bull' and rsi > rsi_high:
                return False  # övköpt → hoppa bull
            if ob_type == 'bear' and rsi < rsi_low:
                return False  # översåld → hoppa bear

    # ADX-filter – ta bara trades vid tillräcklig trendstyrka
    if cfg.get('use_adx', False):
        adx     = row.get('adx', np.nan)
        adx_min = cfg.get('adx_min', 20)
        if not np.isnan(adx) and adx < adx_min:
            return False

    return True


# ─────────────────────────────────────────────────────────────────
# OB-DETEKTION – F44 (LC1-strategi)
# ─────────────────────────────────────────────────────────────────

def find_f44(h, l):
    n = len(h)
    fh = np.ones(n, bool); fl = np.ones(n, bool)
    fh[:4] = False; fh[n-4:] = False
    fl[:4] = False; fl[n-4:] = False
    for k in range(1, 5):
        fh[4:n-4] &= (h[4:n-4] > h[4-k:n-4-k]) & (h[4:n-4] > h[4+k:n-4+k])
        fl[4:n-4] &= (l[4:n-4] < l[4-k:n-4-k]) & (l[4:n-4] < l[4+k:n-4+k])
    return fh, fl

def find_f55(h, l):
    n = len(h)
    fh = np.ones(n, bool); fl = np.ones(n, bool)
    fh[:5] = False; fh[n-5:] = False
    fl[:5] = False; fl[n-5:] = False
    for k in range(1, 6):
        fh[5:n-5] &= (h[5:n-5] > h[5-k:n-5-k]) & (h[5:n-5] > h[5+k:n-5+k])
        fl[5:n-5] &= (l[5:n-5] < l[5-k:n-5-k]) & (l[5:n-5] < l[5+k:n-5+k])
    return fh, fl

def find_obs(df, symbol, up_to_idx, cfg):
    """
    Detekterar OBs upp till up_to_idx.
    cfg styr: fractal_ob (f44/f55), max_ob_pips, max_c1_distance, fvg_min_pips
    """
    ps         = pip_size(symbol)
    fvg        = cfg.get('fvg_min_pips', 0.3) * ps - 1e-8
    max_ob_ps  = cfg.get('max_ob_pips', 15.0) * ps
    max_c1_d   = cfg.get('max_c1_distance', 9)   # max candles f44→c1
    fractal_ob = cfg.get('fractal_ob', 'f44')     # 'f44' eller 'f55'
    fractal_bo = 'f44'                             # BOS alltid F44

    d = df.iloc[:up_to_idx+1]
    h = d['high'].values
    l = d['low'].values
    t = d['timestamp'].values
    n = len(d)
    if n < 20: return []

    # OB-fraktal
    if fractal_ob == 'f55':
        fh_ob, fl_ob = find_f55(h, l)
    else:
        fh_ob, fl_ob = find_f44(h, l)

    # BOS-fraktal (alltid F44)
    fh_bo, fl_bo = find_f44(h, l)

    hi_ob = np.where(fh_ob)[0]
    lo_ob = np.where(fl_ob)[0]
    hi_bo = np.where(fh_bo)[0]
    lo_bo = np.where(fl_bo)[0]

    obs = []

    def to_utc(ts):
        p = pd.Timestamp(ts)
        return p.tz_localize('UTC') if p.tzinfo is None else p.tz_convert('UTC')

    # ── Bullish OBs ──────────────────────────────────────────────
    for fi in lo_ob[-200:]:
        c1 = None
        for i in range(fi, min(fi + max_c1_d + 1, n - 2)):
            if l[i+2] - h[i] >= fvg:
                c1 = i; break
        if c1 is None or c1 - fi > max_c1_d or c1 + 2 >= n:
            continue
        c3  = c1 + 2
        c1h = h[c1]
        obl = np.min(l[fi:c1+1])
        if c1h - obl > max_ob_ps: continue
        if np.any(l[c3:] < obl): continue
        vt = [x for x in hi_bo[hi_bo < fi][-80:]
              if h[x] > c1h and not (x+1 < fi and np.any(h[x+1:fi] > h[x]))]
        if not vt: continue
        ti        = min(vt, key=lambda x: h[x])
        bos_level = h[ti]
        if np.any(l[c3:ti] <= c1h): continue
        obs.append(dict(
            type='bull', c1_high=c1h, ob_low=obl, bos_level=bos_level,
            f44_time=to_utc(t[fi]), c3_time=to_utc(t[c3]),
            c1_dist=c1 - fi,
        ))

    # ── Bearish OBs ──────────────────────────────────────────────
    for fi in hi_ob[-200:]:
        c1 = None
        for i in range(fi, min(fi + max_c1_d + 1, n - 2)):
            if l[i] - h[i+2] >= fvg:
                c1 = i; break
        if c1 is None or c1 - fi > max_c1_d or c1 + 2 >= n:
            continue
        c3  = c1 + 2
        c1l = l[c1]
        obh = np.max(h[fi:c1+1])
        if obh - c1l > max_ob_ps: continue
        if np.any(h[c3:] > obh): continue
        vt = [x for x in lo_bo[lo_bo < fi][-80:]
              if l[x] < c1l and not (x+1 < fi and np.any(l[x+1:fi] < l[x]))]
        if not vt: continue
        ti        = max(vt, key=lambda x: l[x])
        bos_level = l[ti]
        if np.any(h[c3:ti] >= c1l): continue
        obs.append(dict(
            type='bear', c1_low=c1l, ob_high=obh, bos_level=bos_level,
            f44_time=to_utc(t[fi]), c3_time=to_utc(t[c3]),
            c1_dist=c1 - fi,
        ))

    return obs


# ─────────────────────────────────────────────────────────────────
# LC1 STATE MACHINE
# ─────────────────────────────────────────────────────────────────

def make_lc1_state(ob):
    return {
        'ob':            ob,
        'phase':         'wait_bos',
        'tracking_low':  None,
        'tracking_high': None,
        'entry_trigger': None,
        'order_placed':  False,
    }

def update_lc1(state, ch, cl, ct, symbol, cfg):
    if state['phase'] == 'done': return
    ob = state['ob']
    ps = pip_size(symbol)
    eb = cfg.get('entry_buf', 0.2) * ps
    sp = cfg.get('spread_pips', 1.0) * ps

    if state['phase'] == 'wait_bos':
        if ob['type'] == 'bull':
            if ch < ob['bos_level']: return
        else:
            if cl > ob['bos_level']: return
        state['phase'] = 'wait_candle_a'

    if state['phase'] == 'wait_candle_a':
        if ob['type'] == 'bull':
            if cl > ob['c1_high']: return
            if cl < ob['ob_low']:
                state['phase'] = 'done'; return
            if not trading_time_ok(ct, cfg):
                state['phase'] = 'done'; return
            state['tracking_low']  = cl
            state['entry_trigger'] = ch + eb + sp
            state['phase']         = 'tracking'
        else:
            if ch < ob['c1_low']: return
            if ch > ob['ob_high']:
                state['phase'] = 'done'; return
            if not trading_time_ok(ct, cfg):
                state['phase'] = 'done'; return
            state['tracking_high'] = ch
            state['entry_trigger'] = cl - eb
            state['phase']         = 'tracking'
        return

    if state['phase'] == 'tracking':
        if ob['type'] == 'bull':
            if cl < ob['ob_low']:
                state['phase'] = 'done'; return
            if cl < state['tracking_low']:
                state['tracking_low']  = cl
                state['entry_trigger'] = ch + eb + sp
            elif ch >= state['entry_trigger']:
                state['order_placed'] = True
        else:
            if ch > ob['ob_high']:
                state['phase'] = 'done'; return
            if ch > state['tracking_high']:
                state['tracking_high'] = ch
                state['entry_trigger'] = cl - eb
            elif cl <= state['entry_trigger']:
                state['order_placed'] = True


# ─────────────────────────────────────────────────────────────────
# DIRECT STATE MACHINE
# ─────────────────────────────────────────────────────────────────

def make_direct_state(ob):
    return {
        'ob':          ob,
        'phase':       'wait_bos',
        'order_placed': False,
    }

def update_direct(state, ch, cl, ct, symbol, cfg):
    """
    Direct entry: efter BOS → vänta på att priset rör OB-zonen → entry direkt.
    Bull: bid ≤ c1_high → BUY
    Bear: bid ≥ c1_low  → SELL
    """
    if state['phase'] == 'done': return
    ob = state['ob']
    sp = cfg.get('spread_pips', 1.0) * pip_size(symbol)

    if state['phase'] == 'wait_bos':
        if ob['type'] == 'bull':
            if ch < ob['bos_level']: return
        else:
            if cl > ob['bos_level']: return
        state['phase'] = 'wait_entry'

    if state['phase'] == 'wait_entry':
        if not trading_time_ok(ct, cfg):
            return
        if ob['type'] == 'bull':
            if cl < ob['ob_low']:
                state['phase'] = 'done'; return
            if cl <= ob['c1_high']:
                state['order_placed'] = True
        else:
            if ch > ob['ob_high']:
                state['phase'] = 'done'; return
            if ch + sp >= ob['c1_low']:
                state['order_placed'] = True


# ─────────────────────────────────────────────────────────────────
# LADDA DATA
# ─────────────────────────────────────────────────────────────────

def load_data(data_dir, symbol, tf, start_year, end_year):
    dfs = []
    for yr in range(start_year, end_year + 1):
        path = Path(data_dir) / symbol / f'{symbol}_{tf}_{yr}.parquet'
        if path.exists():
            dfs.append(pd.read_parquet(path))
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs).sort_values('timestamp').drop_duplicates('timestamp').reset_index(drop=True)
    if df['timestamp'].dt.tz is None:
        df['timestamp'] = df['timestamp'].dt.tz_localize('UTC')
    else:
        df['timestamp'] = df['timestamp'].dt.tz_convert('UTC')
    return df


# ─────────────────────────────────────────────────────────────────
# HJÄLP: SL-hantering
# ─────────────────────────────────────────────────────────────────

def apply_sl_rule(sl_pips, cfg, ps):
    """
    Returnerar justerat SL i pips, eller None om trade ska hoppas över.
    sl_rule: 'skip' = hoppa över, 'raise' = höj till min_sl_pips
    """
    min_sl = cfg.get('min_sl_pips', 2.0)
    rule   = cfg.get('sl_rule', 'skip')
    if sl_pips >= min_sl:
        return sl_pips
    if rule == 'raise':
        return min_sl
    return None  # skip


# ─────────────────────────────────────────────────────────────────
# BACKTEST – LC1
# ─────────────────────────────────────────────────────────────────

def run_lc1(symbol, df_m5, df_m1, cfg):
    ps     = pip_size(symbol)
    sp     = cfg.get('spread_pips', 1.0) * ps
    tp_r   = cfg.get('tp_r', 1.5)
    sl_buf = cfg.get('sl_buf', 0.5) * ps
    trades = []
    active = {}
    traded = set()

    # Lägg till indikatorer på M5
    if any(cfg.get(f'use_{x}', False) for x in ['bb','rsi','adx']):
        df_m5 = add_indicators(df_m5.copy(), cfg)

    m5_ts = df_m5['timestamp'].values
    m1_ts = df_m1['timestamp'].values
    m1_h  = df_m1['high'].values
    m1_l  = df_m1['low'].values
    m5_pd = pd.to_datetime(m5_ts, utc=True)
    m1_pd = pd.to_datetime(m1_ts, utc=True)

    last_m5 = -1
    m5_idx  = 0
    total   = len(m1_ts)

    # Daglig R-tracking
    day_r:   dict[date, float] = {}
    max_day_loss = cfg.get('max_day_loss_r', None)

    for i in range(total):
        ct  = m1_pd[i].to_pydatetime()
        ch  = m1_h[i]
        cl  = m1_l[i]
        day = ct.date()

        while m5_idx + 1 < len(m5_pd) and m5_pd[m5_idx+1] <= m1_pd[i]:
            m5_idx += 1

        if m5_idx > last_m5 + 50:
            last_m5 = m5_idx
            for ob in find_obs(df_m5, symbol, m5_idx, cfg):
                key = (ob['type'], ob['f44_time'])
                if key not in active and key not in traded:
                    active[key] = make_lc1_state(ob)
            active = {k: s for k, s in active.items() if s['phase'] != 'done'}

        for key, state in list(active.items()):
            ob = state['ob']
            if ct <= ob['c3_time']: continue

            update_lc1(state, ch, cl, ct, symbol, cfg)

            if not state['order_placed']: continue
            if state['phase'] == 'done':  continue
            if not trading_time_ok(ct, cfg):
                state['phase'] = 'done'; continue

            # Daglig förlustgräns
            if max_day_loss is not None:
                if day_r.get(day, 0.0) <= -abs(max_day_loss):
                    state['phase'] = 'done'; continue

            if ob['type'] == 'bull':
                ep      = state['entry_trigger']
                sl_raw  = state['tracking_low'] - sl_buf
                sl_pips = (ep - sl_raw) / ps
                sl_adj  = apply_sl_rule(sl_pips, cfg, ps)
                if sl_adj is None:
                    state['phase'] = 'done'; continue
                sl = ep - sl_adj * ps
                R  = ep - sl
                if R <= 0:
                    state['phase'] = 'done'; continue
                # Indikatorfilter (på aktuell M5-bar)
                if not indicator_filter_ok('bull', m5_idx, df_m5, cfg):
                    state['phase'] = 'done'; continue
                tp = ep + tp_r * R
                state['phase'] = 'done'
                traded.add(key)
                trades.append(dict(
                    symbol=symbol, strategy='LC1', direction='BUY', ob_type='bull',
                    entry_time=ct, entry_price=ep, sl_price=sl, tp_price=tp,
                    R_size=R, sl_pips=sl_adj, f44_time=ob['f44_time'],
                    result=None, exit_time=None, exit_price=None, r_result=None,
                    session=get_session(ct), weekday=ct.weekday(),
                ))
            else:
                ep      = state['entry_trigger']
                sl_raw  = state['tracking_high'] + sl_buf + sp
                sl_pips = (sl_raw - ep) / ps
                sl_adj  = apply_sl_rule(sl_pips, cfg, ps)
                if sl_adj is None:
                    state['phase'] = 'done'; continue
                sl = ep + sl_adj * ps
                R  = sl - ep
                if R <= 0:
                    state['phase'] = 'done'; continue
                if not indicator_filter_ok('bear', m5_idx, df_m5, cfg):
                    state['phase'] = 'done'; continue
                tp = ep - tp_r * R
                state['phase'] = 'done'
                traded.add(key)
                trades.append(dict(
                    symbol=symbol, strategy='LC1', direction='SELL', ob_type='bear',
                    entry_time=ct, entry_price=ep, sl_price=sl, tp_price=tp,
                    R_size=R, sl_pips=sl_adj, f44_time=ob['f44_time'],
                    result=None, exit_time=None, exit_price=None, r_result=None,
                    session=get_session(ct), weekday=ct.weekday(),
                ))

    trades = _simulate_exits(trades, m1_pd, m1_h, m1_l, sp, tp_r, day_r)
    return trades


# ─────────────────────────────────────────────────────────────────
# BACKTEST – DIRECT
# ─────────────────────────────────────────────────────────────────

def run_direct(symbol, df_m5, cfg):
    """
    Direct entry: endast M5-data behövs (ingen M1).
    Entry sker vid nästa M5-öppning efter trigger.
    """
    ps     = pip_size(symbol)
    sp     = cfg.get('spread_pips', 0.9) * ps
    tp_r   = cfg.get('tp_r', 0.5)
    sl_buf = cfg.get('sl_buf_direct', 0.3) * ps
    trades = []
    active = {}
    traded = set()

    if any(cfg.get(f'use_{x}', False) for x in ['bb','rsi','adx']):
        df_m5 = add_indicators(df_m5.copy(), cfg)

    h_arr  = df_m5['high'].values
    l_arr  = df_m5['low'].values
    ts_arr = pd.to_datetime(df_m5['timestamp'].values, utc=True)
    total  = len(df_m5)

    day_r: dict[date, float] = {}
    max_day_loss = cfg.get('max_day_loss_r', None)

    last_ob_scan = -1

    for i in range(10, total):
        ct  = ts_arr[i].to_pydatetime()
        ch  = h_arr[i]
        cl  = l_arr[i]
        day = ct.date()

        # Skanna OBs var 50:e bar
        if i > last_ob_scan + 50:
            last_ob_scan = i
            for ob in find_obs(df_m5, symbol, i, cfg):
                key = (ob['type'], ob['f44_time'])
                if key not in active and key not in traded:
                    active[key] = make_direct_state(ob)
            active = {k: s for k, s in active.items() if s['phase'] != 'done'}

        open_trades = [t for t in trades if t['result'] is None]
        for t in open_trades:
            if ct <= t['entry_time']: continue
            if t['direction'] == 'BUY':
                if cl <= t['sl_price']:
                    t.update(result='SL', exit_price=t['sl_price'], exit_time=ct, r_result=-1.0)
                    day_r[day] = day_r.get(day, 0.0) - 1.0
                elif ch >= t['tp_price']:
                    t.update(result='TP', exit_price=t['tp_price'], exit_time=ct, r_result=tp_r)
                    day_r[day] = day_r.get(day, 0.0) + tp_r
            else:
                if ch + sp >= t['sl_price']:
                    t.update(result='SL', exit_price=t['sl_price'], exit_time=ct, r_result=-1.0)
                    day_r[day] = day_r.get(day, 0.0) - 1.0
                elif cl + sp <= t['tp_price']:
                    t.update(result='TP', exit_price=t['tp_price'], exit_time=ct, r_result=tp_r)
                    day_r[day] = day_r.get(day, 0.0) + tp_r

        for key, state in list(active.items()):
            ob = state['ob']
            if ct <= ob['c3_time']: continue

            update_direct(state, ch, cl, ct, symbol, cfg)

            if not state['order_placed']: continue
            if state['phase'] == 'done':  continue
            if not trading_time_ok(ct, cfg):
                continue

            if max_day_loss is not None:
                if day_r.get(day, 0.0) <= -abs(max_day_loss):
                    state['phase'] = 'done'; continue

            if ob['type'] == 'bull':
                ep      = cl + sp   # entry = ask vid touch
                sl      = ob['ob_low'] - sl_buf
                sl_pips = (ep - sl) / ps
                sl_adj  = apply_sl_rule(sl_pips, cfg, ps)
                if sl_adj is None:
                    state['phase'] = 'done'; continue
                sl = ep - sl_adj * ps
                R  = ep - sl
                if R <= 0:
                    state['phase'] = 'done'; continue
                if not indicator_filter_ok('bull', i, df_m5, cfg):
                    state['phase'] = 'done'; continue
                tp = ep + tp_r * R
                state['phase'] = 'done'
                traded.add(key)
                trades.append(dict(
                    symbol=symbol, strategy='Direct', direction='BUY', ob_type='bull',
                    entry_time=ct, entry_price=ep, sl_price=sl, tp_price=tp,
                    R_size=R, sl_pips=sl_adj, f44_time=ob['f44_time'],
                    result=None, exit_time=None, exit_price=None, r_result=None,
                    session=get_session(ct), weekday=ct.weekday(),
                ))
            else:
                ep      = ch        # entry = bid vid touch
                sl      = ob['ob_high'] + sl_buf + sp
                sl_pips = (sl - ep) / ps
                sl_adj  = apply_sl_rule(sl_pips, cfg, ps)
                if sl_adj is None:
                    state['phase'] = 'done'; continue
                sl = ep + sl_adj * ps
                R  = sl - ep
                if R <= 0:
                    state['phase'] = 'done'; continue
                if not indicator_filter_ok('bear', i, df_m5, cfg):
                    state['phase'] = 'done'; continue
                tp = ep - tp_r * R
                state['phase'] = 'done'
                traded.add(key)
                trades.append(dict(
                    symbol=symbol, strategy='Direct', direction='SELL', ob_type='bear',
                    entry_time=ct, entry_price=ep, sl_price=sl, tp_price=tp,
                    R_size=R, sl_pips=sl_adj, f44_time=ob['f44_time'],
                    result=None, exit_time=None, exit_price=None, r_result=None,
                    session=get_session(ct), weekday=ct.weekday(),
                ))

    for t in [t for t in trades if t['result'] is None]:
        t.update(result='OPEN', r_result=0.0)

    return trades


# ─────────────────────────────────────────────────────────────────
# SIMULERA EXITS (SL/TP) PÅ M1-DATA – används av LC1
# ─────────────────────────────────────────────────────────────────

def _simulate_exits(trades, m1_pd, m1_h, m1_l, sp, tp_r, day_r):
    open_t = [t for t in trades if t['result'] is None]
    total  = len(m1_pd)

    for i in range(total):
        if not open_t: break
        ct = m1_pd[i].to_pydatetime()
        ch = m1_h[i]
        cl = m1_l[i]
        day = ct.date()
        for t in open_t[:]:
            if ct <= t['entry_time']: continue
            if t['direction'] == 'BUY':
                if cl <= t['sl_price']:
                    t.update(result='SL', exit_price=t['sl_price'], exit_time=ct, r_result=-1.0)
                    day_r[day] = day_r.get(day, 0.0) - 1.0
                    open_t.remove(t)
                elif ch >= t['tp_price']:
                    t.update(result='TP', exit_price=t['tp_price'], exit_time=ct, r_result=tp_r)
                    day_r[day] = day_r.get(day, 0.0) + tp_r
                    open_t.remove(t)
            else:
                if ch + sp >= t['sl_price']:
                    t.update(result='SL', exit_price=t['sl_price'], exit_time=ct, r_result=-1.0)
                    day_r[day] = day_r.get(day, 0.0) - 1.0
                    open_t.remove(t)
                elif cl + sp <= t['tp_price']:
                    t.update(result='TP', exit_price=t['tp_price'], exit_time=ct, r_result=tp_r)
                    day_r[day] = day_r.get(day, 0.0) + tp_r
                    open_t.remove(t)

    for t in open_t:
        t.update(result='OPEN', r_result=0.0)

    return trades


# ─────────────────────────────────────────────────────────────────
# HUVUD-ENTRY: kör backtest för en eller flera strategier
# ─────────────────────────────────────────────────────────────────

def run_backtest(cfg, progress_cb=None):
    """
    Kör backtest enligt cfg och returnerar DataFrame med alla trades.
    progress_cb(symbol, pct) anropas om angiven (för Streamlit-progress).
    """
    data_dir   = cfg.get('data_dir', r'E:\duka_data')
    symbols    = cfg.get('symbols', ['EURUSD','GBPUSD','AUDUSD','USDJPY'])
    start_year = cfg.get('start_year', 2018)
    end_year   = cfg.get('end_year', 2025)
    strategies = cfg.get('strategies', ['LC1'])  # ['LC1'], ['Direct'], eller ['LC1','Direct']

    all_trades = []

    for sym in symbols:
        if progress_cb: progress_cb(sym, 0)

        df_m5 = load_data(data_dir, sym, 'M5', start_year, end_year)
        if df_m5.empty:
            continue

        if 'LC1' in strategies:
            df_m1 = load_data(data_dir, sym, 'M1', start_year, end_year)
            if not df_m1.empty:
                trades = run_lc1(sym, df_m5, df_m1, cfg)
                all_trades.extend(trades)

        if 'Direct' in strategies:
            trades = run_direct(sym, df_m5, cfg)
            all_trades.extend(trades)

        if progress_cb: progress_cb(sym, 100)

    if not all_trades:
        return pd.DataFrame()

    df = pd.DataFrame(all_trades)
    df['entry_time'] = pd.to_datetime(df['entry_time'], utc=True)
    df['exit_time']  = pd.to_datetime(df['exit_time'],  utc=True, errors='coerce')
    df['year']       = df['entry_time'].dt.year
    df['month']      = df['entry_time'].dt.month
    df['weekday_name'] = df['weekday'].map({0:'Mån',1:'Tis',2:'Ons',3:'Tor',4:'Fre'})
    return df
