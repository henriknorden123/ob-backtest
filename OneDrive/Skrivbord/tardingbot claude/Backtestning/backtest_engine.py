# backtest_engine.py
# Delad backtest-motor för LC1 (ob_robot.py) och Direct (ob_robot_fix6.py)
#
# ── ARKITEKTUR ──────────────────────────────────────────────────────────────
# M5   → OB-detektion (precompute_obs, en gång, lookahead-safe)
# M1   → State machines: BOS-check, LC1-tracking, entry-trigger, exit-check
# Tick → Konfliktlösning: entry + SL/TP på samma M1-bar → exakt tick-utfall
#
# ── REALISM-REGLER ──────────────────────────────────────────────────────────
# A  – Fast spread 1.0 pip på alla par
# B  – LC1  = stop-order:  entry + TP samma bar → ticks avgör kronologiskt
#             entry + SL samma bar → ticks avgör kronologiskt
# C  – Direct = limit-order: entry + TP samma bar → ticks avgör
#               entry + SL samma bar → ticks avgör
# D  – SL + TP samma bar (öppen position) → ticks avgör
# E  – BOS och entry aldrig på samma bar
# F  – M5-skanning på stängd bar (bar i-1), aldrig pågående
# G  – LC1 tracking uppdateras på M1-stängning (exakt som live-bot)
# H  – Force-close 21:55 Stockholm
# I  – LC1 STALE-check: >5pip bortom trigger → invalidera
# J  – min_sl_pips = 2.0 default
# ────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from zoneinfo import ZoneInfo
from datetime import datetime, timedelta

LOCAL_TZ   = ZoneInfo('Europe/Stockholm')
BATCH_SIZE = 50_000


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
    loc = dt_utc.astimezone(LOCAL_TZ)
    wd  = loc.weekday()
    hm  = loc.hour * 60 + loc.minute
    if wd in (5, 6):                    return False
    if wd == 4 and hm >= 21 * 60 + 55: return False
    if hm >= 21 * 60 + 55:             return False
    if hm < 1 * 60:                    return False
    if wd not in cfg.get('allowed_weekdays', [0,1,2,3,4]): return False
    if get_session(dt_utc) not in cfg.get('allowed_sessions',
            ['London','London-NY','New York','Asian']): return False
    return True

def _is_force_close(dt_utc):
    loc = dt_utc.astimezone(LOCAL_TZ)
    return loc.weekday() <= 4 and loc.hour * 60 + loc.minute >= 21 * 60 + 55


# ─────────────────────────────────────────────────────────────────
# OB-DETEKTION (M5)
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

def _build_sparse_table_max(arr):
    """
    Bygger en sparse table för range-maximum queries på arr.
    Query: range_max(i, j) = max(arr[i:j+1]) på O(1).
    Bygg-tid: O(n log n), minne: O(n log n).
    """
    n = len(arr)
    k = max(1, int(np.log2(n)) + 1)
    st = np.empty((k, n), dtype=arr.dtype)
    st[0] = arr
    for j in range(1, k):
        length = 1 << j
        end = n - length + 1
        if end <= 0: break
        st[j, :end] = np.maximum(st[j-1, :end], st[j-1, (1 << (j-1)):end + (1 << (j-1))])
    return st

def _build_sparse_table_min(arr):
    """Sparse table för range-minimum queries."""
    n = len(arr)
    k = max(1, int(np.log2(n)) + 1)
    st = np.empty((k, n), dtype=arr.dtype)
    st[0] = arr
    for j in range(1, k):
        length = 1 << j
        end = n - length + 1
        if end <= 0: break
        st[j, :end] = np.minimum(st[j-1, :end], st[j-1, (1 << (j-1)):end + (1 << (j-1))])
    return st

def _range_max(st, i, j):
    """max(arr[i:j+1]) på O(1). Returnerar -inf om tomt intervall."""
    if i > j: return -np.inf
    k = int(np.log2(j - i + 1))
    return max(st[k, i], st[k, j - (1 << k) + 1])

def _range_min(st, i, j):
    """min(arr[i:j+1]) på O(1). Returnerar +inf om tomt intervall."""
    if i > j: return np.inf
    k = int(np.log2(j - i + 1))
    return min(st[k, i], st[k, j - (1 << k) + 1])


def find_obs_all(df, symbol, cfg):
    """
    Kör OB-detektion EN GÅNG på hela df_m5.
    Returnerar lista med OBs, var och en med 'visible_from' = första bar
    där OBen är synlig (c3 + ob_cb, dvs när fractalkravet är uppfyllt).
    Lookahead-safe: OBen syns inte förrän fractalen är bekräftad.

    BOS-sökning: O(n) via next_shadow-array.
    För varje BOS-fractal x: next_shadow_h[x] = nästa bar-index j > x
    där h[j] > h[x]. Fractalen x är "orört" vid position fi om
    next_shadow_h[x] >= fi, dvs ingen bar mellan x och fi överskuggar x.
    Byggs i ett enda O(n)-sweep med monoton stack.
    """
    ps         = pip_size(symbol)
    fvg        = cfg.get('fvg_min_pips', 0.3) * ps - 1e-8
    max_ob_ps  = cfg.get('max_ob_pips', 15.0) * ps
    min_ob_ps  = cfg.get('min_ob_pips', 0.0) * ps
    max_c1_d   = cfg.get('max_c1_distance', 9)
    fractal_ob = cfg.get('fractal_ob', 'f44')
    ob_cb      = 5 if fractal_ob == 'f55' else 4

    h = df['high'].values.astype(np.float64)
    l = df['low'].values.astype(np.float64)
    t = df['timestamp'].values
    n = len(df)
    if n < 20: return []

    fh_ob, fl_ob = find_f55(h, l) if fractal_ob == 'f55' else find_f44(h, l)
    fh_bo, fl_bo = find_f44(h, l)

    max_ob_fi = n - 1 - ob_cb
    max_bo_fi = n - 1 - 4

    hi_ob = np.where(fh_ob)[0]; hi_ob = hi_ob[hi_ob <= max_ob_fi]
    lo_ob = np.where(fl_ob)[0]; lo_ob = lo_ob[lo_ob <= max_ob_fi]
    hi_bo = np.where(fh_bo)[0]; hi_bo = hi_bo[hi_bo <= max_bo_fi]
    lo_bo = np.where(fl_bo)[0]; lo_bo = lo_bo[lo_bo <= max_bo_fi]

    # ── Next-shadow arrays (O(n) sweep) ──────────────────────────
    # next_shadow_h[i] = minsta j > i där h[j] > h[i], annars n
    # next_shadow_l[i] = minsta j > i där l[j] < l[i], annars n
    # Används för att avgöra om BOS-fractal x är "orört" vid position fi:
    #   orört om next_shadow_h[x] >= fi  (för high-fractaler)
    #   orört om next_shadow_l[x] >= fi  (för low-fractaler)
    next_shadow_h = np.full(n, n, dtype=np.int64)
    next_shadow_l = np.full(n, n, dtype=np.int64)

    # Bygg med monoton stack (bakåt-sweep)
    stack = []
    for i in range(n - 1, -1, -1):
        while stack and h[stack[-1]] <= h[i]:
            stack.pop()
        next_shadow_h[i] = stack[-1] if stack else n
        stack.append(i)

    stack = []
    for i in range(n - 1, -1, -1):
        while stack and l[stack[-1]] >= l[i]:
            stack.pop()
        next_shadow_l[i] = stack[-1] if stack else n
        stack.append(i)

    # Bygg sparse tables för range-min/max (används för ob_size och penetreringscheck)
    st_h_max = _build_sparse_table_max(h)
    st_l_min = _build_sparse_table_min(l)

    def to_utc(ts):
        p = pd.Timestamp(ts)
        return p.tz_localize('UTC') if p.tzinfo is None else p.tz_convert('UTC')

    obs = []

    # ── BULL OBs ──────────────────────────────────────────────────
    for fi in lo_ob:
        c1 = None
        for i in range(fi, min(fi + max_c1_d + 1, n - 2)):
            if l[i+2] - h[i] >= fvg: c1 = i; break
        if c1 is None or c1 + 2 >= n: continue
        c3 = c1 + 2; c1h = h[c1]
        obl = _range_min(st_l_min, fi, c1)
        if c1h - obl > max_ob_ps or c1h - obl < min_ob_ps: continue

        visible_from = c3 + ob_cb
        if visible_from >= n: continue
        # ob_low penetrering innan OBet bekräftas
        if _range_min(st_l_min, c3, visible_from) < obl: continue

        # BOS-fractal: hi_bo[x] < fi, h[x] > c1h, next_shadow_h[x] >= fi
        # next_shadow_h[x] >= fi ↔ ingen bar i (x, fi) är högre än h[x]
        cands = hi_bo[hi_bo < fi]
        if len(cands) == 0: continue
        cands_h = h[cands]
        # Filtrera: h[x] > c1h och next_shadow_h[x] >= fi
        valid = (cands_h > c1h) & (next_shadow_h[cands] >= fi)
        vt = cands[valid]
        if len(vt) == 0: continue
        # Välj den med lägst h (svagaste BOS) = min(vt, key=h[x])
        ti = vt[np.argmin(h[vt])]

        obs.append(dict(
            type='bull', c1_high=c1h, ob_low=obl,
            bos_level=h[ti], f44_time=to_utc(t[fi]),
            c3_time=to_utc(t[c3]), c1_dist=c1-fi,
            visible_from=visible_from,
        ))

    # ── BEAR OBs ──────────────────────────────────────────────────
    for fi in hi_ob:
        c1 = None
        for i in range(fi, min(fi + max_c1_d + 1, n - 2)):
            if l[i] - h[i+2] >= fvg: c1 = i; break
        if c1 is None or c1 + 2 >= n: continue
        c3 = c1 + 2; c1l = l[c1]
        obh = _range_max(st_h_max, fi, c1)
        if obh - c1l > max_ob_ps or obh - c1l < min_ob_ps: continue

        visible_from = c3 + ob_cb
        if visible_from >= n: continue
        # ob_high penetrering innan OBet bekräftas
        if _range_max(st_h_max, c3, visible_from) > obh: continue

        # BOS-fractal: lo_bo[x] < fi, l[x] < c1l, next_shadow_l[x] >= fi
        cands = lo_bo[lo_bo < fi]
        if len(cands) == 0: continue
        cands_l = l[cands]
        valid = (cands_l < c1l) & (next_shadow_l[cands] >= fi)
        vt = cands[valid]
        if len(vt) == 0: continue
        # Välj den med högst l (svagaste BOS)
        ti = vt[np.argmax(l[vt])]

        obs.append(dict(
            type='bear', c1_low=c1l, ob_high=obh,
            bos_level=l[ti], f44_time=to_utc(t[fi]),
            c3_time=to_utc(t[c3]), c1_dist=c1-fi,
            visible_from=visible_from,
        ))

    return obs


def precompute_obs(df_m5, symbol, cfg):
    """
    Kör find_obs_all EN GÅNG på hela df_m5.
    Returnerar (obs_by_bar dict, obs_sorted list).
    obs_by_bar: bar_idx -> lista med OBs som blir synliga vid just den baren.
    obs_sorted: alla OBs sorterade på visible_from för sliding-window.
    Lookahead-safe: visible_from = c3 + ob_cb, dvs när fractalkravet är uppfyllt.
    """
    all_obs    = find_obs_all(df_m5, symbol, cfg)
    obs_by_bar = {}
    for ob in all_obs:
        idx = ob['visible_from']
        if idx not in obs_by_bar:
            obs_by_bar[idx] = []
        obs_by_bar[idx].append(ob)
    obs_sorted = sorted(all_obs, key=lambda o: o['visible_from'])
    return obs_by_bar, obs_sorted


# ─────────────────────────────────────────────────────────────────
# STATE MACHINES
# ─────────────────────────────────────────────────────────────────

def make_lc1_state(ob):
    return {'ob': ob, 'phase': 'wait_bos', 'tracking_low': None,
            'tracking_high': None, 'entry_trigger': None, 'order_placed': False}

def make_direct_state(ob):
    return {'ob': ob, 'phase': 'wait_bos', 'order_placed': False}

def update_lc1(state, ch, cl, ct, symbol, cfg):
    """Uppdaterar LC1-state på stängd M1-bar (exakt som live-bot)."""
    if state['phase'] == 'done': return
    ob = state['ob']; ps = pip_size(symbol)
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
            if cl < ob['ob_low']: state['phase'] = 'done'; return
            if not trading_time_ok(ct, cfg): state['phase'] = 'done'; return
            state['tracking_low']  = cl
            state['entry_trigger'] = ch + eb + sp
            state['phase']         = 'tracking'
        else:
            if ch < ob['c1_low']: return
            if ch > ob['ob_high']: state['phase'] = 'done'; return
            if not trading_time_ok(ct, cfg): state['phase'] = 'done'; return
            state['tracking_high'] = ch
            state['entry_trigger'] = cl - eb
            state['phase']         = 'tracking'
        return

    if state['phase'] == 'tracking':
        if ob['type'] == 'bull':
            if cl < ob['ob_low']: state['phase'] = 'done'; return
            if cl < state['tracking_low']:
                state['tracking_low']  = cl
                state['entry_trigger'] = ch + eb + sp
        else:
            if ch > ob['ob_high']: state['phase'] = 'done'; return
            if ch > state['tracking_high']:
                state['tracking_high'] = ch
                state['entry_trigger'] = cl - eb


# ─────────────────────────────────────────────────────────────────
# SL-HANTERING
# ─────────────────────────────────────────────────────────────────

def apply_sl_rule(sl_pips, cfg, ps):
    min_sl = cfg.get('min_sl_pips', 2.0)
    max_sl = cfg.get('max_sl_pips', 20.0)
    rule   = cfg.get('sl_rule', 'skip')
    if sl_pips > max_sl:  return None
    if sl_pips >= min_sl: return sl_pips
    if rule == 'raise':   return min_sl
    return None


# ─────────────────────────────────────────────────────────────────
# LADDA DATA
# ─────────────────────────────────────────────────────────────────

def load_data(data_dir, symbol, tf, start_year, end_year):
    dfs = []
    for yr in range(start_year, end_year + 1):
        path = Path(data_dir) / symbol / f'{symbol}_{tf}_{yr}.parquet'
        if path.exists(): dfs.append(pd.read_parquet(path))
    if not dfs: return pd.DataFrame()
    df = pd.concat(dfs).sort_values('timestamp').drop_duplicates('timestamp').reset_index(drop=True)
    if df['timestamp'].dt.tz is None:
        df['timestamp'] = df['timestamp'].dt.tz_localize('UTC')
    else:
        df['timestamp'] = df['timestamp'].dt.tz_convert('UTC')
    return df

def ticks_available(data_dir, symbol, start_year, end_year):
    for yr in range(start_year, end_year + 1):
        if (Path(data_dir) / symbol / f'{symbol}_ticks_{yr}.parquet').exists():
            return True
    return False


# ─────────────────────────────────────────────────────────────────
# TICK-KONFLIKTLÖSNING
# ─────────────────────────────────────────────────────────────────

# Per-år tick-cache: {(data_dir, symbol, year): {minute_ns: (bid_arr, ask_arr)}}
_tick_cache = {}

def _get_tick_index(data_dir, symbol, year, sp):
    """
    Bygger (eller returnerar cachad) tick-index för ett år.
    Index: dict { minute_start_ns -> (bid_arr, ask_arr) }
    Byggs en gång per år – O(n) – sedan O(1) lookup per minut.
    """
    cache_key = (data_dir, symbol, year)
    if cache_key in _tick_cache:
        return _tick_cache[cache_key]

    path = Path(data_dir) / symbol / f'{symbol}_ticks_{year}.parquet'
    if not path.exists():
        _tick_cache[cache_key] = None
        return None

    try:
        pf  = pq.ParquetFile(str(path))
        idx = {}  # minute_ns -> (bids_list, asks_list)
        for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=['timestamp', 'bid']):
            df = batch.to_pandas()
            if df['timestamp'].dt.tz is None:
                df['timestamp'] = df['timestamp'].dt.tz_localize('UTC')
            else:
                df['timestamp'] = df['timestamp'].dt.tz_convert('UTC')
            ts_ns = df['timestamp'].values.astype(np.int64)
            bid   = df['bid'].values.astype(np.float64)
            ask   = bid + sp
            mins  = (ts_ns // 60_000_000_000) * 60_000_000_000
            # Gruppera per minut direkt i batchen
            unique_m = np.unique(mins)
            for m in unique_m:
                mask = mins == m
                m_int = int(m)
                if m_int not in idx:
                    idx[m_int] = (bid[mask], ask[mask])
                else:
                    # Sällsynt: batch-gräns mitt i en minut
                    b0, a0 = idx[m_int]
                    idx[m_int] = (np.concatenate([b0, bid[mask]]),
                                  np.concatenate([a0, ask[mask]]))
        if not idx:
            _tick_cache[cache_key] = None
            return None
        _tick_cache[cache_key] = idx
        print(f'[tick-index] {symbol} {year}: {len(idx)} minuter indexerade')
        return idx
    except Exception as e:
        print(f'[tick-index] Fel: {e}')
        _tick_cache[cache_key] = None
        return None


def _load_ticks_for_bar(data_dir, symbol, bar_start, sp):
    """
    Returnerar (bid_arr, ask_arr) för M1-baren som börjar vid bar_start.
    Använder per-år tick-index för O(1) lookup.
    """
    idx = _get_tick_index(data_dir, symbol, bar_start.year, sp)
    if idx is None:
        return None
    minute_ns = int(pd.Timestamp(bar_start).value // 60_000_000_000) * 60_000_000_000
    result = idx.get(minute_ns)
    if result is None:
        return None
    bid_arr, ask_arr = result
    return None, bid_arr, ask_arr  # ts_arr=None (ej använd)


def resolve_conflict_ticks(data_dir, symbol, bar_start, sp,
                           direction, ep, sl_price, tp_price, tp_r, fallback_pessimistic=True):
    """
    Avgör exakt utfall för en konflikt-bar (entry + SL/TP på samma M1-bar).
    Laddar ticks för just den minuten och söker kronologiskt.

    direction: 'BUY' eller 'SELL'
    ep:        entry price (ask för BUY, bid för SELL)
    sl_price:  SL-nivå
    tp_price:  TP-nivå
    tp_r:      TP i R-multiplar (för r_result)

    Returnerar dict med result, exit_price, r_result.
    Om tick-data saknas: fallback till pessimistisk (SL).
    """
    ticks = _load_ticks_for_bar(data_dir, symbol, bar_start, sp)

    if ticks is None:
        if fallback_pessimistic:
            return dict(result='SL', exit_price=sl_price, r_result=-1.0)
        return None

    _, bid_arr, ask_arr = ticks

    # Sök kronologiskt efter första SL- eller TP-träff efter entry
    entry_passed = False
    for i in range(len(bid_arr)):
        bid = bid_arr[i]
        ask = ask_arr[i]

        if not entry_passed:
            if direction == 'BUY'  and ask >= ep: entry_passed = True
            if direction == 'SELL' and bid <= ep: entry_passed = True
            if not entry_passed: continue

        # Nu är vi "inne i traden" – kolla SL/TP
        if direction == 'BUY':
            if bid <= sl_price:
                return dict(result='SL', exit_price=sl_price, r_result=-1.0)
            if bid >= tp_price:
                return dict(result='TP', exit_price=tp_price, r_result=tp_r)
        else:  # SELL
            if ask >= sl_price:
                return dict(result='SL', exit_price=sl_price, r_result=-1.0)
            if ask <= tp_price:
                return dict(result='TP', exit_price=tp_price, r_result=tp_r)

    # Ticks tog slut utan att träffa SL/TP – trade öppnas normalt
    return None  # Signalerar: ingen omedelbar exit, trade lever vidare


def resolve_exit_conflict_ticks(data_dir, symbol, bar_start, sp,
                                direction, sl_price, tp_price, tp_r):
    """
    Avgör exakt utfall för öppen position där SL+TP båda träffas på samma M1-bar.
    Laddar ticks och söker kronologiskt.
    Returnerar dict med result/exit_price/r_result, eller None om ingen konflikt löses.
    """
    ticks = _load_ticks_for_bar(data_dir, symbol, bar_start, sp)
    if ticks is None:
        return dict(result='SL', exit_price=sl_price, r_result=-1.0)  # pessimistisk fallback

    _, bid_arr, ask_arr = ticks
    for i in range(len(bid_arr)):
        bid = bid_arr[i]
        ask = ask_arr[i]
        if direction == 'BUY':
            if bid <= sl_price:
                return dict(result='SL', exit_price=sl_price, r_result=-1.0)
            if bid >= tp_price:
                return dict(result='TP', exit_price=tp_price, r_result=tp_r)
        else:
            if ask >= sl_price:
                return dict(result='SL', exit_price=sl_price, r_result=-1.0)
            if ask <= tp_price:
                return dict(result='TP', exit_price=tp_price, r_result=tp_r)
    return None


# ─────────────────────────────────────────────────────────────────
# EXIT-HANTERING PÅ M1
# ─────────────────────────────────────────────────────────────────

def _check_exits_m1(open_t, ch, cl, ct, day, day_r, tp_r, sp,
                    data_dir, symbol, use_ticks):
    """
    SL/TP-check på stängd M1-bar.
    BUY exits på bid (cl/ch), SELL exits på ask (cl+sp / ch+sp).
    Konflikt SL+TP samma bar → ticks avgör om tillgängligt, annars SL.
    """
    for t in open_t[:]:
        if ct <= t['entry_time']: continue
        bar_start = ct.replace(second=0, microsecond=0)

        if t['direction'] == 'BUY':
            sl_hit = cl <= t['sl_price']
            tp_hit = ch >= t['tp_price']
            if sl_hit and tp_hit:
                # Konflikt – använd ticks
                if use_ticks:
                    res = resolve_exit_conflict_ticks(
                        data_dir, symbol, bar_start, sp,
                        'BUY', t['sl_price'], t['tp_price'], tp_r)
                else:
                    res = dict(result='SL', exit_price=t['sl_price'], r_result=-1.0)
                if res:
                    t.update(exit_time=ct, **res)
                    day_r[day] = day_r.get(day, 0.0) + res['r_result']
                    open_t.remove(t)
            elif sl_hit:
                t.update(result='SL', exit_price=t['sl_price'],
                         exit_time=ct, r_result=-1.0)
                day_r[day] = day_r.get(day, 0.0) - 1.0
                open_t.remove(t)
            elif tp_hit:
                t.update(result='TP', exit_price=t['tp_price'],
                         exit_time=ct, r_result=tp_r)
                day_r[day] = day_r.get(day, 0.0) + tp_r
                open_t.remove(t)
        else:  # SELL
            ask_h = ch + sp; ask_l = cl + sp
            sl_hit = ask_h >= t['sl_price']
            tp_hit = ask_l <= t['tp_price']
            if sl_hit and tp_hit:
                if use_ticks:
                    res = resolve_exit_conflict_ticks(
                        data_dir, symbol, bar_start, sp,
                        'SELL', t['sl_price'], t['tp_price'], tp_r)
                else:
                    res = dict(result='SL', exit_price=t['sl_price'], r_result=-1.0)
                if res:
                    t.update(exit_time=ct, **res)
                    day_r[day] = day_r.get(day, 0.0) + res['r_result']
                    open_t.remove(t)
            elif sl_hit:
                t.update(result='SL', exit_price=t['sl_price'],
                         exit_time=ct, r_result=-1.0)
                day_r[day] = day_r.get(day, 0.0) - 1.0
                open_t.remove(t)
            elif tp_hit:
                t.update(result='TP', exit_price=t['tp_price'],
                         exit_time=ct, r_result=tp_r)
                day_r[day] = day_r.get(day, 0.0) + tp_r
                open_t.remove(t)


def _force_close_all(open_t, active, ch, cl, sp, ct, day, day_r):
    """Stänger alla positioner vid 21:55 på senaste pris."""
    for t in open_t[:]:
        if t['result'] is not None: continue
        ep = t['entry_price']; R = t['R_size']
        if t['direction'] == 'BUY':
            exit_p   = cl  # bid
            r_result = (exit_p - ep) / R
        else:
            exit_p   = ch + sp  # ask
            r_result = (ep - exit_p) / R
        t.update(result='FC', exit_price=exit_p, exit_time=ct,
                 r_result=round(r_result, 4))
        day_r[day] = day_r.get(day, 0.0) + r_result
        open_t.remove(t)
    for state in active.values():
        state['phase'] = 'done'


# ─────────────────────────────────────────────────────────────────
# LC1-RUNNER (M5 OBs + M1 state machine + ticks vid konflikt)
# ─────────────────────────────────────────────────────────────────

def run_lc1_m1(symbol, df_m5, df_m1, data_dir, cfg, use_ticks):
    ps     = pip_size(symbol)
    sp     = cfg.get('spread_pips', 1.0) * ps
    tp_r   = cfg.get('tp_r', 1.5)
    sl_buf = cfg.get('sl_buf', 0.5) * ps
    eb     = cfg.get('entry_buf', 0.2) * ps
    max_day_loss  = cfg.get('max_day_loss_r', None)
    max_ob_age    = cfg.get('max_ob_age_bars', 50)

    print(f'[{symbol}] Pre-beräknar OBs för LC1...')
    obs_by_bar, obs_sorted = precompute_obs(df_m5, symbol, cfg)
    print(f'[{symbol}] {len(obs_sorted)} OBs klara. Kör LC1 M1-loop...')

    m5_ts_utc    = pd.to_datetime(df_m5['timestamp'].values, utc=True)
    m5_time_to_i = {t: i for i, t in enumerate(m5_ts_utc)}

    m1_ts = pd.to_datetime(df_m1['timestamp'].values, utc=True).to_pydatetime()
    m1_h  = df_m1['high'].values.astype(np.float64)
    m1_l  = df_m1['low'].values.astype(np.float64)

    active       = {}
    traded       = set()
    trades       = []
    day_r        = {}
    open_t       = []
    last_m5_idx  = -1
    fc_days_done = set()
    ob_ptr       = 0   # pekare i obs_sorted

    for i in range(len(m1_ts)):
        ct  = m1_ts[i]
        ch  = m1_h[i]
        cl  = m1_l[i]
        day = ct.date()

        # ── Force-close 21:55 ─────────────────────────────────
        if _is_force_close(ct):
            if day not in fc_days_done:
                fc_days_done.add(day)
                _force_close_all(open_t, active, ch, cl, sp, ct, day, day_r)
                active = {}
            continue

        # ── M5-bar-stängning: sliding window av OBs ───────────
        m5_bar_ts = pd.Timestamp(ct.replace(second=0, microsecond=0,
                                  minute=(ct.minute // 5) * 5))
        idx = m5_time_to_i.get(m5_bar_ts)
        if idx is not None and idx > last_m5_idx:
            last_m5_idx = idx
            # Lägg till nya OBs vars visible_from <= idx
            while ob_ptr < len(obs_sorted) and obs_sorted[ob_ptr]['visible_from'] <= idx:
                ob = obs_sorted[ob_ptr]
                key = (ob['type'], ob['f44_time'])
                if key not in active and key not in traded:
                    active[key] = make_lc1_state(ob)
                ob_ptr += 1
            # Rensa OBs som är för gamla (wait_bos > max_ob_age M5-bars)
            active = {k: s for k, s in active.items()
                      if s['phase'] != 'done' and
                      not (s['phase'] == 'wait_bos' and
                           idx - s['ob']['visible_from'] > max_ob_age)}

        # ── Exit-check på öppna trades ────────────────────────
        if open_t:
            _check_exits_m1(open_t, ch, cl, ct, day, day_r, tp_r, sp,
                            data_dir, symbol, use_ticks)

        # ── LC1 state machine på M1-stängning ────────────────
        for key, state in list(active.items()):
            if state['phase'] == 'done': continue
            ob = state['ob']
            if ct <= ob['c3_time']: continue

            # Uppdatera tracking
            update_lc1(state, ch, cl, ct, symbol, cfg)

            if state['phase'] != 'tracking' or not state['entry_trigger']: continue
            if state['order_placed']: continue
            if not trading_time_ok(ct, cfg): continue
            if max_day_loss and day_r.get(day, 0.0) <= -abs(max_day_loss): continue

            ot = ob['type']
            trigger = state['entry_trigger']

            # STALE-check: >5 pip bortom trigger
            if ot == 'bull' and cl < trigger - 5 * ps:
                state['phase'] = 'done'; continue
            if ot == 'bear' and ch > trigger + 5 * ps:
                state['phase'] = 'done'; continue

            # Entry-check: pris når trigger på denna M1-bar
            if ot == 'bull':
                if ch < trigger: continue  # trigger ej nådd
                ep     = trigger
                sl_raw = state['tracking_low'] - sl_buf
                sl_pips = (ep - sl_raw) / ps
                sl_adj  = apply_sl_rule(sl_pips, cfg, ps)
                if sl_adj is None: state['phase'] = 'done'; continue
                sl = ep - sl_adj * ps; R = ep - sl
                if R <= 0: state['phase'] = 'done'; continue
                tp = ep + tp_r * R; direction = 'BUY'
            else:
                if cl > trigger: continue
                ep     = trigger
                sl_raw = state['tracking_high'] + sl_buf + sp
                sl_pips = (sl_raw - ep) / ps
                sl_adj  = apply_sl_rule(sl_pips, cfg, ps)
                if sl_adj is None: state['phase'] = 'done'; continue
                sl = ep + sl_adj * ps; R = sl - ep
                if R <= 0: state['phase'] = 'done'; continue
                tp = ep - tp_r * R; direction = 'SELL'

            state['phase'] = 'done'; state['order_placed'] = True
            traded.add(key)

            # Konflikt: entry + SL/TP på samma bar?
            bar_start = ct.replace(second=0, microsecond=0)
            sl_hit = (direction == 'BUY'  and cl <= sl) or \
                     (direction == 'SELL' and ch + sp >= sl)
            tp_hit = (direction == 'BUY'  and ch >= tp) or \
                     (direction == 'SELL' and cl + sp <= tp)

            immediate = None
            if sl_hit or tp_hit:
                if use_ticks:
                    immediate = resolve_conflict_ticks(
                        data_dir, symbol, bar_start, sp,
                        direction, ep, sl, tp, tp_r)
                else:
                    # LC1 stop-order: entry + TP → TP, entry + SL → SL
                    if sl_hit:
                        immediate = dict(result='SL', exit_price=sl, r_result=-1.0)
                    else:
                        immediate = dict(result='TP', exit_price=tp, r_result=tp_r)

            trade = dict(
                symbol=symbol, strategy='LC1', direction=direction,
                ob_type=ot, entry_time=ct, entry_price=ep,
                sl_price=sl, tp_price=tp, R_size=R, sl_pips=sl_adj,
                f44_time=ob['f44_time'],
                result=None, exit_time=None, exit_price=None, r_result=None,
                session=get_session(ct), weekday=ct.weekday(),
            )
            if immediate:
                trade.update(exit_time=ct, **immediate)
                day_r[day] = day_r.get(day, 0.0) + immediate['r_result']
            else:
                open_t.append(trade)
            trades.append(trade)

    for t in [t for t in trades if t['result'] is None]:
        t.update(result='OPEN', r_result=0.0)
    return trades


# ─────────────────────────────────────────────────────────────────
# DIRECT-RUNNER (M5 OBs + M1 state machine + ticks vid konflikt)
# ─────────────────────────────────────────────────────────────────

def run_direct_m1(symbol, df_m5, df_m1, data_dir, cfg, use_ticks):
    ps     = pip_size(symbol)
    sp     = cfg.get('spread_pips', 1.0) * ps
    tp_r   = cfg.get('tp_r', 0.5)
    sl_buf = cfg.get('sl_buf_direct', 0.3) * ps
    max_day_loss  = cfg.get('max_day_loss_r', None)
    max_ob_age    = cfg.get('max_ob_age_bars', 50)

    print(f'[{symbol}] Pre-beräknar OBs för Direct...')
    obs_by_bar, obs_sorted = precompute_obs(df_m5, symbol, cfg)
    print(f'[{symbol}] {len(obs_sorted)} OBs klara. Kör Direct M1-loop...')

    m5_ts_utc    = pd.to_datetime(df_m5['timestamp'].values, utc=True)
    m5_time_to_i = {t: i for i, t in enumerate(m5_ts_utc)}

    m1_ts = pd.to_datetime(df_m1['timestamp'].values, utc=True).to_pydatetime()
    m1_h  = df_m1['high'].values.astype(np.float64)
    m1_l  = df_m1['low'].values.astype(np.float64)

    active       = {}
    traded       = set()
    trades       = []
    day_r        = {}
    open_t       = []
    last_m5_idx  = -1
    fc_days_done = set()
    ob_ptr       = 0   # pekare i obs_sorted

    for i in range(len(m1_ts)):
        ct  = m1_ts[i]
        ch  = m1_h[i]
        cl  = m1_l[i]
        day = ct.date()

        # ── Force-close 21:55 ─────────────────────────────────
        if _is_force_close(ct):
            if day not in fc_days_done:
                fc_days_done.add(day)
                _force_close_all(open_t, active, ch, cl, sp, ct, day, day_r)
                active = {}
            continue

        # ── M5-bar-stängning: sliding window av OBs ───────────
        m5_bar_ts = pd.Timestamp(ct.replace(second=0, microsecond=0,
                                  minute=(ct.minute // 5) * 5))
        idx = m5_time_to_i.get(m5_bar_ts)
        if idx is not None and idx > last_m5_idx:
            last_m5_idx = idx
            # Lägg till nya OBs vars visible_from <= idx
            while ob_ptr < len(obs_sorted) and obs_sorted[ob_ptr]['visible_from'] <= idx:
                ob = obs_sorted[ob_ptr]
                key = (ob['type'], ob['f44_time'])
                if key not in active and key not in traded:
                    active[key] = make_direct_state(ob)
                ob_ptr += 1
            # Rensa done-states och för gamla wait_bos-OBs
            active = {k: s for k, s in active.items()
                      if s['phase'] != 'done' and
                      not (s['phase'] == 'wait_bos' and
                           idx - s['ob']['visible_from'] > max_ob_age)}

        # ── Exit-check på öppna trades ────────────────────────
        if open_t:
            _check_exits_m1(open_t, ch, cl, ct, day, day_r, tp_r, sp,
                            data_dir, symbol, use_ticks)

        # ── Direct state machine ──────────────────────────────
        in_trading   = trading_time_ok(ct, cfg)
        day_loss_hit = (max_day_loss is not None and
                        day_r.get(day, 0.0) <= -abs(max_day_loss))

        for key, state in list(active.items()):
            if state['phase'] == 'done': continue
            ob = state['ob']
            if ct <= ob['c3_time']: continue
            ot = ob['type']

            # OB-invalidering
            if ot == 'bull' and cl < ob['ob_low']:
                state['phase'] = 'done'; continue
            if ot == 'bear' and ch > ob['ob_high']:
                state['phase'] = 'done'; continue

            # BOS-check – aldrig entry på samma bar som BOS
            if state['phase'] == 'wait_bos':
                if ot == 'bull' and ch >= ob['bos_level']:
                    state['phase'] = 'wait_entry'
                elif ot == 'bear' and cl <= ob['bos_level']:
                    state['phase'] = 'wait_entry'
                continue  # aldrig entry på BOS-baren

            if state['phase'] != 'wait_entry': continue
            if not in_trading or day_loss_hit: continue
            if state['order_placed']: continue

            if ot == 'bull':
                # Limit-order: bid ≤ c1_high → entry @ ask = c1_high + sp
                if cl > ob['c1_high']: continue
                ep      = ob['c1_high'] + sp
                sl      = ob['ob_low'] - sl_buf
                sl_pips = (ep - sl) / ps
                sl_adj  = apply_sl_rule(sl_pips, cfg, ps)
                if sl_adj is None: state['phase'] = 'done'; continue
                sl = ep - sl_adj * ps; R = ep - sl
                if R <= 0: state['phase'] = 'done'; continue
                tp = ep + tp_r * R; direction = 'BUY'
            else:
                # Limit-order: ask ≥ c1_low → entry @ bid = c1_low
                if ch < ob['c1_low']: continue
                ep      = ob['c1_low']
                sl      = ob['ob_high'] + sl_buf + sp
                sl_pips = (sl - ep) / ps
                sl_adj  = apply_sl_rule(sl_pips, cfg, ps)
                if sl_adj is None: state['phase'] = 'done'; continue
                sl = ep + sl_adj * ps; R = sl - ep
                if R <= 0: state['phase'] = 'done'; continue
                tp = ep - tp_r * R; direction = 'SELL'

            state['phase'] = 'done'; state['order_placed'] = True
            traded.add(key)

            # Konflikt: entry + SL/TP på samma bar?
            bar_start = ct.replace(second=0, microsecond=0)
            sl_hit = (direction == 'BUY'  and cl <= sl) or \
                     (direction == 'SELL' and ch + sp >= sl)
            tp_hit = (direction == 'BUY'  and ch >= tp) or \
                     (direction == 'SELL' and cl + sp <= tp)

            immediate = None
            if sl_hit or tp_hit:
                if use_ticks:
                    res = resolve_conflict_ticks(
                        data_dir, symbol, bar_start, sp,
                        direction, ep, sl, tp, tp_r)
                    if res is None and sl_hit and not tp_hit:
                        res = dict(result='SL', exit_price=sl, r_result=-1.0)
                    elif res is None and tp_hit and not sl_hit:
                        res = None  # limit-order + TP utan SL → öppna normalt
                    immediate = res
                else:
                    # Direct limit-order: entry + SL → SL, entry + TP → öppna normalt
                    if sl_hit:
                        immediate = dict(result='SL', exit_price=sl, r_result=-1.0)
                    # entry + TP (utan SL) → ingen immediate, trade öppnar normalt

            trade = dict(
                symbol=symbol, strategy='Direct', direction=direction,
                ob_type=ot, entry_time=ct, entry_price=ep,
                sl_price=sl, tp_price=tp, R_size=R, sl_pips=sl_adj,
                f44_time=ob['f44_time'],
                result=None, exit_time=None, exit_price=None, r_result=None,
                session=get_session(ct), weekday=ct.weekday(),
            )
            if immediate:
                trade.update(exit_time=ct, **immediate)
                day_r[day] = day_r.get(day, 0.0) + immediate['r_result']
            else:
                open_t.append(trade)
            trades.append(trade)

    for t in [t for t in trades if t['result'] is None]:
        t.update(result='OPEN', r_result=0.0)
    return trades


# ─────────────────────────────────────────────────────────────────
# HUVUD-ENTRY
# ─────────────────────────────────────────────────────────────────

def run_backtest(cfg, progress_cb=None):
    """
    Kör backtest och returnerar DataFrame med alla trades.
    Arkitektur: M5 OB-scanning + M1 state machines + ticks vid konflikt.
    progress_cb(symbol, pct) anropas för Streamlit-progress.
    """
    data_dir   = cfg.get('data_dir', '/home/ubuntu/duka_data')
    symbols    = cfg.get('symbols', ['EURUSD', 'GBPUSD', 'AUDUSD', 'USDJPY'])
    start_year = cfg.get('start_year', 2018)
    end_year   = cfg.get('end_year', 2025)
    strategies = cfg.get('strategies', ['LC1'])
    all_trades = []

    for sym in symbols:
        if progress_cb: progress_cb(sym, 0)

        df_m5 = load_data(data_dir, sym, 'M5', start_year, end_year)
        if df_m5.empty:
            print(f'[{sym}] Ingen M5-data, hoppar över.')
            if progress_cb: progress_cb(sym, 100)
            continue

        df_m1 = load_data(data_dir, sym, 'M1', start_year, end_year)
        if df_m1.empty:
            print(f'[{sym}] Ingen M1-data, hoppar över.')
            if progress_cb: progress_cb(sym, 100)
            continue

        use_ticks = ticks_available(data_dir, sym, start_year, end_year)
        if use_ticks:
            print(f'[{sym}] Tick-data tillgänglig – använder ticks för konfliktlösning.')
        else:
            print(f'[{sym}] Ingen tick-data – pessimistisk fallback vid konflikter.')

        if 'LC1' in strategies:
            trades = run_lc1_m1(sym, df_m5, df_m1, data_dir, cfg, use_ticks)
            all_trades.extend(trades)
            if progress_cb: progress_cb(sym, 50)

        if 'Direct' in strategies:
            trades = run_direct_m1(sym, df_m5, df_m1, data_dir, cfg, use_ticks)
            all_trades.extend(trades)

        # Rensa tick-cache för detta symbol för att frigöra RAM
        keys_to_del = [k for k in _tick_cache if k[1] == sym]
        for k in keys_to_del:
            del _tick_cache[k]

        if progress_cb: progress_cb(sym, 100)

    if not all_trades:
        return pd.DataFrame()

    df = pd.DataFrame(all_trades)
    df['entry_time']   = pd.to_datetime(df['entry_time'], utc=True)
    df['exit_time']    = pd.to_datetime(df['exit_time'],  utc=True, errors='coerce')
    df['year']         = df['entry_time'].dt.year
    df['month']        = df['entry_time'].dt.month
    df['weekday_name'] = df['weekday'].map(
        {0:'Mån', 1:'Tis', 2:'Ons', 3:'Tor', 4:'Fre'})
    return df
