# ob_dashboard.py
# Kör med: streamlit run ob_dashboard.py

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

st.set_page_config(
    page_title='OB Backtest Dashboard',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ─────────────────────────────────────────────────────────────────
# Import engine
# ─────────────────────────────────────────────────────────────────
try:
    from backtest_engine import run_backtest
except ImportError:
    st.error('backtest_engine.py saknas – lägg den i samma mapp som ob_dashboard.py.')
    st.stop()

# ─────────────────────────────────────────────────────────────────
# Sparade körningar (JSON-fil)
# ─────────────────────────────────────────────────────────────────
RUNS_FILE = Path('backtest_runs.json')

def load_runs():
    if RUNS_FILE.exists():
        with open(RUNS_FILE, encoding='utf-8') as f:
            return json.load(f)
    return []

def save_run(run):
    runs = load_runs()
    runs.append(run)
    with open(RUNS_FILE, 'w', encoding='utf-8') as f:
        json.dump(runs, f, ensure_ascii=False, indent=2, default=str)

# ─────────────────────────────────────────────────────────────────
# SIDEBAR – Parametrar
# ─────────────────────────────────────────────────────────────────
st.sidebar.title('⚙️ Parametrar')

with st.sidebar.expander('📁 Data & Period', expanded=True):
    data_dir   = st.text_input('Data-mapp', value=r'E:\duka_data')
    col1, col2 = st.columns(2)
    start_year = col1.number_input('Från år', value=2018, min_value=2010, max_value=2025)
    end_year   = col2.number_input('Till år',  value=2022, min_value=2010, max_value=2025)
    st.caption('IS: 2018–2022 | OOS: 2023–2025')

with st.sidebar.expander('🤖 Strategi', expanded=True):
    strategies = st.multiselect(
        'Välj strategi(er)',
        ['LC1', 'Direct'],
        default=['LC1'],
    )
    symbols = st.multiselect(
        'Symbol(er)',
        ['EURUSD', 'GBPUSD', 'AUDUSD', 'USDJPY'],
        default=['EURUSD', 'GBPUSD', 'AUDUSD', 'USDJPY'],
    )

with st.sidebar.expander('📐 OB-filter'):
    fractal_ob     = st.radio('OB-fraktal', ['f44', 'f55'], horizontal=True)
    max_ob_pips    = st.slider('Max OB-storlek (pips)', 1.0, 20.0, 15.0, 0.5)
    max_c1_distance = st.slider('Max candles f44→c1', 1, 9, 9)
    fvg_min_pips   = st.slider('Min FVG (pips)', 0.1, 2.0, 0.3, 0.1)

with st.sidebar.expander('📏 SL / TP'):
    tp_r        = st.slider('TP (R)', 0.25, 3.0, 1.5, 0.25)
    min_sl_pips = st.slider('Min SL (pips)', 0.5, 5.0, 2.0, 0.5)
    sl_rule     = st.radio('Om SL < min:', ['Hoppa över', 'Höj till min'], horizontal=True)
    sl_buf      = st.slider('SL buffer (pips)', 0.1, 2.0, 0.5, 0.1)
    spread_pips = st.slider('Spread (pips)', 0.1, 3.0, 1.0, 0.1)
    entry_buf   = st.slider('Entry buffer (pips)', 0.0, 1.0, 0.2, 0.1)

with st.sidebar.expander('📅 Tidsfilter'):
    weekday_labels = ['Mån', 'Tis', 'Ons', 'Tor', 'Fre']
    weekday_sel    = st.multiselect('Tillåtna veckodagar', weekday_labels, default=weekday_labels)
    allowed_weekdays = [weekday_labels.index(d) for d in weekday_sel]

    session_options = ['London', 'London-NY', 'New York', 'Asian']
    allowed_sessions = st.multiselect('Tillåtna sessioner', session_options, default=session_options)

with st.sidebar.expander('💰 Riskhantering'):
    use_day_loss  = st.checkbox('Max daglig förlust')
    max_day_loss  = st.slider('Max förlust/dag (R)', 0.5, 5.0, 2.0, 0.5) if use_day_loss else None

with st.sidebar.expander('📊 Indikatorer'):
    use_bb = st.checkbox('Bollinger Bands')
    if use_bb:
        bb_period = st.slider('BB period', 5, 50, 20)
        bb_std    = st.slider('BB stddev', 1.0, 3.0, 2.0, 0.1)
    else:
        bb_period = 20; bb_std = 2.0

    use_rsi = st.checkbox('RSI')
    if use_rsi:
        rsi_period = st.slider('RSI period', 5, 30, 14)
        rsi_low    = st.slider('RSI översåld', 10, 50, 30)
        rsi_high   = st.slider('RSI övköpt',  50, 90, 70)
    else:
        rsi_period = 14; rsi_low = 30; rsi_high = 70

    use_adx = st.checkbox('ADX')
    if use_adx:
        adx_period = st.slider('ADX period', 5, 30, 14)
        adx_min    = st.slider('Min ADX-styrka', 10, 50, 20)
    else:
        adx_period = 14; adx_min = 20

# Bygg cfg
cfg = dict(
    data_dir=data_dir,
    symbols=symbols,
    start_year=int(start_year),
    end_year=int(end_year),
    strategies=strategies,
    fractal_ob=fractal_ob,
    max_ob_pips=max_ob_pips,
    max_c1_distance=max_c1_distance,
    fvg_min_pips=fvg_min_pips,
    tp_r=tp_r,
    min_sl_pips=min_sl_pips,
    sl_rule='raise' if sl_rule == 'Höj till min' else 'skip',
    sl_buf=sl_buf,
    sl_buf_direct=0.3,
    spread_pips=spread_pips,
    entry_buf=entry_buf,
    allowed_weekdays=allowed_weekdays,
    allowed_sessions=allowed_sessions,
    max_day_loss_r=max_day_loss,
    use_bb=use_bb, bb_period=bb_period, bb_std=bb_std,
    use_rsi=use_rsi, rsi_period=rsi_period, rsi_low=rsi_low, rsi_high=rsi_high,
    use_adx=use_adx, adx_period=adx_period, adx_min=adx_min,
)

# ─────────────────────────────────────────────────────────────────
# HUVUD
# ─────────────────────────────────────────────────────────────────
st.title('📈 OB Backtest Dashboard')

run_col, note_col = st.columns([2, 3])
with run_col:
    run_label = st.text_input('Körningens namn (för sparning)', placeholder='t.ex. LC1 TP1.5 EURUSD 2018-2022')
with note_col:
    run_note = st.text_area('Anteckningar', placeholder='Observationer, vad testades, resultat...', height=68)

if st.button('▶️ Kör backtest', type='primary', use_container_width=True):
    if not strategies:
        st.error('Välj minst en strategi.')
        st.stop()
    if not symbols:
        st.error('Välj minst ett par.')
        st.stop()

    progress_bar = st.progress(0, text='Förbereder...')
    sym_count    = len(symbols)
    done_syms    = []

    def progress_cb(sym, pct):
        if pct == 0 and sym not in done_syms:
            progress_bar.progress(
                len(done_syms) / sym_count,
                text=f'Kör {sym}...',
            )
        elif pct == 100:
            done_syms.append(sym)
            progress_bar.progress(
                len(done_syms) / sym_count,
                text=f'{sym} klar ✓',
            )

    with st.spinner('Kör backtest...'):
        df = run_backtest(cfg, progress_cb=progress_cb)

    progress_bar.empty()

    if df.empty:
        st.warning('Inga trades hittades. Kontrollera data-mappen och parametrarna.')
        st.stop()

    st.session_state['df']       = df
    st.session_state['cfg']      = cfg.copy()
    st.session_state['label']    = run_label
    st.session_state['note']     = run_note
    st.session_state['run_time'] = datetime.now().strftime('%Y-%m-%d %H:%M')

# ─────────────────────────────────────────────────────────────────
# RESULTAT
# ─────────────────────────────────────────────────────────────────
if 'df' not in st.session_state:
    st.info('Ställ in parametrar och klicka **Kör backtest**.')
    st.stop()

df       = st.session_state['df']
cfg_used = st.session_state['cfg']
df_c     = df[df['result'].isin(['TP','SL'])].copy().sort_values('entry_time').reset_index(drop=True)
df_c['cumR'] = df_c['r_result'].cumsum()

total   = len(df_c)
wins    = (df_c['result'] == 'TP').sum()
wr      = wins / total * 100 if total else 0
total_r = df_c['r_result'].sum()
max_dd  = (df_c['cumR'] - df_c['cumR'].cummax()).min() if total else 0
exp_r   = total_r / total if total else 0

# ── KPI-rad ──────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric('Trades',    f'{total}')
k2.metric('Win Rate',  f'{wr:.1f}%')
k3.metric('Total R',   f'{total_r:+.2f}R')
k4.metric('Max DD',    f'{max_dd:.2f}R')
k5.metric('Exp/trade', f'{exp_r:+.3f}R')

st.divider()

# ── Grafer ───────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    '📈 Equity', '📊 Per år/symbol', '🗓️ Veckodagar & Session',
    '📋 Trades', '💾 Sparade körningar',
])

with tab1:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    ax1 = axes[0]
    for strat in df_c['strategy'].unique():
        d = df_c[df_c['strategy'] == strat].copy()
        d['cumR_s'] = d['r_result'].cumsum()
        ax1.plot(d['entry_time'], d['cumR_s'], label=strat, linewidth=1.5)
    ax1.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    ax1.fill_between(df_c['entry_time'], df_c['cumR'], 0,
                     where=df_c['cumR'] >= 0, alpha=0.15, color='green')
    ax1.fill_between(df_c['entry_time'], df_c['cumR'], 0,
                     where=df_c['cumR'] <  0, alpha=0.15, color='red')
    ax1.set_title('Equity-kurva (R)')
    ax1.set_ylabel('Kumulativt R')
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    colors = ['steelblue','darkorange','green','red']
    for sym, col in zip(df_c['symbol'].unique(), colors):
        d = df_c[df_c['symbol'] == sym].copy()
        d['cumR_sym'] = d['r_result'].cumsum()
        ax2.plot(d['entry_time'], d['cumR_sym'], label=sym, color=col, linewidth=1.2)
    ax2.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    ax2.set_title('Equity per symbol')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with tab2:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader('Per år')
        yearly = df_c.groupby('year').agg(
            trades=('r_result','count'),
            wins=('result', lambda x: (x=='TP').sum()),
            total_r=('r_result','sum'),
        ).reset_index()
        yearly['WR%']    = (yearly['wins'] / yearly['trades'] * 100).round(1)
        yearly['total_r'] = yearly['total_r'].round(2)
        st.dataframe(yearly[['year','trades','WR%','total_r']], use_container_width=True, hide_index=True)

        fig2, ax = plt.subplots(figsize=(7, 3))
        colors_yr = ['green' if v >= 0 else 'red' for v in yearly['total_r']]
        ax.bar(yearly['year'], yearly['total_r'], color=colors_yr, alpha=0.8)
        ax.axhline(0, color='gray')
        ax.set_title('R per år')
        ax.grid(True, alpha=0.3, axis='y')
        st.pyplot(fig2); plt.close()

    with c2:
        st.subheader('Per symbol')
        sym_g = df_c.groupby(['symbol','strategy']).agg(
            trades=('r_result','count'),
            wins=('result', lambda x: (x=='TP').sum()),
            total_r=('r_result','sum'),
        ).reset_index()
        sym_g['WR%']     = (sym_g['wins'] / sym_g['trades'] * 100).round(1)
        sym_g['total_r'] = sym_g['total_r'].round(2)
        st.dataframe(sym_g[['symbol','strategy','trades','WR%','total_r']], use_container_width=True, hide_index=True)

with tab3:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader('Per veckodag')
        wd_g = df_c.groupby('weekday_name').agg(
            trades=('r_result','count'),
            wins=('result', lambda x: (x=='TP').sum()),
            total_r=('r_result','sum'),
        ).reindex(['Mån','Tis','Ons','Tor','Fre']).reset_index()
        wd_g.columns = ['Dag','Trades','Wins','R']
        wd_g['WR%'] = (wd_g['Wins'] / wd_g['Trades'] * 100).round(1)
        wd_g['R']   = wd_g['R'].round(2)
        st.dataframe(wd_g[['Dag','Trades','WR%','R']], use_container_width=True, hide_index=True)

    with c2:
        st.subheader('Per session')
        ses_g = df_c.groupby('session').agg(
            trades=('r_result','count'),
            wins=('result', lambda x: (x=='TP').sum()),
            total_r=('r_result','sum'),
        ).reset_index()
        ses_g['WR%']    = (ses_g['wins'] / ses_g['trades'] * 100).round(1)
        ses_g['total_r'] = ses_g['total_r'].round(2)
        st.dataframe(ses_g[['session','trades','WR%','total_r']], use_container_width=True, hide_index=True)

    # SL-distribution
    st.subheader('SL-distribution (pips)')
    fig3, ax = plt.subplots(figsize=(10, 3))
    ax.hist(df_c['sl_pips'], bins=40, color='steelblue', alpha=0.8, edgecolor='white')
    ax.axvline(cfg_used.get('min_sl_pips', 2.0), color='red', linestyle='--', label=f'Min SL = {cfg_used.get("min_sl_pips",2.0)} pips')
    ax.set_xlabel('SL (pips)'); ax.set_ylabel('Antal trades')
    ax.legend(); ax.grid(True, alpha=0.3)
    st.pyplot(fig3); plt.close()

with tab4:
    st.subheader(f'Alla {total} avslutade trades')
    show_cols = ['entry_time','symbol','strategy','direction','sl_pips',
                 'R_size','session','weekday_name','result','r_result']
    disp = df_c[show_cols].copy()
    disp['entry_time'] = disp['entry_time'].dt.strftime('%Y-%m-%d %H:%M')
    disp['r_result']   = disp['r_result'].round(3)
    disp['sl_pips']    = disp['sl_pips'].round(1)

    def color_result(val):
        if val == 'TP':  return 'background-color: #c6efce'
        if val == 'SL':  return 'background-color: #ffc7ce'
        return ''

    st.dataframe(
        disp.style.applymap(color_result, subset=['result']),
        use_container_width=True,
        hide_index=True,
        height=500,
    )

    csv_data = df_c.to_csv(index=False).encode('utf-8')
    st.download_button('⬇️ Ladda ner trades (CSV)', csv_data, 'backtest_trades.csv', 'text/csv')

with tab5:
    # Spara körning
    if st.session_state.get('label') or st.session_state.get('note'):
        if st.button('💾 Spara denna körning'):
            run_record = {
                'tid':      st.session_state['run_time'],
                'namn':     st.session_state.get('label', ''),
                'not':      st.session_state.get('note', ''),
                'trades':   int(total),
                'wr':       round(float(wr), 1),
                'total_r':  round(float(total_r), 2),
                'max_dd':   round(float(max_dd), 2),
                'exp_r':    round(float(exp_r), 4),
                'cfg':      {k: v for k, v in cfg_used.items() if k != 'data_dir'},
            }
            save_run(run_record)
            st.success('Körning sparad!')

    st.subheader('Historik')
    runs = load_runs()
    if not runs:
        st.info('Inga sparade körningar ännu.')
    else:
        for r in reversed(runs):
            with st.expander(f"🕐 {r['tid']} — {r['namn'] or '(namnlös)'} | {r['total_r']:+.2f}R | WR {r['wr']}%"):
                kk1, kk2, kk3, kk4 = st.columns(4)
                kk1.metric('Trades',    r['trades'])
                kk2.metric('WR',        f"{r['wr']}%")
                kk3.metric('Total R',   f"{r['total_r']:+.2f}R")
                kk4.metric('Max DD',    f"{r['max_dd']:.2f}R")
                if r.get('not'):
                    st.markdown(f"**Anteckningar:** {r['not']}")
                with st.expander('Visa parametrar'):
                    st.json(r['cfg'])
