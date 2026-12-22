import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import time
import io
import re
import json
import math
from datetime import datetime, date
from scipy import optimize

st.set_page_config(page_title="Portfolio & Goal Tracker (Guest Mode)", layout="wide")

st.title("🔴 Comprehensive Wealth Dashboard")
st.caption(
    "🔒 **Private Session-Only Mode:** Your uploaded CAS PDFs, units, transactions, stocks, schemes, and goals "
    "stay strictly in temporary browser-session memory and are **never saved to any database or disk**. "
    "Closing this tab clears everything."
)

SCHEME_COLS = ["Scheme Code", "Scheme Name", "Category", "Monthly SIP", "Annual Step-Up (%)"]
STOCK_COLS = ["Ticker", "ISIN", "Company Name", "Shares", "Avg Buy Price", "CAS Price"]
MF_EMPTY_COLS = [
    "Scheme Code", "Scheme Name", "Category", "Monthly SIP", "Annual Step-Up (%)",
    "Live NAV", "Status", "Units Held", "Current Value",
    "Invested", "XIRR (%)", "Profit/Loss", "Returns (%)",
    "LTCG Eligible Value", "Unrealized LTCG"
]

# --- 1. EPHEMERAL SESSION STATE (100% IN-MEMORY, ISOLATED PER USER SESSION) ---
if "mf_units" not in st.session_state:
    st.session_state["mf_units"] = {}
if "mf_transactions" not in st.session_state:
    st.session_state["mf_transactions"] = {}
if "stocks_df" not in st.session_state:
    st.session_state["stocks_df"] = pd.DataFrame(columns=STOCK_COLS)
if "guest_schemes_df" not in st.session_state:
    st.session_state["guest_schemes_df"] = pd.DataFrame(columns=SCHEME_COLS)
if "guest_goals" not in st.session_state:
    st.session_state["guest_goals"] = {}


# --- 2. SESSION-ONLY CONFIG HELPERS (NO DATABASE / NO DISK) ---
def normalize_goals(raw_data) -> dict:
    if not isinstance(raw_data, dict):
        return {}
    data = json.loads(json.dumps(raw_data))
    cleaned = {}
    for k, v in data.items():
        name = str(k).strip()
        if not name or not isinstance(v, dict):
            continue
        item = dict(v)
        if "mapped_schemes" in item and isinstance(item["mapped_schemes"], list):
            item["allocations"] = {
                str(code): {"corpus_pct": 100.0, "sip_pct": 100.0} for code in item["mapped_schemes"]
            }
            del item["mapped_schemes"]
        if "allocations" in item and isinstance(item["allocations"], dict):
            norm_alloc = {}
            for code, alloc in item["allocations"].items():
                if isinstance(alloc, (float, int)):
                    norm_alloc[str(code)] = {"corpus_pct": float(alloc), "sip_pct": float(alloc)}
                elif isinstance(alloc, dict):
                    norm_alloc[str(code)] = {
                        "corpus_pct": float(alloc.get("corpus_pct", 0.0) or 0.0),
                        "sip_pct": float(alloc.get("sip_pct", 0.0) or 0.0)
                    }
            item["allocations"] = norm_alloc
        else:
            item["allocations"] = {}

        if "stock_allocations" in item and isinstance(item["stock_allocations"], dict):
            item["stock_allocations"] = {
                str(sk): float(spct) for sk, spct in item["stock_allocations"].items()
            }
        else:
            item["stock_allocations"] = {}

        try:
            target = float(item.get("target", 0.0))
        except (TypeError, ValueError):
            continue
        try:
            horizon = int(item.get("horizon", 1))
        except (TypeError, ValueError):
            continue
        if target <= 0 or horizon < 1:
            continue

        item["target"] = target
        item["horizon"] = max(1, min(50, horizon))
        item["external_corpus"] = max(0.0, float(item.get("external_corpus", 0.0) or 0.0))
        item["inflation"] = max(0.0, min(25.0, float(item.get("inflation", 0.0) or 0.0)))
        cleaned[name] = item
    return cleaned


def normalize_schemes_df(raw_schemes) -> pd.DataFrame:
    if isinstance(raw_schemes, pd.DataFrame):
        df_sc = raw_schemes.copy()
    elif isinstance(raw_schemes, list) and len(raw_schemes) > 0:
        df_sc = pd.DataFrame(raw_schemes)
    else:
        return pd.DataFrame(columns=SCHEME_COLS)

    if df_sc.empty:
        return pd.DataFrame(columns=SCHEME_COLS)

    for col, dflt in [
        ("Scheme Code", ""),
        ("Scheme Name", ""),
        ("Category", "Other"),
        ("Monthly SIP", 0.0),
        ("Annual Step-Up (%)", 0.0)
    ]:
        if col not in df_sc.columns:
            df_sc[col] = dflt

    df_sc["Scheme Code"] = df_sc["Scheme Code"].astype(str).str.strip()
    df_sc = df_sc[(df_sc["Scheme Code"] != "") & (df_sc["Scheme Code"].str.lower() != "none")]
    df_sc = df_sc.drop_duplicates(subset=["Scheme Code"], keep="first")
    df_sc["Scheme Name"] = df_sc["Scheme Name"].fillna("").astype(str).str.strip()
    df_sc["Category"] = df_sc["Category"].fillna("Other").astype(str).str.strip()
    df_sc["Monthly SIP"] = pd.to_numeric(df_sc["Monthly SIP"], errors="coerce").fillna(0.0).clip(lower=0.0)
    df_sc["Annual Step-Up (%)"] = pd.to_numeric(df_sc["Annual Step-Up (%)"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=100.0)
    df_sc.loc[df_sc["Monthly SIP"] <= 0, "Annual Step-Up (%)"] = 0.0
    return df_sc[SCHEME_COLS].reset_index(drop=True)


def save_goals(goals_dict: dict):
    st.session_state["guest_goals"] = normalize_goals(goals_dict)


def save_schemes_df(df_sc: pd.DataFrame):
    st.session_state["guest_schemes_df"] = normalize_schemes_df(df_sc)


def clean_for_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_for_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        return obj
    if pd.isna(obj):
        return None
    if hasattr(obj, "item"):
        return clean_for_json(obj.item())
    return obj


# --- 3. PUBLIC MARKET METADATA & STOCK HELPERS (SAFE SHARED CACHES) ---
def infer_mf_category(scheme_name: str, api_category: str = "") -> str:
    text = f"{scheme_name} {api_category}".lower()
    if "arbitrage" in text:
        return "Arbitrage"
    if "index" in text or "nifty" in text or "sensex" in text or "etf" in text:
        return "Index"
    if "small cap" in text or "smallcap" in text:
        return "Small"
    if "mid cap" in text or "midcap" in text:
        return "Mid"
    if "flexi" in text:
        return "Flexi"
    if "multi" in text:
        return "Multi"
    if "large" in text or "bluechip" in text or "top 100" in text:
        return "Large"
    if "debt" in text or "liquid" in text or "gilt" in text or "overnight" in text:
        return "Debt"
    return "Other"


@st.cache_data(ttl=86400)
def fetch_mf_meta_by_code(code: str) -> dict:
    try:
        res = requests.get(f"https://api.mfapi.in/mf/{code}", timeout=5)
        if res.status_code == 200:
            meta = res.json().get("meta", {})
            raw_name = str(meta.get("scheme_name", "")).strip()
            raw_cat = str(meta.get("scheme_category", "")).strip()
            if raw_name:
                return {
                    "scheme_name": raw_name,
                    "category": infer_mf_category(raw_name, raw_cat)
                }
    except Exception:
        pass
    return {"scheme_name": f"AMFI Scheme {code}", "category": "Other"}


def get_stock_key(row) -> str:
    t = str(row.get("Ticker", "")).strip()
    isin = str(row.get("ISIN", "")).strip()
    comp = str(row.get("Company Name", "")).strip()
    if t and t.lower() != "nan":
        return t
    if isin and isin.lower() != "nan":
        return isin
    return comp


@st.cache_data(ttl=86400)
def resolve_nse_ticker(query_text):
    if not query_text:
        return ""
    try:
        url = "https://query2.finance.yahoo.com/v1/finance/search"
        headers = {"User-Agent": "Mozilla/5.0"}
        res = requests.get(
            url,
            params={"q": str(query_text).strip(), "quotesCount": 6, "newsCount": 0},
            headers=headers,
            timeout=5
        )
        if res.status_code == 200:
            quotes = res.json().get("quotes", [])
            for q in quotes:
                sym = q.get("symbol", "")
                if sym.endswith(".NS"):
                    return sym
            for q in quotes:
                sym = q.get("symbol", "")
                if sym.endswith(".BO"):
                    return sym
    except Exception:
        pass
    return ""


def parse_cdsl_ecas_equities(pdf_bytes, password):
    extracted = {}

    try:
        import casparser
        cas_obj = casparser.read_cas_pdf(io.BytesIO(pdf_bytes), password)
        accounts = getattr(cas_obj, "accounts", None)
        if accounts is None and isinstance(cas_obj, dict):
            accounts = cas_obj.get("accounts", [])
        if accounts:
            for acc in accounts:
                equities = getattr(acc, "equities", None)
                if equities is None and isinstance(acc, dict):
                    equities = acc.get("equities", [])
                for eq in (equities or []):
                    isin = str(getattr(eq, "isin", "") if not isinstance(eq, dict) else eq.get("isin", "")).strip()
                    if not isin.startswith("INE"):
                        continue
                    name = str(getattr(eq, "name", "") if not isinstance(eq, dict) else eq.get("name", "")).strip()
                    shares = float(getattr(eq, "units", 0.0) if not isinstance(eq, dict) else eq.get("units", 0.0) or 0.0)
                    price = float(getattr(eq, "nav", 0.0) if not isinstance(eq, dict) else eq.get("nav", 0.0) or 0.0)
                    val = float(getattr(eq, "value", 0.0) if not isinstance(eq, dict) else eq.get("value", 0.0) or 0.0)
                    if price == 0 and shares > 0 and val > 0:
                        price = val / shares
                    if shares > 0:
                        if isin in extracted:
                            extracted[isin]["Shares"] += shares
                        else:
                            extracted[isin] = {"ISIN": isin, "Company Name": name, "Shares": shares, "CAS Price": price}
    except Exception:
        pass

    if extracted:
        return list(extracted.values()), "casparser"

    import pdfplumber
    isin_pattern = re.compile(r"\b(INE[A-Z0-9]{9})\b")
    num_pattern = re.compile(r"^\d{1,3}(?:,\d{2,3})*(?:\.\d+)?$|^\d+(?:\.\d+)?$")

    with pdfplumber.open(io.BytesIO(pdf_bytes), password=password) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            lines = text.splitlines()
            for idx, line in enumerate(lines):
                match = isin_pattern.search(line)
                if not match:
                    continue
                isin = match.group(1)
                after_isin = line[match.end():].strip()

                combined = after_isin
                if idx + 1 < len(lines) and not isin_pattern.search(lines[idx + 1]):
                    next_tokens = lines[idx + 1].strip().split()
                    if next_tokens and all(num_pattern.match(t) for t in next_tokens[:2]):
                        combined = f"{after_isin} {lines[idx + 1].strip()}"

                tokens = combined.split()
                nums, name_tokens, hit_num = [], [], False
                for tok in tokens:
                    clean_tok = tok.replace(",", "")
                    if num_pattern.match(tok):
                        hit_num = True
                        try:
                            nums.append(float(clean_tok))
                        except ValueError:
                            pass
                    elif not hit_num:
                        name_tokens.append(tok)

                if len(nums) >= 2:
                    val, price, shares = nums[-1], nums[-2], nums[0]
                    if price > 0 and val > 0 and abs(shares * price - val) / max(val, 1.0) > 0.05:
                        best_qty = None
                        for cand in nums[:-2]:
                            if cand > 0 and abs(cand * price - val) / max(val, 1.0) <= 0.05:
                                best_qty = cand
                                break
                        shares = best_qty if best_qty is not None else round(val / price, 4)

                    comp_name = " ".join(name_tokens).strip() or isin
                    if shares > 0:
                        if isin in extracted:
                            extracted[isin]["Shares"] += shares
                        else:
                            extracted[isin] = {"ISIN": isin, "Company Name": comp_name, "Shares": shares, "CAS Price": price}

    return list(extracted.values()), "pdfplumber"


def parse_broker_holdings_csv(csv_file):
    raw = pd.read_csv(csv_file)
    cols_lower = {c.lower().strip(): c for c in raw.columns}

    sym_col = next((cols_lower[k] for k in ["instrument", "symbol", "ticker", "trading symbol", "stock name"] if k in cols_lower), None)
    qty_col = next((cols_lower[k] for k in ["qty.", "qty", "quantity", "shares", "net qty"] if k in cols_lower), None)
    avg_col = next((cols_lower[k] for k in ["avg. cost", "avg cost", "average price", "avg buy price", "buy avg"] if k in cols_lower), None)
    ltp_col = next((cols_lower[k] for k in ["ltp", "last price", "close price", "current price"] if k in cols_lower), None)

    if not sym_col or not qty_col:
        return None, "Could not detect Symbol/Instrument and Quantity columns in this CSV."

    rows = []
    for _, r in raw.iterrows():
        sym = str(r[sym_col]).strip()
        if not sym or sym.lower() == "nan":
            continue
        ticker = sym if (sym.endswith(".NS") or sym.endswith(".BO")) else f"{sym}.NS"
        qty = float(pd.to_numeric(r[qty_col], errors="coerce") or 0.0)
        avg = float(pd.to_numeric(r[avg_col], errors="coerce") or 0.0) if avg_col else 0.0
        ltp = float(pd.to_numeric(r[ltp_col], errors="coerce") or 0.0) if ltp_col else avg
        if qty > 0:
            rows.append({
                "Ticker": ticker,
                "ISIN": "",
                "Company Name": sym,
                "Shares": qty,
                "Avg Buy Price": avg,
                "CAS Price": ltp
            })
    return rows, None


@st.cache_data(ttl=900)
def fetch_stock_prices(tickers_tuple):
    prices = {}
    if not tickers_tuple:
        return prices
    try:
        import yfinance as yf
        for t in tickers_tuple:
            if not t or not isinstance(t, str) or (not t.endswith(".NS") and not t.endswith(".BO")):
                continue
            try:
                prices[t] = yf.Ticker(t).fast_info["lastPrice"]
            except Exception:
                prices[t] = None
    except ImportError:
        pass
    return prices


def get_enriched_stocks_df():
    df_s = st.session_state["stocks_df"].copy()
    if df_s.empty:
        return df_s

    tickers = df_s["Ticker"].dropna().astype(str).unique().tolist()
    prices = fetch_stock_prices(tuple(sorted(tickers)))

    df_s["Live Price"] = df_s["Ticker"].map(prices)
    cas_fallback = df_s["CAS Price"].replace(0, pd.NA)
    safe_prices = df_s["Live Price"].fillna(cas_fallback).fillna(df_s["Avg Buy Price"])

    df_s["Invested"] = df_s["Shares"] * df_s["Avg Buy Price"]
    df_s["Current Value"] = df_s["Shares"] * safe_prices
    df_s["Profit/Loss"] = df_s["Current Value"] - df_s["Invested"]
    df_s["Returns (%)"] = df_s.apply(
        lambda r: (r["Profit/Loss"] / r["Invested"] * 100.0) if r["Invested"] > 0 else 0.0, axis=1
    )
    return df_s


# --- 4. MATHEMATICAL STEP-UP & WATERFALL SIMULATORS ---
def fv_simulate(assets, target_months, rate):
    total_fv = 0
    r_m = rate / 1200.0
    for a in assets:
        step_up = a["step_up"] / 100.0
        c = a["corpus"]
        for m in range(1, int(target_months) + 1):
            y_idx = (m - 1) // 12
            cur_sip = a["sip"] * ((1 + step_up) ** y_idx)
            c = c * (1 + r_m) + cur_sip * (1 + r_m)
        total_fv += c
    return total_fv


def solve_months(assets, base_target, rate, inflation_pct=0.0):
    if sum(a["corpus"] for a in assets) >= base_target:
        return 0
    state = [{"c": a["corpus"], "sip": a["sip"], "step": a["step_up"] / 100.0} for a in assets]
    r_m = rate / 1200.0
    inf_rate = inflation_pct / 100.0
    for m in range(1, 1201):
        total_fv = 0
        for s in state:
            y_idx = (m - 1) // 12
            cur_sip = s["sip"] * ((1 + s["step"]) ** y_idx)
            s["c"] = s["c"] * (1 + r_m) + cur_sip * (1 + r_m)
            total_fv += s["c"]
        req_target_at_m = base_target * ((1.0 + inf_rate) ** (m / 12.0))
        if total_fv >= req_target_at_m:
            return m
    return None


def solve_rate(assets, target, target_months):
    def obj(r_pct):
        return fv_simulate(assets, target_months, r_pct) - target
    try:
        res = optimize.root_scalar(obj, bracket=[-99.0, 100.0], method="brentq")
        return res.root
    except Exception:
        return None


def calculate_stepup_projection(assets, years, principal_invested, rate):
    proj = []
    state = [{"c": a["corpus"], "sip": a["sip"], "step": a["step_up"] / 100.0} for a in assets]
    r_m = rate / 1200.0
    current_inv = principal_invested
    proj.append({"Year": "Year 0", "Invested Amount": current_inv, "Projected Value": sum(s["c"] for s in state)})

    for y in range(1, int(years) + 1):
        for m in range(1, 13):
            for s in state:
                cur_sip = s["sip"] * ((1 + s["step"]) ** (y - 1))
                s["c"] = s["c"] * (1 + r_m) + cur_sip * (1 + r_m)
                current_inv += cur_sip
        proj.append({"Year": f"Year {y}", "Invested Amount": current_inv, "Projected Value": sum(s["c"] for s in state)})
    return pd.DataFrame(proj)


def calculate_cascade_projection(goal_assets, target, horizon, initial_corpus, initial_principal, rate, cascaded_in_stream):
    proj = []
    c = initial_corpus
    principal = initial_principal
    m_hit = None
    cascaded_out_stream = [0.0] * 601
    r_m = rate / 1200.0

    proj.append({"Year": "Year 0", "Invested Amount": principal, "Projected Value": c})
    if c >= target:
        m_hit = 0

    for y in range(1, int(horizon) + 1):
        for m_in_yr in range(1, 13):
            m_total = (y - 1) * 12 + m_in_yr
            base_sip = sum([a["sip"] * ((1 + a["step_up"] / 100.0) ** (y - 1)) for a in goal_assets])
            bonus_sip = cascaded_in_stream[m_total] if m_total < 601 else 0.0

            if m_hit is None and c >= target:
                m_hit = m_total - 1
            if m_hit is None:
                total_in = base_sip + bonus_sip
                c = c * (1 + r_m) + total_in * (1 + r_m)
                principal += total_in
            else:
                c = c * (1 + r_m)
                cascaded_out_stream[m_total] += base_sip + bonus_sip

        proj.append({"Year": f"Year {y}", "Invested Amount": principal, "Projected Value": c})

    for m_total in range(int(horizon) * 12 + 1, 601):
        y = (m_total - 1) // 12
        base_sip = sum([a["sip"] * ((1 + a["step_up"] / 100.0) ** y) for a in goal_assets])
        bonus_sip = cascaded_in_stream[m_total] if m_total < 601 else 0.0
        cascaded_out_stream[m_total] += base_sip + bonus_sip

    return pd.DataFrame(proj), cascaded_out_stream, m_hit, c, principal


# --- 5. DATE PARSER, XIRR, FIFO TAX ENGINE & LIVE MF NAVs ---
def parse_tx_date(date_str):
    if not date_str:
        return None
    clean_date = str(date_str).split(" ")[0].strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(clean_date, fmt).date()
        except ValueError:
            continue
    return None


def xirr(cash_flows):
    if not cash_flows or len(cash_flows) < 2:
        return None
    amounts = [cf[1] for cf in cash_flows]
    if not (any(a < 0 for a in amounts) and any(a > 0 for a in amounts)):
        return None
    d0 = cash_flows[0][0]

    def npv(rate):
        if rate <= -0.999999:
            return float("inf")
        total = 0.0
        for d, a in cash_flows:
            dt = (d - d0).days / 365.0
            total += a / ((1.0 + rate) ** dt)
        return total

    try:
        res = optimize.root_scalar(npv, bracket=[-0.9, 10.0], method="brentq")
        if res.converged:
            return res.root * 100.0
    except Exception:
        pass
    try:
        res = optimize.newton(npv, 0.12, maxiter=100)
        return res * 100.0
    except Exception:
        return None


def compute_fifo_tax_lots(df_mf: pd.DataFrame, tx_store: dict, today_dt: date):
    scheme_summaries = {}
    all_lot_rows = []
    if df_mf.empty:
        return scheme_summaries, pd.DataFrame()

    for _, row in df_mf.iterrows():
        code = str(row["Scheme Code"])
        name = row["Scheme Name"]
        live_nav = float(row["Live NAV"]) if pd.notna(row["Live NAV"]) else 0.0
        units_held = float(row["Units Held"])
        tx_list = tx_store.get(code, [])

        parsed_events = []
        for idx, tx in enumerate(tx_list):
            d = parse_tx_date(tx.get("date"))
            if not d:
                continue
            raw_amt = tx.get("amount", 0.0)
            amt = float(raw_amt) if raw_amt is not None else 0.0
            raw_units = tx.get("units", 0.0)
            units = float(raw_units) if raw_units is not None else 0.0
            if abs(units) < 1e-8:
                continue
            parsed_events.append((d, idx, units, amt))

        parsed_events.sort(key=lambda x: (x[0], x[1]))

        buy_queue = []
        for d, _, units, amt in parsed_events:
            if units > 0:
                cpu = abs(amt) / units if abs(amt) > 0 else 0.0
                buy_queue.append({"date": d, "units": units, "cpu": cpu})
            else:
                rem_sell = abs(units)
                for lot in buy_queue:
                    if rem_sell <= 1e-8:
                        break
                    if lot["units"] <= 1e-8:
                        continue
                    consumed = min(lot["units"], rem_sell)
                    lot["units"] -= consumed
                    rem_sell -= consumed

        active_lots = [lot for lot in buy_queue if lot["units"] > 1e-6]
        total_lot_units = sum(lot["units"] for lot in active_lots)

        scale = 1.0
        if total_lot_units > 0 and units_held > 0 and abs(total_lot_units - units_held) / units_held < 0.05:
            scale = units_held / total_lot_units

        ltcg_units, ltcg_val, ltcg_cost, ltcg_gain = 0.0, 0.0, 0.0, 0.0
        stcg_units, stcg_val, stcg_cost, stcg_gain = 0.0, 0.0, 0.0, 0.0
        ltcg_lots_ordered = []

        for lot in active_lots:
            u = lot["units"] * scale
            cost = u * lot["cpu"]
            val = u * live_nav if live_nav > 0 else cost
            gain = val - cost
            days_held = (today_dt - lot["date"]).days
            is_ltcg = days_held > 365

            if is_ltcg:
                ltcg_units += u
                ltcg_val += val
                ltcg_cost += cost
                ltcg_gain += gain
                ltcg_lots_ordered.append({
                    "date": lot["date"],
                    "units": u,
                    "cpu": lot["cpu"],
                    "cost": cost,
                    "val": val,
                    "gain": gain
                })
            else:
                stcg_units += u
                stcg_val += val
                stcg_cost += cost
                stcg_gain += gain

            all_lot_rows.append({
                "Scheme Name": name,
                "Scheme Code": code,
                "Purchase Date": lot["date"].isoformat(),
                "Days Held": days_held,
                "Tax Bucket": "LTCG (>12m)" if is_ltcg else "STCG (≤12m)",
                "Unsold Units": u,
                "Buy NAV (₹)": lot["cpu"],
                "Live NAV (₹)": live_nav,
                "Cost Basis (₹)": cost,
                "Market Value (₹)": val,
                "Unrealized Gain/Loss (₹)": gain
            })

        scheme_summaries[code] = {
            "ltcg_units": ltcg_units,
            "ltcg_val": ltcg_val,
            "ltcg_cost": ltcg_cost,
            "ltcg_gain": ltcg_gain,
            "stcg_units": stcg_units,
            "stcg_val": stcg_val,
            "stcg_cost": stcg_cost,
            "stcg_gain": stcg_gain,
            "ltcg_lots": ltcg_lots_ordered,
        }

    lots_df = pd.DataFrame(all_lot_rows)
    return scheme_summaries, lots_df


@st.cache_data(ttl=3600)
def fetch_live_nav_by_code(scheme_codes_tuple):
    nav_dict = {}
    for code in scheme_codes_tuple:
        try:
            res = requests.get(f"https://api.mfapi.in/mf/{code}", timeout=5)
            if res.status_code == 200:
                data = res.json()
                if "data" in data and len(data["data"]) > 0:
                    nav_dict[code] = float(data["data"][0]["nav"])
            time.sleep(0.05)
        except Exception:
            continue
    return nav_dict


def build_mf_dataframe(schemes_df: pd.DataFrame):
    tx_store = st.session_state["mf_transactions"]
    if schemes_df.empty:
        return pd.DataFrame(columns=MF_EMPTY_COLS), tx_store

    unit_mapping = st.session_state["mf_units"]
    codes = tuple(sorted(schemes_df["Scheme Code"].astype(str).tolist()))
    live_navs = fetch_live_nav_by_code(codes)

    df = schemes_df.copy()
    df["Live NAV"] = df["Scheme Code"].map(live_navs)
    df["Status"] = df["Live NAV"].apply(lambda x: "Live 🟢" if pd.notna(x) else "Offline 🔴")
    df["Units Held"] = pd.to_numeric(df["Scheme Code"].map(unit_mapping), errors="coerce").fillna(0.0)
    df["Annual Step-Up (%)"] = df.apply(
        lambda row: float(row["Annual Step-Up (%)"]) if float(row["Monthly SIP"]) > 0 else 0.0, axis=1
    )
    df["Current Value"] = (df["Units Held"] * df["Live NAV"]).fillna(0.0)

    today_dt = date.today()
    calculated_invested, calculated_xirr = [], []

    for _, row in df.iterrows():
        code = str(row["Scheme Code"])
        curr_val = row["Current Value"]
        tx_list = tx_store.get(code, [])

        if tx_list and len(tx_list) > 0:
            net_inflow, flows = 0.0, []
            for tx in tx_list:
                d = parse_tx_date(tx.get("date"))
                if not d:
                    continue
                raw_amt = tx.get("amount", 0.0)
                amt = float(raw_amt) if raw_amt is not None else 0.0
                raw_units = tx.get("units", 0.0)
                units = float(raw_units) if raw_units is not None else 0.0

                if abs(amt) > 0:
                    if units >= 0:
                        flows.append((d, -abs(amt)))
                        net_inflow += abs(amt)
                    else:
                        flows.append((d, abs(amt)))
                        net_inflow -= abs(amt)

            calculated_invested.append(max(0.0, net_inflow))
            if curr_val > 0 and flows:
                flows.append((today_dt, curr_val))
                calculated_xirr.append(xirr(flows))
            else:
                calculated_xirr.append(None)
        else:
            calculated_invested.append(0.0)
            calculated_xirr.append(None)

    df["Invested"] = calculated_invested
    df["XIRR (%)"] = calculated_xirr
    df["Profit/Loss"] = df["Current Value"] - df["Invested"]
    df["Returns (%)"] = df.apply(
        lambda r: (r["Profit/Loss"] / r["Invested"] * 100.0) if r["Invested"] > 0 else 0.0, axis=1
    )

    return df, tx_store


# --- INITIALIZE SESSION DATA (NO DATABASE) ---
goals_data = st.session_state["guest_goals"]
schemes_df = st.session_state["guest_schemes_df"]

df, tx_store = build_mf_dataframe(schemes_df)
stocks_df = get_enriched_stocks_df()

today = date.today()
fifo_summaries, fifo_lots_df = compute_fifo_tax_lots(df, tx_store, today)
if not df.empty:
    df["LTCG Eligible Value"] = df["Scheme Code"].map(lambda c: fifo_summaries.get(str(c), {}).get("ltcg_val", 0.0))
    df["Unrealized LTCG"] = df["Scheme Code"].map(lambda c: fifo_summaries.get(str(c), {}).get("ltcg_gain", 0.0))

name_to_code = dict(zip(df["Scheme Name"], df["Scheme Code"])) if not df.empty else {}
code_to_name = dict(zip(df["Scheme Code"], df["Scheme Name"])) if not df.empty else {}

stock_lookup = {}
if not stocks_df.empty:
    for _, s_row in stocks_df.iterrows():
        s_key = get_stock_key(s_row)
        if not s_key:
            continue
        comp = str(s_row.get("Company Name", "")).strip()
        t = str(s_row.get("Ticker", "")).strip()
        if comp and comp.lower() != "nan" and t and t.lower() != "nan" and comp.upper() != t.upper():
            label = f"{comp} ({t})"
        else:
            label = t if (t and t.lower() != "nan") else (comp or s_key)
        if s_key in stock_lookup:
            stock_lookup[s_key]["current_val"] += float(s_row["Current Value"])
            stock_lookup[s_key]["invested"] += float(s_row["Invested"])
        else:
            stock_lookup[s_key] = {
                "label": label,
                "current_val": float(s_row["Current Value"]),
                "invested": float(s_row["Invested"])
            }

all_portfolio_flows = []
for code, tx_list in tx_store.items():
    for tx in tx_list:
        d = parse_tx_date(tx.get("date"))
        if not d:
            continue
        raw_amt = tx.get("amount", 0.0)
        amt = float(raw_amt) if raw_amt is not None else 0.0
        raw_units = tx.get("units", 0.0)
        units = float(raw_units) if raw_units is not None else 0.0
        if abs(amt) > 0:
            all_portfolio_flows.append((d, -abs(amt) if units >= 0 else abs(amt)))

total_current_val = float(df["Current Value"].sum()) if not df.empty else 0.0
if total_current_val > 0 and len(all_portfolio_flows) > 0:
    all_portfolio_flows.append((today, total_current_val))
    portfolio_auto_xirr = xirr(all_portfolio_flows)
else:
    portfolio_auto_xirr = None

# --- SIDEBAR CONTROLS ---
if st.sidebar.button("🧹 Clear All Session Data", use_container_width=True):
    st.session_state["mf_units"] = {}
    st.session_state["mf_transactions"] = {}
    st.session_state["stocks_df"] = pd.DataFrame(columns=STOCK_COLS)
    st.session_state["guest_schemes_df"] = pd.DataFrame(columns=SCHEME_COLS)
    st.session_state["guest_goals"] = {}
    st.session_state.pop("_pending_use_auto_xirr", None)
    st.session_state["use_auto_xirr"] = False
    st.rerun()

st.sidebar.caption(
    "🔒 **Storage:** Browser Session RAM Only\n\n"
    "No database, login, or tracking. Download a local `.json` backup in **Goals Planner** "
    "if you want to reload your goals & SIPs next time."
)
st.sidebar.markdown("---")
st.sidebar.header("⚙ Dashboard Controls")
all_categories = sorted(df["Category"].dropna().unique().tolist()) if not df.empty else []
selected_categories = st.sidebar.multiselect("Filter by MF Category", options=all_categories, default=all_categories)
active_sip_only = st.sidebar.checkbox("Show only funds with active SIPs")

st.sidebar.markdown("---")
st.sidebar.header("📈 Return Engine")

has_auto_xirr = portfolio_auto_xirr is not None and not math.isnan(portfolio_auto_xirr)
default_slider = max(5.0, min(30.0, round(portfolio_auto_xirr, 1))) if has_auto_xirr else 12.0

if "_pending_use_auto_xirr" in st.session_state:
    st.session_state["use_auto_xirr"] = bool(st.session_state.pop("_pending_use_auto_xirr")) and has_auto_xirr
elif "use_auto_xirr" not in st.session_state:
    st.session_state["use_auto_xirr"] = has_auto_xirr

use_auto_xirr = st.sidebar.checkbox(
    f"Use Auto-Calculated MF XIRR ({portfolio_auto_xirr:.2f}%)" if has_auto_xirr else "Use Auto-Calculated MF XIRR (upload CAS first)",
    key="use_auto_xirr",
    disabled=not has_auto_xirr
)
manual_slider_xirr = st.sidebar.slider(
    "Assumed Annual XIRR (%)",
    min_value=5.0, max_value=30.0, value=default_slider, step=0.5,
    disabled=bool(use_auto_xirr and has_auto_xirr),
    key="manual_xirr_slider"
)

active_engine_xirr = portfolio_auto_xirr if (use_auto_xirr and has_auto_xirr) else manual_slider_xirr
projection_years = st.sidebar.slider("Global Projection Horizon", min_value=5, max_value=30, value=20, step=1)

if not df.empty:
    filtered_df = df[df["Category"].isin(selected_categories)] if selected_categories else df.iloc[0:0]
    if active_sip_only:
        filtered_df = filtered_df[filtered_df["Monthly SIP"] > 0]
else:
    filtered_df = df

# --- MAIN DASHBOARD: COMBINED WEALTH METRICS ---
global_mf_invested = float(df["Invested"].sum()) if not df.empty else 0.0
global_mf_current = float(df["Current Value"].sum()) if not df.empty else 0.0
global_mf_profit = float(df["Profit/Loss"].sum()) if not df.empty else 0.0
global_sip = float(df["Monthly SIP"].sum()) if not df.empty else 0.0

global_stk_invested = float(stocks_df["Invested"].sum()) if not stocks_df.empty else 0.0
global_stk_current = float(stocks_df["Current Value"].sum()) if not stocks_df.empty else 0.0
global_stk_profit = float(stocks_df["Profit/Loss"].sum()) if not stocks_df.empty else 0.0

total_invested = global_mf_invested + global_stk_invested
total_current = global_mf_current + global_stk_current
total_profit = global_mf_profit + global_stk_profit
total_return = (total_profit / total_invested) * 100 if total_invested > 0 else 0.0

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Global Invested", f"₹{total_invested:,.0f}")
col2.metric("Global Net Worth", f"₹{total_current:,.0f}", f"₹{total_profit:,.0f} ({total_return:.2f}%)")
col3.metric("Monthly MF SIPs", f"₹{global_sip:,.0f}")

if portfolio_auto_xirr:
    col4.metric("MF Ledger XIRR", f"{portfolio_auto_xirr:.2f}%", "Auto-Calculated ⚡")
else:
    col4.metric("MF Ledger XIRR", "Upload CAS", "Session Empty")

col5.metric("Active Engine Rate", f"{active_engine_xirr:.2f}%")

st.divider()

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📄 Upload MF CAS",
    "📊 Visualizations",
    "📋 Live MFs",
    "📈 Direct Equities",
    "🌾 LTCG Harvester",
    "🎯 Goals Planner"
])

with tab1:
    st.subheader("📄 Session MF CAS Upload (In-Memory Only)")
    st.write(
        "Upload a **Detailed (Inception to Date)** CAS PDF from MFCentral/CAMS. "
        "Your schemes are auto-detected using AMFI codes via `mfapi.in`, and your units & transaction ledger stay strictly in temporary session memory."
    )
    cas_file = st.file_uploader("Upload Detailed MF CAS PDF", type=["pdf"], key="mf_cas_upload")
    cas_password = st.text_input("CAS Password (usually your PAN in UPPERCASE)", type="password", key="mf_cas_pwd")

    if st.button("🔄 Load Units & Auto-Calculate XIRR"):
        if cas_file and cas_password:
            try:
                import casparser
                with st.spinner("Decrypting and parsing transaction ledgers in memory..."):
                    file_bytes = io.BytesIO(cas_file.read())
                    cas_data = casparser.read_cas_pdf(file_bytes, cas_password)
                    parsed_units, parsed_txs, total_tx_found = {}, {}, 0

                    folios = cas_data.get("folios", []) if isinstance(cas_data, dict) else getattr(cas_data, "folios", [])
                    for folio in folios:
                        schemes = folio.get("schemes", []) if isinstance(folio, dict) else folio.schemes
                        for scheme in schemes:
                            amfi = str(scheme.get("amfi", "")) if isinstance(scheme, dict) else str(getattr(scheme, "amfi", ""))
                            if isinstance(scheme, dict):
                                units = float(scheme.get("close", scheme.get("close_calculated", 0.0)))
                                transactions = scheme.get("transactions", [])
                            else:
                                units = float(getattr(scheme, "close", getattr(scheme, "close_calculated", 0.0)))
                                transactions = getattr(scheme, "transactions", [])

                            if amfi and amfi != "None":
                                parsed_units[amfi] = parsed_units.get(amfi, 0.0) + units
                                if amfi not in parsed_txs:
                                    parsed_txs[amfi] = []
                                for tx in transactions:
                                    tx_date = str(tx.get("date") if isinstance(tx, dict) else getattr(tx, "date", ""))
                                    raw_amt = tx.get("amount") if isinstance(tx, dict) else getattr(tx, "amount", 0.0)
                                    tx_amt = float(raw_amt) if raw_amt is not None else 0.0
                                    raw_units = tx.get("units") if isinstance(tx, dict) else getattr(tx, "units", 0.0)
                                    tx_units = float(raw_units) if raw_units is not None else 0.0
                                    if abs(tx_amt) > 0 or abs(tx_units) > 0:
                                        parsed_txs[amfi].append({"date": tx_date, "amount": tx_amt, "units": tx_units})
                                        total_tx_found += 1

                    if total_tx_found == 0:
                        st.error("⚠️ ZERO MF transactions were found. Make sure this is an MFCentral/CAMS 'Detailed (Inception to Date)' CAS.")
                    else:
                        existing_codes = set(schemes_df["Scheme Code"].astype(str)) if not schemes_df.empty else set()
                        new_rows = []
                        for amfi, u_val in parsed_units.items():
                            if amfi not in existing_codes and (u_val > 0 or len(parsed_txs.get(amfi, [])) > 0):
                                meta = fetch_mf_meta_by_code(amfi)
                                new_rows.append({
                                    "Scheme Code": amfi,
                                    "Scheme Name": meta["scheme_name"],
                                    "Category": meta["category"],
                                    "Monthly SIP": 0.0,
                                    "Annual Step-Up (%)": 0.0
                                })
                        if new_rows:
                            updated_registry = pd.concat([schemes_df, pd.DataFrame(new_rows)], ignore_index=True) if not schemes_df.empty else pd.DataFrame(new_rows)
                            save_schemes_df(updated_registry)

                        st.session_state["mf_units"] = parsed_units
                        st.session_state["mf_transactions"] = parsed_txs
                        st.session_state["_pending_use_auto_xirr"] = True
                        msg = f"✅ Loaded balances and {total_tx_found} cash flows into session memory!"
                        if new_rows:
                            msg += f" Auto-added {len(new_rows)} scheme(s) to your session list."
                        st.success(msg)
                        time.sleep(1.2)
                        st.rerun()
            except ImportError:
                st.error("⚠️ The 'casparser' library is missing.")
            except Exception as e:
                st.error(f"⚠️ Failed to parse CAS: {e}")
        else:
            st.warning("Please upload a PDF and enter your CAS password.")

    st.divider()
    st.subheader("🛠️ Session Scheme, SIP & Step-Up Editor")
    st.caption(
        "After uploading your CAS, enter your active **Monthly SIP (₹)** and **Annual Step-Up (%)** below. "
        "You can also add schemes manually using an AMFI **Scheme Code** (leave Fund Name blank to auto-fetch from `mfapi.in`). "
        "Changes apply to this session only unless exported as a `.json` backup in **Goals Planner**."
    )

    if not df.empty:
        edit_df = df[["Scheme Code", "Scheme Name", "Category", "Monthly SIP", "Annual Step-Up (%)", "Units Held"]].copy()
    else:
        edit_df = pd.DataFrame(columns=["Scheme Code", "Scheme Name", "Category", "Monthly SIP", "Annual Step-Up (%)", "Units Held"])

    edited_data = st.data_editor(
        edit_df,
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        key="dynamic_scheme_editor",
        column_config={
            "Scheme Code": st.column_config.TextColumn("AMFI Code", required=True),
            "Scheme Name": st.column_config.TextColumn("Fund Name (auto-fills if blank)"),
            "Category": st.column_config.SelectboxColumn(
                "Category",
                options=["Flexi", "Large", "Mid", "Small", "Multi", "Index", "Arbitrage", "Debt", "Other"],
                default="Flexi"
            ),
            "Monthly SIP": st.column_config.NumberColumn("Monthly SIP (₹)", min_value=0.0, step=500.0, default=0.0, format="₹%d"),
            "Annual Step-Up (%)": st.column_config.NumberColumn("SIP Step-Up %", min_value=0.0, max_value=100.0, step=1.0, default=0.0, format="%.1f%%"),
            "Units Held": st.column_config.NumberColumn("Units (Session)", min_value=0.0, step=0.0001, default=0.0, format="%.4f")
        }
    )

    if st.button("💾 Apply Scheme, SIP & Unit Changes (Session)"):
        new_scheme_rows = []
        updated_units = dict(st.session_state["mf_units"])

        for _, row in edited_data.iterrows():
            raw_code = row.get("Scheme Code")
            if raw_code is None or pd.isna(raw_code):
                continue
            code = str(raw_code).strip()
            if not code or code.lower() == "none":
                continue

            raw_name = row.get("Scheme Name")
            name = str(raw_name).strip() if (raw_name is not None and not pd.isna(raw_name)) else ""
            raw_cat = row.get("Category")
            cat = str(raw_cat).strip() if (raw_cat is not None and not pd.isna(raw_cat) and str(raw_cat).strip()) else ""

            if not name or name.lower() == "none":
                meta = fetch_mf_meta_by_code(code)
                name = meta["scheme_name"]
                if not cat:
                    cat = meta["category"]
            if not cat:
                cat = "Other"

            sip_val = float(pd.to_numeric(row.get("Monthly SIP"), errors="coerce") or 0.0)
            step_val = float(pd.to_numeric(row.get("Annual Step-Up (%)"), errors="coerce") or 0.0)
            units_val = float(pd.to_numeric(row.get("Units Held"), errors="coerce") or 0.0)

            new_scheme_rows.append({
                "Scheme Code": code,
                "Scheme Name": name,
                "Category": cat,
                "Monthly SIP": max(0.0, sip_val),
                "Annual Step-Up (%)": max(0.0, min(100.0, step_val)) if sip_val > 0 else 0.0
            })
            updated_units[code] = max(0.0, units_val)

        save_schemes_df(pd.DataFrame(new_scheme_rows) if new_scheme_rows else pd.DataFrame(columns=SCHEME_COLS))
        st.session_state["mf_units"] = updated_units
        st.success("✅ Scheme registry and session units updated in RAM!")
        time.sleep(0.8)
        st.rerun()

with tab2:
    if total_current > 0:
        row1_col1, row1_col2 = st.columns(2)

        mf_alloc = filtered_df[["Scheme Name", "Current Value", "Category"]].copy() if not filtered_df.empty else pd.DataFrame(columns=["Scheme Name", "Current Value", "Category"])
        if not stocks_df.empty:
            stk_alloc = stocks_df[["Ticker", "Company Name", "Current Value"]].copy()
            stk_alloc["Scheme Name"] = stk_alloc.apply(
                lambda r: r["Ticker"] if pd.notna(r["Ticker"]) and str(r["Ticker"]).strip() else r["Company Name"], axis=1
            )
            stk_alloc["Category"] = "Direct Equity (Stocks)"
            alloc_df = pd.concat([mf_alloc, stk_alloc[["Scheme Name", "Current Value", "Category"]]], ignore_index=True)
        else:
            alloc_df = mf_alloc

        with row1_col1:
            st.markdown("**Unified Asset Allocation**")
            if not alloc_df.empty and alloc_df["Current Value"].sum() > 0:
                fig_cat = px.pie(alloc_df, values="Current Value", names="Category", hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
                fig_cat.update_traces(textposition="inside", textinfo="percent+label")
                st.plotly_chart(fig_cat, use_container_width=True)
            else:
                st.info("No assets match the current filter.")

        with row1_col2:
            st.markdown("**Invested vs Current (All Assets)**")
            mf_inv = filtered_df[["Scheme Name", "Invested", "Current Value"]].copy() if not filtered_df.empty else pd.DataFrame(columns=["Scheme Name", "Invested", "Current Value"])
            if not stocks_df.empty:
                stk_inv = stocks_df[["Ticker", "Company Name", "Invested", "Current Value"]].copy()
                stk_inv["Scheme Name"] = stk_inv.apply(
                    lambda r: r["Ticker"] if pd.notna(r["Ticker"]) and str(r["Ticker"]).strip() else r["Company Name"], axis=1
                )
                inv_df = pd.concat([mf_inv, stk_inv[["Scheme Name", "Invested", "Current Value"]]], ignore_index=True)
            else:
                inv_df = mf_inv

            if not inv_df.empty:
                df_melted = inv_df.melt(id_vars=["Scheme Name"], value_vars=["Invested", "Current Value"], var_name="Type", value_name="Amount")
                fig_inv = px.bar(df_melted, x="Scheme Name", y="Amount", color="Type", barmode="group", color_discrete_sequence=["#ff9999", "#66b3ff"])
                st.plotly_chart(fig_inv, use_container_width=True)
            else:
                st.info("No assets match the current filter.")

        st.divider()

        global_assets = [
            {"corpus": row["Current Value"], "sip": row["Monthly SIP"], "step_up": row["Annual Step-Up (%)"]}
            for _, row in df.iterrows()
        ] if not df.empty else []
        if not stocks_df.empty:
            for _, row in stocks_df.iterrows():
                global_assets.append({"corpus": row["Current Value"], "sip": 0.0, "step_up": 0.0})

        proj_df = calculate_stepup_projection(global_assets, projection_years, total_invested, active_engine_xirr)

        st.subheader(f"Global Wealth Projection (MFs + Equities @ {active_engine_xirr:.2f}% XIRR)")
        fig_proj = go.Figure()
        fig_proj.add_trace(go.Scatter(x=proj_df["Year"], y=proj_df["Projected Value"], mode="lines+markers", name="Projected Market Value", line=dict(color="#00ff99", width=3)))
        fig_proj.add_trace(go.Scatter(x=proj_df["Year"], y=proj_df["Invested Amount"], mode="lines", name="Principal Invested", line=dict(color="#ff6666", width=2, dash="dash")))
        fig_proj.update_layout(hovermode="x unified", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))
        fig_proj.update_yaxes(title_text="Amount (₹)", gridcolor="rgba(255,255,255,0.1)")
        st.plotly_chart(fig_proj, use_container_width=True)
    else:
        st.info("Upload your MF CAS (Tab 1) or Direct Equities eCAS / CSV (Tab 4) to generate visualizations.")

with tab3:
    if df.empty:
        st.info("Upload your Detailed MF CAS in **Tab 1 (`📄 Upload MF CAS`)** or add AMFI scheme codes manually to populate this table.")
    elif filtered_df.empty:
        st.warning("No funds match your selected filters.")
    else:
        view_cols = [
            "Status", "Scheme Name", "Category", "Live NAV", "Units Held", "Invested", "Current Value",
            "Monthly SIP", "Annual Step-Up (%)", "Returns (%)", "XIRR (%)",
            "LTCG Eligible Value", "Unrealized LTCG"
        ]

        def format_xirr(val):
            return f"{val:.2f}%" if pd.notna(val) else "N/A"

        st.dataframe(
            filtered_df[view_cols].style.format({
                "Live NAV": "₹{:.4f}",
                "Units Held": "{:.4f}",
                "Invested": "₹{:,.0f}",
                "Current Value": "₹{:,.0f}",
                "Monthly SIP": "₹{:,.0f}",
                "Annual Step-Up (%)": "{:.1f}%",
                "Returns (%)": "{:.2f}%",
                "XIRR (%)": format_xirr,
                "LTCG Eligible Value": "₹{:,.0f}",
                "Unrealized LTCG": "₹{:,.0f}"
            }),
            use_container_width=True,
            hide_index=True
        )

with tab4:
    st.subheader("📈 Direct Equity & Stock Importer (Session Only)")
    imp_col1, imp_col2 = st.columns(2)

    with imp_col1:
        st.markdown("**Option 1: Import from CDSL / NSDL eCAS PDF**")
        st.caption("Extracts equity holdings (`INE...` ISINs) and auto-maps NSE tickers into session memory.")
        ecas_file = st.file_uploader("Upload CDSL/NSDL eCAS PDF", type=["pdf"], key="ecas_stock_upload")
        ecas_pwd = st.text_input("eCAS Password (e.g., PAN in UPPERCASE)", type="password", key="ecas_stock_pwd")

        if st.button("📥 Load Stocks from eCAS PDF"):
            if ecas_file and ecas_pwd:
                try:
                    with st.spinner("Decrypting eCAS and resolving NSE tickers..."):
                        parsed_rows, engine_used = parse_cdsl_ecas_equities(ecas_file.read(), ecas_pwd)
                        if not parsed_rows:
                            st.error("⚠️ No equity holdings (INE* ISINs) found in this PDF.")
                        else:
                            final_rows = []
                            for item in parsed_rows:
                                isin, comp = item["ISIN"], item["Company Name"]
                                ticker = resolve_nse_ticker(isin) or resolve_nse_ticker(comp)
                                final_rows.append({
                                    "Ticker": ticker,
                                    "ISIN": isin,
                                    "Company Name": comp,
                                    "Shares": item["Shares"],
                                    "Avg Buy Price": item["CAS Price"],
                                    "CAS Price": item["CAS Price"]
                                })
                            st.session_state["stocks_df"] = pd.DataFrame(final_rows)[STOCK_COLS]
                            st.success(f"✅ Loaded {len(final_rows)} stocks into session memory via `{engine_used}`!")
                            time.sleep(1.2)
                            st.rerun()
                except ImportError:
                    st.error("⚠️ Missing `pdfplumber`. Run: `pip install pdfplumber`")
                except Exception as e:
                    st.error(f"⚠️ Failed to parse eCAS PDF: {e}")
            else:
                st.warning("Please upload your eCAS PDF and enter the password.")

    with imp_col2:
        st.markdown("**Option 2: Import from Broker CSV (e.g., Zerodha Console)**")
        st.caption("Loads NSE tickers, share counts, and Avg Buy Prices into session memory.")
        broker_csv = st.file_uploader("Upload Broker Holdings CSV", type=["csv"], key="broker_csv_upload")

        if st.button("📥 Load Stocks from Broker CSV"):
            if broker_csv:
                rows, err = parse_broker_holdings_csv(broker_csv)
                if err:
                    st.error(f"⚠️ {err}")
                elif not rows:
                    st.warning("No valid stock rows with positive quantity were found.")
                else:
                    st.session_state["stocks_df"] = pd.DataFrame(rows)[STOCK_COLS]
                    st.success(f"✅ Loaded {len(rows)} stocks into session memory!")
                    time.sleep(1.2)
                    st.rerun()
            else:
                st.warning("Please upload a holdings CSV file.")

    st.divider()
    st.markdown("**✏️ Edit / Review Session Stock Holdings** (Append `.NS` for NSE or `.BO` for BSE)")

    try:
        import yfinance
    except ImportError:
        st.error("⚠️ The `yfinance` library is missing. Run: `pip install yfinance`")

    edit_stocks = stocks_df[STOCK_COLS].copy() if not stocks_df.empty else pd.DataFrame(columns=STOCK_COLS)
    edited_stocks = st.data_editor(
        edit_stocks, num_rows="dynamic", use_container_width=True,
        column_config={
            "Ticker": st.column_config.TextColumn("Yahoo Ticker (e.g., ITC.NS)"),
            "ISIN": st.column_config.TextColumn("ISIN"),
            "Company Name": st.column_config.TextColumn("Company Name"),
            "Shares": st.column_config.NumberColumn("Total Shares", min_value=0.0, format="%.2f", required=True),
            "Avg Buy Price": st.column_config.NumberColumn("Avg Buy Price (₹)", min_value=0.0, format="%.2f", required=True),
            "CAS Price": st.column_config.NumberColumn("eCAS Fallback Price (₹)", min_value=0.0, format="%.2f")
        }
    )

    if st.button("💾 Update Session Stocks"):
        st.session_state["stocks_df"] = edited_stocks[STOCK_COLS].copy()
        st.success("Session stock holdings updated!")
        time.sleep(0.8)
        st.rerun()

    st.divider()
    if not stocks_df.empty:
        st.dataframe(
            stocks_df[["Ticker", "Company Name", "Live Price", "Shares", "Avg Buy Price", "Invested", "Current Value", "Profit/Loss", "Returns (%)"]].style.format({
                "Live Price": lambda v: f"₹{v:,.2f}" if pd.notna(v) else "eCAS Fallback",
                "Shares": "{:.2f}",
                "Avg Buy Price": "₹{:,.2f}",
                "Invested": "₹{:,.0f}",
                "Current Value": "₹{:,.0f}",
                "Profit/Loss": "₹{:,.0f}",
                "Returns (%)": "{:.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

with tab5:
    st.subheader("🌾 FIFO LTCG Harvester & Tax Lot Analyzer")
    st.caption(
        "Assumes Indian equity-oriented mutual fund taxation (including arbitrage funds): "
        "units held **> 12 months** qualify for LTCG (12.5% above the ₹1,25,000 annual exemption u/s 112A); "
        "units held **≤ 12 months** are taxed as STCG (20% u/s 111A). FIFO order ensures oldest >12m lots sell first without STCG leakage."
    )

    if fifo_lots_df.empty:
        st.info("Upload your **Detailed (Inception to Date)** MF CAS in **Tab 1 (`📄 Upload MF CAS`)** to analyze FIFO purchase lots and calculate tax-free LTCG harvesting.")
    else:
        LTCG_EXEMPTION_LIMIT = 125000.0
        hc_in1, hc_in2 = st.columns(2)
        with hc_in1:
            realized_ltcg_ytd = st.number_input(
                "Already Realized LTCG in Current FY (₹) — from stocks or other funds",
                min_value=0.0,
                value=0.0,
                step=5000.0,
                help="Reduces your ₹1,25,000 annual tax-free LTCG allowance for this financial year."
            )
        with hc_in2:
            nav_cushion_pct = st.number_input(
                "T+1 NAV Cushion (% of Redemption Value)",
                min_value=0.0,
                max_value=15.0,
                value=2.5,
                step=0.5,
                format="%.1f",
                help=(
                    "Reserves a percentage cushion of total redemption value (default 2.5%) so a single-day NAV jump "
                    "between order placement and allotment does not push realized LTCG past ₹1,25,000."
                )
            )

        remaining_exemption = max(0.0, LTCG_EXEMPTION_LIMIT - realized_ltcg_ytd)
        cushion_rate = nav_cushion_pct / 100.0

        total_ltcg_val = sum(v["ltcg_val"] for v in fifo_summaries.values())
        net_unrealized_ltcg = sum(v["ltcg_gain"] for v in fifo_summaries.values())
        net_unrealized_stcg = sum(v["stcg_gain"] for v in fifo_summaries.values())

        taxable_ltcg_if_sold = max(0.0, net_unrealized_ltcg - remaining_exemption)
        est_ltcg_tax = taxable_ltcg_if_sold * 0.125
        est_stcg_tax = max(0.0, net_unrealized_stcg) * 0.20
        total_est_tax = est_ltcg_tax + est_stcg_tax

        hm1, hm2, hm3, hm4 = st.columns(4)
        hm1.metric("Remaining FY LTCG Exemption", f"₹{remaining_exemption:,.0f}", f"NAV Cushion: {nav_cushion_pct:.1f}% of redemption")
        hm2.metric("Unrealized LTCG (>12m)", f"₹{net_unrealized_ltcg:,.0f}", f"Corpus: ₹{total_ltcg_val:,.0f}")
        hm3.metric("Unrealized STCG (≤12m)", f"₹{net_unrealized_stcg:,.0f}")
        hm4.metric("Est. Tax on Full Exit", f"₹{total_est_tax:,.0f}", f"LTCG ₹{est_ltcg_tax:,.0f} + STCG ₹{est_stcg_tax:,.0f}")

        st.divider()
        st.markdown("### 🎯 Tax-Free Harvesting Action Plan (Exact Lot-by-Lot FIFO Order)")

        all_candidates = []
        for _, row in df.iterrows():
            code = str(row["Scheme Code"])
            s_info = fifo_summaries.get(code, {})
            ltcg_lots = s_info.get("ltcg_lots", [])
            if s_info.get("ltcg_units", 0.0) > 0 and s_info.get("ltcg_gain", 0.0) > 0 and ltcg_lots:
                all_candidates.append({
                    "Scheme Name": row["Scheme Name"],
                    "Scheme Code": code,
                    "Live NAV": float(row["Live NAV"]),
                    "LTCG Units": s_info["ltcg_units"],
                    "LTCG Value": s_info["ltcg_val"],
                    "LTCG Gain": s_info["ltcg_gain"],
                    "LTCG Lots": ltcg_lots,
                    "STCG Units": s_info["stcg_units"]
                })

        if not all_candidates:
            st.info("No schemes currently have positive unrealized LTCG (>12 months) available to harvest.")
        elif remaining_exemption <= 0:
            st.warning("Your ₹1,25,000 tax-free LTCG allowance for this financial year is already fully utilized.")
        else:
            cand_names = [c["Scheme Name"] for c in all_candidates]
            hc_opt1, hc_opt2 = st.columns([2, 1.5])
            with hc_opt1:
                selected_harvest_schemes = st.multiselect(
                    "Schemes to Include in Harvest Plan (pick one to verify against an account statement)",
                    options=cand_names,
                    default=cand_names,
                    key="ltcg_scheme_filter"
                )
            with hc_opt2:
                harvest_strategy = st.radio(
                    "Harvest Optimization Strategy",
                    ["Min Cash Churn (Lot-by-Lot)", "Single-Fund First (Oldest Gain %)"],
                    help=(
                        "**Min Cash Churn:** At each step picks whichever fund's *next oldest* FIFO lot gives the highest gain per ₹ redeemed "
                        "(avoids redeeming low-gain recent >12m lots in one fund before older high-gain lots in another). "
                        "**Single-Fund First:** Finishes one scheme's >12m lots before moving to the next."
                    ),
                    key="ltcg_strategy"
                )

            harvest_candidates = [c for c in all_candidates if c["Scheme Name"] in selected_harvest_schemes]

            if not harvest_candidates:
                st.warning("Select at least one eligible scheme above to generate a harvesting plan.")
            else:
                budget_left = remaining_exemption
                accum = {
                    c["Scheme Code"]: {
                        "name": c["Scheme Name"],
                        "stcg_units": c["STCG Units"],
                        "units": 0.0,
                        "cost": 0.0,
                        "val": 0.0,
                        "gain": 0.0,
                        "full_lots": 0,
                        "partial": False,
                        "first_dt": None,
                        "last_dt": None,
                        "next_idx": 0,
                        "lots": c["LTCG Lots"]
                    }
                    for c in harvest_candidates
                }

                def _consume_lot(state, lot, fraction=1.0):
                    state["units"] += lot["units"] * fraction
                    state["cost"] += lot["cost"] * fraction
                    state["val"] += lot["val"] * fraction
                    state["gain"] += lot["gain"] * fraction
                    if state["first_dt"] is None:
                        state["first_dt"] = lot["date"]
                    state["last_dt"] = lot["date"]
                    if fraction >= 1.0 - 1e-12:
                        state["full_lots"] += 1
                        state["next_idx"] += 1
                    else:
                        state["partial"] = True

                if harvest_strategy == "Min Cash Churn (Lot-by-Lot)":
                    while budget_left > 1.0:
                        best_code = None
                        best_ratio = -1.0
                        for code, st_item in accum.items():
                            idx = st_item["next_idx"]
                            if idx >= len(st_item["lots"]):
                                continue
                            head = st_item["lots"][idx]
                            if head["val"] <= 0 or head["gain"] <= 0:
                                continue
                            ratio = head["gain"] / head["val"]
                            if ratio > best_ratio:
                                best_ratio = ratio
                                best_code = code

                        if best_code is None:
                            break

                        st_item = accum[best_code]
                        lot = st_item["lots"][st_item["next_idx"]]
                        eff_gain = lot["gain"] + cushion_rate * lot["val"]
                        if eff_gain <= budget_left:
                            _consume_lot(st_item, lot, 1.0)
                            budget_left -= eff_gain
                        else:
                            frac = budget_left / eff_gain
                            _consume_lot(st_item, lot, frac)
                            budget_left = 0.0
                            break
                else:
                    ordered_codes = sorted(
                        accum.keys(),
                        key=lambda k: (accum[k]["lots"][0]["gain"] / accum[k]["lots"][0]["val"]) if accum[k]["lots"][0]["val"] > 0 else -1.0,
                        reverse=True
                    )
                    for code in ordered_codes:
                        if budget_left <= 1.0:
                            break
                        st_item = accum[code]
                        while st_item["next_idx"] < len(st_item["lots"]) and budget_left > 1e-6:
                            lot = st_item["lots"][st_item["next_idx"]]
                            lot_gain = lot["gain"]
                            eff_gain = lot_gain + cushion_rate * lot["val"]
                            if lot_gain <= 0 and eff_gain <= budget_left:
                                _consume_lot(st_item, lot, 1.0)
                                budget_left -= eff_gain
                            elif eff_gain <= budget_left:
                                _consume_lot(st_item, lot, 1.0)
                                budget_left -= eff_gain
                            elif lot_gain > 0:
                                frac = budget_left / eff_gain
                                _consume_lot(st_item, lot, frac)
                                budget_left = 0.0
                                break
                            else:
                                break

                plan_rows = []
                stressed_col_label = f"LTCG if +{nav_cushion_pct:.1f}% NAV (₹)"
                for code, st_item in accum.items():
                    if st_item["units"] > 0 and st_item["gain"] > 0:
                        lot_span = f"{st_item['full_lots']} full" + (" + 1 partial" if st_item["partial"] else "")
                        if st_item["first_dt"] and st_item["last_dt"]:
                            lot_span += f" ({st_item['first_dt'].strftime('%b %Y')} – {st_item['last_dt'].strftime('%b %Y')})"
                        stressed_gain = st_item["gain"] + cushion_rate * st_item["val"]
                        plan_rows.append({
                            "Scheme Name": st_item["name"],
                            "FIFO Lots Consumed": lot_span,
                            "Units to Sell & Rebuy": round(st_item["units"], 3),
                            "Cost of Acquisition (₹)": round(st_item["cost"], 2),
                            "Approx. Redemption Value (₹)": round(st_item["val"], 2),
                            "Tax-Free LTCG Booked (₹)": round(st_item["gain"], 2),
                            stressed_col_label: round(stressed_gain, 2),
                            "Future 12.5% Tax Saved (₹)": round(st_item["gain"] * 0.125, 2),
                            "STCG Units Untouched": round(st_item["stcg_units"], 3)
                        })

                if not plan_rows:
                    st.info("No positive-gain FIFO lots available in the selected scheme(s).")
                else:
                    plan_df = pd.DataFrame(plan_rows).sort_values("Tax-Free LTCG Booked (₹)", ascending=False).reset_index(drop=True)
                    total_booked = plan_df["Tax-Free LTCG Booked (₹)"].sum()
                    total_redeemed = plan_df["Approx. Redemption Value (₹)"].sum()
                    total_stressed = plan_df[stressed_col_label].sum()
                    cushion_reserved = total_redeemed * cushion_rate
                    total_saved = plan_df["Future 12.5% Tax Saved (₹)"].sum()

                    st.success(
                        f"💡 Redeeming **₹{total_redeemed:,.2f}** across the exact FIFO units below books **₹{total_booked:,.2f}** "
                        f"in tax-free LTCG at current NAV (saving **₹{total_saved:,.0f}** in future 12.5% tax with **₹0 STCG**) while reserving a "
                        f"**₹{cushion_reserved:,.2f}** cushion ({nav_cushion_pct:.1f}% of redemption value, capping realized LTCG at **₹{total_stressed:,.2f}** even on a +{nav_cushion_pct:.1f}% allotment-day NAV jump)."
                    )
                    st.dataframe(
                        plan_df.style.format({
                            "Units to Sell & Rebuy": "{:.3f}",
                            "Cost of Acquisition (₹)": "₹{:,.2f}",
                            "Approx. Redemption Value (₹)": "₹{:,.2f}",
                            "Tax-Free LTCG Booked (₹)": "₹{:,.2f}",
                            stressed_col_label: "₹{:,.2f}",
                            "Future 12.5% Tax Saved (₹)": "₹{:,.0f}",
                            "STCG Units Untouched": "{:.3f}"
                        }),
                        use_container_width=True,
                        hide_index=True
                    )

        st.divider()
        with st.expander("🔍 Inspect All Unsold FIFO Purchase Lots", expanded=False):
            lot_filter = st.radio("Filter Lots", ["All Unsold Lots", "LTCG (>12m) Only", "STCG (≤12m) Only"], horizontal=True)
            view_lots = fifo_lots_df.copy()
            if lot_filter == "LTCG (>12m) Only":
                view_lots = view_lots[view_lots["Tax Bucket"] == "LTCG (>12m)"]
            elif lot_filter == "STCG (≤12m) Only":
                view_lots = view_lots[view_lots["Tax Bucket"] == "STCG (≤12m)"]

            st.dataframe(
                view_lots[["Scheme Name", "Purchase Date", "Days Held", "Tax Bucket", "Unsold Units", "Buy NAV (₹)", "Live NAV (₹)", "Cost Basis (₹)", "Market Value (₹)", "Unrealized Gain/Loss (₹)"]].style.format({
                    "Unsold Units": "{:.4f}",
                    "Buy NAV (₹)": "₹{:.4f}",
                    "Live NAV (₹)": "₹{:.4f}",
                    "Cost Basis (₹)": "₹{:,.0f}",
                    "Market Value (₹)": "₹{:,.0f}",
                    "Unrealized Gain/Loss (₹)": "₹{:,.0f}"
                }),
                use_container_width=True,
                hide_index=True
            )

with tab6:
    # --- OPTIONAL LOCAL JSON BACKUP / RESTORE (GOALS + SCHEMES/SIPs ONLY; NO CAS DATA) ---
    with st.expander("💾 Optional Local Backup: Save / Reload Your Setup (.json)", expanded=False):
        st.caption(
            "Because nothing is stored on a server, you can download your **Goals, % Allocations, and SIP/Step-Up list** "
            "as a `.json` file on your own device and re-upload it next time. "
            "CAS PDFs, units, transactions, and stock holdings are **not** included in this backup."
        )
        bk_c1, bk_c2 = st.columns(2)
        with bk_c1:
            backup_payload = clean_for_json({
                "version": 1,
                "goals": goals_data,
                "schemes": schemes_df.to_dict(orient="records") if not schemes_df.empty else []
            })
            st.download_button(
                label="⬇️ Download My Setup (.json)",
                data=json.dumps(backup_payload, indent=2),
                file_name="portfolio_goals_backup.json",
                mime="application/json",
                use_container_width=True
            )
        with bk_c2:
            uploaded_backup = st.file_uploader("Upload Saved Setup (.json)", type=["json"], key="guest_backup_upload")
            if uploaded_backup is not None and st.button("⬆️ Restore Setup into Session"):
                try:
                    raw_cfg = json.loads(uploaded_backup.read().decode("utf-8"))
                    if not isinstance(raw_cfg, dict):
                        st.error("Invalid backup file format.")
                    else:
                        if "goals" in raw_cfg:
                            save_goals(raw_cfg["goals"])
                        elif not any(k in raw_cfg for k in ["schemes", "version"]):
                            save_goals(raw_cfg)
                        if "schemes" in raw_cfg and isinstance(raw_cfg["schemes"], list):
                            save_schemes_df(normalize_schemes_df(raw_cfg["schemes"]))
                        st.success("✅ Setup restored into this browser session!")
                        time.sleep(0.8)
                        st.rerun()
                except Exception as e:
                    st.error(f"⚠️ Could not read backup JSON: {e}")

    st.subheader("🎯 Goal Command Center (Session Only)")
    st.write("Set **Target (Today's ₹)**, **Horizon (Years)**, and **Inflation (%)**. Everything stays inside this session unless downloaded as a `.json` backup above.")

    goals_list = [
        {
            "Goal Name": g_name,
            "Target (Today's ₹)": g_info["target"],
            "Horizon (Years)": g_info["horizon"],
            "Inflation (%)": g_info.get("inflation", 0.0),
            "External Savings (₹)": g_info.get("external_corpus", 0.0)
        }
        for g_name, g_info in goals_data.items()
    ]

    goals_df = pd.DataFrame(goals_list) if goals_list else pd.DataFrame(
        columns=["Goal Name", "Target (Today's ₹)", "Horizon (Years)", "Inflation (%)", "External Savings (₹)"]
    )

    edited_goals = st.data_editor(
        goals_df, num_rows="dynamic", use_container_width=True,
        column_config={
            "Goal Name": st.column_config.TextColumn("Goal Name", required=True),
            "Target (Today's ₹)": st.column_config.NumberColumn("Target (Today's ₹)", min_value=1, step=100000, required=True, format="₹%d"),
            "Horizon (Years)": st.column_config.NumberColumn("Horizon (Years)", min_value=1, max_value=50, step=1, required=True),
            "Inflation (%)": st.column_config.NumberColumn("Inflation (%)", min_value=0.0, max_value=25.0, step=0.5, default=6.0, format="%.1f%%"),
            "External Savings (₹)": st.column_config.NumberColumn("External Savings (₹)", min_value=0, step=10000, default=0, format="₹%d")
        }
    )

    if st.button("💾 Apply Goals (Session)"):
        new_goals = {}
        for _, row in edited_goals.iterrows():
            raw_name = row.get("Goal Name")
            if raw_name is None or pd.isna(raw_name):
                continue
            name = str(raw_name).strip()
            if not name or name.lower() == "none":
                continue
            raw_target = pd.to_numeric(row.get("Target (Today's ₹)"), errors="coerce")
            raw_horizon = pd.to_numeric(row.get("Horizon (Years)"), errors="coerce")
            if pd.isna(raw_target) or raw_target <= 0 or pd.isna(raw_horizon) or raw_horizon < 1:
                continue
            ext_val = pd.to_numeric(row.get("External Savings (₹)"), errors="coerce")
            inf_val = pd.to_numeric(row.get("Inflation (%)"), errors="coerce")
            new_goals[name] = {
                "target": float(raw_target),
                "horizon": int(raw_horizon),
                "inflation": float(inf_val) if pd.notna(inf_val) and inf_val >= 0 else 0.0,
                "external_corpus": float(ext_val) if pd.notna(ext_val) and ext_val > 0 else 0.0,
                "allocations": goals_data.get(name, {}).get("allocations", {}),
                "stock_allocations": goals_data.get(name, {}).get("stock_allocations", {})
            }
        save_goals(new_goals)
        st.success("✅ Goals updated in session memory!")
        st.rerun()

    st.divider()

    # --- CROSS-GOAL ALLOCATION AUDIT ---
    if goals_data:
        with st.expander("📋 Cross-Goal Allocation Audit (Prevent Over-Allocation > 100%)", expanded=True):
            st.caption("Audits allocations across all goals in this session. Click **Apply Allocations** inside a goal card below to refresh after changing percentages.")
            mf_audit_rows = []
            over_allocated_items = []

            if not df.empty:
                for _, row in df.iterrows():
                    code = str(row["Scheme Code"])
                    c_sum, s_sum = 0.0, 0.0
                    breakdown = []

                    for g_name, g_info in goals_data.items():
                        alloc = g_info.get("allocations", {}).get(code)
                        if alloc:
                            cp = float(alloc.get("corpus_pct", 0.0))
                            sp = float(alloc.get("sip_pct", 0.0))
                            c_sum += cp
                            s_sum += sp
                            if cp > 0 or sp > 0:
                                breakdown.append(f"{g_name} ({cp:.0f}% C / {sp:.0f}% S)")

                    if row["Current Value"] > 0 or row["Monthly SIP"] > 0 or c_sum > 0 or s_sum > 0:
                        has_sip = row["Monthly SIP"] > 0
                        is_over = (c_sum > 100.01) or (has_sip and s_sum > 100.01) or (not has_sip and s_sum > 100.01)
                        if is_over:
                            over_allocated_items.append(row["Scheme Name"])
                            status_str = "🚨 Over (>100%)"
                        elif abs(c_sum - 100.0) <= 0.01 and (not has_sip or abs(s_sum - 100.0) <= 0.01):
                            status_str = "✅ 100% Allocated"
                        else:
                            status_str = "🟡 Partial / Unallocated"

                        mf_audit_rows.append({
                            "Status": status_str,
                            "Mutual Fund": row["Scheme Name"],
                            "Monthly SIP (₹)": row["Monthly SIP"],
                            "Corpus Allocated": c_sum,
                            "Corpus Free": max(0.0, 100.0 - c_sum),
                            "SIP Allocated": s_sum if has_sip else 0.0,
                            "SIP Free": max(0.0, 100.0 - s_sum) if has_sip else 0.0,
                            "Goal Breakdown": ", ".join(breakdown) if breakdown else "—"
                        })

            stk_audit_rows = []
            all_tracked_stk_keys = set(stock_lookup.keys())
            for g_info in goals_data.values():
                all_tracked_stk_keys.update(g_info.get("stock_allocations", {}).keys())

            for s_key in sorted(all_tracked_stk_keys):
                stk_sum = 0.0
                stk_breakdown = []
                for g_name, g_info in goals_data.items():
                    sp = float(g_info.get("stock_allocations", {}).get(s_key, 0.0))
                    if sp > 0:
                        stk_sum += sp
                        stk_breakdown.append(f"{g_name} ({sp:.0f}%)")
                lbl = stock_lookup[s_key]["label"] if s_key in stock_lookup else s_key
                if stk_sum > 100.01:
                    over_allocated_items.append(lbl)
                    s_status = "🚨 Over (>100%)"
                elif abs(stk_sum - 100.0) <= 0.01:
                    s_status = "✅ 100% Allocated"
                else:
                    s_status = "🟡 Partial / Unallocated"
                stk_audit_rows.append({
                    "Status": s_status,
                    "Direct Equity": lbl,
                    "Allocated": stk_sum,
                    "Unallocated": max(0.0, 100.0 - stk_sum),
                    "Goal Breakdown": ", ".join(stk_breakdown) if stk_breakdown else "—"
                })

            if over_allocated_items:
                st.error(f"🚨 **Double-Counting Alert:** Total allocation exceeds **100%** for: **{', '.join(over_allocated_items)}**. Reduce percentages across goals so you don't overestimate projected wealth.")

            if mf_audit_rows:
                st.dataframe(
                    pd.DataFrame(mf_audit_rows).style.format({
                        "Monthly SIP (₹)": "₹{:,.0f}",
                        "Corpus Allocated": "{:.0f}%",
                        "Corpus Free": "{:.0f}%",
                        "SIP Allocated": "{:.0f}%",
                        "SIP Free": "{:.0f}%"
                    }),
                    use_container_width=True,
                    hide_index=True
                )
            elif not stk_audit_rows:
                st.info("Upload your MF CAS in Tab 1 or Direct Equities in Tab 4 to audit allocations.")

            if stk_audit_rows:
                st.markdown("**Direct Equity Cross-Goal Audit**")
                st.dataframe(
                    pd.DataFrame(stk_audit_rows).style.format({
                        "Allocated": "{:.0f}%",
                        "Unallocated": "{:.0f}%"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

        st.divider()
        st.subheader("📊 Goal Trajectories & Smart Adjustments")

        tg_c1, tg_c2 = st.columns(2)
        with tg_c1:
            use_cascade = st.toggle("🌊 Enable Smart SIP Cascading (Waterfall Method)", value=False)
        with tg_c2:
            apply_ltcg_haircut = st.toggle("🧾 Deduct Est. 12.5% LTCG Tax at Goal Maturity", value=False)

        if use_cascade:
            st.info("💡 **Waterfall Active:** Goals are sorted by shortest horizon. When a goal hits its inflation-adjusted target, its SIPs automatically spill over to supercharge the next goal.")
            ordered_goals = sorted(goals_data.items(), key=lambda x: x[1]["horizon"])
        else:
            ordered_goals = goals_data.items()

        master_cascade_stream = [0.0] * 601

        for g_name, g_info in ordered_goals:
            base_target = float(g_info["target"])
            horizon_yrs = int(g_info["horizon"])
            inf_pct = float(g_info.get("inflation", 0.0))
            effective_target = base_target * ((1.0 + inf_pct / 100.0) ** horizon_yrs)

            header_label = (
                f"🎯 {g_name} — Future Target: ₹{effective_target:,.0f} "
                f"(Today's ₹{base_target:,.0f} @ {inf_pct:.1f}% inf over {horizon_yrs} Yrs)"
                if inf_pct > 0 else
                f"🎯 {g_name} (Target: ₹{base_target:,.0f} in {horizon_yrs} Yrs)"
            )

            with st.expander(header_label, expanded=True):
                current_allocations = g_info.get("allocations", {})
                mapped_codes = list(current_allocations.keys())
                mapped_names = [code_to_name[c] for c in mapped_codes if c in code_to_name]

                updated_allocations = {
                    c: a for c, a in current_allocations.items() if c not in code_to_name
                }
                if name_to_code:
                    selected_names = st.multiselect(
                        f"Assign Mutual Funds to '{g_name}':",
                        options=list(name_to_code.keys()),
                        default=mapped_names,
                        key=f"ms_{g_name}"
                    )
                    selected_codes = [name_to_code[n] for n in selected_names]

                    if selected_codes:
                        st.write("**Fine-tune MF Allocations (Assign Corpus vs SIP independently):**")
                        for code in selected_codes:
                            fund_name = code_to_name[code]
                            default_alloc = current_allocations.get(code, {"corpus_pct": 100.0, "sip_pct": 100.0})

                            st.caption(f"**{fund_name}**")
                            c1, c2 = st.columns(2)
                            with c1:
                                c_pct = st.number_input("Existing Corpus %", min_value=0.0, max_value=100.0, value=float(default_alloc.get("corpus_pct", 100.0)), step=5.0, key=f"c_{g_name}_{code}")
                            with c2:
                                s_pct = st.number_input("Future SIP %", min_value=0.0, max_value=100.0, value=float(default_alloc.get("sip_pct", 100.0)), step=5.0, key=f"s_{g_name}_{code}")
                            updated_allocations[code] = {"corpus_pct": c_pct, "sip_pct": s_pct}
                else:
                    st.caption("📄 *Mutual Funds: Upload your Detailed MF CAS in Tab 1 (or add AMFI codes manually) to map funds to this goal.*")

                current_stock_allocs = g_info.get("stock_allocations", {})
                stk_label_to_key = {}
                stk_key_to_label = {}
                for s_key, s_meta in stock_lookup.items():
                    lbl = s_meta["label"]
                    stk_label_to_key[lbl] = s_key
                    stk_key_to_label[s_key] = lbl
                for s_key in current_stock_allocs.keys():
                    if s_key not in stk_key_to_label:
                        lbl = f"{s_key} (upload eCAS in Tab 4 to load value)"
                        stk_label_to_key[lbl] = s_key
                        stk_key_to_label[s_key] = lbl

                updated_stock_allocations = {}
                if stk_label_to_key:
                    mapped_stk_labels = [stk_key_to_label[k] for k in current_stock_allocs.keys() if k in stk_key_to_label]
                    selected_stk_labels = st.multiselect(
                        f"Assign Direct Equities (Stocks) to '{g_name}':",
                        options=list(stk_label_to_key.keys()),
                        default=mapped_stk_labels,
                        key=f"stk_ms_{g_name}"
                    )
                    selected_stk_keys = [stk_label_to_key[lbl] for lbl in selected_stk_labels]

                    if selected_stk_keys:
                        st.write("**Fine-tune Direct Equity Allocations:**")
                        for s_key in selected_stk_keys:
                            default_stk_pct = float(current_stock_allocs.get(s_key, 100.0))
                            s_pct_val = st.number_input(
                                f"{stk_key_to_label[s_key]} — Allocation %",
                                min_value=0.0,
                                max_value=100.0,
                                value=default_stk_pct,
                                step=5.0,
                                key=f"stk_pct_{g_name}_{s_key}"
                            )
                            updated_stock_allocations[s_key] = s_pct_val
                else:
                    st.caption("📈 *Direct Equities: Upload your CDSL eCAS or Broker CSV in Tab 4 to assign stocks to this goal.*")

                allocated_rates, allocated_weights, goal_assets = [], [], []
                goal_current_corpus = g_info.get("external_corpus", 0.0)
                goal_principal_invested = g_info.get("external_corpus", 0.0)
                goal_monthly_sip = 0.0

                if goal_current_corpus > 0:
                    goal_assets.append({"corpus": goal_current_corpus, "sip": 0.0, "step_up": 0.0})

                if not df.empty:
                    for code, allocs in updated_allocations.items():
                        matching_rows = df[df["Scheme Code"] == code]
                        if matching_rows.empty:
                            continue
                        fund_row = matching_rows.iloc[0]
                        c_weight = fund_row["Current Value"] * (allocs["corpus_pct"] / 100.0)
                        s_weight = fund_row["Monthly SIP"] * (allocs["sip_pct"] / 100.0)

                        goal_current_corpus += c_weight
                        goal_principal_invested += fund_row["Invested"] * (allocs["corpus_pct"] / 100.0)
                        goal_monthly_sip += s_weight

                        goal_assets.append({"corpus": c_weight, "sip": s_weight, "step_up": fund_row["Annual Step-Up (%)"]})

                        if pd.notna(fund_row["XIRR (%)"]) and c_weight > 0:
                            allocated_rates.append(fund_row["XIRR (%)"])
                            allocated_weights.append(c_weight)

                for s_key, stk_pct in updated_stock_allocations.items():
                    if s_key in stock_lookup:
                        stk_c_weight = stock_lookup[s_key]["current_val"] * (stk_pct / 100.0)
                        stk_inv_weight = stock_lookup[s_key]["invested"] * (stk_pct / 100.0)
                        goal_current_corpus += stk_c_weight
                        goal_principal_invested += stk_inv_weight
                        if stk_c_weight > 0:
                            goal_assets.append({"corpus": stk_c_weight, "sip": 0.0, "step_up": 0.0})

                if use_auto_xirr and sum(allocated_weights) > 0:
                    goal_rate = sum(r * w for r, w in zip(allocated_rates, allocated_weights)) / sum(allocated_weights)
                else:
                    goal_rate = active_engine_xirr

                col_metrics, col_chart = st.columns([1, 2.5])

                with col_metrics:
                    st.metric("Inflation-Adjusted Target", f"₹{effective_target:,.0f}", f"+₹{effective_target - base_target:,.0f} inflation" if inf_pct > 0 else "0% inflation")
                    st.metric("Total Allocated Corpus", f"₹{goal_current_corpus:,.0f}")
                    st.metric("Total Base SIP", f"₹{goal_monthly_sip:,.0f}/mo")
                    st.metric("Active Goal Rate", f"{goal_rate:.2f}%")
                    if g_info.get("external_corpus", 0.0) > 0:
                        st.metric("External Savings Added", f"₹{g_info['external_corpus']:,.0f}")

                    if updated_allocations != current_allocations or updated_stock_allocations != current_stock_allocs:
                        if st.button(f"💾 Apply '{g_name}' Allocations", key=f"save_{g_name}"):
                            goals_data[g_name]["allocations"] = updated_allocations
                            goals_data[g_name]["stock_allocations"] = updated_stock_allocations
                            save_goals(goals_data)
                            st.rerun()

                with col_chart:
                    has_stream = use_cascade and any(v > 0 for v in master_cascade_stream)
                    if goal_current_corpus > 0 or goal_monthly_sip > 0 or has_stream:
                        target_months = horizon_yrs * 12

                        if use_cascade:
                            proj_df, out_stream, m_hit, final_value, final_prin = calculate_cascade_projection(
                                goal_assets, effective_target, horizon_yrs, goal_current_corpus, goal_principal_invested, goal_rate, master_cascade_stream
                            )
                            master_cascade_stream = out_stream
                            if apply_ltcg_haircut:
                                proj_gains = max(0.0, final_value - final_prin)
                                est_goal_tax = max(0.0, proj_gains - 125000.0) * 0.125
                                eval_value = final_value - est_goal_tax
                            else:
                                eval_value = final_value
                            shortfall = effective_target - eval_value

                            if m_hit is not None and not apply_ltcg_haircut:
                                st.success(f"🎉 **Waterfall Magic:** Target achieved early at **Year {m_hit / 12.0:.1f}**! SIPs safely redirected to next goals.")
                            elif shortfall > 0:
                                st.error(f"⚠ Projected Shortfall ({'Post-Tax, ' if apply_ltcg_haircut else ''}with Waterfall): **₹{shortfall:,.0f}**")
                            else:
                                st.success(f"✅ Projected Surplus{' (Post-Tax)' if apply_ltcg_haircut else ''}: **₹{abs(shortfall):,.0f}**")
                        else:
                            proj_df = calculate_stepup_projection(goal_assets, horizon_yrs, goal_principal_invested, goal_rate)
                            final_value = proj_df["Projected Value"].iloc[-1]
                            final_prin = proj_df["Invested Amount"].iloc[-1]
                            if apply_ltcg_haircut:
                                proj_gains = max(0.0, final_value - final_prin)
                                est_goal_tax = max(0.0, proj_gains - 125000.0) * 0.125
                                eval_value = final_value - est_goal_tax
                            else:
                                eval_value = final_value
                            shortfall = effective_target - eval_value

                            if shortfall > 0:
                                st.error(f"⚠ Projected Shortfall{' (Post-Tax)' if apply_ltcg_haircut else ''}: **₹{shortfall:,.0f}**")
                                suggestion_text = f"💡 **Smart Adjustments to hit ₹{effective_target:,.0f} (at {goal_rate:.2f}% XIRR):**\n"

                                r_m = goal_rate / 1200.0
                                req_sip = (shortfall * r_m) / (((1 + r_m) ** target_months - 1) * (1 + r_m)) if r_m > 0 else shortfall / target_months
                                if req_sip > 0:
                                    suggestion_text += f"\n💰 **Option A:** Add a FLAT top-up to your allocations of **₹{req_sip:,.0f}/month**."

                                req_months = solve_months(goal_assets, base_target, goal_rate, inflation_pct=inf_pct)
                                if req_months is not None and req_months > target_months:
                                    suggestion_text += f"\n\n⏳ **Option B:** Extend timeline to **{req_months / 12.0:.1f} years** (accounting for {inf_pct:.1f}% inflation)."

                                req_xirr = solve_rate(goal_assets, effective_target, target_months)
                                if req_xirr is not None and req_xirr > goal_rate:
                                    suggestion_text += f"\n\n📈 **Option C:** Achieve a higher return of **{req_xirr:.1f}% XIRR**."
                                st.info(suggestion_text)
                            else:
                                st.success(f"✅ Projected Surplus{' (Post-Tax)' if apply_ltcg_haircut else ''}: **₹{abs(shortfall):,.0f}**")

                        fig_goal = go.Figure()
                        fig_goal.add_trace(go.Scatter(x=proj_df["Year"], y=proj_df["Projected Value"], mode="lines", name="Projected Growth (Pre-Tax)", line=dict(color="#00ff99", width=3)))
                        fig_goal.add_trace(go.Scatter(x=proj_df["Year"], y=proj_df["Invested Amount"], mode="lines", name="Principal Invested", line=dict(color="#ff6666", width=2, dash="dash")))
                        fig_goal.add_hline(y=effective_target, line_dash="dash", line_color="white", annotation_text=f"Future Target (₹{effective_target:,.0f})", annotation_position="top left")
                        fig_goal.update_layout(hovermode="x unified", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=20, b=0), height=300)
                        fig_goal.update_yaxes(gridcolor="rgba(255,255,255,0.1)")
                        st.plotly_chart(fig_goal, use_container_width=True)
                    else:
                        st.info("Upload your MF CAS in Tab 1 or Direct Equities in Tab 4 (or assign funds with active SIPs) to view this goal's trajectory.")
    else:
        st.info("Add a goal in the table above (or restore a saved `.json` backup) to unlock allocations, Waterfall cascading, cross-goal auditing, and shortfall recommendations.")
