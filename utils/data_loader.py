"""
数据获取模块：获取A股行情数据

解决两个问题：
1. 东方财富 API 拒绝非浏览器 User-Agent（如 python-requests/x.x）
2. 系统代理仅通过 Windows 注册表配置，但 NO_PROXY 环境变量被设置后，
   urllib 不会回退读取注册表代理，导致请求变直连后被 API 断开。
"""
import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime
import os

import requests as _requests

from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

# ── 补丁 1: 修复代理检测 ────────────────────────────────────────
# requests 通过 urllib.request.getproxies() 获取代理配置。该函数优先
# 检查环境变量，仅当环境变量为空时才读取 Windows 注册表。如果用户仅
# 设置了 NO_PROXY（而没有 HTTP_PROXY），getproxies 会认为代理配置只有
# 绕过列表而无实际代理地址，从而忽略注册表中的系统代理。
# 解决方式：清除孤立的 NO_PROXY，让 getproxies 正常回退到注册表。

import sys as _sys
_no_proxy_key = ""
for _k in ("no_proxy", "NO_PROXY"):
    if _k in os.environ:
        _no_proxy_key = _k
        break
_proxy_from_registry = False
if _no_proxy_key:
    _has_explicit_proxy = any(
        os.environ.get(v) for v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
    )
    if not _has_explicit_proxy:
        del os.environ[_no_proxy_key]
        _proxy_from_registry = True

if _sys.platform == "win32" and not _proxy_from_registry:
    _has_explicit_proxy = any(
        os.environ.get(v) for v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
    )
    if not _has_explicit_proxy:
        try:
            import winreg as _winreg
            _key = _winreg.OpenKey(
                _winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
            )
            _proxy_enable, _ = _winreg.QueryValueEx(_key, "ProxyEnable")
            _proxy_server, _ = _winreg.QueryValueEx(_key, "ProxyServer")
            _winreg.CloseKey(_key)
            if _proxy_enable and _proxy_server:
                _proxy_url = f"http://{_proxy_server}"
                for _var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                    if _var not in os.environ:
                        os.environ[_var] = _proxy_url
                logger.debug(f"已从注册表读取系统代理: {_proxy_url}")
                _proxy_from_registry = True
        except Exception:
            pass


# ── 补丁 2: 浏览器 User-Agent ────────────────────────────────────
_original_session_init = _requests.Session.__init__
_patched_applied = False


def _patch_requests_ua():
    global _patched_applied
    if _patched_applied:
        return
    _patched_applied = True

    def _patched_init(self, *args, **kwargs):
        _original_session_init(self, *args, **kwargs)
        self.headers["User-Agent"] = _BROWSER_UA
    _requests.Session.__init__ = _patched_init


_patch_requests_ua()

def _symbol_to_tx(symbol):
    """将东方财富格式 stock code 转换为腾讯 API 格式 (sz000001/sh600000)"""
    if symbol.startswith(('sz', 'sh', 'bj')):
        return symbol
    code = symbol.zfill(6)
    if code.startswith(('0', '3', '8', '4')):
        return f'sz{code}'
    if code.startswith(('6', '9')):
        return f'sh{code}'
    return f'sz{code}'


def _fetch_from_eastmoney(symbol, start_date, end_date):
    """从东方财富获取 A 股日线数据（主源，字段最全）"""
    df = ak.stock_zh_a_hist(
        symbol=symbol,
        period="daily",
        start_date=start_date.replace('-', ''),
        end_date=end_date.replace('-', ''),
        adjust="qfq"
    )
    if df is None or len(df) == 0:
        return None

    column_map = {
        '日期': 'date', '开盘': 'open', '收盘': 'close',
        '最高': 'high', '最低': 'low', '成交量': 'volume',
        '成交额': 'amount', '涨跌幅': 'pct_change'
    }
    available = {k: v for k, v in column_map.items() if k in df.columns}
    missing = set(column_map.values()) - set(available.values())
    if missing:
        logger.error(f"东方财富 API 返回数据缺少关键字段: {missing}. 实际列: {list(df.columns)}")
        return None
    return df.rename(columns=available)


def _fetch_from_tencent(symbol, start_date, end_date):
    """从腾讯 API 获取 A 股日线数据（备源，无成交量字段）"""
    tx_symbol = _symbol_to_tx(symbol)
    df = ak.stock_zh_a_hist_tx(
        symbol=tx_symbol,
        start_date=start_date.replace('-', ''),
        end_date=end_date.replace('-', ''),
        adjust="qfq",
        timeout=15
    )
    if df is None or len(df) == 0:
        return None

    col_map = {'date': 'date', 'open': 'open', 'close': 'close',
               'high': 'high', 'low': 'low', 'amount': 'amount'}
    available = {k: v for k, v in col_map.items() if k in df.columns}
    df = df.rename(columns=available)
    if 'volume' not in df.columns:
        df['volume'] = (df['amount'] / df['close']).fillna(0).astype(int)
    if 'pct_change' not in df.columns:
        df['pct_change'] = df['close'].pct_change().fillna(0) * 100
    return df


def _fetch_from_tencent_hk(symbol, start_date, end_date):
    """从腾讯 API 获取港股日线数据"""
    import requests as _req
    code = symbol.zfill(5)
    url = "http://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    params = {
        "param": f"hk{code},day,{start_date},,500,qfq"
    }
    sess = _req.Session()
    sess.headers["User-Agent"] = _BROWSER_UA
    resp = sess.get(url, params=params, timeout=15)
    data = resp.json()
    if data.get("code") != 0:
        return None

    raw = data["data"][f"hk{code}"].get("day") or data["data"][f"hk{code}"].get("qfqday")
    if not raw:
        return None

    records = []
    for r in raw:
        if len(r) >= 6:
            records.append({
                "date": r[0],
                "open": float(r[1]), "close": float(r[2]),
                "high": float(r[3]), "low": float(r[4]),
                "volume": float(r[5])
            })
    if not records:
        return None

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df["pct_change"] = df["close"].pct_change().fillna(0) * 100
    df["amount"] = df["volume"] * ((df["high"] + df["low"] + df["close"]) / 3)
    return df


def _is_hk_symbol(symbol):
    """判断是否为港股代码（5位数字，或带 hk 前缀）"""
    s = symbol.replace('.HK', '').replace('.hk', '')
    return s.startswith('hk') or (s.isdigit() and len(s) <= 5)


def fetch_stock_data(symbol, start_date, end_date):
    """获取日线数据，自动识别 A 股/港股并切换数据源"""
    if _is_hk_symbol(symbol):
        try:
            df = _fetch_from_tencent_hk(symbol, start_date, end_date)
            if df is not None and len(df) > 0:
                logger.info(f"成功获取 {symbol} 数据 [Tencent-HK]，共 {len(df)} 条")
                return df
        except Exception as e:
            logger.warning(f"腾讯港股数据源失败: {e}")
        logger.error("港股数据获取失败")
        return None

    for label, fetcher in (("Eastmoney", _fetch_from_eastmoney),
                           ("Tencent", _fetch_from_tencent)):
        try:
            df = fetcher(symbol, start_date, end_date)
            if df is not None and len(df) > 0:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
                df = df.sort_index()
                logger.info(f"成功获取 {symbol} 数据 [{label}]，共 {len(df)} 条")
                return df
        except Exception as e:
            logger.warning(f"{label} 数据源失败: {e}")

    logger.error("所有数据源均获取失败")
    return None

def add_technical_indicators(df):
    """添加技术指标"""
    df = df.copy()
    
    df['ma5'] = df['close'].rolling(5).mean()
    df['ma10'] = df['close'].rolling(10).mean()
    df['ma20'] = df['close'].rolling(20).mean()
    
    df['volatility_5'] = df['close'].pct_change().rolling(5).std()
    df['volatility_20'] = df['close'].pct_change().rolling(20).std()
    
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))
    
    ema12 = df['close'].ewm(span=12).mean()
    ema26 = df['close'].ewm(span=26).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    
    df['volume_ma5'] = df['volume'].rolling(5).mean()
    df['volume_ratio'] = df['volume'] / (df['volume_ma5'] + 1)
    
    df['price_position'] = (df['close'] - df['low'].rolling(20).min()) / \
                           (df['high'].rolling(20).max() - df['low'].rolling(20).min() + 1e-10)
    
    df['return_1d'] = df['close'].pct_change(1)
    df['return_5d'] = df['close'].pct_change(5)

    # Bollinger Bands (20-period, 2 std)
    df['bollinger_mid'] = df['close'].rolling(20).mean()
    bb_std = df['close'].rolling(20).std()
    df['bollinger_upper'] = df['bollinger_mid'] + 2 * bb_std
    df['bollinger_lower'] = df['bollinger_mid'] - 2 * bb_std
    df['bollinger_width'] = (df['bollinger_upper'] - df['bollinger_lower']) / (df['bollinger_mid'] + 1e-10)

    # ATR (Average True Range, 14-period)
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    df['atr_pct'] = df['atr'] / (df['close'] + 1e-10)

    # OBV (On-Balance Volume)
    direction = ((df['close'] > df['close'].shift(1)).astype(int) * 2 - 1)
    df['obv'] = (df['volume'] * direction).cumsum()

    # KDJ
    low_9 = df['low'].rolling(9).min()
    high_9 = df['high'].rolling(9).max()
    rsv = (df['close'] - low_9) / (high_9 - low_9 + 1e-10) * 100
    df['kdj_k'] = rsv.ewm(com=2).mean()
    df['kdj_d'] = df['kdj_k'].ewm(com=2).mean()

    # Williams %R (14-period)
    high_14 = df['high'].rolling(14).max()
    low_14 = df['low'].rolling(14).min()
    df['wr'] = (high_14 - df['close']) / (high_14 - low_14 + 1e-10) * -100

    return df

def create_label(df, horizon=1):
    """创建预测标签"""
    df = df.copy()
    df['future_return'] = df['close'].shift(-horizon) / df['close'] - 1
    df['label'] = (df['future_return'] > 0).astype(int)
    return df

def validate_data(df):
    """数据质量校验"""
    zero_vol = (df['volume'] <= 0).sum()
    if zero_vol > 0:
        logger.warning(f"发现 {zero_vol} 条零成交量记录")

    nan_pct = df.isnull().sum() / len(df)
    high_nan = nan_pct[nan_pct > 0.1]
    if len(high_nan) > 0:
        logger.warning(f"高缺失率列: {high_nan.to_dict()}")

    for col in ['close', 'volume']:
        if col in df.columns:
            mean, std = df[col].mean(), df[col].std()
            outliers = (abs(df[col] - mean) > 5 * std).sum()
            if outliers > 0:
                logger.warning(f"{col}: {outliers} 个异常值")

    if not df.index.is_monotonic_increasing:
        logger.warning("日期索引非单调递增，正在排序")
        df = df.sort_index()

    return df

def prepare_data(symbol=None, start_date=None, end_date=None):
    """完整的数据准备流程，网络获取失败时自动回退到本地缓存"""
    if symbol is None:
        symbol = config['stock']['symbol']
    if start_date is None:
        start_date = config['data']['start_date']
    if end_date is None:
        end_date = config['data']['end_date']

    df = fetch_stock_data(symbol, start_date, end_date)

    if df is None:
        cache_path = f'data/{symbol}_processed.csv'
        if os.path.exists(cache_path):
            logger.warning(f"网络获取失败，回退到本地缓存: {cache_path}")
            try:
                cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                if cached is not None and len(cached) > 0:
                    logger.info(f"从缓存加载了 {len(cached)} 条数据")
                    base_cols = {'open', 'high', 'low', 'close', 'volume', 'amount'}
                    if base_cols.issubset(cached.columns):
                        logger.info("从缓存基础列重新计算技术指标...")
                        df = add_technical_indicators(cached)
                        df = create_label(df, horizon=config['data']['predict_horizon'])
                        df = validate_data(df)
                        df = df.dropna()
                    else:
                        logger.warning("缓存缺少基础OHLCV列，直接使用缓存数据")
                        df = cached
                    return df
            except Exception as e:
                logger.error(f"缓存加载失败: {e}")

        logger.error("数据获取失败，请检查股票代码或网络连接")
        return None

    df = add_technical_indicators(df)
    df = create_label(df, horizon=config['data']['predict_horizon'])
    df = validate_data(df)
    df = df.dropna()

    os.makedirs('data', exist_ok=True)
    df.to_csv(f'data/{symbol}_processed.csv')
    logger.info(f"数据已保存至 data/{symbol}_processed.csv")

    return df

def fetch_stock_news(symbol, max_items=20):
    """从东方财富网获取个股新闻"""
    try:
        news_df = ak.stock_news_em(symbol=symbol)
        if news_df is not None and len(news_df) > 0:
            news_list = []
            for _, row in news_df.head(max_items).iterrows():
                news_list.append({
                    "title": row.get("新闻标题", ""),
                    "content": row.get("新闻内容", "")[:500],
                    "source": row.get("文章来源", ""),
                    "time": row.get("发布时间", ""),
                    "url": row.get("新闻链接", ""),
                })
            logger.info(f"成功获取 {symbol} 新闻 {len(news_list)} 条")
            return news_list
    except Exception as e:
        logger.error(f"新闻获取失败: {e}")
    return []

if __name__ == '__main__':
    df = prepare_data()
    if df is not None:
        logger.info(f"\n{df.head()}")
        logger.info(f"\n标签分布:\n{df['label'].value_counts()}")