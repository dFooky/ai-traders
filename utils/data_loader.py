"""
数据获取模块：获取A股行情数据
"""
import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime
import os

from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

def fetch_stock_data(symbol, start_date, end_date):
    """获取A股日线数据"""
    try:
        df = ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=start_date.replace('-', ''),
            end_date=end_date.replace('-', ''),
            adjust="qfq"
        )
        
        df = df.rename(columns={
            '日期': 'date',
            '开盘': 'open',
            '收盘': 'close',
            '最高': 'high',
            '最低': 'low',
            '成交量': 'volume',
            '成交额': 'amount',
            '涨跌幅': 'pct_change'
        })
        
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')
        df = df.sort_index()
        
        logger.info(f"成功获取 {symbol} 数据，共 {len(df)} 条")
        return df

    except Exception as e:
        logger.error(f"akshare 获取失败: {e}")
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
    """完整的数据准备流程"""
    if symbol is None:
        symbol = config['stock']['symbol']
    if start_date is None:
        start_date = config['data']['start_date']
    if end_date is None:
        end_date = config['data']['end_date']

    df = fetch_stock_data(symbol, start_date, end_date)

    if df is None:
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