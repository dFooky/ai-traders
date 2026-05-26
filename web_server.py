"""
Web 可视化服务：FastAPI 后端
"""
import sys
import os
sys.path.append(os.path.dirname(__file__))

import json
import numpy as np
import pandas as pd
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from utils.config import config
from utils.logger import get_logger
from utils.data_loader import prepare_data, fetch_stock_news
from utils.llm_integrator import LLMIntegrator
from utils.ensemble import EnsembleVoter
from models.lstm_expert import LSTMExpert
from models.online_expert import OnlineExpert, online_train_loop

logger = get_logger('web')


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Web 服务启动")
    yield
    logger.info("Web 服务关闭")


app = FastAPI(title="AI 多专家量化交易系统", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


# ─── 辅助函数 ─────────────────────────────────────────────

def _df_to_chart_data(df):
    """将 DataFrame 转换为 ECharts K 线图所需格式"""
    records = []
    for idx, row in df.iterrows():
        date_str = idx.strftime('%Y-%m-%d') if hasattr(idx, 'strftime') else str(idx)
        item = {
            'date': date_str,
            'open': round(float(row['open']), 2),
            'close': round(float(row['close']), 2),
            'high': round(float(row['high']), 2),
            'low': round(float(row['low']), 2),
            'volume': int(row.get('volume', 0)),
            'amount': float(row.get('amount', 0)),
        }
        for col in ['ma5', 'ma10', 'ma20', 'rsi', 'macd', 'macd_signal',
                     'kdj_k', 'kdj_d', 'wr', 'bollinger_upper', 'bollinger_mid',
                     'bollinger_lower', 'pct_change', 'return_1d']:
            if col in df.columns:
                val = row[col]
                item[col] = round(float(val), 4) if not (pd.isna(val) or np.isnan(val)) else None
        records.append(item)
    return records


def _get_feature_cols():
    return config.get('features.lstm_features', [
        'open', 'high', 'low', 'close', 'volume', 'amount',
        'ma5', 'ma10', 'ma20', 'volatility_5', 'rsi',
        'macd', 'macd_signal', 'volume_ratio', 'price_position',
        'return_1d', 'return_5d', 'bollinger_upper', 'bollinger_lower',
        'bollinger_width', 'atr', 'atr_pct', 'obv', 'kdj_k', 'kdj_d', 'wr'
    ])


def _get_online_features():
    return config.get('features.online_features', [
        'return_1d', 'volatility_5', 'rsi', 'volume_ratio',
        'price_position', 'pct_change', 'wr', 'atr_pct'
    ])


# ─── API 端点 ─────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    template_path = os.path.join(os.path.dirname(__file__), 'templates', 'index.html')
    with open(template_path, 'r', encoding='utf-8') as f:
        return f.read()


@app.get("/api/stock/data")
async def get_stock_data(
    symbol: str = Query(default=None),
    start_date: str = Query(default=None),
    end_date: str = Query(default=None)
):
    """获取股票 K 线和技术指标数据"""
    symbol = symbol or config['stock']['symbol']
    start = start_date or config['data']['start_date']
    end = end_date or datetime.now().strftime('%Y-%m-%d')

    try:
        df = prepare_data(symbol=symbol, start_date=start, end_date=end, cache_first=True)
        if df is None or len(df) == 0:
            raise HTTPException(status_code=404, detail=f"无法获取股票 {symbol} 的数据")

        chart_data = _df_to_chart_data(df)
        last = chart_data[-1]
        return {
            'symbol': symbol,
            'count': len(chart_data),
            'start_date': chart_data[0]['date'],
            'end_date': last['date'],
            'last_price': last['close'],
            'last_pct_change': last.get('pct_change', 0),
            'data': chart_data,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"数据获取失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict")
async def run_predict(
    symbol: str = Query(default=None),
    start_date: str = Query(default=None),
    end_date: str = Query(default=None)
):
    """运行 AI 预测"""
    symbol = symbol or config['stock']['symbol']
    start = start_date or config['data']['start_date']
    end = end_date or datetime.now().strftime('%Y-%m-%d')

    try:
        df = prepare_data(symbol=symbol, start_date=start, end_date=end, cache_first=True)
        if df is None or len(df) < 60:
            raise HTTPException(status_code=400, detail="数据不足，至少需要 60 条记录")

        feature_cols = _get_feature_cols()
        online_features = _get_online_features()

        # LSTM 专家
        lstm_expert = LSTMExpert(input_size=len(feature_cols))
        lstm_metrics = lstm_expert.train(df, feature_cols, verbose=False)
        lstm_prob, lstm_conf = lstm_expert.predict(df, feature_cols)

        # 在线学习专家
        online_expert = online_train_loop(df, online_features)
        online_metrics = online_expert.get_metrics()
        latest_row = df.iloc[-1]
        latest_features = {col: float(latest_row[col]) for col in online_features}
        online_prob, online_conf, _ = online_expert.predict_one(latest_features)

        # 情绪分析
        integrator = LLMIntegrator()
        news_list = fetch_stock_news(symbol)
        sentiment_result = integrator.mock_analyze(df, news_list=news_list, stock_name=symbol)

        # 集成投票
        voter = EnsembleVoter()
        result = voter.vote(
            lstm_prob=lstm_prob, lstm_conf=lstm_conf,
            online_prob=online_prob, online_conf=online_conf,
            sentiment_score=sentiment_result['sentiment_score'],
            risk_level=sentiment_result['risk_level']
        )

        return {
            'symbol': symbol,
            'timestamp': datetime.now().isoformat(),
            'prediction': {
                'final_probability': result['final_probability'],
                'signal': result['signal'],
                'overall_confidence': result['overall_confidence'],
            },
            'experts': {
                'lstm': {
                    'probability': round(lstm_prob, 4),
                    'confidence': round(lstm_conf, 4),
                    'contribution': result['lstm_contribution'],
                    'metrics': lstm_metrics,
                },
                'online': {
                    'probability': round(online_prob, 4),
                    'confidence': round(online_conf, 4),
                    'contribution': result['online_contribution'],
                    'metrics': online_metrics,
                },
            },
            'sentiment': {
                'score': sentiment_result['sentiment_score'],
                'label': sentiment_result['sentiment_label'],
                'risk_level': sentiment_result['risk_level'],
                'summary': sentiment_result['summary'],
                'effect': result['sentiment_effect'],
            },
            'details': result['details'],
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"预测失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/backtest")
async def run_backtest(
    symbol: str = Query(default=None),
    start_date: str = Query(default=None),
    end_date: str = Query(default=None)
):
    """运行回测"""
    from utils.backtest import Backtester
    from utils.risk_manager import RiskManager

    symbol = symbol or config['stock']['symbol']
    start = start_date or config['data']['start_date']
    end = end_date or datetime.now().strftime('%Y-%m-%d')

    try:
        df = prepare_data(symbol=symbol, start_date=start, end_date=end, cache_first=True)
        if df is None or len(df) < 60:
            raise HTTPException(status_code=400, detail="数据不足")

        feature_cols = _get_feature_cols()
        online_features = _get_online_features()

        # 70/30 分割
        split_idx = int(len(df) * 0.7)
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()

        # LSTM
        lstm_expert = LSTMExpert(input_size=len(feature_cols))
        lstm_expert.train(train_df, feature_cols, verbose=False)

        # 在线学习
        online_expert = OnlineExpert(online_features)
        for i in range(len(train_df)):
            row = train_df.iloc[i]
            feats = {col: float(row[col]) for col in online_features}
            label = int(row['label'])
            online_expert.learn_one(feats, label)

        integrator = LLMIntegrator()
        voter = EnsembleVoter()
        rm = RiskManager()
        bt = Backtester(risk_manager=rm)

        full_df = pd.concat([train_df, test_df])

        for i in range(len(test_df)):
            row = test_df.iloc[i]
            date = row.name if hasattr(row, 'name') else test_df.index[i]
            price = row['close']
            online_feats = {col: float(row[col]) for col in online_features}

            lstm_prob, lstm_conf = lstm_expert.predict(
                full_df[full_df.index <= date], feature_cols
            )
            online_prob, online_conf, _ = online_expert.predict_one(online_feats)
            sentiment_result = integrator.mock_analyze(
                full_df[full_df.index <= date]
            )

            result = voter.vote(
                lstm_prob=lstm_prob, lstm_conf=lstm_conf,
                online_prob=online_prob, online_conf=online_conf,
                sentiment_score=sentiment_result['sentiment_score'],
                risk_level=sentiment_result['risk_level']
            )

            bt.execute_signal(
                date=date, price=price,
                signal=result['signal'],
                probability=result['final_probability'],
                confidence=result['overall_confidence']
            )
            actual_label = int(row['label'])
            online_expert.learn_one(online_feats, actual_label)

        metrics = bt.get_metrics()

        # 权益曲线数据
        equity_data = []
        for e in bt.equity_curve:
            d = e['date']
            date_str = d.strftime('%Y-%m-%d') if hasattr(d, 'strftime') else str(d)
            equity_data.append({
                'date': date_str,
                'equity': round(e['equity'], 2),
                'action': e['action'],
            })

        # 计算回撤序列
        peak = bt.initial_capital
        for item in equity_data:
            if item['equity'] > peak:
                peak = item['equity']
            item['drawdown'] = round((peak - item['equity']) / peak * 100, 2) if peak > 0 else 0

        return {
            'symbol': symbol,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
            'equity_curve': equity_data,
            'trades': [
                {**t, 'pnl_pct': round(t['pnl_pct'] * 100, 2)}
                for t in bt.trades
            ],
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"回测失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/config")
async def get_config():
    """获取当前配置（部分字段）"""
    return {
        'symbol': config['stock']['symbol'],
        'market': config['stock'].get('market', 'A'),
        'start_date': config['data']['start_date'],
        'end_date': config['data']['end_date'],
        'initial_capital': config.get('backtest.initial_capital', 100000),
    }


@app.put("/api/config")
async def update_config(payload: dict):
    """更新配置中的股票代码等"""
    if 'symbol' in payload:
        config._data['stock']['symbol'] = str(payload['symbol'])
    if 'market' in payload:
        config._data['stock']['market'] = str(payload['market'])
    if 'start_date' in payload:
        config._data['data']['start_date'] = str(payload['start_date'])
    if 'end_date' in payload:
        config._data['data']['end_date'] = str(payload['end_date'])
    return {'status': 'ok', 'symbol': config['stock']['symbol']}


if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
