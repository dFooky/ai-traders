"""
主入口：AI 多专家量化交易系统
"""
import sys
import os
sys.path.append(os.path.dirname(__file__))

import argparse
import json
import numpy as np
import pandas as pd
from datetime import datetime

from utils.config import config
from utils.logger import get_logger
from utils.data_loader import prepare_data, fetch_stock_news
from utils.llm_integrator import LLMIntegrator
from utils.ensemble import EnsembleVoter
from models.lstm_expert import LSTMExpert
from models.online_expert import OnlineExpert, online_train_loop

logger = get_logger('main')


def run_prediction_mode(df, feature_cols, online_features, symbol):
    """运行单次预测模式"""
    logger.info("=" * 60)
    logger.info("  AI 多专家量化交易系统 — 预测模式")
    logger.info("=" * 60)

    lstm_expert = LSTMExpert(input_size=len(feature_cols))
    lstm_metrics = lstm_expert.train(df, feature_cols)
    lstm_prob, lstm_conf = lstm_expert.predict(df, feature_cols)
    logger.info(f"LSTM 预测: 上涨概率 {lstm_prob:.2%}, 置信度 {lstm_conf:.2%}")

    online_expert = online_train_loop(df, online_features)
    online_metrics = online_expert.get_metrics()
    logger.info(f"在线专家: 准确率 {online_metrics['accuracy']:.2%}")

    latest_row = df.iloc[-1]
    latest_features = {col: float(latest_row[col]) for col in online_features}
    online_prob, online_conf, _ = online_expert.predict_one(latest_features)
    logger.info(f"在线预测: 上涨概率 {online_prob:.2%}, 置信度 {online_conf:.2%}")

    integrator = LLMIntegrator()
    sentiment_result = integrator.mock_analyze(df)
    logger.info(f"市场情绪: {sentiment_result['sentiment_label']}, 分数: {sentiment_result['sentiment_score']}")

    voter = EnsembleVoter()
    result = voter.vote(
        lstm_prob=lstm_prob,
        lstm_conf=lstm_conf,
        online_prob=online_prob,
        online_conf=online_conf,
        sentiment_score=sentiment_result['sentiment_score'],
        risk_level=sentiment_result['risk_level']
    )

    logger.info("\n" + "=" * 60)
    logger.info("  最终决策")
    logger.info("=" * 60)
    logger.info(f"""
    预测结果:
      最终上涨概率: {result['final_probability']:.2%}
      交易信号:     {result['signal']}
      整体置信度:   {result['overall_confidence']:.2%}

    专家贡献:
      LSTM 贡献:    {result['lstm_contribution']:.2%}
      在线模型贡献: {result['online_contribution']:.2%}

    市场情境:
      情绪分数:     {sentiment_result['sentiment_score']}
      情绪调整:     {result['sentiment_effect']}

    大模型总结: {sentiment_result['summary']}
    """)

    result['timestamp'] = datetime.now().isoformat()
    result['symbol'] = symbol
    result['sentiment'] = sentiment_result

    os.makedirs('data', exist_ok=True)
    filename = f"data/{symbol}_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    logger.info(f"结果已保存至 {filename}")
    return result


def run_backtest_mode(df, feature_cols, online_features, symbol, start_date, end_date):
    """运行回测模式"""
    from utils.backtest import Backtester
    from utils.risk_manager import RiskManager

    logger.info("=" * 60)
    logger.info("  AI 多专家量化交易系统 — 回测模式")
    logger.info("=" * 60)

    if start_date:
        train_df = df[df.index < start_date].copy()
        test_df = df[(df.index >= start_date) & (df.index <= end_date)].copy()
        if len(train_df) < 60:
            logger.warning(f"回测起始日期之前数据不足({len(train_df)}条)，回退到 70/30 分割")
            split_idx = int(len(df) * 0.7)
            train_df = df.iloc[:split_idx].copy()
            test_df = df.iloc[split_idx:].copy()
    else:
        split_idx = int(len(df) * 0.7)
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()

    logger.info(f"训练数据: {len(train_df)} 条 | 回测数据: {len(test_df)} 条")

    lstm_expert = LSTMExpert(input_size=len(feature_cols))
    lstm_metrics = lstm_expert.train(train_df, feature_cols, verbose=False)
    logger.info(f"LSTM 训练完成 — Acc: {lstm_metrics['accuracy']:.4f}, F1: {lstm_metrics['f1']:.4f}")

    full_df = pd.concat([train_df, test_df])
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

    logger.info(f"开始逐日回测 ({len(test_df)} 天)...")

    for i in range(len(test_df)):
        row = test_df.iloc[i]
        date = row.name if hasattr(row, 'name') else test_df.index[i]
        price = row['close']
        feats_list = list(feature_cols)
        online_feats = {col: float(row[col]) for col in online_features}

        lstm_prob, lstm_conf = lstm_expert.predict(
            full_df[full_df.index <= date], feature_cols
        )

        online_prob, online_conf, _ = online_expert.predict_one(online_feats)

        sentiment_result = integrator.mock_analyze(
            full_df[full_df.index <= date]
        )

        result = voter.vote(
            lstm_prob=lstm_prob,
            lstm_conf=lstm_conf,
            online_prob=online_prob,
            online_conf=online_conf,
            sentiment_score=sentiment_result['sentiment_score'],
            risk_level=sentiment_result['risk_level']
        )

        bt.execute_signal(
            date=date,
            price=price,
            signal=result['signal'],
            probability=result['final_probability'],
            confidence=result['overall_confidence']
        )

        actual_label = int(row['label'])
        online_expert.learn_one(online_feats, actual_label)

        if (i + 1) % 50 == 0:
            equity = bt.equity_curve[-1]['equity'] if bt.equity_curve else bt.initial_capital
            ret = (equity - bt.initial_capital) / bt.initial_capital
            logger.info(f"  进度 {i+1}/{len(test_df)} | {date} | 权益={equity:.0f} | 收益={ret:.2%}")

    metrics = bt.get_metrics()
    logger.info("\n" + "=" * 60)
    logger.info("  回测结果")
    logger.info("=" * 60)
    logger.info(f"""
    初始资金:   {metrics['initial_capital']:,.0f}
    最终权益:   {metrics['final_equity']:,.0f}
    总收益率:   {metrics['total_return']:.2%}
    年化收益:   {metrics['annualized_return']:.2%}
    夏普比率:   {metrics['sharpe_ratio']:.2f}
    最大回撤:   {metrics['max_drawdown']:.2%}
    交易次数:   {metrics['total_trades']}
    胜率:       {metrics['win_rate']:.2%}
    盈亏比:     {'inf' if metrics['profit_factor'] == float('inf') else str(round(metrics['profit_factor'], 2))}
    """)

    bt.save_results()
    bt.plot_equity_curve(f'data/equity_curve_{symbol}.png')

    return metrics


def main():
    parser = argparse.ArgumentParser(description="AI 多专家量化交易系统")
    parser.add_argument("--symbol", type=str, default=None, help="股票代码")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细输出")
    parser.add_argument("--backtest", action="store_true", help="运行回测模式")
    parser.add_argument("--start-date", type=str, default=None, help="回测开始日期 (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="回测结束日期 (YYYY-MM-DD)")
    args = parser.parse_args()

    if args.config:
        config.reload(args.config)

    if args.verbose:
        import logging
        logging.getLogger('trader').setLevel(logging.DEBUG)

    symbol = args.symbol or config['stock']['symbol']

    feature_cols = config.get('features.lstm_features', [
        'open', 'high', 'low', 'close', 'volume', 'amount',
        'ma5', 'ma10', 'ma20', 'volatility_5', 'rsi',
        'macd', 'macd_signal', 'volume_ratio', 'price_position',
        'return_1d', 'return_5d', 'bollinger_upper', 'bollinger_lower',
        'bollinger_width', 'atr', 'atr_pct', 'obv', 'kdj_k', 'kdj_d', 'wr'
    ])
    online_features = config.get('features.online_features', [
        'return_1d', 'volatility_5', 'rsi', 'volume_ratio',
        'price_position', 'pct_change', 'wr', 'atr_pct'
    ])

    start_date = args.start_date or config['data']['start_date']
    end_date = args.end_date or config['data']['end_date']

    df = prepare_data(symbol=symbol, start_date=start_date, end_date=end_date)

    if df is None or len(df) < 60:
        logger.error("数据不足或获取失败，程序退出")
        return

    if args.backtest:
        run_backtest_mode(df, feature_cols, online_features, symbol,
                          args.start_date, args.end_date)
    else:
        run_prediction_mode(df, feature_cols, online_features, symbol)


if __name__ == '__main__':
    main()
