"""
回测模块：历史数据模拟交易与绩效评估
"""
import numpy as np
import pandas as pd
from datetime import datetime
import os
import json

from utils.config import config
from utils.logger import get_logger
from utils.risk_manager import RiskManager

logger = get_logger(__name__)


class Backtester:
    def __init__(self, initial_capital=None, commission_rate=None, risk_manager=None):
        self.initial_capital = initial_capital or config.get('backtest.initial_capital', 100000)
        self.commission_rate = commission_rate or config.get('backtest.commission_rate', 0.0003)
        self.rm = risk_manager or RiskManager()

        self.cash = self.initial_capital
        self.position = 0
        self.entry_price = 0
        self.position_type = None

        self.equity_curve = []
        self.trades = []
        self.daily_returns = []

    def reset(self):
        self.cash = self.initial_capital
        self.position = 0
        self.entry_price = 0
        self.position_type = None
        self.equity_curve = []
        self.trades = []
        self.daily_returns = []
        self.rm.reset()

    def _portfolio_value(self, current_price):
        if self.position > 0 and self.position_type == 'long':
            return self.cash + self.position * current_price
        elif self.position > 0 and self.position_type == 'short':
            return self.cash + self.position * (2 * self.entry_price - current_price)
        return self.cash

    def execute_signal(self, date, price, signal, probability, confidence):
        """
        执行交易信号。
        signal: 'STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL'
        """
        portfolio_val = self._portfolio_value(price)
        current_drawdown = 1 - portfolio_val / max(self.initial_capital,
                                                    max([e['equity'] for e in self.equity_curve], default=self.initial_capital))

        if not self.rm.can_trade(current_drawdown):
            return {'action': 'blocked', 'reason': 'drawdown_limit', 'equity': portfolio_val}

        action = 'none'

        if signal in ('STRONG_BUY', 'BUY') and self.position <= 0:
            weight = 1.0 if signal == 'STRONG_BUY' else 0.7
            adj_prob = 0.5 + (probability - 0.5) * weight
            shares, kelly_pct = self.rm.calculate_position_size(
                adj_prob, confidence, self.cash, price
            )

            if shares > 0:
                cost = shares * price * (1 + self.commission_rate)
                if cost <= self.cash:
                    self.cash -= cost
                    self.position = shares
                    self.entry_price = price
                    self.position_type = 'long'
                    self.rm.reset()
                    self.rm.highest_price = price
                    action = 'buy'
                    logger.debug(f"{date}: 买入 {shares} 股 @ {price:.2f}, "
                                 f"Kelly比例={kelly_pct:.2%}, 现金={self.cash:.2f}")

        elif signal in ('STRONG_SELL', 'SELL') and self.position > 0 and self.position_type == 'long':
            self._close_position(date, price, signal)
            action = 'sell'

        if self.position > 0:
            stop_triggered, stop_type = self.rm.check_stop_loss(
                self.entry_price, price, self.position_type
            )
            if stop_triggered:
                self._close_position(date, price, f'stop_{stop_type}')
                action = f'stop_{stop_type}'

            if self.rm.check_take_profit(self.entry_price, price, self.position_type):
                self._close_position(date, price, 'take_profit')
                action = 'take_profit'

        equity = self._portfolio_value(price)
        self.equity_curve.append({'date': date, 'equity': equity, 'action': action})

        if len(self.equity_curve) >= 2:
            prev_eq = self.equity_curve[-2]['equity']
            daily_ret = (equity - prev_eq) / prev_eq if prev_eq > 0 else 0
            self.daily_returns.append(daily_ret)

        return {
            'action': action,
            'position': self.position,
            'entry_price': self.entry_price,
            'equity': equity,
            'cash': self.cash,
        }

    def _close_position(self, date, price, reason):
        if self.position <= 0:
            return
        if self.position_type == 'long':
            revenue = self.position * price * (1 - self.commission_rate)
            pnl = revenue - self.position * self.entry_price
            pnl_pct = (price - self.entry_price) / self.entry_price
            self.cash += revenue
        else:
            # 平空头: 卖出时收到 entry_price, 买回时支付 price + 佣金
            buyback_cost = self.position * price * (1 + self.commission_rate)
            pnl = self.position * self.entry_price - buyback_cost
            pnl_pct = (self.entry_price - price) / self.entry_price
            self.cash += self.position * self.entry_price + pnl

        self.trades.append({
            'date': str(date),
            'entry_price': self.entry_price,
            'exit_price': price,
            'shares': self.position,
            'pnl': round(pnl, 2),
            'pnl_pct': round(pnl_pct, 4),
            'reason': reason
        })

        logger.debug(f"{date}: 卖出 {self.position} 股 @ {price:.2f}, "
                     f"盈亏={pnl:.2f} ({pnl_pct:.2%}), 原因={reason}")

        self.position = 0
        self.entry_price = 0
        self.position_type = None
        self.rm.reset()

    def get_metrics(self):
        """计算回测绩效指标"""
        if not self.equity_curve:
            return {'error': '无回测数据'}

        equities = [e['equity'] for e in self.equity_curve]
        final_equity = equities[-1]
        total_return = (final_equity - self.initial_capital) / self.initial_capital

        n_days = len(self.daily_returns)
        if n_days > 0:
            arr = np.array(self.daily_returns)
            ann_return = (1 + total_return) ** (252 / n_days) - 1 if n_days > 0 else 0
            sharpe = np.mean(arr) / np.std(arr) * np.sqrt(252) if np.std(arr) > 0 else 0
        else:
            ann_return = 0
            sharpe = 0

        peak = self.initial_capital
        max_dd = 0
        for eq in equities:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak
            if dd > max_dd:
                max_dd = dd

        winning = [t for t in self.trades if t['pnl'] > 0]
        losing = [t for t in self.trades if t['pnl'] <= 0]
        win_rate = len(winning) / len(self.trades) if self.trades else 0

        gross_profit = sum(t['pnl'] for t in winning) if winning else 0
        gross_loss = abs(sum(t['pnl'] for t in losing)) if losing else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        return {
            'initial_capital': self.initial_capital,
            'final_equity': round(final_equity, 2),
            'total_return': round(total_return, 4),
            'annualized_return': round(ann_return, 4),
            'sharpe_ratio': round(sharpe, 4),
            'max_drawdown': round(max_dd, 4),
            'total_trades': len(self.trades),
            'win_rate': round(win_rate, 4),
            'profit_factor': round(profit_factor, 4),
            'avg_win': round(np.mean([t['pnl'] for t in winning]), 2) if winning else 0,
            'avg_loss': round(np.mean([t['pnl'] for t in losing]), 2) if losing else 0,
        }

    def plot_equity_curve(self, save_path=None):
        """绘制权益曲线（可选依赖 matplotlib）"""
        try:
            import matplotlib.pyplot as plt
            import matplotlib.dates as mdates
        except ImportError:
            logger.warning("matplotlib 未安装，跳过绘图")
            return

        dates = [e['date'] for e in self.equity_curve]
        equities = [e['equity'] for e in self.equity_curve]
        actions = [e['action'] for e in self.equity_curve]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                        gridspec_kw={'height_ratios': [3, 1]})

        ax1.plot(dates, equities, label='Portfolio Equity', color='#1f77b4', linewidth=1)
        ax1.axhline(y=self.initial_capital, color='gray', linestyle='--', alpha=0.5,
                    label=f'Initial ({self.initial_capital:,.0f})')

        buy_dates = [dates[i] for i, a in enumerate(actions) if a == 'buy']
        buy_prices = [equities[i] for i, a in enumerate(actions) if a == 'buy']
        sell_dates = [dates[i] for i, a in enumerate(actions) if a in ('sell', 'stop_hard_stop', 'stop_trailing_stop', 'take_profit')]
        sell_prices = [equities[i] for i, a in enumerate(actions) if a in ('sell', 'stop_hard_stop', 'stop_trailing_stop', 'take_profit')]
        if buy_dates:
            ax1.scatter(buy_dates, buy_prices, marker='^', color='green', s=50, label='Buy')
        if sell_dates:
            ax1.scatter(sell_dates, sell_prices, marker='v', color='red', s=50, label='Sell')

        ax1.set_ylabel('Equity')
        ax1.legend(loc='upper left')
        ax1.grid(alpha=0.3)
        ax1.set_title('Backtest Equity Curve')

        drawdowns = []
        peak = self.initial_capital
        for eq in equities:
            if eq > peak:
                peak = eq
            drawdowns.append((peak - eq) / peak * -100 if peak > 0 else 0)
        ax2.fill_between(dates, drawdowns, 0, color='red', alpha=0.3)
        ax2.set_ylabel('Drawdown %')
        ax2.set_xlabel('Date')
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150)
            logger.info(f"权益曲线已保存至 {save_path}")
        else:
            plt.show()
        plt.close()

    def save_results(self, path=None):
        """保存回测结果到 JSON"""
        if path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            path = f'data/backtest_{timestamp}.json'

        metrics = self.get_metrics()
        result = {
            'metrics': metrics,
            'trades': self.trades,
            'config': {
                'initial_capital': self.initial_capital,
                'commission_rate': self.commission_rate,
            }
        }

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        logger.info(f"回测结果已保存至 {path}")
        return path
