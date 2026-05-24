"""
风险管理模块：仓位管理、止损止盈、回撤控制
"""
import numpy as np
from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)


class RiskManager:
    def __init__(self, cfg=None):
        if cfg is None:
            cfg = config
        self.max_position_pct = cfg.get('risk.max_position_pct', 0.3)
        self.max_single_loss_pct = cfg.get('risk.max_single_loss_pct', 0.05)
        self.trailing_stop_pct = cfg.get('risk.trailing_stop_pct', 0.08)
        self.kelly_fraction = cfg.get('risk.kelly_fraction', 0.5)
        self.max_portfolio_drawdown = cfg.get('risk.max_portfolio_drawdown', 0.25)
        self.take_profit_pct = cfg.get('risk.take_profit_pct', 0.15)
        self.default_risk_reward = cfg.get('risk.default_risk_reward_ratio', 1.5)

        self.highest_price = None
        self.lowest_price = None

    def calculate_position_size(self, probability, confidence, capital, price):
        """Kelly 公式计算仓位"""
        p = probability
        q = 1 - p
        b = self.default_risk_reward

        kelly_f = max(0, (p * b - q) / b) if b > 0 else 0
        kelly_f = kelly_f * self.kelly_fraction
        kelly_f = min(kelly_f, self.max_position_pct)

        position_value = capital * kelly_f
        shares = int(position_value / price) if price > 0 else 0
        shares = max(shares, 0)
        return shares, kelly_f

    def check_stop_loss(self, entry_price, current_price, position_type='long'):
        """检查是否触发止损"""
        if position_type == 'long':
            pnl_pct = (current_price - entry_price) / entry_price

            if pnl_pct < -self.max_single_loss_pct:
                return True, 'hard_stop'

            if self.highest_price is None or current_price > self.highest_price:
                self.highest_price = current_price

            if self.highest_price:
                trail_drawdown = (self.highest_price - current_price) / self.highest_price
                if trail_drawdown > self.trailing_stop_pct:
                    return True, 'trailing_stop'
        else:
            pnl_pct = (entry_price - current_price) / entry_price

            if pnl_pct < -self.max_single_loss_pct:
                return True, 'hard_stop'

            if self.lowest_price is None or current_price < self.lowest_price:
                self.lowest_price = current_price

            if self.lowest_price:
                trail_drawdown = (current_price - self.lowest_price) / self.lowest_price
                if trail_drawdown > self.trailing_stop_pct:
                    return True, 'trailing_stop'

        return False, None

    def check_take_profit(self, entry_price, current_price, position_type='long'):
        """检查是否触发止盈"""
        if position_type == 'long':
            pnl_pct = (current_price - entry_price) / entry_price
        else:
            pnl_pct = (entry_price - current_price) / entry_price
        return pnl_pct >= self.take_profit_pct

    def can_trade(self, current_drawdown):
        """检查是否超过最大回撤限制"""
        if current_drawdown > self.max_portfolio_drawdown:
            logger.warning(f"投资组合回撤 {current_drawdown:.2%} 超过上限 {self.max_portfolio_drawdown:.2%}，暂停交易")
            return False
        return True

    def reset(self):
        """重置止损追踪状态"""
        self.highest_price = None
        self.lowest_price = None
