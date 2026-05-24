"""
集成投票模块
"""
import numpy as np
from datetime import datetime
import json
import os

from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)


class EnsembleVoter:
    def __init__(self):
        self.lstm_weight = config['ensemble']['lstm_weight']
        self.online_weight = config['ensemble']['online_weight']
        self.bullish_threshold = config.get('ensemble.bullish_threshold', 0.15)
        self.bearish_threshold = config.get('ensemble.bearish_threshold', -0.15)
        self.history = []
        self.history_path = 'data/prediction_history.json'
        self._load_history()

    def vote(self, lstm_prob, lstm_conf, online_prob, online_conf,
             sentiment_score, risk_level="medium"):

        base_prob = self.lstm_weight * lstm_prob + self.online_weight * online_prob

        if sentiment_score <= self.bearish_threshold:
            adjustment = 0.5 * abs(sentiment_score)
            final_prob = base_prob * (1 - adjustment) + 0.5 * adjustment
            sentiment_effect = "看空调整"
        elif sentiment_score >= self.bullish_threshold:
            adjustment = 0.3 * sentiment_score
            final_prob = base_prob + adjustment * (1 - base_prob)
            sentiment_effect = "看多增强"
        else:
            final_prob = base_prob
            sentiment_effect = "中性"

        final_prob = np.clip(final_prob, 0.01, 0.99)

        if risk_level == "high":
            discount = 0.4
            final_prob = 0.5 + (final_prob - 0.5) * (1 - discount)
        elif risk_level == "medium":
            discount = 0.15
            final_prob = 0.5 + (final_prob - 0.5) * (1 - discount)

        final_prob = np.clip(final_prob, 0.01, 0.99)

        if final_prob > 0.65:
            signal = "STRONG_BUY"
        elif final_prob > 0.55:
            signal = "BUY"
        elif final_prob < 0.35:
            signal = "STRONG_SELL"
        elif final_prob < 0.45:
            signal = "SELL"
        else:
            signal = "HOLD"

        overall_confidence = lstm_conf * self.lstm_weight + online_conf * self.online_weight
        sentiment_abs = abs(sentiment_score)
        sentiment_contribution = round(sentiment_abs * 0.2, 4)

        result = {
            'final_probability': round(final_prob, 4),
            'signal': signal,
            'overall_confidence': round(overall_confidence, 4),
            'lstm_contribution': round(lstm_prob * self.lstm_weight, 4),
            'online_contribution': round(online_prob * self.online_weight, 4),
            'sentiment_contribution': sentiment_contribution,
            'sentiment_effect': sentiment_effect,
            'details': {
                'lstm_prob': lstm_prob,
                'online_prob': online_prob,
                'sentiment_score': sentiment_score,
                'base_prob': round(base_prob, 4)
            }
        }

        self.record_prediction(result)
        return result

    def record_prediction(self, result, actual_outcome=None):
        self.history.append({
            'timestamp': datetime.now().isoformat(),
            'predicted_prob': result['final_probability'],
            'signal': result['signal'],
            'actual': actual_outcome
        })
        if len(self.history) % 10 == 0:
            self._save_history()

    def get_performance_stats(self):
        """统计历史预测表现"""
        if not self.history:
            return {'total': 0}
        correct = [h for h in self.history if h.get('actual') is not None]
        right = sum(1 for h in correct if
                    (h['predicted_prob'] > 0.5 and h['actual'] == 1) or
                    (h['predicted_prob'] < 0.5 and h['actual'] == 0))
        return {
            'total': len(self.history),
            'evaluated': len(correct),
            'win_rate': round(right / len(correct), 4) if correct else None,
            'avg_prob': round(np.mean([h['predicted_prob'] for h in self.history]), 4)
        }

    def _load_history(self):
        if os.path.exists(self.history_path):
            try:
                with open(self.history_path, 'r', encoding='utf-8') as f:
                    self.history = json.load(f)
            except Exception:
                self.history = []

    def _save_history(self):
        os.makedirs(os.path.dirname(self.history_path), exist_ok=True)
        with open(self.history_path, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)
