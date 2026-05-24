"""
在线学习专家
"""
from river import linear_model, preprocessing, metrics, compose
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime

from utils.logger import get_logger

logger = get_logger(__name__)


class OnlineExpert:
    def __init__(self, feature_cols):
        self.feature_cols = feature_cols
        self.scaler = preprocessing.StandardScaler()
        self.model = linear_model.LogisticRegression()
        self.pipeline = compose.Pipeline(self.scaler, self.model)
        self.accuracy = metrics.Accuracy()
        self.n_samples = 0

    def learn_one(self, features, label):
        pred = self.pipeline.predict_one(features)
        if pred is not None:
            self.accuracy.update(label, pred)
        self.pipeline.learn_one(features, label)
        self.n_samples += 1

    def predict_one(self, features):
        pred = self.pipeline.predict_one(features)
        prob = self.pipeline.predict_proba_one(features)

        if prob is not None:
            prob_up = prob.get(True, prob.get(1, 0.5))
            confidence = 1.0 + prob_up * np.log2(prob_up + 1e-10) + \
                         (1 - prob_up) * np.log2(1 - prob_up + 1e-10)
            return prob_up, confidence, pred

        return 0.5, 0.0, None

    def get_metrics(self):
        return {
            'accuracy': self.accuracy.get(),
            'n_samples': self.n_samples
        }

    def get_feature_weights(self):
        """返回按绝对值排序的特征权重"""
        weights = {}
        for feat, weight in self.model.weights.items():
            weights[feat] = weight
        return dict(sorted(weights.items(), key=lambda x: abs(x[1]), reverse=True))

    def save(self, path=None):
        """保存模型状态"""
        if path is None:
            os.makedirs('models', exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            path = f'models/online_expert_{timestamp}.pkl'

        state = {
            'feature_cols': self.feature_cols,
            'n_samples': self.n_samples,
            'accuracy': self.accuracy.get(),
        }
        try:
            scaler_vars = vars(self.scaler)
            if '_means' in scaler_vars:
                state['scaler_means'] = dict(scaler_vars['_means'])
            if '_stds' in scaler_vars:
                state['scaler_stds'] = dict(scaler_vars['_stds'])
            if 'means' in scaler_vars:
                state['scaler_means'] = dict(scaler_vars['means'])

            model_vars = vars(self.model)
            if '_weights' in model_vars:
                state['model_weights'] = dict(model_vars['_weights'])
            elif 'weights' in model_vars:
                state['model_weights'] = dict(model_vars['weights'])

            with open(path, 'wb') as f:
                pickle.dump(state, f)
            logger.info(f"在线模型已保存至 {path}")
        except Exception as e:
            logger.warning(f"模型序列化部分属性失败: {e}")
            with open(path, 'wb') as f:
                pickle.dump(state, f)

        return path

    @classmethod
    def load(cls, path, feature_cols=None):
        """加载模型"""
        with open(path, 'rb') as f:
            state = pickle.load(f)

        cols = feature_cols or state.get('feature_cols', [])
        expert = cls(cols)
        expert.n_samples = state.get('n_samples', 0)

        try:
            model_weights = state.get('model_weights', {})
            scaler_means = state.get('scaler_means', {})
            scaler_stds = state.get('scaler_stds', {})

            if model_weights:
                for k, v in model_weights.items():
                    expert.model.weights[k] = v
            if scaler_means:
                for k, v in scaler_means.items():
                    expert.scaler.means[k] = v
            if scaler_stds:
                for k, v in scaler_stds.items():
                    expert.scaler.stds[k] = v

            logger.info(f"在线模型已从 {path} 加载")
        except Exception as e:
            logger.warning(f"模型加载部分失败: {e}")

        return expert


def online_train_loop(df, feature_cols, label_col='label'):
    expert = OnlineExpert(feature_cols)

    for i in range(len(df)):
        row = df.iloc[i]
        features = {col: float(row[col]) for col in feature_cols}
        label = int(row[label_col])
        expert.learn_one(features, label)

        if (i + 1) % 100 == 0:
            m = expert.get_metrics()
            logger.debug(f"已处理 {i+1} 条, 准确率: {m['accuracy']:.4f}")

    return expert
