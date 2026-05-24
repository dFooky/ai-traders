"""
LSTM 专家模型
"""
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os
from datetime import datetime

from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)


class LSTMPredictor(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        return self.fc(last_output)


class LSTMExpert:
    def __init__(self, input_size):
        self.input_size = input_size
        self.sequence_length = config['data']['sequence_length']
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = LSTMPredictor(
            input_size=input_size,
            hidden_size=config['models']['lstm']['hidden_size'],
            num_layers=config['models']['lstm']['num_layers'],
            dropout=config['models']['lstm']['dropout']
        ).to(self.device)
        self.scaler = StandardScaler()
        self.is_trained = False

    def create_sequences(self, data, labels):
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:i + self.sequence_length])
            y.append(labels[i + self.sequence_length])
        return np.array(X), np.array(y)

    def train(self, df, feature_cols, label_col='label', verbose=True):
        batch_size = config['training']['batch_size']
        epochs = config['training']['epochs']
        lr = config['training']['learning_rate']
        train_ratio = config['training']['train_ratio']
        patience = config.get('training.early_stopping_patience', 10)

        data = df[feature_cols].values
        labels = df[label_col].values

        data = self.scaler.fit_transform(data)
        X, y = self.create_sequences(data, labels)

        split_idx = int(len(X) * train_ratio)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        X_train_t = torch.FloatTensor(X_train).to(self.device)
        y_train_t = torch.FloatTensor(y_train).to(self.device)
        X_test_t = torch.FloatTensor(X_test).to(self.device)
        y_test_t = torch.FloatTensor(y_test).to(self.device)

        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        best_val_loss = float('inf')
        patience_counter = 0
        best_acc = 0
        checkpoint_path = None
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            epoch_loss /= len(train_loader)

            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_test_t).squeeze()
                val_loss = criterion(val_outputs, y_test_t).item()
                val_preds = (val_outputs > 0.5).float()
                val_acc = (val_preds == y_test_t).float().mean().item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1

                if val_acc > best_acc:
                    best_acc = val_acc
                    os.makedirs('models', exist_ok=True)
                    checkpoint_path = f'models/lstm_{timestamp}.pth'
                    torch.save(self.model.state_dict(), checkpoint_path)

            if verbose and (epoch + 1) % 5 == 0:
                logger.info(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.4f}, "
                            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

        if checkpoint_path and os.path.exists(checkpoint_path):
            self.model.load_state_dict(torch.load(checkpoint_path))
            best_path = 'models/lstm_best.pth'
            torch.save(self.model.state_dict(), best_path)
            logger.info(f"最佳模型已保存: {checkpoint_path}")

        self.is_trained = True

        self.model.eval()
        with torch.no_grad():
            final_outputs = self.model(X_test_t).squeeze()
            final_preds = (final_outputs > 0.5).float().cpu().numpy()
            y_test_np = y_test_t.cpu().numpy()

            metrics = {
                'accuracy': accuracy_score(y_test_np, final_preds),
                'precision': precision_score(y_test_np, final_preds, zero_division=0),
                'recall': recall_score(y_test_np, final_preds, zero_division=0),
                'f1': f1_score(y_test_np, final_preds, zero_division=0)
            }

        logger.info(f"LSTM 训练完成！测试集指标:")
        for k, v in metrics.items():
            logger.info(f"  {k}: {v:.4f}")

        return metrics

    def predict(self, df, feature_cols, return_confidence=True):
        if not self.is_trained:
            raise ValueError("模型尚未训练")

        self.model.eval()
        data = df[feature_cols].values
        data = self.scaler.transform(data)

        if len(data) < self.sequence_length:
            raise ValueError(f"数据不足，需要至少 {self.sequence_length} 天")

        sequence = data[-self.sequence_length:]
        sequence = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)

        with torch.no_grad():
            prob = self.model(sequence).item()

        if return_confidence:
            entropy = 1.0 + prob * np.log2(prob + 1e-10) + \
                      (1 - prob) * np.log2(1 - prob + 1e-10)
            return prob, entropy
        return prob
