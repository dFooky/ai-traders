"""
统一配置管理器（单例模式）
"""
import os
import yaml


class Config:
    _instance = None
    _data = None

    def __new__(cls, config_path=None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load(config_path)
        return cls._instance

    def _load(self, config_path=None):
        if config_path is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_path = os.path.join(project_root, 'config.yaml')
        with open(config_path, 'r', encoding='utf-8') as f:
            self._data = yaml.safe_load(f)

    def __getitem__(self, key):
        return self._data[key]

    def get(self, path, default=None):
        """支持点号分隔的路径访问，如 config.get('models.lstm.hidden_size', 64)"""
        keys = path.split('.')
        value = self._data
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    def reload(self, config_path=None):
        self._load(config_path)


config = Config()
