"""
大模型整合器
"""
import json
import hashlib
import time
import os
from datetime import datetime
from openai import OpenAI

from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

# 情绪关键词词库
BULLISH_KEYWORDS = [
    "利好", "上涨", "涨停", "突破", "增长", "超预期", "业绩", "盈利",
    "分红", "回购", "增持", "合同", "中标", "获批", "投产", "扩张",
    "重组", "并购", "政策扶持", "景气", "新高", "放量", "资金流入",
]
BEARISH_KEYWORDS = [
    "利空", "下跌", "跌停", "违规", "处罚", "罚款", "退市", "暴雷",
    "亏损", "下滑", "减持", "质押", "冻结", "诉讼", "仲裁",
    "监管", "问询", "立案", "造假", "财务", "商誉", "减值", "断供",
    "资金流出", "破位", "减持完成", "解禁", "高溢价",
]
RISK_KEYWORDS = [
    "监管", "处罚", "立案", "退市风险", "财务造假", "诉讼", "仲裁",
    "质押爆仓", "资金链", "商誉减值", "违规", "警告", "ST",
]

def _compute_recency_weight(news_time_str, now, max_days=30):
    """计算新闻时效性衰减权重，30天线性衰减到0"""
    try:
        for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d', '%m-%d %H:%M'):
            try:
                news_time = datetime.strptime(news_time_str, fmt)
                break
            except ValueError:
                continue
        else:
            return 1.0
        days_ago = (now - news_time).days
        if days_ago <= 0:
            return 1.0
        return max(0.1, 1.0 - days_ago / max_days)
    except Exception:
        return 1.0


class LLMIntegrator:
    def __init__(self, api_key=None, base_url=None, model=None):
        self.api_key = api_key or config['llm']['api_key']
        self.base_url = base_url or config['llm']['base_url']
        self.model = model or config['llm']['model']
        self.client = None
        self.cache_dir = 'data/llm_cache'
        os.makedirs(self.cache_dir, exist_ok=True)

        if self.api_key != "your-api-key":
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def _cache_key(self, news_list, stock_name):
        content = f"{stock_name}:{json.dumps(news_list, sort_keys=True, default=str)}"
        return hashlib.md5(content.encode()).hexdigest()

    def _get_cache(self, key):
        cache_path = os.path.join(self.cache_dir, f"{key}.json")
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'r', encoding='utf-8') as f:
                    cached = json.load(f)
                if time.time() - cached.get('_timestamp', 0) < 3600:
                    return cached
            except Exception:
                pass
        return None

    def _set_cache(self, key, result):
        result['_timestamp'] = time.time()
        cache_path = os.path.join(self.cache_dir, f"{key}.json")
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False)

    def analyze_news(self, news_list, stock_name="目标股票", max_news=20):
        """调用 LLM API 分析新闻情绪"""
        if not self.client:
            return self._empty_result("未配置API Key")

        if not news_list:
            return self._empty_result("无新闻数据")

        cache_key = self._cache_key(news_list, stock_name)
        cached = self._get_cache(cache_key)
        if cached:
            logger.debug("使用缓存的LLM分析结果")
            return cached

        selected = news_list[:max_news]
        news_text = "\n".join(
            f"[{i+1}] {n.get('title', '')}: {n.get('content', '')[:300]}"
            for i, n in enumerate(selected)
        )

        prompt = f"""你是一位资深A股分析师。分析以下关于{stock_name}的最新新闻，
从专业投资者角度进行情绪分析和风险评估。

新闻列表：
{news_text}

输出JSON格式，不要输出任何其他内容：
{{"sentiment_score": 0.0, "sentiment_label": "neutral", "key_topics": [], "risk_factors": [], "risk_level": "medium", "summary": "", "confidence": 0.0}}

sentiment_score范围[-1,1]，正值看多。
评分标准：
- 重大利好（业绩超预期、重大合同、政策利好）：0.6 ~ 1.0
- 一般利好（正面报道、行业景气）：0.1 ~ 0.5
- 中性：-0.1 ~ 0.1
- 一般利空（业绩下滑、负面报道）：-0.5 ~ -0.1
- 重大利空（监管处罚、财务造假、退市风险）：-1.0 ~ -0.6

注意：
1. 区分已发生事实和传闻，事实权重更高
2. 关注A股特有的政策风险和监管信号
3. 考虑新闻时效性，近期新闻权重更高
"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500,
            )
            content = response.choices[0].message.content
            if '```json' in content:
                content = content.split('```json')[1].split('```')[0]
            elif '```' in content:
                content = content.split('```')[1].split('```')[0]
            result = json.loads(content.strip())
            # 确保必需字段
            for key in ["sentiment_score", "sentiment_label", "key_topics", "risk_level", "summary"]:
                if key not in result:
                    result[key] = self._empty_result()[key]
            if "risk_factors" not in result:
                result["risk_factors"] = []
            if "confidence" not in result:
                result["confidence"] = 0.5
            self._set_cache(cache_key, result)
            return result
        except Exception as e:
            logger.error(f"大模型分析失败: {e}")
            return self._empty_result(str(e))

    def _empty_result(self, reason=""):
        return {
            "sentiment_score": 0.0,
            "sentiment_label": "neutral",
            "key_topics": [],
            "risk_factors": [],
            "risk_level": "medium",
            "summary": f"无分析结果: {reason}",
            "confidence": 0.0,
        }

    def mock_analyze(self, df, news_list=None, stock_name="目标股票"):
        """基于新闻关键词规则的模拟情绪分析（标题加权 + 时效衰减）"""
        TITLE_WEIGHT = 3.0
        CONTENT_WEIGHT = 1.0

        news_score = 0.0
        key_topics = set()
        risk_factors = []
        matched_bullish = []
        matched_bearish = []

        if news_list:
            now = datetime.now()
            for news in news_list:
                title = news.get('title', '')
                content = news.get('content', '')
                news_time_str = news.get('time', '')

                recency_factor = 1.0
                if news_time_str:
                    recency_factor = _compute_recency_weight(news_time_str, now)

                for kw in BULLISH_KEYWORDS:
                    if kw in title:
                        news_score += 0.08 * TITLE_WEIGHT * recency_factor
                        key_topics.add(kw)
                        matched_bullish.append(kw)
                        break
                    elif kw in content:
                        news_score += 0.08 * CONTENT_WEIGHT * recency_factor
                        key_topics.add(kw)
                        matched_bullish.append(kw)
                        break

                for kw in BEARISH_KEYWORDS:
                    if kw in title:
                        news_score -= 0.10 * TITLE_WEIGHT * recency_factor
                        key_topics.add(kw)
                        matched_bearish.append(kw)
                        if kw in RISK_KEYWORDS:
                            risk_factors.append(kw)
                        break
                    elif kw in content:
                        news_score -= 0.10 * CONTENT_WEIGHT * recency_factor
                        key_topics.add(kw)
                        matched_bearish.append(kw)
                        if kw in RISK_KEYWORDS:
                            risk_factors.append(kw)
                        break

            news_score = max(-1.0, min(1.0, news_score))

        # 技术指标辅助评分（权重较低）
        tech_score = 0.0
        recent_return = df['return_5d'].iloc[-1] if 'return_5d' in df.columns else 0
        if 'rsi' in df.columns:
            rsi = df['rsi'].iloc[-1]
            if rsi > 70:
                tech_score -= 0.2
            elif rsi < 30:
                tech_score += 0.2
        tech_score += recent_return * 2
        tech_score = max(-0.5, min(0.5, tech_score))

        # 综合评分：新闻权重 70%，技术面 30%
        if news_list:
            final_score = round(0.7 * news_score + 0.3 * tech_score, 2)
        else:
            final_score = round(tech_score, 2)

        final_score = max(-1.0, min(1.0, final_score))

        # 情绪标签
        if final_score > 0.15:
            label = "bullish"
        elif final_score < -0.15:
            label = "bearish"
        else:
            label = "neutral"

        # 风险等级
        risk_level = "low"
        if len(risk_factors) >= 3:
            risk_level = "high"
        elif len(risk_factors) >= 1:
            risk_level = "medium"

        key_topics_list = list(key_topics)[:5]
        summary_parts = []
        if matched_bullish:
            summary_parts.append(f"利好信号: {', '.join(set(matched_bullish[:3]))}")
        if matched_bearish:
            summary_parts.append(f"利空信号: {', '.join(set(matched_bearish[:3]))}")
        if not summary_parts:
            summary_parts.append("新闻情绪整体中性")
        if risk_factors:
            summary_parts.append(f"风险提示: {', '.join(set(risk_factors[:2]))}")

        return {
            "sentiment_score": final_score,
            "sentiment_label": label,
            "key_topics": key_topics_list,
            "risk_factors": list(set(risk_factors)),
            "risk_level": risk_level,
            "summary": "; ".join(summary_parts),
            "confidence": round(min(0.8, 0.3 + 0.1 * len(key_topics)), 2) if news_list else 0.3,
        }
