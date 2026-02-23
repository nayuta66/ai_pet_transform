"""
宠物语义翻译引擎
将分类结果转换为人类可理解的语言
"""

import random
from typing import Dict, Optional, List
from dataclasses import dataclass
from datetime import datetime

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CAT_EMOTIONS, DOG_EMOTIONS, DETECTION_CONFIG


@dataclass
class TranslationResult:
    """翻译结果数据类"""
    pet_type: str           # 宠物类型
    emotion: str            # 情绪类别
    emotion_name: str       # 情绪中文名
    message: str            # 翻译后的消息
    confidence: float       # 置信度
    timestamp: str          # 时间戳
    raw_prediction: Dict    # 原始预测结果
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'pet_type': self.pet_type,
            'emotion': self.emotion,
            'emotion_name': self.emotion_name,
            'message': self.message,
            'confidence': self.confidence,
            'timestamp': self.timestamp,
            'raw_prediction': self.raw_prediction
        }
    
    def __str__(self) -> str:
        return f"[{self.emotion_name}] {self.message} (置信度: {self.confidence:.1%})"


class PetTranslator:
    """宠物语言翻译器"""
    
    def __init__(self, pet_type: str = 'cat'):
        """
        初始化翻译器
        
        Args:
            pet_type: 宠物类型，'cat' 或 'dog'
        """
        self.pet_type = pet_type
        self.emotions = CAT_EMOTIONS if pet_type == 'cat' else DOG_EMOTIONS
        
        # 上下文记忆，用于更智能的翻译
        self.context_history: List[TranslationResult] = []
        self.max_history = 10
        
        # 自定义消息模板（可扩展）
        self.custom_messages: Dict[str, List[str]] = {}
    
    def translate(self, prediction: Dict) -> TranslationResult:
        """
        将预测结果翻译为人类语言
        
        Args:
            prediction: 来自PetClassifier的预测结果
            
        Returns:
            TranslationResult: 翻译结果
        """
        emotion = prediction['class']
        confidence = prediction['confidence']
        emotion_info = prediction.get('emotion_info', self.emotions.get(emotion, {}))
        
        # 根据置信度选择消息
        if confidence < DETECTION_CONFIG['min_confidence']:
            message = self._get_uncertain_message()
        else:
            message = self._select_message(emotion, emotion_info, confidence)
        
        # 根据上下文调整消息
        message = self._adjust_by_context(emotion, message)
        
        # 创建结果
        result = TranslationResult(
            pet_type=self.pet_type,
            emotion=emotion,
            emotion_name=emotion_info.get('name', emotion),
            message=message,
            confidence=confidence,
            timestamp=datetime.now().isoformat(),
            raw_prediction=prediction
        )
        
        # 更新上下文历史
        self._update_history(result)
        
        return result
    
    def _select_message(self, emotion: str, emotion_info: Dict, 
                        confidence: float) -> str:
        """
        选择合适的消息
        
        Args:
            emotion: 情绪类别
            emotion_info: 情绪信息
            confidence: 置信度
            
        Returns:
            str: 选择的消息
        """
        # 首先检查自定义消息
        if emotion in self.custom_messages:
            messages = self.custom_messages[emotion]
        else:
            messages = emotion_info.get('messages', [])
        
        if not messages:
            return f"我好像想表达{emotion_info.get('description', '什么')}..."
        
        # 根据置信度选择消息风格
        if confidence > 0.8:
            # 高置信度：直接选择
            message = random.choice(messages)
        elif confidence > 0.6:
            # 中等置信度：可能加一些不确定性
            message = random.choice(messages)
            if random.random() < 0.3:
                message = f"好像是...{message}"
        else:
            # 低置信度
            message = f"可能是想说：{random.choice(messages)}"
        
        return message
    
    def _get_uncertain_message(self) -> str:
        """获取不确定时的消息"""
        uncertain_messages = [
            "嗯...我不太确定想说什么",
            "这个声音有点奇怪，我也不太懂",
            "让我再听听...",
            "好像在说什么，但我不太确定",
            "这个...我需要再想想",
        ]
        return random.choice(uncertain_messages)
    
    def _adjust_by_context(self, emotion: str, message: str) -> str:
        """
        根据上下文调整消息
        
        Args:
            emotion: 当前情绪
            message: 原始消息
            
        Returns:
            str: 调整后的消息
        """
        if not self.context_history:
            return message
        
        # 检查是否重复同一种情绪
        recent_emotions = [r.emotion for r in self.context_history[-3:]]
        
        if emotion in recent_emotions:
            count = recent_emotions.count(emotion) + 1
            if count >= 3:
                # 重复强调
                emphasis_prefixes = [
                    "我再说一次，",
                    "真的！",
                    "你听到了吗？",
                    "主人～",
                ]
                message = random.choice(emphasis_prefixes) + message
        
        # 检查情绪变化
        if self.context_history:
            last_emotion = self.context_history[-1].emotion
            
            # 从负面到正面
            negative_emotions = {'hiss', 'yowl', 'pain', 'growl', 'whine', 'howl'}
            positive_emotions = {'purr', 'trill', 'playful', 'bark_excited'}
            
            if last_emotion in negative_emotions and emotion in positive_emotions:
                message = f"终于好起来了！{message}"
            elif last_emotion in positive_emotions and emotion in negative_emotions:
                message = f"呜...{message}"
        
        return message
    
    def _update_history(self, result: TranslationResult):
        """更新上下文历史"""
        self.context_history.append(result)
        
        # 保持历史长度限制
        if len(self.context_history) > self.max_history:
            self.context_history = self.context_history[-self.max_history:]
    
    def add_custom_message(self, emotion: str, message: str):
        """
        添加自定义消息
        
        Args:
            emotion: 情绪类别
            message: 自定义消息
        """
        if emotion not in self.custom_messages:
            self.custom_messages[emotion] = []
        self.custom_messages[emotion].append(message)
    
    def set_custom_messages(self, emotion: str, messages: List[str]):
        """
        设置自定义消息列表
        
        Args:
            emotion: 情绪类别
            messages: 消息列表
        """
        self.custom_messages[emotion] = messages
    
    def clear_history(self):
        """清空上下文历史"""
        self.context_history = []
    
    def get_emotion_summary(self) -> Dict:
        """
        获取情绪摘要（基于历史）
        
        Returns:
            Dict: 情绪统计摘要
        """
        if not self.context_history:
            return {'message': '还没有记录', 'emotions': {}}
        
        # 统计各情绪出现次数
        emotion_counts = {}
        for result in self.context_history:
            emotion = result.emotion
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        # 找出主要情绪
        total = len(self.context_history)
        dominant_emotion = max(emotion_counts, key=emotion_counts.get)
        dominant_ratio = emotion_counts[dominant_emotion] / total
        
        # 生成摘要
        emotion_info = self.emotions.get(dominant_emotion, {})
        emotion_name = emotion_info.get('name', dominant_emotion)
        
        if dominant_ratio > 0.7:
            summary_message = f"最近主要表现为「{emotion_name}」，占{dominant_ratio:.0%}"
        else:
            summary_message = f"情绪比较多变，「{emotion_name}」出现最多"
        
        return {
            'message': summary_message,
            'dominant_emotion': dominant_emotion,
            'dominant_ratio': dominant_ratio,
            'emotions': emotion_counts,
            'total_records': total
        }
    
    def get_all_emotions(self) -> Dict:
        """获取所有可识别的情绪类别"""
        return self.emotions
    
    def switch_pet_type(self, pet_type: str):
        """
        切换宠物类型
        
        Args:
            pet_type: 'cat' 或 'dog'
        """
        self.pet_type = pet_type
        self.emotions = CAT_EMOTIONS if pet_type == 'cat' else DOG_EMOTIONS
        self.clear_history()
