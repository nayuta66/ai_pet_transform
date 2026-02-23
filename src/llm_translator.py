"""
大模型 API 翻译模块
将 YAMNet 的音频分析结果发送给大模型，生成自然的宠物语言翻译。
支持 OpenAI 兼容 API（OpenAI / DeepSeek / 通义千问 / Moonshot 等）。
断网时自动回退到本地模板翻译。
"""

import json
from typing import Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, field

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LLM_CONFIG, CAT_EMOTIONS, DOG_EMOTIONS
from src.translator import PetTranslator
from src.translator import TranslationResult

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


SYSTEM_PROMPT = """你是一个专业的宠物行为分析师和翻译官。
你会收到音频分析系统对宠物叫声的技术分析结果，请根据这些数据推断宠物的情绪和意图，并用宠物的第一人称口吻翻译成中文。

规则：
1. 必须基于提供的音频分析数据做判断，不要凭空编造
2. 用宠物的口吻说话（如"主人，我..."），语气要自然可爱
3. 翻译要简短，1-2句话即可
4. 同时返回你判断的情绪类别

请严格按以下 JSON 格式返回（不要返回其他内容）：
{"emotion": "情绪英文标签", "emotion_name": "情绪中文名", "message": "翻译内容", "reasoning": "简短的判断依据"}

猫咪可选情绪：meow(喵喵叫), purr(咕噜声), hungry(饥饿), hiss(嘶叫), yowl(嚎叫), trill(颤音), chirp(唧唧声)
狗狗可选情绪：bark_alert(警戒吠叫), bark_excited(兴奋吠叫), whine(呜咽), growl(低吼), howl(嚎叫), playful(玩耍), hungry(饥饿), pain(痛苦)"""


@dataclass
class TranslationContext:
    """翻译上下文（用于给大模型提供历史信息）"""
    pet_type: str = 'cat'
    pet_name: str = ''
    recent_translations: List[Dict] = field(default_factory=list)
    last_feeding_time: Optional[str] = None
    max_history: int = 5

    def add_record(self, emotion: str, message: str):
        self.recent_translations.append({
            'time': datetime.now().strftime('%H:%M:%S'),
            'emotion': emotion,
            'message': message,
        })
        if len(self.recent_translations) > self.max_history:
            self.recent_translations = self.recent_translations[-self.max_history:]

    def to_prompt_text(self) -> str:
        parts = [f"宠物类型: {'猫咪' if self.pet_type == 'cat' else '狗狗'}"]
        if self.pet_name:
            parts.append(f"名字: {self.pet_name}")
        parts.append(f"当前时间: {datetime.now().strftime('%H:%M')}")
        if self.last_feeding_time:
            parts.append(f"上次喂食: {self.last_feeding_time}")
        if self.recent_translations:
            history = '; '.join(
                f"{r['time']} {r['emotion']}" for r in self.recent_translations[-3:]
            )
            parts.append(f"最近叫声记录: {history}")
        return '\n'.join(parts)


class LLMTranslator:
    """基于大模型 API 的宠物语言翻译器"""

    def __init__(self, pet_type: str = 'cat',
                 api_key: str = None,
                 base_url: str = None,
                 model: str = None,
                 pet_name: str = ''):
        self.pet_type = pet_type
        self.api_key = api_key or LLM_CONFIG.get('api_key', '')
        self.base_url = base_url or LLM_CONFIG.get('base_url', '')
        self.model = model or LLM_CONFIG.get('model', '')

        self.context = TranslationContext(pet_type=pet_type, pet_name=pet_name)

        # 本地模板翻译器（兜底用）
        self._fallback = PetTranslator(pet_type=pet_type)

        # 初始化 OpenAI 客户端
        self._client = None
        if OPENAI_AVAILABLE and self.api_key:
            try:
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url if self.base_url else None,
                )
            except Exception as e:
                print(f"⚠️ LLM 客户端初始化失败: {e}")

    @property
    def is_available(self) -> bool:
        return self._client is not None and bool(self.api_key)

    def translate(self, analysis: Dict, pet_type_override: str = None) -> TranslationResult:
        """
        将音频分析结果翻译为宠物语言。

        Args:
            analysis: 来自 YAMNetAnalyzer.analyze() 的结果
            pet_type_override: 覆盖宠物类型（自动检测时用）

        Returns:
            TranslationResult
        """
        pet_type = pet_type_override or self.pet_type

        if self.is_available:
            try:
                result = self._translate_via_llm(analysis, pet_type)
                self.context.add_record(result.emotion, result.message)
                return result
            except Exception as e:
                print(f"⚠️ LLM 翻译失败 ({e})，回退到本地模板")

        return self._translate_fallback(analysis, pet_type)

    def _translate_via_llm(self, analysis: Dict, pet_type: str) -> TranslationResult:
        """通过大模型 API 翻译"""
        user_prompt = self._build_user_prompt(analysis, pet_type)

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
            max_tokens=200,
        )

        content = response.choices[0].message.content.strip()

        # 解析 JSON（处理可能被 markdown 包裹的情况）
        if content.startswith('```'):
            content = content.split('\n', 1)[-1].rsplit('```', 1)[0].strip()

        parsed = json.loads(content)

        return TranslationResult(
            pet_type=pet_type,
            emotion=parsed.get('emotion', 'unknown'),
            emotion_name=parsed.get('emotion_name', '未知'),
            message=parsed.get('message', '...'),
            confidence=self._estimate_confidence(analysis),
            timestamp=datetime.now().isoformat(),
            raw_prediction={'llm_response': parsed, 'analysis_method': analysis.get('method')},
        )

    def _build_user_prompt(self, analysis: Dict, pet_type: str) -> str:
        """构建发送给大模型的 user prompt"""
        parts = []

        # 上下文
        parts.append(self.context.to_prompt_text())
        parts.append('')

        # YAMNet 声音分类结果
        top_cats = analysis.get('top_categories', [])
        if top_cats:
            cat_str = ', '.join(f"{c['name']}({c['confidence']:.0%})" for c in top_cats[:5])
            parts.append(f"声音分类结果: {cat_str}")

        # 宠物检测
        pet_det = analysis.get('pet_detection', {})
        if pet_det.get('cat_matches'):
            matches = ', '.join(f"{m['name']}({m['score']:.0%})" for m in pet_det['cat_matches'][:3])
            parts.append(f"猫相关匹配: {matches}")
        if pet_det.get('dog_matches'):
            matches = ', '.join(f"{m['name']}({m['score']:.0%})" for m in pet_det['dog_matches'][:3])
            parts.append(f"狗相关匹配: {matches}")

        # 音频特征
        features = analysis.get('audio_features', {})
        if features:
            parts.append(f"音频时长: {features.get('duration', '?')}秒")
            parts.append(f"能量水平: {features.get('energy_level', '?')}")
            parts.append(f"频率范围: {features.get('frequency_range', '?')}")
            parts.append(f"音高均值: {features.get('pitch_mean', '?')} Hz")
            parts.append(f"音高趋势: {features.get('pitch_trend', '?')}")
            parts.append(f"重复次数: {features.get('repeat_count', '?')}")

        parts.append('')
        parts.append(f"请分析这只{'猫咪' if pet_type == 'cat' else '狗狗'}想表达什么。")

        return '\n'.join(parts)

    def _estimate_confidence(self, analysis: Dict) -> float:
        """根据分析质量估算置信度"""
        pet_det = analysis.get('pet_detection', {})
        method = analysis.get('method', '')

        if method == 'yamnet':
            pet_score = max(pet_det.get('cat_score', 0), pet_det.get('dog_score', 0))
            return min(0.95, max(0.5, pet_score + 0.3))
        else:
            return 0.6

    def _translate_fallback(self, analysis: Dict, pet_type: str) -> TranslationResult:
        """本地模板翻译（断网兜底）"""
        features = analysis.get('audio_features', {})

        # 用音频特征构造一个模拟的分类结果，让旧的 PetTranslator 处理
        energy = features.get('energy_mean', 0.1)
        pitch = features.get('pitch_mean', 500)
        zcr = features.get('zcr_mean', 0.05)
        repeats = features.get('repeat_count', 1)

        if pet_type == 'cat':
            emotion = self._guess_cat_emotion(energy, pitch, zcr, repeats)
            emotions = CAT_EMOTIONS
        else:
            emotion = self._guess_dog_emotion(energy, pitch, zcr, repeats)
            emotions = DOG_EMOTIONS

        prediction = {
            'class': emotion,
            'confidence': 0.5,
            'emotion_info': emotions.get(emotion, {}),
            'all_probabilities': {emotion: 0.5},
        }

        if self._fallback.pet_type != pet_type:
            self._fallback.switch_pet_type(pet_type)

        return self._fallback.translate(prediction)

    def _guess_cat_emotion(self, energy, pitch, zcr, repeats) -> str:
        if zcr > 0.15:
            return 'hiss'
        if pitch < 100:
            return 'purr'
        if repeats >= 3 and energy > 0.05:
            return 'hungry'
        if energy > 0.15:
            return 'yowl'
        if pitch > 800:
            return 'chirp'
        return 'meow'

    def _guess_dog_emotion(self, energy, pitch, zcr, repeats) -> str:
        if energy > 0.2 and repeats <= 2:
            return 'bark_alert'
        if repeats >= 3:
            return 'bark_excited'
        if pitch < 200 and energy > 0.1:
            return 'growl'
        if energy < 0.03:
            return 'whine'
        if pitch > 400:
            return 'pain'
        return 'playful'

    def set_pet_type(self, pet_type: str):
        self.pet_type = pet_type
        self.context.pet_type = pet_type
        self._fallback.switch_pet_type(pet_type)

    def set_last_feeding(self, time_str: str):
        """记录上次喂食时间，供上下文推理用"""
        self.context.last_feeding_time = time_str
