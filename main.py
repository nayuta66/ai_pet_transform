#!/usr/bin/env python3
"""
PetVoice AI - 宠物语音翻译器主程序
支持两种推理模式：
  - hybrid: YAMNet 音频分析 + 大模型 API 翻译（推荐）
  - local:  本地 CNN/规则引擎分类 + 模板翻译（离线可用）
"""

import os
import sys
import argparse
import signal
import time
from typing import Optional

sys.path.insert(0, '.')

from src.audio_processor import AudioProcessor
from src.tts_engine import TTSEngine
from src.translator import TranslationResult
from config import DETECTION_CONFIG, LLM_CONFIG


class PetVoiceTranslator:
    """宠物语音翻译器主类"""

    def __init__(self, pet_type: str = 'cat', language: str = 'zh-CN',
                 tts_engine: str = 'gtts', mode: str = 'hybrid',
                 api_key: str = None, llm_model: str = None,
                 model_path: Optional[str] = None):
        """
        Args:
            pet_type: 'cat' 或 'dog'
            language: 输出语言
            tts_engine: TTS 引擎 ('gtts' / 'pyttsx3')
            mode: 推理模式 ('hybrid' / 'local')
            api_key: 大模型 API Key（hybrid 模式需要）
            llm_model: 大模型名称（可选，默认用 config 中的配置）
            model_path: 本地 CNN 模型路径（local 模式可选）
        """
        self.pet_type = pet_type
        self.language = language
        self.mode = mode

        print("🐾 正在初始化 PetVoice AI...")

        print("  📦 加载音频处理器...")
        self.audio_processor = AudioProcessor()

        if mode == 'hybrid':
            self._init_hybrid(pet_type, api_key, llm_model)
        else:
            self._init_local(pet_type, model_path)

        print("  📦 加载语音合成引擎...")
        self.tts = TTSEngine(engine=tts_engine, language=language)

        self.is_running = False
        print("✅ PetVoice AI 初始化完成！\n")

    def _init_hybrid(self, pet_type, api_key, llm_model):
        """初始化混合模式：YAMNet + LLM"""
        from src.yamnet_analyzer import YAMNetAnalyzer
        from src.llm_translator import LLMTranslator

        print("  📦 加载 YAMNet 音频分析器...")
        self.analyzer = YAMNetAnalyzer()

        resolved_key = api_key or os.environ.get('PET_LLM_API_KEY') or LLM_CONFIG.get('api_key', '')

        print("  📦 加载大模型翻译引擎...")
        self.llm_translator = LLMTranslator(
            pet_type=pet_type,
            api_key=resolved_key,
            model=llm_model,
        )

        if self.llm_translator.is_available:
            print(f"  ✅ 大模型 API 已就绪 (模型: {self.llm_translator.model})")
        else:
            print("  ⚠️ 大模型 API 未配置或不可用，将使用本地模板翻译兜底")
            print("     设置方法: export PET_LLM_API_KEY='你的key' 或修改 config.py")

    def _init_local(self, pet_type, model_path):
        """初始化本地模式：CNN + 模板翻译"""
        from src.feature_extractor import FeatureExtractor
        from src.pet_classifier import PetClassifier
        from src.translator import PetTranslator

        print("  📦 加载特征提取器...")
        self.feature_extractor = FeatureExtractor()

        print("  📦 加载分类模型...")
        self.classifier = PetClassifier(pet_type=pet_type, model_path=model_path)

        print("  📦 加载翻译引擎...")
        self.translator = PetTranslator(pet_type=pet_type)

        self.analyzer = None
        self.llm_translator = None

    def translate_audio(self, audio_data) -> TranslationResult:
        """翻译音频数据"""
        if self.mode == 'hybrid':
            return self._translate_hybrid(audio_data)
        else:
            return self._translate_local(audio_data)

    def _translate_hybrid(self, audio_data) -> TranslationResult:
        """混合模式：YAMNet 分析 → 大模型翻译"""
        # 预处理
        processed = self.audio_processor.preprocess_audio(audio_data)

        # YAMNet 分析
        analysis = self.analyzer.analyze(processed)

        # 自动检测宠物类型
        detected_pet = analysis.get('pet_detection', {}).get('pet_type', 'unknown')
        pet_type = detected_pet if detected_pet != 'unknown' else self.pet_type

        # 大模型翻译（断网自动回退到本地模板）
        result = self.llm_translator.translate(analysis, pet_type_override=pet_type)

        return result

    def _translate_local(self, audio_data) -> TranslationResult:
        """本地模式：特征提取 → CNN 分类 → 模板翻译"""
        processed = self.audio_processor.preprocess_audio(audio_data)
        features = self.feature_extractor.prepare_for_model(processed)
        prediction = self.classifier.predict(features)
        return self.translator.translate(prediction)

    def translate_from_file(self, file_path: str) -> TranslationResult:
        """从文件翻译"""
        print(f"📂 加载音频文件: {file_path}")
        audio_data, sr = self.audio_processor.load_audio_file(file_path)
        return self.translate_audio(audio_data)

    def translate_and_speak(self, audio_data, blocking: bool = True):
        """翻译并朗读"""
        result = self.translate_audio(audio_data)

        if result.confidence >= DETECTION_CONFIG['min_confidence']:
            print(f"\n🎯 识别结果: {result}")
            self.tts.speak(result.message, blocking=blocking)
        else:
            print(f"\n❓ 不确定: {result.message} (置信度: {result.confidence:.1%})")

    def _on_audio_received(self, audio_data):
        """音频接收回调"""
        try:
            self.translate_and_speak(audio_data, blocking=True)
        except Exception as e:
            print(f"❌ 处理错误: {e}")

    def start_realtime(self):
        """开始实时翻译"""
        self.is_running = True

        print("=" * 50)
        print("🎙️  PetVoice AI 实时翻译模式")
        print("=" * 50)
        print(f"宠物类型: {'🐱 猫咪' if self.pet_type == 'cat' else '🐕 狗狗'}")
        print(f"推理模式: {'🌐 YAMNet + 大模型' if self.mode == 'hybrid' else '💻 本地 CNN'}")
        print(f"输出语言: {self.language}")
        print("=" * 50)
        print("\n正在监听宠物叫声... (按 Ctrl+C 停止)\n")

        try:
            self.audio_processor.start_realtime_recording(self._on_audio_received)
            while self.is_running:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n\n⏹️ 收到停止信号...")
        finally:
            self.stop_realtime()

    def stop_realtime(self):
        """停止实时翻译"""
        self.is_running = False
        self.audio_processor.stop_realtime_recording()

        # 打印摘要（仅本地模式有历史记录）
        if self.mode == 'local' and hasattr(self, 'translator'):
            summary = self.translator.get_emotion_summary()
            if summary.get('total_records', 0) > 0:
                print("\n" + "=" * 50)
                print("📊 本次会话摘要:")
                print(f"   {summary['message']}")
                print(f"   总共识别: {summary['total_records']} 次")
                print("=" * 50)

    def record_and_translate(self, duration: float = 3.0):
        """录音并翻译"""
        print(f"\n🎙️ 准备录音 ({duration}秒)...")
        audio_data = self.audio_processor.record_audio(duration)
        self.translate_and_speak(audio_data)

    def set_pet_type(self, pet_type: str):
        """切换宠物类型"""
        self.pet_type = pet_type
        if self.mode == 'hybrid' and self.llm_translator:
            self.llm_translator.set_pet_type(pet_type)
        elif self.mode == 'local':
            from src.pet_classifier import PetClassifier
            self.classifier = PetClassifier(pet_type=pet_type)
            self.translator.switch_pet_type(pet_type)
        print(f"✅ 切换到: {'🐱 猫咪' if pet_type == 'cat' else '🐕 狗狗'} 模式")


def signal_handler(signum, frame):
    print("\n接收到中断信号，正在退出...")
    sys.exit(0)


def main():
    signal.signal(signal.SIGINT, signal_handler)

    parser = argparse.ArgumentParser(
        description='PetVoice AI - 宠物语音翻译器',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                          # 混合模式（YAMNet + 大模型）
  python main.py --mode local             # 纯本地模式（离线可用）
  python main.py -p dog                   # 狗狗模式
  python main.py -f meow.wav             # 从文件翻译
  python main.py -r 5                     # 录制5秒并翻译
  python main.py --api-key sk-xxx        # 指定 API Key
  python main.py --tts pyttsx3           # 使用离线TTS引擎

环境变量:
  PET_LLM_API_KEY    大模型 API Key（也可通过 --api-key 或 config.py 设置）
        """
    )

    parser.add_argument('-p', '--pet', choices=['cat', 'dog'], default='cat',
                        help='宠物类型 (默认: cat)')
    parser.add_argument('-f', '--file', type=str, help='从音频文件翻译')
    parser.add_argument('-r', '--record', type=float, help='录制指定秒数的音频并翻译')
    parser.add_argument('-l', '--language', type=str, default='zh-CN', help='输出语言')
    parser.add_argument('--tts', choices=['gtts', 'pyttsx3'], default='gtts', help='TTS引擎')
    parser.add_argument('--mode', choices=['hybrid', 'local'], default='hybrid',
                        help='推理模式: hybrid(YAMNet+大模型) / local(本地CNN)')
    parser.add_argument('--api-key', type=str, help='大模型 API Key')
    parser.add_argument('--llm-model', type=str, help='大模型名称 (如 gpt-4o-mini, deepseek-chat)')
    parser.add_argument('-m', '--model', type=str, help='本地CNN模型路径 (local模式)')
    parser.add_argument('-v', '--version', action='version', version='PetVoice AI v2.0.0')

    args = parser.parse_args()

    translator = PetVoiceTranslator(
        pet_type=args.pet,
        language=args.language,
        tts_engine=args.tts,
        mode=args.mode,
        api_key=args.api_key,
        llm_model=args.llm_model,
        model_path=args.model,
    )

    if args.file:
        result = translator.translate_from_file(args.file)
        print(f"\n🎯 翻译结果: {result}")
        translator.tts.speak(result.message)
    elif args.record:
        translator.record_and_translate(duration=args.record)
    else:
        translator.start_realtime()


if __name__ == "__main__":
    main()
