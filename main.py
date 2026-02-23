#!/usr/bin/env python3
"""
PetVoice AI - 宠物语音翻译器主程序
实时监听宠物叫声并转换为人类语言
"""

import sys
import argparse
import signal
from typing import Optional

# 添加src到路径
sys.path.insert(0, '.')

from src.audio_processor import AudioProcessor
from src.feature_extractor import FeatureExtractor
from src.pet_classifier import PetClassifier
from src.translator import PetTranslator, TranslationResult
from src.tts_engine import TTSEngine
from config import DETECTION_CONFIG


class PetVoiceTranslator:
    """宠物语音翻译器主类"""
    
    def __init__(self, pet_type: str = 'cat', language: str = 'zh-CN',
                 tts_engine: str = 'gtts', model_path: Optional[str] = None):
        """
        初始化宠物语音翻译器
        
        Args:
            pet_type: 宠物类型，'cat' 或 'dog'
            language: 输出语言
            tts_engine: TTS引擎类型
            model_path: 预训练模型路径
        """
        self.pet_type = pet_type
        self.language = language
        
        # 初始化各模块
        print("🐾 正在初始化 PetVoice AI...")
        
        print("  📦 加载音频处理器...")
        self.audio_processor = AudioProcessor()
        
        print("  📦 加载特征提取器...")
        self.feature_extractor = FeatureExtractor()
        
        print("  📦 加载分类模型...")
        self.classifier = PetClassifier(pet_type=pet_type, model_path=model_path)
        
        print("  📦 加载翻译引擎...")
        self.translator = PetTranslator(pet_type=pet_type)
        
        print("  📦 加载语音合成引擎...")
        self.tts = TTSEngine(engine=tts_engine, language=language)
        
        # 状态
        self.is_running = False
        
        print("✅ PetVoice AI 初始化完成！\n")
    
    def translate_audio(self, audio_data) -> TranslationResult:
        """
        翻译音频数据
        
        Args:
            audio_data: 音频数据
            
        Returns:
            TranslationResult: 翻译结果
        """
        # 预处理
        processed = self.audio_processor.preprocess_audio(audio_data)
        
        # 提取特征
        features = self.feature_extractor.prepare_for_model(processed)
        
        # 分类
        prediction = self.classifier.predict(features)
        
        # 翻译
        result = self.translator.translate(prediction)
        
        return result
    
    def translate_from_file(self, file_path: str) -> TranslationResult:
        """
        从文件翻译
        
        Args:
            file_path: 音频文件路径
            
        Returns:
            TranslationResult: 翻译结果
        """
        print(f"📂 加载音频文件: {file_path}")
        
        # 加载音频
        audio_data, sr = self.audio_processor.load_audio_file(file_path)
        
        # 翻译
        result = self.translate_audio(audio_data)
        
        return result
    
    def translate_and_speak(self, audio_data, blocking: bool = True):
        """
        翻译并朗读
        
        Args:
            audio_data: 音频数据
            blocking: 是否阻塞
        """
        result = self.translate_audio(audio_data)
        
        # 检查置信度
        if result.confidence >= DETECTION_CONFIG['min_confidence']:
            print(f"\n🎯 识别结果: {result}")
            self.tts.speak(result.message, blocking=blocking)
        else:
            print(f"\n❓ 不确定: {result.message} (置信度: {result.confidence:.1%})")
    
    def _on_audio_received(self, audio_data):
        """
        音频接收回调
        
        Args:
            audio_data: 音频数据
        """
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
        print(f"输出语言: {self.language}")
        print("=" * 50)
        print("\n正在监听宠物叫声... (按 Ctrl+C 停止)\n")
        
        try:
            self.audio_processor.start_realtime_recording(self._on_audio_received)
            
            # 保持运行
            while self.is_running:
                import time
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\n\n⏹️ 收到停止信号...")
        finally:
            self.stop_realtime()
    
    def stop_realtime(self):
        """停止实时翻译"""
        self.is_running = False
        self.audio_processor.stop_realtime_recording()
        
        # 打印摘要
        summary = self.translator.get_emotion_summary()
        if summary['total_records'] > 0:
            print("\n" + "=" * 50)
            print("📊 本次会话摘要:")
            print(f"   {summary['message']}")
            print(f"   总共识别: {summary['total_records']} 次")
            print("=" * 50)
    
    def record_and_translate(self, duration: float = 3.0):
        """
        录音并翻译
        
        Args:
            duration: 录音时长
        """
        print(f"\n🎙️ 准备录音 ({duration}秒)...")
        
        # 录音
        audio_data = self.audio_processor.record_audio(duration)
        
        # 翻译并播放
        self.translate_and_speak(audio_data)
    
    def set_pet_type(self, pet_type: str):
        """
        设置宠物类型
        
        Args:
            pet_type: 'cat' 或 'dog'
        """
        self.pet_type = pet_type
        self.classifier = PetClassifier(pet_type=pet_type)
        self.translator.switch_pet_type(pet_type)
        print(f"✅ 切换到: {'🐱 猫咪' if pet_type == 'cat' else '🐕 狗狗'} 模式")


def signal_handler(signum, frame):
    """信号处理器"""
    print("\n接收到中断信号，正在退出...")
    sys.exit(0)


def main():
    """主函数"""
    # 设置信号处理
    signal.signal(signal.SIGINT, signal_handler)
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(
        description='PetVoice AI - 宠物语音翻译器',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                     # 默认猫咪实时模式
  python main.py -p dog              # 狗狗实时模式  
  python main.py -f meow.wav         # 从文件翻译
  python main.py -r 5                # 录制5秒并翻译
  python main.py --tts pyttsx3       # 使用离线TTS引擎
        """
    )
    
    parser.add_argument(
        '-p', '--pet', 
        choices=['cat', 'dog'],
        default='cat',
        help='宠物类型 (默认: cat)'
    )
    
    parser.add_argument(
        '-f', '--file',
        type=str,
        help='从音频文件翻译'
    )
    
    parser.add_argument(
        '-r', '--record',
        type=float,
        help='录制指定秒数的音频并翻译'
    )
    
    parser.add_argument(
        '-l', '--language',
        type=str,
        default='zh-CN',
        help='输出语言 (默认: zh-CN)'
    )
    
    parser.add_argument(
        '--tts',
        choices=['gtts', 'pyttsx3'],
        default='gtts',
        help='TTS引擎 (默认: gtts)'
    )
    
    parser.add_argument(
        '-m', '--model',
        type=str,
        help='预训练模型路径'
    )
    
    parser.add_argument(
        '-v', '--version',
        action='version',
        version='PetVoice AI v1.0.0'
    )
    
    args = parser.parse_args()
    
    # 创建翻译器
    translator = PetVoiceTranslator(
        pet_type=args.pet,
        language=args.language,
        tts_engine=args.tts,
        model_path=args.model
    )
    
    # 根据参数执行
    if args.file:
        # 从文件翻译
        result = translator.translate_from_file(args.file)
        print(f"\n🎯 翻译结果: {result}")
        translator.tts.speak(result.message)
        
    elif args.record:
        # 录音并翻译
        translator.record_and_translate(duration=args.record)
        
    else:
        # 实时模式
        translator.start_realtime()


if __name__ == "__main__":
    main()
