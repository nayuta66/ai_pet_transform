#!/bin/bash
# PetVoice AI 快速安装脚本

echo "🐾 PetVoice AI 安装脚本"
echo "========================"

# 检查Python版本
python3 --version 2>/dev/null || {
    echo "❌ 请先安装Python 3.8+"
    exit 1
}

# 创建虚拟环境
echo ""
echo "📦 创建虚拟环境..."
python3 -m venv venv

# 激活虚拟环境
echo "📦 激活虚拟环境..."
source venv/bin/activate

# 安装依赖
echo ""
echo "📦 安装依赖包..."
pip install --upgrade pip

# 核心依赖
pip install numpy

# 音频处理
pip install librosa soundfile

# 尝试安装pyaudio (可能需要系统依赖)
echo ""
echo "📦 安装音频录制依赖..."
if [[ "$OSTYPE" == "darwin"* ]]; then
    brew install portaudio 2>/dev/null || echo "提示: 如果pyaudio安装失败，请运行 'brew install portaudio'"
elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
    sudo apt-get install -y portaudio19-dev python3-pyaudio 2>/dev/null || echo "提示: 如果pyaudio安装失败，请运行 'sudo apt-get install portaudio19-dev'"
fi
pip install pyaudio || echo "⚠️ pyaudio安装失败，实时录音功能可能不可用"

# 大模型 API（hybrid 模式）
echo ""
echo "📦 安装大模型 API 依赖..."
pip install openai

# TTS
echo ""
echo "📦 安装语音合成依赖..."
pip install gTTS pyttsx3

# 音频播放
pip install pygame || pip install playsound

# TTS 离线引擎系统依赖（Linux / 树莓派）
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    sudo apt-get install -y espeak mpg123 2>/dev/null || echo "提示: espeak/mpg123 用于离线语音播放"
fi

# 深度学习 (可选)
echo ""
read -p "是否安装TensorFlow（用于 YAMNet 模型或训练自定义 CNN）? [y/N] " install_tf
if [[ "$install_tf" =~ ^[Yy]$ ]]; then
    echo "📦 安装TensorFlow..."
    pip install tensorflow tensorflow-hub
fi

echo ""
echo "========================"
echo "✅ 安装完成！"
echo ""
echo "使用方法:"
echo "  source venv/bin/activate             # 激活虚拟环境"
echo "  python demo.py                       # 运行演示"
echo "  python main.py                       # 混合模式（需要 API Key）"
echo "  python main.py --mode local          # 纯本地模式（离线可用）"
echo "  python main.py --help                # 查看帮助"
echo ""
echo "混合模式配置 API Key:"
echo "  export PET_LLM_API_KEY='你的key'"
echo "  或修改 config.py 中的 LLM_CONFIG"
echo ""
