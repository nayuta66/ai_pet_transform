# PetVoice AI - 宠物语音翻译器

## 项目概述

PetVoice AI 是一个基于人工智能的宠物语音翻译系统，能够实时识别猫狗的叫声，分析其情绪和意图，并将其转换为人类可理解的语音输出。

支持两种推理模式：
- **hybrid 模式（推荐）**：YAMNet 预训练音频模型 + 大模型 API，效果最好
- **local 模式**：本地 CNN/规则引擎 + 模板翻译，离线可用

## 技术架构

### Hybrid 模式（YAMNet + 大模型）

```
┌──────────────────────────────────────────────────────────────────────┐
│                     PetVoice AI v2.0 混合架构                         │
├──────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  本地设备                                           云端              │
│  ┌──────────┐   ┌──────────────┐   ┌────────────┐                   │
│  │ 麦克风   │──▶│ 音频采集模块  │──▶│ YAMNet     │                   │
│  │          │   │ (实时/文件)   │   │ 音频分析   │                   │
│  └──────────┘   └──────────────┘   └─────┬──────┘                   │
│                                          │ 分析结果(JSON)            │
│                                          ▼                           │
│                                   ┌────────────┐   ┌─────────────┐  │
│                                   │ 有网络？    │──▶│ 大模型 API  │  │
│                                   └──────┬─────┘   │ 情绪推理    │  │
│                                     断网 │         │ 自然语言生成 │  │
│                                          ▼         └──────┬──────┘  │
│                                   ┌────────────┐         │          │
│                                   │ 本地规则   │         │          │
│                                   │ 引擎(兜底) │         │          │
│                                   └──────┬─────┘         │          │
│                                          │               │          │
│                                          ▼               ▼          │
│  ┌──────────┐   ┌──────────────┐   ┌────────────────────┐          │
│  │ 扬声器   │◀──│ TTS语音合成  │◀──│ 翻译结果            │          │
│  └──────────┘   └──────────────┘   └────────────────────┘          │
│                                                                       │
└──────────────────────────────────────────────────────────────────────┘
```

### Local 模式（离线）

```
麦克风 → 音频预处理 → 特征提取(librosa) → CNN分类/规则引擎 → 模板翻译 → TTS播放
```

## 核心技术点

### 1. YAMNet 音频分析（hybrid 模式）

Google YAMNet 是在 200 万条 YouTube 音频上预训练的声音分类模型，可识别 521 类声音（含猫叫、狗叫等）。本项目使用 YAMNet 提取：
- 声音类别及置信度（如 Cat 92%, Meow 85%）
- 1024 维音频嵌入向量
- 结构化音频特征（能量、音高、频率范围、重复模式等）

### 2. 大模型 API 翻译（hybrid 模式）

将 YAMNet 的分析结果（JSON）发送给大模型，由大模型结合上下文做情绪推理和自然语言生成。

支持所有 OpenAI 兼容接口：

| 服务商 | base_url | 推荐模型 |
|-------|----------|---------|
| DeepSeek | https://api.deepseek.com/v1 | deepseek-chat |
| OpenAI | https://api.openai.com/v1 | gpt-4o-mini |
| Moonshot | https://api.moonshot.cn/v1 | moonshot-v1-8k |
| 通义千问 | https://dashscope.aliyuncs.com/compatible-mode/v1 | qwen-turbo |

### 3. 音频特征提取

| 特征类型 | 描述 | 用途 |
|---------|------|------|
| **MFCC** (梅尔频率倒谱系数) | 模拟人类听觉系统的频率响应 | 声音模式识别 |
| **Mel频谱图** | 时频域表示 | CNN模型输入 |
| **音高(Pitch)** | 基频变化及趋势 | 情绪强度判断 |
| **能量(RMS)** | 音量大小 | 紧急程度判断 |
| **过零率** | 信号过零次数 | 噪声vs有声判断 |
| **重复模式** | 叫声重复次数 | 持续性需求判断 |

### 4. 宠物情绪/意图分类

#### 猫咪叫声分类（7类）：
- **喵喵叫(Meow)** - 正常交流、打招呼
- **咕噜声(Purr)** - 满足、放松
- **饥饿叫(Hungry)** - 想要食物
- **嘶叫(Hiss)** - 警告、恐惧
- **嚎叫(Yowl)** - 痛苦、发情
- **颤音(Trill)** - 兴奋、问候
- **唧唧声(Chirp)** - 狩猎本能

#### 狗狗叫声分类（8类）：
- **警戒吠叫(Bark Alert)** - 发现异常
- **兴奋吠叫(Bark Excited)** - 开心激动
- **呜咽(Whine)** - 焦虑、需要
- **低吼(Growl)** - 警告、保护
- **嚎叫(Howl)** - 孤独、交流
- **玩耍叫(Playful)** - 邀请玩耍
- **饥饿叫(Hungry)** - 想要食物
- **痛苦叫(Pain)** - 不适、疼痛

### 5. 本地 CNN 模型架构（local 模式）

```
Input: Mel Spectrogram (128 x 128 x 1)
├── Conv2D(32) + BatchNorm + ReLU + MaxPool + Dropout(0.25)
├── Conv2D(64) + BatchNorm + ReLU + MaxPool + Dropout(0.25)
├── Conv2D(128) + BatchNorm + ReLU + MaxPool + Dropout(0.25)
├── Conv2D(256) + BatchNorm + ReLU + GlobalAveragePooling2D
├── Dense(256) + Dropout(0.5)
├── Dense(128) + Dropout(0.3)
└── Output: Dense(num_classes) + Softmax
```

## 目录结构

```
ai_pet_transform/
├── README.md                 # 技术文档
├── requirements.txt          # Python依赖
├── config.py                 # 配置文件（含大模型API配置）
├── setup.sh                  # 快速安装脚本
├── src/
│   ├── __init__.py
│   ├── audio_processor.py    # 音频采集和预处理
│   ├── yamnet_analyzer.py    # YAMNet 音频分析（hybrid模式）
│   ├── llm_translator.py     # 大模型 API 翻译（hybrid模式）
│   ├── feature_extractor.py  # 特征提取（基于librosa）
│   ├── pet_classifier.py     # 本地CNN分类（local模式）
│   ├── translator.py         # 模板翻译引擎（local模式 / 断网兜底）
│   ├── tts_engine.py         # 语音合成
│   └── audio_generator.py    # 合成音频生成（演示和训练用）
├── models/                   # 训练好的模型存放目录
├── data/
│   └── sample_audio/         # 示例音频文件
├── main.py                   # 主程序入口
├── demo.py                   # 演示脚本
└── train_model.py            # 模型训练脚本
```

## 安装与运行

### 环境要求

- Python 3.8+
- macOS / Linux / Windows
- 麦克风设备
- 网络连接（hybrid 模式需要）

### 安装步骤

```bash
# 方式一：一键安装（推荐）
bash setup.sh

# 方式二：手动安装
cd ai_pet_transform
python -m venv venv
source venv/bin/activate  # Linux/macOS
pip install -r requirements.txt

# （可选）安装 YAMNet 支持
pip install tensorflow tensorflow-hub

# 配置大模型 API Key（三种方式任选其一）
export PET_LLM_API_KEY='你的API Key'          # 环境变量
# 或在 config.py 中设置 LLM_CONFIG['api_key']
# 或启动时传入 --api-key 参数
```

### 运行

```bash
# Hybrid 模式（推荐）
python main.py                                # 猫咪实时翻译
python main.py -p dog                         # 狗狗模式
python main.py -f meow.wav                   # 从文件翻译
python main.py -r 5                           # 录制5秒并翻译
python main.py --api-key sk-xxx              # 指定API Key

# Local 模式（离线可用）
python main.py --mode local                   # 纯本地推理
python main.py --mode local --tts pyttsx3    # 完全离线

# 演示
python demo.py                                # 演示完整流程
```

### 硬件集成（项圈设备）

对于实际的宠物项圈硬件，建议使用：

| 组件 | 推荐型号 | 用途 |
|-----|---------|------|
| 主控板 | Raspberry Pi Zero 2W | 运行推理 + 调API |
| 麦克风 | I2S MEMS麦克风 | 高质量音频采集 |
| 扬声器 | 小型蜂鸣器/喇叭 | 语音输出 |
| 电池 | LiPo 500mAh | 供电 |
| 网络 | WiFi / 4G模块 | 连接大模型API |
| 外壳 | 3D打印防水壳 | 保护电路 |

树莓派上推荐使用 hybrid 模式：本地只做录音和 librosa 特征提取（无需 TensorFlow），通过 API 调用大模型完成翻译，资源消耗极低。

## API 接口

### PetVoiceTranslator 类

```python
from main import PetVoiceTranslator

# Hybrid 模式（YAMNet + 大模型）
translator = PetVoiceTranslator(
    pet_type='cat',
    mode='hybrid',
    api_key='your-api-key',
)

# Local 模式（离线）
translator = PetVoiceTranslator(
    pet_type='cat',
    mode='local',
)

# 从文件翻译
result = translator.translate_from_file('meow.wav')
print(result.emotion)       # 'hungry'
print(result.emotion_name)  # '饥饿叫'
print(result.message)       # '主人，我饿了！都叫了好几声了！'
print(result.confidence)    # 0.87

# 实时翻译（Ctrl+C 停止）
translator.start_realtime()
```

## 技术细节

### 音频预处理流程

1. **采样**: 16kHz采样率，单声道
2. **预加重**: 高通滤波，系数0.97
3. **分帧**: 帧长25ms，帧移10ms
4. **加窗**: 汉明窗
5. **特征提取**: MFCC(40维) + Delta + Delta-Delta

### Hybrid 模式数据流

1. 录音 → librosa 提取音频特征（能量、音高、频率、重复模式）
2. （如有TF）YAMNet 分类 521 类声音，提取嵌入向量
3. 结构化分析结果（JSON，约 500 字节）发送给大模型 API
4. 大模型结合音频特征 + 上下文（时间、历史记录）做情绪推理
5. 返回自然语言翻译 → TTS 播放

不传原始音频给API，只传分析结果，既快又省钱。

### 模型训练数据

建议使用以下公开数据集进行模型训练：

- [ESC-50](https://github.com/karolpiczak/ESC-50) - 环境声音分类
- [Cat Meow Dataset](https://zenodo.org/record/4008297) - 猫叫声数据集
- [Dog Bark Dataset](https://www.kaggle.com/datasets) - 狗叫声数据集

## 扩展功能

- [ ] 支持更多宠物类型（鸟类、仓鼠等）
- [ ] 情绪历史记录和趋势分析
- [ ] 手机APP远程监控
- [ ] 多语言支持
- [ ] 自定义训练（个性化适应您的宠物）
- [ ] YAMNet 微调（提升宠物声音分类精度）

## 许可证

MIT License

## 贡献指南

欢迎提交Issue和Pull Request！
