# 🐾 PetVoice AI - 宠物语音翻译器

## 项目概述

PetVoice AI 是一个基于人工智能的宠物语音翻译系统，能够实时识别猫狗的叫声，分析其情绪和意图，并将其转换为人类可理解的语音输出。

## 技术架构

```
┌─────────────────────────────────────────────────────────────────┐
│                      PetVoice AI 系统架构                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────────┐   │
│  │ 麦克风   │───▶│ 音频采集模块  │───▶│ 音频预处理            │   │
│  │ 输入     │    │ (实时/文件)   │    │ (降噪、分帧、特征提取) │   │
│  └──────────┘    └──────────────┘    └──────────────────────┘   │
│                                               │                  │
│                                               ▼                  │
│                                      ┌──────────────────┐       │
│                                      │ AI 声音分类模型   │       │
│                                      │ (CNN/Transformer) │       │
│                                      └──────────────────┘       │
│                                               │                  │
│                                               ▼                  │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────┐       │
│  │ 扬声器   │◀───│ TTS语音合成  │◀───│ 语义翻译引擎      │       │
│  │ 输出     │    │ (gTTS/pyttsx3)│    │ (情绪→人类语言)   │       │
│  └──────────┘    └──────────────┘    └──────────────────┘       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## 核心技术点

### 1. 音频特征提取

使用以下特征进行声音分析：

| 特征类型 | 描述 | 用途 |
|---------|------|------|
| **MFCC** (梅尔频率倒谱系数) | 模拟人类听觉系统的频率响应 | 声音模式识别 |
| **Mel频谱图** | 时频域表示 | CNN模型输入 |
| **音高(Pitch)** | 基频变化 | 情绪强度判断 |
| **能量(RMS)** | 音量大小 | 紧急程度判断 |
| **过零率** | 信号过零次数 | 噪声vs有声判断 |
| **频谱质心** | 频率分布重心 | 声音"亮度"特征 |

### 2. 宠物情绪/意图分类

#### 猫咪叫声分类（7类）：
- 🐱 **喵喵叫(Meow)** - 正常交流、打招呼
- 😺 **咕噜声(Purr)** - 满足、放松
- 😿 **饥饿叫(Hungry)** - 想要食物
- 😾 **嘶叫(Hiss)** - 警告、恐惧
- 🙀 **嚎叫(Yowl)** - 痛苦、发情
- 😸 **颤音(Trill)** - 兴奋、问候
- 🐈 **唧唧声(Chirp)** - 狩猎本能

#### 狗狗叫声分类（8类）：
- 🐕 **警戒吠叫(Bark Alert)** - 发现异常
- 🐶 **兴奋吠叫(Bark Excited)** - 开心激动
- 😢 **呜咽(Whine)** - 焦虑、需要
- 🦮 **低吼(Growl)** - 警告、保护
- 🐩 **嚎叫(Howl)** - 孤独、交流
- 🎾 **玩耍叫(Playful)** - 邀请玩耍
- 🍖 **饥饿叫(Hungry)** - 想要食物
- 🩹 **痛苦叫(Pain)** - 不适、疼痛

### 3. AI模型架构

```python
# 使用卷积神经网络处理Mel频谱图
Model Architecture:
├── Input: Mel Spectrogram (128 x 128 x 1)
├── Conv2D(32, 3x3) + BatchNorm + ReLU + MaxPool + Dropout(0.25)
├── Conv2D(64, 3x3) + BatchNorm + ReLU + MaxPool + Dropout(0.25)
├── Conv2D(128, 3x3) + BatchNorm + ReLU + MaxPool + Dropout(0.25)
├── Conv2D(256, 3x3) + BatchNorm + ReLU + GlobalAveragePooling2D
├── Dense(256) + BatchNorm + ReLU + Dropout(0.5)
├── Dense(128) + BatchNorm + ReLU + Dropout(0.3)
└── Output: Dense(num_classes) + Softmax
```

## 目录结构

```
ai_pet_transform/
├── README.md                 # 技术文档
├── requirements.txt          # Python依赖
├── config.py                 # 配置文件
├── setup.sh                  # 快速安装脚本
├── src/
│   ├── __init__.py
│   ├── audio_processor.py    # 音频采集和预处理
│   ├── feature_extractor.py  # 特征提取（基于librosa）
│   ├── pet_classifier.py     # AI分类模型（CNN / 规则引擎回退）
│   ├── translator.py         # 语义翻译引擎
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

### 安装步骤

```bash
# 1. 克隆项目
cd ai_pet_transform

# 2. 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/macOS
# 或 venv\Scripts\activate  # Windows

# 3. 安装依赖
pip install -r requirements.txt

# 4. 运行演示
python demo.py

# 5. 运行实时翻译
python main.py
```

### 硬件集成（项圈设备）

对于实际的宠物项圈硬件，建议使用：

| 组件 | 推荐型号 | 用途 |
|-----|---------|------|
| 主控板 | Raspberry Pi Zero 2W | 运行AI推理 |
| 麦克风 | I2S MEMS麦克风 | 高质量音频采集 |
| 扬声器 | 小型蜂鸣器/喇叭 | 语音输出 |
| 电池 | LiPo 500mAh | 供电 |
| 外壳 | 3D打印防水壳 | 保护电路 |

## API 接口

### PetVoiceTranslator 类

```python
from main import PetVoiceTranslator

# 初始化翻译器
translator = PetVoiceTranslator(
    pet_type='cat',      # 'cat' 或 'dog'
    language='zh-CN',    # 输出语言
    tts_engine='gtts'    # TTS引擎: 'gtts'(在线) 或 'pyttsx3'(离线)
)

# 从文件翻译
result = translator.translate_from_file('meow.wav')
print(result.emotion)       # 'hungry'
print(result.emotion_name)  # '饥饿叫'
print(result.message)       # '主人，我饿了！'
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

### 模型训练数据

建议使用以下公开数据集进行模型训练：

- [ESC-50](https://github.com/karolpiczak/ESC-50) - 环境声音分类
- [Cat Meow Dataset](https://zenodo.org/record/4008297) - 猫叫声数据集
- [Dog Bark Dataset](https://www.kaggle.com/datasets) - 狗叫声数据集

### 分类准确率目标

| 分类任务 | 目标准确率 |
|---------|-----------|
| 猫/狗/其他 | >95% |
| 具体情绪分类 | >80% |
| 紧急程度判断 | >85% |

## 扩展功能

- [ ] 支持更多宠物类型（鸟类、仓鼠等）
- [ ] 情绪历史记录和分析
- [ ] 手机APP远程监控
- [ ] 多语言支持
- [ ] 自定义训练（个性化适应您的宠物）

## 许可证

MIT License

## 贡献指南

欢迎提交Issue和Pull Request！

---

🐱🐕 让我们一起理解毛孩子的心声！
