# 语音控制

## 配置环境

以下命令均在仓库根目录执行。

```shell
uv venv --python 3.11.17 pc/voice_control/.venv
source pc/voice_control/.venv/bin/activate
uv pip install \
  -r pc/voice_control/requirements.txt \
  --build-constraint pc/voice_control/build-constraints.txt
```

- 语音转写需要 WeNet 模型。将 `final.pt`、`train.yaml`、`units.txt` 和 `global_cmvn` 放入 `pc/voice_control/speech_recognition/models/wenet/`。

- 意图分类需要将 `classifier.joblib` 放入 `pc/voice_control/text_classification/models/`。若没有该文件，可按下方步骤训练生成。

## 训练

修改 `pc/voice_control/text_classification/` 下的 `commands.json`、`data/train.jsonl` 或 `data/val.jsonl` 后，重新训练意图分类器。

```shell
python -m pc.voice_control.text_classification.train
```

模型保存到 `pc/voice_control/text_classification/models/classifier.joblib`。

## 测试

```shell
# 用 test.jsonl 评估意图分类
python -m pc.voice_control.text_classification.evaluate

# 运行本地模拟测试
python -m unittest discover -s pc/voice_control/tests -t .

# 转写示例录音
python -m pc.voice_control.speech_recognition.demo pc/voice_control/speech_recognition/data/sample.wav

# 手动输入口令，空行退出
python -m pc.voice_control.tests.test_text_classification
```

## 语音助手方式（唤醒词）

```shell
python -m pc.voice_control.main --listen
```

麦克风常开，按停顿自动切句。先说“你好小智”唤醒（Mac 回应“我在”），之后可以连续说命令；每处理完一句重新计时，10 秒没有说话才结束对话。也可以一口气说“你好小智，开始垃圾分拣”。
未唤醒时说的话会被忽略；命令出错时立即结束对话。唤醒词按同音字匹配（WeNet 常写成“小志”）。`--no-reply` 关闭“我在”的语音回应。
电脑端启动器启动语音程序时默认使用这一方式。
