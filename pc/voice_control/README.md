# 语音控制

## 配置环境

在项目根目录执行：

```shell
uv venv --python 3.11.17 pc/voice_control/.venv
uv pip install --python pc/voice_control/.venv/bin/python \
  -r pc/voice_control/requirements.txt \
  --build-constraint pc/voice_control/build-constraints.txt
```

将 WeNet 模型的 `final.pt`、`train.yaml`、`units.txt`、`global_cmvn` 放入 `pc/voice_control/speech_recognition/models/wenet/`。

## 训练

训练数据位于 `pc/voice_control/text_classification/data/`，分别使用 `train.jsonl` 和 `val.jsonl`：

```shell
pc/voice_control/.venv/bin/python -m pc.voice_control.text_classification.train
```

训练结果保存为 `pc/voice_control/text_classification/models/classifier.joblib`。修改数据后需重新训练。

## 测试

在项目根目录执行：

```shell
pc/voice_control/.venv/bin/python -m pc.voice_control.text_classification.evaluate
pc/voice_control/.venv/bin/python -m unittest discover -s pc/voice_control/tests -t .
pc/voice_control/.venv/bin/python -m pc.voice_control.tests.test_text_classification
```

第一条使用 `test.jsonl` 评估意图分类；第二条运行本地模拟测试，不连接机械臂；第三条可对手动输入的口令进行意图分类
