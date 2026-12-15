#!/bin/zsh
# 板端与电脑端各包测试：假设备 + 合成相机，不连接机械臂。语音包优先用独立 Python 3.11.17 环境，没有则用 .venv-mac。
# 用法：zsh tools/run_tests.sh [python解释器]
cd "${0:A:h}/.." || exit 1
PY=${1:-.venv-mac/bin/python}
set -e
set -o pipefail
echo '== 开发板端 Python 测试'
(cd board/tests && PYTHONPATH=..:. ../../$PY -B -m unittest discover -p 'test_*.py' 2>&1 | grep -v '^模拟：\|^实机：' | tail -4)
for package in armlink block_vision gesture lan app_launcher; do
    echo "== 电脑端 $package 测试"
    $PY -B -W ignore -m unittest discover -s "pc/$package/tests" -t pc -p 'test_*.py' 2>&1 | grep -v '^模拟：' | tail -3
done
# 语音同学用独立 Python 3.11.17 环境 pc/voice_control/.venv；本机没有该环境时用 .venv-mac（Python 3.9，分类模型须在本机重新训练）。
VPY=pc/voice_control/.venv/bin/python; [ -x "$VPY" ] || VPY=$PY
echo "== 电脑端 voice_control 测试（$VPY）"
$VPY -B -W ignore -m unittest discover -s pc/voice_control/tests -t . -p 'test_*.py' 2>&1 | grep -v '^模拟：' | tail -3
echo '== 网页脚本测试'
for f in board/tests/*.cjs; do node "$f"; done
for f in home_ui home_dash modes_ui app_ui arm3d; do node --check board/web/$f.js; done && echo '首页/模式页/应用页脚本语法通过'
