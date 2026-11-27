#!/bin/zsh
# 启动电脑端启动器：让开发板应用页面 /app 一键启动方块识别、表情手势跳舞、语音控制程序。
# 启动器本身不发送运动；机械臂动作仍须在网页上预览限制、勾选确认并开启模式。
cd "${0:A:h}" || exit 1
print '启动电脑端启动器（保持本窗口打开；关闭窗口会停止所有电脑端程序）。'
/usr/bin/open 'http://192.168.137.100:8080/app'
.venv-mac/bin/python -B pc/app_launcher/launcher.py
result=$?
read -r 'reply?按回车关闭此窗口：'
exit "$result"
