@echo off
chcp 65001 >nul
title 小说听书工具 - Edge TTS
echo.
echo  ╔══════════════════════════════════════╗
echo  ║        小说听书工具  Edge TTS         ║
echo  ║   基于微软 Edge TTS 智能多角色朗读    ║
echo  ╚══════════════════════════════════════╝
echo.
echo  正在启动服务...
echo  浏览器访问: http://localhost:5000
echo.
echo  Ctrl+C 停止服务
echo.
"C:\Users\admin\AppData\Local\Programs\Python\Python313\python.exe" "%~dp0app.py"
pause
