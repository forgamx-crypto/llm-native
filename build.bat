@echo off
setlocal
cd /d "%~dp0"
if not exist build mkdir build
g++ -O3 -std=c++17 -march=x86-64 -mavx2 -mfma -mf16c -Wall -Wextra -Wno-unused-function ^
  -static -static-libgcc -static-libstdc++ ^
  src\main.cpp -o build\llm-native.exe ^
  -lws2_32 -ladvapi32 -lshell32 -lsynchronization -lcomdlg32 -lole32 -luuid -lwinhttp
if errorlevel 1 exit /b 1
echo Build succeeded: build\llm-native.exe
