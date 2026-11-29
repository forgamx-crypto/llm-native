@echo off
setlocal
cd /d "%~dp0"

set "EXE=%~dp0release-assets\llm-native.exe"
if exist "%~dp0build\llm-native.exe" set "EXE=%~dp0build\llm-native.exe"
if exist "%~dp0llm-native.exe" set "EXE=%~dp0llm-native.exe"

if not exist "%EXE%" (
  echo [ERROR] llm-native.exe not found. Run build.bat or download from GitHub Releases.
  pause
  exit /b 1
)

echo Starting LLM + RAG + Web Search on http://127.0.0.1:8911/ ...
"%EXE%" --models-dir "%~dp0models" --base-dir "%~dp0." --rag-dir "%~dp0rag-docs" --threads 4 %*
