@echo off
REM OPTIONAL: start a local BGE cross-encoder reranker for hybrid-recall.
REM Serves POST /v1/rerank on http://127.0.0.1:8001 (matches RERANKER_URL default).
REM
REM hybrid-recall works WITHOUT this - reranking is off by default and every
REM search falls back gracefully if the reranker is absent. Only start this if
REM you want to pass rerank=true for extra precision.
REM
REM Requires llama-server with reranking support and a bge-reranker-v2-m3 GGUF
REM in .\models (see models\README.md).
setlocal
cd /d "%~dp0.."
if not defined LLAMA_SERVER_BIN set "LLAMA_SERVER_BIN=llama-server"
if not defined RERANK_MODEL set "RERANK_MODEL=models\bge-reranker-v2-m3-Q8_0.gguf"
if not defined RERANK_PORT set "RERANK_PORT=8001"

"%LLAMA_SERVER_BIN%" -m "%RERANK_MODEL%" --host 127.0.0.1 --port %RERANK_PORT% --reranking -ngl 99 -c 8192 --parallel 1
