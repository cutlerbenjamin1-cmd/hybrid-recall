@echo off
REM Start the hybrid-recall memory service (TCP daemon, default 127.0.0.1:8767).
REM Override the embedding endpoint with EMBED_SERVER_URL if it isn't on :8000.
REM Override the port with MEMORY_PORT.
cd /d "%~dp0.."
python tools\memory_service.py %*
