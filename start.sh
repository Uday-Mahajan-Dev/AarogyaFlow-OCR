#!/bin/bash

echo "Starting AarogyaFlow OCR Microservice..."

# 1. Start Ollama service in the background
ollama serve &

# 2. Wait a few seconds for Ollama to initialize
echo "⏳ Waiting for Ollama to start..."
sleep 5

# 3. Pull required models (downloads to container cache)
echo "📥 Pulling Qwen2.5-VL (Vision) model..."
ollama pull qwen2.5vl:3b

echo "📥 Pulling Qwen2.5 (Text) model..."
ollama pull qwen2.5:3b

echo "✅ Models ready!"

# 4. Start FastAPI server on HF Spaces default port 7860
echo "🚀 Starting FastAPI Server..."
exec uvicorn app:app --host 0.0.0.0 --port 7860