import requests
import json

# Test 1: Check if Ollama is running
try:
    response = requests.get("http://localhost:11434")
    print("✓ Ollama is running:", response.text)
except Exception as e:
    print("✗ Ollama connection failed:", e)
    exit()

# Test 2: Try to generate text
try:
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2",
            "prompt": "Say hello",
            "stream": False
        },
        timeout=60
    )
    print("✓ Generation response:", response.json())
except Exception as e:
    print("✗ Generation failed:", e)