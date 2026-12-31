"""
Server launcher for Cognitive-Utility-Aware Adaptive XAI Framework.
Starts the FastAPI backend and serves the interactive presentation UI.
"""

import uvicorn
import os
import sys

# Ensure current directory is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"\n" + "="*70)
    print("  COGNITIVE-UTILITY-AWARE ADAPTIVE XAI FRAMEWORK")
    print("  Dayananda Sagar University — AI & ML Department")
    print(f"  Starting local server at: http://{host}:{port}")
    print("="*70 + "\n")
    uvicorn.run("app.main:app", host=host, port=port, log_level="info")
