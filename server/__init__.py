"""Evidence Atlas web app: a FastAPI backend (this package) and a React frontend (web/).

  python -m server [--port 8000]      then open http://127.0.0.1:8000

The backend keeps a SQLite database (data/atlas.db) of research items, jobs and their progress lines,
settings and model usage. Every long action (building a research item, a chat turn) runs as its own
worker process (server/worker.py), so jobs can run side by side, be stopped, and never block the server.
"""
