FROM python:3.13-slim

WORKDIR /app

# Install serving dependencies first (this layer caches unless requirements change)
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Copy the exported model and the API code
COPY artifacts/ ./artifacts/
COPY src/app.py ./app.py

# Document the port the app listens on
EXPOSE 8000

# 0.0.0.0 is REQUIRED so the app is reachable from outside the container

# Shell form (no brackets) so ${PORT} gets expanded by the shell.
# Falls back to 8000 locally, where PORT isn't set.
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}