
# Python base image
FROM python:3.11-slim

# Working directory
WORKDIR /app

# Environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY app.py .
COPY train.py .
COPY Housing.csv .

# Train and generate model files
RUN python train.py

# Expose port
EXPOSE 8000

# Start application
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
