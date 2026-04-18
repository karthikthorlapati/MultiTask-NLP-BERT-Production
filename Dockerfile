FROM python:3.9-slim
WORKDIR /app

# Install system tools
RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

# Install the necessary libraries
RUN pip install --no-cache-dir fastapi uvicorn onnxruntime prometheus-fastapi-instrumentator python-dotenv transformers mlflow numpy

# Copy your source code into the container
COPY . .

EXPOSE 8000

# The command to start your API
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]