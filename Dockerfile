# Use a lightweight official Python image
FROM python:3.10-slim

# 1. Install system dependencies (OpenCV, curl, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 2. Install Ollama inside Docker
RUN curl -fsSL https://ollama.com/install.sh | sh

# 3. Setup user permissions (MANDATORY for Hugging Face Spaces)
# HF Spaces runs containers as user 1000. We must create this user and give it a home directory
# so PaddleOCR and Ollama have permission to save their downloaded models.
RUN useradd -m -u 1000 user
USER user

# Set environment variables for the new user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    OLLAMA_MODELS=/home/user/.ollama/models

WORKDIR $HOME/app

# 4. Copy requirements and install Python packages
COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 5. Copy the rest of the application files
COPY --chown=user:user . .

# 6. Make start.sh executable
RUN chmod +x start.sh

# 7. Expose port 7860 (Hugging Face default)
EXPOSE 7860

# 8. Run the launcher script
CMD ["./start.sh"]