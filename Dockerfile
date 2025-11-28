FROM python:3.9-slim

# Instala dependências do sistema necessárias para OpenCV
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Define o diretório de trabalho
WORKDIR /app

# Copia os arquivos de requisitos
COPY requirements.txt .

# Instala as dependências Python
RUN pip install --no-cache-dir -r requirements.txt

# Copia o script e as imagens
COPY detect_points.py .
COPY image.png .
COPY image*.png .

# Executa o script
CMD ["python", "detect_points.py"]

