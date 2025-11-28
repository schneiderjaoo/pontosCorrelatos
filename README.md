# Detecção de Pontos de Interesse e Matching entre Imagens

Esta aplicação detecta pontos de interesse em duas imagens, faz matching entre eles e determina se as imagens se referem ao mesmo local.

## Como usar

### 1. Construir a imagem Docker:
```bash
docker build -t correlato-pontos .
```

### 2. Executar a aplicação:
```bash
docker run --rm -v $(pwd):/app/output correlato-pontos
```

O resultado será salvo como `resultado_matching.png` no diretório atual.
