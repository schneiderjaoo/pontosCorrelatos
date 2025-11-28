#!/usr/bin/env python3
"""
Script para detectar pontos de interesse em duas imagens,
fazer matching entre eles e determinar se são do mesmo local.
"""

import cv2
import numpy as np
import sys
import os


def detect_and_match_points(img1_path, img2_path, output_path='resultado_matching.png'):
    """
    Detecta pontos de interesse em duas imagens e faz matching entre eles.
    
    Args:
        img1_path: Caminho para a primeira imagem
        img2_path: Caminho para a segunda imagem
        output_path: Caminho para salvar a imagem com as linhas de matching
    
    Returns:
        bool: True se as imagens parecem ser do mesmo local, False caso contrário
    """
    
    # Carrega as imagens
    print(f"Carregando imagens: {img1_path} e {img2_path}")
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    
    if img1 is None:
        print(f"Erro: Não foi possível carregar a imagem {img1_path}")
        return False
    
    if img2 is None:
        print(f"Erro: Não foi possível carregar a imagem {img2_path}")
        return False
    
    # Converte para escala de cinza
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    # Inicializa o detector SIFT
    # SIFT é mais robusto que ORB para matching
    print("Detectando pontos de interesse...")
    sift = cv2.SIFT_create()
    
    # Detecta keypoints e descritores
    keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)
    keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)
    
    print(f"Pontos detectados na imagem 1: {len(keypoints1)}")
    print(f"Pontos detectados na imagem 2: {len(keypoints2)}")
    
    if descriptors1 is None or descriptors2 is None:
        print("Erro: Não foi possível extrair descritores das imagens")
        return False
    
    # Faz o matching usando FLANN matcher (mais rápido e preciso)
    print("Fazendo matching entre os pontos...")
    
    # Verifica se há descritores suficientes para matching
    if len(descriptors1) < 2 or len(descriptors2) < 2:
        print("Aviso: Poucos descritores encontrados. Usando matcher alternativo.")
        # Usa BFMatcher como fallback
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(descriptors1, descriptors2, k=2)
    else:
        try:
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            matches = flann.knnMatch(descriptors1, descriptors2, k=2)
        except cv2.error:
            # Fallback para BFMatcher se FLANN falhar
            print("FLANN falhou, usando BFMatcher como alternativa...")
            bf = cv2.BFMatcher()
            matches = bf.knnMatch(descriptors1, descriptors2, k=2)
    
    # Aplica o teste de Lowe's ratio para filtrar bons matches
    # Usa um ratio mais permissivo (0.8) para capturar mais correspondências válidas
    good_matches = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            # Ratio test: mantém apenas matches com distância significativamente menor
            if m.distance < 0.8 * n.distance:
                good_matches.append(m)
        elif len(match_pair) == 1:
            # Se só houver um match, aceita diretamente
            good_matches.append(match_pair[0])
    
    print(f"Bons matches encontrados (após ratio test): {len(good_matches)}")
    
    # Filtro adicional usando RANSAC para encontrar correspondências geométricas consistentes
    if len(good_matches) >= 4:
        # Extrai pontos correspondentes
        src_pts = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        # Tenta encontrar uma homografia usando RANSAC
        try:
            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if mask is not None:
                # Filtra matches usando a máscara do RANSAC
                inlier_matches = [good_matches[i] for i in range(len(good_matches)) if mask[i]]
                print(f"Matches após filtro RANSAC: {len(inlier_matches)}")
                good_matches = inlier_matches
        except:
            print("Não foi possível calcular homografia, usando todos os matches")
    
    # Determina se são do mesmo local baseado em múltiplos critérios
    # 1. Número mínimo de matches (reduzido para 4)
    # 2. Porcentagem de matches em relação aos pontos detectados
    min_matches_threshold = 4
    min_match_percentage = 0.01  # Pelo menos 1% dos pontos da imagem com menos pontos
    
    total_keypoints = min(len(keypoints1), len(keypoints2))
    match_percentage = len(good_matches) / total_keypoints if total_keypoints > 0 else 0
    
    is_same_location = (len(good_matches) >= min_matches_threshold and 
                       match_percentage >= min_match_percentage)
    
    print(f"Porcentagem de matches: {match_percentage*100:.2f}%")
    
    # Desenha os keypoints nas imagens originais
    img1_with_keypoints = cv2.drawKeypoints(
        img1, keypoints1, None, 
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    img2_with_keypoints = cv2.drawKeypoints(
        img2, keypoints2, None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    
    # Cria uma imagem combinada para mostrar os matches
    # Coloca as duas imagens lado a lado
    h1, w1 = img1.shape[:2]
    h2_orig, w2_orig = img2.shape[:2]
    
    # Calcula o scale necessário para ajustar a altura
    scale_h = 1.0
    if h1 != h2_orig:
        scale_h = h1 / h2_orig
    
    # Ajusta o tamanho da segunda imagem para que tenham a mesma altura
    if h1 != h2_orig:
        new_w2 = int(w2_orig * scale_h)
        img2_resized = cv2.resize(img2_with_keypoints, (new_w2, h1))
        w2_final = new_w2
    else:
        img2_resized = img2_with_keypoints
        w2_final = w2_orig
    
    # Cria imagem combinada
    combined = np.hstack((img1_with_keypoints, img2_resized))
    
    # Ajusta as coordenadas dos keypoints da segunda imagem para o novo sistema de coordenadas
    adjusted_keypoints2 = []
    for kp in keypoints2:
        if h1 != h2_orig:
            # Ajusta coordenadas se a imagem foi redimensionada
            adjusted_kp = cv2.KeyPoint(
                kp.pt[0] * scale_h + w1,  # Adiciona offset da primeira imagem
                kp.pt[1] * scale_h,
                kp.size * scale_h,
                kp.angle,
                kp.response,
                kp.octave,
                kp.class_id
            )
        else:
            adjusted_kp = cv2.KeyPoint(
                kp.pt[0] + w1,  # Adiciona offset da primeira imagem
                kp.pt[1],
                kp.size,
                kp.angle,
                kp.response,
                kp.octave,
                kp.class_id
            )
        adjusted_keypoints2.append(adjusted_kp)
    
    # Desenha as linhas conectando os matches
    for match in good_matches:
        pt1 = tuple(map(int, keypoints1[match.queryIdx].pt))
        pt2 = tuple(map(int, adjusted_keypoints2[match.trainIdx].pt))
        
        # Desenha linha
        cv2.line(combined, pt1, pt2, (0, 255, 0), 2)
        # Desenha círculo no ponto
        cv2.circle(combined, pt1, 5, (0, 0, 255), -1)
        cv2.circle(combined, pt2, 5, (0, 0, 255), -1)
    
    # Adiciona texto informativo
    status_text = "MESMO LOCAL" if is_same_location else "LOCAIS DIFERENTES"
    color = (0, 255, 0) if is_same_location else (0, 0, 255)
    cv2.putText(combined, status_text, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.putText(combined, f"Matches: {len(good_matches)}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Salva o resultado
    cv2.imwrite(output_path, combined)
    print(f"Resultado salvo em: {output_path}")
    
    return is_same_location


def main():
    """Função principal"""
    # Define os caminhos das imagens (tenta diferentes variações do nome)
    img1_path = 'image.png'
    
    # Tenta encontrar a segunda imagem com diferentes nomes possíveis
    possible_names = ['image copy.png', 'image_copy.png', 'image-copy.png']
    img2_path = None
    for name in possible_names:
        if os.path.exists(name):
            img2_path = name
            break
    
    if img2_path is None:
        # Lista arquivos PNG disponíveis para debug
        png_files = [f for f in os.listdir('.') if f.endswith('.png')]
        print(f"Erro: Não foi possível encontrar a segunda imagem.")
        print(f"Arquivos PNG encontrados: {png_files}")
        if len(png_files) >= 2:
            # Usa o segundo arquivo PNG encontrado
            png_files.sort()
            img2_path = png_files[1] if png_files[0] == img1_path else png_files[0]
            print(f"Usando: {img2_path}")
        else:
            print(f"Erro: Arquivo não encontrado. Procurando por: {possible_names}")
            sys.exit(1)
    
    # Salva no diretório de output se montado via volume, senão no diretório atual
    if os.path.exists('/app/output'):
        output_path = '/app/output/resultado_matching.png'
    else:
        output_path = '/app/resultado_matching.png'
    
    # Verifica se os arquivos existem
    if not os.path.exists(img1_path):
        print(f"Erro: Arquivo não encontrado: {img1_path}")
        sys.exit(1)
    
    if not os.path.exists(img2_path):
        print(f"Erro: Arquivo não encontrado: {img2_path}")
        sys.exit(1)
    
    # Executa a detecção e matching
    is_same = detect_and_match_points(img1_path, img2_path, output_path)
    
    # Exibe resultado
    print("\n" + "="*50)
    if is_same:
        print("RESULTADO: As duas imagens parecem ser do MESMO LOCAL")
    else:
        print("RESULTADO: As duas imagens parecem ser de LOCAIS DIFERENTES")
    print("="*50)


if __name__ == "__main__":
    main()

