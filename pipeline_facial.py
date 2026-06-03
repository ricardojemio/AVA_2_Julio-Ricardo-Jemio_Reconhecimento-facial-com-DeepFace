# Instalar dependências (execute apenas uma vez)
!pip install deepface

import numpy as np
import cv2
from deepface import DeepFace
from google.colab.patches import cv2_imshow
from google.colab import files

# Upload da imagem
uploaded = files.upload()

# Pegar o nome do arquivo enviado
image_path = list(uploaded.keys())[0]

# Ler imagem
img1 = cv2.imread(image_path)

# Verificar se carregou corretamente
if img1 is None:
    print("Erro ao carregar a imagem.")
else:
    # Analisar rosto
    result = DeepFace.analyze(
        img_path = img1,
        actions = ['age', 'gender', 'emotion', 'race'],
        enforce_detection=False
    )

    # Mostrar resultado
    print(result)

    # Exibir imagem
    cv2_imshow(img1)
