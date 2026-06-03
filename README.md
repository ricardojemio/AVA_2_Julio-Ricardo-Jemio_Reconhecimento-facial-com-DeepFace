# AVA_2_Julio-Ricardo-Jemio_Reconhecimento-facial-com-DeepFace
# Pipeline de Detecção e Análise de Atributos Faciais com DeepFace

## 🎯 Objetivo
Implementar um pipeline funcional de detecção e análise de atributos faciais utilizando a biblioteca open-source **DeepFace** em ambiente Python através do **Google Colab**. 
A meta consistiu em:
* Executar o carregamento dinâmico de múltiplas imagens de teste (`NORMAL`, `ALEGRE`, `ZANGADO`, `TRISTE` e `CURIOSO`).
* Processar as características geométricas e de textura dos rostos capturados.
* Extrair estimativas preditivas associadas a quatro variáveis fundamentais: idade (*age*), género (*gender*), estado emocional dominante (*emotion*) e etnia/grupo racial (*race*).
---
## 🔬 Metodologia
A metodologia baseou-se no desenvolvimento de um script em Python estruturado para contornar a necessidade de configurações de hardware locais complexas, utilizando os recursos de computação em nuvem hospedados no Google Colab.

### Explicação do Código
Para compreender como a inteligência artificial processou as imagens fornecidas, o algoritmo pode ser dividido logicamente em quatro blocos de funcionamento:

1. **Preparação e Importação (Passo 1):** O comando `!pip install deepface` descarrega a biblioteca dos repositórios para a máquina virtual do Google Colab. Em seguida, os comandos `import` trazem os módulos necessários. A biblioteca `cv2` (OpenCV) cuida da leitura física das imagens, enquanto a `DeepFace` ativa os modelos matemáticos de redes neurais profundas pré-treinadas.
2. **Entrada da Imagem (Passos 2 e 3):** A função `files.upload()` abre uma caixa de diálogo para carregar os ficheiros `.jpeg` armazenados localmente. O comando `cv2.imread()` descodifica esses ficheiros, transformando-os numa matriz numérica de pixels (canais BGR) legível para o interpretador Python.
3. **Análise Facial por Deep Learning (Passos 4 e 5):** Após validar que a imagem foi carregada com sucesso, a função central `DeepFace.analyze()` recebe a matriz de pixels. O parâmetro `actions` define os alvos analíticos: idade, género, estado emocional e etnia. 
   > ⚠️ **Nota Crítica:** O comando `enforce_detection=False` é um parâmetro crítico de tolerância, impedindo o bloqueio do script caso uma imagem secundária esteja mal iluminada, desfocada ou num ângulo desfavorável.
4. **Exibição (Passos 6 e 7):** O script usa o módulo `pprint` para organizar o dicionário de saída com formatação limpa e recorre ao `cv2_imshow` para imprimir a imagem processada diretamente no corpo do notebook.
---
## 📊 Análise dos Resultados

### Observações Principais
* **Estabilidade de Género:** O classificador demográfico de género provou ser o mais robusto, assinalando *"Man"* em todas as instâncias primárias com precisão superior a 99%.
* **Variações Emocionais e Ruído:** Observou-se uma variação esperada na deteção de micro expressões afetivas. Na imagem `ZANGADO`, o modelo principal associou a expressão ao *"Medo"* (`fear` - 51.16%), o que indica que traços geométricos de sobrancelhas franzidas e olhos semi-abertos partilham assinaturas matemáticas semelhantes na base de dados de treino do modelo.
### Tabela de Métricas Obtidas
| Imagem Analisada | Idade Estimada | Género Dominante (Confiança) | Emoção Dominante (Confiança) | Etnia/Raça Dominante (Confiança) | Confiança da Detecção |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Triste** | 33 anos | Homem (99.87%) | Triste / Sad (51.41%) | Asiática (64.59%) | 91% |
| **Alegre** | 29 anos | Homem (99.67%) | Feliz / Happy (96.96%) | Branca (23.75%) | 94% |
| **Zangado** | 27 anos | Homem (99.77%) | Medo / Fear (51.16%) | Branca (77.05%) | 94% |
| **Neutro** | 32 anos | Homem (99.92%) | Neutro / Neutral (80.68%) | Asiática (39.23%) | 94% |
| **Curioso** | 32 anos | Homem (99.89%) | Triste / Sad (88.93%) | Asiática (39.75%) | 96% |
---
## 💡 Conclusão
A realização desta atividade prática permitiu consolidar os conceitos teóricos de redes neurais convolucionais (CNNs) aplicadas à robótica autónoma e à visão computacional. A biblioteca DeepFace confirmou o seu elevado nível de abstração e eficiência, permitindo extrair dados biométricos complexos em tempo real com uma estrutura de código simplificada.

As métricas geradas evidenciam que o sistema é perfeitamente viável para ser integrado em **arquiteturas de robôs de atendimento ao público** ou **robótica assistiva**, permitindo que uma máquina modifique o seu comportamento dinamicamente ou personalize as suas respostas de voz e ações ao identificar o perfil demográfico (idade e género) e a resposta emocional imediata do utilizador interagente.
