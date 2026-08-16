**Breve descrição do processo de desenvolvimento:**

O sistema foi desenvolvido integrando **visão computacional e inteligência artificial**. Utilizou-se o Teachable Machine para o treinamento de um modelo de aprendizado de máquina com base em imagens de plantas **saudáveis** e **doentes**, gerando um modelo otimizado em TensorFlow Lite (.tflite). O script em Python automatiza o tratamento das imagens (redimensionamento para 224x224 pixels e normalização) e realiza a inferência em lote, gerando um relatório final estruturado em formato JSON (resultados_classificacao.json).

**Tecnologias utilizadas:**

- Python: Linguagem principal para automação e processamento.
- TensorFlow Lite (tf.lite): Motor de inferência leve para execução eficiente do modelo de IA.
- Pillow (PIL) e NumPy: Bibliotecas para manipulação, redimensionamento e transformação numérica de imagens.
- Teachable Machine: Plataforma web utilizada para o treinamento inicial do classificador de imagens.

**Aplicabilidade no agronegócio:**

O projeto atua na automação do monitoramento de cultivos agrícolas, permitindo a detecção rápida e precisa de doenças em plantações por meio de imagens. Isso auxilia produtores na tomada de decisões assertivas, reduções de perdas na lavoura, otimização do uso de defensivos agrícolas e aumento da produtividade através da agricultura de precisão.

# Como Usar

### 1. Pré-requisitos
* Python instalado na sua máquina.
* Bibliotecas necessárias instaladas (`tensorflow`, `pillow`, `numpy`, `h5py`).

### 2. Estrutura do Projeto
Certifique-se de que a pasta do projeto contenha os seguintes arquivos:
* `main.py` (código principal)
* `model_unquant` (modelo de inteligência artificial)
* `labels.txt` (rótulos das categorias)
* Pasta `img/` (contendo as imagens que deseja classificar)

### 3. Execução
Abra o terminal na pasta do projeto e execute o comando:

```bash
python main.py
