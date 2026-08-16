import os
import json
from PIL import Image, ImageOps
import numpy as np
import tensorflow as tf

# 1. Configurações de caminhos
MODEL_PATH = 'model_unquant.tflite'
LABELS_PATH = 'labels.txt'
IMAGES_DIR = 'img'
OUTPUT_JSON = 'resultados_classificacao.json'

# 2. Carregar o interpretador do TensorFlow Lite e os rótulos
print("Carregando o modelo TFLite...")
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

with open(LABELS_PATH, 'r', encoding='utf-8') as f:
    class_names = [line.strip() for line in f.readlines()]

# 3. Processamento e classificação das imagens
resultados = []
print("Iniciando a classificação das imagens...")

for arquivo in os.listdir(IMAGES_DIR):
    if arquivo.lower().endswith(('.png', '.jpg', '.jpeg')):
        caminho_imagem = os.path.join(IMAGES_DIR, arquivo)
        
        try:
            # Tratamento da imagem (224x224, RGB)
            image = Image.open(caminho_imagem).convert('RGB')
            image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
            image_array = np.asarray(image)
            
            # Normalização para [-1, 1] padrão do Teachable Machine
            normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
            data = np.expand_dims(normalized_image_array, axis=0)

            # Execução da inferência via TFLite
            interpreter.set_tensor(input_details[0]['index'], data)
            interpreter.invoke()
            prediction = interpreter.get_tensor(output_details[0]['index'])

            index = np.argmax(prediction[0])
            categoria_detectada = class_names[index]
            acuracia = float(prediction[0][index])

            resultados.append({
                'nome_imagem': arquivo,
                'categoria': categoria_detectada,
                'acuracia': round(acuracia, 4)
            })
            print(f"[OK] {arquivo} -> {categoria_detectada} ({acuracia*100:.2f}%)")
            
        except Exception as e:
            print(f"[ERRO] Falha ao processar {arquivo}: {e}")

# 4. Exportação dos resultados para o arquivo JSON
with open(OUTPUT_JSON, 'w', encoding='utf-8') as json_file:
    json.dump(resultados, json_file, indent=4, ensure_ascii=False)

print(f"\nConcluído! Dados exportados com sucesso para '{OUTPUT_JSON}'.")