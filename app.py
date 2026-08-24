import os
import io
import numpy as np
from PIL import Image
from flask import Flask, request, send_file, jsonify, send_from_directory
import onnxruntime as ort

app = Flask(__name__, static_folder=".")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

PROVIDERS = ['DmlExecutionProvider', 'CPUExecutionProvider']
sessions = {}

def list_available_models():
    """Lê a pasta models e retorna os arquivos .onnx encontrados."""
    models = []
    if os.path.exists(MODELS_DIR):
        for f in os.listdir(MODELS_DIR):
            if f.lower().endswith('.onnx'):
                models.append({
                    "id": f,
                    "name": os.path.splitext(f)[0].replace('_', ' ').replace('-', ' ').title()
                })
    return sorted(models, key=lambda x: x["name"])

def get_session(model_filename):
    if model_filename not in sessions:
        model_path = os.path.join(MODELS_DIR, model_filename)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modelo não encontrado: {model_filename}")
        sessions[model_filename] = ort.InferenceSession(model_path, providers=PROVIDERS)
    return sessions[model_filename]

@app.route('/')
def home():
    return send_from_directory('.', 'index.html')

@app.route('/api/models', methods=['GET'])
def get_models():
    """Retorna a lista de modelos ONNX disponíveis na pasta."""
    return jsonify(list_available_models())

@app.route('/api/upscale', methods=['POST'])
def process():
    if 'image' not in request.files:
        return jsonify({"error": "Nenhuma imagem enviada"}), 400

    file = request.files['image']
    model_filename = request.form.get('model')

    if not model_filename:
        return jsonify({"error": "Nenhum modelo selecionado"}), 400

    try:
        session = get_session(model_filename)

        # 1. Pré-processamento
        img = Image.open(file.stream).convert('RGB')
        img_np = np.asarray(img, dtype=np.float32) / 255.0
        img_np = np.transpose(img_np, (2, 0, 1))
        input_tensor = np.expand_dims(img_np, axis=0)

        # 2. Detecção dinâmica de tipo (FP16 vs FP32)
        input_meta = session.get_inputs()[0]
        input_name = input_meta.name
        expected_type = input_meta.type

        if "float16" in expected_type:
            input_tensor = input_tensor.astype(np.float16)
        else:
            input_tensor = input_tensor.astype(np.float32)

        # 3. Inferência DirectML
        raw_output = session.run(None, {input_name: input_tensor})[0][0]

        # 4. Pós-processamento
        output_np = np.transpose(raw_output.astype(np.float32), (1, 2, 0))
        output_np = (output_np * 255.0).clip(0, 255).astype(np.uint8)
        output_img = Image.fromarray(output_np)

        buffer = io.BytesIO()
        output_img.save(buffer, format="PNG")
        buffer.seek(0)
        return send_file(buffer, mimetype='image/png')

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("Servidor rodando em http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)