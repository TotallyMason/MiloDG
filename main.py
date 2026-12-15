from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf

app = Flask(__name__)
CORS(app)

interpreter = tf.lite.Interpreter(model_path="model/quickdraw_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

with open("model/labels.txt") as f:
    labels = [line.strip() for line in f if line.strip()]

@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    data = request.get_json()
    img = np.array(data["image"], dtype=np.float32).reshape(1, 28, 28, 1) / 255.0
    img = 1.0 - img
    interpreter.set_tensor(input_details[0]["index"], img)
    interpreter.invoke()
    out = interpreter.get_tensor(output_details[0]["index"])[0]
    idx = int(np.argmax(out))
    return jsonify({"label": labels[idx], "score": float(out[idx])})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
