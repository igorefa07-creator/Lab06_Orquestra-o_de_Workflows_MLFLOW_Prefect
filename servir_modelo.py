import os

import mlflow
import uvicorn
from mlflow.pyfunc import scoring_server

MODEL_URI = "models:/wine-classifier@champion"

mlflow.set_tracking_uri("http://127.0.0.1:5000")

# 1. Baixa o modelo apontado pelo alias @champion
caminho = mlflow.artifacts.download_artifacts(MODEL_URI)
print(f"Modelo {MODEL_URI} baixado em: {caminho}")

# 2. Mesmo app REST do "mlflow models serve"
os.environ[scoring_server._SERVER_MODEL_PATH] = caminho
from mlflow.pyfunc.scoring_server.app import app  # noqa: E402

# 3. API escutando na porta 5001
uvicorn.run(app, host="127.0.0.1", port=5001)
