import sys
import logging
import time
import json
import joblib
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

# Import necessário para o joblib reconstruir o pipeline (por causa do clean_text)
from src.utils import clean_text 
from src.schemas import PredictionRequest, PredictionResponse

# Configuração de Logging Standard
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("api")

# --- LIFESPAN (Startup & Shutdown) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load no Startup (Só acontece uma vez)
    model_path = Path("models/text_clf.joblib")
    meta_path = Path("models/metadata.json")

    logger.info("A iniciar API e a carregar modelos...")

    if not model_path.exists():
        logger.critical(f"Modelo não encontrado em {model_path}")
        raise RuntimeError("Ficheiro de modelo crítico em falta. Abortando startup.")

    try:
        # Carregar Modelo
        app.state.model = joblib.load(model_path)
        logger.info("Modelo carregado com sucesso.")

        # Carregar Metadata
        if meta_path.exists():
            with open(meta_path, 'r') as f:
                app.state.metadata = json.load(f)
        else:
            logger.warning("Metadata não encontrado. Endpoint /info ficará vazio.")
            app.state.metadata = {}
            
    except Exception as e:
        logger.critical(f"Falha fatal ao carregar artefactos: {e}")
        raise RuntimeError(f"Falha no startup: {e}")

    yield
    # Código de shutdown (se necessário) aqui
    logger.info("A encerrar API...")

# --- APP SETUP ---
app = FastAPI(title="Text Classification API", lifespan=lifespan)

# CORS (Permitir tudo em dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- ENDPOINTS ---

@app.get("/info")
async def get_model_info():
    """Retorna metadados do modelo carregado."""
    if not app.state.metadata:
        raise HTTPException(status_code=500, detail="Metadados não disponíveis")
    return app.state.metadata

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    start_time = time.perf_counter()
    
    # Log de entrada seguro (sem printar textos gigantes)
    logger.info(f"Predict request recebido. Text len: {len(request.text)}")

    model = app.state.model
    text = request.text
    
    try:
        # Previsão
        # O modelo espera uma lista/iterable, passamos [text]
        prediction = model.predict([text])[0]
        
        # Confiança (se suportado)
        confidence = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba([text])[0]
            confidence = float(max(probs)) # Pega na maior probabilidade

        # Labels reais (usamos o metadata para mapear se necessário, 
        # mas o pipeline já devolve a string se usámos LabelEncoder antes ou strings diretas.
        # No nosso train.py, o modelo aprendeu classes 0/1 ou strings? 
        # Se usámos LabelEncoder, o predict devolve Inteiros. 
        # Vamos assumir que o train.py usou LabelEncoder mas precisamos reverter.
        
        # FIX RÁPIDO: Se a previsão for int, tentamos converter usando metadata classes
        label_out = str(prediction)
        if isinstance(prediction, (int, float,_np_number_types)) and "classes" in app.state.metadata:
             try:
                 classes = app.state.metadata["classes"]
                 label_out = classes[int(prediction)]
             except IndexError:
                 pass # Fallback para o valor cru

        duration_ms = int((time.perf_counter() - start_time) * 1000)
        
        logger.info(f"Predição: {label_out} | Conf: {confidence} | Tempo: {duration_ms}ms")

        return {
            "label": label_out,
            "confidence": confidence,
            "processing_time_ms": duration_ms
        }

    except Exception as e:
        logger.error(f"Erro na predição: {e}")
        raise HTTPException(status_code=500, detail="Erro interno no processamento do modelo.")

# Helper para detetar tipos numpy (caso o modelo devolva numpy int)
import numpy as np
_np_number_types = (np.integer, np.floating)