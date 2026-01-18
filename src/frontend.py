import streamlit as st
import requests
import os

# --- CONFIGURAÇÃO ---
# Lê a URL do ambiente ou usa o default (localhost)
API_URL = os.getenv("API_URL", "http://localhost:8000")
TIMEOUT_SEC = 5

st.set_page_config(
    page_title="Text Classifier AI",
    page_icon="🤖",
    layout="centered"
)

# --- FUNÇÕES AUXILIARES ---
def get_api_info():
    """Tenta ligar à API para obter metadados. Não crasha se falhar."""
    try:
        response = requests.get(f"{API_URL}/info", timeout=2)
        if response.status_code == 200:
            return response.json()
    except requests.exceptions.RequestException:
        return None
    return None

def predict_text(text):
    """Envia texto para classificação."""
    try:
        payload = {"text": text}
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=TIMEOUT_SEC)
        response.raise_for_status() # Levanta erro se status != 200
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "Falha de conexão. A API está ligada?"}
    except requests.exceptions.Timeout:
        return {"error": "Timeout. A API demorou demasiado a responder."}
    except requests.exceptions.RequestException as e:
        return {"error": f"Erro na requisição: {e}"}

# --- SIDEBAR (METADATA) ---
with st.sidebar:
    st.header("🔍 Status do Sistema")
    
    metadata = get_api_info()
    
    if metadata:
        st.success("API Online ✅")
        st.markdown("---")
        st.markdown(f"**Modelo:** Logistic Regression (TF-IDF)")
        
        # Mostrar métricas se existirem
        metrics = metadata.get("metrics", {})
        if metrics:
            st.metric("F1 Score (Teste)", value=f"{metrics.get('test_f1_weighted', 0):.4f}")
            st.metric("Acurácia", value=f"{metrics.get('test_accuracy', 0):.4f}")
            
        st.caption(f"Treinado em: {metadata.get('timestamp', 'N/A')}")
        st.caption(f"Versão Sklearn: {metadata.get('versions', {}).get('sklearn', '?')}")
    else:
        st.warning("⚠️ API Offline")
        st.info(f"A tentar ligar a: `{API_URL}`")
        st.markdown("Verifica se o `uvicorn` está a correr no outro terminal.")

# --- ÁREA PRINCIPAL ---
st.title("🤖 Classificador de Texto")
st.markdown("Escreve uma frase abaixo e a IA vai detetar se é **SPAM** ou **HAM** (Legítimo).")

# Input
text_input = st.text_area("Insere o texto aqui:", height=150, placeholder="Ex: Ganhe dinheiro fácil clique aqui...")

if st.button("Classificar Texto", type="primary"):
    if not text_input.strip():
        st.warning("Por favor escreve algum texto antes de classificar.")
    else:
        with st.spinner("A consultar o oráculo digital..."):
            result = predict_text(text_input)

        # Tratamento de Erros de Conexão
        if "error" in result:
            st.error(result["error"])
        else:
            # Lógica de Display (Cores)
            label = result.get("label", "Desconhecido")
            confidence = result.get("confidence")
            time_ms = result.get("processing_time_ms", 0)
            
            # Formatação da confiança
            conf_str = f"{confidence:.1%}" if confidence is not None else "N/A"
            
            # Layout de Colunas para Métricas
            col1, col2, col3 = st.columns(3)
            with col2:
                st.metric("Confiança", conf_str)
            with col3:
                st.metric("Tempo", f"{time_ms} ms")

            # Caixa de Resultado Colorida
            label_lower = label.lower()
            if "spam" in label_lower:
                st.error(f"🚨 RESULTADO: {label.upper()}")
            elif "ham" in label_lower:
                st.success(f"✅ RESULTADO: {label.upper()}")
            else:
                st.info(f"ℹ️ RESULTADO: {label.upper()}")