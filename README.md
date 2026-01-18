## Como Usar

### 1. Treinar o Modelo
Limpa, treina, valida e gera artefactos em `models/` e `reports/`.
```bash
python src/train.py --data data/dataset.csv --text-col text --label-col label

# 🤖 Text Classifier AI (Spam vs Ham)

Um sistema end-to-end de Machine Learning para classificação de texto, desenhado com uma arquitetura de microsserviços robusta.

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-orange.svg)

## 📋 Sobre o Projeto

Este projeto demonstra um pipeline completo de ML em produção, não apenas um modelo isolado. O sistema é composto por três módulos principais:
1.  **Engine de Treino:** Pipeline `scikit-learn` com TF-IDF e Regressão Logística, incluindo validação cruzada e serialização.
2.  **API REST:** Backend em `FastAPI` que carrega o modelo em memória no startup (lifespan events) para inferência de baixa latência (<50ms).
3.  **Frontend:** Interface `Streamlit` interativa para demonstração em tempo real e visualização de metadados.

## 🏗️ Arquitetura

```text
text_classification_project/
├── data/                # Dataset CSV
├── models/              # Artefactos serializados (.joblib + metadata.json)
├── src/
│   ├── train.py         # Script de treino e validação
│   ├── app.py           # API FastAPI (Backend)
│   ├── frontend.py      # Streamlit (Frontend)
│   ├── schemas.py       # Validação Pydantic
│   └── utils.py         # Funções auxiliares
└── requirements.txt     # Dependências
