import argparse
import joblib
import json
import sys
import pandas as pd
from pathlib import Path
from src.utils import clean_text # Necessário estar importável para o pickle do joblib

def load_artifacts():
    try:
        model = joblib.load('models/text_clf.joblib')
        with open('models/metadata.json', 'r') as f:
            metadata = json.load(f)
        return model, metadata
    except FileNotFoundError:
        print("ERRO: Modelo ou metadata não encontrados. Execute src/train.py primeiro.")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="CLI de Inferência de Texto")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--text', type=str, help="Texto único para classificar")
    group.add_argument('--file', type=str, help="Ficheiro com frases (uma por linha)")
    args = parser.parse_args()

    model, metadata = load_artifacts()
    classes = metadata['classes'] # Lista onde index -> class name

    # Preparar input
    texts = []
    if args.text:
        texts = [args.text]
    elif args.file:
        try:
            with open(args.file, 'r') as f:
                texts = [line.strip() for line in f if line.strip()]
        except Exception as e:
            print(f"Erro ao ler ficheiro: {e}")
            sys.exit(1)

    if not texts:
        print("Nenhum texto para processar.")
        sys.exit(0)

    # Inferência
    # O pipeline já inclui o clean_text, passamos raw strings
    print(f"\n--- A classificar {len(texts)} item(s) ---")
    predictions = model.predict(texts)
    
    # Probabilidades (se suportado)
    try:
        probs = model.predict_proba(texts)
        max_probs = probs.max(axis=1)
    except AttributeError:
        max_probs = [0.0] * len(texts)

    # Output Formatado
    for text, pred_idx, prob in zip(texts, predictions, max_probs):
        label = classes[pred_idx]
        confidence = f"{prob:.2%}" if prob > 0 else "N/A"
        # Truncar texto longo para display
        display_text = (text[:60] + '..') if len(text) > 60 else text
        print(f"[{label.upper()}] (Conf: {confidence}) :: {display_text}")

if __name__ == "__main__":
    main()