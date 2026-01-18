import re
import json
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from typing import Dict, Any, List

def clean_text(text: str) -> str:
    """Limpeza simples e eficiente para NLP (pipeline-ready)."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def save_json(data: Dict[str, Any], filepath: str):
    """Salva dicionários em JSON indentado."""
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=4, default=str) # default=str para datas/numpy types

def plot_confusion_matrix(y_true, y_pred, classes: List[str], filepath: str):
    """Gera matriz de confusão usando apenas Matplotlib (sem Seaborn)."""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    cax = ax.matshow(cm, cmap=plt.cm.Blues)
    fig.colorbar(cax)

    # Eixos
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="left")
    ax.set_yticklabels(classes)
    
    # Anotações (os números dentro das células)
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('Verdadeiro')
    plt.xlabel('Previsto')
    plt.title('Matriz de Confusão')
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()