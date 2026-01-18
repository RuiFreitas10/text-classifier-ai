import argparse
import logging
import sys
import joblib
import pandas as pd
import numpy as np
import sklearn
from datetime import datetime
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.preprocessing import LabelEncoder

from src.utils import clean_text, save_json, plot_confusion_matrix

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Treino de Classificador de Texto")
    parser.add_argument('--data', type=str, required=True, help="Caminho CSV")
    parser.add_argument('--text-col', type=str, default='text')
    parser.add_argument('--label-col', type=str, default='label')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    # 1. Carregar Dados
    logger.info(f"A carregar {args.data}...")
    try:
        df = pd.read_csv(args.data)
        if args.text_col not in df.columns or args.label_col not in df.columns:
            raise ValueError(f"Colunas não encontradas.")
    except Exception as e:
        logger.error(f"Erro de leitura: {e}")
        sys.exit(1)

    # 2. Label Encoding (Garante consistência interna)
    le = LabelEncoder()
    y = le.fit_transform(df[args.label_col])
    X = df[args.text_col]
    
    classes_list = le.classes_.tolist() # Mapeamento index -> class string
    logger.info(f"Classes detetadas: {classes_list}")

    # 3. Split
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, stratify=y, random_state=args.seed
        )
    except ValueError as e:
        logger.error(f"Erro no split (dataset demasiado pequeno?): {e}")
        sys.exit(1)

    # 4. Lógica de CV Robusta
    min_samples_class = pd.Series(y_train).value_counts().min()
    n_splits = min(5, min_samples_class)
    
    if n_splits < 2:
        logger.error(f"Dados insuficientes para Cross-Validation. Mínimo por classe no treino: {min_samples_class}")
        sys.exit(1)
        
    logger.info(f"Configuração CV: {n_splits} folds (limitado pelo tamanho das classes)")

    # 5. Baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_score = f1_score(y_test, dummy.predict(X_test), average='weighted')
    logger.info(f"Baseline F1 (Weighted): {dummy_score:.4f}")

    # 6. Pipeline & GridSearch
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(preprocessor=clean_text)),
        ('clf', LogisticRegression(class_weight='balanced', solver='liblinear'))
    ])

    param_grid = {
        'tfidf__ngram_range': [(1, 1), (1, 2)],
        'clf__C': [0.1, 1.0, 10.0]
    }

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
    
    grid_search = GridSearchCV(pipeline, param_grid, cv=cv, scoring='f1_weighted', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_

    # 7. Avaliação Final
    y_pred = best_model.predict(X_test)
    test_f1 = f1_score(y_test, y_pred, average='weighted')
    test_acc = accuracy_score(y_test, y_pred)
    delta_f1 = test_f1 - dummy_score # Correção matemática solicitada

    logger.info("--- RESULTADOS ---")
    logger.info(f"F1: {test_f1:.4f} | Acc: {test_acc:.4f}")
    logger.info(f"Delta F1 vs Baseline: {delta_f1:+.4f}")

    # 8. Guardar Artefactos
    plot_confusion_matrix(y_test, y_pred, classes_list, 'reports/confusion_matrix.png')
    
    # Metadata Rico (Crucial para API)
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "versions": {
            "sklearn": sklearn.__version__,
            "python": sys.version.split()[0]
        },
        "config": vars(args),
        "dataset_stats": {
            "train_size": len(X_train),
            "test_size": len(X_test),
            "n_classes": len(classes_list)
        },
        "classes": classes_list, # Index da lista corresponde ao inteiro do modelo
        "metrics": {
            "test_f1_weighted": test_f1,
            "test_accuracy": test_acc,
            "baseline_f1": dummy_score,
            "delta_f1": delta_f1
        },
        "best_params": grid_search.best_params_
    }
    
    save_json(metadata, 'models/metadata.json')
    joblib.dump(best_model, 'models/text_clf.joblib')
    logger.info("Modelo e metadados guardados em models/")

if __name__ == "__main__":
    main()