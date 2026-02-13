import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

import matplotlib.pyplot as plt
import seaborn as sns


def mode_impute(series: pd.Series):
    s = series.dropna()
    if s.empty:
        return np.nan
    return s.mode().iloc[0]


def main():
    # Rutas
    project_dir = os.getcwd()
    data_dir = os.path.join(project_dir, "data")
    data_file = os.path.join(data_dir, "agaricus-lepiota.data")

    col_names = [
        "class",
        "cap_shape",
        "cap_surface",
        "cap_color",
        "bruises",
        "odor",
        "gill_attachment",
        "gill_spacing",
        "gill_size",
        "gill_color",
        "stalk_shape",
        "stalk_root",
        "stalk_surface_above_ring",
        "stalk_surface_below_ring",
        "stalk_color_above_ring",
        "stalk_color_below_ring",
        "veil_type",
        "veil_color",
        "ring_number",
        "ring_type",
        "spore_print_color",
        "population",
        "habitat",
    ]

    # Carga preliminar (sin encabezados)
    df = pd.read_csv(
        data_file,
        header=None,
        names=col_names,
        sep=",",
        na_values=["?", "NA", ""],
    )

    # Tratamiento de nulos: imputación por moda
    for c in df.columns:
        if df[c].isna().any():
            df[c] = df[c].fillna(mode_impute(df[c]))

    # Convertir categóricas: en pandas se deja como object/category
    for c in df.columns:
        df[c] = df[c].astype("category")

    # Exploración: distribución por clase
    print("Distribución de hongos por clase:")
    print(df["class"].value_counts())

    # Plot (matplotlib)
    plt.figure(figsize=(5, 4))
    df["class"].value_counts().plot(kind="bar", color=["gold", "tomato"])
    plt.title("Distribución de Hongos por Clase")
    plt.xlabel("Clase (e=comestible, p=venenoso)")
    plt.ylabel("Frecuencia")
    plt.tight_layout()
    plt.show()

    # Barplot (seaborn)
    plt.figure(figsize=(5, 4))
    sns.countplot(data=df, x="class", palette={"e": "gold", "p": "tomato"})
    plt.title("Distribución de Hongos por Clase (seaborn)")
    plt.xlabel("Clase")
    plt.ylabel("Frecuencia")
    plt.tight_layout()
    plt.show()

    # Split 70/30
    X = df.drop(columns=["class"])
    y = df["class"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=1024, stratify=y
    )

    print("\nProporción clase (train):")
    print(y_train.value_counts(normalize=True))
    print("\nProporción clase (test):")
    print(y_test.value_counts(normalize=True))

    # Gráfica de correlación aproximada:
    # Se codifican categorías a códigos enteros y se calcula correlación sobre esos códigos.
    X_train_codes = X_train.apply(lambda s: s.cat.codes)
    corr = X_train_codes.corr(numeric_only=True)

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Correlación (aprox) usando códigos numéricos de categorías")
    plt.tight_layout()
    plt.show()

    # Preprocesamiento OneHot para modelos
    categorical_features = list(X.columns)
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )

    # Modelo ingenuo (baseline)
    baseline = DummyClassifier(strategy="most_frequent")
    baseline_pipe = Pipeline(steps=[("prep", preprocessor), ("clf", baseline)])
    baseline_pipe.fit(X_train, y_train)
    y_pred_base = baseline_pipe.predict(X_test)

    print("\n=== MODELO INGENUO (most_frequent) ===")
    print("Accuracy:", accuracy_score(y_test, y_pred_base))
    print("Confusion matrix (rows=real, cols=pred):\n", confusion_matrix(y_test, y_pred_base, labels=["e", "p"]))
    print(classification_report(y_test, y_pred_base))

    # Modelo GLM binomial equivalente: Regresión logística
    # Nota: usamos solver/liblinear para clasificación binaria.
    logreg = LogisticRegression(max_iter=200, solver="liblinear")
    logreg_pipe = Pipeline(steps=[("prep", preprocessor), ("clf", logreg)])
    logreg_pipe.fit(X_train, y_train)
    y_pred_lr = logreg_pipe.predict(X_test)

    print("\n=== REGRESIÓN LOGÍSTICA (binomial) ===")
    print("Accuracy:", accuracy_score(y_test, y_pred_lr))
    print("Confusion matrix (rows=real, cols=pred):\n", confusion_matrix(y_test, y_pred_lr, labels=["e", "p"]))
    print(classification_report(y_test, y_pred_lr))


if __name__ == "__main__":
    main()
