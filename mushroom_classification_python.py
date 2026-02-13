import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Cargar datos
print("=== Cargando datos ===")
ruta = 'data/'
archivo = ruta + 'agaricus-lepiota.data'

# Nombres de columnas según UCI
col_names = [
    'class',
    'cap_shape','cap_surface','cap_color','bruises','odor',
    'gill_attachment','gill_spacing','gill_size','gill_color',
    'stalk_shape','stalk_root','stalk_surface_above_ring','stalk_surface_below_ring',
    'stalk_color_above_ring','stalk_color_below_ring',
    'veil_type','veil_color','ring_number','ring_type',
    'spore_print_color','population','habitat'
]

# Cargar dataset
datos = pd.read_csv(archivo, header=None, names=col_names, na_values=['?', 'NA', ''])

print(f"Dimensiones: {datos.shape}")
print(f"\nDistribución de clases:")
print(datos['class'].value_counts())

# Tratamiento de nulos
print("\n=== Tratamiento de nulos ===")
print(f"Valores nulos por columna:")
print(datos.isnull().sum())

# Imputar nulos con la moda
for col in datos.columns:
    if datos[col].isnull().any():
        moda = datos[col].mode()[0]
        datos[col].fillna(moda, inplace=True)
        print(f"Columna {col}: imputados {datos[col].isnull().sum()} nulos con moda '{moda}'")

# Convertir variables categóricas a numéricas
print("\n=== Codificación de variables ===")
le_dict = {}
for col in datos.columns:
    le = LabelEncoder()
    datos[col] = le.fit_transform(datos[col])
    le_dict[col] = le
    print(f"{col}: {len(le.classes_)} niveles")

# Separar features y target
X = datos.drop('class', axis=1)
y = datos['class']

# Split 70/30
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1024, stratify=y
)

print(f"\n=== División train/test ===")
print(f"Train: {X_train.shape[0]} muestras")
print(f"Test: {X_test.shape[0]} muestras")
print(f"Distribución train: {np.bincount(y_train)}")
print(f"Distribución test: {np.bincount(y_test)}")

# Modelo ingenuo (baseline)
print("\n=== Modelo ingenuo (baseline) ===")
clase_mayoritaria = np.bincount(y_train).argmax()
pred_ingenuo = np.full(len(y_test), clase_mayoritaria)

# Matriz de confusión ingenua
mc_ing = confusion_matrix(y_test, pred_ingenuo)
print("Matriz de confusión (modelo ingenuo):")
print(mc_ing)

print("\nReporte (modelo ingenuo):")
print(classification_report(y_test, pred_ingenuo, 
                          target_names=['edible', 'poisonous']))

# Modelo de Regresión Logística
print("\n=== Modelo Regresión Logística ===")
modelo = LogisticRegression(random_state=1024, max_iter=1000)
modelo.fit(X_train, y_train)

# Predicciones
proba = modelo.predict_proba(X_test)[:, 1]  # Probabilidad de clase 1 (poisonous)
pred_glm = (proba >= 0.5).astype(int)

# Matriz de confusión GLM
mc_glm = confusion_matrix(y_test, pred_glm)
print("Matriz de confusión (Regresión Logística):")
print(mc_glm)

print("\nReporte (Regresión Logística):")
print(classification_report(y_test, pred_glm, 
                          target_names=['edible', 'poisonous']))

# Visualizaciones
print("\n=== Generando visualizaciones ===")

# Distribución de clases
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
class_counts = datos['class'].value_counts()
plt.bar(['edible', 'poisonous'], class_counts.values, color=['gold', 'tomato'])
plt.title('Distribución de Hongos por Clase')
plt.ylabel('Frecuencia')

# Matriz de confusión GLM
plt.subplot(1, 2, 2)
sns.heatmap(mc_glm, annot=True, fmt='d', cmap='Blues', 
           xticklabels=['edible', 'poisonous'],
           yticklabels=['edible', 'poisonous'])
plt.title('Matriz de Confusión - Regresión Logística')
plt.ylabel('Real')
plt.xlabel('Predicho')

plt.tight_layout()
plt.savefig('mushroom_results.png', dpi=300, bbox_inches='tight')
plt.show()

# Correlación de variables
plt.figure(figsize=(12, 8))
correlation_matrix = datos.corr()
sns.heatmap(correlation_matrix, cmap='coolwarm', center=0, 
           square=True, linewidths=0.5)
plt.title('Matriz de Correlación')
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n=== Resumen de resultados ===")
print(f"Exactitud modelo ingenuo: {np.mean(y_test == pred_ingenuo):.4f}")
print(f"Exactitud Regresión Logística: {np.mean(y_test == pred_glm):.4f}")
print(f"Mejora: {np.mean(y_test == pred_glm) - np.mean(y_test == pred_ingenuo):.4f}")

# Importancia de características (coeficientes)
print("\n=== Características más importantes ===")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'coefficient': modelo.coef_[0]
})
feature_importance['abs_coefficient'] = abs(feature_importance['coefficient'])
feature_importance = feature_importance.sort_values('abs_coefficient', ascending=False)

print("Top 10 características más influyentes:")
for i, row in feature_importance.head(10).iterrows():
    feature_name = row['feature']
    coef = row['coefficient']
    # Obtener nombre original del nivel
    le = le_dict[feature_name]
    print(f"{feature_name}: {coef:.4f}")

print("\nAnálisis completado. Gráficos guardados como:")
print("- mushroom_results.png")
print("- correlation_matrix.png")
