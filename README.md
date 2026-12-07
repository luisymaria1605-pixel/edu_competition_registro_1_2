# edu_competition_registro_1_2

# ¡Crea tu proyecto grupal aquí!
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

JERARQUIA_EDUCATIVA = {
    'PhD': 8,
    'Candidate of Sciences': 7,
    "Alumnus (Master's)": 6,
    "Student (Master's)": 5,
    'Alumnus (Specialist)': 4,
    "Alumnus (Bachelor's)": 3,
    'Student (Specialist)': 2,
    "Student (Bachelor's)": 1,
    'Undergraduate applicant': 0,
}

COLS_A_BORRAR = [
    'id',
    'bdate',
    'city',
    'last_seen',
    'occupation_name',
    'career_start',
    'career_end',
    'langs',
]


def log1p_puro(x):
  x = max(0.0, float(x))
  if x == 0.0:
    return 0.0
  ln2 = 0.6931471805599453
  val = 1.0 + x
  k = 0
  while val >= 2.0:
    val /= 2.0
    k += 1
  while val < 1.0:
    val *= 2.0
    k -= 1
  u = (val - 1.0) / (val + 1.0)
  u2 = u * u
  term = u
  total = u
  for n in range(3, 25, 2):
    term *= u2
    total += term / n
  return k * ln2 + 2.0 * total


def preparar_features(df_raw):
  df = df_raw.copy()
  df = df.drop(columns=[c for c in COLS_A_BORRAR if c in df.columns])

  df['education_form'] = df['education_form'].fillna('Full-time')
  df['occupation_type'] = df['occupation_type'].fillna('university')
  df['followers_count'] = pd.to_numeric(
      df['followers_count'], errors='coerce'
  ).fillna(0)

  df['occupation_type'] = (df['occupation_type'] != 'university').astype(int)
  df['sex'] = pd.to_numeric(df['sex'], errors='coerce').fillna(1) - 1

  for col in ['life_main', 'people_main']:
    if col in df.columns:
      df[col] = (
          df[col]
          .replace('False', 0)
          .pipe(pd.to_numeric, errors='coerce')
          .fillna(0)
          .astype(int)
      )

  df['education_status'] = (
      df['education_status'].map(JERARQUIA_EDUCATIVA).fillna(-1)
  )
  df = pd.get_dummies(df, columns=['education_form'], dtype=int)
  df = df.fillna(0)
  return df


# ==========================================
# PARTE 1: ENTRENAMIENTO Y EVALUACIÓN
# ==========================================
df_train = pd.read_csv('train.csv')
df_prep = preparar_features(df_train)

X = df_prep.drop('result', axis=1)
y = df_prep['result']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

X_train['followers_count'] = X_train['followers_count'].apply(log1p_puro)
X_test['followers_count'] = X_test['followers_count'].apply(log1p_puro)

sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.transform(X_test)

mejor_k = 5
mejor_acc = 0
for k in [3, 5, 7, 11, 15, 21]:
  knn = KNeighborsClassifier(n_neighbors=k, weights='distance')
  scores = cross_val_score(knn, X_train_scaled, y_train, cv=5, scoring='accuracy')
  if scores.mean() > mejor_acc:
    mejor_acc = scores.mean()
    mejor_k = k

print(f'Mejor k en validación cruzada: {mejor_k} (acc media: {mejor_acc*100:.2f}%)')

modelo_knn = KNeighborsClassifier(n_neighbors=mejor_k, weights='distance')
modelo_knn.fit(X_train_scaled, y_train)
y_pred_knn = modelo_knn.predict(X_test_scaled)

print(f'\n--- KNN (k={mejor_k}) ---')
print(f'Accuracy: {accuracy_score(y_test, y_pred_knn)*100:.2f}%')
print(confusion_matrix(y_test, y_pred_knn))
print(classification_report(y_test, y_pred_knn, digits=4))

rf = RandomForestClassifier(
    n_estimators=200, random_state=42, class_weight='balanced'
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print('\n--- Random Forest (class_weight="balanced") ---')
print(f'Accuracy: {accuracy_score(y_test, y_pred_rf)*100:.2f}%')
print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf, digits=4))


# ==========================================
# PARTE 2: PREDICCIÓN SOBRE TEST.CSV
# ==========================================
X_full = X.copy()
X_full['followers_count'] = X_full['followers_count'].apply(log1p_puro)

sc_full = StandardScaler()
X_full_scaled = sc_full.fit_transform(X_full)

modelo_knn_final = KNeighborsClassifier(n_neighbors=mejor_k, weights='distance')
modelo_knn_final.fit(X_full_scaled, y)

rf_final = RandomForestClassifier(
    n_estimators=200, random_state=42, class_weight='balanced'
)
rf_final.fit(X_full, y)

df_test = pd.read_csv('test.csv')
ids_test = df_test['id'] if 'id' in df_test.columns else None

X_test_final = preparar_features(df_test)
if 'result' in X_test_final.columns:
  X_test_final = X_test_final.drop('result', axis=1)

X_test_final = X_test_final.reindex(columns=X_full.columns, fill_value=0)
X_test_final['followers_count'] = X_test_final['followers_count'].apply(
    log1p_puro
)
X_test_final_scaled = sc_full.transform(X_test_final)

pred_knn_test = modelo_knn_final.predict(X_test_final_scaled)
pred_rf_test = rf_final.predict(X_test_final)

salida = pd.DataFrame({
    'pred_knn': pred_knn_test,
    'pred_rf': pred_rf_test,
})
if ids_test is not None:
  salida.insert(0, 'id', ids_test)

salida.to_csv('predicciones_test.csv', index=False)
print('\nPredicciones guardadas en predicciones_test.csv')

archivo = pd.read_csv("predicciones_test.csv")

registro_1 = archivo.drop("pred_knn", axis=1)
registro_1["result"]= registro_1['pred_rf']
registro_1 = registro_1.drop("pred_rf",axis=1)
registro_1.info()
registro_1.to_csv('registro_1.csv', index=False)
registro_2 = archivo.drop("pred_rf", axis=1)
registro_2["result"]= registro_2['pred_knn']
registro_2 = registro_2.drop("pred_knn",axis=1)
registro_2.to_csv('registro_2.csv', index=False)
