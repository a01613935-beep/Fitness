import numpy as np
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

st.write(''' # Predicción de Fitness ''')

st.header('Datos del ejemplo simulado')

def user_input_features():

    Horas_sueno = st.number_input(
        'Horas de sueño:', min_value=4.0,
        max_value=12.0, value=8.0, step=0.5)

    Calidad_nutricional = st.number_input(
        'Calidad nutricional:', min_value=0.0,
        max_value=10.0, value=5.0, step=0.1)

    Indice_actividad = st.number_input(
        'Índice de actividad:', min_value=1.0,
        max_value=5.0, value=3.0, step=0.1)

    Fuma = st.selectbox('¿Fuma?', ['No', 'Sí'])

    Fuma = 1 if Fuma == 'Sí' else 0

    user_input_data = {
        'sleep_hours': Horas_sueno,
        'nutrition_quality': Calidad_nutricional,
        'activity_index': Indice_actividad,
        'smokes': Fuma
    }

    features = pd.DataFrame(user_input_data, index=[0])

    return features

df = user_input_features()

datos = pd.read_csv('Fitness_Classification.csv')

# Limpieza de datos
datos['smokes'] = datos['smokes'].map({
    'yes': 1,
    'no': 0,
    '1': 1,
    '0': 0
})

# Variables independientes y dependiente
X = datos[['sleep_hours',
           'nutrition_quality',
           'activity_index',
           'smokes']]

y = datos['is_fit']

# División de datos
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Árbol de decisión
modelo = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('tree', DecisionTreeClassifier(
        max_depth=4,
        random_state=42
    ))
])

modelo.fit(X_train, y_train)

# Predicción
st.subheader('Resultado de la clasificación')

if st.button('Predecir'):
    prediccion = modelo.predict(df)

    if prediccion[0] == 1:
        st.write('Etiqueta simulada: En forma')
    else:
        st.write('Etiqueta simulada: No en forma')

st.caption('Modelo académico basado en datos simulados. No evalúa la salud ni la condición física real de una persona.')
