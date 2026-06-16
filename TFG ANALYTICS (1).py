#!/usr/bin/env python
# coding: utf-8

# In[6]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, accuracy_score)
import warnings
warnings.filterwarnings('ignore')

# Cargar el Excel (ajusta el nombre del archivo si es necesario)
df = pd.read_excel('Variables tfg analytics bueno .xlsx')
# Convertir todas las columnas numéricas del cuestionario




# Renombrar columnas para facilitar el trabajo en Python
df.columns = [
    'ID', 'Edad', 'Genero', 'Nivel_educativo',
    'Exp_total', 'Exp_lujo', 'Area_profesional', 'Nivel_puesto',
    'Interes_lujo', 'Dificultad_acceso', 'Freq_plataformas',
    'Import_networking', 'Percep_falta_plat', 'Interes_comunidad',
    'Interes_plataforma', 'Utilidad_percibida', 'Interes_networking_lujo',
    'Interes_formacion', 'Interes_ofertas',
    'Interes_moda', 'Interes_hoteles', 'Interes_joyeria',
    'Interes_automocion', 'Interes_belleza',
    'Prob_usar_linluxy'
]
cols_numericas = [
    'Edad', 'Exp_total', 'Exp_lujo',
    'Interes_lujo', 'Dificultad_acceso', 'Freq_plataformas',
    'Import_networking', 'Percep_falta_plat', 'Interes_comunidad',
    'Interes_plataforma', 'Utilidad_percibida', 'Interes_networking_lujo',
    'Interes_formacion', 'Interes_ofertas',
    'Interes_moda', 'Interes_hoteles', 'Interes_joyeria',
    'Interes_automocion', 'Interes_belleza', 'Prob_usar_linluxy'
]

for col in cols_numericas:
    df[col] = pd.to_numeric(df[col], errors='coerce')
print("Tipos de datos tras conversion:")
print(df[cols_numericas].dtypes)# Medias de funcionalidades de Linluxy
vars_linluxy = ['Interes_plataforma', 'Utilidad_percibida',
                'Interes_networking_lujo', 'Interes_formacion', 'Interes_ofertas']
medias = df[vars_linluxy].mean()

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(
    ['Interés plataforma', 'Utilidad percibida', 'Networking lujo',
     'Formación lujo', 'Ofertas laborales'],
    medias, color='#2c3e50')
ax.set_xlabel('Puntuación media (1-5)')
ax.set_title('Interés medio en funcionalidades de Linluxy')
ax.set_xlim(0, 5)
for bar, val in zip(bars, medias):
    ax.text(val + 0.05, bar.get_y() + bar.get_height()/2,
            f'{val:.2f}', va='center')
plt.tight_layout()
plt.savefig('fig_funcionalidades.png', dpi=150)
plt.show()

print("Shape:", df.shape)
print(df.dtypes)
print(df.head())


# In[7]:


#APARTADO 5.1
import pandas as pd
import matplotlib.pyplot as plt

# Paso 1: Asegurarse de que Edad es numérica
df['Edad'] = pd.to_numeric(df['Edad'], errors='coerce')

# Paso 2: Crear segmentos de edad
bins = [17, 25, 35, 45, 55, 70]
labels = ['18-25', '26-35', '36-45', '46-55', '56-70']
df['Segmento_edad'] = pd.cut(df['Edad'], bins=bins, labels=labels)

# Paso 3: Crear figura con dos subfiguras
fig = plt.figure(figsize=(13, 5))

# Gráfico 1: barras por segmento de edad
ax1 = fig.add_subplot(1, 2, 1)
df['Segmento_edad'].value_counts().sort_index().plot(
    kind='bar', ax=ax1, color='#2c3e51', edgecolor='white')
ax1.set_title('Distribucion por segmento de edad')
ax1.set_xlabel('Segmento')
ax1.set_ylabel('Numero de encuestados')
ax1.tick_params(axis='x', rotation=0)

# Gráfico 2: tarta por genero
ax2 = fig.add_subplot(1, 2, 2)
df['Genero'].value_counts().plot(
    kind='pie', ax=ax2, autopct='%1.1f%%',
    colors=['#2c3e51', '#e74c3c'], startangle=90)
ax2.set_title('Distribucion por genero')
ax2.set_ylabel('')

plt.tight_layout()
plt.savefig('fig_demografia.png', dpi=150)
plt.show()

print(df['Genero'].value_counts())
print(df['Segmento_edad'].value_counts().sort_index())

orden_educativo = ['Estudiante de grado', 'Grado universitario', 'Máster', 'Doctorado']
 
fig, ax = plt.subplots(figsize=(9, 5))
conteo_edu = df['Nivel_educativo'].value_counts().reindex(orden_educativo)
bars = ax.bar(orden_educativo, conteo_edu.values, color='#2c3e50', edgecolor='white')
ax.set_title('Distribución por nivel educativo', fontsize=13)
ax.set_xlabel('Nivel educativo')
ax.set_ylabel('Número de encuestados')
ax.tick_params(axis='x', rotation=10)
for bar, val in zip(bars, conteo_edu.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4,
            str(val), ha='center', va='bottom', fontsize=10)
plt.tight_layout()
plt.savefig('fig_nivel_educativo.png', dpi=150)
plt.show()
 
print("Distribución por nivel educativo:")
print(df['Nivel_educativo'].value_counts())
#Toma la columna numérica Edad y la convierte en una variable categórica con 5 grupos.
# pd.cut es la función que hace ese corte. Los bins son los límites y los labels son los nombres de los grupos.


# In[8]:


#APARTADO 5.2 
import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Histograma 1: experiencia total
sns.histplot(df['Exp_total'], bins=15, ax=axes[0], color='#2c3e50', kde=True)
axes[0].set_title('Años de experiencia total')
axes[0].set_xlabel('Años')

# Histograma 2: experiencia en lujo
sns.histplot(df['Exp_lujo'], bins=15, ax=axes[1], color='#e74c3c', kde=True)
axes[1].set_title('Años de experiencia en lujo')
axes[1].set_xlabel('Años')

# Gráfico 3: distribución por área profesional
df['Area_profesional'].value_counts().plot(
    kind='barh', ax=axes[2], color='#2c3e50'
)
axes[2].set_title('Distribución por área profesional')
axes[2].set_xlabel('Número de personas')

plt.tight_layout()
plt.savefig('fig_experiencia.png', dpi=150)
plt.show()

print(df[['Exp_total', 'Exp_lujo']].describe().round(2))
print("Porcentaje sin experiencia en lujo:",
      round((df['Exp_lujo'] == 0).sum() / len(df) * 100, 1), "%")
#Genera tres visualizaciones sobre la experiencia: histograma de experiencia total, 
#histograma de experiencia en lujo, y barras horizontales por área profesional. 
#El kde=True añade una curva de densidad sobre el histograma. describe() calcula media, desviación típica, mínimo, máximo y percentiles.


# In[10]:


#APARTADO 5.3 
from scipy.stats import spearmanr 
np.random.seed(42) #pequeño ruido aleatorio para que se pueda ver el gráfico 2
jitter = 0.15
 
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
 
# Gráfico 1: distribución del interés en lujo (sin cambios)
df['Interes_lujo'].value_counts().sort_index().plot(
    kind='bar', ax=axes[0], color='#2c3e50', edgecolor='white')
axes[0].set_title('Interés en trabajar en el sector del lujo (1–5)')
axes[0].set_xlabel('Puntuación')
axes[0].set_ylabel('Número de encuestados')
axes[0].tick_params(axis='x', rotation=0)
 
# Gráfico 2: scatter con jitter
x_jit = df['Interes_lujo'] + np.random.uniform(-jitter, jitter, len(df))
y_jit = df['Dificultad_acceso'] + np.random.uniform(-jitter, jitter, len(df))
 
scatter = axes[1].scatter(
    x_jit, y_jit,
    c=df['Prob_usar_linluxy'],
    cmap='RdYlGn',
    alpha=0.45,
    s=25,
    edgecolors='none'
)
plt.colorbar(scatter, ax=axes[1], label='Prob. usar Linluxy (1–5)')
axes[1].set_title('Interés en lujo vs. Dificultad percibida\n(color = probabilidad de adoptar Linluxy)')
axes[1].set_xlabel('Interés en trabajar en lujo (1–5)')
axes[1].set_ylabel('Dificultad percibida de acceso (1–5)')
axes[1].set_xticks([1, 2, 3, 4, 5])
axes[1].set_yticks([1, 2, 3, 4, 5])
 
plt.tight_layout()
plt.savefig('fig_interes_revisado.png', dpi=150)
plt.show()
 
# Estadísticas de apoyo para citar en el texto
print("Media interés en lujo:", round(df['Interes_lujo'].mean(), 2))
print("Media dificultad percibida:", round(df['Dificultad_acceso'].mean(), 2))
rho, pval = spearmanr(df['Interes_lujo'].dropna(),
                      df.loc[df['Interes_lujo'].notna(), 'Prob_usar_linluxy'])
print(f"Correlación Spearman (Interes_lujo ~ Prob_usar_linluxy): ρ = {rho:.3f}, p = {pval:.4f}")
 
 
 
#El primer gráfico muestra cuántos encuestados dieron cada puntuación del 1 al 5 en la pregunta 
#sobre interés en lujo. El segundo es un diagrama de dispersión (scatter plot) donde cada punto es un encuestado,
#colocado según su interés en lujo (eje X) y su percepción de dificultad (eje Y), y coloreado según su 
#probabilidad de usar Linluxy. El mapa de colores RdYlGn va de rojo (baja probabilidad) a verde (alta probabilidad).


# In[12]:


#APARTADO 5.4
vars_digital = ['Freq_plataformas', 'Import_networking', 'Percep_falta_plat']
labels_digital = ['Frecuencia uso plataformas',
                  'Importancia del networking',
                  'Percepción falta plataformas']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, (var, lab) in enumerate(zip(vars_digital, labels_digital)):
    df[var].value_counts().sort_index().plot(
        kind='bar', ax=axes[i], color='#2c3e50', edgecolor='white')
    axes[i].set_title(lab)
    axes[i].set_xlabel('Puntuación (1-5)')
    axes[i].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig('fig_digital.png', dpi=150)
plt.show()

print(df[vars_digital].mean().round(2))
#Itera sobre tres variables del bloque digital y genera un gráfico de barras para cada una. 
#El zip combina las listas de nombres de variables y etiquetas para procesarlas juntas. 
#Al final imprime la media de cada variable.


# In[13]:


#APARTADO 5.5.1 
# Medias de funcionalidades de Linluxy
vars_linluxy = ['Interes_plataforma', 'Utilidad_percibida',
                'Interes_networking_lujo', 'Interes_formacion', 'Interes_ofertas']
medias = df[vars_linluxy].mean()

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(
    ['Interés plataforma', 'Utilidad percibida', 'Networking lujo',
     'Formación lujo', 'Ofertas laborales'],
    medias, color='#2c3e50')
ax.set_xlabel('Puntuación media (1-5)')
ax.set_title('Interés medio en funcionalidades de Linluxy')
ax.set_xlim(0, 5)
for bar, val in zip(bars, medias):
    ax.text(val + 0.05, bar.get_y() + bar.get_height()/2,
            f'{val:.2f}', va='center')
plt.tight_layout()
plt.savefig('fig_funcionalidades.png', dpi=150)
plt.show()
#Calcula la media de las cinco variables relacionadas con el valor percibido de Linluxy 
#y las representa en un gráfico de barras horizontales. Los números que aparecen al 
#final de cada barra son las medias exactas.


# In[26]:


#APARTADO 5.5.2
# Intereses sectoriales
vars_sectores = ['Interes_moda', 'Interes_hoteles', 'Interes_joyeria',
                 'Interes_automocion', 'Interes_belleza']
medias_sector = df[vars_sectores].mean().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(9, 4))
medias_sector.plot(kind='bar', ax=ax, color='#e74c3c', edgecolor='white')
ax.set_title('Interés medio por subsectores del lujo')
ax.set_ylabel('Puntuación media (1-5)')
ax.set_xticklabels(['Moda', 'Hoteles', 'Joyería', 'Automoción', 'Belleza'], rotation=0)
plt.tight_layout()
plt.savefig('fig_sectores.png', dpi=150)
plt.show()
#Calcula la media de interés por cada uno de los cinco subsectores del lujo y los ordena de mayor a menor.
#sort_values(ascending=False) pone primero el subsector más valorado.


# In[14]:


#APARTADO 5.6 ( NO ESTÁ EN MI TFG)
vars_clustering = ['Interes_plataforma', 'Utilidad_percibida',
                   'Interes_networking_lujo', 'Interes_formacion',
                   'Interes_ofertas', 'Interes_moda', 'Interes_hoteles',
                   'Interes_joyeria', 'Interes_automocion', 'Interes_belleza']

df_clust = df[vars_clustering].dropna()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clust)
#Selecciona las 10 variables de interés para la segmentación, elimina filas con valores 
#nulos (dropna) y las escala con StandardScaler. La normalización convierte todas las variables 
#a una misma escala (media 0, desviación 1) para que ninguna domine el algoritmo por tener valores más grandes.


# In[16]:



#  APARTADO 5.6  CLUSTERING K-MEANS

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Variables seleccionadas para el clustering
vars_clustering = [
    'Interes_plataforma', 'Utilidad_percibida', 'Interes_networking_lujo',
    'Interes_formacion', 'Interes_ofertas',
    'Interes_moda', 'Interes_hoteles', 'Interes_joyeria',
    'Interes_automocion', 'Interes_belleza'
]

df_clust = df[vars_clustering].dropna()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clust)

# ── Método del codo + índice de silueta ──
inertias, silhouettes = [], []
ks = range(2, 8)

for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(ks, inertias, marker='o', color='#2c3e50')
axes[0].set_title('Método del codo')
axes[0].set_xlabel('Número de clústeres (k)')
axes[0].set_ylabel('Inercia')

axes[1].plot(ks, silhouettes, marker='o', color='#e74c3c')
axes[1].set_title('Índice de silueta')
axes[1].set_xlabel('Número de clústeres (k)')
axes[1].set_ylabel('Silhouette score')

plt.tight_layout()
plt.savefig('fig_codo_silueta.png', dpi=150)
plt.show()

print("Inercias:", [round(i, 1) for i in inertias])
print("Siluetas:", [round(s, 3) for s in silhouettes])

# ── Modelo final con k=4 ──
km_final = KMeans(n_clusters=4, random_state=42, n_init=10)
df.loc[df_clust.index, 'cluster'] = km_final.fit_predict(X_scaled)

# Perfil de cada clúster
perfil_clusters = df.groupby('cluster')[
    vars_clustering + ['Prob_usar_linluxy', 'Exp_lujo']
].mean().round(2)
print("\nPerfil medio por clúster:")
print(perfil_clusters)

# ── Gráfico de barras del perfil por clúster ──
fig, ax = plt.subplots(figsize=(13, 6))
perfil_clusters[vars_clustering].T.plot(
    kind='bar', ax=ax, colormap='tab10', edgecolor='white')
ax.set_title('Perfil medio de cada clúster (variables de clustering)')
ax.set_ylabel('Puntuación media (1–5)')
ax.set_xticklabels(
    ['Plataforma', 'Utilidad', 'Networking', 'Formación',
     'Ofertas', 'Moda', 'Hoteles', 'Joyería', 'Automoción', 'Belleza'],
    rotation=25, ha='right'
)
ax.legend(title='Clúster', labels=['Clúster 0', 'Clúster 1',
                                    'Clúster 2', 'Clúster 3'])
ax.set_ylim(0, 5)
plt.tight_layout()
plt.savefig('fig_perfil_clusters.png', dpi=150)
plt.show()

# ── Distribución de la variable objetivo por clúster ──
fig, ax = plt.subplots(figsize=(8, 5))
df.groupby('cluster')['Prob_usar_linluxy'].mean().plot(
    kind='bar', ax=ax, color='#2c3e50', edgecolor='white')
ax.set_title('Probabilidad media de usar Linluxy por clúster')
ax.set_xlabel('Clúster')
ax.set_ylabel('Media Prob_usar_linluxy (1–5)')
ax.tick_params(axis='x', rotation=0)
for i, val in enumerate(df.groupby('cluster')['Prob_usar_linluxy'].mean()):
    ax.text(i, val + 0.03, f'{val:.2f}', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig('fig_adopcion_clusters.png', dpi=150)
plt.show()

# ── Tamaño de cada clúster ──
print("\nTamaño de cada clúster:")
print(df['cluster'].value_counts().sort_index())


# In[18]:


fig, axes = plt.subplots(1, 2, figsize=(13, 5))
df['Adopcion'] = (df['Prob_usar_linluxy'] >= 4).astype(int)
 
# Distribución continua (1-5)
df['Prob_usar_linluxy'].value_counts().sort_index().plot(
    kind='bar', ax=axes[0], color='#2c3e50', edgecolor='white')
axes[0].set_title('Distribución de la variable objetivo (1–5)')
axes[0].set_xlabel('Probabilidad de usar Linluxy')
axes[0].set_ylabel('Número de encuestados')
axes[0].tick_params(axis='x', rotation=0)
 
# Variable dicotomizada
conteo_adopt = df['Adopcion'].value_counts().reindex([0, 1])
axes[1].bar(
    ['No adoptante\n(puntuación 1–3)', 'Adoptante\n(puntuación 4–5)'],
    conteo_adopt.values,
    color=['#e74c3c', '#27ae60'], edgecolor='white'
)
axes[1].set_title('Variable dicotomizada: Adopción de Linluxy')
axes[1].set_ylabel('Número de encuestados')
for i, val in enumerate(conteo_adopt.values):
    axes[1].text(i, val + 5, f'{val}\n({val/10:.1f}%)', ha='center', fontsize=11)
 
plt.tight_layout()
plt.savefig('fig_variable_objetivo.png', dpi=150)
plt.show()
 
print("Distribución variable dicotomizada:")
print(df['Adopcion'].value_counts())
print(f"Tasa de adopción: {df['Adopcion'].mean()*100:.1f}%")


# In[19]:


#APARTADO 6.2 
#Se codifican las variables categóricas (nivel educativo, área profesional y nivel de puesto) en valores numéricos mediante LabelEncoder, ya que los
# algoritmos de machine learning no pueden trabajar directamente con texto.
# Se eliminan las filas con valores nulos (dropna) para garantizar que todos los modelos trabajan sobre el mismo conjunto limpio de datos.
#Se divide la muestra en entrenamiento (80%) y prueba (20%) con train_test_split. El 80% se usa para que el modelo aprenda y el 20% para evaluar si lo que
# ha aprendido funciona con datos que no ha visto antes.
# stratify=y asegura que la proporción de adoptantes sea la misma en ambos subconjuntos, evitando que por azar uno tenga más adoptantes que otro.
#Se normalizan las variables con StandardScaler (media 0, desviación 1) antes de aplicar la regresión logística, ya que este modelo es sensible
# a la escala de las variables. El árbol de decisión no necesita este paso.
# Codificación de variables categóricas
le_edu   = LabelEncoder()
le_area  = LabelEncoder()
le_puesto = LabelEncoder()
 
df['Nivel_educativo_cod']  = le_edu.fit_transform(df['Nivel_educativo'].fillna('Desconocido'))
df['Area_profesional_cod'] = le_area.fit_transform(df['Area_profesional'].fillna('Desconocido'))
df['Nivel_puesto_cod']     = le_puesto.fit_transform(df['Nivel_puesto'].fillna('Desconocido'))
 
vars_modelo = [
    'Edad', 'Exp_total', 'Exp_lujo',
    'Interes_lujo', 'Dificultad_acceso',
    'Freq_plataformas', 'Import_networking', 'Percep_falta_plat',
    'Interes_comunidad', 'Interes_plataforma', 'Utilidad_percibida',
    'Interes_networking_lujo', 'Interes_formacion', 'Interes_ofertas',
    'Interes_moda', 'Interes_hoteles', 'Interes_joyeria',
    'Interes_automocion', 'Interes_belleza',
    'Nivel_educativo_cod', 'Area_profesional_cod', 'Nivel_puesto_cod'
]
 
df_modelo = df[vars_modelo + ['Adopcion']].dropna()
X = df_modelo[vars_modelo]
y = df_modelo['Adopcion']
 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
 
scaler_mod = StandardScaler()
X_train_sc = scaler_mod.fit_transform(X_train)
X_test_sc  = scaler_mod.transform(X_test)
 
print(f"Tamaño entrenamiento : {X_train.shape[0]} observaciones")
print(f"Tamaño prueba        : {X_test.shape[0]} observaciones")
print(f"Tasa de adoptantes (train): {y_train.mean()*100:.1f}%")


# In[22]:


#APARTADO 6.3 
#Se calcula el coeficiente de correlación de Spearman entre cada variable predictora y la variable objetivo. Se usa Spearman en lugar de Pearson
# porque las variables son ordinales (escala 1-5) y no siguen necesariamente una distribución normal, condición que Pearson sí requiere.
#El gráfico de barras horizontales ordena las variables de mayor a menor correlación, facilitando la identificación visual de las más relevantes.
# El heatmap muestra las correlaciones cruzadas entre todas las variables clave, permitiendo detectar si alguna variable predictora está muy correlacionada con otra (multicolinealidad), lo que podría afectar
# a la interpretación de los modelos.
vars_ord = [
    'Interes_lujo', 'Interes_comunidad', 'Percep_falta_plat',
    'Interes_formacion', 'Interes_networking_lujo', 'Utilidad_percibida',
    'Import_networking', 'Freq_plataformas', 'Dificultad_acceso',
    'Interes_plataforma', 'Interes_ofertas',
    'Interes_moda', 'Interes_hoteles', 'Interes_joyeria',
    'Interes_automocion', 'Interes_belleza'
]
 
resultados_corr = []
for var in vars_ord:
    subset = df[['Prob_usar_linluxy', var]].dropna()
    rho, pval = spearmanr(subset['Prob_usar_linluxy'], subset[var])
    resultados_corr.append({
        'Variable': var,
        'Rho_Spearman': round(rho, 3),
        'p-valor': round(pval, 4)
    })
 
df_corr = pd.DataFrame(resultados_corr).sort_values('Rho_Spearman', ascending=False)
print("=== CORRELACIONES SPEARMAN CON LA VARIABLE OBJETIVO ===")
print(df_corr.to_string(index=False))
 
# Gráfico de barras de correlaciones
fig, ax = plt.subplots(figsize=(10, 7))
colores = ['#27ae60' if r > 0 else '#e74c3c' for r in df_corr['Rho_Spearman']]
bars = ax.barh(df_corr['Variable'], df_corr['Rho_Spearman'], color=colores)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Correlación de Spearman (ρ)')
ax.set_title('Correlación de variables con la probabilidad de adoptar Linluxy\n(verde = positiva, rojo = negativa)')
for bar, val in zip(bars, df_corr['Rho_Spearman']):
    offset = 0.005 if val >= 0 else -0.005
    ha = 'left' if val >= 0 else 'right'
    ax.text(val + offset, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', ha=ha, fontsize=9)
plt.tight_layout()
plt.savefig('fig_correlaciones.png', dpi=150)
plt.show()
 
# Heatmap de correlaciones entre variables clave
fig, ax = plt.subplots(figsize=(10, 8))
vars_heatmap = [
    'Interes_lujo', 'Interes_comunidad', 'Percep_falta_plat',
    'Interes_formacion', 'Interes_networking_lujo', 'Utilidad_percibida',
    'Import_networking', 'Interes_plataforma', 'Interes_ofertas',
    'Prob_usar_linluxy'
]
corr_matrix = df[vars_heatmap].corr(method='spearman')
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='Reds',
            center=0, ax=ax, linewidths=0.5,        # ← sin mask=mask
            annot_kws={'size': 9})
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='Reds',
            center=0, mask=mask, ax=ax, linewidths=0.5,
            annot_kws={'size': 9})
ax.set_title('Matriz de correlación de Spearman (variables clave)')
plt.tight_layout()
plt.savefig('fig_heatmap_correlacion.png', dpi=150)
plt.show()
 
 


# In[23]:


# 6.4 A)  REGRESIÓN LOGÍSTICA
# Se usa regresión logística porque la variable objetivo es binaria (0/1). Este modelo estima la probabilidad de que un encuestado sea adoptante
# en función de sus características, y permite cuantificar el peso de cada variable mediante sus coeficientes.
# La matriz de confusión muestra cuántos adoptantes y no adoptantes ha clasificado correctamente el modelo y cuántos ha fallado,
# desglosado en verdaderos positivos, falsos positivos, verdaderos negativos y falsos negativos.
# La curva ROC representa gráficamente la capacidad discriminativa del modelo. El AUC (área bajo la curva) resume ese rendimiento en un único valor entre 0 y 1: cuanto más cercano a 1, mejor
# distingue el modelo entre adoptantes y no adoptantes.
# El gráfico de coeficientes muestra el peso de cada variable en el modelo.
# El color verde indica efecto positivo sobre la adopción (aumenta la probabilidad) y el rojo efecto negativo (la reduce).
log_reg = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
log_reg.fit(X_train_sc, y_train)
 
y_pred_lr = log_reg.predict(X_test_sc)
y_prob_lr = log_reg.predict_proba(X_test_sc)[:, 1]
 
print("=== REGRESIÓN LOGÍSTICA – RESULTADOS ===")
print(f"Accuracy : {accuracy_score(y_test, y_pred_lr):.3f}")
print(f"AUC-ROC  : {roc_auc_score(y_test, y_prob_lr):.3f}")
print()
print(classification_report(y_test, y_pred_lr,
                             target_names=['No adoptante', 'Adoptante']))
 
# Matriz de confusión + curva ROC
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
 
cm_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['No adoptante', 'Adoptante'],
            yticklabels=['No adoptante', 'Adoptante'])
axes[0].set_title('Matriz de confusión – Regresión Logística')
axes[0].set_xlabel('Predicción')
axes[0].set_ylabel('Valor real')
 
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
auc_lr = roc_auc_score(y_test, y_prob_lr)
axes[1].plot(fpr_lr, tpr_lr, color='#2c3e50', lw=2, label=f'AUC = {auc_lr:.3f}')
axes[1].plot([0, 1], [0, 1], 'r--', lw=1, label='Clasificador aleatorio')
axes[1].set_xlabel('Tasa de falsos positivos')
axes[1].set_ylabel('Tasa de verdaderos positivos')
axes[1].set_title('Curva ROC – Regresión Logística')
axes[1].legend()
 
plt.tight_layout()
plt.savefig('fig_logistica_evaluacion.png', dpi=150)
plt.show()
 
# Coeficientes del modelo
coeficientes = pd.Series(log_reg.coef_[0], index=vars_modelo)
coef_abs = coeficientes.abs().sort_values(ascending=True)
 
fig, ax = plt.subplots(figsize=(10, 8))
colores_coef = ['#27ae60' if coeficientes[v] > 0 else '#e74c3c'
                for v in coef_abs.index]
ax.barh(coef_abs.index, coef_abs.values, color=colores_coef)
ax.set_xlabel('|Coeficiente| (magnitud del efecto)')
ax.set_title('Importancia de variables – Regresión Logística\n(verde = efecto positivo, rojo = efecto negativo)')
plt.tight_layout()
plt.savefig('fig_logistica_coeficientes.png', dpi=150)
plt.show()
 
print("Coeficientes con signo (top 10):")
print(coeficientes.sort_values(ascending=False).head(10).round(3))
 


# In[24]:


# 6.4 B)  ÁRBOL DE DECISIÓN
# Se usa un árbol de decisión como segundo modelo porque, a diferencia de la regresión logística, puede capturar relaciones no lineales
# entre variables y su resultado es directamente interpretable en forma de reglas de decisión visuales.
# max_depth=4 limita la profundidad del árbol para evitar el sobreajuste (overfitting), que ocurre cuando el modelo aprende demasiado bien
# los datos de entrenamiento pero falla con datos nuevos.
# min_samples_leaf=30 obliga a que cada nodo final tenga al menos 30 observaciones, garantizando que las reglas del árbol se basen
# en grupos suficientemente representativos y no en casos aislados.
arbol = DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=42)
arbol.fit(X_train, y_train)   # el árbol no requiere escalado
 
y_pred_dt = arbol.predict(X_test)
y_prob_dt = arbol.predict_proba(X_test)[:, 1]
 
print("=== ÁRBOL DE DECISIÓN – RESULTADOS ===")
print(f"Accuracy : {accuracy_score(y_test, y_pred_dt):.3f}")
print(f"AUC-ROC  : {roc_auc_score(y_test, y_prob_dt):.3f}")
print()
print(classification_report(y_test, y_pred_dt,
                             target_names=['No adoptante', 'Adoptante']))
 
# Visualización del árbol
fig, ax = plt.subplots(figsize=(22, 8))
plot_tree(
    arbol,
    feature_names=vars_modelo,
    class_names=['No adoptante', 'Adoptante'],
    filled=True, rounded=True, fontsize=8, ax=ax
)
ax.set_title('Árbol de decisión para la adopción de Linluxy (profundidad máx. = 4)')
plt.tight_layout()
plt.savefig('fig_arbol_decision.png', dpi=150, bbox_inches='tight')
plt.show()
 
# Matriz de confusión + curva ROC árbol
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
 
cm_dt = confusion_matrix(y_test, y_pred_dt)
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Oranges', ax=axes[0],
            xticklabels=['No adoptante', 'Adoptante'],
            yticklabels=['No adoptante', 'Adoptante'])
axes[0].set_title('Matriz de confusión – Árbol de Decisión')
axes[0].set_xlabel('Predicción')
axes[0].set_ylabel('Valor real')
 
fpr_dt, tpr_dt, _ = roc_curve(y_test, y_prob_dt)
auc_dt = roc_auc_score(y_test, y_prob_dt)
axes[1].plot(fpr_dt, tpr_dt, color='#e67e22', lw=2,
             label=f'Árbol – AUC = {auc_dt:.3f}')
axes[1].plot(fpr_lr, tpr_lr, color='#2c3e50', lw=2, linestyle='--',
             label=f'Reg. Logística – AUC = {auc_lr:.3f}')
axes[1].plot([0, 1], [0, 1], 'r--', lw=1, label='Clasificador aleatorio')
axes[1].set_xlabel('Tasa de falsos positivos')
axes[1].set_ylabel('Tasa de verdaderos positivos')
axes[1].set_title('Comparación curvas ROC')
axes[1].legend()
 
plt.tight_layout()
plt.savefig('fig_arbol_evaluacion.png', dpi=150)
plt.show()
 


# In[25]:


#  6.5  EVALUACIÓN DEL MODELO
# Se comparan ambos modelos mediante dos métricas: Accuracy: porcentaje de observaciones clasificadas correctamente
#   sobre el total. Es una métrica sencilla pero puede ser engañosa si las clases están muy desbalanceadas.
# AUC-ROC: mide la capacidad del modelo de distinguir adoptantes de no adoptantes con independencia del umbral de clasificación.
#   Es la métrica más robusta para comparar modelos de clasificación binaria.

# La curva ROC comparativa permite visualizar en un mismo gráfico el rendimiento de ambos modelos y seleccionar el más adecuado.
resultados_modelos = pd.DataFrame({
    'Modelo'  : ['Regresión Logística', 'Árbol de Decisión'],
    'Accuracy': [accuracy_score(y_test, y_pred_lr),
                 accuracy_score(y_test, y_pred_dt)],
    'AUC-ROC' : [roc_auc_score(y_test, y_prob_lr),
                 roc_auc_score(y_test, y_prob_dt)]
})
print("=== COMPARATIVA DE MODELOS ===")
print(resultados_modelos.round(3).to_string(index=False))
 
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(2)
w = 0.3
b1 = ax.bar(x - w/2, resultados_modelos['Accuracy'], w,
            label='Accuracy', color='#2c3e50')
b2 = ax.bar(x + w/2, resultados_modelos['AUC-ROC'],  w,
            label='AUC-ROC',  color='#e74c3c')
ax.set_xticks(x)
ax.set_xticklabels(resultados_modelos['Modelo'])
ax.set_ylim(0, 1)
ax.set_ylabel('Puntuación')
ax.set_title('Comparativa de métricas por modelo')
ax.legend()
for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{bar.get_height():.3f}', ha='center', fontsize=9)
plt.tight_layout()
plt.savefig('fig_comparativa_modelos.png', dpi=150)
plt.show()
 
 


# In[26]:


# 6.6  VARIABLES QUE MÁS INFLUYEN EN LA ADOPCIÓN
# Se analizan las variables más importantes según cada modelo:
# - En el árbol de decisión se usa el índice Gini, que mide cuánto contribuye cada variable a reducir la impureza de los nodos,
#   es decir, cuánto ayuda a separar adoptantes de no adoptantes.
# - En la regresión logística se usa el valor absoluto del coeficiente,que indica la magnitud del efecto de cada variable sobre la
#   probabilidad de adopción, independientemente de su signo.
# Comparar ambos rankings permite identificar qué variables son
# consistentemente importantes en los dos modelos, aportando
# mayor solidez a las conclusiones.
importancias_dt = pd.Series(arbol.feature_importances_, index=vars_modelo)
 
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
 
# Árbol de decisión – Gini
importancias_dt.sort_values(ascending=True).tail(15).plot(
    kind='barh', ax=axes[0], color='#e67e22')
axes[0].set_title('Top 15 variables más importantes\n(Árbol de Decisión – índice Gini)')
axes[0].set_xlabel('Importancia')
 
# Regresión Logística – |coeficiente|
coef_abs.tail(15).plot(kind='barh', ax=axes[1], color='#2c3e50')
axes[1].set_title('Top 15 variables más importantes\n(Regresión Logística – |coeficiente|)')
axes[1].set_xlabel('|Coeficiente|')
 
plt.tight_layout()
plt.savefig('fig_importancia_variables.png', dpi=150)
plt.show()
 
print("Top 10 – Árbol de Decisión:")
print(importancias_dt.sort_values(ascending=False).head(10).round(4))
print()
print("Top 10 – Regresión Logística (|coef|):")
print(coeficientes.abs().sort_values(ascending=False).head(10).round(4))
 
 


# In[31]:



#   7.1  SEGMENTOS CON MAYOR PROBABILIDAD DE ADOPCIÓN
# Se calcula la tasa de adopción media por segmento de edad, nivel educativo y área profesional para identificar qué grupos tienen
# mayor propensión a adoptar Linluxy. Se añade una línea roja discontinua con la media global en cada gráfico para facilitar la comparación: los segmentos por encima
# de esa línea son los más interesantes estratégicamente.
# El gráfico de perfil medio compara las puntuaciones medias de
# adoptantes y no adoptantes en las variables clave, permitiendo
# visualizar de forma directa en qué se diferencian ambos perfiles.
# Eliminar filas con valores no válidos en variables categóricas
df = df[df['Nivel_educativo'] != 'Nivel educativo']
df = df[df['Area_profesional'] != 'Área profesional']
df = df[df['Nivel_puesto'] != 'Nivel del puesto']
print("=== TASA DE ADOPCIÓN POR SEGMENTO DE EDAD ===")
adopcion_edad = df.groupby('Segmento_edad')['Adopcion'].mean() * 100
print(adopcion_edad.round(1))
 
print("\n=== TASA DE ADOPCIÓN POR NIVEL EDUCATIVO ===")
adopcion_edu = df.groupby('Nivel_educativo')['Adopcion'].mean() * 100
print(adopcion_edu.sort_values(ascending=False).round(1))
 
print("\n=== TASA DE ADOPCIÓN POR ÁREA PROFESIONAL ===")
adopcion_area = df.groupby('Area_profesional')['Adopcion'].mean() * 100
print(adopcion_area.sort_values(ascending=False).round(1))
 
# Gráficos de adopción por segmento
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
 
adopcion_edad.plot(kind='bar', ax=axes[0], color='#2c3e50', edgecolor='white')
axes[0].set_title('% Adoptantes por segmento de edad')
axes[0].set_ylabel('% Adoptantes')
axes[0].tick_params(axis='x', rotation=10)
axes[0].axhline(df['Adopcion'].mean()*100, color='red',
                linestyle='--', label='Media global')
axes[0].legend()
 
adopcion_edu.sort_values().plot(kind='barh', ax=axes[1],
                                color='#e74c3c', edgecolor='white')
axes[1].set_title('% Adoptantes por nivel educativo')
axes[1].set_xlabel('% Adoptantes')
axes[1].axvline(df['Adopcion'].mean()*100, color='navy',
                linestyle='--', label='Media global')
axes[1].legend()
 
adopcion_area.sort_values().plot(kind='barh', ax=axes[2],
                                 color='#8e44ad', edgecolor='white')
axes[2].set_title('% Adoptantes por área profesional')
axes[2].set_xlabel('% Adoptantes')
axes[2].axvline(df['Adopcion'].mean()*100, color='navy',
                linestyle='--', label='Media global')
axes[2].legend()
 
plt.tight_layout()
plt.savefig('fig_segmentos_adopcion.png', dpi=150)
plt.show()
 
# Perfil medio adoptante vs. no adoptante
vars_perfil = [
    'Interes_lujo', 'Interes_comunidad',
    'Utilidad_percibida', 'Interes_formacion', 'Interes_networking_lujo',
    'Interes_ofertas', 'Percep_falta_plat', 'Dificultad_acceso'
]
perfil = df.groupby('Adopcion')[vars_perfil].mean().round(2)
perfil.index = ['No adoptante (0)', 'Adoptante (1)']
print("\n=== PERFIL MEDIO: ADOPTANTE vs. NO ADOPTANTE ===")
print(perfil.T.to_string())
 
fig, ax = plt.subplots(figsize=(12, 6))
perfil_T = perfil.T
x = np.arange(len(perfil_T))
width = 0.35
ax.bar(x - width/2, perfil_T['No adoptante (0)'], width,
       label='No adoptante', color='#e74c3c', alpha=0.85)
ax.bar(x + width/2, perfil_T['Adoptante (1)'], width,
       label='Adoptante', color='#27ae60', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(perfil_T.index, rotation=25, ha='right', fontsize=9)
ax.set_ylabel('Valor medio')
ax.set_title('Perfil medio: Adoptante vs. No adoptante de Linluxy')
ax.legend()
plt.tight_layout()
plt.savefig('fig_perfil_adoptante.png', dpi=150)
plt.show()


# In[35]:


#   7.4  MONETIZACIÓN
#        Utilidad percibida por perfil educativo y de puesto
 
utilidad_edu   = df.groupby('Nivel_educativo')['Utilidad_percibida'].mean().sort_values(ascending=False)
utilidad_puesto = df.groupby('Nivel_puesto')['Utilidad_percibida'].mean().sort_values(ascending=False)
 
print("=== UTILIDAD PERCIBIDA POR NIVEL EDUCATIVO ===")
print(utilidad_edu.round(2))
print("\n=== UTILIDAD PERCIBIDA POR NIVEL DE PUESTO ===")
print(utilidad_puesto.round(2))
 
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
 
utilidad_edu.sort_values().plot(kind='barh', ax=axes[0],
                                color='#16a085', edgecolor='white')
axes[0].set_title('Utilidad percibida de Linluxy\npor nivel educativo')
axes[0].set_xlabel('Media (1–5)')
axes[0].axvline(df['Utilidad_percibida'].mean(), color='red',
                linestyle='--', label='Media global')
axes[0].legend()
 
utilidad_puesto.sort_values().plot(kind='barh', ax=axes[1],
                                   color='#2980b9', edgecolor='white')
axes[1].set_title('Utilidad percibida de Linluxy\npor nivel de puesto')
axes[1].set_xlabel('Media (1–5)')
axes[1].axvline(df['Utilidad_percibida'].mean(), color='red',
                linestyle='--', label='Media global')
axes[1].legend()
 
plt.tight_layout()
plt.savefig('fig_monetizacion.png', dpi=150)
plt.show()
 
print("\n✓ Análisis completado. Gráficos guardados.")
 


# In[ ]:




