# Web Mining - Trabajo práctico 3 - Sistemas de Recomendación

Vamos a evaluar diferentes sistemas de recomendación usando los datasets
de Amazon (<https://amazon-reviews-2023.github.io/>).

En particular, para este ejercicio vamos a usar lps dataset de
electrodomésticos (Appliances) y moda (Fashion).

Para las recomendaciones vamos a usar la biblioteca Surprise
<https://surprise.readthedocs.io/en/stable/index.html>

## Tareas de este TP

El objetivo de este TP es que adquiera algo de experiencia aplicando
sistemas de recomendacion a datos reales.

Para eso, implemente todo lo que dice \[ACA IMPLEMENTAR\]

1.  Implemente el EDA de los datos
2.  Implemente la evaluacion de los resultados de recomendación
    simulando arranque en frío (Cold start). ¿Qué tan buenas son las
    recomendaciones, mirando lo que realmente hizo el usuario después?

## Instalar dependencias

``` python
!pip install numpy==1.26.4
!pip install pandas==2.1.4
!pip install matplotlib==3.10.6
!pip install scikit-learn==1.7.2
!pip install scipy==1.11.1
!pip install cython==3.1.4
!pip install scikit-surprise==1.1.4
```

``` python
from surprise import SVD, KNNWithMeans, SlopeOne, BaselineOnly, Reader, dataset, accuracy
import pandas as pd
import numpy as np
import matplotlib as plt


import warnings
warnings.filterwarnings('ignore')
%matplotlib inline
```

## Descargar los datasets
``` python
!wget https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Amazon_Fashion.jsonl.gz
!yes | gunzip Amazon_Fashion.jsonl.gz
```

``` python
!wget https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Appliances.jsonl.gz
!yes | gunzip Appliances.jsonl.gz
```

## Leer el dataset de Amazon

Cada linea es una calificacion de us usuario a un items, en json.

``` python
DATASET_FILE='Appliances.jsonl'
```
``` python
amazon_df = pd.read_json(DATASET_FILE, lines=True, orient='columns')
amazon_df.head()
```
Renombrar algunas columnas para que sea mas facil acordarse que
contienen.
``` python
amazon_df.rename(columns= {'user_id': 'customerID','asin': 'productID','reviewerName':'custumerName',
                                'overall':'ratings','unixReviewTime':'timestamp',
                               'reviewTime':'customerReviewTime'}, inplace=True)
amazon_df.head()
```
Quedarnos con las columnas que vamos a usar para recomendar

``` python
amazon_full = amazon_df.copy()
amazon_df = amazon_df[['customerID','productID','rating']]
amazon_df.head()
```

## Análisis Exploratorio
Histograma con la cantidad de reviews por cada valor de rating e
Histograma con la cantidad de ratings por cliente, mostrando los 50 con
más ratings.
``` python
import matplotlib.pyplot as plt
import numpy as np

def plot_clientes_con_mas_ratings(data):
    # ====== Gráfico 1: distribución de ratings ======
    rating_counts = data['rating'].value_counts().sort_index()

    plt.figure(figsize=(8, 6))
    plt.bar(rating_counts.index, rating_counts.values, align='center', alpha=0.7)
    plt.xlabel('Rating')
    plt.ylabel('Número de Reviews')
    plt.title('Distribución de Ratings')
    plt.xticks(rating_counts.index)
    plt.show()

    # ====== Gráfico 2: top 50 clientes con más ratings ======
    ratings_per_customer = data['customerID'].value_counts()
    top50 = ratings_per_customer.head(50)

    customer_names = top50.index.astype(str).tolist()
    customer_ratings = top50.values.tolist()

    fig = plt.figure(figsize=(12, 6))
    y_pos = np.arange(len(customer_names))
    plt.bar(y_pos, customer_ratings, align='center', alpha=0.7)
    plt.xticks(y_pos, customer_names, rotation=90)
    plt.ylabel('Cantidad de Calificaciones')
    plt.title('Top 50 usuarios que más calificaron')
    plt.show()

# Llamada a la función
plot_clientes_con_mas_ratings(amazon_df)
```
Calcular algunas estadísticas descriptivas:

    Cantidad de usuarios,
    Cantidad de productos,
    Cantidad de ratings,
    Cantodad de production con ratings: 1, 2-3, y 4-5.
``` python
def estadisticas(data):
    # unique_customers: cantidad de clientes
    unique_customers = data['customerID'].nunique()
    # unique_prods: cantidad de productos
    unique_prods = data['productID'].nunique()
    # cantprod_min_rating: cantidad de reviews con calificacion=1
    cantprod_min_rating = data[data['rating'] == 1].shape[0]
    # cantprod_med_rating: cantidad de reviews con calificaciones 2,3
    cantprod_med_rating = data[(data['rating'] >= 2) & (data['rating'] <= 3)].shape[0]
    # cantprod_max_rating: cantidad de reviews con calificaciones 4,5
    cantprod_max_rating = data[(data['rating'] >= 4) & (data['rating'] <= 5)].shape[0]
    ...
    print(f'* Cantidad de usuarios unicos:  {unique_customers}')
    print(f'* Cantidad de productos:  {unique_prods}')
    print(f'* Cantidad de ratings:  {len(data)}')
    print(f'* Cantidad de Productos con rating 1:  {cantprod_min_rating}')
    print(f'* Cantidad de Productos con ratings 2-3: {cantprod_med_rating}')
    print(f'* Cantidad de Productos con ratings 4-5: {cantprod_max_rating}')

estadisticas(amazon_full)
```

Conservar datos de clientes que tiene al menos *min_ratings_clientes*
ratings:
``` python
min_ratings_clientes=10

ratings_por_cliente = amazon_df.groupby('customerID').count()
clientes_con_min_rating = ratings_por_cliente[ratings_por_cliente['rating'] >= min_ratings_clientes].index
del ratings_por_cliente
datos_clientes_min_rating = amazon_df[amazon_df['customerID'].isin(clientes_con_min_rating)]
datos_clientes_min_rating.head()
```

Volver a filtar, ahora conservando datos de productos que tiene al menos
*min_ratings* ratings:
``` python
min_ratings_productos=1

ratings_por_prod = amazon_df.groupby('productID').count()
productos_con_min_rating = ratings_por_prod[ratings_por_prod['rating'] >= min_ratings_productos].index
del ratings_por_prod
datos_min_rating = datos_clientes_min_rating[datos_clientes_min_rating['productID'].isin(productos_con_min_rating)]
datos_min_rating.sort_values(by='rating', ascending = False).head()
```
``` python
del datos_clientes_min_rating
```
Estadisticas luego de filtrar por un minimo de reviews:
``` python
estadisticas(datos_min_rating)
```
¿Cuántos reviews quedaron luego de filtrar?
``` python
len(datos_min_rating)
```
## Entrenar recomendadores (predictores de rating)
Dividir el dataset en train y test al azar.
### Filtrado Colaborativo
``` python
import surprise
from surprise import KNNWithMeans
from surprise.model_selection import GridSearchCV
from surprise import Dataset
from surprise import accuracy
from surprise import Reader
from surprise.model_selection import train_test_split, PredefinedKFold
```
``` python
reader = Reader(rating_scale=(0.5,5.0))
```
Convertir el dataframe de pandas al formato que usa Surprise
``` python
data_surprise = Dataset.load_from_df(amazon_df[['customerID','productID','rating']], reader)
```
``` python
data_surprise = Dataset.load_from_df(datos_min_rating[['customerID','productID','rating']], reader)
```
``` python
trainset, testset = train_test_split(data_surprise, test_size=0.2, random_state=0)
```
``` python
def baseonly(trainset, testset):
  baseline = BaselineOnly()
  baseline.fit(trainset)
  test_pred=baseline.test(testset)
  # Calcular RMSE
  accuracy.rmse(test_pred)

baseonly(trainset, testset)
```
``` python
def user2user(trainset, testset):
  user2user = KNNWithMeans(k=10, sim_options={'name': 'pearson_baseline', 'user_based': True})
  user2user.fit(trainset)
  test_pred=user2user.test(testset)
  # Calcular RMSE
  accuracy.rmse(test_pred)

user2user(trainset, testset)
```

#### Entrenar y evaluar usando un modelo kNN Item-to-Item
``` python
def item2item(trainset, testset):
  item2item = KNNWithMeans(k=10, min_k=3,sim_options={'name': 'cosine', 'user_based': False})
  item2item.fit(trainset)
  test_pred=item2item.test(testset)
  # Calcular RMSE
  accuracy.rmse(test_pred)

item2item(trainset, testset)
```

#### Entrenar y evaluar usando FunkSVD
``` python
def funk_svd(trainset, testset):
  funk_svd = SVD(n_factors=100, reg_all=0.001)
  funk_svd.fit(trainset)
  test_pred=funk_svd.test(testset)
  # Calcular RMSE
  accuracy.rmse(test_pred)

funk_svd(trainset, testset)
```
#### Entrenar y evaluar usando SlopeOne
``` python
def slope_one(trainset, testset):
  slopeone = SlopeOne()
  slopeone.fit(trainset)
  test_pred=slopeone.test(testset)
  # Calcular RMSE
  accuracy.rmse(test_pred)

slope_one(trainset, testset)
```

# Parte 2: Evaluar resultados entrenando con pocos ratings por usuario (cold start)
``` python
from surprise.dataset import Dataset
from surprise.model_selection.split import PredefinedKFold
```
``` python
amazon_df = pd.read_json(DATASET_FILE,lines=True,orient='columns')
amazon_df.rename(columns= {'user_id': 'customerID','asin': 'productID','reviewerName':'custumerName',
                                'overall':'ratings','unixReviewTime':'timestamp',
                               'reviewTime':'customerReviewTime'}, inplace=True)
amazon_df = amazon_df[['customerID','productID','rating','timestamp']]
```
``` python
# solo vamos a usar aquellos usuarios que tengan al menos esta cant. de reviews
min_ratings_por_usuario=20


# Vamos a crear 2 datasets:train y test, donde train va a contener hasta los 1ros N ratings de cada usuario,
# y test el resto, mirando al todos los ratings de esa persona en orden temporal.
cortar_cuando_tiene_suficientes_ratings=10

def generar_datasets_coldstart(data, min_ratings_por_usuario, cortar_cuando_tiene_suficientes_ratings):
  trainset = open("cold_start_trainset.csv","wt")
  testset = open("cold_start_testset.csv","wt")
  for productID, group_df in data.sort_values(by="timestamp").groupby("customerID"):
      if len(group_df) > min_ratings_por_usuario:
          # cada grupo sigue ordenado por timestamp
          for row in group_df.iloc[0:cortar_cuando_tiene_suficientes_ratings].itertuples():
              trainset.write(f"{row.customerID};{row.productID};{row.rating};{row.timestamp}\n")
          for row in group_df.iloc[cortar_cuando_tiene_suficientes_ratings:].itertuples():
              testset.write(f"{row.customerID};{row.productID};{row.rating};{row.timestamp}\n")
  trainset.close()
  testset.close()

generar_datasets_coldstart(amazon_df, min_ratings_por_usuario, cortar_cuando_tiene_suficientes_ratings)
```
``` python
# crear un train y test dataset de Surprise a partir de los archivos del paso anterior
cold_start_train_test_dataset = Dataset.load_from_folds([("cold_start_trainset.csv","cold_start_testset.csv")],Reader(line_format="user item rating timestamp", sep=";"))
```
Evalue los resultados de usar diferentes algoritmos de recomendacion
para clientes que tienen como maximo 2, 4, 8 ratings. Para eso, usamos
generar_datasets_coldstart() para generar datasets simulando que los
clientes dieron como maximo *cortar_cuando_tiene_suficientes_ratings*, y
evaluamos con el resto de los al menos *min_ratings_por_usuario*.

¿Qué tan buenas son las recomendaciones, mirando lo que realmente hizo
el usuario después?
``` python
algorithms = {
    'BaselineOnly': BaselineOnly(),
    'KNNWithMeans (User-based)': KNNWithMeans(k=10, sim_options={'name': 'pearson_baseline', 'user_based': True}),
    'KNNWithMeans (Item-based)': KNNWithMeans(k=10, min_k=3, sim_options={'name': 'cosine', 'user_based': False}),
    'SVD': SVD(n_factors=100, reg_all=0.001),
    'SlopeOne': SlopeOne()
}

results = {}

# Evaluate for different numbers of initial ratings
for initial_ratings in [2, 4, 8]:
    print(f"\nEvaluating with {initial_ratings} initial ratings:")
    generar_datasets_coldstart(amazon_df, min_ratings_por_usuario, initial_ratings)
    cold_start_train_test_dataset = Dataset.load_from_folds([("cold_start_trainset.csv", "cold_start_testset.csv")], Reader(line_format="user item rating timestamp", sep=";"))

    for trainset, testset in PredefinedKFold().split(cold_start_train_test_dataset):
        results[initial_ratings] = {}
        for algo_name, algorithm in algorithms.items():
            print(f"  Training and evaluating {algo_name}...")
            algorithm.fit(trainset)
            test_pred = algorithm.test(testset)
            rmse = accuracy.rmse(test_pred, verbose=False)
            mae = accuracy.mae(test_pred, verbose=False)
            results[initial_ratings][algo_name] = {'RMSE': rmse, 'MAE': mae}
            print(f"    RMSE: {rmse}, MAE: {mae}")

# Print the results in a Markdown table
print("\n### Cold Start Evaluation Results")
print("| Algorithm | 2 Ratings RMSE | 2 Ratings MAE | 4 Ratings RMSE | 4 Ratings MAE | 8 Ratings RMSE | 8 Ratings MAE |")
print("|---|---|---|---|---|---|---|")

for algo_name in algorithms.keys():
    print("| {:<25} | {:<14.4f} | {:<13.4f} | {:<14.4f} | {:<13.4f} | {:<14.4f} | {:<13.4f} |".format(
        algo_name,
        results[2][algo_name]['RMSE'], results[2][algo_name]['MAE'],
        results[4][algo_name]['RMSE'], results[4][algo_name]['MAE'],
        results[8][algo_name]['RMSE'], results[8][algo_name]['MAE']
    ))
```
```
  --------------------------------------------------------------------------------
  Algorithm      2 Ratings  2 Ratings  4 Ratings  4 Ratings  8 Ratings  8 Ratings
                 RMSE       MAE        RMSE       MAE        RMSE       MAE
  -------------- ---------- ---------- ---------- ---------- ---------- ----------
  BaselineOnly   0.9266     0.5811     0.9154     0.5425     0.8772     0.5217

  KNNWithMeans   0.9606     0.5949     0.9690     0.5671     0.9580     0.5617
  (User-based)                                                          

  KNNWithMeans   0.9717     0.6026     0.9854     0.5750     0.9909     0.5784
  (Item-based)                                                          

  SVD            0.9134     0.5700     0.8995     0.5267     0.8535     0.4871

  SlopeOne       0.9606     0.5949     0.9690     0.5671     0.9618     0.5643
  --------------------------------------------------------------------------------
```
Los experimentos muestra que los dos mejores algoritmos para
recomendación son FunkSVD y Slope One, y que mejoran con más ratings
disponibles.

## Slope One

El algoritmo Slope One es un método muy usado en sistemas de
recomendación colaborativos basados en filtrado de ítems. Su atractivo
es que es sencillo, eficiente y relativamente preciso en comparación con
otros enfoques más complejos.

Supongamos que tenemos usuarios que califican ítems (películas,
productos, etc.) con puntajes numéricos.

La hipótesis del Slope One es que las diferencias entre las
calificaciones de ítems se mantienen relativamente consistentes entre
usuarios.

Ejemplo: si en promedio la gente califica Star Wars 1 punto más alto que
Matrix, y yo ya califiqué Matrix con 4, entonces el sistema puede
estimar que calificaría Star Wars con 5.

El algoritmo Slope One fue propuesto en el año 2005, en el paper: Daniel
Lemire y Anna Maclachlan, Slope One Predictors for Online Rating-Based
Collaborative Filtering, SIAM Data Mining (SDM), 2005.

Ahí plantean la idea de que, para recomendación colaborativa, un
predictor lineal f(x)=x+b (básicamente sumar una diferencia promedio) es
sorprendentemente eficaz y mucho más eficiente que métodos más
sofisticados de la época.

## FunkSVD

El algoritmo FunkSVD es una variante de SVD (Singular Value
Decomposition) que se hizo famosa porque Simon Funk la popularizó
durante el concurso Netflix Prize (2006). La clave es que no usa la
factorización matricial clásica (que requiere descomposiciones
algebraicas costosas y trabajar con matrices densas), sino un enfoque
iterativo y optimizado para sistemas de recomendación con datos
dispersos (matrices muy grandes con la mayoría de los valores
faltantes).

Se parte de una matriz usuario--ítem R, donde las filas son usuarios,
las columnas son ítems (películas, canciones, productos) y las celdas
contienen calificaciones (ratings). La mayoría de estas celdas están
vacías.

El objetivo es aproximar R con el producto de dos matrices de menor
dimensión. En lugar de calcular una SVD estándar (que exige conocer
todos los valores de R), Funk propuso entrenar estas matrices usando
descenso de gradiente estocástico (SGD), optimizando solo sobre las
celdas conocidas (los ratings observados).
