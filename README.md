# ¿Qué pedidos de Olist conviene revisar al despachar?

**Luis Enrique Guzman Rojas**  
ACA 1 de Aprendizaje Automático, Grupo 31  
Especialización en Inteligencia Artificial, Corporación Unificada Nacional de Educación Superior (CUN)  
Docente Hamilton Rivera Flor · Diciembre de 2026

Un equipo de logística puede dar seguimiento a una parte de sus envíos. Este proyecto estima el riesgo de que el cliente reciba un pedido después del día acordado. La estimación se hace al entregarlo al transportista. Se comparan dos modelos clásicos y una red neuronal.

- [Notebook ejecutado con el análisis, las gráficas y las conclusiones](ACA1_Olist_Luis_Enrique_Guzman_Rojas.ipynb)
- [Diccionario de datos, filtros, bloques temporales y procedencia](datos/README.md)
- [Preparación de pedidos](datos.py), [entrenamiento](entrenar.py) y [aplicación de Streamlit](app.py)
- [Resultados de validación](resultados/validacion.csv) y [resultados de prueba](resultados/prueba.csv)

## Ejecutar el simulador

El proyecto se verificó con Python 3.12. Los modelos entrenados, los datos preparados y las métricas ya están incluidos. Abrir una terminal en la carpeta que contiene `app.py` y ejecutar en Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

En macOS o Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Abrir la dirección local que indique Streamlit. Usar el mismo intérprete del entorno para los comandos restantes. Cargar únicamente el archivo de modelos generado por este proyecto.

## Comprobar una predicción

Seleccionar **Riesgo alto**. El caso corresponde a un envío de São Paulo a Bahía, con una distancia estimada de 1.456,55 km. Quedan siete días para la entrega. La red neuronal alcanza un puntaje de 82,0 % y activa la alerta. Cambiar **Días restantes** a 25 y pulsar Entrar. El puntaje baja a 12,0 %, por debajo del umbral de 18,3 %. La regresión logística conserva su alerta. La comparación ilustra la respuesta de los modelos a un cambio de plazo, sin atribuirle un efecto causal.

La pestaña **Evaluación** reúne los resultados de los pedidos posteriores al entrenamiento. Los ejemplos del simulador proceden de la muestra de entrenamiento y sirven para explorar el comportamiento de la interfaz.

## Método y resultados

Se integraron seis tablas de [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). De 99.441 pedidos se conservaron 83.152 con un vendedor, fechas coherentes, plazo pendiente y entrega observada. La fecha de recepción solo se utiliza para depurar el histórico y construir la etiqueta. Los modelos aprenden las transformaciones dentro de cada ajuste.

Se reservaron 58.301 pedidos para entrenamiento, 14.262 para validación y 10.589 para prueba. Para cada algoritmo se probaron dos configuraciones con un corte temporal interno. Se eligió la familia con mayor precisión media (AP) de validación y se fijó el umbral de cada modelo al maximizar F1 en ese mismo bloque. La AP resume la precisión al aumentar la proporción de retrasos detectados.

| Modelo | AP de validación | AP de prueba | Retrasos detectados de 410 | Falsas alertas | F1 de prueba |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regresión logística | 0,306 | 0,296 | 282 | 2.386 | 0,183 |
| Gradient Boosting por histogramas | 0,300 | 0,258 | 241 | 2.055 | 0,178 |
| Red neuronal MLP | 0,311 | 0,275 | 256 | 2.583 | 0,158 |

La app conserva la MLP seleccionada en validación. La regresión obtuvo la mayor AP en la prueba posterior. El 3,87 % de los pedidos de prueba llegó tarde, frente a un puntaje medio de la red del 14,37 %. Estos puntajes sirven para ordenar revisiones y requieren recalibración antes de comunicarlos como probabilidades individuales. El histórico solo representa pedidos completados. Las comparaciones no permiten estimar el efecto de intervenir sobre cada ruta.

## Repetir el análisis

1. Instalar las dependencias del notebook con `python -m pip install -r requirements-notebook.txt` en un entorno Python 3.12 activado.
2. Iniciar `python -m jupyterlab` desde la raíz del repositorio y abrir el notebook. Para repetir el cruce completo, descargar el [ZIP oficial](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) y guardarlo sin descomprimir como `datos/olist.zip`. Si falta el ZIP, se usa la tabla derivada incluida.
3. Reiniciar el núcleo y ejecutar todas las celdas. El notebook entrena en memoria y compara los cálculos con los resultados entregados.
4. Para reconstruir los archivos de la app desde la terminal, ejecutar `python datos.py datos/olist.zip` si se dispone del ZIP, seguido de `python entrenar.py`. Este último comando reemplaza los modelos y resultados locales. Reiniciar la aplicación después de cambiar los modelos.
5. Ejecutar las cinco pruebas con `python -m unittest discover -s tests -v`. Cubren ejemplos, cambios de plazo y ruta, caso de la sustentación, métricas, persistencia entre vistas y advertencias fuera del rango observado.

La carpeta `resultados/` contiene la auditoría de integración, los ajustes por familia, los ejemplos y las predicciones de validación y prueba. El clasificador seleccionado usa 16 neuronas con activación ReLU. La red de dos capas evaluada durante el ajuste interno alcanzó el máximo de épocas sin converger y quedó descartada por su menor AP. El notebook explica esta limitación.

## Despliegue

El punto de entrada es `app.py` en la raíz del repositorio. En [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) se configura el repositorio, la rama, el archivo de entrada y Python 3.12. Se debe conservar la estructura de carpetas y el archivo `.streamlit/config.toml`. Para la ejecución de la app no se requieren credenciales de Kaggle ni datos adicionales.

## Fuentes

- Olist (2018). [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). La tabla transformada se distribuye bajo [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.es). El diccionario documenta las modificaciones.
- CUN. *Fundamentos de aprendizaje automático*, revista G1, p. 7. *Aprendizaje supervisado. Regresión y clasificación*, revista G2, pp. 6–8, y glosario G2, pp. 6–7.
- Scikit-learn. [Precisión media](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) y [métricas de clasificación](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics).

