# ¿Qué pedidos de Olist conviene revisar al despacharlos?

**Luis Enrique Guzman Rojas**  
ACA 1 de Aprendizaje Automático, Grupo 31  
Especialización en Inteligencia Artificial, Corporación Unificada Nacional de Educación Superior (CUN)  
Docente Hamilton Rivera Flor · Diciembre de 2026

El equipo de logística solo puede revisar una parte de los pedidos que salen cada día. Para decidir cuáles revisar primero, se compararon tres modelos que estiman el riesgo de retraso al momento del despacho.

[**Abrir el simulador de entregas**](https://equipodatoscain-crypto.github.io/aca1-olist-entregas/)

- [Notebook ejecutado con el análisis, las gráficas y las conclusiones](ACA1_Olist_Luis_Enrique_Guzman_Rojas.ipynb)
- [Diccionario de datos, filtros, bloques temporales y procedencia](datos/README.md)
- [Preparación de pedidos](datos.py), [entrenamiento](entrenar.py) y [aplicación de Streamlit](app.py)
- [Resultados de validación](resultados/validacion.csv) y [resultados de prueba](resultados/prueba.csv)

## Ejecución local

El repositorio incluye la tabla procesada, los modelos entrenados y las métricas. Para usar la aplicación en tu equipo, abre una terminal en la carpeta de `app.py` y usa Python 3.12.

**Windows**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS y Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Abre en el navegador la dirección que muestra Streamlit en la terminal.

## Comprobar una predicción

Selecciona **Riesgo alto**. El caso corresponde a un envío de São Paulo a Bahía, con una distancia estimada de 1.456,55 km. Quedan siete días para la entrega. La red neuronal alcanza un puntaje de 82,0 % y activa la alerta. Cambia **Días restantes** a 25 y pulsa Entrar. El puntaje baja a 12,0 %, por debajo del umbral de 18,3 %. La regresión logística conserva su alerta.

El simulador avisa si una ruta entre estados no aparece en el entrenamiento o si un valor está fuera del intervalo observado. Cuando el puntaje está muy cerca del umbral, muestra más decimales para distinguirlos.

La pestaña **Evaluación** reúne los resultados de los pedidos posteriores al entrenamiento. Los ejemplos del simulador proceden de la muestra de entrenamiento y permiten ver cómo cambia el puntaje al modificar el plazo o la ruta.

## Método y resultados

Se integraron seis tablas de [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). De los 99.441 pedidos se conservaron 83.152. Cada uno tenía un solo vendedor, fechas coherentes, entrega confirmada y al menos un día de plazo al despachar. La fecha de recepción solo se utiliza para depurar el histórico y construir la etiqueta. La imputación y el escalado se ajustan con los datos de entrenamiento.

Se reservaron 58.301 pedidos para entrenamiento, 14.262 para validación y 10.589 para prueba. Para cada algoritmo se probaron dos configuraciones con un corte temporal interno. Se eligió el modelo con mayor precisión media (AP) en validación. En ese mismo periodo se seleccionó el umbral que maximizó F1 para cada modelo. La AP resume la precisión al aumentar la proporción de retrasos detectados.

| Modelo | AP de validación | AP de prueba | Retrasos detectados de 410 | Falsas alertas | F1 de prueba |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regresión logística | 0,306 | 0,296 | 282 | 2.386 | 0,183 |
| Gradient Boosting por histogramas | 0,300 | 0,258 | 241 | 2.055 | 0,178 |
| Red neuronal MLP | 0,311 | 0,275 | 256 | 2.583 | 0,158 |

La red neuronal activa la alerta principal porque obtuvo la mayor AP en validación. En prueba, la regresión logística alcanzó la mayor AP. El 3,87 % de los pedidos de prueba llegó tarde, frente a un puntaje medio de la red del 14,37 %. Estos puntajes sirven para ordenar revisiones y requieren recalibración antes de comunicarlos como probabilidades individuales. El análisis se limita a las entregas confirmadas.

Al seleccionar los dos pedidos con mayor puntaje de cada día, se habrían revisado 102 pedidos en 51 días. La red habría identificado 42 entregas tardías, la regresión 40 y el ensamble 36. Para medir cuántas demoras se podrían evitar haría falta un piloto con intervención del equipo logístico.

## Repetir el análisis

1. Instala las dependencias del notebook con `python -m pip install -r requirements-notebook.txt` en un entorno Python 3.12 activado.
2. Inicia `python -m jupyterlab` desde la raíz del repositorio y abre el notebook. Para repetir el cruce completo, descarga el [ZIP oficial](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) y guárdalo sin descomprimir como `datos/olist.zip`. También puedes usar directamente la tabla procesada incluida en el repositorio.
3. Reinicia el núcleo y ejecuta todas las celdas. El notebook entrena en memoria, recalcula las métricas y compara los puntajes con los de `resultados/predicciones.csv.gz`.
4. Para reconstruir los archivos de la app desde la terminal, ejecuta `python datos.py datos/olist.zip` si tienes el ZIP. A continuación, ejecuta `python entrenar.py`. Este comando actualiza los modelos y resultados locales. Para exportar sus parámetros a la web ejecuta `python exportar_web.py`.
5. Ejecuta las pruebas con `python -m unittest discover -s tests -v`. Verifican los cambios de plazo y ruta, los avisos, el redondeo, la navegación, las métricas y la equivalencia entre ambas versiones del simulador.

La carpeta `resultados/` contiene la auditoría de integración, los ajustes por familia, los ejemplos y las predicciones de validación y prueba. El clasificador seleccionado usa 16 neuronas con activación ReLU. La red de dos capas evaluada durante el ajuste interno alcanzó el máximo de épocas sin converger y quedó descartada por su menor AP.

## Cómo funciona la versión web

La misma aplicación de Streamlit se ejecuta en el navegador mediante [Stlite](https://stlite.net/browser/). GitHub Pages aloja [la página de inicio](index.html), que carga el formulario de `app.py` y los parámetros de los tres modelos. Los datos que se ingresan se procesan en el navegador.

[El exportador](exportar_web.py) guarda en formato JSON las transformaciones, los umbrales, los coeficientes de la regresión, los árboles y los pesos de la red. [El módulo web](web/inferencia.py) reproduce los cálculos con Python. La [prueba de equivalencia](tests/test_web.py) compara las predicciones con las de scikit-learn en los 24.851 pedidos de validación y prueba. Los tres modelos dieron las mismas alertas en ambas versiones.

## Fuentes

- Olist (2018). [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). La tabla transformada se distribuye bajo [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.es). El diccionario documenta las modificaciones.
- CUN. *Fundamentos de aprendizaje automático*, revista G1, p. 7. *Aprendizaje supervisado. Regresión y clasificación*, revista G2, pp. 6–8, y glosario G2, pp. 6–7.
- Scikit-learn. [Precisión media](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) y [métricas de clasificación](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics).

