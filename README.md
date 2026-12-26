# ¿Qué pedidos de Olist conviene revisar al despachar?

**Luis Enrique Guzman Rojas**  
ACA 1 de Aprendizaje Automático, Grupo 31  
Especialización en Inteligencia Artificial, Corporación Unificada Nacional de Educación Superior (CUN)  
Docente Hamilton Rivera Flor · Diciembre de 2026

Cuando salen cientos de pedidos y el equipo de logística solo puede revisar unos cuantos, ¿por cuáles conviene empezar? Comparé dos modelos clásicos y una red neuronal para estimar el riesgo de retraso en el momento en que el transportista recibe el pedido.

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

Selecciona **Riesgo alto**. El caso corresponde a un envío de São Paulo a Bahía, con una distancia estimada de 1.456,55 km. Quedan siete días para la entrega. La red neuronal alcanza un puntaje de 82,0 % y activa la alerta. Cambia **Días restantes** a 25 y pulsa Entrar. El puntaje baja a 12,0 %, por debajo del umbral de 18,3 %. La regresión logística conserva su alerta. La comparación ilustra la respuesta de los modelos a un cambio de plazo, sin atribuirle un efecto causal.

El simulador avisa si una ruta entre estados no aparece en el entrenamiento o si un valor está fuera del intervalo observado. Cuando el puntaje está muy cerca del umbral, muestra más decimales para distinguirlos.

La pestaña **Evaluación** reúne los resultados de los pedidos posteriores al entrenamiento. Los ejemplos del simulador proceden de la muestra de entrenamiento y sirven para explorar el comportamiento de la interfaz.

## Método y resultados

Se integraron seis tablas de [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). De 99.441 pedidos se conservaron 83.152 de un solo vendedor, con fechas coherentes, entrega confirmada y al menos un día de plazo al despachar. La fecha de recepción solo se utiliza para depurar el histórico y construir la etiqueta. Los modelos aprenden las transformaciones dentro de cada ajuste.

Se reservaron 58.301 pedidos para entrenamiento, 14.262 para validación y 10.589 para prueba. Para cada algoritmo se probaron dos configuraciones con un corte temporal interno. Se eligió la familia con mayor precisión media (AP) de validación y se fijó el umbral de cada modelo al maximizar F1 en ese mismo bloque. La AP resume la precisión al aumentar la proporción de retrasos detectados.

| Modelo | AP de validación | AP de prueba | Retrasos detectados de 410 | Falsas alertas | F1 de prueba |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regresión logística | 0,306 | 0,296 | 282 | 2.386 | 0,183 |
| Gradient Boosting por histogramas | 0,300 | 0,258 | 241 | 2.055 | 0,178 |
| Red neuronal MLP | 0,311 | 0,275 | 256 | 2.583 | 0,158 |

La app conserva la MLP seleccionada en validación. La regresión obtuvo la mayor AP en la prueba posterior. El 3,87 % de los pedidos de prueba llegó tarde, frente a un puntaje medio de la red del 14,37 %. Estos puntajes sirven para ordenar revisiones y requieren recalibración antes de comunicarlos como probabilidades individuales. El histórico solo representa pedidos completados. Las comparaciones no permiten estimar el efecto de intervenir sobre cada ruta.

En una simulación con un límite de dos revisiones por día de despacho, se habrían revisado 102 pedidos en 51 días. La red habría identificado 42 entregas tardías, la regresión 40 y el ensamble 36. Este ejercicio describe la capacidad de detección en la muestra histórica. Para medir cuántas demoras se podrían evitar haría falta un piloto con intervención del equipo logístico.

## Repetir el análisis

1. Instala las dependencias del notebook con `python -m pip install -r requirements-notebook.txt` en un entorno Python 3.12 activado.
2. Inicia `python -m jupyterlab` desde la raíz del repositorio y abre el notebook. Para repetir el cruce completo, descarga el [ZIP oficial](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) y guárdalo sin descomprimir como `datos/olist.zip`. También puedes usar directamente la tabla procesada incluida en el repositorio.
3. Reinicia el núcleo y ejecuta todas las celdas. El notebook entrena en memoria, recalcula las métricas y compara los puntajes con los de `resultados/predicciones.csv.gz`.
4. Para reconstruir los archivos de la app desde la terminal, ejecuta `python datos.py datos/olist.zip` si tienes el ZIP. A continuación, ejecuta `python entrenar.py`. Este comando actualiza los modelos y resultados locales. Para exportar sus parámetros a la web ejecuta `python exportar_web.py`.
5. Ejecuta las pruebas con `python -m unittest discover -s tests -v`. Verifican los cambios de plazo y ruta, los avisos, el redondeo, la navegación, las métricas y la equivalencia entre ambas versiones del simulador.

La carpeta `resultados/` contiene la auditoría de integración, los ajustes por familia, los ejemplos y las predicciones de validación y prueba. El clasificador seleccionado usa 16 neuronas con activación ReLU. La red de dos capas evaluada durante el ajuste interno alcanzó el máximo de épocas sin converger y quedó descartada por su menor AP. El notebook explica esta limitación.

## Cómo funciona la versión web

La misma aplicación de Streamlit se ejecuta en el navegador mediante [Stlite](https://stlite.net/browser/). GitHub Pages sirve [la página de inicio](index.html), que carga el formulario de `app.py` y los parámetros de los tres modelos. Los datos que se ingresan se procesan en el navegador.

[El exportador](exportar_web.py) guarda en formato JSON las transformaciones, los umbrales, los coeficientes de la regresión, los árboles y los pesos de la red. [El módulo web](web/inferencia.py) reproduce los cálculos con Python. La [prueba de equivalencia](tests/test_web.py) compara las predicciones con las de scikit-learn en los 24.851 pedidos de validación y prueba. Los tres modelos dieron las mismas alertas en ambas versiones.

## Fuentes

- Olist (2018). [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). La tabla transformada se distribuye bajo [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.es). El diccionario documenta las modificaciones.
- CUN. *Fundamentos de aprendizaje automático*, revista G1, p. 7. *Aprendizaje supervisado. Regresión y clasificación*, revista G2, pp. 6–8, y glosario G2, pp. 6–7.
- Scikit-learn. [Precisión media](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) y [métricas de clasificación](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics).

