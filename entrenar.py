"""Comparar tres clasificadores de retraso. Ejecutar con «python entrenar.py»."""
from __future__ import annotations

from functools import lru_cache
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from datos import BASE, ENTRADAS, derivar_entradas, preparar, validar

SEMILLA = 42
CORTE_INTERNO = pd.Timestamp("2017-11-01")
CATEGORICAS = ["origen", "destino"]
NUMERICAS = [c for c in ENTRADAS if c not in CATEGORICAS]
DERIVADAS = ["misma_region", "km_por_dia", "flete_unitario"]
FAMILIAS = ("logistica", "histograma", "mlp")


def construir_pipeline(clasificador):
    """Cada ajuste aprende medianas, escala y categorías solo de su propia muestra."""
    numericas = make_pipeline(
        SimpleImputer(strategy="median"), FunctionTransformer(np.log1p), StandardScaler()
    )
    categorias = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False),
    )
    columnas = ColumnTransformer([
        ("numericas", numericas, NUMERICAS + DERIVADAS),
        ("categorias", categorias, CATEGORICAS),
    ])
    return Pipeline([
        ("derivadas", FunctionTransformer(derivar_entradas)),
        ("columnas", columnas),
        ("modelo", clasificador),
    ])


def candidatos():
    """Una decisión de complejidad por familia en la validación interna."""
    return {
        "logistica": {
            f"C={c}": LogisticRegression(C=c, random_state=SEMILLA, max_iter=1000)
            for c in (0.1, 1.0)
        },
        "histograma": {
            f"max_leaf_nodes={hojas}": HistGradientBoostingClassifier(
                max_leaf_nodes=hojas, learning_rate=0.07, max_iter=120,
                min_samples_leaf=50, l2_regularization=1.0,
                early_stopping=False, random_state=SEMILLA,
            )
            for hojas in (7, 15)
        },
        "mlp": {
            f"hidden_layer_sizes={capas}": MLPClassifier(
                hidden_layer_sizes=capas, activation="relu", solver="adam",
                alpha=0.01, batch_size=256, max_iter=80, tol=1e-4, n_iter_no_change=5,
                early_stopping=False, random_state=SEMILLA,
            )
            for capas in ((16,), (24, 12))
        },
    }


def ajustar(entrenamiento):
    """Elegir hiperparámetros por AP dentro del entrenamiento y reajustar."""
    sub = entrenamiento.loc[entrenamiento.promesa < CORTE_INTERNO]
    control = entrenamiento.loc[entrenamiento.despacho >= CORTE_INTERNO]
    assert sub.promesa.max() < control.despacho.min()
    modelos, ajustes = {}, []
    for familia, opciones in candidatos().items():
        filas = []
        for configuracion, estimador in opciones.items():
            # Documentar qué alternativa consumió todas sus épocas sin converger.
            with warnings.catch_warnings(record=True) as avisos:
                warnings.simplefilter("always", ConvergenceWarning)
                provisional = construir_pipeline(estimador).fit(sub[ENTRADAS], sub.tarde)
            limite = False
            for aviso in avisos:
                if familia == "mlp" and issubclass(aviso.category, ConvergenceWarning):
                    limite = True
                else:
                    warnings.warn(aviso.message, aviso.category, stacklevel=2)
            puntajes = provisional.predict_proba(control[ENTRADAS])[:, 1]
            filas.append({
                "modelo": familia, "configuracion": configuracion,
                "ap_interna": float(average_precision_score(control.tarde, puntajes)),
                "elegido": False, "limite_epocas": limite,
            })
        mejor = max(filas, key=lambda fila: fila["ap_interna"])
        mejor["elegido"] = True
        ajustes.extend(filas)
        # Construir un estimador nuevo para evitar reutilizar el estado del ajuste interno.
        definitivo = candidatos()[familia][mejor["configuracion"]]
        modelos[familia] = construir_pipeline(definitivo).fit(
            entrenamiento[ENTRADAS], entrenamiento.tarde
        )
    return modelos, ajustes


def elegir_umbral(y, scores):
    """Maximizar F1 en validación. En empates preferir el umbral mayor."""
    p, r, umbrales = precision_recall_curve(y, scores)
    # El último par precisión-recall no tiene umbral asociado.
    p, r = p[:-1], r[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(umbrales[f1 == f1.max()][-1])


def medir(y, scores, umbral):
    """Clase positiva = entrega posterior al día prometido."""
    alertas = scores >= umbral
    tn, fp, fn, tp = confusion_matrix(y, alertas, labels=[0, 1]).ravel()
    return {
        "n": len(y), "prevalencia": float(np.mean(y)), "umbral": float(umbral),
        "ap": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "precision": float(precision_score(y, alertas, zero_division=0)),
        "recall": float(recall_score(y, alertas, zero_division=0)),
        "f1": float(f1_score(y, alertas, zero_division=0)),
        "exactitud": float(accuracy_score(y, alertas)),
        "brier": float(brier_score_loss(y, scores)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def evaluar(modelos, tabla, umbrales=None):
    """Sin umbrales se ajustan en validación. La prueba los exige fijados."""
    if umbrales is None and set(tabla.bloque) != {"validacion"}:
        raise ValueError("Los umbrales solo se pueden ajustar en validación.")
    resultados = {}
    predicciones = tabla[["bloque", "tarde"]].copy()
    for nombre, modelo in modelos.items():
        s = modelo.predict_proba(tabla[ENTRADAS])[:, 1]
        umbral = elegir_umbral(tabla.tarde, s) if umbrales is None else umbrales[nombre]
        predicciones[nombre] = s
        resultados[nombre] = medir(tabla.tarde, s, umbral)
    return resultados, predicciones


def rangos_de_entrada(tabla):
    limites = {c: [float(tabla[c].min()), float(tabla[c].max())] for c in NUMERICAS}
    limites.update({c: sorted(tabla[c].dropna().unique().tolist()) for c in CATEGORICAS})
    return limites


def ejemplos_reales(entrenamiento):
    """Casos de entrenamiento elegidos por ruta y plazo sin consultar la etiqueta."""
    ejemplos = {}
    for nombre, destino, dias, km in [
        ("alto", "BA", 3, 1460), ("medio", "RJ", 12, 360), ("bajo", "SP", 20, 85)
    ]:
        rutas = entrenamiento.loc[
            (entrenamiento.origen == "SP") & (entrenamiento.destino == destino)
        ].dropna(subset=ENTRADAS)
        criterio = (rutas.dias_restantes - dias).abs() + (rutas.distancia_km - km).abs() / 200
        ejemplos[nombre] = rutas.loc[criterio.idxmin(), ENTRADAS].to_dict()
    return ejemplos


def entrenar(df, exportar=False):
    """Aprender, seleccionar por AP en validación y evaluar con prueba reservada."""
    validar(df)
    train = df.loc[df.bloque == "entrenamiento"]
    val = df.loc[df.bloque == "validacion"]
    test = df.loc[df.bloque == "prueba"]
    with threadpool_limits(limits=1):
        modelos, ajustes = ajustar(train)
        validacion, pred_val = evaluar(modelos, val)
        ganador = max(validacion, key=lambda m: validacion[m]["ap"])
        umbrales = {m: info["umbral"] for m, info in validacion.items()}
        prueba, pred_test = evaluar(modelos, test, umbrales=umbrales)
    predicciones = pd.concat([pred_val, pred_test])
    mlp = modelos["mlp"].named_steps["modelo"]
    resumen = {
        "ganador": ganador, "ajustes": ajustes, "rangos": rangos_de_entrada(train),
        "epocas_mlp": int(mlp.n_iter_), "perdida_mlp": [float(v) for v in mlp.loss_curve_],
        "validacion": validacion, "prueba": prueba,
        # Score constante igual a la frecuencia del entrenamiento. A 0,5 nunca alerta.
        "referencia": {
            b: medir(t.tarde, np.full(len(t), train.tarde.mean()), 0.5)
            for b, t in (("validacion", val), ("prueba", test))
        },
    }
    if exportar:
        guardar_resultados(modelos, resumen, predicciones, ejemplos_reales(train))
    return modelos, resumen, predicciones


def guardar_resultados(modelos, resumen, predicciones, ejemplos):
    salida = BASE / "resultados"
    carpeta_modelos = BASE / "modelos"
    salida.mkdir(exist_ok=True)
    carpeta_modelos.mkdir(exist_ok=True)
    for nombre, objeto in (("resumen", resumen), ("ejemplos", ejemplos)):
        (salida / f"{nombre}.json").write_text(
            json.dumps(objeto, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
    for bloque in ("validacion", "prueba"):
        tabla = pd.DataFrame.from_dict(resumen[bloque], orient="index")
        tabla.loc["constante"] = resumen["referencia"][bloque]
        tabla.to_csv(salida / f"{bloque}.csv", index_label="modelo", float_format="%.8f")
    predicciones.to_csv(salida / "predicciones.csv.gz", index_label="fila", lineterminator="\n",
                        compression={"method": "gzip", "mtime": 0})
    joblib.dump(modelos, carpeta_modelos / "clasificadores.joblib", compress=3)
    cargar.cache_clear()


@lru_cache(maxsize=1)
def cargar():
    """Usar únicamente el archivo local generado por este proyecto."""
    modelos = joblib.load(BASE / "modelos" / "clasificadores.joblib")
    resumen = json.loads((BASE / "resultados" / "resumen.json").read_text(encoding="utf-8"))
    return modelos, resumen


def predecir(entrada, modelos=None, resumen=None):
    """Aplicar las mismas transformaciones y reglas de alerta de la evaluación."""
    if modelos is None and resumen is None:
        modelos, resumen = cargar()
    elif modelos is None or resumen is None:
        raise ValueError("Se requieren los modelos y el resumen de la misma ejecución.")
    if set(entrada) != set(ENTRADAS):
        raise ValueError("Se requieren exactamente las ocho variables de entrada.")
    x = pd.DataFrame([entrada], columns=ENTRADAS)
    for c in NUMERICAS:
        v = float(x.at[0, c])
        if not np.isfinite(v) or v < 0:
            raise ValueError(f"{c} debe ser un número finito no negativo.")
        if c in ("dias_preparacion", "dias_restantes", "articulos") and not v.is_integer():
            raise ValueError(f"{c} debe ser entero.")
        if c in ("dias_restantes", "articulos", "peso_kg") and v <= 0:
            raise ValueError(f"{c} debe ser positivo.")
        x[c] = v
    for c in CATEGORICAS:
        if x.at[0, c] not in resumen["rangos"][c]:
            raise ValueError(f"El estado de {c} no está representado en el entrenamiento.")
    salida = {}
    with threadpool_limits(limits=1):
        for nombre, modelo in modelos.items():
            score = float(modelo.predict_proba(x)[0, 1])
            umbral = resumen["validacion"][nombre]["umbral"]
            salida[nombre] = {"probabilidad": score, "umbral": umbral, "alerta": score >= umbral}
    return salida


if __name__ == "__main__":
    pedidos, _ = preparar()
    _, informe, _ = entrenar(pedidos, exportar=True)
    print("Modelo seleccionado por AP en validación", informe["ganador"])
    print(pd.DataFrame(informe["prueba"]).T.round(4).to_string())
