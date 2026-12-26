"""Después de entrenar, ejecutar «python exportar_web.py» para actualizar Stlite."""

import json

import numpy as np

from datos import BASE, ENTRADAS, derivar_entradas
from entrenar import cargar


def preprocesamiento(pipeline):
    """Conservar el orden exacto de las columnas que recibió el modelo."""
    columnas = pipeline["columnas"].named_transformers_
    numericas = columnas["numericas"]
    imputador, logaritmo, escala = numericas
    categorias, codificador = columnas["categorias"]
    if (pipeline["derivadas"].func is not derivar_entradas
            or logaritmo.func is not np.log1p or codificador.drop is not None):
        raise ValueError("El preprocesamiento cambió. Revise la versión web.")

    continuas = list(zip(
        imputador.feature_names_in_.tolist(), imputador.statistics_.tolist(),
        escala.mean_.tolist(), escala.scale_.tolist(), strict=True,
    ))
    estados = []
    for campo, moda, valores, raros in zip(
        categorias.feature_names_in_, categorias.statistics_,
        codificador.categories_, codificador.infrequent_categories_, strict=True,
    ):
        raros = set() if raros is None else set(raros)
        indices = {v: i for i, v in enumerate(v for v in valores if v not in raros)}
        # OneHotEncoder agrupa las categorías infrecuentes en la última posición.
        n = len(indices)
        indices.update({v: n for v in valores if v in raros})
        estados.append([campo, moda, indices, n + int(bool(raros))])
    return {"numericas": continuas, "estados": estados}


def arbol(predictor):
    """Las hojas ya incluyen la tasa de aprendizaje del ensamble."""
    nodos = []
    for nodo in predictor.nodes:
        if nodo["is_leaf"]:
            nodos.append(float(nodo["value"]))
        elif nodo["is_categorical"]:
            raise ValueError("Se esperaba un árbol de predictores numéricos.")
        else:
            nodos.append([
                int(nodo["feature_idx"]), float(nodo["num_threshold"]),
                int(nodo["left"]), int(nodo["right"]),
            ])
    return nodos


def exportar():
    pipelines, resumen = cargar()
    entrada = preprocesamiento(pipelines["logistica"])
    dimension = len(entrada["numericas"]) + sum(e[-1] for e in entrada["estados"])
    for p in pipelines.values():
        modelo = p["modelo"]
        if (preprocesamiento(p) != entrada or modelo.n_features_in_ != dimension
                or modelo.classes_.tolist() != [0, 1]):
            raise ValueError("Los tres modelos deben compartir entradas y clases.")

    logistica = pipelines["logistica"]["modelo"]
    red = pipelines["mlp"]["modelo"]
    ensamble = pipelines["histograma"]["modelo"]
    if red.activation != "relu" or red.out_activation_ != "logistic":
        raise ValueError("Solo se admite una red ReLU con salida logística.")
    if ensamble.n_trees_per_iteration_ != 1:
        raise ValueError("Se esperaba un árbol por iteración.")

    parametros = {
        "entradas": ENTRADAS,
        "preparacion": entrada,
        "umbrales": {k: resumen["validacion"][k]["umbral"] for k in pipelines},
        "logistica": [logistica.coef_[0].tolist(), float(logistica.intercept_[0])],
        "histograma": {
            "base": float(ensamble._baseline_prediction[0, 0]),
            "arboles": [arbol(fila[0]) for fila in ensamble._predictors],
        },
        "mlp": [
            [matriz.T.tolist(), sesgos.tolist()]
            for matriz, sesgos in zip(red.coefs_, red.intercepts_, strict=True)
        ],
    }
    archivo = BASE / "web" / "modelos.json"
    archivo.parent.mkdir(exist_ok=True)
    archivo.write_text(json.dumps(parametros, allow_nan=False, separators=(",", ":")),
                       encoding="utf-8")
    print(f"Exportados tres modelos con {dimension} columnas a web/modelos.json")


if __name__ == "__main__":
    exportar()
