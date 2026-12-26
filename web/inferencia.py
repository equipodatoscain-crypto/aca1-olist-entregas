"""Predicción de los modelos de Olist con la biblioteca estándar de Python."""

import json
import math
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def cargar():
    carpeta = Path(__file__).resolve().parent
    parametros = json.loads((carpeta / "modelos.json").read_text(encoding="utf-8"))
    ruta = Path("resultados/resumen.json")
    # Stlite y la versión local usan rutas distintas.
    archivo = (carpeta if (carpeta / ruta).is_file() else carpeta.parent) / ruta
    resumen = json.loads(archivo.read_text(encoding="utf-8"))
    for nombre, umbral in parametros["umbrales"].items():
        if umbral != resumen["validacion"][nombre]["umbral"]:
            raise ValueError("Los parámetros y las métricas proceden de ajustes distintos.")
    return parametros, resumen


def preparar(entrada, parametros, resumen, imputar):
    if set(entrada) != set(parametros["entradas"]):
        raise ValueError("Se requieren exactamente las ocho variables de entrada.")
    datos = dict(entrada)
    columnas = parametros["preparacion"]
    for campo, *_ in columnas["numericas"]:
        if campo not in entrada:
            continue
        valor = datos[campo]
        v = math.nan if valor is None else float(valor)
        datos[campo] = v
        if imputar and math.isnan(v):
            continue
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"{campo} debe ser un número finito no negativo.")
        if campo in ("dias_preparacion", "dias_restantes", "articulos") and not v.is_integer():
            raise ValueError(f"{campo} debe ser entero.")
        if campo in ("dias_restantes", "articulos", "peso_kg") and v <= 0:
            raise ValueError(f"{campo} debe ser positivo.")

    # Calcula las variables antes de imputar.
    datos["misma_region"] = int(datos["origen"] == datos["destino"])
    datos["km_por_dia"] = datos["distancia_km"] / datos["dias_restantes"]
    datos["flete_unitario"] = datos["flete_brl"] / datos["articulos"]
    x = []
    for campo, mediana, media, escala in columnas["numericas"]:
        v = datos[campo]
        if math.isnan(v):
            v = mediana
        x.append((math.log1p(v) - media) / escala)
    for campo, moda, indices, cantidad in columnas["estados"]:
        valor = datos[campo]
        if imputar and (valor is None or valor != valor):
            valor = moda
        if valor not in resumen["rangos"][campo]:
            raise ValueError(f"El estado de {campo} no está representado en el entrenamiento.")
        indicadores = [0.0] * cantidad
        indicadores[indices[valor]] = 1.0
        x.extend(indicadores)
    return x


def sigmoide(z):
    if z < -700:
        return math.exp(z)
    return 1.0 / (1.0 + math.exp(-z))


def lineal(x, pesos, sesgo):
    return math.fsum(a * b for a, b in zip(x, pesos)) + sesgo


def red(x, capas):
    for matriz, sesgos in capas[:-1]:
        x = [max(0.0, lineal(x, w, b)) for w, b in zip(matriz, sesgos)]
    ultima, sesgo = capas[-1]
    return lineal(x, ultima[0], sesgo[0])


def ensamble(x, modelo):
    z = modelo["base"]
    for nodos in modelo["arboles"]:
        nodo = nodos[0]
        while isinstance(nodo, list):
            columna, punto, izquierda, derecha = nodo
            nodo = nodos[izquierda if x[columna] <= punto else derecha]
        z += nodo
    return z


def predecir(entrada, *, imputar=False):
    """Aplica los tres modelos al mismo pedido."""
    parametros, resumen = cargar()
    x = preparar(entrada, parametros, resumen, imputar)
    valores = {
        "logistica": lineal(x, *parametros["logistica"]),
        "histograma": ensamble(x, parametros["histograma"]),
        "mlp": red(x, parametros["mlp"]),
    }
    salidas = {}
    for nombre, z in valores.items():
        puntaje = sigmoide(z)
        umbral = parametros["umbrales"][nombre]
        # Evita que el redondeo cambie la alerta.
        if math.isclose(puntaje, umbral, rel_tol=0.0, abs_tol=1e-14):
            puntaje = umbral
        salidas[nombre] = {
            "probabilidad": puntaje, "umbral": umbral, "alerta": puntaje >= umbral,
        }
    return salidas
