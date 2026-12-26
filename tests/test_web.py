"""Comparación de las predicciones web con las de scikit-learn."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from datos import ENTRADAS, preparar
from entrenar import predecir as predecir_local
from web.inferencia import predecir as predecir_web


class PrediccionWebTest(unittest.TestCase):
    def test_ejemplo_del_poster(self):
        ejemplos = json.loads((RAIZ / "resultados/ejemplos.json").read_text(encoding="utf-8"))
        for dias in (7, 25):
            pedido = dict(ejemplos["alto"], dias_restantes=dias)
            local = predecir_local(pedido)
            web = predecir_web(pedido)
            for nombre in local:
                self.assertEqual(web[nombre]["alerta"], local[nombre]["alerta"])
                self.assertAlmostEqual(web[nombre]["probabilidad"], local[nombre]["probabilidad"])

    def test_validacion_y_prueba(self):
        pedidos, _ = preparar()
        ref = pd.read_csv(RAIZ / "resultados/predicciones.csv.gz", index_col="fila",
                          float_precision="round_trip")
        muestra = pedidos.loc[pedidos.bloque.isin(["validacion", "prueba"])]
        self.assertTrue(muestra.index.equals(ref.index))
        entradas = muestra[ENTRADAS].to_dict(orient="records")
        resultados = [predecir_web(fila, imputar=True) for fila in entradas]

        for nombre in ("logistica", "histograma", "mlp"):
            puntajes = [r[nombre]["probabilidad"] for r in resultados]
            alertas = [r[nombre]["alerta"] for r in resultados]
            umbral = resultados[0][nombre]["umbral"]
            np.testing.assert_allclose(puntajes, ref[nombre], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(alertas, ref[nombre] >= umbral)


if __name__ == "__main__":
    unittest.main()

