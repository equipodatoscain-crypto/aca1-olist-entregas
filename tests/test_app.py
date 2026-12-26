"""Pruebas de integración de Streamlit."""

import json
from pathlib import Path
import sys
import unittest

from streamlit.testing.v1 import AppTest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from entrenar import predecir


def leer(nombre):
    return json.loads((RAIZ / "resultados" / nombre).read_text(encoding="utf-8"))


class SimuladorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ejemplos = leer("ejemplos.json")
        cls.resumen = leer("resumen.json")
        cls.elegido = cls.resumen["ganador"]

    def setUp(self):
        self.app = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=45).run()
        self.comprobar_estado()

    def comprobar_estado(self):
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        return "\n".join(e.proto.body for e in self.app.get("html"))

    def comprobar_prediccion(self, pedido):
        html = self.comprobar_estado()
        campos = {w.key: w.value for w in [*self.app.number_input, *self.app.selectbox]}
        self.assertEqual(campos, pedido)
        self.assertEqual(self.app.session_state["pedido"], pedido)
        esperado = predecir(pedido)
        self.assertEqual(len(esperado), 3)
        for salida in esperado.values():
            for campo in ("probabilidad", "umbral"):
                valor = f"{100 * salida[campo]:.1f} %".replace(".", ",")
                self.assertIn(valor, html)
        principal = esperado[self.elegido]
        self.assertIn("Alerta activa" if principal["alerta"] else "Sin alerta", html)
        valor = f'{100 * principal["probabilidad"]:.1f} %'.replace(".", ",")
        self.assertIn(f'<span class="cifra">{valor}</span>', html)

    def test_cargar_ejemplos_y_restablecer(self):
        self.comprobar_prediccion(self.ejemplos["alto"])
        for nivel in ("medio", "bajo", "alto"):
            with self.subTest(nivel=nivel):
                self.app.button(key=f"caso_{nivel}").click().run()
                self.assertFalse(self.app.warning)
                self.comprobar_prediccion(self.ejemplos[nivel])

    def test_demostracion_sustentacion(self):
        # Solo cambia el plazo del envío de SP a BA.
        self.assertIn("Alerta activa", self.comprobar_estado())
        self.app.number_input(key="dias_restantes").set_value(25).run()
        self.comprobar_prediccion(dict(self.ejemplos["alto"], dias_restantes=25))
        self.assertIn("Sin alerta", self.comprobar_estado())

    def test_cambio_de_plazo_y_ruta(self):
        self.app.button(key="caso_bajo").click().run()
        self.assertIn("Sin alerta", self.comprobar_estado())
        self.app.number_input(key="dias_restantes").set_value(2).run()
        pedido = dict(self.ejemplos["bajo"], dias_restantes=2)
        self.comprobar_prediccion(pedido)
        self.assertIn("Alerta activa", self.comprobar_estado())
        self.app.selectbox(key="destino").select("RJ").run()
        self.app.number_input(key="distancia_km").set_value(362.0).run()
        self.comprobar_prediccion(dict(pedido, destino="RJ", distancia_km=362.0))

    def test_evaluacion_y_regreso(self):
        self.app.number_input(key="articulos").set_value(4).run()
        self.app.button(key="ver_Evaluación").click().run()
        html = self.comprobar_estado()
        self.assertIn("Resultados en prueba", html)
        for campo in ("tp", "fp", "tn", "fn"):
            cantidad = self.resumen["prueba"][self.elegido][campo]
            self.assertIn(f"{cantidad:,}".replace(",", "."), html)
        for datos in self.resumen["prueba"].values():
            for campo in ("ap", "roc_auc", "f1", "precision", "recall"):
                self.assertIn(f"{datos[campo]:.3f}".replace(".", ","), html)
        self.app.button(key="ver_Simulador").click().run()
        self.comprobar_prediccion(dict(self.ejemplos["alto"], articulos=4))

    def test_puntaje_cercano_al_umbral(self):
        self.app.number_input(key="dias_restantes").set_value(22).run()
        self.app.number_input(key="dias_preparacion").set_value(6).run()
        html = self.comprobar_estado()
        self.assertIn("18,26 %", html)
        self.assertIn("18,33 %", html)
        self.assertIn("Sin alerta", html)

    def test_distancia_entre_estados(self):
        self.app.number_input(key="distancia_km").set_value(0.0).run()
        self.comprobar_estado()
        self.assertIn("0 km", self.app.warning[0].value)
        self.app.selectbox(key="destino").select("SP").run()
        self.assertFalse(self.app.warning)

    def test_ruta_sin_antecedentes(self):
        self.app.selectbox(key="origen").select("BA").run()
        self.app.selectbox(key="destino").select("RR").run()
        self.comprobar_estado()
        self.assertIn("BA-RR", self.app.warning[0].value)
        self.app.button(key="caso_alto").click().run()
        self.assertFalse(self.app.warning)

    def test_peso_invalido(self):
        self.app.number_input(key="peso_kg").set_value(0.0).run()
        html = self.comprobar_estado()
        self.assertTrue(self.app.warning)
        self.assertNotIn('class="cifra"', html)
        self.app.button(key="caso_alto").click().run()
        self.comprobar_prediccion(self.ejemplos["alto"])

    def test_advertencia_fuera_de_rango(self):
        limite = int(self.resumen["rangos"]["dias_preparacion"][1])
        self.app.number_input(key="dias_preparacion").set_value(limite + 1).run()
        self.comprobar_estado()
        self.assertEqual(len(self.app.warning), 1)
        self.assertIn("días de preparación", self.app.warning[0].value)
        self.app.button(key="caso_alto").click().run()
        self.assertFalse(self.app.warning)
        self.comprobar_prediccion(self.ejemplos["alto"])


if __name__ == "__main__":
    unittest.main()
