"""Simulador de entregas de Olist."""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

import streamlit as st

if sys.platform == "emscripten":
    from inferencia import predecir
else:
    from entrenar import predecir

FUENTE = "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"


RESULTADOS = Path(__file__).resolve().parent / "resultados"
MODELOS = {
    "logistica": "Regresión logística",
    "histograma": "Gradient Boosting",
    "mlp": "Red neuronal MLP",
}
ESTADOS = {
    "AC": "Acre", "AL": "Alagoas", "AP": "Amapá", "AM": "Amazonas",
    "BA": "Bahia", "CE": "Ceará", "DF": "Distrito Federal", "ES": "Espírito Santo",
    "GO": "Goiás", "MA": "Maranhão", "MT": "Mato Grosso", "MS": "Mato Grosso do Sul",
    "MG": "Minas Gerais", "PA": "Pará", "PB": "Paraíba", "PR": "Paraná",
    "PE": "Pernambuco", "PI": "Piauí", "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte", "RS": "Rio Grande do Sul", "RO": "Rondônia",
    "RR": "Roraima", "SC": "Santa Catarina", "SP": "São Paulo",
    "SE": "Sergipe", "TO": "Tocantins",
}

# Etiqueta, mínimo, paso, formato y ayuda.
CAMPOS = {
    "dias_restantes": ("Días restantes", 1, 1, "%d",
                       "Días calendario entre el despacho y la fecha prometida."),
    "dias_preparacion": ("Días de preparación", 0, 1, "%d",
                         "Días calendario entre la compra y la entrega al transportista."),
    "distancia_km": ("Distancia (km)", 0.0, 10.0, "%.2f",
                     "Distancia aproximada en línea recta entre las zonas postales."),
    "peso_kg": ("Peso total (kg)", 0.001, 0.1, "%.3f",
                "Suma del peso de todos los artículos del pedido."),
    "flete_brl": ("Flete (R$)", 0.0, 1.0, "%.2f", "Suma del flete en reales brasileños."),
    "articulos": ("Artículos", 1, 1, "%d", "Cantidad total de unidades enviadas."),
}

ESTILOS = """
<style>
:root {
    --marino:#183f61; --petroleo:#087f76; --ambar:#df951e;
    --gris:#50687a; --borde:#dce6ee; --pista:#e9eff4;
}
[data-testid="stMainBlockContainer"] {
    max-width:1210px; padding:2.6rem 2rem 1.1rem;
}
header[data-testid="stHeader"] {background:transparent; height:0}
.st-key-datos, .panel-olist {
    padding:22px 24px; border:1px solid var(--borde);
    background:white; border-radius:18px; color:var(--marino);
}
.st-key-datos [data-testid="stWidgetLabel"] p {font-weight:600}
.st-key-datos button p {font-size:.93rem}
.olist {color:var(--marino); font-variant-numeric:tabular-nums; line-height:1.35}
.olist h1, .olist h2, .olist p {color:inherit; margin:0; padding:0; line-height:1.32}
.olist h1 {font-size:2rem; letter-spacing:-.04em; font-weight:750}
.olist h2 {font-size:1.28rem; letter-spacing:-.025em; font-weight:700}
.olist .nota {font-size:.91rem; color:var(--gris); line-height:1.42}
.olist .marca {color:var(--petroleo); font-weight:800}
.olist .menor {font-size:.83rem; color:var(--gris)}
.olist .sobrelinea {font-size:.77rem; letter-spacing:.1em; font-weight:700; text-transform:uppercase}
.olist .fila {display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap}
.olist .resultado {
    background:var(--marino); color:white; border-radius:18px;
    padding:21px 25px 19px; margin-bottom:16px;
}
.olist .resultado .sobrelinea {color:#d2e2ef}
.olist .estado {
    padding:5px 12px; font-size:.88rem; font-weight:700; border-radius:8px;
    background:#c5f2e8; color:#09534e;
}
.olist .alerta {color:#744007; background:#ffe4ad}
.olist .cifra {
    font-size:3.45rem; letter-spacing:-.05em; font-weight:720; line-height:1.1;
    white-space:nowrap;
}
.olist .pronostico {display:flex; align-items:center; flex-wrap:wrap; gap:12px 24px; margin:9px 0 15px}
.olist .pronostico strong {font-size:1.1rem}
.olist .umbral {color:#d2e2ef; font-size:.91rem}
.olist .accion {border-top:1px solid #ffffff30; padding-top:12px; font-size:.95rem}
.olist .barra {background:var(--pista); height:11px; border-radius:6px; position:relative; margin-top:7px}
.olist .barra span {display:block; height:100%; border-radius:6px}
.olist .corte {
    position:absolute; top:-3px; width:3px; height:17px;
    border-radius:2px; background:var(--marino); box-shadow:0 0 0 1px white;
}
.olist .modelo {margin:17px 0; font-size:.98rem; font-weight:600}
.olist .modelo .menor {font-weight:400; margin-left:8px}
.olist .modelo b {font-size:1.02rem}
.olist .leyenda {display:inline-block; vertical-align:middle; width:3px; height:14px;
                 background:var(--marino); margin-right:6px}
.olist .pie {border-top:1px solid var(--borde); padding-top:13px}
.olist .paneles {display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:16px}
.olist .metrica {display:flex; align-items:center; gap:12px; font-size:.86rem; margin-top:3px}
.olist .metrica .barra {flex:1; margin:0}
.olist .metrica b {min-width:3.4em; text-align:right}
.olist .tabla {overflow-x:auto}
.olist table {width:100%; border-collapse:collapse; font-size:.92rem; color:var(--marino)}
.olist th, .olist td {border:none; border-bottom:1px solid var(--borde); text-align:right;
                     white-space:nowrap; padding:9px 10px; font-variant-numeric:tabular-nums}
.olist th {color:var(--gris); font-weight:600; font-size:.85rem}
.olist tr > :first-child {text-align:left}
.olist .elegido {background:#e5f5f1; color:#075f58; font-weight:650}
.olist .matriz {margin:13px 0 17px}
.olist .matriz td, .olist .matriz th {text-align:center}
.olist .matriz td {font-size:1.28rem; font-weight:700; border:3px solid white; background:#e5f5f1}
.olist .matriz .error {background:#fff0d4; color:#834c0d}
.olist a {color:#076f67}
@media(max-width:900px) {
    [data-testid="stMainBlockContainer"] {padding-left:1rem; padding-right:1rem}
    .st-key-datos, .panel-olist, .olist .resultado {padding:17px}
    .olist .paneles {grid-template-columns:minmax(0,1fr)}
    .olist .cifra {font-size:2.8rem}
    .olist h1 {font-size:1.7rem}
    .olist .panel-olist {min-width:0}
}
@media(max-width:600px) {
    .olist .modelo .menor {display:block; margin:0}
    .olist .pronostico {gap:7px}
    .olist .matriz td, .olist .matriz th {padding:7px 5px; font-size:.85rem}
}
</style>
"""


def porcentaje(x, decimales=1):
    return f"{x * 100:.{decimales}f} %".replace(".", ",")


def valores_visibles(salida):
    """Distingue los puntajes cercanos al umbral."""
    puntaje, umbral = salida["probabilidad"], salida["umbral"]
    for decimales in range(1, 5):
        valor = porcentaje(puntaje, decimales)
        corte = porcentaje(umbral, decimales)
        if valor != corte or puntaje == umbral:
            return valor, corte
    return ("< " if puntaje < umbral else "> ") + corte, corte


def decimal(x):
    return f"{x:.3f}".replace(".", ",")


def miles(n):
    return f"{n:,}".replace(",", ".")


def leer(nombre):
    return json.loads((RESULTADOS / nombre).read_text(encoding="utf-8"))


def cargar_ejemplo(pedido):
    """Carga una copia del pedido."""
    st.session_state.pedido = pedido.copy()
    for campo, valor in pedido.items():
        st.session_state[campo] = valor


def guardar_cambio(campo):
    # Conserva los cambios al pasar de una vista a otra.
    st.session_state.pedido[campo] = st.session_state[campo]


def controles(ejemplos, rangos):
    if "pedido" not in st.session_state:
        cargar_ejemplo(ejemplos["alto"])
    pedido = st.session_state.pedido
    for campo, valor in pedido.items():
        st.session_state.setdefault(campo, valor)

    st.html("""
        <div class="olist"><h2>Datos del despacho</h2>
        <p class="nota">Elige un pedido de ejemplo o modifica sus datos.</p></div>
    """)
    with st.container(horizontal=True, gap="small"):
        for nivel in ("alto", "medio", "bajo"):
            caso = ejemplos[nivel]
            st.button(
                f"Riesgo {nivel}", key=f"caso_{nivel}", width="stretch",
                type="primary" if caso == pedido else "secondary",
                on_click=cargar_ejemplo, args=(caso,),
            )

    columnas = st.columns(2)
    for columna, campo in zip(columnas, ("origen", "destino")):
        columna.selectbox(
            f"Estado de {campo}", options=rangos[campo], key=campo,
            format_func=lambda sigla: f"{sigla} · {ESTADOS[sigla]}",
            on_change=guardar_cambio, args=(campo,),
        )
    for i, (campo, (etiqueta, minimo, paso, formato, ayuda)) in enumerate(CAMPOS.items()):
        if i % 2 == 0:
            columnas = st.columns(2)
        columnas[i % 2].number_input(
            etiqueta, min_value=minimo, step=paso, format=formato, key=campo,
            help=ayuda, on_change=guardar_cambio, args=(campo,),
        )
    st.html("""
        <div class="olist"><p class="menor">
        Si cambias la ruta, ajusta también la distancia en línea recta.
        La estimación se actualiza al confirmar cada cambio.</p></div>
    """)
    return pedido


def fila_modelo(nombre, salida):
    puntaje, umbral = salida["probabilidad"], salida["umbral"]
    valor, corte = valores_visibles(salida)
    color = "var(--ambar)" if salida["alerta"] else "var(--petroleo)"
    estado = "con alerta" if salida["alerta"] else "sin alerta"
    return f"""
        <div class="modelo" aria-label="{nombre}, {estado}">
        <div class="fila"><div>{nombre}<span class="menor">Umbral {corte}</span></div>
        <b>{escape(valor)}</b></div>
        <div class="barra" aria-hidden="true">
        <span style="width:{100 * puntaje:.4f}%; background:{color}"></span>
        <i class="corte" style="left:{100 * umbral:.4f}%"></i></div></div>
    """


def pronostico(salidas, elegido):
    principal = salidas[elegido]
    valor, corte = valores_visibles(principal)
    if principal["alerta"]:
        estado, clase = "Alerta activa", "alerta"
        accion = "Prioriza este pedido y verifica el plazo con el transportista."
    else:
        estado, clase = "Sin alerta", ""
        accion = "Mantén el seguimiento habitual y revisa cualquier novedad en la ruta."
    filas = "".join(fila_modelo(nombre, salidas[k]) for k, nombre in MODELOS.items())
    return f"""
        <div class="olist">
          <div class="resultado">
            <div class="fila"><span class="sobrelinea">Riesgo de retraso</span>
            <span class="estado {clase}">{estado}</span></div>
            <div class="pronostico">
              <span class="cifra">{escape(valor)}</span>
              <div><strong>{MODELOS[elegido]}</strong>
              <div class="umbral">Umbral de alerta {corte}</div></div>
            </div>
            <p class="accion">{accion}</p>
          </div>
          <div class="panel-olist">
            <div class="fila"><h2>Comparación de modelos</h2>
              <span class="menor"><i class="leyenda"></i>Umbral de alerta</span></div>
            {filas}
            <p class="nota pie">Cada modelo activa la alerta al alcanzar su umbral.
            Los puntajes estiman el riesgo y no se han calibrado como probabilidades.</p>
          </div>
        </div>
    """


def simulador(resumen):
    izquierda, derecha = st.columns([0.47, 0.53], gap="medium")
    with izquierda, st.container(key="datos", gap="small"):
        pedido = controles(leer("ejemplos.json"), resumen["rangos"])
    with derecha:
        rangos = resumen["rangos"]
        ruta = f"{pedido['origen']}-{pedido['destino']}"
        if ruta not in rangos["rutas"]:
            st.warning(f"No hubo envíos {ruta} en el entrenamiento. Interpreta el puntaje con cautela.")
        if pedido["origen"] != pedido["destino"] and pedido["distancia_km"] == 0:
            st.warning("El envío cruza de un estado a otro. Revisa la distancia de 0 km.")
        fuera = [CAMPOS[k][0].lower() for k in CAMPOS
                 if not rangos[k][0] <= pedido[k] <= rangos[k][1]]
        if fuera:
            st.warning("El modelo tiene menos respaldo para estos valores fuera del "
                       "rango de entrenamiento: " + ", ".join(fuera) + ".")
        try:
            salidas = predecir(pedido)
        except ValueError as error:
            st.warning(str(error))
            return
        st.html(pronostico(salidas, resumen["ganador"]))


def barras_ap(resumen):
    """Compara la AP en una misma escala."""
    filas = []
    for clave, nombre in MODELOS.items():
        barras = []
        for fase, etiqueta, color in (
            ("validacion", "Validación", "var(--marino)"),
            ("prueba", "Prueba", "var(--petroleo)"),
        ):
            ap = resumen[fase][clave]["ap"]
            barras.append(f"""
                <div class="metrica">
                <span style="width:5em">{etiqueta}</span>
                <div class="barra" aria-hidden="true">
                  <span style="background:{color};width:{ap * 100:.4f}%"></span>
                </div><b>{decimal(ap)}</b></div>
            """)
        filas.append(f'<div class="modelo">{nombre}{"".join(barras)}</div>')
    return "".join(filas)


def tabla_prueba(resumen):
    campos = {
        "ap": "AP", "roc_auc": "AUC ROC", "precision": "Precisión",
        "recall": "Sensibilidad", "f1": "F1", "exactitud": "Exactitud", "umbral": "Umbral",
    }
    cabecera = "".join(f'<th scope="col">{titulo}</th>' for titulo in campos.values())
    filas = []
    for clave, nombre in MODELOS.items():
        datos = resumen["prueba"][clave]
        clase = "elegido" if clave == resumen["ganador"] else ""
        celdas = "".join(f"<td>{decimal(datos[c])}</td>" for c in campos)
        filas.append(f'<tr class="{clase}"><td>{nombre}</td>{celdas}</tr>')
    return f"""
        <div class="tabla"><table aria-label="Métricas de prueba">
        <thead><tr><th scope="col">Modelo</th>{cabecera}</tr></thead>
        <tbody>{"".join(filas)}</tbody></table></div>
    """


def evaluacion(resumen):
    elegido = resumen["ganador"]
    m = resumen["prueba"][elegido]
    tp, fn, fp, tn = (m[k] for k in ("tp", "fn", "fp", "tn"))
    st.html(f"""
        <div class="olist">
          <div class="paneles">
          <div class="panel-olist">
            <h2>Precisión media (AP)</h2>
            <p class="nota">Validación de abril a junio y prueba de julio a agosto de 2018.</p>
            {barras_ap(resumen)}
            <p class="nota pie">El simulador usa <b>{MODELOS[elegido]}</b> por su mayor AP en validación.
            Esta métrica evalúa qué tan bien se priorizan los pedidos con retraso.</p>
          </div>
          <div class="panel-olist">
            <h2>Alertas del modelo elegido</h2>
            <p class="nota">{miles(m["n"])} pedidos de prueba. El {porcentaje(m["prevalencia"])}
            llegó después de la fecha prometida.</p>
            <div class="tabla">
            <table class="matriz" aria-label="Matriz de confusión en prueba">
              <thead><tr><th scope="col">Entrega real</th><th scope="col">Con alerta</th>
              <th scope="col">Sin alerta</th></tr></thead>
              <tbody><tr><th scope="row">Tarde</th><td>{miles(tp)}</td>
              <td class="error">{miles(fn)}</td></tr>
              <tr><th scope="row">A tiempo</th><td class="error">{miles(fp)}</td>
              <td>{miles(tn)}</td></tr></tbody>
            </table>
            </div>
            <p class="nota">El modelo detectó <b>{miles(tp)} de {miles(tp + fn)} retrasos</b>.
            De las {miles(tp + fp)} alertas, {miles(fp)} correspondieron a pedidos que
            llegaron a tiempo.</p>
          </div>
          </div>
          <div class="panel-olist">
            <h2>Resultados en prueba</h2>
            <p class="nota">El umbral de cada modelo se ajustó en validación para maximizar F1,
            que combina precisión y sensibilidad.</p>
            {tabla_prueba(resumen)}
          </div>
        </div>
    """)


def cambiar_vista(nombre):
    st.session_state.vista = nombre


def principal():
    st.set_page_config(page_title="Olist · Alerta de entregas", layout="wide")
    st.html(ESTILOS)
    titulo, menu = st.columns([0.72, 0.28], vertical_alignment="center")
    with titulo:
        st.html("""
        <div class="olist">
        <h1><span class="marca">Olist</span> · Alerta de entregas</h1>
        <p class="nota">Identifica al despachar qué pedidos podrían llegar después de la fecha prometida.</p>
        </div>
        """)
    vista = st.session_state.setdefault("vista", "Simulador")
    with menu, st.container(horizontal=True, gap="small"):
        for opcion in ("Simulador", "Evaluación"):
            st.button(
                opcion, key=f"ver_{opcion}", width="stretch",
                type="primary" if opcion == vista else "secondary",
                on_click=cambiar_vista, args=(opcion,),
            )
    try:
        resumen = leer("resumen.json")
        if vista == "Simulador":
            simulador(resumen)
        else:
            evaluacion(resumen)
    except FileNotFoundError:
        st.error("No se pudieron cargar los modelos. "
                 "Vuelve a cargar la aplicación.")
        return

    st.html(f"""
      <div class="olist fila">
      <span class="menor">Un vendedor por pedido y al menos un día de plazo al despacho.</span>
      <span class="menor"><a href="{escape(FUENTE)}" target="_blank" rel="noopener noreferrer">
        Datos de Olist</a> · Brasil, 2016–2018</span>
      </div>
    """)


if __name__ == "__main__":
    principal()
