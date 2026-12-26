"""Preparación reproducible de los pedidos de Olist para el ACA 1.

El archivo de entrada es el ZIP de Olist descargado desde Kaggle. Para
repetir solo el modelado basta con la tabla reducida incluida en datos/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
FUENTE = "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"
ENTRADAS = [
    "dias_restantes", "dias_preparacion", "origen", "destino",
    "distancia_km", "peso_kg", "flete_brl", "articulos",
]
FECHAS = ["despacho", "promesa"]
BLOQUES = {
    "entrenamiento": ("2016-10-01", "2018-04-01"),
    "validacion": ("2018-04-01", "2018-07-01"),
    "prueba": ("2018-07-01", "2018-09-01"),
}


def leer_fuentes(ruta):
    """Tomar solo los campos necesarios. Los prefijos postales conservan ceros."""
    campos = {
        "orders": ["order_id", "customer_id", "order_status",
                   "order_purchase_timestamp", "order_delivered_carrier_date",
                   "order_delivered_customer_date", "order_estimated_delivery_date"],
        "customers": ["customer_id", "customer_zip_code_prefix", "customer_state"],
        "sellers": ["seller_id", "seller_zip_code_prefix", "seller_state"],
        "order_items": ["order_id", "order_item_id", "product_id", "seller_id", "freight_value"],
        "products": ["product_id", "product_weight_g"],
        "geolocation": ["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"],
    }
    tablas = {}
    with ZipFile(ruta) as paquete:
        for nombre, columnas in campos.items():
            tipos = {c: str for c in columnas if c.endswith("_prefix")}
            with paquete.open(f"olist_{nombre}_dataset.csv") as entrada:
                tablas[nombre] = pd.read_csv(entrada, usecols=columnas, dtype=tipos)
    return tablas


def _distancia(lat1, lon1, lat2, lon2):
    """Haversine con radio medio de 6.371 km. No es distancia por carretera."""
    a, b, c, d = np.radians([lat1, lon1, lat2, lon2])
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def integrar(tablas):
    """Agregar ítems antes de unirlos para mantener una fila por pedido."""
    ordenes, items = tablas["orders"], tablas["order_items"]
    if ordenes.order_id.duplicated().any() or items.duplicated(["order_id", "order_item_id"]).any():
        raise ValueError("La llave del pedido o de su línea está repetida.")
    productos = tablas["products"].copy()
    productos.loc[productos.product_weight_g <= 0, "product_weight_g"] = np.nan
    lineas = items.merge(productos, how="left", on="product_id", validate="many_to_one")
    resumen = lineas.groupby("order_id", sort=False).agg(
        vendedores=("seller_id", "nunique"),
        seller_id=("seller_id", "first"),
        articulos=("order_item_id", "size"),
        peso_kg=("product_weight_g", "sum"),
        pesos_validos=("product_weight_g", "count"),
        flete_brl=("freight_value", "sum"),
        fletes_validos=("freight_value", "count"),
    ).reset_index()
    # Evitar presentar una suma parcial como peso o flete total.
    resumen.loc[resumen.pesos_validos < resumen.articulos, "peso_kg"] = np.nan
    resumen.loc[resumen.fletes_validos < resumen.articulos, "flete_brl"] = np.nan
    resumen["peso_kg"] = resumen.peso_kg / 1000
    resumen["flete_brl"] = resumen.flete_brl.round(2)
    datos = (ordenes.merge(resumen, how="left", on="order_id", validate="one_to_one")
             .merge(tablas["customers"], how="left", on="customer_id", validate="many_to_one")
             .merge(tablas["sellers"], how="left", on="seller_id", validate="many_to_one"))

    # Entendemos el catálogo postal como una referencia geográfica estática.
    # Filtramos puntos extremos antes de calcular una posición típica por prefijo.
    geo = tablas["geolocation"]
    posible = geo.geolocation_lat.between(-34, 6) & geo.geolocation_lng.between(-74, -32)
    ubicacion = geo.loc[posible].groupby("geolocation_zip_code_prefix").median()
    for rol, clave in (("origen", "seller"), ("destino", "customer")):
        datos[rol] = datos[f"{clave}_state"]
        for eje in ("lat", "lng"):
            datos[f"{rol}_{eje}"] = datos[f"{clave}_zip_code_prefix"].map(
                ubicacion[f"geolocation_{eje}"]
            )
    datos["distancia_km"] = _distancia(
        datos.origen_lat, datos.origen_lng, datos.destino_lat, datos.destino_lng
    ).round(2)
    assert len(datos) == len(ordenes) and datos.order_id.is_unique
    controles = {
        "pedidos_tras_union": len(datos),
        "pedidos_sin_articulos": int(datos.articulos.isna().sum()),
        "pedidos_multivendedor": int((datos.vendedores > 1).sum()),
        "prefijos_con_coordenadas": len(ubicacion),
        "puntos_fuera_del_recuadro": int((~posible).sum()),
        "productos_sin_peso_positivo": int(productos.product_weight_g.isna().sum()),
    }
    return datos, controles


def construir_cohorte(datos):
    """Clasificar por día calendario y dejar margen para observar el resultado."""
    df = datos.copy()
    for nombre, campo in (
        ("compra", "order_purchase_timestamp"), ("despacho", "order_delivered_carrier_date"),
        ("recepcion", "order_delivered_customer_date"), ("promesa", "order_estimated_delivery_date"),
    ):
        df[nombre] = pd.to_datetime(df[campo], errors="coerce")
    flujo = []

    def filtrar(mascara, motivo):
        nonlocal df
        antes = len(df)
        df = df.loc[mascara].copy()
        flujo.append({"criterio": motivo, "excluidos": antes - len(df), "conservados": len(df)})

    filtrar(df.order_status.eq("delivered"), "Estado entregado")
    filtrar(df[["compra", "despacho", "promesa", "recepcion"]].notna().all(axis=1),
            "Cuatro fechas conocidas")
    filtrar((df.compra <= df.despacho) & (df.despacho <= df.recepcion),
            "Compra, despacho y recepción en orden cronológico")
    filtrar(df.vendedores.eq(1), "Un solo vendedor por pedido")
    for c in ("compra", "despacho", "recepcion", "promesa"):
        df[c] = df[c].dt.normalize()
    df["dias_preparacion"] = (df.despacho - df.compra).dt.days
    df["dias_restantes"] = (df.promesa - df.despacho).dt.days
    filtrar(df.dias_restantes.ge(1), "Al menos un día de plazo al despacho")
    df["articulos"] = df.articulos.astype(int)

    # El retraso ya se conoce al terminar la fecha pactada si aún no hay recepción.
    # Los cortes se hacen por despacho y promesa, nunca por el día real de entrega.
    df["tarde"] = (df.recepcion > df.promesa).astype(int)
    df["bloque"] = ""
    for nombre, (inicio, fin) in BLOQUES.items():
        dentro = df.despacho.ge(inicio) & df.despacho.lt(fin) & df.promesa.lt(fin)
        df.loc[dentro, "bloque"] = nombre
    filtrar(df.bloque.ne(""), "Despacho y vencimiento dentro del mismo bloque")
    columnas = FECHAS + ENTRADAS + ["tarde", "bloque"]
    salida = df[columnas].sort_values("despacho", kind="stable").reset_index(drop=True)
    validar(salida)
    return salida, flujo


def validar(df):
    """Comprobar la unidad de análisis, las fechas y el esquema predictivo."""
    assert list(df.columns) == FECHAS + ENTRADAS + ["tarde", "bloque"]
    assert set(df.bloque) == set(BLOQUES)
    assert df.dias_restantes.ge(1).all() and df.dias_preparacion.ge(0).all()
    assert df.articulos.ge(1).all() and df.flete_brl.dropna().ge(0).all()
    assert df.dias_restantes.eq((df.promesa - df.despacho).dt.days).all()
    for nombre, (inicio, fin) in BLOQUES.items():
        parte = df.loc[df.bloque == nombre]
        assert parte.despacho.min() >= pd.Timestamp(inicio)
        assert parte.promesa.max() < pd.Timestamp(fin)
        assert set(parte.tarde) == {0, 1}


def preparar(zip_path=None):
    """Con una ruta integra los originales. Sin ruta lee la copia analítica local."""
    if zip_path is None:
        df = pd.read_csv(BASE / "datos" / "pedidos.csv.gz", parse_dates=FECHAS)
        auditoria = json.loads((BASE / "resultados" / "auditoria.json").read_text(encoding="utf-8"))
        validar(df)
        assert len(df) == auditoria["flujo"][-1]["conservados"]
        return df, auditoria

    ruta = Path(zip_path)
    tablas = leer_fuentes(ruta)
    integrados, controles = integrar(tablas)
    df, flujo = construir_cohorte(integrados)
    auditoria = {
        "fuente": FUENTE,
        "sha256": hashlib.sha256(ruta.read_bytes()).hexdigest(),
        "filas": {nombre: len(t) for nombre, t in tablas.items()},
        "nulos_fuentes": {k: t.isna().sum().to_dict() for k, t in tablas.items()},
        "controles": controles,
        "flujo": flujo,
        "nulos": df[ENTRADAS].isna().sum().to_dict(),
        "cortes_inicio_fin_exclusivo": BLOQUES,
    }
    return df, auditoria


def guardar(df, auditoria):
    """Entregar sin identificadores, coordenadas ni fechas de recepción reales."""
    for nombre in ("datos", "resultados"):
        (BASE / nombre).mkdir(exist_ok=True)
    df.to_csv(BASE / "datos" / "pedidos.csv.gz", index=False, lineterminator="\n",
              compression={"method": "gzip", "mtime": 0})
    (BASE / "resultados" / "auditoria.json").write_text(
        json.dumps(auditoria, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def derivar_entradas(x):
    """Tres relaciones conocidas al despacho, también para predicciones en la app."""
    base = x[ENTRADAS].copy()
    base["misma_region"] = (base.origen == base.destino).astype(int)
    base["km_por_dia"] = base.distancia_km / base.dias_restantes
    base["flete_unitario"] = base.flete_brl / base.articulos
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Integrar las seis tablas del ZIP de Olist.")
    parser.add_argument("zip", type=Path, help="Ruta del ZIP descargado desde Kaggle")
    args = parser.parse_args()
    pedidos, informe = preparar(args.zip)
    guardar(pedidos, informe)
    print(pd.DataFrame(informe["flujo"]).to_string(index=False))
    print(pedidos.groupby("bloque").tarde.agg(["size", "sum", "mean"]))
