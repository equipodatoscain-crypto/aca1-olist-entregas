# Pedidos de Olist

[Olist, *Brazilian E-Commerce Public Dataset by Olist*](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) es la fuente de las seis tablas usadas. La adaptación para este ejercicio académico conserva la licencia [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.es). Para producir `pedidos.csv.gz` se unieron las tablas, se agregaron líneas de pedido, se seleccionó la población, se derivaron variables y se quitaron identificadores y coordenadas. El archivo contiene 83.152 pedidos, uno por fila.

## ¿Qué estaba disponible al entregar el paquete al transportista?

| Campo | Significado y unidad | Uso |
| --- | --- | --- |
| `despacho` | Día en que el transportista recibió el pedido. | Corte temporal |
| `promesa` | Día previsto para recibir el pedido. | Corte temporal |
| `dias_restantes` | Días calendario entre despacho y promesa, mínimo uno. | Entrada |
| `dias_preparacion` | Días calendario entre compra y despacho. Puede valer cero. | Entrada |
| `origen`, `destino` | Siglas de los estados del vendedor y el cliente en Brasil. | Entradas |
| `distancia_km` | Distancia en línea recta entre posiciones típicas de los dos prefijos postales. | Entrada |
| `peso_kg` | Peso total de los productos en kilogramos. | Entrada |
| `flete_brl` | Suma del flete de las líneas del pedido en reales brasileños. | Entrada |
| `articulos` | Número de líneas del pedido. | Entrada |

El modelo también calcula si el origen y el destino pertenecen al mismo estado, los kilómetros por día restante y el flete por artículo. Estas tres variables se generan dentro de cada pipeline.

La columna `tarde` vale uno si el cliente recibió el pedido después del día prometido y cero si lo recibió a tiempo. La entrega durante el día prometido cuenta como puntual. La columna `bloque` identifica la muestra. Ninguna de las dos se usa para generar las entradas.

## Cómo se integraron las tablas

- Se relacionaron las líneas de `order_items` con `products` por producto. Al agregar por pedido se contaron artículos y vendedores distintos, se sumaron flete y peso, y se conservó un vendedor para la unión posterior. El análisis se limita a pedidos de un vendedor.
- Se cruzó `orders` con las líneas agregadas por pedido, con `customers` por comprador de la orden y con `sellers` por vendedor. Se comprobó que quedaran los 99.441 pedidos originales antes de filtrar.
- Para `geolocation` se descartaron coordenadas extremas fuera de la ventana de latitud [−34, 6] y longitud [−74, −32]. Se tomó la mediana de cada coordenada por prefijo y se estimó la distancia con la fórmula de Haversine. Se trata el directorio postal como referencia estática. Una distancia de cero puede corresponder a dos ubicaciones con el mismo prefijo.
- Quedaron 409 distancias y 18 pesos sin dato. Un peso no positivo o incompleto se trató como desconocido. Cada pipeline aprende cómo completar las variables numéricas con las medianas de su propia muestra de ajuste.

## Alcance de la comparación

| Bloque | Despacho y promesa | Pedidos | Tardíos |
| --- | --- | ---: | ---: |
| Entrenamiento | Octubre de 2016 a marzo de 2018 | 58.301 | 4.026 |
| Validación | Abril a junio de 2018 | 14.262 | 839 |
| Prueba | Julio y agosto de 2018 | 10.589 | 410 |

Se exigió que el plazo venciera dentro del mismo bloque del despacho. Así el incumplimiento podía saberse al cerrar cada periodo, aunque el paquete llegara después. Esta regla reduce la representación de plazos largos cerca de cada corte. El análisis retrospectivo se restringe a pedidos que terminaron entregados y con fechas coherentes. Por ello, el resultado describe esa población y no mide el riesgo de cancelación, pérdida o falta de entrega.

## Reproducción

Desde la carpeta del repositorio, `python datos.py ruta/al/olist.zip` reconstruye la tabla a partir del ZIP de Kaggle. El [registro de preparación](../resultados/auditoria.json) contiene la huella SHA-256 del archivo fuente, los conteos, los nulos y las exclusiones sucesivas. También se puede ejecutar `python entrenar.py` directamente con la tabla incluida. En `resultados/predicciones.csv.gz`, la columna `fila` corresponde al índice de la tabla analítica empezando en cero.
