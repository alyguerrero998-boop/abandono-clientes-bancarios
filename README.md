# Abandono de clientes bancarios: tabla de vida, modelo predictivo y valor presente de la retención

Proyecto 1 del portafolio profesional de **Aly Dalai Guerrero Padilla** (Actuaría y Ciencia de Datos, orientación a finanzas y banca).
Materia: Cálculo Actuarial 1.

## Resumen ejecutivo

Un banco pierde clientes todos los meses, pero no todos valen lo mismo ni se van con la misma probabilidad. Este proyecto trata la permanencia de un cliente como un problema de supervivencia, igual que la de un asegurado en un seguro de vida, y lo resuelve en cuatro pasos:

1. Construye una **tabla de vida de clientes** (estimador actuarial mensual con censura) a partir de 10,000 cuentas simuladas.
2. Ajusta un **modelo Weibull de riesgos proporcionales** por máxima verosimilitud, con errores estándar propios.
3. Predice el **abandono a 12 meses** y lo compara con regresión logística y gradient boosting en clientes que no participaron en el ajuste.
4. Calcula el **valor presente actuarial del margen** de cada cliente (una anualidad temporal contingente a la permanencia) y lo usa para decidir a quién conviene contactar en una campaña de retención.

Resultados principales (semilla fija, reproducibles):

| Concepto | Resultado |
|---|---|
| Probabilidad de seguir como cliente a 12 / 36 / 60 meses | 83.6 % / 65.4 % / 54.4 % |
| A 36 meses, con nómina vs. sin nómina | 78.2 % vs. 52.0 % |
| Forma del riesgo (Weibull, parámetro k) | 0.84 (el riesgo baja con la antigüedad) |
| AUC a 12 meses en clientes de prueba (Weibull / logística / boosting) | 0.705 / 0.696 / 0.697 |
| Clientes que la regla de decisión manda contactar | 397 de 2,060 |
| Ganancia neta de esa regla, con parámetros verdaderos del simulador | 25,961 MXN |
| Ganancia neta de contactar al 20 % de mayor riesgo (Weibull) | 837 MXN |

La última fila es la conclusión práctica: ordenar por riesgo no basta, porque un cliente de bajo margen que probablemente se vaya no justifica el costo del contacto. Importa el riesgo multiplicado por lo que el cliente deja de aportar.

## Documentación teórica

El fundamento (por qué, para qué y cómo) está en [`docs/Trabajo del Proyecto 1 Abandono de clientes bancarios.pdf`](docs/Trabajo del Proyecto 1 Abandono de clientes bancarios.pdf). La misma versión en Word está en `docs/Trabajo del Proyecto 1 Abandono de clientes bancarios.docx`.

## Estructura del repositorio

```
abandono-clientes-bancarios/
├── README.md
├── requirements.txt
├── data/
│   ├── clientes_bancarios.csv         base simulada, una fila por cliente
│   └── parametros_simulacion.json     parámetros verdaderos del simulador
├── docs/
│   ├── Trabajo_del_Proyecto_1_Abandono_de_clientes_bancarios.pdf
│   └── Trabajo_del_Proyecto_1_Abandono_de_clientes_bancarios.docx
├── src/
│   ├── generar_datos.py               genera la base (semilla fija)
│   └── analisis.py                    tabla de vida, modelos, valor presente
└── resultados/                        tablas .csv, figuras .png y resumen.json
```

## Requisitos

- Python 3.10 o superior.
- Librerías: ver `requirements.txt` (numpy, pandas, scipy, scikit-learn, matplotlib).
- Probado con Python 3.12, numpy 2.5, pandas 3.0, scipy 1.18, scikit-learn 1.9 y matplotlib 3.11.
- No se necesita conexión a internet ni cuentas externas.

## Cómo ejecutarlo

Desde la carpeta raíz del repositorio:

```bash
# 1. (opcional) crear un entorno virtual
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate

# 2. instalar dependencias
pip install -r requirements.txt

# 3. regenerar la base simulada (el archivo ya viene incluido en data/)
python src/generar_datos.py

# 4. correr el análisis completo (tarda cerca de 10 segundos)
python src/analisis.py
```

El paso 3 es opcional: `data/clientes_bancarios.csv` ya está en el repositorio y el generador produce siempre el mismo archivo. Los scripts usan rutas relativas a su propia ubicación, así que funcionan lo mismo desde cualquier carpeta.

Al terminar, `resultados/` contiene:

| Archivo | Contenido |
|---|---|
| `tabla_de_vida.csv` | l_x, w_x, d_x, q_x, p_x y S_x por mes, de 0 a 71 |
| `coeficientes_weibull.csv` | coeficientes, errores estándar, razones de riesgo y valor verdadero |
| `metricas_modelos.csv` | AUC con intervalo al 95 %, PR-AUC, Brier y lift del decil superior |
| `calibracion_deciles.csv` | probabilidad predicha frente a frecuencia observada |
| `politicas_campania.csv` | ganancia neta de cada regla de contacto |
| `sensibilidad.csv` | ganancia neta con distintos costos, efectividades y tasas de descuento |
| `fig1` a `fig4` (.png) | supervivencia, curvas ROC, calibración y ganancia acumulada |
| `resumen.json` | cifras clave del análisis |

## Sobre los datos

La base es **simulada**. Los datos reales de clientes de un banco son confidenciales y no pueden publicarse, así que `generar_datos.py` crea 10,000 clientes con variables de uso común en banca minorista (edad, ingreso, saldo, nómina domiciliada, productos contratados, tarjeta de crédito, uso de la app, reclamaciones y comisiones) y tiempos de abandono generados con un modelo Weibull de riesgos proporcionales. Como se conocen los parámetros verdaderos, el proyecto puede comprobar que el código los recupera (tabla `coeficientes_weibull.csv`) y medir la ganancia real de cada regla de decisión.

Los montos de margen, el costo de contacto (120 MXN), la efectividad de la campaña (30 %) y la tasa de descuento (10 % anual) son supuestos declarados en `src/analisis.py` y analizados en `resultados/sensibilidad.csv`. No provienen de ningún banco.

## Limitaciones

- Con datos simulados, los resultados muestran que el método funciona, no cuánto abandonarían los clientes de un banco concreto.
- Las covariables se tratan como constantes en el tiempo. En un banco real cambian mes a mes.
- La efectividad de la campaña es un supuesto; en la práctica debería estimarse con un experimento controlado.
- Se modela un solo tipo de salida (abandono total) y no el abandono parcial de productos.

## Autor

Aly Dalai Guerrero Padilla · Actuaría y Ciencia de Datos, Universidad Michoacana de San Nicolás de Hidalgo · [github.com/alyguerrero998-boop](https://github.com/alyguerrero998-boop)
