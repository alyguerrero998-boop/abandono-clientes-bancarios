"""
Generador de la base simulada de clientes de un banco mexicano.

Produce:
    data/clientes_bancarios.csv        una fila por cliente
    data/parametros_simulacion.json    parametros verdaderos del simulador

Los datos son sinteticos. Los tiempos de abandono se generan con un modelo
Weibull de riesgos proporcionales (ver el documento teorico en docs/, seccion 4).
Con la misma semilla el archivo resultante es siempre identico.

Uso (desde la raiz del repositorio):
    python src/generar_datos.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DIR_DATOS = RAIZ / "data"

SEMILLA = 20241231
N_CLIENTES = 10_000
FECHA_CORTE = pd.Timestamp("2024-12-31")   # fin de la ventana de observacion
DIAS_POR_MES = 30.4375

# Parametros verdaderos del proceso de abandono (riesgos proporcionales)
FORMA_K = 0.85          # k < 1: el riesgo baja con la antiguedad del cliente
LAMBDA_0 = 0.026       # escala base (por mes elevado a k)
BETAS = {
    "nomina": -0.70,
    "productos": -0.30,         # por producto adicional, centrado en 2
    "sesiones_app": -0.035,     # por sesion mensual, centrado en 10
    "reclamaciones": 0.30,      # por reclamacion en 12 meses
    "comisiones": 0.0004,       # por peso de comisiones, centrado en 600
    "edad": -0.012,             # por anio, centrado en 40
    "log_saldo": -0.15,         # por unidad de log(saldo), centrado en 9.3
    "tarjeta": -0.25,
    "region_Norte": 0.05,
    "region_Occidente": 0.00,
    "region_Sur": 0.15,
}
# Termino no lineal que el modelo Weibull lineal no captura:
# inactividad digital (2 sesiones al mes o menos).
BETA_INACTIVO_APP = 0.35


def predictor_lineal(df: pd.DataFrame) -> np.ndarray:
    """Logaritmo del multiplicador de riesgo, con la forma verdadera."""
    lin = (
        BETAS["nomina"] * df["nomina"]
        + BETAS["productos"] * (df["productos"] - 2)
        + BETAS["sesiones_app"] * (df["sesiones_app_mes"] - 10)
        + BETAS["reclamaciones"] * df["reclamaciones_12m"]
        + BETAS["comisiones"] * (df["comisiones_12m"] - 600)
        + BETAS["edad"] * (df["edad"] - 40)
        + BETAS["log_saldo"] * (np.log(df["saldo_promedio"]) - 9.3)
        + BETAS["tarjeta"] * df["tarjeta_credito"]
        + BETAS["region_Norte"] * (df["region"] == "Norte")
        + BETAS["region_Occidente"] * (df["region"] == "Occidente")
        + BETAS["region_Sur"] * (df["region"] == "Sur-Sureste")
        + BETA_INACTIVO_APP * (df["sesiones_app_mes"] <= 2)
    )
    return lin.to_numpy()


def generar() -> pd.DataFrame:
    rng = np.random.default_rng(SEMILLA)
    n = N_CLIENTES

    # Fecha de apertura uniforme entre 2018-01-01 y 2023-12-31
    inicio = pd.Timestamp("2018-01-01")
    dias_rango = (pd.Timestamp("2023-12-31") - inicio).days
    apertura = inicio + pd.to_timedelta(rng.integers(0, dias_rango + 1, n), unit="D")

    edad = np.clip(rng.normal(40, 12, n), 18, 80).round().astype(int)
    ingreso = np.clip(np.exp(rng.normal(np.log(18_000), 0.6, n)), 5_000, 250_000)
    ingreso = ingreso.round(-2)

    region = rng.choice(["Centro", "Norte", "Occidente", "Sur-Sureste"], n,
                        p=[0.40, 0.25, 0.20, 0.15])

    prob_nomina = np.clip(0.30 + 0.20 * (ingreso > 15_000) + 0.10 * (edad.clip(25, 55) > 30), 0, 0.8)
    nomina = rng.binomial(1, prob_nomina)

    productos = 1 + rng.binomial(3, 0.28 + 0.12 * nomina)
    tarjeta = rng.binomial(1, np.clip(0.28 + 0.12 * nomina + 0.05 * (productos - 1), 0, 0.9))

    saldo = np.exp(rng.normal(np.log(ingreso * 0.75), 0.7))
    saldo = np.clip(saldo, 500, 3_000_000).round(0)

    sesiones = rng.poisson(6 + 6 * nomina + 0.0001 * ingreso.clip(0, 60_000))
    reclamaciones = rng.poisson(0.25 + 0.05 * (productos - 1))
    comisiones = np.clip(rng.gamma(shape=4.0, scale=150.0, size=n), 0, 5_000).round(0)

    df = pd.DataFrame({
        "id_cliente": np.arange(1, n + 1),
        "fecha_apertura": apertura,
        "edad": edad,
        "region": region,
        "ingreso_mensual": ingreso,
        "nomina": nomina,
        "productos": productos,
        "tarjeta_credito": tarjeta,
        "saldo_promedio": saldo,
        "sesiones_app_mes": sesiones,
        "reclamaciones_12m": reclamaciones,
        "comisiones_12m": comisiones,
    })

    # Margen mensual esperado por cliente (MXN), supuesto del simulador
    margen = (20 + 0.004 * df["saldo_promedio"] + 45 * df["tarjeta_credito"]
              + 15 * (df["productos"] - 1) + rng.normal(0, 8, n))
    df["margen_mensual"] = margen.clip(lower=10).round(2)

    # Tiempo hasta el abandono (meses desde la apertura), Weibull PH
    lam = LAMBDA_0 * np.exp(predictor_lineal(df))
    e = rng.exponential(1.0, n)
    t_abandono = (e / lam) ** (1.0 / FORMA_K)

    meses_hasta_corte = (FECHA_CORTE - df["fecha_apertura"]).dt.days / DIAS_POR_MES
    abandono = (t_abandono <= meses_hasta_corte.to_numpy()).astype(int)

    t_baja = np.where(abandono == 1, t_abandono, 0.0)   # solo se usa si hubo abandono
    fecha_baja = df["fecha_apertura"] + pd.to_timedelta(t_baja * DIAS_POR_MES, unit="D")
    df["fecha_baja"] = fecha_baja.where(abandono == 1).dt.normalize()
    df["abandono"] = abandono
    df["meses_observados"] = np.where(abandono == 1, t_abandono,
                                      meses_hasta_corte.to_numpy()).round(3)
    df["fecha_apertura"] = df["fecha_apertura"].dt.date
    df["fecha_baja"] = df["fecha_baja"].dt.date
    return df


def main() -> None:
    DIR_DATOS.mkdir(exist_ok=True)
    df = generar()
    df.to_csv(DIR_DATOS / "clientes_bancarios.csv", index=False)

    params = {
        "semilla": SEMILLA,
        "n_clientes": N_CLIENTES,
        "fecha_corte": str(FECHA_CORTE.date()),
        "forma_k": FORMA_K,
        "lambda_0": LAMBDA_0,
        "betas": BETAS,
        "beta_inactivo_app": BETA_INACTIVO_APP,
    }
    with open(DIR_DATOS / "parametros_simulacion.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)

    print(f"Clientes generados: {len(df):,}")
    print(f"Abandonos hasta {FECHA_CORTE.date()}: {df['abandono'].sum():,} "
          f"({df['abandono'].mean():.1%})")
    print("Archivo: data/clientes_bancarios.csv")


if __name__ == "__main__":
    main()
