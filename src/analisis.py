"""
Analisis de abandono de clientes bancarios.

Etapas:
    1. Tabla de vida de clientes (estimador actuarial por mes).
    2. Modelo Weibull de riesgos proporcionales por maxima verosimilitud.
    3. Prediccion del abandono a 12 meses: Weibull, regresion logistica y
       gradient boosting, evaluados en clientes que no entraron al ajuste.
    4. Valor presente actuarial del margen y regla de decision para una
       campania de retencion.

Requiere haber corrido antes:  python src/generar_datos.py
Uso (desde la raiz del repositorio):  python src/analisis.py
Salidas: carpeta resultados/ (tablas .csv, figuras .png y resumen.json)
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import generar_datos as sim   # parametros verdaderos, solo para validar

RAIZ = Path(__file__).resolve().parents[1]
DIR_DATOS = RAIZ / "data"
DIR_RES = RAIZ / "resultados"
DIR_RES.mkdir(exist_ok=True)

DIAS_POR_MES = 30.4375
FECHA_SNAP = pd.Timestamp("2023-12-31")    # fecha en la que se predice
FECHA_CORTE = pd.Timestamp("2024-12-31")   # fin de la ventana de observacion
SEMILLA_PARTICION = 42

# Supuestos de la decision de retencion (ver documento teorico, seccion 7)
TASA_ANUAL = 0.10          # tasa de descuento
HORIZONTE_MESES = 36       # meses de margen que se valuan
COSTO_CONTACTO = 120.0     # MXN por cliente contactado (llamada mas incentivo)
EFECTIVIDAD = 0.30         # reduccion relativa del riesgo instantaneo
VENTANA_CAMPANIA = 12      # meses que dura el efecto de la campania

COVARIABLES = ["edad", "log_ingreso", "log_saldo", "nomina", "productos",
               "tarjeta_credito", "sesiones_app_mes", "reclamaciones_12m",
               "comisiones_12m", "region_Norte", "region_Occidente",
               "region_Sur"]
CONTINUAS = ["edad", "log_ingreso", "log_saldo", "productos",
             "sesiones_app_mes", "reclamaciones_12m", "comisiones_12m"]


# --------------------------------------------------------------------------
# Carga y preparacion
# --------------------------------------------------------------------------
def cargar() -> pd.DataFrame:
    df = pd.read_csv(DIR_DATOS / "clientes_bancarios.csv",
                     parse_dates=["fecha_apertura", "fecha_baja"])
    df["log_ingreso"] = np.log(df["ingreso_mensual"])
    df["log_saldo"] = np.log(df["saldo_promedio"])
    df["region_Norte"] = (df["region"] == "Norte").astype(int)
    df["region_Occidente"] = (df["region"] == "Occidente").astype(int)
    df["region_Sur"] = (df["region"] == "Sur-Sureste").astype(int)
    return df


def activos_al_corte(df: pd.DataFrame) -> pd.DataFrame:
    """Clientes vigentes en FECHA_SNAP, con antiguedad y etiqueta a 12 meses."""
    m = (df["fecha_apertura"] <= FECHA_SNAP) & (
        df["fecha_baja"].isna() | (df["fecha_baja"] > FECHA_SNAP))
    a = df[m].copy()
    a["t0"] = (FECHA_SNAP - a["fecha_apertura"]).dt.days / DIAS_POR_MES
    a["y12"] = ((a["fecha_baja"] > FECHA_SNAP) &
                (a["fecha_baja"] <= FECHA_CORTE)).astype(int)
    return a


# --------------------------------------------------------------------------
# 1. Tabla de vida (estimador actuarial)
# --------------------------------------------------------------------------
def tabla_de_vida(duracion: np.ndarray, evento: np.ndarray,
                  meses: int = 72) -> pd.DataFrame:
    """Tabla de vida mensual con ajuste de media unidad por censura."""
    filas, S = [], 1.0
    for x in range(meses):
        en_riesgo = int((duracion >= x).sum())
        en_int = (duracion >= x) & (duracion < x + 1)
        d = int((en_int & (evento == 1)).sum())
        w = int((en_int & (evento == 0)).sum())
        efectivo = en_riesgo - w / 2.0
        q = d / efectivo if efectivo > 0 else np.nan
        filas.append({"x": x, "l_x": en_riesgo, "w_x": w, "d_x": d,
                      "l_x_efectivo": efectivo, "q_x": q,
                      "p_x": 1 - q, "S_x": S})
        S *= (1 - q) if not np.isnan(q) else 1.0
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------
# 2. Weibull de riesgos proporcionales
# --------------------------------------------------------------------------
class WeibullPH:
    """h(t|x) = k * lam * t**(k-1), lam = exp(b0 + x'beta), t en meses."""

    def fit(self, X: np.ndarray, t: np.ndarray, delta: np.ndarray):
        t = np.maximum(t, 1e-3)
        self.n_cov = X.shape[1]
        logt = np.log(t)

        def parts(theta):
            a, b0, beta = theta[0], theta[1], theta[2:]
            k = np.exp(a)
            lam = np.exp(b0 + X @ beta)
            return k, lam, lam * t ** k

        def nll(theta):
            k, lam, H = parts(theta)
            a, b0, beta = theta[0], theta[1], theta[2:]
            ll = np.sum(delta * (a + b0 + X @ beta + (k - 1) * logt)) - H.sum()
            return -ll

        def grad(theta):
            k, lam, H = parts(theta)
            g_a = np.sum(delta * (1 + k * logt)) - k * np.sum(H * logt)
            g_b0 = delta.sum() - H.sum()
            g_beta = X.T @ (delta - H)
            return -np.concatenate([[g_a, g_b0], g_beta])

        theta0 = np.zeros(2 + self.n_cov)
        theta0[1] = np.log(delta.sum() / t.sum())
        res = minimize(nll, theta0, jac=grad, method="BFGS",
                       options={"gtol": 1e-6, "maxiter": 500})
        self.theta = res.x
        self.converged = bool(np.abs(res.jac).max() < 1e-4)   # gradiente casi nulo
        self.nll = float(res.fun)

        # Errores estandar: hessiana de la log-verosimilitud negativa
        h = 1e-5
        H_mat = np.zeros((len(self.theta), len(self.theta)))
        for j in range(len(self.theta)):
            e = np.zeros(len(self.theta)); e[j] = h
            H_mat[:, j] = (grad(self.theta + e) - grad(self.theta - e)) / (2 * h)
        H_mat = (H_mat + H_mat.T) / 2
        self.cov = np.linalg.inv(H_mat)
        self.se = np.sqrt(np.diag(self.cov))
        return self

    @property
    def k(self):
        return float(np.exp(self.theta[0]))

    def lam(self, X: np.ndarray) -> np.ndarray:
        return np.exp(self.theta[1] + X @ self.theta[2:])

    def supervivencia(self, X: np.ndarray, t: float | np.ndarray) -> np.ndarray:
        return np.exp(-self.lam(X) * np.asarray(t) ** self.k)

    def prob_abandono(self, X: np.ndarray, t0: np.ndarray, meses: float = 12):
        """P(abandonar en (t0, t0+meses] | vigente en t0)."""
        H = self.lam(X) * ((t0 + meses) ** self.k - t0 ** self.k)
        return 1 - np.exp(-H)


# --------------------------------------------------------------------------
# 4. Valor presente actuarial del margen
# --------------------------------------------------------------------------
def valor_presente(lam, k, t0, margen, tasa_anual=TASA_ANUAL,
                   horizonte=HORIZONTE_MESES, efect=0.0,
                   ventana=VENTANA_CAMPANIA):
    """
    VPE = sum_{s=1..N} margen * v**s * P(vigente en t0+s | vigente en t0)
    (anualidad temporal vencida contingente a la permanencia). Si efect > 0,
    el riesgo instantaneo se multiplica por (1 - efect) durante `ventana`.
    """
    v = (1 + tasa_anual) ** (-1 / 12)
    s = np.arange(1, horizonte + 1)[None, :]
    t0 = np.asarray(t0)[:, None]
    lam = np.asarray(lam)[:, None]
    H_s = lam * ((t0 + s) ** k - t0 ** k)
    H_w = lam * ((t0 + ventana) ** k - t0 ** k)
    H_camp = np.where(s <= ventana, (1 - efect) * H_s,
                      (1 - efect) * H_w + (H_s - H_w))
    surv = np.exp(-H_camp)
    return (np.asarray(margen) * (v ** s * surv).sum(axis=1))


def lam_verdadero(df: pd.DataFrame) -> np.ndarray:
    return sim.LAMBDA_0 * np.exp(sim.predictor_lineal(df))


# --------------------------------------------------------------------------
# Utilidades de evaluacion
# --------------------------------------------------------------------------
def metricas(y, p, nombre, rng, n_boot=1000):
    auc = roc_auc_score(y, p)
    boots = []
    idx = np.arange(len(y))
    for _ in range(n_boot):
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].min() == y[b].max():
            continue
        boots.append(roc_auc_score(y[b], p[b]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    corte = np.quantile(p, 0.9)
    lift = y[p >= corte].mean() / y.mean()
    return {"modelo": nombre, "AUC": auc, "AUC_IC95_inf": lo, "AUC_IC95_sup": hi,
            "PR_AUC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p), "Lift_decil_superior": lift}


def calibracion(y, p, n_grupos=10):
    d = pd.DataFrame({"y": y, "p": p})
    d["grupo"] = pd.qcut(d["p"].rank(method="first"), n_grupos, labels=False)
    return d.groupby("grupo").agg(p_media=("p", "mean"), y_media=("y", "mean"),
                                  n=("y", "size")).reset_index()


def main() -> None:
    df = cargar()
    rng = np.random.default_rng(SEMILLA_PARTICION)
    resumen = {}

    # ---- particion por cliente (70 % ajuste, 30 % prueba) ----
    ids = rng.permutation(df["id_cliente"].to_numpy())
    n_tr = int(0.7 * len(ids))
    ids_tr, ids_te = set(ids[:n_tr]), set(ids[n_tr:])
    tr = df[df["id_cliente"].isin(ids_tr)].copy()
    te = df[df["id_cliente"].isin(ids_te)].copy()

    # ---- 1. tabla de vida con todos los clientes ----
    tv = tabla_de_vida(df["meses_observados"].to_numpy(), df["abandono"].to_numpy())
    tv.round(5).to_csv(DIR_RES / "tabla_de_vida.csv", index=False)
    tv_nom = tabla_de_vida(df.loc[df.nomina == 1, "meses_observados"].to_numpy(),
                           df.loc[df.nomina == 1, "abandono"].to_numpy())
    tv_sin = tabla_de_vida(df.loc[df.nomina == 0, "meses_observados"].to_numpy(),
                           df.loc[df.nomina == 0, "abandono"].to_numpy())
    resumen["n_clientes"] = int(len(df))
    resumen["n_abandonos"] = int(df["abandono"].sum())
    resumen["n_censurados"] = int((1 - df["abandono"]).sum())
    resumen["supervivencia"] = {
        str(m): {"todos": float(tv.loc[tv.x == m, "S_x"].iloc[0]),
                 "nomina": float(tv_nom.loc[tv_nom.x == m, "S_x"].iloc[0]),
                 "sin_nomina": float(tv_sin.loc[tv_sin.x == m, "S_x"].iloc[0])}
        for m in (12, 24, 36, 48, 60)}
    resumen["q_x_anual_aprox"] = {
        str(a): float(1 - tv.loc[tv.x == 12 * (a + 1), "S_x"].iloc[0] /
                      tv.loc[tv.x == 12 * a, "S_x"].iloc[0]) for a in range(5)}

    # ---- 2. Weibull ajustado en clientes de ajuste ----
    mu = tr[CONTINUAS].mean()
    sd = tr[CONTINUAS].std()

    def matriz(d):
        Z = d[COVARIABLES].astype(float).copy()
        Z[CONTINUAS] = (Z[CONTINUAS] - mu) / sd
        return Z.to_numpy()

    X_tr = matriz(tr)
    wb = WeibullPH().fit(X_tr, tr["meses_observados"].to_numpy(),
                         tr["abandono"].to_numpy())
    resumen["weibull"] = {"convergio": wb.converged, "k": wb.k,
                          "k_IC95": [float(np.exp(wb.theta[0] - 1.96 * wb.se[0])),
                                     float(np.exp(wb.theta[0] + 1.96 * wb.se[0]))],
                          "n_ajuste": int(len(tr)),
                          "eventos_ajuste": int(tr["abandono"].sum())}
    verdadero = {"edad": sim.BETAS["edad"], "log_saldo": sim.BETAS["log_saldo"],
                 "log_ingreso": 0.0, "nomina": sim.BETAS["nomina"],
                 "productos": sim.BETAS["productos"],
                 "tarjeta_credito": sim.BETAS["tarjeta"],
                 "sesiones_app_mes": sim.BETAS["sesiones_app"],
                 "reclamaciones_12m": sim.BETAS["reclamaciones"],
                 "comisiones_12m": sim.BETAS["comisiones"],
                 "region_Norte": sim.BETAS["region_Norte"],
                 "region_Occidente": sim.BETAS["region_Occidente"],
                 "region_Sur": sim.BETAS["region_Sur"]}
    filas = []
    for j, nom in enumerate(COVARIABLES):
        b, se = wb.theta[2 + j], wb.se[2 + j]
        escala = sd[nom] if nom in CONTINUAS else 1.0
        z = b / se
        filas.append({"variable": nom, "coef_estandarizado": b, "ee": se,
                      "z": z, "p_valor": 2 * (1 - norm.cdf(abs(z))),
                      "razon_de_riesgo": np.exp(b),
                      "coef_unidad_natural": b / escala,
                      "ee_unidad_natural": se / escala,
                      "coef_verdadero": verdadero[nom],
                      "verdadero_en_IC95": bool(
                          abs(b / escala - verdadero[nom]) <= 1.96 * se / escala)})
    coef = pd.DataFrame(filas)
    coef.round(5).to_csv(DIR_RES / "coeficientes_weibull.csv", index=False)
    resumen["weibull"]["verdaderos_dentro_IC95"] = int(coef["verdadero_en_IC95"].sum())

    # ---- 3. prediccion a 12 meses ----
    act_tr, act_te = activos_al_corte(tr), activos_al_corte(te)
    y_te = act_te["y12"].to_numpy()
    resumen["prediccion"] = {
        "activos_al_corte_total": int(len(activos_al_corte(df))),
        "activos_ajuste": int(len(act_tr)), "activos_prueba": int(len(act_te)),
        "tasa_abandono_12m_prueba": float(y_te.mean()),
        "eventos_prueba": int(y_te.sum()),
        "tasa_abandono_12m_ajuste": float(act_tr["y12"].mean())}

    p_wb = wb.prob_abandono(matriz(act_te), act_te["t0"].to_numpy())
    cols_ml = COVARIABLES + ["t0"]
    logit = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, C=1.0))
    logit.fit(act_tr[cols_ml], act_tr["y12"])
    p_lg = logit.predict_proba(act_te[cols_ml])[:, 1]
    gbm = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                         max_iter=400, l2_regularization=1.0,
                                         min_samples_leaf=40, early_stopping=True,
                                         validation_fraction=0.2,
                                         n_iter_no_change=20, random_state=0)
    gbm.fit(act_tr[cols_ml], act_tr["y12"])
    p_gb = gbm.predict_proba(act_te[cols_ml])[:, 1]
    # referencia: riesgo con los parametros verdaderos del simulador
    t0_te = act_te["t0"].to_numpy()
    H_ver = lam_verdadero(act_te) * ((t0_te + 12) ** sim.FORMA_K
                                     - t0_te ** sim.FORMA_K)
    p_ver = 1 - np.exp(-H_ver)

    modelos = {"Weibull (riesgos proporcionales)": p_wb,
               "Regresión logística": p_lg,
               "Gradient boosting": p_gb,
               "Referencia: parámetros verdaderos": p_ver}
    met = pd.DataFrame([metricas(y_te, p, n, rng) for n, p in modelos.items()])
    met.round(4).to_csv(DIR_RES / "metricas_modelos.csv", index=False)
    resumen["metricas"] = met.round(4).to_dict(orient="records")
    resumen["prediccion"]["media_p12_weibull"] = float(p_wb.mean())
    resumen["prediccion"]["media_p12_logistica"] = float(p_lg.mean())
    resumen["prediccion"]["media_p12_gbm"] = float(p_gb.mean())

    cal = {n: calibracion(y_te, p) for n, p in list(modelos.items())[:3]}
    pd.concat({n: c for n, c in cal.items()}, names=["modelo"]).round(4).to_csv(
        DIR_RES / "calibracion_deciles.csv")

    # ---- 4. valor presente y campania ----
    X_te_act = matriz(act_te)
    lam_hat = wb.lam(X_te_act)
    lam_ver = lam_verdadero(act_te)
    t0 = act_te["t0"].to_numpy()
    m = act_te["margen_mensual"].to_numpy()

    def ganancias(lam, k, efect=EFECTIVIDAD, tasa=TASA_ANUAL, costo=COSTO_CONTACTO):
        base = valor_presente(lam, k, t0, m, tasa)
        camp = valor_presente(lam, k, t0, m, tasa, efect=efect)
        return base, camp - base - costo

    vpe0_hat, g_hat = ganancias(lam_hat, wb.k)
    _, g_real = ganancias(lam_ver, sim.FORMA_K)
    resumen["valor_presente"] = {
        "vpe_medio_estimado": float(vpe0_hat.mean()),
        "vpe_total_estimado": float(vpe0_hat.sum()),
        "vpe_medio_verdadero": float(valor_presente(lam_ver, sim.FORMA_K, t0, m).mean()),
        "margen_mensual_medio": float(m.mean()),
        "meses_horizonte": HORIZONTE_MESES}

    n = len(act_te)
    def top(score, frac):
        corte = np.quantile(score, 1 - frac)
        return score >= corte

    politicas = {
        "No contactar a nadie": np.zeros(n, bool),
        "Contactar a todos": np.ones(n, bool),
        "20 % de mayor riesgo (logistica)": top(p_lg, 0.2),
        "20 % de mayor riesgo (gradient boosting)": top(p_gb, 0.2),
        "20 % de mayor riesgo (Weibull)": top(p_wb, 0.2),
        "Ganancia esperada positiva (Weibull)": g_hat > 0,
        "Referencia: ganancia positiva con parametros verdaderos": g_real > 0,
    }
    filas = []
    for nombre, sel in politicas.items():
        filas.append({"politica": nombre, "contactados": int(sel.sum()),
                      "ganancia_neta_estimada": float(g_hat[sel].sum()),
                      "ganancia_neta_verdadera": float(g_real[sel].sum())})
    pol = pd.DataFrame(filas)
    pol.round(2).to_csv(DIR_RES / "politicas_campania.csv", index=False)
    resumen["politicas"] = pol.round(2).to_dict(orient="records")

    sens = []
    for efect in (0.20, 0.30, 0.40):
        for costo in (80.0, 120.0, 200.0):
            for tasa in (0.08, 0.10, 0.12):
                _, gh = ganancias(lam_hat, wb.k, efect, tasa, costo)
                _, gr = ganancias(lam_ver, sim.FORMA_K, efect, tasa, costo)
                sel = gh > 0
                sens.append({"efectividad": efect, "costo_contacto": costo,
                             "tasa_anual": tasa, "contactados": int(sel.sum()),
                             "ganancia_neta_estimada": float(gh[sel].sum()),
                             "ganancia_neta_verdadera": float(gr[sel].sum())})
    pd.DataFrame(sens).round(2).to_csv(DIR_RES / "sensibilidad.csv", index=False)
    resumen["sensibilidad"] = sens
    resumen["supuestos"] = {"tasa_anual": TASA_ANUAL, "horizonte_meses": HORIZONTE_MESES,
                            "costo_contacto": COSTO_CONTACTO, "efectividad": EFECTIVIDAD,
                            "ventana_meses": VENTANA_CAMPANIA}

    # ---- figuras ----
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25})
    # Fig 1: supervivencia
    fig, ax = plt.subplots(figsize=(7, 4.2))
    lim = 61
    ax.step(tv.x[:lim], tv.S_x[:lim], where="post", color="#1f3a5f", lw=2,
            label="Todos los clientes")
    ax.step(tv_nom.x[:lim], tv_nom.S_x[:lim], where="post", color="#2e7d32",
            lw=1.6, label="Con nómina")
    ax.step(tv_sin.x[:lim], tv_sin.S_x[:lim], where="post", color="#c62828",
            lw=1.6, label="Sin nómina")
    tt = np.arange(0, lim)
    S_pob = np.array([wb.supervivencia(matriz(df), t).mean() for t in tt])
    ax.plot(tt, S_pob, "--", color="#555555", lw=1.2, label="Weibull ajustado (promedio)")
    ax.set_xlabel("Meses desde la apertura")
    ax.set_ylabel("Probabilidad de seguir como cliente")
    ax.set_ylim(0.3, 1.01)
    ax.legend(frameon=False)
    ax.set_title("Función de supervivencia de los clientes")
    fig.tight_layout(); fig.savefig(DIR_RES / "fig1_supervivencia.png", dpi=160)
    plt.close(fig)
    resumen["weibull"]["max_dif_vs_tabla_de_vida_60m"] = float(
        np.max(np.abs(S_pob[:61] - tv.S_x.to_numpy()[:61])))

    # Fig 2: ROC
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for nombre, p in list(modelos.items())[:3]:
        fpr, tpr, _ = roc_curve(y_te, p)
        auc = roc_auc_score(y_te, p)
        ax.plot(fpr, tpr, lw=1.8, label=f"{nombre} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], ":", color="gray")
    ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Curvas ROC en clientes de prueba")
    fig.tight_layout(); fig.savefig(DIR_RES / "fig2_roc.png", dpi=160)
    plt.close(fig)

    # Fig 3: calibracion
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for (nombre, c), mk in zip(cal.items(), ["o", "s", "^"]):
        ax.plot(c.p_media, c.y_media, marker=mk, lw=1.2, label=nombre)
    mx = max(max(c.p_media.max(), c.y_media.max()) for c in cal.values()) * 1.05
    ax.plot([0, mx], [0, mx], ":", color="gray")
    ax.set_xlabel("Probabilidad predicha (media por decil)")
    ax.set_ylabel("Frecuencia observada de abandono")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Calibración por deciles de riesgo")
    fig.tight_layout(); fig.savefig(DIR_RES / "fig3_calibracion.png", dpi=160)
    plt.close(fig)

    # Fig 4: ganancia acumulada
    orden = np.argsort(-g_hat)
    acum = np.cumsum(g_real[orden])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(np.arange(1, n + 1), acum, color="#1f3a5f", lw=2)
    k_opt = int((g_hat > 0).sum())
    ax.axvline(k_opt, color="#c62828", ls="--", lw=1.2)
    ax.text(k_opt + 40, acum.min() * 0.12,
            f"Regla de decisión:\ncontactar a {k_opt:,}", color="#c62828", fontsize=9)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("Clientes contactados (ordenados por ganancia esperada estimada)")
    ax.set_ylabel("Ganancia neta acumulada (MXN)")
    ax.set_title("Ganancia neta acumulada de la campaña de retención")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    fig.tight_layout(); fig.savefig(DIR_RES / "fig4_ganancia_acumulada.png", dpi=160)
    plt.close(fig)

    with open(DIR_RES / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False, default=float)

    # ---- salida en consola ----
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("\nWeibull: k =", round(wb.k, 3), "| convergio:", wb.converged)
    print(coef[["variable", "coef_unidad_natural", "coef_verdadero", "p_valor",
                "razon_de_riesgo"]].round(4).to_string(index=False))
    print("\nMetricas en clientes de prueba:")
    print(met.round(4).to_string(index=False))
    print("\nPoliticas de campania:")
    print(pol.round(0).to_string(index=False))
    print("\nResultados guardados en", DIR_RES)


if __name__ == "__main__":
    main()
