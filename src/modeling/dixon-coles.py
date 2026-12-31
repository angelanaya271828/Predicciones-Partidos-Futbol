"""
Modelo Dixon-Coles para predecir resultados de fútbol.

Se ajusta un modelo por liga. La validación es walk-forward: cada semana se
reentrena sólo con partidos anteriores, así que no hay fuga de información.

Uso (con este archivo en la misma carpeta que config.py):
    python dixon_coles.py evaluar
    python dixon_coles.py predecir --liga "ESP-La Liga" --local "Barcelona" --visitante "Real Madrid"
"""

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from src import config

# Nombres posibles de cada columna en el consolidado
ALIAS_COLUMNAS = {
    "fecha": ("date", "Date", "fecha", "match_date"),
    "liga": ("league", "Div", "liga"),
    "local": ("home_team", "HomeTeam", "local"),
    "visitante": ("away_team", "AwayTeam", "visitante"),
    "gl": ("FTHG", "home_goals", "home_score"),
    "gv": ("FTAG", "away_goals", "away_score"),
}

GRID_XI = (0.0019, 0.003, 0.004, 0.005, 0.007)  # decaimiento temporal por día
VENTANA_DIAS = 365 * 5                    # historia máxima usada en cada ajuste
REGULARIZACION = 0.5                      # encoge equipos con pocos partidos
MAX_GOLES = 10


# ------------------------------------------------------------------
# Datos
# ------------------------------------------------------------------
def cargar_datos(ruta=None) -> pd.DataFrame:
    """Lee el consolidado, normaliza nombres y elimina partidos duplicados."""
    df = pd.read_parquet(ruta or config.DATASET_PATH)
    if any(n in df.index.names for alias in ALIAS_COLUMNAS.values() for n in alias):
        df = df.reset_index()

    renombrar = {}
    for destino, alias in ALIAS_COLUMNAS.items():
        origen = next((a for a in alias if a in df.columns), None)
        if origen is None:
            raise KeyError(f"No encuentro la columna '{destino}'. Columnas: {list(df.columns)}")
        renombrar[origen] = destino
    df = df[list(renombrar)].rename(columns=renombrar)

    df["fecha"] = pd.to_datetime(df["fecha"]).dt.tz_localize(None).dt.normalize()
    # Temporada = año de inicio (cambia en agosto)
    df["temporada"] = df.fecha.dt.year - (df.fecha.dt.month < 8)
    df = df.dropna(subset=["fecha", "local", "visitante", "gl", "gv"])
    df[["gl", "gv"]] = df[["gl", "gv"]].astype(int)

    antes = len(df)
    df = df.drop_duplicates(subset=["liga", "fecha", "local", "visitante"])
    if len(df) < antes:
        print(f"Aviso: se eliminaron {antes - len(df)} partidos duplicados")
    return df.sort_values("fecha").reset_index(drop=True)


# ------------------------------------------------------------------
# Modelo
# ------------------------------------------------------------------
class DixonColes:
    """
    goles_local     ~ Poisson(lam),  log lam = base + localia + ataque[L] - defensa[V]
    goles_visitante ~ Poisson(mu),   log mu  = base + ataque[V] - defensa[L]
    rho corrige la probabilidad de 0-0, 1-0, 0-1 y 1-1.
    """

    def __init__(self, xi: float = 0.0019, reg: float = REGULARIZACION):
        self.xi = xi
        self.reg = reg
        self._x0 = {}

    def fit(self, df: pd.DataFrame, fecha_corte) -> "DixonColes":
        fecha_corte = pd.Timestamp(fecha_corte)
        d = df[(df.fecha < fecha_corte)
               & (df.fecha >= fecha_corte - pd.Timedelta(days=VENTANA_DIAS))]
        if d.empty:
            raise ValueError("No hay partidos anteriores a la fecha de corte")

        equipos = sorted(set(d.local) | set(d.visitante))
        idx = {e: i for i, e in enumerate(equipos)}
        n = len(equipos)
        h = d.local.map(idx).to_numpy()
        a = d.visitante.map(idx).to_numpy()
        x, y = d.gl.to_numpy(), d.gv.to_numpy()
        w = np.exp(-self.xi * (fecha_corte - d.fecha).dt.days.to_numpy())

        m00, m01 = (x == 0) & (y == 0), (x == 0) & (y == 1)
        m10, m11 = (x == 1) & (y == 0), (x == 1) & (y == 1)

        def objetivo(p):
            att, dfn = p[:n], p[n:2 * n]
            base, loc, rho = p[2 * n:]
            lam = np.exp(base + loc + att[h] - dfn[a])
            mu = np.exp(base + att[a] - dfn[h])

            tau = np.ones_like(lam)
            tau[m00] = 1 - lam[m00] * mu[m00] * rho
            tau[m01] = 1 + lam[m01] * rho
            tau[m10] = 1 + mu[m10] * rho
            tau[m11] = 1 - rho
            tau = np.clip(tau, 1e-10, None)

            ll = w @ (np.log(tau) + x * np.log(lam) - lam + y * np.log(mu) - mu)
            penal = 0.5 * self.reg * (att @ att + dfn @ dfn)

            # Gradiente: derivadas respecto a log(lam), log(mu) y rho
            g_lam, g_mu, g_rho = x - lam, y - mu, np.zeros_like(lam)
            lm = lam * mu
            g_lam[m00] -= lm[m00] * rho / tau[m00]
            g_mu[m00] -= lm[m00] * rho / tau[m00]
            g_rho[m00] = -lm[m00] / tau[m00]
            g_lam[m01] += lam[m01] * rho / tau[m01]
            g_rho[m01] = lam[m01] / tau[m01]
            g_mu[m10] += mu[m10] * rho / tau[m10]
            g_rho[m10] = mu[m10] / tau[m10]
            g_rho[m11] = -1 / tau[m11]
            g_lam, g_mu = w * g_lam, w * g_mu

            g_att = np.bincount(h, g_lam, n) + np.bincount(a, g_mu, n) - self.reg * att
            g_dfn = -np.bincount(a, g_lam, n) - np.bincount(h, g_mu, n) - self.reg * dfn
            g_glob = [g_lam.sum() + g_mu.sum(), g_lam.sum(), w @ g_rho]
            return -(ll - penal), -np.concatenate([g_att, g_dfn, g_glob])

        # Arranque en caliente con la solución del ajuste anterior
        x0 = np.zeros(2 * n + 3)
        for e, i in idx.items():
            x0[i], x0[n + i] = self._x0.get(e, (0.0, 0.0))
        x0[2 * n:] = self._x0.get("_glob", (0.1, 0.25, -0.05))

        limites = [(-3, 3)] * (2 * n + 2) + [(-0.2, 0.2)]
        res = minimize(objetivo, x0, jac=True, method="L-BFGS-B", bounds=limites)

        p = res.x
        self.ataque = dict(zip(equipos, p[:n]))
        self.defensa = dict(zip(equipos, p[n:2 * n]))
        self.base, self.localia, self.rho = p[2 * n:]
        self._x0 = {e: (p[i], p[n + i]) for e, i in idx.items()}
        self._x0["_glob"] = tuple(p[2 * n:])
        # Un equipo sin historia (recién ascendido) se trata como de los débiles
        self.ataque_nuevo = np.quantile(p[:n], 0.2)
        self.defensa_nueva = np.quantile(p[n:2 * n], 0.2)
        return self

    def matriz_marcadores(self, local: str, visitante: str):
        """Matriz P[goles_local, goles_visitante] y goles esperados."""
        att_l = self.ataque.get(local, self.ataque_nuevo)
        att_v = self.ataque.get(visitante, self.ataque_nuevo)
        def_l = self.defensa.get(local, self.defensa_nueva)
        def_v = self.defensa.get(visitante, self.defensa_nueva)

        lam = np.exp(self.base + self.localia + att_l - def_v)
        mu = np.exp(self.base + att_v - def_l)

        goles = np.arange(MAX_GOLES + 1)
        m = np.outer(poisson.pmf(goles, lam), poisson.pmf(goles, mu))
        m[0, 0] *= 1 - lam * mu * self.rho
        m[0, 1] *= 1 + lam * self.rho
        m[1, 0] *= 1 + mu * self.rho
        m[1, 1] *= 1 - self.rho
        return m / m.sum(), lam, mu

    def predecir(self, local: str, visitante: str) -> dict:
        m, lam, mu = self.matriz_marcadores(local, visitante)
        i, j = np.unravel_index(m.argmax(), m.shape)
        return {
            "p_local": np.tril(m, -1).sum(),
            "p_empate": np.trace(m),
            "p_visitante": np.triu(m, 1).sum(),
            "goles_esp_local": lam,
            "goles_esp_visitante": mu,
            "marcador_probable": f"{i}-{j}",
        }


# ------------------------------------------------------------------
# Evaluación
# ------------------------------------------------------------------
def walk_forward(df: pd.DataFrame, temporadas, xi: float) -> pd.DataFrame:
    """Predice cada semana usando sólo partidos anteriores a ese lunes."""
    filas = []
    for liga, d in df.groupby("liga"):
        modelo = DixonColes(xi=xi)
        objetivo = d[d.temporada.isin(temporadas)]
        lunes = objetivo.fecha - pd.to_timedelta(objetivo.fecha.dt.dayofweek, unit="D")
        for corte, semana in objetivo.groupby(lunes):
            modelo.fit(d, corte)
            for r in semana.itertuples():
                filas.append({
                    "liga": liga, "temporada": r.temporada, "fecha": r.fecha,
                    "local": r.local, "visitante": r.visitante,
                    "y": 0 if r.gl > r.gv else (1 if r.gl == r.gv else 2),
                    **modelo.predecir(r.local, r.visitante),
                })
    return pd.DataFrame(filas)


def metricas(pred: pd.DataFrame) -> dict:
    p = pred[["p_local", "p_empate", "p_visitante"]].to_numpy()
    y = pred.y.to_numpy()
    real = np.eye(3)[y]
    return {
        "partidos": len(y),
        "log_loss": -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean(),
        "brier": ((p - real) ** 2).sum(axis=1).mean(),
        "rps": (((p.cumsum(1) - real.cumsum(1))[:, :2] ** 2).sum(1) / 2).mean(),
        "accuracy": (p.argmax(1) == y).mean(),
    }


def evaluar(df: pd.DataFrame) -> pd.DataFrame:
    """Elige xi en las temporadas previas al test y evalúa en TEMPORADA_TEST."""
    validacion = [config.TEMPORADA_TEST - 2, config.TEMPORADA_TEST - 1]
    print(f"Selección de xi en las temporadas {validacion}")
    resultados = {}
    for xi in GRID_XI:
        resultados[xi] = metricas(walk_forward(df, validacion, xi))["log_loss"]
        print(f"  xi={xi:<7} log_loss={resultados[xi]:.4f}")
    mejor_xi = min(resultados, key=resultados.get)

    pred = walk_forward(df, [config.TEMPORADA_TEST], mejor_xi)
    print(f"\nTest {config.TEMPORADA_TEST} con xi={mejor_xi}")
    for k, v in metricas(pred).items():
        print(f"  {k:<10} {v:.4f}" if k != "partidos" else f"  {k:<10} {v}")

    # Referencia mínima: frecuencias históricas H/D/A antes del test
    previos = df[df.temporada < config.TEMPORADA_TEST]
    dif = np.sign(previos.gl - previos.gv)
    base = pred.assign(p_local=(dif == 1).mean(), p_empate=(dif == 0).mean(),
                       p_visitante=(dif == -1).mean())
    print(f"  log_loss de referencia (sólo frecuencias): {metricas(base)['log_loss']:.4f}")

    nombres = list(config.CLASES)
    y_pred = pred[["p_local", "p_empate", "p_visitante"]].to_numpy().argmax(1)
    matriz = np.zeros((3, 3), dtype=int)
    np.add.at(matriz, (pred.y.to_numpy(), y_pred), 1)
    print("\nMatriz de confusión (filas = real):")
    print(pd.DataFrame(matriz, index=nombres, columns=nombres))

    config.MODELING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    salida = config.MODELING_OUTPUT_DIR / "predicciones_test_dixon_coles.parquet"
    pred.to_parquet(salida, index=False)
    print(f"\nPredicciones guardadas en {salida}")
    return pred


def main():
    parser = argparse.ArgumentParser(description="Modelo Dixon-Coles")
    sub = parser.add_subparsers(dest="comando", required=True)
    sub.add_parser("evaluar")
    p = sub.add_parser("predecir")
    p.add_argument("--liga", required=True, choices=config.LEAGUES)
    p.add_argument("--local", required=True)
    p.add_argument("--visitante", required=True)
    p.add_argument("--xi", type=float, default=0.0019)
    args = parser.parse_args()

    df = cargar_datos()
    if args.comando == "evaluar":
        evaluar(df)
        return

    d = df[df.liga == args.liga]
    equipos = set(d.local)
    for e in (args.local, args.visitante):
        if e not in equipos:
            parser.error(f"'{e}' no está en {args.liga}. Disponibles: {sorted(equipos)}")
    modelo = DixonColes(xi=args.xi).fit(d, pd.Timestamp.today())
    for k, v in modelo.predecir(args.local, args.visitante).items():
        print(f"{k:<20} {v if isinstance(v, str) else round(float(v), 3)}")


if __name__ == "__main__":
    main()