"""Ruta aislada del modelo original LOGIT_EM_AJUSTE25 (etapas 4, 6, 7 y 8)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def construir_perfil(df):
    avance = pd.cut(
        df["AVANCE_CUO_TOT"],
        bins=[-np.inf, 25, 45, 65, np.inf],
        labels=False,
        right=False
    )
    sow = pd.cut(
        df["SOW_ENT"],
        bins=[-np.inf, 25, 50, 75, 100, np.inf],
        labels=False,
        right=False
    )
    numero_perfil = avance * 5 + sow + 1
    return numero_perfil.map(
        lambda x: f"P{int(x):02d}"
        if pd.notna(x) else None
    )

def division_segura(numerador, denominador):
    denominador = denominador.where(
        denominador > 0, np.nan
    )
    resultado = numerador / denominador
    return resultado.replace(
        [np.inf, -np.inf],
        np.nan
    )

def crear_variables(df):
    df = df.copy()
    # 1. Endeudamiento relativo
    df["FE_DEUDA_INGRESO"] = division_segura(
        df["SALCAP_TOT_RCC"],
        df["INGRESO"]
    )
    # 2. Saldo vigente relativo al ingreso
    df["FE_SALDO_INGRESO"] = division_segura(
        df["SALDO_VIGENTE"],
        df["INGRESO"]
    )
    # 3. Deuda externa aproximada
    df["FE_DEUDA_EXTERNA"] = (
        df["SALCAP_TOT_RCC"]
        * (1 - df["SOW_ENT"] / 100)
    )
    # 4. Deuda externa relativa al ingreso
    df["FE_DEUDA_EXTERNA_INGRESO"] = division_segura(
        df["FE_DEUDA_EXTERNA"],
        df["INGRESO"]
    )
    # 5. Uso de tarjetas respecto al ingreso
    df["FE_TARJETA_INGRESO"] = division_segura(
        df["MTOUSO_TARJETA_RCC"],
        df["INGRESO"]
    )
    # 6. Incremento histórico de deuda
    df["FE_INCREMENTO_INGRESO"] = division_segura(
        df["PROM_INC_RCC_ULT60M"],
        df["INGRESO"]
    )
    # 7. Frecuencia crediticia
    df["FE_FRECUENCIA_CREDITICIA"] = division_segura(
        df["NRO_DESEMBOLSOS_ENT_ULT60M"],
        df["NRO_MESES_ACTIVO_ENT_ULT60M"]
    )
    # 8. Concentración de entidades de consumo
    df["FE_PROP_ENT_CONSUMO"] = division_segura(
        df["NROENT_DIR_CONSUMO_RCC_3M"],
        df["NROENT_TOT_RCC"]
    )
    # 9. Intensidad de uso de tarjetas
    df["FE_PROP_ENT_TARJETA"] = division_segura(
        df["NROENT_USO_TARJ_RCC"],
        df["NROENT_TOT_RCC"]
    )
    # 10. Diferencial de tasas
    df["FE_DIFERENCIAL_TASAS"] = (
        df["TASA_MAX_ENT"]
        - df["TASA_MIN_ENT"]
    )
    # 11. Diferencia entre avance de cuotas
    # y avance de amortización
    df["FE_BRECHA_AMORTIZACION"] = (
        df["AVANCE_CUO_TOT"]
        - df["AVANCE_MONTO_MAX"]
    )
    # 12. Volatilidad relativa del saldo
    df["FE_VOLATILIDAD_RELATIVA"] = division_segura(
        df["SALDO_STDDEV_ENT_ULT6M"],
        df["SALDO_STDDEV_ENT_ULT24M"]
    )
    # 13. Volatilidad de corto y largo plazo
    df["FE_VOLATILIDAD_CORTO_LARGO"] = division_segura(
        df["SALDO_STDDEV_ENT_ULT6M"],
        df["SALDO_STDDEV_ENT_ULT60M"]
    )
    # 14. Saldo respecto al desembolso habitual
    df["FE_SALDO_TICKET"] = division_segura(
        df["SALDO_VIGENTE"],
        df["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"]
    )
    # 15. Interacción entre avance y concentración
    df["FE_AVANCE_SOW"] = (
        df["AVANCE_CUO_TOT"] / 100
        * df["SOW_ENT"] / 100
    )
    # 16. Interacción entre recurrencia y avance
    df["FE_AVANCE_RECURRENCIA"] = (
        df["AVANCE_CUO_TOT"] / 100
        * df["NRO_DESEMBOLSOS_ENT_ULT60M"]
    )
    # 17. Antigüedad crediticia relativa
    df["FE_ANTIGUEDAD_RELATIVA"] = division_segura(
        df["ANTIGUEDAD_PRIMER_DESEM_ENT"],
        df["ANTIGÜEDAD_SF"]
    )
    # 18. Proporción de meses activos
    df["FE_MESES_ACTIVOS"] = (
        df["NRO_MESES_ACTIVO_ENT_ULT60M"] / 60
    )
    # Transformaciones logarítmicas
    # para reducir asimetría en algunas variables
    variables_log = [
        "FE_DEUDA_INGRESO",
        "FE_SALDO_INGRESO",
        "FE_DEUDA_EXTERNA",
        "FE_DEUDA_EXTERNA_INGRESO",
        "FE_TARJETA_INGRESO",
        "FE_INCREMENTO_INGRESO",
        "SALCAP_TOT_RCC",
        "INGRESO",
        "SALDO_VIGENTE",
        "PROM_INC_RCC_ULT60M",
        "MTOUSO_TARJETA_RCC"
    ]
    for variable in variables_log:
        valores = df[variable].where(
            df[variable] >= 0,
            np.nan
        )
        df["LOG_" + variable] = np.log1p(
            valores
        )
    return df

def preparar_fe(df):
    X = df[features_fe].copy()
    for variable in numericas_fe:
        X[variable] = X[variable].replace(
            [np.inf, -np.inf],
            np.nan
        )
    for variable in categoricas_fe:
        X[variable] = (
            X[variable]
            .astype("string")
            .fillna("SIN_DATO")
            .astype(str)
        )
    return X

def crear_logit_fe():
    preprocesador = ColumnTransformer([
        (
            "numericas",
            Pipeline([
                (
                    "imputacion",
                    SimpleImputer(
                        strategy="median",
                        add_indicator=True
                    )
                ),
                (
                    "escalado",
                    StandardScaler()
                )
            ]),
            numericas_fe
        ),
        (
            "categoricas",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categoricas_fe
        )
    ])
    return Pipeline([
        ("preprocesador", preprocesador),
        (
            "modelo",
            LogisticRegression(
                C=0.5,
                max_iter=1500,
                random_state=42
            )
        )
    ])

def detectar_meses_normales(historial):
    # Cada perfil tiene el mismo peso,
    # siguiendo la metrica de Kaggle.
    tasa_mensual = historial.mean(axis=0)
    centro = tasa_mensual.median()
    desviacion = (tasa_mensual - centro).abs()
    # Regla conservadora:
    # con menos de 3 meses no clasificamos
    # periodos como extraordinarios.
    if historial.shape[1] < 3:
        return historial.columns
    # Umbral fijo de 5 puntos porcentuales.
    # Es una hipotesis experimental.
    meses_normales = desviacion[
        desviacion <= 0.05
    ].index
    # Evitar estimaciones con muy pocos meses
    if len(meses_normales) < 2:
        return historial.columns
    return meses_normales

def incorporar_efectos7(X, fechas):
    X = X.copy()
    fechas = pd.Series(
        fechas,
        index=X.index
    )
    periodo = pd.to_datetime(
        fechas
    ).dt.strftime("%Y-%m")
    grupo_sow = pd.Series(
        np.where(
            X["SOW_ENT"] >= 100,
            "SOW100",
            "SOW_MENOR100"
        ),
        index=X.index
    )
    X["REGIMEN_MES"] = periodo.astype(str)
    X["REGIMEN_SOW"] = (
        periodo.astype(str)
        + "_"
        + grupo_sow
    ).astype(str)
    return X

def crear_logit7():
    preprocesador = ColumnTransformer([
        (
            "numericas",
            Pipeline([
                (
                    "imputacion",
                    SimpleImputer(
                        strategy="median",
                        add_indicator=True
                    )
                ),
                (
                    "escalado",
                    StandardScaler()
                )
            ]),
            numericas7
        ),
        (
            "categoricas",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categoricas7
        )
    ])
    modelo = Pipeline([
        (
            "preprocesador",
            preprocesador
        ),
        (
            "modelo",
            LogisticRegression(
                C=0.5,
                max_iter=1500,
                random_state=42
            )
        )
    ])
    return modelo

def agrupar7(probabilidades, perfiles):
    auxiliar = pd.DataFrame({
        "ID_PERFIL": perfiles.to_numpy(),
        "PROBABILIDAD": probabilidades
    })
    resultado = auxiliar.groupby(
        "ID_PERFIL"
    )["PROBABILIDAD"].mean()
    resultado = resultado.reindex(perfiles7)
    assert resultado.notna().all()
    return resultado

def predecir_escenarios7(
    modelo,
    X_actual,
    perfiles_actuales,
    meses_historicos
):
    escenarios = {}
    for mes in meses_historicos:
        # Mantenemos las caracteristicas financieras
        # actuales y cambiamos solamente el regimen.
        fechas_escenario = pd.Series(
            pd.Timestamp(mes),
            index=X_actual.index
        )
        X_escenario = incorporar_efectos7(
            X_actual,
            fechas_escenario
        )
        X_escenario = X_escenario.reindex(
            columns=X_temporal7.columns
        )
        probabilidades = modelo.predict_proba(
            X_escenario
        )[:, 1]
        pred_perfiles = agrupar7(
            probabilidades,
            perfiles_actuales
        )
        nombre_mes = pd.Timestamp(
            mes
        ).strftime("%Y-%m")
        escenarios[nombre_mes] = pred_perfiles
    return pd.DataFrame(escenarios)

def logit8(p):
    p = np.clip(
        np.asarray(p, dtype=float),
        1e-6,
        1 - 1e-6
    )
    return np.log(p / (1 - p))

def sigmoid8(z):
    z = np.clip(z, -35, 35)
    return 1 / (1 + np.exp(-z))

def corregir_prior8(probabilidades, prior_origen, prior_nuevo):
    prior_origen = np.clip(
        prior_origen, 1e-4, 1 - 1e-4
    )
    prior_nuevo = np.clip(
        prior_nuevo, 1e-4, 1 - 1e-4
    )
    ajuste = (
        logit8(prior_nuevo)
        - logit8(prior_origen)
    )
    return sigmoid8(
        logit8(probabilidades) + ajuste
    )

def estimar_prior_em8(
    probabilidades,
    prior_origen,
    max_iter=1000,
    tolerancia=1e-7
):
    prior_actual = float(prior_origen)
    convergencia = False
    for iteracion in range(max_iter):
        prob_ajustada = corregir_prior8(
            probabilidades,
            prior_origen,
            prior_actual
        )
        prior_nuevo = np.clip(
            prob_ajustada.mean(),
            1e-4,
            1 - 1e-4
        )
        diferencia = abs(
            prior_nuevo - prior_actual
        )
        prior_actual = prior_nuevo
        if diferencia < tolerancia:
            convergencia = True
            break
    return prior_actual, iteracion + 1, convergencia

def estimar_prior_bbse8(
    prob_referencia,
    y_referencia,
    prob_actual,
    prior_origen
):
    y_referencia = np.asarray(
        y_referencia
    )
    media_positivos = prob_referencia[
        y_referencia == 1
    ].mean()
    media_negativos = prob_referencia[
        y_referencia == 0
    ].mean()
    separacion = (
        media_positivos - media_negativos
    )
    # Evitar una division inestable.
    # Umbral experimental fijado previamente.
    if separacion <= 0.01:
        return prior_origen, separacion, False
    prior_estimado = (
        prob_actual.mean()
        - media_negativos
    ) / separacion
    prior_valido = (
        0 <= prior_estimado <= 1
    )
    prior_estimado = np.clip(
        prior_estimado,
        1e-4,
        1 - 1e-4
    )
    return prior_estimado, separacion, prior_valido

def obtener_grupo8(X):
    return np.where(
        X["SOW_ENT"].to_numpy() >= 100,
        "SOW100",
        "SOW_MENOR100"
    )

def agrupar8(probabilidades, perfiles):
    auxiliar = pd.DataFrame({
        "ID_PERFIL": perfiles.to_numpy(),
        "PROBABILIDAD": probabilidades
    })
    resultado = auxiliar.groupby(
        "ID_PERFIL"
    )["PROBABILIDAD"].mean()
    resultado = resultado.reindex(
        perfiles8
    )
    assert resultado.notna().all()
    return resultado

def ejecutar_label_shift8(
    indices_hist,
    X_actual,
    perfiles_actuales,
    historial,
    modelos_previos,
    y_actual=None
):
    datos_hist = train_fe.loc[
        indices_hist
    ]
    # Separar entrenamiento de calibracion.
    # Ambos conjuntos pertenecen exclusivamente
    # a meses anteriores a la validacion.
    estratos = (
        datos_hist["FECHA"].astype(str)
        + "_"
        + datos_hist["TARGET"].astype(str)
    )
    idx_fit, idx_ref = train_test_split(
        datos_hist.index.to_numpy(),
        test_size=0.25,
        random_state=42,
        stratify=estratos.to_numpy()
    )
    # Reutilizar la regresion logistica
    # con Feature Engineering de la etapa 4.
    modelo = crear_logit_fe()
    modelo.fit(
        X8.loc[idx_fit],
        y8.loc[idx_fit]
    )
    # Seleccionar meses de referencia robustos.
    # La funcion utiliza solamente el historial.
    meses_ref = detectar_meses_normales(
        historial
    )
    idx_ref = pd.Index(idx_ref)
    idx_ref = idx_ref[
        train_fe.loc[idx_ref, "FECHA"]
        .isin(meses_ref).to_numpy()
    ]
    X_ref = X8.loc[idx_ref]
    y_ref = y8.loc[idx_ref].to_numpy()
    grupos_ref = obtener_grupo8(X_ref)
    grupos_actual = obtener_grupo8(X_actual)
    # Mismo clasificador para referencia y prueba
    prob_ref_original = modelo.predict_proba(
        X_ref
    )[:, 1]
    prob_actual_original = modelo.predict_proba(
        X_actual
    )[:, 1]
    prob_calibrada = np.zeros(
        len(X_actual)
    )
    prob_em = np.zeros(
        len(X_actual)
    )
    prob_bbse = np.zeros(
        len(X_actual)
    )
    diagnosticos = []
    for grupo in [
        "SOW100",
        "SOW_MENOR100"
    ]:
        mask_ref = grupos_ref == grupo
        mask_actual = grupos_actual == grupo
        y_grupo = y_ref[mask_ref]
        assert len(np.unique(y_grupo)) == 2
        # Calibracion logistica de probabilidades
        # usando registros historicos reservados.
        calibrador = LogisticRegression(
            C=1000,
            max_iter=1000,
            random_state=42
        )
        calibrador.fit(
            logit8(
                prob_ref_original[mask_ref]
            ).reshape(-1, 1),
            y_grupo
        )
        p_ref = calibrador.predict_proba(
            logit8(
                prob_ref_original[mask_ref]
            ).reshape(-1, 1)
        )[:, 1]
        p_actual = calibrador.predict_proba(
            logit8(
                prob_actual_original[mask_actual]
            ).reshape(-1, 1)
        )[:, 1]
        prior_origen = y_grupo.mean()
        # Estimacion EM
        prior_em, iteraciones, convergencia = (
            estimar_prior_em8(
                p_actual,
                prior_origen
            )
        )
        # Estimacion Soft BBSE
        prior_bbse, separacion, bbse_valido = (
            estimar_prior_bbse8(
                p_ref,
                y_grupo,
                p_actual,
                prior_origen
            )
        )
        # Ajustar probabilidades individuales
        prob_calibrada[mask_actual] = p_actual
        prob_em[mask_actual] = (
            corregir_prior8(
                p_actual,
                prior_origen,
                prior_em
            )
        )
        prob_bbse[mask_actual] = (
            corregir_prior8(
                p_actual,
                prior_origen,
                prior_bbse
            )
        )
        diagnostico = {
            "GRUPO": grupo,
            "N_REFERENCIA": mask_ref.sum(),
            "N_ACTUAL": mask_actual.sum(),
            "PRIOR_HISTORICO": prior_origen,
            "PRIOR_SIN_AJUSTE": p_actual.mean(),
            "PRIOR_EM": prior_em,
            "PRIOR_BBSE": prior_bbse,
            "SEPARACION_CLASES": separacion,
            "EM_ITERACIONES": iteraciones,
            "EM_CONVERGENCIA": convergencia,
            "BBSE_VALIDO": bbse_valido
        }
        # El TARGET de validacion se utiliza
        # solamente para diagnosticar resultados.
        # Nunca se utiliza para predecir.
        if y_actual is not None:
            y_val_grupo = np.asarray(
                y_actual
            )[mask_actual]
            diagnostico["TASA_REAL"] = (
                y_val_grupo.mean()
            )
            # Comparar puntuaciones condicionadas
            # a TARGET=1 y TARGET=0.
            for clase in [0, 1]:
                media_ref = p_ref[
                    y_grupo == clase
                ].mean()
                media_val = p_actual[
                    y_val_grupo == clase
                ].mean()
                diagnostico[
                    f"DRIFT_SCORE_CLASE_{clase}"
                ] = media_val - media_ref
        diagnosticos.append(
            diagnostico
        )
    pred_calibrada = agrupar8(
        prob_calibrada,
        perfiles_actuales
    )
    pred_em = agrupar8(
        prob_em,
        perfiles_actuales
    )
    pred_bbse = agrupar8(
        prob_bbse,
        perfiles_actuales
    )
    # Cambio atribuido a Label Shift
    delta_em = (
        pred_em - pred_calibrada
    )
    delta_bbse = (
        pred_bbse - pred_calibrada
    )
    # Recuperar mejor modelo publico
    logit_temporal = modelos_previos[
        "LOGIT_TEMPORAL"
    ]
    predicciones = pd.DataFrame({
        "MEDIANA":
            modelos_previos["MEDIANA"],
        "CATBOOST_ROBUSTO_AJUSTE50":
            modelos_previos[
                "CATBOOST_ROBUSTO_AJUSTE50"
            ],
        "LOGIT_TEMPORAL":
            logit_temporal,
        "LOGIT_CALIBRADO":
            pred_calibrada,
        "LABEL_SHIFT_EM":
            pred_em,
        "LABEL_SHIFT_BBSE":
            pred_bbse,
        "LOGIT_EM_AJUSTE25":
            logit_temporal + 0.25 * delta_em,
        "LOGIT_EM_AJUSTE50":
            logit_temporal + 0.50 * delta_em,
        "LOGIT_BBSE_AJUSTE50":
            logit_temporal + 0.50 * delta_bbse
    }).reindex(perfiles8).clip(0, 1)
    assert predicciones.notna().all().all()
    return predicciones, pd.DataFrame(diagnosticos)
