
# -*- coding: utf-8 -*-

# %% 1. IMPORTACIÓN DE LIBRERÍAS

import kagglehub
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración de visualización
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.width", 200)

# %% 2. DESCARGA DE DATOS DESDE KAGGLE

path = kagglehub.competition_download(
    "data-league-2026-reto-2-perfiles-con-mayor-demanda"
)

ruta = Path(path)

print("\nRUTA DE LOS ARCHIVOS")
print(ruta)

print("\nARCHIVOS DISPONIBLES")

for archivo in ruta.iterdir():
    print(archivo.name)

# %% 3. CARGA DE BASES DE DATOS

train = pd.read_csv(ruta / "entrenamiento.csv")

test = pd.read_csv(ruta / "prueba.csv")

mapa = pd.read_csv(ruta / "mapa_perfiles_reto2.csv")

submission = pd.read_csv(ruta / "plantilla_envio_reto2.csv")

diccionario = pd.read_excel(ruta / "diccionario.xlsx")

# %% 4. DIMENSIONES DE LAS BASES

print("\nDIMENSIONES DE LAS BASES")

print("Entrenamiento:", train.shape)
print("Prueba:", test.shape)
print("Mapa:", mapa.shape)
print("Plantilla:", submission.shape)
print("Diccionario:", diccionario.shape)

# %% 5. VISUALIZACIÓN DE LOS PRIMEROS REGISTROS

print("\nPRIMEROS REGISTROS DE ENTRENAMIENTO")
print(train.head())

print("\nPRIMEROS REGISTROS DE PRUEBA")
print(test.head())

print("\nMAPA DE PERFILES")
print(mapa.head())

print("\nPLANTILLA DE ENVÍO")
print(submission)

print("\nDICCIONARIO DE VARIABLES")
print(diccionario)

# %% 6. NOMBRES DE LAS VARIABLES

print("\nVARIABLES DE ENTRENAMIENTO")

for i, columna in enumerate(train.columns, start=1):
    print(i, columna)

# %% 7. INFORMACIÓN Y TIPOS DE DATOS

print("\nINFORMACIÓN DE ENTRENAMIENTO")
train.info()

print("\nINFORMACIÓN DE PRUEBA")
test.info()

# %% 8. CLASIFICACIÓN DE VARIABLES

variables_numericas = train.select_dtypes(
    include=["number"]
).columns.tolist()

variables_categoricas = train.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

print("\nVARIABLES NUMÉRICAS")
print(variables_numericas)

print("\nVARIABLES CATEGÓRICAS")
print(variables_categoricas)

print("\nCantidad de variables numéricas:",
      len(variables_numericas))

print("Cantidad de variables categóricas:",
      len(variables_categoricas))

# %% 9. VERIFICACIÓN DE DUPLICADOS

print("\nREGISTROS DUPLICADOS")

print("Duplicados train:", train.duplicated().sum())
print("Duplicados test:", test.duplicated().sum())

print("ID duplicados train:",
      train["ID_REGISTRO"].duplicated().sum())

print("ID duplicados test:",
      test["ID_REGISTRO"].duplicated().sum())

# %% 10. ANÁLISIS DE VALORES FALTANTES

nulos = pd.DataFrame({
    "NULOS_TRAIN": train.isnull().sum(),
    "PORCENTAJE_TRAIN": train.isnull().mean() * 100,
    "NULOS_TEST": test.isnull().sum(),
    "PORCENTAJE_TEST": test.isnull().mean() * 100
})

nulos = nulos.drop(index="TARGET", errors="ignore")

nulos = nulos.sort_values(
    "NULOS_TRAIN", ascending=False
)

print("\nVALORES FALTANTES")
print(nulos.round(4))

# Gráfico de valores faltantes

nulos_grafico = nulos[nulos["NULOS_TRAIN"] > 0]

if not nulos_grafico.empty:
    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=nulos_grafico,
        x="PORCENTAJE_TRAIN",
        y=nulos_grafico.index
    )

    plt.title("Porcentaje de valores faltantes")
    plt.xlabel("Porcentaje (%)")
    plt.ylabel("Variable")
    plt.tight_layout()
    plt.show()

# %% 11. ESTADÍSTICA DESCRIPTIVA

estadisticas = train.describe().T

print("\nESTADÍSTICA DESCRIPTIVA")
print(estadisticas.round(4))

# %% 12. ANÁLISIS DE LA VARIABLE OBJETIVO

distribucion_target = pd.DataFrame({
    "CANTIDAD": train["TARGET"].value_counts(),
    "PORCENTAJE": train["TARGET"].value_counts(
        normalize=True
    ) * 100
})

print("\nDISTRIBUCIÓN DEL TARGET")
print(distribucion_target)

plt.figure(figsize=(8, 5))

sns.countplot(data=train, x="TARGET")

plt.title("Distribución de la variable objetivo")
plt.xlabel("Recibió un nuevo crédito")
plt.ylabel("Cantidad de registros")
plt.tight_layout()
plt.show()

# %% 13. EVOLUCIÓN TEMPORAL DEL TARGET

# Convertir fechas

train["FECHA"] = pd.to_datetime(
    train["FECHA"].astype(str)
)

test["FECHA"] = pd.to_datetime(
    test["FECHA"].astype(str)
)

# Crear resumen mensual

resumen_mensual = train.groupby("FECHA").agg(
    REGISTROS=("TARGET", "size"),
    DESEMBOLSOS=("TARGET", "sum"),
    TASA=("TARGET", "mean")
)

resumen_mensual["TASA_PCT"] = (
    resumen_mensual["TASA"] * 100
)

print("\nEVOLUCIÓN MENSUAL DEL TARGET")
print(resumen_mensual.round(4))

# Gráfico de evolución mensual

plt.figure(figsize=(10, 5))

plt.plot(
    resumen_mensual.index,
    resumen_mensual["TASA_PCT"],
    marker="o",
    linewidth=2
)

for fecha, tasa in zip(
    resumen_mensual.index,
    resumen_mensual["TASA_PCT"]
):
    plt.annotate(
        f"{tasa:.2f}%",
        (fecha, tasa),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center"
    )

plt.title("Evolución mensual de desembolsos")
plt.xlabel("Corte de información")
plt.ylabel("Tasa de desembolso (%)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% 14. UNIÓN DE PRUEBA CON MAPA DE PERFILES

test_perfiles = test.merge(
    mapa,
    on="ID_REGISTRO",
    how="left",
    validate="one_to_one"
)

print("\nBASE DE PRUEBA CON PERFILES")
print(test_perfiles.shape)

print("\nRegistros sin perfil:")
print(test_perfiles["ID_PERFIL"].isnull().sum())

# %% 15. DISTRIBUCIÓN DE LOS 20 PERFILES

cantidad_perfiles = (
    test_perfiles["ID_PERFIL"]
    .value_counts()
    .sort_index()
)

print("\nCANTIDAD DE CLIENTES POR PERFIL")
print(cantidad_perfiles)

plt.figure(figsize=(14, 6))

cantidad_perfiles.plot(kind="bar")

plt.title("Cantidad de clientes por perfil")
plt.xlabel("Perfil")
plt.ylabel("Cantidad de registros")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# %% 16. EXAMINACIÓN DE LOS PERFILES

estructura_perfiles = test_perfiles.groupby(
    "ID_PERFIL"
).agg(
    AVANCE_MIN=("AVANCE_CUO_TOT", "min"),
    AVANCE_MAX=("AVANCE_CUO_TOT", "max"),
    SOW_MIN=("SOW_ENT", "min"),
    SOW_MAX=("SOW_ENT", "max"),
    REGISTROS=("ID_REGISTRO", "size")
)

print("\nESTRUCTURA DE LOS 20 PERFILES")
print(estructura_perfiles.round(4))

# %% 17. DISTRIBUCIÓN DE VARIABLES PRINCIPALES

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.histplot(
    data=train,
    x="AVANCE_CUO_TOT",
    bins=30,
    ax=axes[0]
)

axes[0].set_title("Avance de cuotas")

sns.histplot(
    data=train,
    x="SOW_ENT",
    bins=30,
    ax=axes[1]
)

axes[1].set_title("Concentración de deuda en el banco")

plt.tight_layout()
plt.show()

# %% FIN DE LA EXAMINACIÓN INICIAL

print("\n========================================")
print("EXAMINACIÓN INICIAL COMPLETADA")
print("========================================")




# %% 18. RECONSTRUCCIÓN DE LOS PERFILES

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


# Crear perfiles en entrenamiento

train_perfiles = train.copy()

train_perfiles["ID_PERFIL"] = construir_perfil(
    train_perfiles
)

# Verificar reconstrucción con mapa oficial

test_perfiles["PERFIL_CALCULADO"] = construir_perfil(
    test_perfiles
)

validos = test_perfiles["PERFIL_CALCULADO"].notna()

coincidencia = (
    test_perfiles.loc[validos, "ID_PERFIL"]
    ==
    test_perfiles.loc[validos, "PERFIL_CALCULADO"]
).mean()

print("\nVERIFICACIÓN DE PERFILES")
print("Coincidencia:", coincidencia * 100, "%")

print("\nRegistros sin perfil reconstruido:")
print(train_perfiles["ID_PERFIL"].isna().sum())

# Examinar excepciones

print("\nEXCEPCIONES EN PRUEBA")

print(
    test_perfiles.loc[
        ~validos,
        ["ID_REGISTRO",
         "AVANCE_CUO_TOT",
         "SOW_ENT",
         "ID_PERFIL"]
    ]
)

# %% 19. TASAS HISTÓRICAS POR PERFIL

resumen_perfiles = train_perfiles.groupby(
    ["FECHA", "ID_PERFIL"]
).agg(
    REGISTROS=("TARGET", "size"),
    DESEMBOLSOS=("TARGET", "sum"),
    TASA=("TARGET", "mean")
).reset_index()

resumen_perfiles["TASA_PCT"] = (
    resumen_perfiles["TASA"] * 100
)

print("\nRESUMEN HISTÓRICO POR PERFIL")
print(resumen_perfiles.round(4))

# Tabla de tasas

tabla_tasas = resumen_perfiles.pivot(
    index="ID_PERFIL",
    columns="FECHA",
    values="TASA"
)

tabla_tasas = tabla_tasas.sort_index(
    axis=1
)

print("\nTASAS HISTÓRICAS (%)")
print((tabla_tasas * 100).round(2))

# %% 20. MAPA DE CALOR

plt.figure(figsize=(10, 12))

sns.heatmap(
    tabla_tasas * 100,
    annot=True,
    fmt=".2f",
    cmap="YlGn",
    linewidths=0.5
)

plt.title("Tasa de desembolso por perfil y mes")
plt.xlabel("Fecha de corte")
plt.ylabel("Perfil")
plt.tight_layout()
plt.show()

# %% 21. EVOLUCIÓN TEMPORAL POR PERFIL

plt.figure(figsize=(14, 8))

for perfil in tabla_tasas.index:

    plt.plot(
        tabla_tasas.columns,
        tabla_tasas.loc[perfil] * 100,
        marker="o",
        label=perfil
    )

plt.title("Evolución temporal de los 20 perfiles")
plt.ylabel("Tasa de desembolso (%)")
plt.xlabel("Fecha de corte")
plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% 22. ESTABILIDAD DE LOS PERFILES

estabilidad = pd.DataFrame({
    "MEDIA": tabla_tasas.mean(axis=1),
    "MEDIANA": tabla_tasas.median(axis=1),
    "DESVIACION": tabla_tasas.std(axis=1),
    "MINIMO": tabla_tasas.min(axis=1),
    "MAXIMO": tabla_tasas.max(axis=1)
})

estabilidad["RANGO"] = (
    estabilidad["MAXIMO"]
    - estabilidad["MINIMO"]
)

estabilidad["COEF_VARIACION"] = (
    estabilidad["DESVIACION"]
    / estabilidad["MEDIA"]
)

estabilidad = estabilidad.sort_values(
    "MEDIA",
    ascending=False
)

print("\nESTABILIDAD DE LOS PERFILES")
print(estabilidad.round(4))

# %% 23. CAMBIO EN LA COMPOSICIÓN DE LA CARTERA

tabla_clientes = resumen_perfiles.pivot(
    index="ID_PERFIL",
    columns="FECHA",
    values="REGISTROS"
).reindex_like(tabla_tasas)

participacion = tabla_clientes.div(
    tabla_clientes.sum(axis=0),
    axis=1
)

# Participación de cada perfil en septiembre

participacion["SEPTIEMBRE"] = (
    test_perfiles["ID_PERFIL"]
    .value_counts(normalize=True)
    .reindex(tabla_tasas.index)
)

print("\nCOMPOSICIÓN DE LA CARTERA (%)")
print((participacion * 100).round(2))

# %% 24. DESCOMPOSICIÓN DEL INCREMENTO DE JULIO

junio = tabla_tasas.columns[1]
julio = tabla_tasas.columns[2]

efecto_composicion = (
    (
        participacion[julio]
        - participacion[junio]
    )
    * tabla_tasas[junio]
).sum()

efecto_tasa = (
    participacion[julio]
    * (
        tabla_tasas[julio]
        - tabla_tasas[junio]
    )
).sum()

print("\nDESCOMPOSICIÓN DEL INCREMENTO")

print(
    "Efecto composición:",
    round(efecto_composicion * 100, 4),
    "puntos porcentuales"
)

print(
    "Efecto tasa:",
    round(efecto_tasa * 100, 4),
    "puntos porcentuales"
)

# %% 25. FUNCIÓN PARA CALCULAR MAE

def calcular_mae(real, prediccion):

    return np.mean(
        np.abs(real - prediccion)
    )

# %% 26. CREAR MODELOS BASELINE

def modelos_baseline(historial):

    pesos = np.arange(
        1,
        historial.shape[1] + 1
    )

    ponderado = pd.Series(
        np.average(
            historial.to_numpy(),
            axis=1,
            weights=pesos
        ),
        index=historial.index
    )

    predicciones = pd.DataFrame({

        "ULTIMA_TASA":
            historial.iloc[:, -1],

        "PROMEDIO":
            historial.mean(axis=1),

        "MEDIANA":
            historial.median(axis=1),

        "PONDERADO":
            ponderado

    })

    return predicciones

# %% 27. VALIDACIÓN TEMPORAL DE LOS BASELINES

resultados = []

fechas = tabla_tasas.columns

for i in range(1, len(fechas)):

    historial = tabla_tasas.iloc[:, :i]

    real = tabla_tasas.iloc[:, i]

    predicciones = modelos_baseline(historial)

    for modelo in predicciones.columns:

        mae = calcular_mae(
            real,
            predicciones[modelo]
        )

        resultados.append({
            "FECHA_VALIDACION": fechas[i],
            "MODELO": modelo,
            "MAE": mae
        })

resultados = pd.DataFrame(resultados)

tabla_validacion = resultados.pivot(
    index="MODELO",
    columns="FECHA_VALIDACION",
    values="MAE"
)

tabla_validacion["MAE_PROMEDIO"] = (
    tabla_validacion.mean(axis=1)
)

tabla_validacion = tabla_validacion.sort_values(
    "MAE_PROMEDIO"
)

print("\nRESULTADOS DE VALIDACIÓN TEMPORAL")
print(tabla_validacion.round(6))

# %% 28. COMPARACIÓN GRÁFICA DE LOS MODELOS

plt.figure(figsize=(10, 5))

tabla_validacion["MAE_PROMEDIO"].plot(
    kind="barh"
)

plt.title("Comparación de modelos baseline")
plt.xlabel("MAE promedio - Menor es mejor")
plt.ylabel("Modelo")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# %% 29. SELECCIÓN DEL MEJOR BASELINE

mejor_modelo = tabla_validacion.index[0]

print("\nMEJOR MODELO BASELINE:")
print(mejor_modelo)

print("\nMAE PROMEDIO:")
print(
    tabla_validacion.loc[
        mejor_modelo,
        "MAE_PROMEDIO"
    ]
)

# %% 30. PREDICCIONES PARA OCTUBRE

predicciones_finales = modelos_baseline(
    tabla_tasas
)

print("\nPREDICCIONES DE TODOS LOS BASELINES")
print(predicciones_finales.round(6))

prediccion_baseline = (
    predicciones_finales[mejor_modelo]
)

# %% 31. CREAR ARCHIVO DE SUBMISSION

submission_baseline = submission.copy()

submission_baseline["TASA_ESTIMADA"] = (
    submission_baseline["ID_PERFIL"]
    .map(prediccion_baseline)
)

# Verificar archivo

assert len(submission_baseline) == 20

assert submission_baseline[
    "ID_PERFIL"
].is_unique

assert submission_baseline[
    "TASA_ESTIMADA"
].notna().all()

assert submission_baseline[
    "TASA_ESTIMADA"
].between(0, 1).all()

# Guardar archivo en carpeta de trabajo

ruta_salida = Path.cwd() / "submission_baseline.csv"

submission_baseline.to_csv(
    ruta_salida,
    index=False,
    float_format="%.6f"
)

print("\nPRIMERA SUBMISSION BASELINE")
print(submission_baseline)

print("\nArchivo guardado en:")
print(ruta_salida)

print("\n========================================")
print("EDA DE PERFILES Y BASELINES COMPLETADO")
print("========================================")



# =====================================================
# ETAPA 3: ANÁLISIS PREDICTIVO Y PRIMEROS MODELOS
# DATA LEAGUE 2026 - RETO 2
# =====================================================

# %% 32. IMPORTACIÓN DE LIBRERÍAS

from sklearn.metrics import roc_auc_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import brier_score_loss
from sklearn.metrics import log_loss

from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from catboost import CatBoostClassifier

import warnings

# %% 33. IDENTIFICACIÓN DE VARIABLES PREDICTORAS

excluir = [
    "ID_REGISTRO",
    "FECHA",
    "TARGET",
    "ID_PERFIL",
    "PERFIL_CALCULADO"
]

features = [
    c for c in train.columns
    if c not in excluir
]

numericas = train[features].select_dtypes(
    include="number"
).columns.tolist()

categoricas = [
    c for c in features
    if c not in numericas
]

print("\nVARIABLES PREDICTORAS")
print("Total:", len(features))
print("Numéricas:", len(numericas))
print("Categóricas:", len(categoricas))

print("\nVariables categóricas:")
print(categoricas)

# %% 34. AUC UNIVARIADO POR MES

resultados_auc = []

for variable in numericas:

    fila = {"VARIABLE": variable}

    for fecha in sorted(train["FECHA"].unique()):

        datos = train.loc[
            train["FECHA"] == fecha,
            [variable, "TARGET"]
        ].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if (
            datos[variable].nunique() > 1
            and datos["TARGET"].nunique() > 1
        ):

            auc = roc_auc_score(
                datos["TARGET"],
                datos[variable]
            )

        else:

            auc = np.nan

        mes = pd.Timestamp(fecha).strftime("%Y-%m")
        fila[mes] = auc

    resultados_auc.append(fila)

ranking_auc = pd.DataFrame(
    resultados_auc
).set_index("VARIABLE")

columnas_meses = ranking_auc.columns.tolist()

auc_medio_original = ranking_auc[
    columnas_meses
].mean(axis=1)

# Mantener una dirección común de la relación
ranking_auc["AUC_ORIENTADO"] = np.maximum(
    auc_medio_original,
    1 - auc_medio_original
)

ranking_auc["DESVIACION_AUC"] = ranking_auc[
    columnas_meses
].std(axis=1)

ranking_auc["DIRECCION"] = np.where(
    auc_medio_original >= 0.5,
    "POSITIVA",
    "NEGATIVA"
)

ranking_auc = ranking_auc.sort_values(
    "AUC_ORIENTADO",
    ascending=False
)

print("\nRANKING DE VARIABLES NUMÉRICAS POR AUC")
print(ranking_auc.round(4))

# %% 35. GRÁFICO DE VARIABLES MÁS PREDICTIVAS

plt.figure(figsize=(12, 8))

ranking_auc.head(15)[
    "AUC_ORIENTADO"
].sort_values().plot(kind="barh")

plt.axvline(
    0.5,
    color="red",
    linestyle="--",
    label="Referencia aleatoria"
)

plt.title("Top 15 variables por AUC univariado")
plt.xlabel("AUC orientado")
plt.legend()
plt.tight_layout()
plt.show()

# %% 36. ESTABILIDAD DEL AUC ENTRE MESES

plt.figure(figsize=(10, 10))

sns.heatmap(
    ranking_auc.head(20)[columnas_meses],
    annot=True,
    fmt=".3f",
    cmap="RdYlGn",
    center=0.5
)

plt.title("Estabilidad predictiva entre meses")
plt.xlabel("Mes de corte")
plt.ylabel("Variable")
plt.tight_layout()
plt.show()

# %% 37. ANÁLISIS DE VARIABLES CATEGÓRICAS

resumen_categoricas = {}

for variable in categoricas:

    auxiliar = train[
        [variable, "TARGET"]
    ].copy()

    auxiliar[variable] = (
        auxiliar[variable]
        .astype("string")
        .fillna("SIN_DATO")
    )

    resumen = auxiliar.groupby(variable).agg(
        REGISTROS=("TARGET", "size"),
        DESEMBOLSOS=("TARGET", "sum"),
        TASA=("TARGET", "mean")
    )

    resumen["TASA_PCT"] = resumen["TASA"] * 100

    resumen_categoricas[variable] = resumen

    print("\nVARIABLE:", variable)
    print(
        resumen.sort_values(
            "REGISTROS",
            ascending=False
        ).round(4)
    )

# %% 38. ANÁLISIS BIVARIADO DE VARIABLES PRINCIPALES

top_variables = ranking_auc.head(6).index.tolist()

for variable in top_variables:

    datos = train[
        [variable, "TARGET"]
    ].copy()

    datos[variable] = datos[variable].replace(
        [np.inf, -np.inf], np.nan
    )

    datos = datos.dropna()

    datos["GRUPO"] = pd.qcut(
        datos[variable],
        q=10,
        duplicates="drop"
    )

    resumen = datos.groupby(
        "GRUPO",
        observed=True
    ).agg(
        REGISTROS=("TARGET", "size"),
        TASA=("TARGET", "mean")
    )

    if resumen.empty:
        continue

    resumen["TASA_PCT"] = resumen["TASA"] * 100

    print("\nANÁLISIS BIVARIADO:", variable)
    print(resumen.round(4))

    plt.figure(figsize=(12, 5))

    plt.bar(
        range(len(resumen)),
        resumen["TASA_PCT"]
    )

    plt.xticks(
        range(len(resumen)),
        resumen.index.astype(str),
        rotation=45,
        ha="right"
    )

    plt.title(f"Tasa de desembolso según {variable}")
    plt.xlabel(variable)
    plt.ylabel("Tasa de desembolso (%)")
    plt.tight_layout()
    plt.show()

# %% 39. FUNCIÓN PARA CALCULAR PSI

def calcular_psi(referencia, actual, categorica=False):

    epsilon = 1e-6

    if categorica:

        ref = (
            referencia.astype("string")
            .fillna("SIN_DATO")
        )

        act = (
            actual.astype("string")
            .fillna("SIN_DATO")
        )

    else:

        referencia = pd.to_numeric(
            referencia, errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        actual = pd.to_numeric(
            actual, errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        valores_validos = referencia.dropna()

        if valores_validos.empty:
            return np.nan

        cortes = np.unique(
            valores_validos.quantile(
                np.arange(0.1, 1.0, 0.1)
            ).to_numpy()
        )

        def agrupar(serie):

            grupos = np.searchsorted(
                cortes,
                serie.to_numpy(dtype=float),
                side="right"
            )

            return pd.Series(
                np.where(
                    serie.isna().to_numpy(),
                    -1,
                    grupos
                )
            )

        ref = agrupar(referencia)
        act = agrupar(actual)

    proporcion_ref = ref.value_counts(normalize=True)
    proporcion_act = act.value_counts(normalize=True)

    categorias_psi = proporcion_ref.index.union(
        proporcion_act.index
    )

    proporcion_ref = proporcion_ref.reindex(
        categorias_psi,
        fill_value=0
    )

    proporcion_act = proporcion_act.reindex(
        categorias_psi,
        fill_value=0
    )

    proporcion_ref = proporcion_ref.clip(lower=epsilon)
    proporcion_act = proporcion_act.clip(lower=epsilon)

    psi = (
        (proporcion_act - proporcion_ref)
        * np.log(proporcion_act / proporcion_ref)
    ).sum()

    return psi

# %% 40. COMPARACIÓN TEMPORAL DE DISTRIBUCIONES

junio = train[train["FECHA"].dt.month == 6]
julio = train[train["FECHA"].dt.month == 7]
agosto = train[train["FECHA"].dt.month == 8]

resultados_psi = []

for variable in features:

    es_categorica = variable in categoricas

    resultados_psi.append({

        "VARIABLE": variable,

        "PSI_JUN_JUL": calcular_psi(
            junio[variable],
            julio[variable],
            es_categorica
        ),

        "PSI_JUL_AGO": calcular_psi(
            julio[variable],
            agosto[variable],
            es_categorica
        ),

        "PSI_AGO_SEP": calcular_psi(
            agosto[variable],
            test[variable],
            es_categorica
        )

    })

tabla_psi = pd.DataFrame(
    resultados_psi
).set_index("VARIABLE")

tabla_psi["ESTABILIDAD_SEPTIEMBRE"] = np.select(
    [
        tabla_psi["PSI_AGO_SEP"] < 0.10,
        tabla_psi["PSI_AGO_SEP"] < 0.25,
        tabla_psi["PSI_AGO_SEP"] >= 0.25
    ],
    [
        "ESTABLE",
        "CAMBIO_MODERADO",
        "CAMBIO_ALTO"
    ],
    default="NO_CALCULADO"
)

tabla_psi = tabla_psi.sort_values(
    "PSI_AGO_SEP",
    ascending=False
)

print("\nESTABILIDAD TEMPORAL - PSI")
print(tabla_psi.round(4))

# %% 41. GRÁFICO DE DATA DRIFT

plt.figure(figsize=(12, 8))

tabla_psi.head(15)[
    "PSI_AGO_SEP"
].sort_values().plot(kind="barh")

plt.axvline(
    0.10,
    color="orange",
    linestyle="--",
    label="Cambio moderado"
)

plt.axvline(
    0.25,
    color="red",
    linestyle="--",
    label="Cambio alto"
)

plt.title("Data drift entre agosto y septiembre")
plt.xlabel("Population Stability Index")
plt.legend()
plt.tight_layout()
plt.show()

# %% 42. COMBINACIÓN DE AUC Y PSI

seleccion_variables = ranking_auc.join(
    tabla_psi[
        [
            "PSI_JUN_JUL",
            "PSI_JUL_AGO",
            "PSI_AGO_SEP",
            "ESTABILIDAD_SEPTIEMBRE"
        ]
    ]
)

print("\nPODER PREDICTIVO Y ESTABILIDAD")
print(seleccion_variables.round(4))

# %% 43. CORRELACIÓN ENTRE VARIABLES NUMÉRICAS

correlacion = train[numericas].corr(
    method="spearman"
)

plt.figure(figsize=(20, 16))

sns.heatmap(
    correlacion,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("Matriz de correlación de Spearman")
plt.tight_layout()
plt.show()

# Identificar correlaciones elevadas

correlaciones_altas = []

for i in range(len(numericas)):

    for j in range(i + 1, len(numericas)):

        valor = correlacion.iloc[i, j]

        if abs(valor) >= 0.85:

            correlaciones_altas.append({
                "VARIABLE_1": numericas[i],
                "VARIABLE_2": numericas[j],
                "CORRELACION": valor
            })

correlaciones_altas = pd.DataFrame(
    correlaciones_altas
)

print("\nPARES CON CORRELACIÓN ELEVADA")
print(correlaciones_altas)

# %% 44. PREPARACIÓN DE DATOS PARA MODELAMIENTO

def preparar_datos(df):

    X = df[features].copy()

    for columna in numericas:

        X[columna] = X[columna].replace(
            [np.inf, -np.inf],
            np.nan
        )

    for columna in categoricas:

        X[columna] = (
            X[columna]
            .astype("string")
            .fillna("SIN_DATO")
            .astype(str)
        )

    return X

X_train = preparar_datos(train_perfiles)
X_test = preparar_datos(test_perfiles)

y_train = train_perfiles["TARGET"].astype(int)

print("\nDATOS PREPARADOS")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)

# %% 45. FUNCIÓN PARA CREAR REGRESIÓN LOGÍSTICA

def crear_logit():

    procesamiento_numerico = Pipeline([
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
    ])

    procesamiento_categorico = OneHotEncoder(
        handle_unknown="ignore"
    )

    preprocesador = ColumnTransformer([
        (
            "numericas",
            procesamiento_numerico,
            numericas
        ),
        (
            "categoricas",
            procesamiento_categorico,
            categoricas
        )
    ])

    modelo = Pipeline([
        ("preprocesamiento", preprocesador),

        ("modelo", LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42
        ))
    ])

    return modelo

# %% 46. FUNCIÓN PARA CREAR CATBOOST

def crear_catboost():

    return CatBoostClassifier(
        iterations=450,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=5,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=42,
        cat_features=categoricas,
        thread_count=4,
        allow_writing_files=False,
        verbose=False
    )

# %% 47. FUNCIONES DE EVALUACIÓN POR PERFIL

def agrupar_probabilidades(probabilidades, perfiles):

    auxiliar = pd.DataFrame({

        "ID_PERFIL": perfiles.to_numpy(),

        "PROBABILIDAD": probabilidades

    })

    return auxiliar.groupby(
        "ID_PERFIL"
    )["PROBABILIDAD"].mean()


def evaluar_perfiles(real, prediccion):

    prediccion = prediccion.reindex(real.index)

    if prediccion.isna().any():
        raise ValueError(
            "Existen perfiles sin predicción"
        )

    return mean_absolute_error(
        real,
        prediccion
    )

# %% 48. VALIDACIÓN TEMPORAL

resultados_ml = []
predicciones_validacion = []

fechas = sorted(
    train_perfiles["FECHA"].unique()
)

for i in range(1, len(fechas)):

    fecha_validacion = fechas[i]

    idx_train = (
        train_perfiles["FECHA"]
        < fecha_validacion
    )

    idx_val = (
        train_perfiles["FECHA"]
        == fecha_validacion
    )

    X_tr = X_train.loc[idx_train]
    y_tr = y_train.loc[idx_train]

    X_val = X_train.loc[idx_val]
    y_val = y_train.loc[idx_val]

    perfiles_val = train_perfiles.loc[
        idx_val,
        "ID_PERFIL"
    ]

    real_perfiles = tabla_tasas[
        fecha_validacion
    ]

    mediana_historica = tabla_tasas.iloc[
        :, :i
    ].median(axis=1)

    print("\n" + "=" * 50)

    print(
        "VALIDACIÓN:",
        pd.Timestamp(
            fecha_validacion
        ).strftime("%Y-%m")
    )

    print("Registros train:", len(X_tr))
    print("Registros validación:", len(X_val))

    # Evaluar mediana histórica

    resultados_ml.append({

        "FECHA": fecha_validacion,

        "MODELO": "MEDIANA",

        "MAE_PERFILES": evaluar_perfiles(
            real_perfiles,
            mediana_historica
        )

    })

    # Entrenar modelos

    modelos = {

        "LOGIT": crear_logit(),

        "CATBOOST": crear_catboost()

    }

    for nombre, modelo in modelos.items():

        print("\nEntrenando:", nombre)

        modelo.fit(X_tr, y_tr)

        probabilidades = modelo.predict_proba(
            X_val
        )[:, 1]

        pred_perfiles = agrupar_probabilidades(
            probabilidades,
            perfiles_val
        )

        mae = evaluar_perfiles(
            real_perfiles,
            pred_perfiles
        )

        auc = roc_auc_score(
            y_val,
            probabilidades
        )

        brier = brier_score_loss(
            y_val,
            probabilidades
        )

        perdida = log_loss(
            y_val,
            probabilidades
        )

        resultados_ml.append({

            "FECHA": fecha_validacion,

            "MODELO": nombre,

            "MAE_PERFILES": mae,

            "AUC": auc,

            "BRIER": brier,

            "LOGLOSS": perdida,

            "TASA_REAL": y_val.mean(),

            "TASA_PREDICHA": probabilidades.mean()

        })

        detalle = pd.DataFrame({

            "TASA_REAL": real_perfiles,

            "TASA_PREDICHA": pred_perfiles

        })

        detalle["ERROR"] = (
            detalle["TASA_PREDICHA"]
            - detalle["TASA_REAL"]
        )

        detalle["MODELO"] = nombre
        detalle["FECHA"] = fecha_validacion

        predicciones_validacion.append(
            detalle.reset_index()
        )

        print("MAE perfiles:", round(mae, 6))
        print("ROC-AUC:", round(auc, 6))
        print("Brier Score:", round(brier, 6))
        print("Log Loss:", round(perdida, 6))

        # Combinar ML con mediana histórica

        pred_combinada = (
            0.5 * pred_perfiles
            + 0.5 * mediana_historica
        )

        mae_combinado = evaluar_perfiles(
            real_perfiles,
            pred_combinada
        )

        resultados_ml.append({

            "FECHA": fecha_validacion,

            "MODELO": nombre + "_MEDIANA",

            "MAE_PERFILES": mae_combinado

        })

        print(
            "MAE combinado:",
            round(mae_combinado, 6)
        )

# %% 49. RANKING DE MODELOS

resultados_ml = pd.DataFrame(
    resultados_ml
)

detalle_validacion = pd.concat(
    predicciones_validacion,
    ignore_index=True
)

ranking_modelos = resultados_ml.pivot(
    index="MODELO",
    columns="FECHA",
    values="MAE_PERFILES"
)

ranking_modelos["MAE_PROMEDIO"] = (
    ranking_modelos.mean(axis=1)
)

ranking_modelos = ranking_modelos.sort_values(
    "MAE_PROMEDIO"
)

mae_referencia = ranking_modelos.loc[
    "MEDIANA",
    "MAE_PROMEDIO"
]

ranking_modelos["MEJORA_VS_MEDIANA_PCT"] = (

    (
        mae_referencia
        - ranking_modelos["MAE_PROMEDIO"]
    )

    / mae_referencia

    * 100

)

print("\n" + "=" * 60)
print("RANKING FINAL DE VALIDACIÓN TEMPORAL")
print("=" * 60)

print(ranking_modelos.round(6))

print("\nMÉTRICAS ADICIONALES")

print(
    resultados_ml.dropna(
        subset=["AUC"]
    ).round(6)
)

# %% 50. COMPARACIÓN GRÁFICA DE MODELOS

plt.figure(figsize=(10, 6))

ranking_modelos[
    "MAE_PROMEDIO"
].sort_values().plot(kind="barh")

plt.axvline(
    mae_referencia,
    color="red",
    linestyle="--",
    label="Mediana histórica"
)

plt.title("Comparación de modelos - MAE por perfil")
plt.xlabel("MAE promedio")
plt.legend()
plt.tight_layout()
plt.show()

# %% 51. ENTRENAMIENTO CON LOS CUATRO MESES

print("\nENTRENAMIENTO FINAL DE LOGIT")

logit_final = crear_logit()

logit_final.fit(
    X_train,
    y_train
)

print("\nENTRENAMIENTO FINAL DE CATBOOST")

catboost_final = crear_catboost()

catboost_final.fit(
    X_train,
    y_train
)

# %% 52. IMPORTANCIA DE VARIABLES DE CATBOOST

importancia_catboost = pd.DataFrame({

    "VARIABLE": features,

    "IMPORTANCIA":
        catboost_final.get_feature_importance()

}).sort_values(
    "IMPORTANCIA",
    ascending=False
)

print("\nIMPORTANCIA DE VARIABLES CATBOOST")

print(importancia_catboost.round(4))

plt.figure(figsize=(12, 8))

importancia_catboost.head(20).sort_values(
    "IMPORTANCIA"
).plot(
    kind="barh",
    x="VARIABLE",
    y="IMPORTANCIA",
    legend=False
)

plt.title("Top 20 variables importantes de CatBoost")
plt.xlabel("Importancia relativa")
plt.tight_layout()
plt.show()

# %% 53. PREDICCIONES PARA OCTUBRE

prob_logit = logit_final.predict_proba(
    X_test
)[:, 1]

prob_catboost = catboost_final.predict_proba(
    X_test
)[:, 1]

pred_logit = agrupar_probabilidades(
    prob_logit,
    test_perfiles["ID_PERFIL"]
)

pred_catboost = agrupar_probabilidades(
    prob_catboost,
    test_perfiles["ID_PERFIL"]
)

pred_mediana = tabla_tasas.median(axis=1)

comparacion_final = pd.DataFrame({

    "MEDIANA": pred_mediana,

    "LOGIT": pred_logit,

    "CATBOOST": pred_catboost,

    "LOGIT_MEDIANA":
        0.5 * pred_logit + 0.5 * pred_mediana,

    "CATBOOST_MEDIANA":
        0.5 * pred_catboost + 0.5 * pred_mediana

})

print("\nPREDICCIONES PARA LOS 20 PERFILES")

print(comparacion_final.round(6))

# %% 54. COMPARACIÓN DE PREDICCIONES

comparacion_final.plot(
    kind="bar",
    figsize=(18, 7)
)

plt.title("Predicciones de desembolso para octubre")
plt.xlabel("Perfil")
plt.ylabel("Tasa estimada")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# %% 55. SELECCIÓN DEL MEJOR MODELO

mejor_modelo_ml = ranking_modelos.index[0]

print("\nMEJOR MODELO SEGÚN VALIDACIÓN")

print(mejor_modelo_ml)

print("\nMAE PROMEDIO:")

print(
    ranking_modelos.loc[
        mejor_modelo_ml,
        "MAE_PROMEDIO"
    ]
)

# %% 56. GENERACIÓN DE SUBMISSIONS

carpeta_salida = Path.cwd() / "submissions_etapa3"

carpeta_salida.mkdir(
    parents=True,
    exist_ok=True
)

for nombre in comparacion_final.columns:

    archivo_envio = submission.copy()

    archivo_envio["TASA_ESTIMADA"] = (

        archivo_envio["ID_PERFIL"]

        .map(comparacion_final[nombre])

    )

    assert len(archivo_envio) == 20

    assert archivo_envio[
        "ID_PERFIL"
    ].is_unique

    assert archivo_envio[
        "TASA_ESTIMADA"
    ].notna().all()

    assert archivo_envio[
        "TASA_ESTIMADA"
    ].between(0, 1).all()

    archivo_envio.to_csv(

        carpeta_salida
        / f"submission_{nombre.lower()}.csv",

        index=False,

        float_format="%.6f"

    )

# %% 57. GUARDAR RESULTADOS DEL ANÁLISIS

ranking_auc.to_csv(
    carpeta_salida / "analisis_auc.csv"
)

tabla_psi.to_csv(
    carpeta_salida / "analisis_psi.csv"
)

ranking_modelos.to_csv(
    carpeta_salida / "ranking_modelos.csv"
)

resultados_ml.to_csv(
    carpeta_salida / "metricas_validacion.csv",
    index=False
)

detalle_validacion.to_csv(
    carpeta_salida / "detalle_validacion.csv",
    index=False
)

importancia_catboost.to_csv(
    carpeta_salida / "importancia_catboost.csv",
    index=False
)

comparacion_final.to_csv(
    carpeta_salida / "comparacion_predicciones.csv"
)

print("\nARCHIVOS GUARDADOS EN:")
print(carpeta_salida)

print("\n" + "=" * 60)
print("ETAPA 3 COMPLETADA")
print("=" * 60)



# =====================================================
# ETAPA 4: FEATURE ENGINEERING Y AJUSTE TEMPORAL
# DATA LEAGUE 2026 - RETO 2
# =====================================================

# %% 58. IMPORTACIÓN DE LIBRERÍAS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from catboost import CatBoostClassifier


# %% 59. DIAGNÓSTICO DEL ERROR DE MODELOS ANTERIORES

diagnostico = detalle_validacion.copy()

diagnostico_modelos = diagnostico.groupby(
    ["MODELO", "FECHA"]
).agg(
    SESGO_PROMEDIO=("ERROR", "mean"),
    SESGO_MEDIANO=("ERROR", "median"),
    MAE=("ERROR", lambda x: np.abs(x).mean()),
    MAE_CENTRADO=(
        "ERROR",
        lambda x: np.abs(x - x.median()).mean()
    )
).reset_index()

print("\nDIAGNÓSTICO DEL ERROR")
print(diagnostico_modelos.round(6))

# MAE_CENTRADO es solo un diagnóstico.
# No es una predicción utilizable porque emplea
# los resultados reales del mes de validación.


# %% 60. FUNCIÓN DE DIVISIÓN SEGURA

def division_segura(numerador, denominador):

    denominador = denominador.where(
        denominador > 0, np.nan
    )

    resultado = numerador / denominador

    return resultado.replace(
        [np.inf, -np.inf],
        np.nan
    )


# %% 61. FEATURE ENGINEERING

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


train_fe = crear_variables(train_perfiles)

test_fe = crear_variables(test_perfiles)

nuevas_variables = [

    c for c in train_fe.columns

    if c not in train_perfiles.columns

]

print("\nNUEVAS VARIABLES GENERADAS")

print("Cantidad:", len(nuevas_variables))

for variable in nuevas_variables:
    print(variable)


# %% 62. PREPARACIÓN DE VARIABLES

excluir_fe = [
    "ID_REGISTRO",
    "FECHA",
    "TARGET",
    "ID_PERFIL",
    "PERFIL_CALCULADO"
]

features_fe = [

    c for c in train_fe.columns

    if c not in excluir_fe
    and c in test_fe.columns

]

numericas_fe = train_fe[
    features_fe
].select_dtypes(
    include="number"
).columns.tolist()

categoricas_fe = [

    c for c in features_fe

    if c not in numericas_fe

]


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


X_train_fe = preparar_fe(train_fe)

X_test_fe = preparar_fe(test_fe)

y_train_fe = train_fe["TARGET"].astype(int)

print("\nDIMENSIONES NUEVAS")

print("Train:", X_train_fe.shape)

print("Test:", X_test_fe.shape)

print("Variables:", len(features_fe))

print("Numéricas:", len(numericas_fe))

print("Categóricas:", len(categoricas_fe))


# %% 63. CREACIÓN DE MODELOS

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


def crear_catboost_fe():

    return CatBoostClassifier(

        iterations=500,

        depth=6,

        learning_rate=0.04,

        l2_leaf_reg=8,

        loss_function="Logloss",

        eval_metric="Logloss",

        cat_features=categoricas_fe,

        random_seed=42,

        thread_count=4,

        allow_writing_files=False,

        verbose=False

    )


# %% 64. PONDERACIÓN TEMPORAL ROBUSTA

def calcular_pesos_temporales(datos):

    tasas_mensuales = datos.groupby(
        "FECHA"
    )["TARGET"].mean()

    tasa_central = tasas_mensuales.median()

    distancia = (
        tasas_mensuales - tasa_central
    ).abs()

    # Los meses alejados de la mediana
    # reciben un peso menor.

    pesos_mes = 1 / (
        1 + (distancia / 0.05) ** 2
    )

    pesos_mes = pesos_mes.clip(
        lower=0.25,
        upper=1.0
    )

    pesos = datos["FECHA"].map(
        pesos_mes
    ).astype(float)

    pesos = pesos / pesos.mean()

    return pesos


print("\nPESOS TEMPORALES CON TODO EL HISTORIAL")

pesos_diagnostico = calcular_pesos_temporales(
    train_fe
)

print(
    pesos_diagnostico.groupby(
        train_fe["FECHA"]
    ).mean().round(4)
)


# %% 65. FUNCIONES DE AGREGACIÓN Y AJUSTE

perfiles_ordenados = tabla_tasas.index


def agrupar_fe(probabilidades, perfiles):

    auxiliar = pd.DataFrame({

        "ID_PERFIL": perfiles.to_numpy(),

        "PROBABILIDAD": probabilidades

    })

    return auxiliar.groupby(
        "ID_PERFIL"
    )["PROBABILIDAD"].mean().reindex(
        perfiles_ordenados
    )


def calcular_referencia(probabilidades, datos):

    auxiliar = pd.DataFrame({

        "FECHA": datos["FECHA"].to_numpy(),

        "ID_PERFIL": datos["ID_PERFIL"].to_numpy(),

        "PROBABILIDAD": probabilidades

    })

    referencia = auxiliar.groupby(

        ["ID_PERFIL", "FECHA"]

    )["PROBABILIDAD"].mean().unstack()

    return referencia.median(
        axis=1
    ).reindex(perfiles_ordenados)


def ajustar_prediccion(
    pred_ml,
    referencia_ml,
    mediana,
    alpha
):

    cambio = pred_ml - referencia_ml

    ajustada = mediana + alpha * cambio

    return ajustada.clip(0, 1)


# %% 66. FUNCIÓN PRINCIPAL DE ENTRENAMIENTO

def entrenar_y_predecir(
    indices_historicos,
    X_actual,
    perfiles_actuales,
    mediana
):

    historial = train_fe.loc[
        indices_historicos
    ]

    # Reservamos 20% de los registros históricos
    # para calcular una referencia predictiva
    # independiente del ajuste del modelo.

    estratos = (

        historial["FECHA"].astype(str)

        + "_"

        + historial["TARGET"].astype(str)

    )

    indices_fit, indices_ref = train_test_split(

        historial.index.to_numpy(),

        test_size=0.20,

        random_state=42,

        stratify=estratos.to_numpy()

    )

    X_fit = X_train_fe.loc[indices_fit]

    y_fit = y_train_fe.loc[indices_fit]

    X_ref = X_train_fe.loc[indices_ref]

    datos_ref = train_fe.loc[indices_ref]

    pesos = calcular_pesos_temporales(
        train_fe.loc[indices_fit]
    )

    configuraciones = {

        "LOGIT_FE": crear_logit_fe(),

        "CATBOOST_FE": crear_catboost_fe(),

        "CATBOOST_ROBUSTO": crear_catboost_fe()

    }

    resultados = {

        "MEDIANA": mediana

    }

    for nombre, modelo in configuraciones.items():

        print("Entrenando:", nombre)

        if nombre == "CATBOOST_ROBUSTO":

            modelo.fit(

                X_fit,

                y_fit,

                sample_weight=pesos.to_numpy()

            )

        else:

            modelo.fit(X_fit, y_fit)

        # Predicción histórica de referencia

        prob_ref = modelo.predict_proba(
            X_ref
        )[:, 1]

        referencia = calcular_referencia(
            prob_ref,
            datos_ref
        )

        # Predicción del nuevo corte

        prob_actual = modelo.predict_proba(
            X_actual
        )[:, 1]

        pred_actual = agrupar_fe(

            prob_actual,

            perfiles_actuales

        )

        # Modelo sin ajuste

        resultados[nombre] = pred_actual

        # Ajuste con intensidad de 50%

        resultados[nombre + "_AJUSTE50"] = (

            ajustar_prediccion(

                pred_actual,

                referencia,

                mediana,

                alpha=0.5

            )

        )

        # Ajuste con intensidad de 100%

        resultados[nombre + "_AJUSTE100"] = (

            ajustar_prediccion(

                pred_actual,

                referencia,

                mediana,

                alpha=1.0

            )

        )

    predicciones = pd.DataFrame(
        resultados
    ).reindex(perfiles_ordenados)

    if predicciones.isna().any().any():

        raise ValueError(
            "Existen perfiles sin predicción"
        )

    return predicciones


# %% 67. VALIDACIÓN TEMPORAL DE NUEVOS MODELOS

fechas_fe = tabla_tasas.columns

resultados_etapa4 = []

detalle_etapa4 = []

for i in range(1, len(fechas_fe)):

    fecha_val = fechas_fe[i]

    print("\n" + "=" * 60)

    print("VALIDACIÓN:", fecha_val)

    print("=" * 60)

    # Solo utilizamos meses anteriores

    idx_hist = train_fe.index[
        train_fe["FECHA"] < fecha_val
    ]

    idx_val = train_fe.index[
        train_fe["FECHA"] == fecha_val
    ]

    mediana = tabla_tasas.iloc[
        :, :i
    ].median(axis=1)

    real = tabla_tasas[fecha_val]

    predicciones_fold = entrenar_y_predecir(

        indices_historicos=idx_hist,

        X_actual=X_train_fe.loc[idx_val],

        perfiles_actuales=train_fe.loc[
            idx_val,
            "ID_PERFIL"
        ],

        mediana=mediana

    )

    for nombre in predicciones_fold.columns:

        pred = predicciones_fold[nombre]

        error = pred - real

        mae = mean_absolute_error(
            real,
            pred
        )

        resultados_etapa4.append({

            "FECHA": fecha_val,

            "MODELO": nombre,

            "MAE": mae,

            "SESGO": error.mean(),

            "MAE_CENTRADO": (
                np.abs(error - error.median()).mean()
            )

        })

        detalle = pd.DataFrame({

            "REAL": real,

            "PREDICCION": pred,

            "ERROR": error

        })

        detalle["MODELO"] = nombre

        detalle["FECHA"] = fecha_val

        detalle_etapa4.append(
            detalle.reset_index()
        )

        print(nombre, "MAE:", round(mae, 6))


# %% 68. RANKING DE NUEVOS MODELOS

resultados_etapa4 = pd.DataFrame(
    resultados_etapa4
)

detalle_etapa4 = pd.concat(
    detalle_etapa4,
    ignore_index=True
)

ranking_etapa4 = resultados_etapa4.pivot(

    index="MODELO",

    columns="FECHA",

    values="MAE"

)

ranking_etapa4["MAE_PROMEDIO"] = (

    ranking_etapa4.mean(axis=1)

)

baseline_mae = ranking_etapa4.loc[

    "MEDIANA",

    "MAE_PROMEDIO"

]

ranking_etapa4["MEJORA_PCT"] = (

    (baseline_mae - ranking_etapa4["MAE_PROMEDIO"])

    / baseline_mae

    * 100

)

ranking_etapa4 = ranking_etapa4.sort_values(

    "MAE_PROMEDIO"

)

print("\n" + "=" * 65)

print("RANKING DE MODELOS - ETAPA 4")

print("=" * 65)

print(ranking_etapa4.round(6))


# %% 69. COMPARAR MODELOS ANTERIORES Y NUEVOS

ranking_general = pd.concat([

    ranking_modelos["MAE_PROMEDIO"],

    ranking_etapa4["MAE_PROMEDIO"]

])

ranking_general = ranking_general.groupby(
    level=0
).min().sort_values()

print("\nRANKING GENERAL DEL PROYECTO")

print(ranking_general.round(6))

plt.figure(figsize=(12, 9))

ranking_general.sort_values(
    ascending=False
).plot(kind="barh")

plt.axvline(

    baseline_mae,

    color="red",

    linestyle="--",

    label="Mediana histórica"

)

plt.title("Ranking general de modelos")

plt.xlabel("MAE promedio - Menor es mejor")

plt.legend()

plt.tight_layout()

plt.show()


# %% 70. ANÁLISIS DEL SESGO TEMPORAL

tabla_sesgo = resultados_etapa4.pivot(

    index="MODELO",

    columns="FECHA",

    values="SESGO"

)

print("\nSESGO DE CADA MODELO (%)")

print((tabla_sesgo * 100).round(4))

plt.figure(figsize=(11, 9))

sns.heatmap(

    tabla_sesgo * 100,

    annot=True,

    fmt=".2f",

    cmap="RdBu_r",

    center=0

)

plt.title("Sesgo de predicción por modelo y mes")

plt.xlabel("Fecha de validación")

plt.ylabel("Modelo")

plt.tight_layout()

plt.show()


# %% 71. PREDICCIONES PARA OCTUBRE

print("\nENTRENAMIENTO FINAL PARA OCTUBRE")

mediana_final = tabla_tasas.median(axis=1)

predicciones_etapa4 = entrenar_y_predecir(

    indices_historicos=train_fe.index,

    X_actual=X_test_fe,

    perfiles_actuales=test_fe["ID_PERFIL"],

    mediana=mediana_final

)

print("\nPREDICCIONES PARA LOS 20 PERFILES")

print(predicciones_etapa4.round(6))


# %% 72. SELECCIÓN DEL MEJOR MODELO NUEVO

mejor_etapa4 = ranking_etapa4.index[0]

print("\nMEJOR MODELO ETAPA 4:")

print(mejor_etapa4)

print("\nMAE PROMEDIO:")

print(

    ranking_etapa4.loc[

        mejor_etapa4,

        "MAE_PROMEDIO"

    ]

)

print("\nMEJORA FRENTE A MEDIANA:")

print(

    ranking_etapa4.loc[

        mejor_etapa4,

        "MEJORA_PCT"

    ],

    "%"

)


# %% 73. GENERACIÓN DE SUBMISSIONS

carpeta_etapa4 = Path.cwd() / "submissions_etapa4"

carpeta_etapa4.mkdir(

    parents=True,

    exist_ok=True

)

for nombre in predicciones_etapa4.columns:

    archivo = submission.copy()

    archivo["TASA_ESTIMADA"] = (

        archivo["ID_PERFIL"]

        .map(predicciones_etapa4[nombre])

    )

    assert len(archivo) == 20

    assert archivo["ID_PERFIL"].is_unique

    assert archivo["TASA_ESTIMADA"].notna().all()

    assert archivo["TASA_ESTIMADA"].between(0, 1).all()

    archivo.to_csv(

        carpeta_etapa4 /

        f"submission_{nombre.lower()}.csv",

        index=False,

        float_format="%.6f"

    )


# %% 74. GUARDAR RESULTADOS

ranking_etapa4.to_csv(

    carpeta_etapa4 / "ranking_etapa4.csv"

)

ranking_general.to_csv(

    carpeta_etapa4 / "ranking_general.csv"

)

resultados_etapa4.to_csv(

    carpeta_etapa4 / "metricas_etapa4.csv",

    index=False

)

detalle_etapa4.to_csv(

    carpeta_etapa4 / "detalle_etapa4.csv",

    index=False

)

predicciones_etapa4.to_csv(

    carpeta_etapa4 / "predicciones_etapa4.csv"

)

diagnostico_modelos.to_csv(

    carpeta_etapa4 / "diagnostico_sesgo.csv",

    index=False

)

print("\nARCHIVOS GUARDADOS EN:")

print(carpeta_etapa4)

print("\n" + "=" * 60)

print("ETAPA 4 COMPLETADA")

print("=" * 60)



# =====================================================
# ETAPA 5: OPTIMIZACION ESTADISTICA Y TEMPORAL
# DATA LEAGUE 2026 - RETO 2
# =====================================================

# %% 75. IMPORTACION DE LIBRERIAS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import mean_absolute_error


# %% 76. CONFIGURACION GENERAL

perfiles = tabla_tasas.index

fechas = tabla_tasas.columns

baseline_mae = 0.0438940012105738

mejor_mae_anterior = 0.042970034534951206

print("\nREFERENCIAS DEL PROYECTO")

print("Mediana:", baseline_mae)

print("CatBoost robusto ajustado:", mejor_mae_anterior)


# %% 77. FUNCION DE TENDENCIA ROBUSTA

def tendencia_robusta(historial):

    mediana = historial.median(axis=1)

    n_meses = historial.shape[1]

    # Con menos de tres meses no estimamos tendencia

    if n_meses < 3:

        return mediana

    valores = historial.to_numpy(dtype=float)

    pendientes = []

    # Pendientes entre todos los pares de meses

    for i in range(n_meses):

        for j in range(i + 1, n_meses):

            pendiente = (

                (valores[:, j] - valores[:, i])

                / (j - i)

            )

            pendientes.append(pendiente)

    pendiente_robusta = np.median(

        np.column_stack(pendientes),

        axis=1

    )

    # Intercepto robusto

    tiempo = np.arange(n_meses)

    intercepto = np.median(

        valores

        - pendiente_robusta[:, None] * tiempo,

        axis=1

    )

    pronostico = (

        intercepto

        + pendiente_robusta * n_meses

    )

    return pd.Series(

        pronostico,

        index=historial.index

    ).clip(0, 1)


# %% 78. RECUPERAR PREDICCIONES DE VALIDACION

def obtener_predicciones_fold(fecha):

    datos = detalle_etapa4.loc[

        detalle_etapa4["FECHA"] == fecha

    ]

    predicciones = datos.pivot(

        index="ID_PERFIL",

        columns="MODELO",

        values="PREDICCION"

    )

    return predicciones.reindex(perfiles)


# %% 79. FUNCION DE MODELOS HIBRIDOS

def crear_modelos_etapa5(historial, pred_ml):

    mediana = historial.median(axis=1)

    ultima = historial.iloc[:, -1]

    # Ajuste debido al comportamiento reciente

    cambio_temporal = ultima - mediana

    # Recuperar los cambios de composicion
    # a partir de los ajustes anteriores

    delta_cat_robusto = (

        pred_ml["CATBOOST_ROBUSTO_AJUSTE50"]

        - mediana

    ) * 2

    delta_cat_fe = (

        pred_ml["CATBOOST_FE_AJUSTE50"]

        - mediana

    ) * 2

    delta_logit = (

        pred_ml["LOGIT_FE_AJUSTE50"]

        - mediana

    ) * 2

    # Ensemble de cambios predictivos

    delta_ensemble = (

        0.50 * delta_cat_robusto

        + 0.30 * delta_cat_fe

        + 0.20 * delta_logit

    )

    tendencia = tendencia_robusta(historial)

    modelos = {

        "MEDIANA":

            mediana,

        "CATBOOST_ROBUSTO_AJUSTE50":

            pred_ml["CATBOOST_ROBUSTO_AJUSTE50"],

        "CATBOOST_FE_AJUSTE50":

            pred_ml["CATBOOST_FE_AJUSTE50"],

        "LOGIT_FE_AJUSTE50":

            pred_ml["LOGIT_FE_AJUSTE50"],

        "MEDIANA_RECIENTE25":

            mediana + 0.25 * cambio_temporal,

        "MEDIANA_RECIENTE50":

            mediana + 0.50 * cambio_temporal,

        "TENDENCIA_ROBUSTA50":

            0.50 * mediana + 0.50 * tendencia,

        "CAT_ROBUSTO_AJUSTE25":

            mediana + 0.25 * delta_cat_robusto,

        "CAT_ROBUSTO_AJUSTE75":

            mediana + 0.75 * delta_cat_robusto,

        "CAT_ROBUSTO_AJUSTE100":

            pred_ml["CATBOOST_ROBUSTO_AJUSTE100"],

        "ENSEMBLE_AJUSTE25":

            mediana + 0.25 * delta_ensemble,

        "ENSEMBLE_AJUSTE50":

            mediana + 0.50 * delta_ensemble,

        "ENSEMBLE_AJUSTE75":

            mediana + 0.75 * delta_ensemble,

        "HIBRIDO_RECIENTE25":

            mediana

            + 0.50 * delta_cat_robusto

            + 0.25 * cambio_temporal,

        "HIBRIDO_RECIENTE50":

            mediana

            + 0.50 * delta_cat_robusto

            + 0.50 * cambio_temporal,

        "HIBRIDO_ENSEMBLE":

            mediana

            + 0.50 * delta_ensemble

            + 0.25 * cambio_temporal,

        "HIBRIDO_TENDENCIA":

            mediana

            + 0.50 * delta_cat_robusto

            + 0.25 * (tendencia - mediana)

    }

    predicciones = pd.DataFrame(

        modelos

    ).reindex(perfiles).clip(0, 1)

    assert predicciones.notna().all().all()

    return predicciones


# %% 80. VALIDACION TEMPORAL

resultados_etapa5 = []

detalle_etapa5 = []

for i in range(1, len(fechas)):

    fecha_val = fechas[i]

    print("\n" + "=" * 60)

    print("VALIDACION:", fecha_val)

    print("=" * 60)

    # Solo meses anteriores a la validacion

    historial = tabla_tasas.iloc[:, :i]

    real = tabla_tasas.iloc[:, i]

    pred_ml = obtener_predicciones_fold(

        fecha_val

    )

    predicciones_fold = crear_modelos_etapa5(

        historial,

        pred_ml

    )

    for nombre in predicciones_fold.columns:

        pred = predicciones_fold[nombre]

        error = pred - real

        mae = mean_absolute_error(

            real,

            pred

        )

        resultados_etapa5.append({

            "FECHA": fecha_val,

            "MODELO": nombre,

            "MAE": mae,

            "SESGO": error.mean(),

            "ERROR_MAXIMO": error.abs().max()

        })

        detalle = pd.DataFrame({

            "REAL": real,

            "PREDICCION": pred,

            "ERROR": error,

            "ERROR_ABSOLUTO": error.abs()

        })

        detalle["FECHA"] = fecha_val

        detalle["MODELO"] = nombre

        detalle_etapa5.append(

            detalle.reset_index()

        )

        print(nombre, "MAE:", round(mae, 6))


resultados_etapa5 = pd.DataFrame(

    resultados_etapa5

)

detalle_etapa5 = pd.concat(

    detalle_etapa5,

    ignore_index=True

)


# %% 81. RANKING DE LA QUINTA ETAPA

ranking_etapa5 = resultados_etapa5.pivot(

    index="MODELO",

    columns="FECHA",

    values="MAE"

)

columnas_fechas = ranking_etapa5.columns.tolist()

ranking_etapa5["MAE_PROMEDIO"] = (

    ranking_etapa5[columnas_fechas].mean(axis=1)

)

ranking_etapa5["MAE_MEDIANO"] = (

    ranking_etapa5[columnas_fechas].median(axis=1)

)

ranking_etapa5["MAE_PEOR_MES"] = (

    ranking_etapa5[columnas_fechas].max(axis=1)

)

ranking_etapa5["MEJORA_VS_BASELINE_PCT"] = (

    (

        baseline_mae

        - ranking_etapa5["MAE_PROMEDIO"]

    )

    / baseline_mae

    * 100

)

ranking_etapa5 = ranking_etapa5.sort_values(

    "MAE_PROMEDIO"

)

print("\nRANKING ETAPA 5")

print(ranking_etapa5.round(6))


# %% 82. SENSIBILIDAD AL CORTE DE JULIO

# Analisis complementario.
# Julio NO se elimina de la evaluacion principal.

fechas_sin_julio = [

    fecha for fecha in columnas_fechas

    if pd.Timestamp(fecha).month != 7

]

ranking_etapa5["MAE_SIN_JULIO"] = (

    ranking_etapa5[fechas_sin_julio].mean(axis=1)

)

print("\nANALISIS DE SENSIBILIDAD")

print(

    ranking_etapa5[

        [

            "MAE_PROMEDIO",

            "MAE_MEDIANO",

            "MAE_PEOR_MES",

            "MAE_SIN_JULIO"

        ]

    ].round(6)

)


# %% 83. COMPARACION GRAFICA

plt.figure(figsize=(12, 9))

ranking_etapa5["MAE_PROMEDIO"].sort_values(

    ascending=False

).plot(kind="barh")

plt.axvline(

    baseline_mae,

    color="red",

    linestyle="--",

    label="Mediana"

)

plt.axvline(

    mejor_mae_anterior,

    color="green",

    linestyle="--",

    label="Mejor modelo etapa 4"

)

plt.title("Ranking de modelos - Etapa 5")

plt.xlabel("MAE promedio")

plt.legend()

plt.tight_layout()

plt.show()


# %% 84. MAPA DE ERRORES POR MODELO Y MES

tabla_error = resultados_etapa5.pivot(

    index="MODELO",

    columns="FECHA",

    values="MAE"

)

tabla_error = tabla_error.reindex(

    ranking_etapa5.index

)

plt.figure(figsize=(10, 12))

sns.heatmap(

    tabla_error * 100,

    annot=True,

    fmt=".3f",

    cmap="RdYlGn_r"

)

plt.title("MAE por modelo y mes (pp)")

plt.xlabel("Fecha de corte")

plt.ylabel("Modelo")

plt.tight_layout()

plt.show()


# %% 85. PREDICCIONES PARA OCTUBRE

predicciones_etapa5 = crear_modelos_etapa5(

    tabla_tasas,

    predicciones_etapa4

)

print("\nPREDICCIONES PARA OCTUBRE")

print(predicciones_etapa5.round(6))


# %% 86. RESUMEN DE LOS MODELOS FINALISTAS

mejores_modelos = (

    ranking_etapa5.head(5).index.tolist()

)

# Cantidad de registros por perfil en septiembre

pesos_perfiles = (

    test_perfiles["ID_PERFIL"]

    .value_counts(normalize=True)

    .reindex(perfiles)

)

resumen_finalistas = pd.DataFrame({

    "MAE_VALIDACION":

        ranking_etapa5["MAE_PROMEDIO"],

    "TASA_MEDIA_PERFILES":

        predicciones_etapa5.mean(axis=0),

    "TASA_TOTAL_CARTERA":

        predicciones_etapa5.mul(

            pesos_perfiles,

            axis=0

        ).sum(axis=0),

    "DIFERENCIA_MEDIA_VS_MEDIANA":

        predicciones_etapa5.sub(

            predicciones_etapa5["MEDIANA"],

            axis=0

        ).abs().mean(axis=0)

})

resumen_finalistas = resumen_finalistas.sort_values(

    "MAE_VALIDACION"

)

print("\nRESUMEN DE MODELOS FINALISTAS")

print(resumen_finalistas.round(6))


# %% 87. COMPARACION DE MEJORES PREDICCIONES

comparacion_mejores = predicciones_etapa5[

    mejores_modelos

]

print("\nTOP 5 MODELOS")

print(comparacion_mejores.round(6))

comparacion_mejores.plot(

    kind="bar",

    figsize=(18, 7)

)

plt.title("Comparacion de los mejores modelos")

plt.xlabel("Perfil")

plt.ylabel("Tasa estimada")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


# %% 88. ANALISIS DE INCERTIDUMBRE ENTRE MODELOS

incertidumbre = pd.DataFrame({

    "MINIMO":

        comparacion_mejores.min(axis=1),

    "MAXIMO":

        comparacion_mejores.max(axis=1),

    "MEDIA":

        comparacion_mejores.mean(axis=1),

    "DESVIACION":

        comparacion_mejores.std(axis=1)

})

incertidumbre["RANGO"] = (

    incertidumbre["MAXIMO"]

    - incertidumbre["MINIMO"]

)

incertidumbre = incertidumbre.sort_values(

    "RANGO",

    ascending=False

)

print("\nDISCREPANCIA ENTRE MODELOS")

print(incertidumbre.round(6))

plt.figure(figsize=(12, 7))

incertidumbre["RANGO"].sort_values().plot(

    kind="barh"

)

plt.title("Discrepancia entre modelos por perfil")

plt.xlabel("Diferencia maxima en tasas estimadas")

plt.tight_layout()

plt.show()


# %% 89. GENERACION DE SUBMISSIONS

carpeta_etapa5 = (

    Path.cwd() / "submissions_etapa5"

)

carpeta_etapa5.mkdir(

    parents=True,

    exist_ok=True

)

for nombre in predicciones_etapa5.columns:

    archivo = submission.copy()

    archivo["TASA_ESTIMADA"] = (

        archivo["ID_PERFIL"].map(

            predicciones_etapa5[nombre]

        )

    )

    assert len(archivo) == 20

    assert archivo["ID_PERFIL"].is_unique

    assert archivo["TASA_ESTIMADA"].notna().all()

    assert archivo["TASA_ESTIMADA"].between(

        0, 1

    ).all()

    archivo.to_csv(

        carpeta_etapa5

        / f"submission_{nombre.lower()}.csv",

        index=False,

        float_format="%.6f"

    )


# %% 90. GUARDAR RESULTADOS

ranking_etapa5.to_csv(

    carpeta_etapa5 / "ranking_etapa5.csv"

)

detalle_etapa5.to_csv(

    carpeta_etapa5 / "detalle_etapa5.csv",

    index=False

)

predicciones_etapa5.to_csv(

    carpeta_etapa5 / "predicciones_etapa5.csv"

)

resumen_finalistas.to_csv(

    carpeta_etapa5 / "resumen_finalistas.csv"

)

incertidumbre.to_csv(

    carpeta_etapa5 / "incertidumbre_perfiles.csv"

)


# %% 91. RESULTADO FINAL

mejor_etapa5 = ranking_etapa5.index[0]

mae_etapa5 = ranking_etapa5.loc[

    mejor_etapa5,

    "MAE_PROMEDIO"

]

mejora_baseline = (

    (baseline_mae - mae_etapa5)

    / baseline_mae

    * 100

)

mejora_etapa4 = (

    (mejor_mae_anterior - mae_etapa5)

    / mejor_mae_anterior

    * 100

)

print("\n" + "=" * 60)

print("MEJOR MODELO ETAPA 5")

print("=" * 60)

print("Modelo:", mejor_etapa5)

print("MAE:", round(mae_etapa5, 8))

print(

    "Mejora frente al baseline:",

    round(mejora_baseline, 4),

    "%"

)

print(

    "Mejora frente a etapa 4:",

    round(mejora_etapa4, 4),

    "%"

)

print("\nARCHIVOS GUARDADOS EN:")

print(carpeta_etapa5)

print("\nETAPA 5 COMPLETADA")



# =====================================================
# ETAPA 6: MODELOS ESTRUCTURALES Y ESTADISTICA ROBUSTA
# DATA LEAGUE 2026 - RETO 2
# =====================================================

# %% 92. IMPORTACION DE LIBRERIAS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import mean_absolute_error


# %% 93. CONFIGURACION GENERAL

tasas6 = tabla_tasas.sort_index(axis=1).copy()

clientes6 = tabla_clientes.reindex(
    index=tasas6.index,
    columns=tasas6.columns
)

fechas6 = tasas6.columns

perfiles6 = tasas6.index

assert tasas6.shape[0] == 20
assert tasas6.notna().all().all()
assert clientes6.notna().all().all()

baseline6 = 0.0438940012105738

mejor_anterior6 = 0.042970034534951206


# %% 94. IDENTIFICACION DE GRUPOS ESTRUCTURALES

perfiles_sow100 = [
    "P05",
    "P10",
    "P15",
    "P20"
]

grupos6 = pd.Series(
    np.where(
        perfiles6.isin(perfiles_sow100),
        "SOW_100",
        "SOW_MENOR_100"
    ),
    index=perfiles6
)

print("\nGRUPOS ESTRUCTURALES")

print(grupos6)


# %% 95. EVOLUCION DE LA DEMANDA POR GRUPO

tasas_grupos6 = pd.DataFrame({

    "SOW_100":

        tasas6.loc[
            grupos6 == "SOW_100"
        ].mean(axis=0),

    "SOW_MENOR_100":

        tasas6.loc[
            grupos6 == "SOW_MENOR_100"
        ].mean(axis=0)

})

print("\nTASAS PROMEDIO POR GRUPO (%)")

print((tasas_grupos6 * 100).round(4))

print("\nVARIACIONES MENSUALES (PP)")

print(
    (tasas_grupos6.diff() * 100).round(4)
)

tasas_grupos6.mul(100).plot(
    figsize=(11, 6),
    marker="o",
    linewidth=2
)

plt.title("Demanda crediticia por grupo estructural")
plt.xlabel("Fecha de corte")
plt.ylabel("Tasa promedio de desembolso (%)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# %% 96. IDENTIFICACION ROBUSTA DE MESES EXTRAORDINARIOS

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


meses_normales6 = detectar_meses_normales(tasas6)

print("\nMESES CLASIFICADOS COMO NORMALES")

print(meses_normales6)

print("\nMESES EXTRAORDINARIOS")

print(
    fechas6.difference(meses_normales6)
)


# %% 97. FUNCIONES LOGIT E INVERSA

def logit_seguro(p):

    p = p.clip(
        lower=1e-6,
        upper=1 - 1e-6
    )

    return np.log(p / (1 - p))


def inversa_logit(z):

    z = np.clip(z, -35, 35)

    return 1 / (1 + np.exp(-z))


# %% 98. MODELO ESTRUCTURAL ROBUSTO

def modelo_estructural(
    historial,
    grupos,
    usar_meses_normales=False
):

    # Transformar tasas a log-odds

    log_odds = logit_seguro(historial)

    resultado = pd.Series(
        index=historial.index,
        dtype=float
    )

    if usar_meses_normales:

        meses_nivel = detectar_meses_normales(
            historial
        )

    else:

        meses_nivel = historial.columns

    for grupo in grupos.unique():

        ids = grupos[
            grupos == grupo
        ].index

        datos_grupo = log_odds.loc[ids]

        # Nivel temporal de cada grupo

        nivel_mensual = datos_grupo.median(
            axis=0
        )

        # Diferencias estructurales de los perfiles

        residuos = datos_grupo.sub(
            nivel_mensual,
            axis=1
        )

        estructura = residuos.median(
            axis=1
        )

        # Pronostico robusto del nivel temporal

        if usar_meses_normales:

            nivel_futuro = nivel_mensual.loc[
                meses_nivel
            ].mean()

        else:

            nivel_futuro = nivel_mensual.median()

        # Reconstruccion de las probabilidades

        resultado.loc[ids] = inversa_logit(

            estructura + nivel_futuro

        )

    return resultado.clip(0, 1)


# %% 99. MODELOS ESTADISTICOS ALTERNATIVOS

def modelos_etapa6(historial, cantidades):

    mediana = historial.median(axis=1)

    meses_normales = detectar_meses_normales(
        historial
    )

    historial_normal = historial.loc[
        :, meses_normales
    ]

    cantidades_normal = cantidades.loc[
        :, meses_normales
    ]

    # 1. Promedio de meses normales

    promedio_robusto = historial_normal.mean(
        axis=1
    )

    # 2. Promedio ponderado por registros

    promedio_ponderado = (

        historial_normal.mul(
            cantidades_normal
        ).sum(axis=1)

        / cantidades_normal.sum(axis=1)

    )

    # 3. Promedio robusto con mayor peso reciente

    pesos_recientes = pd.Series(

        np.arange(
            1,
            historial_normal.shape[1] + 1
        ),

        index=historial_normal.columns

    )

    promedio_reciente = (

        historial_normal.mul(

            pesos_recientes,
            axis=1

        ).sum(axis=1)

        / pesos_recientes.sum()

    )

    # Grupo unico para los 20 perfiles

    grupo_unico = pd.Series(
        "TODOS",
        index=historial.index
    )

    # 4. Modelo estructural global

    estructural_global = modelo_estructural(

        historial,

        grupo_unico,

        usar_meses_normales=False

    )

    # 5. Modelo estructural por SOW

    estructural_sow = modelo_estructural(

        historial,

        grupos6,

        usar_meses_normales=False

    )

    # 6. Modelo estructural por SOW
    # con nivel temporal de meses normales

    estructural_sow_robusto = modelo_estructural(

        historial,

        grupos6,

        usar_meses_normales=True

    )

    # 7. Combinaciones conservadoras

    predicciones = pd.DataFrame({

        "MEDIANA":

            mediana,

        "PROMEDIO_ROBUSTO":

            promedio_robusto,

        "PONDERADO_REGISTROS":

            promedio_ponderado,

        "ROBUSTO_RECIENTE":

            promedio_reciente,

        "ESTRUCTURAL_GLOBAL":

            estructural_global,

        "ESTRUCTURAL_SOW":

            estructural_sow,

        "ESTRUCTURAL_SOW_ROBUSTO":

            estructural_sow_robusto,

        "MEDIANA_ESTRUCTURAL":

            0.5 * mediana
            + 0.5 * estructural_sow,

        "MEDIANA_ROBUSTA":

            0.5 * mediana
            + 0.5 * promedio_robusto

    })

    return predicciones.clip(0, 1)


# %% 100. INCORPORAR MEJOR MODELO ANTERIOR

def incorporar_catboost6(
    predicciones,
    pred_catboost
):

    predicciones = predicciones.copy()

    predicciones["CATBOOST_ROBUSTO_AJUSTE50"] = (

        pred_catboost.reindex(
            predicciones.index
        )

    )

    predicciones["ESTRUCTURAL_CATBOOST"] = (

        0.5 * predicciones["ESTRUCTURAL_SOW"]

        + 0.5 * predicciones[
            "CATBOOST_ROBUSTO_AJUSTE50"
        ]

    )

    predicciones["ROBUSTO_CATBOOST"] = (

        0.5 * predicciones["PROMEDIO_ROBUSTO"]

        + 0.5 * predicciones[
            "CATBOOST_ROBUSTO_AJUSTE50"
        ]

    )

    assert predicciones.notna().all().all()

    return predicciones.clip(0, 1)


# %% 101. VALIDACION TEMPORAL

resultados6 = []

detalles6 = []

for i in range(1, len(fechas6)):

    fecha_val = fechas6[i]

    historial = tasas6.iloc[:, :i]

    cantidades = clientes6.iloc[:, :i]

    real = tasas6.iloc[:, i]

    predicciones_fold = modelos_etapa6(

        historial,

        cantidades

    )

    # Recuperar predicciones de CatBoost
    # previamente obtenidas fuera de muestra.

    cat_fold = detalle_etapa4.loc[

        (
            detalle_etapa4["FECHA"]
            == fecha_val
        )

        &

        (
            detalle_etapa4["MODELO"]
            == "CATBOOST_ROBUSTO_AJUSTE50"
        )

    ].set_index(
        "ID_PERFIL"
    )["PREDICCION"]

    assert cat_fold.index.is_unique

    assert len(cat_fold) == 20

    predicciones_fold = incorporar_catboost6(

        predicciones_fold,

        cat_fold

    )

    print("\n" + "=" * 60)

    print("VALIDACION:", fecha_val)

    print("Meses normales:")

    print(
        detectar_meses_normales(historial)
    )

    for nombre in predicciones_fold.columns:

        pred = predicciones_fold[nombre]

        error = pred - real

        mae = mean_absolute_error(
            real,
            pred
        )

        resultados6.append({

            "FECHA": fecha_val,

            "MODELO": nombre,

            "MAE": mae,

            "SESGO": error.mean(),

            "MAE_SOW100":

                error.loc[
                    grupos6 == "SOW_100"
                ].abs().mean(),

            "MAE_SOW_MENOR100":

                error.loc[
                    grupos6 == "SOW_MENOR_100"
                ].abs().mean()

        })

        detalle = pd.DataFrame({

            "REAL": real,

            "PREDICCION": pred,

            "ERROR": error,

            "GRUPO_SOW": grupos6

        })

        detalle["FECHA"] = fecha_val

        detalle["MODELO"] = nombre

        detalles6.append(
            detalle.reset_index()
        )

        print(
            nombre,
            "MAE:",
            round(mae, 6)
        )


resultados6 = pd.DataFrame(resultados6)

detalles6 = pd.concat(
    detalles6,
    ignore_index=True
)


# %% 102. RANKING DE MODELOS

ranking6 = resultados6.pivot(

    index="MODELO",

    columns="FECHA",

    values="MAE"

)

columnas_meses6 = ranking6.columns.tolist()

ranking6["MAE_PROMEDIO"] = (

    ranking6[columnas_meses6].mean(axis=1)

)

ranking6["MAE_MEDIANO"] = (

    ranking6[columnas_meses6].median(axis=1)

)

ranking6["MAE_PEOR_MES"] = (

    ranking6[columnas_meses6].max(axis=1)

)

meses_sin_julio6 = [

    fecha

    for fecha in columnas_meses6

    if pd.Timestamp(fecha).month != 7

]

ranking6["MAE_SIN_JULIO"] = (

    ranking6[meses_sin_julio6].mean(axis=1)

)

ranking6["MEJORA_BASELINE_PCT"] = (

    (
        baseline6
        - ranking6["MAE_PROMEDIO"]
    )

    / baseline6

    * 100

)

ranking6 = ranking6.sort_values(

    "MAE_PROMEDIO"

)

print("\nRANKING ETAPA 6")

print(ranking6.round(6))


# %% 103. EVALUACION SEGUN GRUPOS SOW

ranking_grupos6 = resultados6.groupby(

    "MODELO"

).agg(

    MAE_SOW100=(
        "MAE_SOW100",
        "mean"
    ),

    MAE_SOW_MENOR100=(
        "MAE_SOW_MENOR100",
        "mean"
    ),

    SESGO_PROMEDIO=(
        "SESGO",
        "mean"
    )

)

ranking_grupos6 = ranking_grupos6.reindex(
    ranking6.index
)

print("\nRENDIMIENTO POR GRUPO ESTRUCTURAL")

print(ranking_grupos6.round(6))

plt.figure(figsize=(12, 8))

sns.heatmap(

    ranking_grupos6[
        [
            "MAE_SOW100",
            "MAE_SOW_MENOR100"
        ]
    ] * 100,

    annot=True,

    fmt=".3f",

    cmap="RdYlGn_r"

)

plt.title("Error por grupo estructural (pp)")
plt.tight_layout()
plt.show()


# %% 104. COMPARACION GRAFICA

plt.figure(figsize=(12, 8))

ranking6["MAE_PROMEDIO"].sort_values(

    ascending=False

).plot(kind="barh")

plt.axvline(

    baseline6,

    color="red",

    linestyle="--",

    label="Mediana"

)

plt.axvline(

    mejor_anterior6,

    color="green",

    linestyle="--",

    label="Mejor modelo anterior"

)

plt.title("Modelos estructurales - Etapa 6")

plt.xlabel("MAE promedio")

plt.legend()

plt.tight_layout()

plt.show()


# %% 105. PREDICCIONES PARA OCTUBRE

predicciones6 = modelos_etapa6(

    tasas6,

    clientes6

)

predicciones6 = incorporar_catboost6(

    predicciones6,

    predicciones_etapa4[
        "CATBOOST_ROBUSTO_AJUSTE50"
    ]

)

print("\nPREDICCIONES ETAPA 6")

print(predicciones6.round(6))


# %% 106. ESTIMACION DE DEMANDA TOTAL

pesos6 = test_perfiles[
    "ID_PERFIL"
].value_counts(
    normalize=True
).reindex(perfiles6)

assert pesos6.notna().all()

resumen6 = pd.DataFrame({

    "MAE_VALIDACION":

        ranking6["MAE_PROMEDIO"],

    "TASA_MEDIA_PERFILES":

        predicciones6.mean(axis=0),

    "TASA_TOTAL_CARTERA":

        predicciones6.mul(
            pesos6,
            axis=0
        ).sum(axis=0),

    "DIFERENCIA_VS_MEDIANA":

        predicciones6.sub(

            predicciones6["MEDIANA"],

            axis=0

        ).abs().mean(axis=0)

})

resumen6["CREDITOS_ESPERADOS"] = (

    resumen6["TASA_TOTAL_CARTERA"]

    * len(test_perfiles)

).round().astype(int)

resumen6 = resumen6.sort_values(

    "MAE_VALIDACION"

)

print("\nRESUMEN DE MODELOS ETAPA 6")

print(resumen6.round(6))


# %% 107. ANALISIS DE ESCENARIOS DE DEMANDA

# Estos escenarios son diagnosticos de incertidumbre,
# no se seleccionan mediante el score publico.

pred_base6 = predicciones6["MEDIANA"]

escenarios6 = pd.DataFrame({

    "DEMANDA_BAJA":

        inversa_logit(
            logit_seguro(pred_base6) - 0.10
        ),

    "DEMANDA_CENTRAL":

        pred_base6,

    "DEMANDA_ALTA":

        inversa_logit(
            logit_seguro(pred_base6) + 0.10
        )

})

resumen_escenarios6 = pd.DataFrame({

    "TASA_MEDIA_PERFILES":

        escenarios6.mean(axis=0),

    "TASA_TOTAL_CARTERA":

        escenarios6.mul(

            pesos6,

            axis=0

        ).sum(axis=0)

})

print("\nESCENARIOS DE DEMANDA")

print(resumen_escenarios6.round(6))

# Comparacion por perfil

escenarios6.plot(

    kind="bar",

    figsize=(17, 7)

)

plt.title("Sensibilidad ante cambios de demanda")

plt.ylabel("Tasa estimada")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


# %% 108. COMPARACION DE RESULTADOS EN KAGGLE

# Scores publicos comunicados por el equipo.
# Solo se muestran para seguimiento.
# No se utilizan para ajustar los modelos.

resultados_kaggle6 = pd.DataFrame({

    "MODELO": [

        "MEDIANA",

        "CATBOOST_ROBUSTO_AJUSTE50",

        "ENSEMBLE_AJUSTE75"

    ],

    "MAE_LOCAL": [

        0.043894,

        0.042970,

        0.042989

    ],

    "MAE_PUBLICO": [

        0.010833,

        0.011641,

        0.012147

    ]

})

resultados_kaggle6 = resultados_kaggle6.sort_values(

    "MAE_PUBLICO"

)

print("\nRESULTADOS REALES EN KAGGLE")

print(resultados_kaggle6)


# %% 109. GENERAR ARCHIVOS DE ENVIO

carpeta6 = Path.cwd() / "submissions_etapa6"

carpeta6.mkdir(

    parents=True,

    exist_ok=True

)

for nombre in predicciones6.columns:

    archivo = submission[
        ["ID_PERFIL"]
    ].copy()

    archivo["TASA_ESTIMADA"] = (

        archivo["ID_PERFIL"].map(

            predicciones6[nombre]

        )

    )

    assert len(archivo) == 20

    assert archivo["ID_PERFIL"].is_unique

    assert archivo["TASA_ESTIMADA"].notna().all()

    assert archivo["TASA_ESTIMADA"].between(

        0, 1

    ).all()

    archivo.to_csv(

        carpeta6

        / f"submission_{nombre.lower()}.csv",

        index=False,

        float_format="%.6f"

    )


# %% 110. GUARDAR RESULTADOS

ranking6.to_csv(

    carpeta6 / "ranking_etapa6.csv"

)

ranking_grupos6.to_csv(

    carpeta6 / "ranking_grupos_sow.csv"

)

predicciones6.to_csv(

    carpeta6 / "predicciones_etapa6.csv"

)

resumen6.to_csv(

    carpeta6 / "resumen_etapa6.csv"

)

detalles6.to_csv(

    carpeta6 / "detalle_validacion_etapa6.csv",

    index=False

)

resultados_kaggle6.to_csv(

    carpeta6 / "resultados_kaggle.csv",

    index=False

)

resumen_escenarios6.to_csv(

    carpeta6 / "escenarios_demanda.csv"

)


# %% 111. RESULTADO FINAL

mejor_modelo6 = ranking6.index[0]

mejor_mae6 = ranking6.loc[

    mejor_modelo6,

    "MAE_PROMEDIO"

]

print("\n" + "=" * 60)

print("MEJOR MODELO ETAPA 6")

print("=" * 60)

print("MODELO:", mejor_modelo6)

print("MAE:", round(mejor_mae6, 8))

print(

    "MEJORA FRENTE AL BASELINE:",

    round(

        (
            baseline6 - mejor_mae6
        )

        / baseline6 * 100,

        4

    ),

    "%"

)

print(

    "MEJORA FRENTE A ETAPA 5:",

    round(

        (
            mejor_anterior6 - mejor_mae6
        )

        / mejor_anterior6 * 100,

        4

    ),

    "%"

)

print("\nARCHIVOS GUARDADOS EN:")

print(carpeta6)

print("\nETAPA 6 COMPLETADA")



# =====================================================
# ETAPA 7: EFECTOS TEMPORALES EXPLICITOS
# ESTANDARIZACION Y ROBUSTEZ DEL RANKING PRIVADO
# DATA LEAGUE 2026 - RETO 2
# =====================================================

# %% 112. IMPORTACION DE LIBRERIAS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from itertools import combinations

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from catboost import CatBoostClassifier


# %% 113. CONFIGURACION GENERAL

tasas7 = tabla_tasas.sort_index(axis=1).copy()

fechas7 = tasas7.columns

perfiles7 = tasas7.index

baseline7 = 0.0438940012105738

mejor_anterior7 = 0.042970034534951206

X_base7 = X_train_fe.copy()

X_prueba7 = X_test_fe.copy()

y7 = train_fe["TARGET"].astype(int)

assert X_base7.index.equals(train_fe.index)

assert X_prueba7.index.equals(test_fe.index)

assert len(perfiles7) == 20

assert tasas7.notna().all().all()

print("\nCONFIGURACION ETAPA 7")

print("Variables originales:", X_base7.shape[1])

print("Registros train:", len(X_base7))

print("Registros test:", len(X_prueba7))


# %% 114. CREAR VARIABLES TEMPORALES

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


X_temporal7 = incorporar_efectos7(

    X_base7,

    train_fe["FECHA"]

)

categoricas7 = [

    c for c in X_temporal7.columns

    if c not in numericas_fe

]

numericas7 = [

    c for c in X_temporal7.columns

    if c not in categoricas7

]

print("\nVARIABLES TEMPORALES INCORPORADAS")

print(

    X_temporal7[

        [

            "REGIMEN_MES",

            "REGIMEN_SOW"

        ]

    ].value_counts()

)

print("\nCantidad total de variables:")

print(X_temporal7.shape[1])


# %% 115. MODELO LOGIT CON EFECTOS TEMPORALES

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


# %% 116. CATBOOST CON EFECTOS TEMPORALES

def crear_catboost7():

    modelo = CatBoostClassifier(

        iterations=500,

        depth=6,

        learning_rate=0.04,

        l2_leaf_reg=8,

        loss_function="Logloss",

        cat_features=categoricas7,

        random_seed=42,

        thread_count=4,

        allow_writing_files=False,

        verbose=False

    )

    return modelo


# %% 117. FUNCION DE AGREGACION POR PERFIL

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


# %% 118. PREDICCIONES BAJO ESCENARIOS HISTORICOS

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


# %% 119. RECUPERAR MODELO GANADOR ANTERIOR

def recuperar_catboost7(fecha):

    datos = detalle_etapa4.loc[

        (

            detalle_etapa4["FECHA"] == fecha

        )

        &

        (

            detalle_etapa4["MODELO"]

            == "CATBOOST_ROBUSTO_AJUSTE50"

        )

    ]

    prediccion = datos.set_index(

        "ID_PERFIL"

    )["PREDICCION"].reindex(perfiles7)

    assert prediccion.notna().all()

    return prediccion


# %% 120. FUNCION DE ENTRENAMIENTO Y PREDICCION

def entrenar_modelos7(

    indices_train,

    X_actual,

    perfiles_actuales,

    historial,

    catboost_anterior

):

    X_hist = X_temporal7.loc[indices_train]

    y_hist = y7.loc[indices_train]

    modelos = {

        "LOGIT_TEMPORAL": crear_logit7(),

        "CATBOOST_TEMPORAL": crear_catboost7()

    }

    mediana = historial.median(axis=1)

    predicciones = {

        "MEDIANA": mediana,

        "CATBOOST_ROBUSTO_AJUSTE50":

            catboost_anterior

    }

    detalle_escenarios = {}

    for nombre, modelo in modelos.items():

        print("\nEntrenando:", nombre)

        modelo.fit(

            X_hist,

            y_hist

        )

        escenarios = predecir_escenarios7(

            modelo,

            X_actual,

            perfiles_actuales,

            historial.columns

        )

        detalle_escenarios[nombre] = escenarios

        # Prediccion robusta por escenario

        pred_mediana = escenarios.median(axis=1)

        predicciones[nombre] = pred_mediana

        # Combinacion conservadora con baseline

        predicciones[nombre + "_MEDIANA50"] = (

            0.5 * pred_mediana

            + 0.5 * mediana

        )

    # Ensemble fijado antes de la validacion

    predicciones["ENSEMBLE_TEMPORAL"] = (

        0.50 * mediana

        + 0.25 * predicciones["LOGIT_TEMPORAL"]

        + 0.25 * predicciones["CATBOOST_TEMPORAL"]

    )

    predicciones = pd.DataFrame(

        predicciones

    ).reindex(perfiles7).clip(0, 1)

    assert predicciones.notna().all().all()

    return predicciones, detalle_escenarios


# %% 121. VALIDACION TEMPORAL

resultados7 = []

detalles7 = []

for i in range(1, len(fechas7)):

    fecha_val = fechas7[i]

    print("\n" + "=" * 60)

    print("VALIDACION:", fecha_val)

    print("=" * 60)

    indices_train = train_fe.index[

        train_fe["FECHA"] < fecha_val

    ]

    indices_val = train_fe.index[

        train_fe["FECHA"] == fecha_val

    ]

    historial = tasas7.iloc[:, :i]

    real = tasas7.iloc[:, i]

    catboost_anterior = recuperar_catboost7(

        fecha_val

    )

    predicciones_fold, escenarios_fold = (

        entrenar_modelos7(

            indices_train,

            X_base7.loc[indices_val],

            train_fe.loc[

                indices_val,

                "ID_PERFIL"

            ],

            historial,

            catboost_anterior

        )

    )

    for nombre in predicciones_fold.columns:

        pred = predicciones_fold[nombre]

        error = pred - real

        mae = error.abs().mean()

        resultados7.append({

            "FECHA": fecha_val,

            "MODELO": nombre,

            "MAE": mae,

            "SESGO": error.mean()

        })

        detalle = pd.DataFrame({

            "REAL": real,

            "PREDICCION": pred,

            "ERROR": error,

            "ERROR_ABSOLUTO": error.abs()

        })

        detalle["MODELO"] = nombre

        detalle["FECHA"] = fecha_val

        detalles7.append(detalle.reset_index())

        print(nombre, "MAE:", round(mae, 6))


resultados7 = pd.DataFrame(resultados7)

detalles7 = pd.concat(

    detalles7,

    ignore_index=True

)


# %% 122. RANKING DE VALIDACION TEMPORAL

ranking7 = resultados7.pivot(

    index="MODELO",

    columns="FECHA",

    values="MAE"

)

columnas_fechas7 = ranking7.columns.tolist()

ranking7["MAE_PROMEDIO"] = (

    ranking7[columnas_fechas7].mean(axis=1)

)

ranking7["MAE_PEOR_MES"] = (

    ranking7[columnas_fechas7].max(axis=1)

)

fechas_normales7 = [

    f for f in columnas_fechas7

    if pd.Timestamp(f).month != 7

]

ranking7["MAE_SIN_JULIO"] = (

    ranking7[fechas_normales7].mean(axis=1)

)

ranking7["MEJORA_BASELINE_PCT"] = (

    (

        baseline7

        - ranking7["MAE_PROMEDIO"]

    )

    / baseline7

    * 100

)

ranking7 = ranking7.sort_values(

    "MAE_PROMEDIO"

)

print("\nRANKING ETAPA 7")

print(ranking7.round(6))


# %% 123. COMBINACIONES DE 14 PERFILES

combinaciones14 = np.array(

    list(combinations(range(20), 14)),

    dtype=np.int16

)

print("\nCOMBINACIONES DE RANKING PRIVADO")

print("Cantidad:", len(combinaciones14))

assert len(combinaciones14) == 38760


# %% 124. EVALUACION DE ROBUSTEZ

resultados_robustez7 = []

for fecha in columnas_fechas7:

    detalle_mes = detalles7.loc[

        detalles7["FECHA"] == fecha

    ]

    matriz_errores = detalle_mes.pivot(

        index="ID_PERFIL",

        columns="MODELO",

        values="ERROR_ABSOLUTO"

    ).reindex(perfiles7)

    assert matriz_errores.notna().all().all()

    # MAE de cada combinacion para la mediana

    error_mediana = matriz_errores[

        "MEDIANA"

    ].to_numpy()

    mae_mediana14 = error_mediana[

        combinaciones14

    ].mean(axis=1)

    # MAE de cada combinacion para CatBoost previo

    error_catboost = matriz_errores[

        "CATBOOST_ROBUSTO_AJUSTE50"

    ].to_numpy()

    mae_catboost14 = error_catboost[

        combinaciones14

    ].mean(axis=1)

    for nombre in matriz_errores.columns:

        errores = matriz_errores[

            nombre

        ].to_numpy()

        mae14 = errores[

            combinaciones14

        ].mean(axis=1)

        diferencia_mediana = (

            mae14 - mae_mediana14

        )

        diferencia_catboost = (

            mae14 - mae_catboost14

        )

        resultados_robustez7.append({

            "FECHA": fecha,

            "MODELO": nombre,

            "MAE14_PROMEDIO": mae14.mean(),

            "MAE14_MEDIANA": np.median(mae14),

            "MAE14_P90": np.quantile(mae14, 0.90),

            "MAE14_PEOR": mae14.max(),

            "VICTORIAS_VS_MEDIANA_PCT":

                (

                    diferencia_mediana < -1e-12

                ).mean() * 100,

            "EMPATES_VS_MEDIANA_PCT":

                np.isclose(

                    diferencia_mediana,

                    0,

                    atol=1e-12,

                    rtol=0

                ).mean() * 100,

            "VICTORIAS_VS_CATBOOST_PCT":

                (

                    diferencia_catboost < -1e-12

                ).mean() * 100

        })


resultados_robustez7 = pd.DataFrame(

    resultados_robustez7

)

print("\nROBUSTEZ POR MODELO Y MES")

print(resultados_robustez7)


# %% 125. RESUMEN DE ROBUSTEZ

ranking_robustez7 = resultados_robustez7.groupby(

    "MODELO"

).agg(

    MAE14_PROMEDIO=(

        "MAE14_PROMEDIO",

        "mean"

    ),

    MAE14_P90_PROMEDIO=(

        "MAE14_P90",

        "mean"

    ),

    MAE14_PEOR=(

        "MAE14_PEOR",

        "max"

    ),

    VICTORIAS_VS_MEDIANA_PCT=(

        "VICTORIAS_VS_MEDIANA_PCT",

        "mean"

    ),

    VICTORIAS_VS_CATBOOST_PCT=(

        "VICTORIAS_VS_CATBOOST_PCT",

        "mean"

    )

).sort_values("MAE14_PROMEDIO")

print("\nRANKING DE ROBUSTEZ")

print(ranking_robustez7.round(6))

# El promedio de todas las combinaciones
# debe coincidir con el MAE de los 20 perfiles.

assert np.allclose(

    ranking_robustez7["MAE14_PROMEDIO"],

    ranking7.loc[

        ranking_robustez7.index,

        "MAE_PROMEDIO"

    ]

)


# %% 126. ROBUSTEZ SIN JULIO

# Solo como analisis complementario.

robustez_normal7 = resultados_robustez7.loc[

    resultados_robustez7["FECHA"].dt.month != 7

].groupby("MODELO").agg(

    MAE_PROMEDIO=(

        "MAE14_PROMEDIO",

        "mean"

    ),

    MAE_P90=(

        "MAE14_P90",

        "mean"

    ),

    VICTORIAS_VS_MEDIANA_PCT=(

        "VICTORIAS_VS_MEDIANA_PCT",

        "mean"

    ),

    VICTORIAS_VS_CATBOOST_PCT=(

        "VICTORIAS_VS_CATBOOST_PCT",

        "mean"

    )

).sort_values("MAE_PROMEDIO")

print("\nROBUSTEZ SIN JULIO")

print(robustez_normal7.round(6))


# %% 127. COMPARACION GRAFICA

plt.figure(figsize=(12, 7))

ranking7["MAE_PROMEDIO"].sort_values(

    ascending=False

).plot(kind="barh")

plt.axvline(

    baseline7,

    color="red",

    linestyle="--",

    label="Mediana"

)

plt.axvline(

    mejor_anterior7,

    color="green",

    linestyle="--",

    label="CatBoost robusto previo"

)

plt.title("Modelos con efectos temporales")

plt.xlabel("MAE promedio")

plt.legend()

plt.tight_layout()

plt.show()


# %% 128. MAPA DE ERRORES POR MES

plt.figure(figsize=(11, 7))

sns.heatmap(

    ranking7[columnas_fechas7] * 100,

    annot=True,

    fmt=".3f",

    cmap="RdYlGn_r"

)

plt.title("MAE por modelo y mes (pp)")

plt.tight_layout()

plt.show()


# %% 129. ENTRENAMIENTO FINAL PARA OCTUBRE

print("\n" + "=" * 60)

print("ENTRENAMIENTO FINAL PARA OCTUBRE")

print("=" * 60)

predicciones7, escenarios_finales7 = (

    entrenar_modelos7(

        train_fe.index,

        X_prueba7,

        test_fe["ID_PERFIL"],

        tasas7,

        predicciones_etapa4[

            "CATBOOST_ROBUSTO_AJUSTE50"

        ]

    )

)

print("\nPREDICCIONES PARA OCTUBRE")

print(predicciones7.round(6))


# %% 130. EXAMINAR ESCENARIOS HISTORICOS

for nombre, escenarios in escenarios_finales7.items():

    print("\nESCENARIOS:", nombre)

    print(escenarios.round(6))

    plt.figure(figsize=(10, 10))

    sns.heatmap(

        escenarios * 100,

        annot=True,

        fmt=".2f",

        cmap="YlGn"

    )

    plt.title(

        "Predicciones por escenario - " + nombre

    )

    plt.xlabel("Regimen historico")

    plt.ylabel("Perfil")

    plt.tight_layout()

    plt.show()


# %% 131. ESTIMACION TOTAL DE DEMANDA

pesos7 = test_perfiles["ID_PERFIL"].value_counts(

    normalize=True

).reindex(perfiles7)

assert pesos7.notna().all()

resumen7 = pd.DataFrame({

    "MAE_VALIDACION":

        ranking7["MAE_PROMEDIO"],

    "TASA_MEDIA_PERFILES":

        predicciones7.mean(axis=0),

    "TASA_TOTAL_CARTERA":

        predicciones7.mul(

            pesos7,

            axis=0

        ).sum(axis=0),

    "DIFERENCIA_VS_MEDIANA":

        predicciones7.sub(

            predicciones7["MEDIANA"],

            axis=0

        ).abs().mean(axis=0)

})

resumen7["CREDITOS_ESPERADOS"] = (

    resumen7["TASA_TOTAL_CARTERA"]

    * len(test_perfiles)

).round().astype(int)

resumen7 = resumen7.sort_values(

    "MAE_VALIDACION"

)

print("\nRESUMEN FINAL DE MODELOS")

print(resumen7.round(6))


# %% 132. GENERAR ARCHIVOS DE SUBMISSION

carpeta7 = Path.cwd() / "submissions_etapa7"

carpeta7.mkdir(

    parents=True,

    exist_ok=True

)

for nombre in predicciones7.columns:

    archivo = submission[["ID_PERFIL"]].copy()

    archivo["TASA_ESTIMADA"] = (

        archivo["ID_PERFIL"].map(

            predicciones7[nombre]

        )

    )

    assert len(archivo) == 20

    assert archivo["ID_PERFIL"].is_unique

    assert archivo["TASA_ESTIMADA"].notna().all()

    assert archivo["TASA_ESTIMADA"].between(

        0, 1

    ).all()

    archivo.to_csv(

        carpeta7 /

        f"submission_{nombre.lower()}.csv",

        index=False,

        float_format="%.6f"

    )


# %% 133. GUARDAR RESULTADOS

ranking7.to_csv(

    carpeta7 / "ranking_etapa7.csv"

)

ranking_robustez7.to_csv(

    carpeta7 / "ranking_robustez.csv"

)

robustez_normal7.to_csv(

    carpeta7 / "robustez_sin_julio.csv"

)

resultados_robustez7.to_csv(

    carpeta7 / "robustez_por_mes.csv",

    index=False

)

predicciones7.to_csv(

    carpeta7 / "predicciones_etapa7.csv"

)

detalles7.to_csv(

    carpeta7 / "detalle_validacion_etapa7.csv",

    index=False

)

resumen7.to_csv(

    carpeta7 / "resumen_etapa7.csv"

)

for nombre, escenarios in escenarios_finales7.items():

    escenarios.to_csv(

        carpeta7 /

        f"escenarios_{nombre.lower()}.csv"

    )


# %% 134. RESULTADO FINAL

mejor_modelo7 = ranking7.index[0]

mejor_mae7 = ranking7.loc[

    mejor_modelo7,

    "MAE_PROMEDIO"

]

print("\n" + "=" * 60)

print("MEJOR MODELO ETAPA 7")

print("=" * 60)

print("MODELO:", mejor_modelo7)

print("MAE:", round(mejor_mae7, 8))

print(

    "MEJORA FRENTE AL BASELINE:",

    round(

        (

            baseline7 - mejor_mae7

        )

        / baseline7 * 100,

        4

    ),

    "%"

)

print(

    "MEJORA FRENTE A ETAPA 6:",

    round(

        (

            mejor_anterior7 - mejor_mae7

        )

        / mejor_anterior7 * 100,

        4

    ),

    "%"

)

print("\nARCHIVOS GUARDADOS EN:")

print(carpeta7)

print("\nETAPA 7 COMPLETADA")



# =====================================================
# ETAPA 8: LABEL SHIFT, EM Y SOFT BBSE
# DATA LEAGUE 2026 - RETO 2
# =====================================================

# %% 135. IMPORTACION DE LIBRERIAS

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


# %% 136. CONFIGURACION GENERAL

tasas8 = tabla_tasas.sort_index(axis=1).copy()

fechas8 = tasas8.columns

perfiles8 = tasas8.index

baseline8 = 0.0438940012105738

mejor_anterior8 = 0.042970034534951206

X8 = X_train_fe.copy()

X_test8 = X_test_fe.copy()

y8 = train_fe["TARGET"].astype(int)

print("\nCONFIGURACION ETAPA 8")

print("Variables:", X8.shape[1])

print("Entrenamiento:", X8.shape)

print("Prueba:", X_test8.shape)


# %% 137. FUNCIONES MATEMATICAS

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


# %% 138. ESTIMACION LABEL SHIFT MEDIANTE EM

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


# %% 139. ESTIMACION SOFT BBSE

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


# %% 140. GRUPOS SOW

def obtener_grupo8(X):

    return np.where(

        X["SOW_ENT"].to_numpy() >= 100,

        "SOW100",

        "SOW_MENOR100"

    )


# %% 141. AGREGACION DE PROBABILIDADES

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


# %% 142. RECUPERAR MODELOS DE ETAPA 7

def recuperar_modelos8(fecha):

    auxiliar = detalles7.loc[

        detalles7["FECHA"] == fecha

    ]

    predicciones = auxiliar.pivot(

        index="ID_PERFIL",

        columns="MODELO",

        values="PREDICCION"

    )

    return predicciones.reindex(

        perfiles8

    )


# %% 143. FUNCION PRINCIPAL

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


# %% 144. VALIDACION TEMPORAL

resultados8 = []

detalles8 = []

diagnosticos8 = []

for i in range(1, len(fechas8)):

    fecha_val = fechas8[i]

    print("\n" + "=" * 65)

    print("VALIDACION:", fecha_val)

    print("=" * 65)

    idx_hist = train_fe.index[

        train_fe["FECHA"] < fecha_val

    ]

    idx_val = train_fe.index[

        train_fe["FECHA"] == fecha_val

    ]

    historial = tasas8.iloc[:, :i]

    real = tasas8.iloc[:, i]

    modelos_previos = recuperar_modelos8(

        fecha_val

    )

    pred_fold, diag_fold = ejecutar_label_shift8(

        indices_hist=idx_hist,

        X_actual=X8.loc[idx_val],

        perfiles_actuales=train_fe.loc[

            idx_val, "ID_PERFIL"

        ],

        historial=historial,

        modelos_previos=modelos_previos,

        y_actual=y8.loc[idx_val].to_numpy()

    )

    diag_fold["FECHA"] = fecha_val

    diagnosticos8.append(diag_fold)

    for nombre in pred_fold.columns:

        pred = pred_fold[nombre]

        error = pred - real

        mae = error.abs().mean()

        resultados8.append({

            "FECHA": fecha_val,

            "MODELO": nombre,

            "MAE": mae,

            "SESGO": error.mean()

        })

        detalle = pd.DataFrame({

            "REAL": real,

            "PREDICCION": pred,

            "ERROR": error,

            "ERROR_ABSOLUTO": error.abs()

        })

        detalle["FECHA"] = fecha_val

        detalle["MODELO"] = nombre

        detalles8.append(detalle.reset_index())

        print(

            nombre,

            "MAE:",

            round(mae, 6)

        )


resultados8 = pd.DataFrame(resultados8)

detalles8 = pd.concat(

    detalles8,

    ignore_index=True

)

diagnosticos8 = pd.concat(

    diagnosticos8,

    ignore_index=True

)


# %% 145. DIAGNOSTICO DE LABEL SHIFT

columnas_diagnostico8 = [

    "FECHA",

    "GRUPO",

    "PRIOR_HISTORICO",

    "PRIOR_SIN_AJUSTE",

    "PRIOR_EM",

    "PRIOR_BBSE",

    "TASA_REAL",

    "SEPARACION_CLASES",

    "EM_CONVERGENCIA",

    "BBSE_VALIDO",

    "DRIFT_SCORE_CLASE_0",

    "DRIFT_SCORE_CLASE_1"

]

print("\nDIAGNOSTICO DE LABEL SHIFT")

print(

    diagnosticos8[

        columnas_diagnostico8

    ].to_string(index=False)

)

# Calcular errores de estimacion de prevalencia

for nombre in [

    "PRIOR_HISTORICO",

    "PRIOR_SIN_AJUSTE",

    "PRIOR_EM",

    "PRIOR_BBSE"

]:

    diagnosticos8[

        "ERROR_" + nombre

    ] = (

        diagnosticos8[nombre]

        - diagnosticos8["TASA_REAL"]

    ).abs()


print("\nERROR DE ESTIMACION DE PREVALENCIA")

print(

    diagnosticos8.groupby("GRUPO")[

        [

            "ERROR_PRIOR_HISTORICO",

            "ERROR_PRIOR_SIN_AJUSTE",

            "ERROR_PRIOR_EM",

            "ERROR_PRIOR_BBSE"

        ]

    ].mean().round(6)

)


# %% 146. RANKING ETAPA 8

ranking8 = resultados8.pivot(

    index="MODELO",

    columns="FECHA",

    values="MAE"

)

columnas_meses8 = ranking8.columns.tolist()

ranking8["MAE_PROMEDIO"] = (

    ranking8[columnas_meses8].mean(axis=1)

)

ranking8["MAE_PEOR_MES"] = (

    ranking8[columnas_meses8].max(axis=1)

)

meses_sin_julio8 = [

    fecha for fecha in columnas_meses8

    if pd.Timestamp(fecha).month != 7

]

ranking8["MAE_SIN_JULIO"] = (

    ranking8[meses_sin_julio8].mean(axis=1)

)

ranking8["MEJORA_BASELINE_PCT"] = (

    (

        baseline8

        - ranking8["MAE_PROMEDIO"]

    )

    / baseline8

    * 100

)

ranking8 = ranking8.sort_values(

    "MAE_PROMEDIO"

)

print("\nRANKING ETAPA 8")

print(ranking8.round(6))


# %% 147. COMPARACION GRAFICA

plt.figure(figsize=(12, 7))

ranking8["MAE_PROMEDIO"].sort_values(

    ascending=False

).plot(kind="barh")

plt.axvline(

    baseline8,

    color="red",

    linestyle="--",

    label="Mediana"

)

plt.axvline(

    mejor_anterior8,

    color="green",

    linestyle="--",

    label="CatBoost robusto"

)

plt.title("Label Shift - Comparacion de modelos")

plt.xlabel("MAE promedio")

plt.legend()

plt.tight_layout()

plt.show()


# %% 148. ENTRENAMIENTO FINAL PARA OCTUBRE

predicciones8, diagnostico_final8 = (

    ejecutar_label_shift8(

        indices_hist=train_fe.index,

        X_actual=X_test8,

        perfiles_actuales=test_fe["ID_PERFIL"],

        historial=tasas8,

        modelos_previos=predicciones7,

        y_actual=None

    )

)

print("\nESTIMACION DE PREVALENCIA PARA OCTUBRE")

print(

    diagnostico_final8.to_string(index=False)

)

print("\nPREDICCIONES ETAPA 8")

print(predicciones8.round(6))


# %% 149. DEMANDA TOTAL ESTIMADA

pesos8 = test_perfiles[

    "ID_PERFIL"

].value_counts(

    normalize=True

).reindex(perfiles8)

resumen8 = pd.DataFrame({

    "MAE_VALIDACION":

        ranking8["MAE_PROMEDIO"],

    "TASA_MEDIA_PERFILES":

        predicciones8.mean(axis=0),

    "TASA_TOTAL_CARTERA":

        predicciones8.mul(

            pesos8,

            axis=0

        ).sum(axis=0),

    "DIFERENCIA_VS_LOGIT_TEMPORAL":

        predicciones8.sub(

            predicciones8["LOGIT_TEMPORAL"],

            axis=0

        ).abs().mean(axis=0)

})

resumen8["CLIENTES_ESPERADOS"] = (

    resumen8["TASA_TOTAL_CARTERA"]

    * len(test_perfiles)

).round().astype(int)

resumen8 = resumen8.sort_values(

    "MAE_VALIDACION"

)

print("\nRESUMEN DE MODELOS ETAPA 8")

print(resumen8.round(6))


# %% 150. GENERACION DE SUBMISSIONS

carpeta8 = Path.cwd() / "submissions_etapa8"

carpeta8.mkdir(

    parents=True,

    exist_ok=True

)

for nombre in predicciones8.columns:

    archivo = submission[["ID_PERFIL"]].copy()

    archivo["TASA_ESTIMADA"] = (

        archivo["ID_PERFIL"].map(

            predicciones8[nombre]

        )

    )

    assert len(archivo) == 20

    assert archivo["ID_PERFIL"].is_unique

    assert archivo["TASA_ESTIMADA"].notna().all()

    assert archivo["TASA_ESTIMADA"].between(

        0, 1

    ).all()

    archivo.to_csv(

        carpeta8 /

        f"submission_{nombre.lower()}.csv",

        index=False,

        float_format="%.6f"

    )


# %% 151. GUARDAR RESULTADOS

ranking8.to_csv(

    carpeta8 / "ranking_etapa8.csv"

)

diagnosticos8.to_csv(

    carpeta8 / "diagnostico_label_shift.csv",

    index=False

)

diagnostico_final8.to_csv(

    carpeta8 / "diagnostico_octubre.csv",

    index=False

)

predicciones8.to_csv(

    carpeta8 / "predicciones_etapa8.csv"

)

resumen8.to_csv(

    carpeta8 / "resumen_etapa8.csv"

)

detalles8.to_csv(

    carpeta8 / "detalle_validacion_etapa8.csv",

    index=False

)


# %% 152. RESULTADO FINAL

mejor_modelo8 = ranking8.index[0]

mejor_mae8 = ranking8.loc[

    mejor_modelo8,

    "MAE_PROMEDIO"

]

print("\n" + "=" * 60)

print("MEJOR MODELO ETAPA 8")

print("=" * 60)

print("MODELO:", mejor_modelo8)

print("MAE:", round(mejor_mae8, 8))

print(

    "MEJORA FRENTE AL BASELINE:",

    round(

        (

            baseline8 - mejor_mae8

        )

        / baseline8 * 100,

        4

    ),

    "%"

)

print(

    "MEJORA FRENTE A ETAPA 7:",

    round(

        (

            mejor_anterior8 - mejor_mae8

        )

        / mejor_anterior8 * 100,

        4

    ),

    "%"

)

print("\nARCHIVOS GUARDADOS EN:")

print(carpeta8)

print("\nETAPA 8 COMPLETADA")


# =====================================================
# ETAPA 9: LABEL SHIFT SELECTIVO Y REGULARIZADO
# DATA LEAGUE 2026 - RETO 2
# =====================================================

# %% 153. IMPORTACION DE LIBRERIAS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from itertools import combinations


# %% 154. CONFIGURACION GENERAL

tasas9 = tabla_tasas.sort_index(axis=1).copy()

fechas9 = tasas9.columns

perfiles9 = tasas9.index

baseline9 = ranking8.loc[
    "MEDIANA", "MAE_PROMEDIO"
]

mejor_anterior9 = ranking8[
    "MAE_PROMEDIO"
].min()

grupos9 = pd.Series(
    np.where(
        perfiles9.isin(
            ["P05", "P10", "P15", "P20"]
        ),
        "SOW100",
        "SOW_MENOR100"
    ),
    index=perfiles9
)

mask_sow100 = grupos9 == "SOW100"

print("\nCONFIGURACION ETAPA 9")

print("Baseline:", baseline9)

print("Mejor MAE anterior:", mejor_anterior9)

print("\nGRUPOS DE PERFILES")

print(grupos9)


# %% 155. RECUPERAR PREDICCIONES DE ETAPA 8

def recuperar_predicciones9(fecha):

    datos = detalles8.loc[
        detalles8["FECHA"] == fecha
    ]

    predicciones = datos.pivot(
        index="ID_PERFIL",
        columns="MODELO",
        values="PREDICCION"
    ).reindex(perfiles9)

    assert predicciones.notna().all().all()

    return predicciones


# %% 156. FUNCION DE LABEL SHIFT SELECTIVO

def ajuste_selectivo9(
    base,
    delta,
    alpha_sow100,
    alpha_sow_menor100
):

    pesos = pd.Series(
        np.where(
            mask_sow100,
            alpha_sow100,
            alpha_sow_menor100
        ),
        index=perfiles9
    )

    prediccion = base + pesos * delta

    return prediccion.clip(0, 1)


# %% 157. CREACION DE MODELOS SELECTIVOS

def crear_modelos9(pred):

    pred = pred.reindex(perfiles9)

    logit = pred["LOGIT_TEMPORAL"]

    calibrado = pred["LOGIT_CALIBRADO"]

    delta_em = (
        pred["LABEL_SHIFT_EM"]
        - calibrado
    )

    delta_bbse = (
        pred["LABEL_SHIFT_BBSE"]
        - calibrado
    )

    delta_ensemble = (
        0.5 * delta_em
        + 0.5 * delta_bbse
    )

    # Conservar modelos anteriores

    modelos = {

        "MEDIANA":
            pred["MEDIANA"],

        "CATBOOST_ROBUSTO_AJUSTE50":
            pred["CATBOOST_ROBUSTO_AJUSTE50"],

        "LOGIT_TEMPORAL":
            logit,

        "LOGIT_EM_AJUSTE25":
            pred["LOGIT_EM_AJUSTE25"],

        "LOGIT_EM_AJUSTE50":
            pred["LOGIT_EM_AJUSTE50"],

        "LOGIT_BBSE_AJUSTE50":
            pred["LOGIT_BBSE_AJUSTE50"],

        # Nuevos modelos

        "EM_SELECTIVO25":

            ajuste_selectivo9(
                logit,
                delta_em,
                0.0,
                0.25
            ),

        "EM_SELECTIVO50":

            ajuste_selectivo9(
                logit,
                delta_em,
                0.0,
                0.50
            ),

        "BBSE_SELECTIVO25":

            ajuste_selectivo9(
                logit,
                delta_bbse,
                0.0,
                0.25
            ),

        "BBSE_SELECTIVO50":

            ajuste_selectivo9(
                logit,
                delta_bbse,
                0.0,
                0.50
            ),

        "ENSEMBLE_SELECTIVO":

            ajuste_selectivo9(
                logit,
                delta_ensemble,
                0.0,
                0.375
            ),

        "ENSEMBLE_REGULARIZADO":

            ajuste_selectivo9(
                logit,
                delta_ensemble,
                0.10,
                0.375
            )

    }

    resultado = pd.DataFrame(
        modelos
    ).reindex(perfiles9).clip(0, 1)

    assert resultado.notna().all().all()

    return resultado


# %% 158. VALIDACION TEMPORAL

resultados9 = []

detalles9 = []

for fecha_val in fechas9[1:]:

    print("\n" + "=" * 60)
    print("VALIDACION:", fecha_val)
    print("=" * 60)

    real = tasas9[fecha_val]

    pred_previas = recuperar_predicciones9(
        fecha_val
    )

    predicciones_fold = crear_modelos9(
        pred_previas
    )

    for nombre in predicciones_fold.columns:

        pred = predicciones_fold[nombre]

        error = pred - real

        mae = error.abs().mean()

        resultados9.append({

            "FECHA": fecha_val,

            "MODELO": nombre,

            "MAE": mae,

            "SESGO": error.mean(),

            "MAE_SOW100":

                error.loc[
                    mask_sow100
                ].abs().mean(),

            "MAE_SOW_MENOR100":

                error.loc[
                    ~mask_sow100
                ].abs().mean()

        })

        detalle = pd.DataFrame({

            "REAL": real,

            "PREDICCION": pred,

            "ERROR": error,

            "ERROR_ABSOLUTO": error.abs(),

            "GRUPO": grupos9

        })

        detalle["MODELO"] = nombre

        detalle["FECHA"] = fecha_val

        detalles9.append(
            detalle.reset_index()
        )

        print(
            nombre,
            "MAE:",
            round(mae, 6)
        )


resultados9 = pd.DataFrame(resultados9)

detalles9 = pd.concat(
    detalles9,
    ignore_index=True
)


# %% 159. RANKING GENERAL

ranking9 = resultados9.pivot(

    index="MODELO",

    columns="FECHA",

    values="MAE"

)

columnas_meses9 = ranking9.columns.tolist()

ranking9["MAE_PROMEDIO"] = (
    ranking9[columnas_meses9].mean(axis=1)
)

ranking9["MAE_MEDIANO"] = (
    ranking9[columnas_meses9].median(axis=1)
)

ranking9["MAE_PEOR_MES"] = (
    ranking9[columnas_meses9].max(axis=1)
)

meses_normales9 = [

    fecha

    for fecha in columnas_meses9

    if pd.Timestamp(fecha).month != 7

]

ranking9["MAE_SIN_JULIO"] = (
    ranking9[meses_normales9].mean(axis=1)
)

ranking9["MEJORA_BASELINE_PCT"] = (

    (baseline9 - ranking9["MAE_PROMEDIO"])

    / baseline9

    * 100

)

ranking9 = ranking9.sort_values(
    "MAE_PROMEDIO"
)

print("\nRANKING ETAPA 9")

print(ranking9.round(6))


# %% 160. RENDIMIENTO POR GRUPO SOW

rendimiento_grupos9 = resultados9.groupby(

    "MODELO"

).agg(

    MAE_SOW100=(
        "MAE_SOW100",
        "mean"
    ),

    MAE_SOW_MENOR100=(
        "MAE_SOW_MENOR100",
        "mean"
    ),

    SESGO_PROMEDIO=(
        "SESGO",
        "mean"
    )

).reindex(ranking9.index)

print("\nRENDIMIENTO POR GRUPO SOW")

print(rendimiento_grupos9.round(6))


# Analisis de cada grupo sin julio

rendimiento_normal9 = resultados9.loc[

    resultados9["FECHA"].dt.month != 7

].groupby("MODELO").agg(

    MAE_SOW100=(
        "MAE_SOW100",
        "mean"
    ),

    MAE_SOW_MENOR100=(
        "MAE_SOW_MENOR100",
        "mean"
    )

).reindex(ranking9.index)

print("\nRENDIMIENTO POR SOW SIN JULIO")

print(rendimiento_normal9.round(6))


# %% 161. ROBUSTEZ DEL RANKING PRIVADO

combinaciones9 = np.array(

    list(combinations(range(20), 14)),

    dtype=np.int16

)

resultados_robustez9 = []

for fecha in fechas9[1:]:

    datos = detalles9.loc[

        detalles9["FECHA"] == fecha

    ]

    errores = datos.pivot(

        index="ID_PERFIL",

        columns="MODELO",

        values="ERROR_ABSOLUTO"

    ).reindex(perfiles9)

    referencia = errores[
        "LOGIT_TEMPORAL"
    ].to_numpy()

    mae_referencia = referencia[
        combinaciones9
    ].mean(axis=1)

    for nombre in errores.columns:

        error_modelo = errores[
            nombre
        ].to_numpy()

        mae14 = error_modelo[
            combinaciones9
        ].mean(axis=1)

        resultados_robustez9.append({

            "FECHA": fecha,

            "MODELO": nombre,

            "MAE14_PROMEDIO":
                mae14.mean(),

            "MAE14_P90":
                np.quantile(mae14, 0.90),

            "MAE14_PEOR":
                mae14.max(),

            "VICTORIAS_VS_LOGIT_PCT":

                (
                    mae14
                    < mae_referencia - 1e-12
                ).mean() * 100

        })


robustez9 = pd.DataFrame(
    resultados_robustez9
)

ranking_robustez9 = robustez9.groupby(

    "MODELO"

).agg(

    MAE14_PROMEDIO=(
        "MAE14_PROMEDIO",
        "mean"
    ),

    MAE14_P90=(
        "MAE14_P90",
        "mean"
    ),

    MAE14_PEOR=(
        "MAE14_PEOR",
        "max"
    ),

    VICTORIAS_VS_LOGIT_PCT=(
        "VICTORIAS_VS_LOGIT_PCT",
        "mean"
    )

).sort_values("MAE14_PROMEDIO")

print("\nRANKING DE ROBUSTEZ ETAPA 9")

print(ranking_robustez9.round(6))


# %% 162. COMPARACION GRAFICA

plt.figure(figsize=(12, 8))

ranking9["MAE_PROMEDIO"].sort_values(

    ascending=False

).plot(kind="barh")

plt.axvline(

    mejor_anterior9,

    color="red",

    linestyle="--",

    label="Mejor modelo etapa 8"

)

plt.title("Label Shift selectivo - Etapa 9")

plt.xlabel("MAE promedio")

plt.legend()

plt.tight_layout()

plt.show()


# %% 163. MAPA DE CALOR POR GRUPOS

plt.figure(figsize=(10, 9))

sns.heatmap(

    rendimiento_grupos9[
        [
            "MAE_SOW100",
            "MAE_SOW_MENOR100"
        ]
    ] * 100,

    annot=True,

    fmt=".3f",

    cmap="RdYlGn_r"

)

plt.title("MAE por grupo SOW (pp)")

plt.tight_layout()

plt.show()


# %% 164. PREDICCIONES PARA OCTUBRE

predicciones9 = crear_modelos9(
    predicciones8
)

print("\nPREDICCIONES ETAPA 9")

print(predicciones9.round(6))


# %% 165. ESTIMACION DE DEMANDA TOTAL

pesos9 = test_perfiles[
    "ID_PERFIL"
].value_counts(
    normalize=True
).reindex(perfiles9)

assert pesos9.notna().all()

resumen9 = pd.DataFrame({

    "MAE_VALIDACION":

        ranking9["MAE_PROMEDIO"],

    "MAE_SIN_JULIO":

        ranking9["MAE_SIN_JULIO"],

    "TASA_MEDIA_PERFILES":

        predicciones9.mean(axis=0),

    "TASA_TOTAL_CARTERA":

        predicciones9.mul(
            pesos9,
            axis=0
        ).sum(axis=0),

    "DIFERENCIA_VS_LOGIT":

        predicciones9.sub(
            predicciones9["LOGIT_TEMPORAL"],
            axis=0
        ).abs().mean(axis=0)

})

resumen9["CLIENTES_ESPERADOS"] = (

    resumen9["TASA_TOTAL_CARTERA"]

    * len(test_perfiles)

).round().astype(int)

resumen9 = resumen9.sort_values(
    "MAE_VALIDACION"
)

print("\nRESUMEN MODELOS ETAPA 9")

print(resumen9.round(6))


# %% 166. DEMANDA ESTIMADA POR GRUPO SOW

demanda_grupos9 = []

for nombre in predicciones9.columns:

    for grupo in grupos9.unique():

        mask = grupos9 == grupo

        pesos_grupo = pesos9.loc[mask]

        tasa_grupo = (

            predicciones9.loc[
                mask, nombre
            ] * pesos_grupo

        ).sum() / pesos_grupo.sum()

        demanda_grupos9.append({

            "MODELO": nombre,

            "GRUPO": grupo,

            "TASA_ESTIMADA": tasa_grupo

        })

demanda_grupos9 = pd.DataFrame(
    demanda_grupos9
)

tabla_demanda9 = demanda_grupos9.pivot(

    index="MODELO",

    columns="GRUPO",

    values="TASA_ESTIMADA"

)

print("\nDEMANDA ESTIMADA POR GRUPO (%)")

print((tabla_demanda9 * 100).round(4))


# %% 167. GENERACION DE SUBMISSIONS

carpeta9 = Path.cwd() / "submissions_etapa9"

carpeta9.mkdir(
    parents=True,
    exist_ok=True
)

for nombre in predicciones9.columns:

    archivo = submission[
        ["ID_PERFIL"]
    ].copy()

    archivo["TASA_ESTIMADA"] = (

        archivo["ID_PERFIL"]

        .map(predicciones9[nombre])

    )

    assert len(archivo) == 20

    assert archivo["ID_PERFIL"].is_unique

    assert archivo[
        "TASA_ESTIMADA"
    ].notna().all()

    assert archivo[
        "TASA_ESTIMADA"
    ].between(0, 1).all()

    archivo.to_csv(

        carpeta9 /
        f"submission_{nombre.lower()}.csv",

        index=False,

        float_format="%.6f"

    )


# %% 168. GUARDAR RESULTADOS

ranking9.to_csv(
    carpeta9 / "ranking_etapa9.csv"
)

rendimiento_grupos9.to_csv(
    carpeta9 / "rendimiento_grupos.csv"
)

rendimiento_normal9.to_csv(
    carpeta9 / "rendimiento_grupos_sin_julio.csv"
)

ranking_robustez9.to_csv(
    carpeta9 / "ranking_robustez.csv"
)

predicciones9.to_csv(
    carpeta9 / "predicciones_etapa9.csv"
)

resumen9.to_csv(
    carpeta9 / "resumen_etapa9.csv"
)

tabla_demanda9.to_csv(
    carpeta9 / "demanda_grupos.csv"
)

detalles9.to_csv(
    carpeta9 / "detalle_validacion.csv",
    index=False
)


# %% 169. IDENTIFICACION DE FINALISTAS

mejor_general9 = ranking9[
    "MAE_PROMEDIO"
].idxmin()

mejor_normal9 = ranking9[
    "MAE_SIN_JULIO"
].idxmin()

mejor_robusto9 = ranking_robustez9[
    "MAE14_P90"
].idxmin()

print("\n" + "=" * 60)

print("MODELOS FINALISTAS ETAPA 9")

print("=" * 60)

print("\nMEJOR MODELO GENERAL")

print(mejor_general9)

print(
    ranking9.loc[
        mejor_general9,
        "MAE_PROMEDIO"
    ]
)

print("\nMEJOR MODELO SIN JULIO")

print(mejor_normal9)

print(
    ranking9.loc[
        mejor_normal9,
        "MAE_SIN_JULIO"
    ]
)

print("\nMEJOR MODELO SEGUN P90")

print(mejor_robusto9)

print(
    ranking_robustez9.loc[
        mejor_robusto9,
        "MAE14_P90"
    ]
)

print("\nMEJORA FRENTE A ETAPA 8 (%)")

print(

    (

        mejor_anterior9

        - ranking9["MAE_PROMEDIO"].min()

    )

    / mejor_anterior9

    * 100

)

print("\nARCHIVOS GUARDADOS EN:")

print(carpeta9)

print("\nETAPA 9 COMPLETADA")



# =====================================================
# ETAPA 10: LIGHTGBM Y XGBOOST CON LABEL SHIFT
# DATA LEAGUE 2026 - RETO 2
# =====================================================

# %% 170. IMPORTACION DE LIBRERIAS

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score


# %% 171. CONFIGURACION

tasas10 = tabla_tasas.sort_index(axis=1).copy()

fechas10 = tasas10.columns
perfiles10 = tasas10.index

X10 = X_train_fe
X_test10 = X_test_fe

y10 = train_fe["TARGET"].astype(int)

baseline10 = ranking9.loc[
    "MEDIANA", "MAE_PROMEDIO"
]

mejor_anterior10 = ranking9[
    "MAE_PROMEDIO"
].min()

mask_sow100_10 = perfiles10.isin(
    ["P05", "P10", "P15", "P20"]
)

assert X10.index.equals(train_fe.index)
assert X_test10.index.equals(test_fe.index)

print("\nCONFIGURACION ETAPA 10")

print("Variables:", X10.shape[1])
print("Train:", X10.shape)
print("Test:", X_test10.shape)

print("Mejor MAE anterior:", mejor_anterior10)


# %% 172. CREACION DE MODELOS

def crear_modelos10():

    return {

        "LIGHTGBM": LGBMClassifier(

            objective="binary",

            n_estimators=500,

            learning_rate=0.035,

            num_leaves=31,

            max_depth=6,

            min_child_samples=100,

            subsample=0.85,

            subsample_freq=1,

            colsample_bytree=0.85,

            reg_alpha=1.0,

            reg_lambda=5.0,

            random_state=42,

            n_jobs=4,

            verbosity=-1

        ),

        "XGBOOST": XGBClassifier(

            objective="binary:logistic",

            eval_metric="logloss",

            n_estimators=500,

            learning_rate=0.035,

            max_depth=5,

            min_child_weight=15,

            subsample=0.85,

            colsample_bytree=0.85,

            reg_alpha=1.0,

            reg_lambda=5.0,

            tree_method="hist",

            random_state=42,

            n_jobs=4

        )

    }


# %% 173. PREPROCESAMIENTO

def crear_preprocesador10():

    return ColumnTransformer([

        (
            "numericas",
            "passthrough",
            numericas_fe
        ),

        (
            "categoricas",

            OneHotEncoder(

                handle_unknown="ignore",

                sparse_output=False,

                dtype=np.float32

            ),

            categoricas_fe
        )

    ])


# %% 174. FUNCIONES MATEMATICAS

def logit10(p):

    p = np.clip(
        np.asarray(p, dtype=float),
        1e-6,
        1 - 1e-6
    )

    return np.log(p / (1 - p))


def sigmoid10(z):

    return 1 / (
        1 + np.exp(-np.clip(z, -35, 35))
    )


def corregir_prior10(p, prior_hist, prior_nuevo):

    return sigmoid10(

        logit10(p)

        + logit10(prior_nuevo)

        - logit10(prior_hist)

    )


# %% 175. FUNCION SOFT BBSE

def soft_bbse10(p_ref, y_ref, p_actual):

    prior_hist = y_ref.mean()

    media_positivos = p_ref[
        y_ref == 1
    ].mean()

    media_negativos = p_ref[
        y_ref == 0
    ].mean()

    separacion = (
        media_positivos
        - media_negativos
    )

    if separacion <= 0.01:

        return prior_hist, separacion, False

    prior_nuevo = (

        p_actual.mean()
        - media_negativos

    ) / separacion

    # Evitar ajustes cuando BBSE
    # produce estimaciones inadmisibles.

    valido = 0 < prior_nuevo < 1

    if not valido:

        prior_nuevo = prior_hist

    return prior_nuevo, separacion, valido


# %% 176. AGREGACION POR PERFIL

def agrupar10(probabilidades, perfiles):

    datos = pd.DataFrame({

        "ID_PERFIL":
            perfiles.to_numpy(),

        "PROBABILIDAD":
            probabilidades

    })

    resultado = datos.groupby(

        "ID_PERFIL"

    )["PROBABILIDAD"].mean().reindex(
        perfiles10
    )

    assert resultado.notna().all()

    return resultado


# %% 177. GRUPOS SOW

def grupo10(X):

    return np.where(

        X["SOW_ENT"].to_numpy() >= 100,

        "SOW100",

        "SOW_MENOR100"

    )


# %% 178. AJUSTE SELECTIVO

def ajuste10(
    base,
    delta,
    peso_sow100,
    peso_sow_menor100
):

    pesos = pd.Series(

        np.where(

            mask_sow100_10,

            peso_sow100,

            peso_sow_menor100

        ),

        index=perfiles10

    )

    return (
        base + pesos * delta
    ).clip(0, 1)


# %% 179. ENTRENAMIENTO Y LABEL SHIFT

def ejecutar_modelos10(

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

    estratos = (

        datos_hist["FECHA"].astype(str)

        + "_"

        + datos_hist["TARGET"].astype(str)

    )

    # Mantener la separacion 75/25
    # utilizada en la etapa 8.

    idx_fit, idx_ref = train_test_split(

        datos_hist.index.to_numpy(),

        test_size=0.25,

        random_state=42,

        stratify=estratos.to_numpy()

    )

    meses_ref = detectar_meses_normales(
        historial
    )

    idx_ref = pd.Index(idx_ref)

    idx_ref = idx_ref[

        train_fe.loc[idx_ref, "FECHA"]

        .isin(meses_ref).to_numpy()

    ]

    X_fit = X10.loc[idx_fit]

    X_ref = X10.loc[idx_ref]

    y_fit = y10.loc[idx_fit].to_numpy()

    y_ref = y10.loc[idx_ref].to_numpy()

    # Ajustar preprocesamiento solamente
    # con los datos de entrenamiento.

    preprocesador = crear_preprocesador10()

    Z_fit = preprocesador.fit_transform(
        X_fit
    ).astype(np.float32)

    Z_ref = preprocesador.transform(
        X_ref
    ).astype(np.float32)

    Z_actual = preprocesador.transform(
        X_actual
    ).astype(np.float32)

    grupos_ref = grupo10(X_ref)

    grupos_actual = grupo10(X_actual)

    # Recuperar modelos anteriores.

    predicciones = {

        nombre: modelos_previos[nombre]

        for nombre in [

            "MEDIANA",

            "LOGIT_TEMPORAL",

            "CATBOOST_ROBUSTO_AJUSTE50",

            "LOGIT_EM_AJUSTE25",

            "BBSE_SELECTIVO50",

            "ENSEMBLE_REGULARIZADO"

        ]

    }

    base = modelos_previos[
        "LOGIT_TEMPORAL"
    ]

    diagnosticos = []

    deltas = {}

    modelos = crear_modelos10()

    for nombre, modelo in modelos.items():

        print("\nEntrenando:", nombre)

        modelo.fit(Z_fit, y_fit)

        p_ref_raw = modelo.predict_proba(
            Z_ref
        )[:, 1]

        p_actual_raw = modelo.predict_proba(
            Z_actual
        )[:, 1]

        p_calibrada = np.zeros(
            len(X_actual)
        )

        p_corregida = np.zeros(
            len(X_actual)
        )

        for grupo in [

            "SOW100",

            "SOW_MENOR100"

        ]:

            m_ref = grupos_ref == grupo

            m_act = grupos_actual == grupo

            y_grupo = y_ref[m_ref]

            assert np.unique(y_grupo).size == 2

            # Calibracion logistica.

            calibrador = LogisticRegression(

                C=1000,

                max_iter=1000,

                random_state=42

            )

            calibrador.fit(

                logit10(
                    p_ref_raw[m_ref]
                ).reshape(-1, 1),

                y_grupo

            )

            p_ref = calibrador.predict_proba(

                logit10(
                    p_ref_raw[m_ref]
                ).reshape(-1, 1)

            )[:, 1]

            p_act = calibrador.predict_proba(

                logit10(
                    p_actual_raw[m_act]
                ).reshape(-1, 1)

            )[:, 1]

            prior_hist = y_grupo.mean()

            prior_bbse, separacion, valido = (

                soft_bbse10(

                    p_ref,

                    y_grupo,

                    p_act

                )

            )

            p_calibrada[m_act] = p_act

            p_corregida[m_act] = (

                corregir_prior10(

                    p_act,

                    prior_hist,

                    prior_bbse

                )

            )

            diagnostico = {

                "MODELO": nombre,

                "GRUPO": grupo,

                "PRIOR_HISTORICO":
                    prior_hist,

                "PRIOR_CALIBRADO":
                    p_act.mean(),

                "PRIOR_BBSE":
                    prior_bbse,

                "SEPARACION_CLASES":
                    separacion,

                "BBSE_VALIDO":
                    valido,

                "AUC_REFERENCIA":
                    roc_auc_score(
                        y_grupo, p_ref
                    )

            }

            # Los resultados reales se usan
            # solo para evaluacion posterior.

            if y_actual is not None:

                y_val = np.asarray(
                    y_actual
                )[m_act]

                diagnostico["TASA_REAL"] = (

                    y_val.mean()

                )

                diagnostico["ERROR_BBSE"] = (

                    abs(
                        prior_bbse
                        - y_val.mean()
                    )

                )

                if np.unique(y_val).size == 2:

                    diagnostico["AUC_VALIDACION"] = (

                        roc_auc_score(
                            y_val, p_act
                        )

                    )

                    for clase in [0, 1]:

                        diagnostico[
                            f"DRIFT_CLASE_{clase}"
                        ] = (

                            p_act[
                                y_val == clase
                            ].mean()

                            - p_ref[
                                y_grupo == clase
                            ].mean()

                        )

            diagnosticos.append(
                diagnostico
            )

        # Predicciones agregadas por perfil.

        pred_calibrada = agrupar10(

            p_calibrada,

            perfiles_actuales

        )

        pred_bbse = agrupar10(

            p_corregida,

            perfiles_actuales

        )

        delta = (
            pred_bbse - pred_calibrada
        )

        deltas[nombre] = delta

        predicciones[
            nombre + "_CALIBRADO"
        ] = pred_calibrada

        predicciones[
            nombre + "_BBSE_COMPLETO"
        ] = pred_bbse

        # Probar dos ajustes selectivos
        # y una alternativa regularizada.

        predicciones[
            nombre + "_SELECTIVO25"
        ] = ajuste10(

            base, delta, 0.0, 0.25

        )

        predicciones[
            nombre + "_SELECTIVO50"
        ] = ajuste10(

            base, delta, 0.0, 0.50

        )

        predicciones[
            nombre + "_REGULARIZADO"
        ] = ajuste10(

            base, delta, 0.10, 0.375

        )

    # Combinar las correcciones estimadas
    # por LightGBM y XGBoost.

    delta_boosting = (

        0.50 * deltas["LIGHTGBM"]

        + 0.50 * deltas["XGBOOST"]

    )

    predicciones[
        "BOOSTING_REGULARIZADO"
    ] = ajuste10(

        base,

        delta_boosting,

        0.10,

        0.375

    )

    predicciones[
        "BOOSTING_SELECTIVO50"
    ] = ajuste10(

        base,

        delta_boosting,

        0.0,

        0.50

    )

    # Ensemble con nuestro mejor modelo
    # publico de la etapa 8.

    predicciones[
        "ENSEMBLE_EM_BOOSTING"
    ] = (

        0.50 * predicciones[
            "LOGIT_EM_AJUSTE25"
        ]

        + 0.50 * predicciones[
            "BOOSTING_REGULARIZADO"
        ]

    )

    resultado = pd.DataFrame(

        predicciones

    ).reindex(perfiles10).clip(0, 1)

    assert resultado.notna().all().all()

    return resultado, pd.DataFrame(
        diagnosticos
    )


# %% 180. RECUPERAR MODELOS DE ETAPA 9

def recuperar_predicciones10(fecha):

    datos = detalles9.loc[

        detalles9["FECHA"] == fecha

    ]

    resultado = datos.pivot(

        index="ID_PERFIL",

        columns="MODELO",

        values="PREDICCION"

    ).reindex(perfiles10)

    return resultado


# %% 181. VALIDACION TEMPORAL

resultados10 = []
detalles10 = []
diagnosticos10 = []

for i in range(1, len(fechas10)):

    fecha_val = fechas10[i]

    print("\n" + "=" * 65)

    print("VALIDACION:", fecha_val)

    print("=" * 65)

    idx_hist = train_fe.index[

        train_fe["FECHA"] < fecha_val

    ]

    idx_val = train_fe.index[

        train_fe["FECHA"] == fecha_val

    ]

    historial = tasas10.iloc[:, :i]

    real = tasas10.iloc[:, i]

    modelos_previos = recuperar_predicciones10(
        fecha_val
    )

    pred_fold, diag_fold = ejecutar_modelos10(

        indices_hist=idx_hist,

        X_actual=X10.loc[idx_val],

        perfiles_actuales=train_fe.loc[
            idx_val, "ID_PERFIL"
        ],

        historial=historial,

        modelos_previos=modelos_previos,

        y_actual=y10.loc[idx_val].to_numpy()

    )

    diag_fold["FECHA"] = fecha_val

    diagnosticos10.append(diag_fold)

    for nombre in pred_fold.columns:

        pred = pred_fold[nombre]

        error = pred - real

        mae = error.abs().mean()

        resultados10.append({

            "FECHA": fecha_val,

            "MODELO": nombre,

            "MAE": mae,

            "SESGO": error.mean(),

            "MAE_SOW100":

                error.loc[
                    mask_sow100_10
                ].abs().mean(),

            "MAE_SOW_MENOR100":

                error.loc[
                    ~mask_sow100_10
                ].abs().mean()

        })

        detalle = pd.DataFrame({

            "REAL": real,

            "PREDICCION": pred,

            "ERROR": error,

            "ERROR_ABSOLUTO": error.abs()

        })

        detalle["FECHA"] = fecha_val

        detalle["MODELO"] = nombre

        detalles10.append(
            detalle.reset_index()
        )

        print(
            nombre,
            "MAE:",
            round(mae, 6)
        )


resultados10 = pd.DataFrame(resultados10)

detalles10 = pd.concat(
    detalles10,
    ignore_index=True
)

diagnosticos10 = pd.concat(
    diagnosticos10,
    ignore_index=True
)


# %% 182. DIAGNOSTICO DE LABEL SHIFT

print("\nDIAGNOSTICO DE CLASIFICADORES")

print(
    diagnosticos10.to_string(index=False)
)

resumen_diag10 = diagnosticos10.groupby(

    ["MODELO", "GRUPO"]

).agg(

    AUC_PROMEDIO=(
        "AUC_VALIDACION", "mean"
    ),

    SEPARACION_PROMEDIO=(
        "SEPARACION_CLASES", "mean"
    ),

    ERROR_PREVALENCIA=(
        "ERROR_BBSE", "mean"
    )

)

print("\nCOMPARACION DE CLASIFICADORES")

print(resumen_diag10.round(6))


# %% 183. RANKING DE MODELOS

ranking10 = resultados10.pivot(

    index="MODELO",

    columns="FECHA",

    values="MAE"

)

columnas_meses10 = ranking10.columns.tolist()

ranking10["MAE_PROMEDIO"] = (

    ranking10[columnas_meses10].mean(axis=1)

)

ranking10["MAE_PEOR_MES"] = (

    ranking10[columnas_meses10].max(axis=1)

)

meses_normales10 = [

    f for f in columnas_meses10

    if pd.Timestamp(f).month != 7

]

ranking10["MAE_SIN_JULIO"] = (

    ranking10[meses_normales10].mean(axis=1)

)

ranking10["MEJORA_BASELINE_PCT"] = (

    (baseline10 - ranking10["MAE_PROMEDIO"])

    / baseline10 * 100

)

ranking10 = ranking10.sort_values(

    "MAE_PROMEDIO"

)

print("\nRANKING ETAPA 10")

print(ranking10.round(6))


# %% 184. GRAFICO COMPARATIVO

plt.figure(figsize=(12, 9))

ranking10["MAE_PROMEDIO"].sort_values(

    ascending=False

).plot(kind="barh")

plt.axvline(

    mejor_anterior10,

    color="red",

    linestyle="--",

    label="Mejor modelo etapa 9"

)

plt.title("LightGBM y XGBoost - Label Shift")

plt.xlabel("MAE promedio")

plt.legend()

plt.tight_layout()

plt.show()


# %% 185. PREDICCIONES PARA OCTUBRE

print("\nENTRENAMIENTO FINAL PARA OCTUBRE")

predicciones10, diagnostico_final10 = (

    ejecutar_modelos10(

        indices_hist=train_fe.index,

        X_actual=X_test10,

        perfiles_actuales=test_fe["ID_PERFIL"],

        historial=tasas10,

        modelos_previos=predicciones9,

        y_actual=None

    )

)

print("\nDIAGNOSTICO PARA OCTUBRE")

print(
    diagnostico_final10.to_string(index=False)
)

print("\nPREDICCIONES PARA OCTUBRE")

print(predicciones10.round(6))


# %% 186. RESUMEN FINAL

pesos10 = test_perfiles[
    "ID_PERFIL"
].value_counts(
    normalize=True
).reindex(perfiles10)

assert pesos10.notna().all()

resumen10 = pd.DataFrame({

    "MAE_VALIDACION":

        ranking10["MAE_PROMEDIO"],

    "MAE_SIN_JULIO":

        ranking10["MAE_SIN_JULIO"],

    "TASA_MEDIA_PERFILES":

        predicciones10.mean(axis=0),

    "TASA_TOTAL_CARTERA":

        predicciones10.mul(
            pesos10,
            axis=0
        ).sum(axis=0),

    "DIFERENCIA_VS_MEJOR_PUBLICO":

        predicciones10.sub(

            predicciones10[
                "LOGIT_EM_AJUSTE25"
            ],

            axis=0

        ).abs().mean(axis=0)

})

resumen10["CLIENTES_ESPERADOS"] = (

    resumen10["TASA_TOTAL_CARTERA"]

    * len(test_perfiles)

).round().astype(int)

resumen10 = resumen10.sort_values(

    "MAE_VALIDACION"

)

print("\nRESUMEN MODELOS ETAPA 10")

print(resumen10.round(6))


# %% 187. GENERACION DE SUBMISSIONS

carpeta10 = Path.cwd() / "submissions_etapa10"

carpeta10.mkdir(
    parents=True,
    exist_ok=True
)

for nombre in predicciones10.columns:

    archivo = submission[
        ["ID_PERFIL"]
    ].copy()

    archivo["TASA_ESTIMADA"] = (

        archivo["ID_PERFIL"]

        .map(predicciones10[nombre])

    )

    assert len(archivo) == 20

    assert archivo["ID_PERFIL"].is_unique

    assert archivo[
        "TASA_ESTIMADA"
    ].notna().all()

    assert archivo[
        "TASA_ESTIMADA"
    ].between(0, 1).all()

    archivo.to_csv(

        carpeta10 /

        f"submission_{nombre.lower()}.csv",

        index=False,

        float_format="%.6f"

    )


# %% 188. GUARDAR RESULTADOS

ranking10.to_csv(

    carpeta10 / "ranking_etapa10.csv"

)

resumen10.to_csv(

    carpeta10 / "resumen_etapa10.csv"

)

diagnosticos10.to_csv(

    carpeta10 / "diagnostico_validacion.csv",

    index=False

)

diagnostico_final10.to_csv(

    carpeta10 / "diagnostico_octubre.csv",

    index=False

)

predicciones10.to_csv(

    carpeta10 / "predicciones_etapa10.csv"

)

detalles10.to_csv(

    carpeta10 / "detalle_validacion.csv",

    index=False

)

resultados10.to_csv(

    carpeta10 / "metricas_etapa10.csv",

    index=False

)


# %% 189. MODELOS FINALISTAS

mejor_general10 = ranking10[
    "MAE_PROMEDIO"
].idxmin()

mejor_normal10 = ranking10[
    "MAE_SIN_JULIO"
].idxmin()

mejor_mae10 = ranking10.loc[
    mejor_general10,
    "MAE_PROMEDIO"
]

print("\n" + "=" * 60)

print("MODELOS FINALISTAS ETAPA 10")

print("=" * 60)

print("\nMEJOR MODELO GENERAL:")

print(mejor_general10)

print("MAE:", mejor_mae10)

print("\nMEJOR MODELO SIN JULIO:")

print(mejor_normal10)

print(

    ranking10.loc[
        mejor_normal10,
        "MAE_SIN_JULIO"
    ]

)

print("\nMEJORA FRENTE AL BASELINE (%):")

print(

    (baseline10 - mejor_mae10)

    / baseline10 * 100

)

print("\nMEJORA FRENTE A ETAPA 9 (%):")

print(

    (mejor_anterior10 - mejor_mae10)

    / mejor_anterior10 * 100

)

print("\nARCHIVOS GUARDADOS EN:")

print(carpeta10)

print("\nETAPA 10 COMPLETADA")

