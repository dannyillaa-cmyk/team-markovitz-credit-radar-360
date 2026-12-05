# Credit Radar 360 | Data League 2026 · Reto 2

## Problema y solución
Anticipar la proporción de clientes que desembolsará crédito de consumo en cada uno de los 20 perfiles y decidir cómo asignar una capacidad limitada de contactos. El MVP estima las tasas desde datos autorizados y compara seis estrategias comerciales, incluyendo cobertura, interés contractual, margen descontado y beneficio neto de escenario. TARGET significa desembolso en cualquier entidad del sistema financiero, no necesariamente en el banco.

## Resultados y estado de reproducibilidad
- Envío seleccionado reportado en Kaggle: `submission_logit_em_ajuste25.csv`; MAE privado **0.005263**, público **0.007587** (captura de resultados del equipo). Ensemble regularizado seleccionado: privado 0.006289. El archivo `prediccion_octubre.csv` obtuvo 0.004683 privado, pero no fue seleccionado en la captura; no se usa como resultado oficial.
- Ruta aislada del código original adjunto, etapas 4, 6, 7 y 8: 76 variables; Logit temporal por escenarios históricos, mediana de escenarios y ajuste EM del 25% por grupo SOW. C=0.5; imputación por mediana con indicadores, escalado y one-hot; calibración por grupo C=1000; referencia estratificada 25%, semilla 42. Se omite CatBoost porque su resultado no participa en la fórmula elegida. Se preserva el archivo original íntegro para auditoría.
- Ejecución realizada con la base de la competencia: 272,730 train, 68,248 test, 20 perfiles. 68,247 coincidencias de regla en 68,247 registros comparables; 1 registro de prueba sin regla, resuelto por mapa; 1 histórico sin perfil, excluido de agregados.
- Validación temporal (mismos cortes, MAE macro):

| Corte de información | Mediana | Logit EM25 |
|---|---:|---:|
| Junio 2025 | 0.010066 | 0.009488 |
| Julio 2025 | 0.111255 | 0.105107 |
| Agosto 2025 | 0.010361 | 0.007896 |
| Media | 0.043894 | 0.040830 |

Mejora relativa 6.98%. Julio es un cambio relevante, no estacionalidad demostrada. Logit BBSE50 logró 0.040087 en validación; Logit EM50, 0.040155. Se fija Logit EM25 por ser el envío seleccionado mostrado, no por ajustar al privado.

**Pendiente obligatorio antes de entregar:** comparar el archivo generado con el CSV exacto seleccionado en Kaggle. No se adjuntó ese CSV ni el TARGET privado. El MAE 0.005263 es el reportado por Kaggle, no un MAE recalculado localmente. La comparación exacta de los 20 valores es la prueba de identidad de submission; no sustituye la evaluación privada. Si no coincide, NO afirmar reproducción: recuperar versiones originales, comparar datos, ejecución y transformaciones; informar la discrepancia. No elegir un resultado mirando el TARGET privado.

## Estructura
```
data/                 # vacía en GitHub, solo .gitkeep
notebooks/            # EDA.ipynb y script original de 9,772 líneas (archivo histórico)
src/modelo.py         # funciones originales extraídas
src/pipeline.py       # preparación, validación y predicción
src/verificar.py      # comparación exacta de submissions
models/               # opcional, vacío
mvp/index.html        # interfaz HTML conectada con Python local
servidor.py           # ejecución local del MVP
requirements.txt      # versiones de entorno de ejecución probado
presentacion/         # pitch y guion
```

## Reproducir en Windows (Anaconda Prompt)
1. Extraer el ZIP, entrar a la carpeta del repositorio. Crear un entorno limpio:
```bash
conda create -n creditradar python=3.13 -y
conda activate creditradar
python -m pip install -r requirements.txt
```
2. Colocar los tres CSV autorizados en `data/`: `entrenamiento.csv`, `prueba.csv`, `mapa_perfiles_reto2.csv`. Opcionalmente `diccionario.xlsx` y `plantilla_envio_reto2.csv` para el análisis histórico original. Descargar desde el acceso oficial de Kaggle o Drive de la organización. No publicar ni enviar la base a servidores. El archivo original de análisis utilizaba KaggleHub; para reejecutar ese archivo histórico instalar además `kagglehub` y autenticar localmente. No es necesario para la ruta reproducible.
3. Ejecutar:
```bash
python -m src.pipeline
```
Se crean en `outputs/` la submission a seis decimales, validación por perfil/modelo, diagnóstico EM, huellas de datos y JSON del MVP. El código no utiliza etiquetas de prueba. La preparación ajusta imputación y codificación dentro de cada entrenamiento. Se excluyen ID, FECHA y TARGET de las variables originales; FECHA solo crea regímenes históricos en el Logit temporal.
4. Guardar el CSV exacto descargado del envío de Kaggle localmente en `data/referencia_kaggle.csv` y ejecutar:
```bash
python -m src.verificar --referencia data/referencia_kaggle.csv
```
Exige 20/20 valores idénticos. Si no coincide, revisar la reproducción antes de afirmar el MAE privado. Guardar el resultado de consola para el jurado.
5. MVP: ejecutar `python servidor.py`. Abre `http://127.0.0.1:8765/`. No abrir el HTML por doble clic para entrenar. Presionar **Abrir último cálculo Python** para usar el resultado recién generado; alternativamente subir los 3 CSV y pulsar **Procesar y actualizar resultados**, que ejecuta el mismo pipeline. No se requiere Internet para el MVP una vez instaladas las dependencias. No exponer el servidor local a la red.
6. EDA: abrir `notebooks/EDA.ipynb` en Jupyter (instalar Jupyter/ipykernel en el mismo entorno si se necesita). El script `notebooks/analisis_original.py` es la bitácora completa de experimentación, no la ruta rápida recomendada; incluye cálculos experimentales y no debe correrse indiscriminadamente como demostración de ausencia de fuga. Se conservan también los modelos descartados como evidencia del proceso, no como estimaciones oficiales.

## Lectura de la decisión comercial
`demanda = contactos × tasa del perfil`, `créditos banco = demanda × participación supuesta`, `margen por crédito = VP(cuotas) − monto`, `beneficio neto = créditos banco × margen − costo de contactos`. El monto se aproxima con SALDO_VIGENTE histórico medio y la tasa de interés con TASA_MAXIMA_ACTUAL_ENT media (TEA supuesta); plazo, descuento, participación y costo editables. No se predice la tasa futura ni la elección del banco. Cobro íntegro supuesto; faltan costos operativos, riesgo y otros gastos. El escenario compara estrategias a igual capacidad; no es ganancia causal ni oferta de préstamo. Los resultados cambian con los parámetros. No se automatiza aprobación de crédito; aplicar consentimiento, capacidad de pago, elegibilidad y política de riesgo.

## Publicación y entrega
Crear repositorio público GitHub, cargar el contenido de esta carpeta (no el ZIP de datos ni outputs). Revisar `.gitignore`, `git status` y no publicar credenciales, CSV de la competencia ni predicciones por registro. Los modelos entrenados no se publican. Compartir URL real del repo y PPT. El QR es opcional; no se incluye uno ficticio. Para demo móvil pública solo publicar una variante con datos sintéticos, no el servidor privado ni bases reales. La presentación dura 6 minutos incluida demo. IA utilizada para asistencia de programación, organización de código y presentación; equipo debe revisar y dominar las decisiones.

## Escalabilidad
Proceso batch mensual con datos y etiquetas maduras, control de esquema, deriva, MAE por perfil y validación fuera de muestra; versionar código y dependencias, generar CSV agregado para CRM, aplicar controles de privacidad y sesgo; revisar especialmente variables demográficas incluidas en la versión original y comparar alternativas sin ellas. Piloto aleatorizado para medir conversión propia e impacto incremental, sin confundirlo con potencial de campaña. EM presupone estabilidad condicional a la clase; con cuatro cortes el desempeño futuro es incierto.

### Respaldo para el pitch
Después de ejecutar el pipeline, `python -m src.respaldo` crea `outputs/Credit_Radar_Respaldo_Local.html`. Se abre con doble clic y permite simular estrategias con resultados precalculados, sin reentrenar. No publicar este respaldo ni los outputs. Para la demo técnica use el servidor con el modelo original. El servidor fue probado vía HTTP con los tres archivos reales y devolvió exactamente el mismo JSON que la ejecución CLI. Se probó la interfaz con el JSON real mediante Chromium (carga directa de contenido), incluidos mapa y seis estrategias. La navegación del navegador a localhost está restringida en el entorno de prueba; ensayar en la laptop y comprobar las descargas antes de exponer.
