"""Comparación estricta de los 20 valores redondeados; no simula Kaggle privado."""
import argparse,sys
from decimal import Decimal
import pandas as pd
from pathlib import Path
IDS={f'P{i:02d}' for i in range(1,21)}
def read(p):
    d=pd.read_csv(p,dtype=str)
    if len(d)!=20 or set(d.ID_PERFIL)!=IDS:raise ValueError('Se necesitan P01–P20 únicos')
    x={r.ID_PERFIL:Decimal(r.TASA_ESTIMADA) for r in d.itertuples()}
    if any(not v.is_finite() or not 0<=v<=1 for v in x.values()):raise ValueError('Tasas inválidas')
    return x
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--referencia',required=True);p.add_argument('--generado',default='outputs/submission_logit_em_ajuste25.csv');a=p.parse_args(); x,y=read(a.referencia),read(a.generado);diff={k:abs(x[k]-y[k]) for k in sorted(x)}; print('Coincidencia exacta:',sum(v==0 for v in diff.values()),'/20');print('Diferencia máxima:',max(diff.values()));print('MAE entre archivos (NO MAE Kaggle):',sum(diff.values())/20); print('Resultado:', 'COINCIDE' if not any(diff.values()) else 'NO COINCIDE; revisar versiones/código/datos.');sys.exit(0 if not any(diff.values()) else 1)
