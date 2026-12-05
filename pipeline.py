"""Preparación, validación y predicción original aislada; resultados locales."""
import json, argparse, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from . import modelo as m
IDS=[f'P{i:02d}' for i in range(1,21)]
def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)): return float(x) if np.isfinite(x) else None
    if isinstance(x,np.integer): return int(x)
    if isinstance(x,np.bool_): return bool(x)
    return x

def run(train_path,test_path,map_path,out=None):
    train=pd.read_csv(train_path); test=pd.read_csv(test_path); mapa=pd.read_csv(map_path)
    for name,df in [('train',train),('test',test),('mapa',mapa)]:
        if df.ID_REGISTRO.isna().any() or df.ID_REGISTRO.duplicated().any(): raise ValueError(f'ID inválido/duplicado en {name}')
    if set(train.ID_REGISTRO)&set(test.ID_REGISTRO): raise ValueError('IDs compartidos entre train y test')
    if 'TARGET' in test or not train.TARGET.isin([0,1]).all(): raise ValueError('TARGET incorrecto')
    for df in [train,test]: df['FECHA']=pd.to_datetime(df.FECHA.astype(str))
    if test.FECHA.nunique()!=1 or test.FECHA.min()<=train.FECHA.max(): raise ValueError('Corte de prueba debe ser único y posterior')
    train['ID_PERFIL']=m.construir_perfil(train)
    test=test.merge(mapa[['ID_REGISTRO','ID_PERFIL']],on='ID_REGISTRO',how='left',validate='one_to_one')
    if not test.ID_PERFIL.isin(IDS).all() or set(test.ID_PERFIL)!=set(IDS): raise ValueError('Mapa incompleto o inválido')
    test['PERFIL_CALCULADO']=m.construir_perfil(test); comparable=test.PERFIL_CALCULADO.notna()
    audit=dict(train=len(train),test=len(test),missingA=int(train.ID_PERFIL.isna().sum()),missingB=int((~comparable).sum()),disagree=int((test.loc[comparable,'ID_PERFIL']!=test.loc[comparable,'PERFIL_CALCULADO']).sum()),comparable=int(comparable.sum()),extra=int((~mapa.ID_REGISTRO.isin(test.ID_REGISTRO)).sum()))
    m.train_fe=m.crear_variables(train); test_fe=m.crear_variables(test)
    m.features_fe=[c for c in m.train_fe.columns if c not in ['ID_REGISTRO','FECHA','TARGET','ID_PERFIL','PERFIL_CALCULADO'] and c in test_fe.columns]
    m.numericas_fe=m.train_fe[m.features_fe].select_dtypes(include='number').columns.tolist()
    m.categoricas_fe=[c for c in m.features_fe if c not in m.numericas_fe]
    m.X8=m.preparar_fe(m.train_fe); xt=m.preparar_fe(test_fe); m.y8=m.train_fe.TARGET.astype(int)
    tasas=train.groupby(['ID_PERFIL','FECHA']).TARGET.mean().unstack().sort_index(axis=1).reindex(IDS)
    if tasas.isna().any().any() or tasas.shape[1]<2: raise ValueError('Se necesitan dos cortes con 20 perfiles observados')
    m.perfiles7=m.perfiles8=tasas.index
    m.X_temporal7=m.incorporar_efectos7(m.X8,m.train_fe.FECHA)
    m.categoricas7=[c for c in m.X_temporal7.columns if c not in m.numericas_fe]; m.numericas7=[c for c in m.X_temporal7.columns if c not in m.categoricas7]
    def estimate(indices,X,profiles,hist,y=None):
        temporal=m.crear_logit7(); temporal.fit(m.X_temporal7.loc[indices],m.y8.loc[indices])
        med=hist.median(axis=1); scenarios=m.predecir_escenarios7(temporal,X,profiles,hist.columns)
        # Columna CatBoost no interviene en la fórmula elegida, solo interfaz de función original.
        previous=pd.DataFrame({'MEDIANA':med,'LOGIT_TEMPORAL':scenarios.median(axis=1),'CATBOOST_ROBUSTO_AJUSTE50':med})
        preds,diag=m.ejecutar_label_shift8(indices,X,profiles,hist,previous,y)
        return preds.drop(columns='CATBOOST_ROBUSTO_AJUSTE50'),diag
    folds=[]; metrics=[]; detail=[]
    for i,date in enumerate(tasas.columns[1:],1):
        hist=tasas.iloc[:,:i]; ix=m.train_fe.index[m.train_fe.FECHA<date]; iv=m.train_fe.index[m.train_fe.FECHA==date]; real=tasas.iloc[:,i]
        pred,_=estimate(ix,m.X8.loc[iv],m.train_fe.loc[iv,'ID_PERFIL'],hist,m.y8.loc[iv].to_numpy())
        for name in pred:
            mae=float((pred[name]-real).abs().mean()); metrics.append(dict(FECHA=date.strftime('%Y-%m-%d'),MODELO=name,MAE=mae))
        rows=[dict(id=p,actual=real[p],base=pred.loc[p,'MEDIANA'],model=pred.loc[p,'LOGIT_EM_AJUSTE25']) for p in IDS]; detail.extend([dict(FECHA=date.strftime('%Y-%m-%d'),**r) for r in rows]); folds.append(dict(label='Logit temporal + EM 25% (etapa 8)',month=date.strftime('%Y-%m'),n=20,base=float((pred.MEDIANA-real).abs().mean()),model=float((pred.LOGIT_EM_AJUSTE25-real).abs().mean()),rows=rows))
        print('Validación',date.date(),folds[-1]['base'],folds[-1]['model'],flush=True)
    pred,diag=estimate(m.train_fe.index,xt,test_fe.ID_PERFIL,tasas); rates=pred.LOGIT_EM_AJUSTE25.round(6)
    counts=test.ID_PERFIL.value_counts().reindex(IDS); h=train.groupby('ID_PERFIL').TARGET.agg(['size','sum','mean']).reindex(IDS)
    bal=train.SALDO_VIGENTE.where(train.SALDO_VIGENTE>=0).groupby(train.ID_PERFIL).agg(['mean','count']).reindex(IDS)
    ir=train.TASA_MAXIMA_ACTUAL_ENT.where(train.TASA_MAXIMA_ACTUAL_ENT.between(0,1000)).groupby(train.ID_PERFIL).agg(['mean','count']).reindex(IDS)
    data=[dict(id=p,n=int(counts[p]),rate=rates[p],hn=int(h.loc[p,'size']),hr=h.loc[p,'mean'],share=h.loc[p,'sum']/h['sum'].sum(),debt=bal.loc[p,'mean'],dn=int(bal.loc[p,'count']),creditRate=ir.loc[p,'mean']/100,rn=int(ir.loc[p,'count'])) for p in IDS]
    temporal=[]
    for date,g in train.groupby('FECHA'):
        a=g.groupby('ID_PERFIL').TARGET.agg(['size','sum']).reindex(IDS,fill_value=0); temporal.append(dict(month=(date+pd.offsets.MonthEnd(1)).strftime('%Y-%m'),groups=[dict(n=int(a.loc[p,'size']),s=int(a.loc[p,'sum'])) for p in IDS]))
    config=dict(months=[d.strftime('%Y-%m') for d in tasas.columns],test=test.FECHA.iloc[0].strftime('%Y-%m'),features=m.features_fe,alpha=.25,debt='SALDO_VIGENTE',n=len(train))
    result=clean(dict(data=data,temporal=temporal,folds=folds,config=config,audit=audit))
    if out:
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        pd.DataFrame({'ID_PERFIL':IDS,'TASA_ESTIMADA':rates.values}).to_csv(out/'submission_logit_em_ajuste25.csv',index=False,float_format='%.6f')
        pd.DataFrame(metrics).to_csv(out/'validacion_modelos.csv',index=False); pd.DataFrame(detail).to_csv(out/'validacion_por_perfil.csv',index=False);pd.DataFrame(data).to_csv(out/'cartera_perfiles.csv',index=False);diag.to_csv(out/'diagnostico_em.csv',index=False)
        (out/'mvp_resultados.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        hashes={Path(p).name:hashlib.file_digest(open(p,'rb'),'sha256').hexdigest() for p in (train_path,test_path,map_path)}; (out/'huellas_datos.json').write_text(json.dumps(hashes,indent=2))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--out',default='outputs');a=p.parse_args(); d=Path(a.data)
    r=run(d/'entrenamiento.csv',d/'prueba.csv',d/'mapa_perfiles_reto2.csv',a.out)
    print('MAE promedio mediana:',np.mean([x['base'] for x in r['folds']]))
    print('MAE promedio Logit EM25:',np.mean([x['model'] for x in r['folds']]))
if __name__=='__main__': main()
