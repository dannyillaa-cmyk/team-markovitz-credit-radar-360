"""Genera un HTML autónomo con resultados agregados ya calculados. Solo uso local."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    output=ROOT/'outputs'; result=json.loads((output/'mvp_resultados.json').read_text(encoding='utf-8'))
    html=(ROOT/'mvp/index.html').read_text(encoding='utf-8')
    # No hay acceso a datos originales en el respaldo. No entrena.
    start=html.index('<section><h2>01 · Actualizar cartera')
    end=html.index('<p aria-live="polite"',start)
    html=html[:start]+'''<section><h2>01 · Respaldo del cálculo Python</h2><p>Resultados agregados precalculados. Esta copia permite la demostración comercial sin servidor, pero no reentrena el modelo. No publicar ni redistribuir.</p><div hidden><input id="train" type="file"><input id="test" type="file"><input id="map" type="file"><button id="autoRun"></button><button id="cached"></button><button id="demo"></button></div>'''+html[end:]
    # No false claim of a fresh calculation.
    html=html.replace('ESTIMACIÓN PYTHON · LOGIT_EM_AJUSTE25 · Etapa 8 del código del equipo','RESPALDO LOCAL · RESULTADOS PRECALCULADOS PYTHON · LOGIT_EM_AJUSTE25')
    html=html.replace('demo();</script>', 'applyPython('+json.dumps(result,ensure_ascii=False,allow_nan=False).replace('</','<\\/')+');</script>')
    (output/'Credit_Radar_Respaldo_Local.html').write_text(html,encoding='utf-8')
    print(output/'Credit_Radar_Respaldo_Local.html')
