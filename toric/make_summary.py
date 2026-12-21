import csv,json
from pathlib import Path
root=Path(__file__).resolve().parent
with (root/'results.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['d','p','decoder','shots','failures','marked','blind_ler','blind_headroom_lo','blind_headroom_hi','exact_optimal_ler','decoder_ler','decoder_ler_lo','decoder_ler_hi','headroom','headroom_lo','headroom_hi','verification','decision_5pct'])
    for d in [4,6]:
        p=root/'experiment'/f'd{d}'
        b=json.loads((p/'bounds.json').read_text())
        v=json.loads((p/('exact.json' if d==4 else 'check.json')).read_text())
        for decoder in ['UIUF','GF']:
            k=b[decoder];l=v[decoder];a,t=k['headroom']
            w.writerow([d,b['p'],decoder,b['shots'],k['fail'],k['marked'],k['ler'],a,t,v['optimal_ler'],l['ler'],
                *l.get('ler_interval', [l['ler']]*2),l['headroom'],*l.get('headroom_interval',[l['headroom']]*2),
                'exact' if d==4 else 'independent stratified estimate','more than 5%' if a>.05 else 'at most 5%' if t<=.05 else 'unresolved'])
