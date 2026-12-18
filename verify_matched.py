from pathlib import Path
from statistics import median
import json
rows=[json.loads(f.read_text())['agree'] for f in Path('results_confirm/rb_b2').glob('*.json')]
assert len(rows)==14
for n in (100,400):
 a=[r['raw_sd_'+str(n)] for r in rows]
 b=[r['rb_sd_100'] for r in rows]
 gain=[y-x for x,y in zip(a,b)]
 print(n,median(a),median(b),median(gain),sum(g>0 for g in gain))
 assert min(gain)>0 and round(median(gain),3)=={100:0.295,400:0.200}[n]
