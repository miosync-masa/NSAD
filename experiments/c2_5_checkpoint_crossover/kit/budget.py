"""Use measured v2 growth only for pre-allocation estimates, never score an unrun series."""
import json,statistics,shutil,sys
from pathlib import Path
d=Path(sys.argv[1])
sample=[json.loads(f.read_text()) for f in sorted((d/"base").glob("*-A2.json"))]
rows=[]
for n in (1000000,3000000):
 for k in (1,n):
  for step in (2048,4096,5120,8192):
   checkpoint=[*range(step,n,step),n]
   # planning envelope based on 17 B/key, 192 KiB initial payload, + per receipt
   amount=sum(192*1024+17*min(p,k)+80*(i+1)+110 for i,p in enumerate(checkpoint))
   rows.append(dict(n=n,k=k,interval=step,points=len(checkpoint),projected_A2_logical_B=amount,
    projected_three_pairs_two_full_arms_B=6*amount))
obj={"use":"preflight only, never outcome","free_B":shutil.disk_usage(d).free,
     "pilot_A2_s":[t["ack_ns"]/1e9 for t in sample],"pilot_A2_logical_B":[t["logical_bytes"] for t in sample],
     "planning":rows}
(d/"pilot.json").write_text(json.dumps(obj,indent=1))
