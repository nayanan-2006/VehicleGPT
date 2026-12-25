"""Fetch the public TUM Taycan CSVs and verify the authors' SHA-512 manifest."""
from pathlib import Path
import concurrent.futures,hashlib,sys,subprocess
import pandas as pd
import io,zipfile,os
base=Path(__file__).resolve().parent
url='https://dataserv.ub.tum.de/index.php/s/m1774217.001/download?path=%2Frealdriving_data_publication&files='
cols=['time','vehicle_speed','hv_voltage','hv_current','temp_battery_avg']
def fetch(line):
    digest,name=line.strip().split()
    name=name.split(chr(92))[-1]
    assert name.startswith('realdriving_') and name.endswith('.csv') and '/' not in name
    dst=out/name
    if not dst.exists() or hashlib.sha512(dst.read_bytes()).hexdigest()!=digest:
        subprocess.run(['curl','--max-time','90','--retry','2','-fsSL',url+name,'-o',str(dst)],check=True)
    raw=dst.read_bytes()
    if hashlib.sha512(raw).hexdigest()!=digest:raise ValueError(name)
    d=pd.read_csv(io.BytesIO(raw),usecols=cols)[cols]
    row=[name,len(d),*d.count().tolist(),len(d.dropna())]
    print(*row,flush=True)
    return row
if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    lines=(base/'checksum.sha512').read_text().strip().splitlines()
    assert len(lines)==92
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        rows=list(pool.map(fetch,lines))
    pd.DataFrame(rows,columns=['file','rows',*cols,'complete_rows']).to_csv(base/'coverage.csv',index=False)
