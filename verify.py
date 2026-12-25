"""Run non-destructive acceptance tests from a clean working directory."""
from pathlib import Path
import subprocess, sys, sqlite3,json
root=Path(__file__).resolve().parent
def main():
    with sqlite3.connect((root/'vehicle.db').as_uri()+'?mode=ro',uri=True) as con:
        assert con.execute('SELECT COUNT(DISTINCT trip),COUNT(*) FROM samples').fetchone()==(70,106657)
        assert con.execute('SELECT COUNT(*) FROM replay WHERE signal=? AND value=0',('voltage_V',)).fetchone()[0]>=60
    for target in ['battery_temperature','batt_power_kw']:
        for seed in ['42','1','2']:
            split=json.loads((root/'results'/target/seed/'split.json').read_text())
            for key,n in [('train',48),('validation',11),('test',11)]:
                assert len(split[key])==n and {name[4] for name in split[key]}==set('AB')
    for script in ['checks','check_models','verify_results','test_app','test_router','test_language_app']:
        print('Running',script,flush=True)
        subprocess.run([sys.executable,script+'.py'],cwd=root,check=True)
    print('Acceptance checks passed.')
if __name__=='__main__':main()
