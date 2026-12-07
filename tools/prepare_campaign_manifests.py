"""Create the per-arm provenance pointers used by the reused PPO runner.

Run after al70_full100.py prepare. This writes metadata only, not training data.
"""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    folder=ROOT/'outputs/al70_full100_v1'
    manifest=folder/'manifest.json'
    fingerprint=hashlib.sha256(manifest.read_bytes()).hexdigest()
    for arm in ['full100','al70']:
        target=folder/arm/'manifest.json'
        value={'parent_manifest':str(manifest),'parent_sha256':fingerprint,'arm':arm}
        if target.exists():
            if json.loads(target.read_text())!=value:
                raise SystemExit('Existing arm provenance differs: '+str(target))
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(json.dumps(value,indent=2)+'\n')
    print('Both arm provenance pointers are ready; training files unchanged.')
if __name__=='__main__':main()
