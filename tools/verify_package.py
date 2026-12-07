"""Verify this source-only package without data, GPU, downloads or API calls."""
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    manifest=json.loads((ROOT/'PACKAGE_MANIFEST.json').read_text())
    for rel,record in manifest['files'].items():
        p=ROOT/rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=record['packaged_sha256']:
            raise SystemExit('Missing/changed file: '+rel)
        if p.suffix=='.py':
            ast.parse(p.read_text(),filename=rel)
            compile(p.read_text(),rel,'exec')
    print('Verified',len(manifest['files']),'source/config/documentation files; Python syntax valid.')
if __name__=='__main__':main()
