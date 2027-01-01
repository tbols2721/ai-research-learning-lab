"""Check the course environment. No student files are edited or scored."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=('cpu','cuda'),required=True)
    args=p.parse_args()
    device=args.device
    root=Path(__file__).resolve().parent

    def run(*command):
        print('Checking', *command, flush=True)
        subprocess.run([sys.executable,'-B',*command],cwd=root,check=True)

    with tempfile.TemporaryDirectory(prefix='spark-study-') as t:
        run('labs/preflight.py', *(['--cpu'] if device=='cpu' else []))
        run('labs/manual_mlp.py','--smoke')
        run('labs/torch_mlp.py','--device',device,'--smoke')
        run('addons/recovery/replay.py','--device',device)
        run('labs/mini_lm.py','--device',device,'--smoke','--out',t+'/copy.json')
        run('labs/paired.py','--device',device,'--factor','position','--smoke','--out',t+'/pos.json')
        run('labs/text_lm.py','--device',device,'--size','smoke','--out',t+'/text.json')
        run('labs/gpu_bench.py','--device',device,'--smoke','--out',t+'/bench')
        run('addons/language/torch_check.py','--device',device)
        run('labs/cache.py','--device',device)
        run('labs/workers.py')
        run('labs/parallel.py')
        run('addons/serving/stream.py','--self-test')
    print('PASS. Reference smoke checks completed for',device)
    print('No C++ build, optional Gloo process group or live inference service was tested.')


if __name__=='__main__':
    main()
