"""Report the Python environment and test a small GPU operation without downloading data."""
import argparse
import platform
import sys

p = argparse.ArgumentParser()
p.add_argument('--cpu', action='store_true', help='Check dependencies and CPU only')
args = p.parse_args()
print('Machine', platform.machine(), 'Python', sys.version.split()[0])
try:
    import numpy, torch, matplotlib
except ImportError as exc:
    raise SystemExit(f'{exc}. Use the lab environment described in README.md.') from exc
print('NumPy', numpy.__version__, 'Matplotlib', matplotlib.__version__)
print('PyTorch', torch.__version__, 'CUDA build', torch.version.cuda)
device = 'cpu' if args.cpu else 'cuda'
if device == 'cuda':
    if not torch.cuda.is_available():
        raise SystemExit('GPU check failed. Check nvidia-smi and the Docker GPU runtime. Use --cpu for CPU practice.')
    print('GPU', torch.cuda.get_device_name(), 'compute capability', torch.cuda.get_device_capability())
torch.manual_seed(0)
a = torch.randn(64, 64)
b = torch.randn(64, 64)
actual = a.to(device) @ b.to(device)
torch.testing.assert_close(actual.cpu(), (a.double() @ b.double()).float(), rtol=1e-4, atol=1e-4)
print('PASS', device, 'matrix product matches CPU reference within tolerance.')
