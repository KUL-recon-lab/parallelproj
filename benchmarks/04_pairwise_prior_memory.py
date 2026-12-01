"""Peak memory and run time of the PairwisePrior methods (#196, #198).

Measures value, gradient, Hessian diagonal, separable majorizer curvature
and Hessian-vector product of the relative difference, log-cosh and
quadratic priors for the axis and the full neighbourhood.  The peak memory
is given in units of one image.

  python benchmarks/04_pairwise_prior_memory.py --mode numpy
  python benchmarks/04_pairwise_prior_memory.py --mode torch-cuda --shape 256 256 89

NumPy: peak of the allocations traced by ``tracemalloc``; PyTorch on CUDA:
``torch.cuda.max_memory_allocated`` minus the memory before the call.
"""

import argparse
import time
import tracemalloc

import numpy as np

import parallelproj.functions as ppf
import parallelproj.operators as ppo

parser = argparse.ArgumentParser()
parser.add_argument("--mode", default="numpy", choices=["numpy", "torch-cuda"])
parser.add_argument("--shape", type=int, nargs=3, default=[128, 128, 64])
parser.add_argument("--num_runs", type=int, default=3)
args = parser.parse_args()
shape = tuple(args.shape)

if args.mode == "numpy":
    import array_api_compat.numpy as xp

    dev = "cpu"
else:
    import torch

    import array_api_compat.torch as xp

    dev = "cuda"

rng = np.random.default_rng(0)
x = xp.asarray(rng.uniform(0, 2, shape).astype(np.float32), device=dev)
kappa = xp.asarray(rng.uniform(0.5, 1.5, shape).astype(np.float32), device=dev)
img_bytes = 4 * int(np.prod(shape))


def measure(fn):
    fn(x)  # warm-up (caches, table on the device)
    if args.mode == "numpy":
        tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()
        for _ in range(args.num_runs):
            fn(x)
        dt = (time.perf_counter() - t0) / args.num_runs
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    else:
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(args.num_runs):
            fn(x)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / args.num_runs
        peak = torch.cuda.max_memory_allocated() - base
    return peak / img_bytes, dt


potentials = {
    "RDP": lambda: ppf.RelativeDifferencePotential(gamma=2.0, eps=1e-3),
    "log-cosh": lambda: ppf.LogCoshPotential(delta=0.05),
    "quadratic": lambda: ppf.QuadraticPotential(),
}

print(f"image {shape}, {args.mode}, peak memory in images, time in s")
print(f"{'prior':10s} {'neighbours':10s} {'method':13s} {'peak':>7s} {'time':>8s}")
for pname, make in potentials.items():
    for nb in ("axis", "full"):
        D = ppo.NeighbourDifference(shape, nb, voxel_size=(2.0, 2.0, 2.0), distance_weighting="inverse")
        prior = ppf.PairwisePrior(make(), neighbourhood=D, kappa=kappa)
        methods = {
            "value": prior,
            "gradient": prior.gradient,
            "hessian_diag": prior.hessian_diag,
            "majorizer": prior.separable_majorizer_curvature,
            "hvp": lambda z: prior.hessian_vec_prod(z, z),
        }
        for mname, fn in methods.items():
            peak, dt = measure(fn)
            print(f"{pname:10s} {nb + f' ({len(D.offsets)})':10s} {mname:13s} {peak:7.1f} {dt:8.3f}")
