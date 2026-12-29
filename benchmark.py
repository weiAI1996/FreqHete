"""Measure decoder throughput or count operations for the XiongAn comparisons."""

import argparse
import json

import torch
from torch import nn

from evaluate import GROUPS
from freqhete.weights import load_model


class NativeModel(nn.Module):
    """Use the same timing boundary as Table 1."""

    def __init__(self, profile, device):
        super().__init__()
        self.model = load_model(profile, device=device)

    def forward(self, a, b):
        return self.model.native_logits(a, b)


@torch.no_grad()
def timing(model, inputs, warmup, iterations):
    torch.backends.cudnn.benchmark = True
    for _ in range(warmup):
        model(*inputs)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    durations = []
    for _ in range(iterations):
        start.record()
        model(*inputs)
        end.record()
        torch.cuda.synchronize()
        durations.append(start.elapsed_time(end))
    durations.sort()
    # The original benchmark used the upper middle observation for an even sample.
    median = durations[iterations // 2]
    return dict(
        gpu=torch.cuda.get_device_name(),
        warmup=warmup,
        iterations=iterations,
        median_ms=median,
        fps=1000 / median,
        p95_ms=durations[int(0.95 * iterations)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=GROUPS["components"], default="xiongan")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--macs", action="store_true", help="Also run THOP for the paper MAC count")
    parser.add_argument("--counts-only", action="store_true", help="Skip timing and use the CPU")
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("Use nonnegative warmup and positive iterations")
    if not args.counts_only and not torch.cuda.is_available():
        parser.error("Timing requires CUDA. Use --counts-only for CPU.")
    device = "cpu" if args.counts_only else "cuda"
    torch.manual_seed(0)
    model = NativeModel(args.profile, device).eval()
    inputs = tuple(torch.randn(1, 3, 512, 512, device=device) for _ in range(2))
    result = dict(
        profile=args.profile,
        parameters=sum(p.numel() for p in model.parameters()),
        torch_version=str(torch.__version__),
        input_shape=list(inputs[0].shape),
    )
    if not args.counts_only:
        result.update(timing(model, inputs, args.warmup, args.iterations))
    if args.macs:
        try:
            from thop import profile
        except ImportError:
            parser.error("Install the optional thop package to use --macs")
        macs, _ = profile(model, inputs=inputs, verbose=False)
        result["thop_macs"] = int(macs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
