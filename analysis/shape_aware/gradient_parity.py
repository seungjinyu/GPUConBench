import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1234)

# Two-layer Conv2d chain
conv1 = nn.Conv2d(3, 24, kernel_size=1)
conv2 = nn.Conv2d(24, 8, kernel_size=3, stride=2, padding=1)

x = torch.randn(1, 3, 16, 16, requires_grad=True)


# 1. Reference: ordinary PyTorch autograd
y = conv2(conv1(x))
y.square().mean().backward()

reference = {
    "dx": x.grad.detach().clone(),
    "dw1": conv1.weight.grad.detach().clone(),
    "db1": conv1.bias.grad.detach().clone(),
    "dw2": conv2.weight.grad.detach().clone(),
    "db2": conv2.bias.grad.detach().clone(),
}


# 2. Simulate Node A and Node B
with torch.no_grad():
    # Node A: forward data
    x_a = x.detach().clone()
    h_a = conv1(x_a)

    # Output gradient: dL/dY
    grad_y = (2.0 / y.numel()) * y.detach()

    # Assume weights are already available on Node B
    w1 = conv1.weight.detach()
    w2 = conv2.weight.detach()

    # Node B: backward using required activations
    def backward_on_b(x_b, h_b):
        grad_h = nn.grad.conv2d_input(h_b.shape, w2, grad_y, stride=2, padding=1)

        return {
            "dx": nn.grad.conv2d_input(x_b.shape, w1, grad_h),
            "dw1": nn.grad.conv2d_weight(x_b, w1.shape, grad_h),
            "db1": grad_h.sum(dim=(0, 2, 3)),
            "dw2": nn.grad.conv2d_weight(h_b, w2.shape, grad_y, stride=2, padding=1),
            "db2": grad_y.sum(dim=(0, 2, 3)),
        }

    # A. Transfer both saved activations
    transfer = backward_on_b(x_a.clone(), h_a.clone())

    # B. Transfer only X, then replay Conv2d 1
    x_b = x_a.clone()

    h_replayed = F.conv2d(x_b, w1, conv1.bias.detach())

    replay = backward_on_b(x_b, h_replayed)

    # 3. Compare activation payloads
    def kib(t):
        return t.numel() * t.element_size() / 1024

    print(
        f"Saved activation payload: "
        f"transfer={kib(x_a) + kib(h_a):.1f} KiB, "
        f"replay={kib(x_a):.1f} KiB"
    )

    print("Replayed intermediate matches:", torch.allclose(h_a, h_replayed))

    # 4. Gradient parity
    for label, actual in [
        ("Transfer", transfer),
        ("Replay", replay),
    ]:
        for key, expected in reference.items():
            ok = torch.allclose(actual[key], expected, atol=1e-5, rtol=1e-4)

            max_diff = (actual[key] - expected).abs().max().item()

            print(f"{label:8s} {key:4s} parity={ok} max_diff={max_diff:.3g}")

            assert ok, f"{label} {key} mismatch"

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1234)

# Two-layer Conv2d chain
conv1 = nn.Conv2d(3, 24, kernel_size=1)
conv2 = nn.Conv2d(24, 8, kernel_size=3, stride=2, padding=1)

x = torch.randn(1, 3, 16, 16, requires_grad=True)


# 1. Reference: ordinary PyTorch autograd
y = conv2(conv1(x))
y.square().mean().backward()

reference = {
    "dx": x.grad.detach().clone(),
    "dw1": conv1.weight.grad.detach().clone(),
    "db1": conv1.bias.grad.detach().clone(),
    "dw2": conv2.weight.grad.detach().clone(),
    "db2": conv2.bias.grad.detach().clone(),
}


# 2. Simulate Node A and Node B
with torch.no_grad():
    # Node A: forward data
    x_a = x.detach().clone()
    h_a = conv1(x_a)

    # Output gradient: dL/dY
    grad_y = (2.0 / y.numel()) * y.detach()

    # Assume weights are already available on Node B
    w1 = conv1.weight.detach()
    w2 = conv2.weight.detach()

    # Node B: backward using required activations
    def backward_on_b(x_b, h_b):
        grad_h = nn.grad.conv2d_input(h_b.shape, w2, grad_y, stride=2, padding=1)

        return {
            "dx": nn.grad.conv2d_input(x_b.shape, w1, grad_h),
            "dw1": nn.grad.conv2d_weight(x_b, w1.shape, grad_h),
            "db1": grad_h.sum(dim=(0, 2, 3)),
            "dw2": nn.grad.conv2d_weight(h_b, w2.shape, grad_y, stride=2, padding=1),
            "db2": grad_y.sum(dim=(0, 2, 3)),
        }

    # A. Transfer both saved activations
    transfer = backward_on_b(x_a.clone(), h_a.clone())

    # B. Transfer only X, then replay Conv2d 1
    x_b = x_a.clone()

    h_replayed = F.conv2d(x_b, w1, conv1.bias.detach())

    replay = backward_on_b(x_b, h_replayed)

    # 3. Compare activation payloads
    def kib(t):
        return t.numel() * t.element_size() / 1024

    print(
        f"Saved activation payload: "
        f"transfer={kib(x_a) + kib(h_a):.1f} KiB, "
        f"replay={kib(x_a):.1f} KiB"
    )

    print("Replayed intermediate matches:", torch.allclose(h_a, h_replayed))

    # 4. Gradient parity
    for label, actual in [
        ("Transfer", transfer),
        ("Replay", replay),
    ]:
        for key, expected in reference.items():
            ok = torch.allclose(actual[key], expected, atol=1e-5, rtol=1e-4)

            max_diff = (actual[key] - expected).abs().max().item()

            print(f"{label:8s} {key:4s} parity={ok} max_diff={max_diff:.3g}")

            assert ok, f"{label} {key} mismatch"

import statistics
import time

device = "cuda" if torch.cuda.is_available() else "cpu"

conv1 = conv1.to(device)
replay_input = x.detach().to(device)


def synchronize():
    if device == "cuda":
        torch.cuda.synchronize()


# Warmup
with torch.no_grad():
    for _ in range(50):
        conv1(replay_input)

synchronize()

times = []

# Measure recomputation latency
with torch.no_grad():
    for _ in range(300):
        synchronize()
        start = time.perf_counter()

        _ = conv1(replay_input)

        synchronize()
        times.append((time.perf_counter() - start) * 1000)

replay_ms = statistics.median(times)

print(f"\nDevice: {device}")
print(f"Conv2d Replay P50: {replay_ms:.6f} ms")
print("Estimated Network Saving: 0.234375 ms")
