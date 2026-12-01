import torch
import torch.nn as nn


# Analyze
def analyze(name, layer, x):

    saved_tensors = []

    def pack_hook(tensor):
        saved_tensors.append(
            {
                "shape": tuple(tensor.shape),
                "size_bytes": tensor.numel() * tensor.element_size(),
                "dtype": str(tensor.dtype),
            }
        )
        return tensor

    def unpack_hook(tensor):
        return tensor

    # Enable gradient computation for the input.
    x = x.detach().requires_grad_(True)

    with torch.autograd.graph.saved_tensors_hooks(
        pack_hook=pack_hook, unpack_hook=unpack_hook
    ):
        y = layer(x)

        # Backward
        y.sum().backward()

        input_bytes = x.numel() * x.element_size()
        output_bytes = y.numel() * y.element_size()

        print(f"\n{name}")
        print(f"Input shape : {tuple(x.shape)}")
        print(f"Output shape : {tuple(y.shape)}")
        print(f"Input size : {input_bytes / 1024:.2f} KiB")
        print(f"Output size : {output_bytes / 1024:.2f} KiB")
        print(f"Ratio : {output_bytes / input_bytes:.2f}")

        print(f"Saved tensors ({len(saved_tensors)}):")
        for i, tensor in enumerate(saved_tensors):
            print(
                f"  [{i}] "
                f"Shape={tensor['shape']} "
                f"Size={tensor['size_bytes'] / 1024:.2f} KiB "
                f"Dtype={tensor['dtype']}"
            )


# Conv2d Expansion
x = torch.randn(1, 3, 16, 16)
conv = nn.Conv2d(3, 24, kernel_size=1)
analyze("Conv2d Expansion", conv, x)

# Conv2d Reduction
x = torch.randn(1, 24, 16, 16)
conv = nn.Conv2d(24, 8, kernel_size=3, stride=2, padding=1)
analyze("Conv2d Reduction", conv, x)

# Linear Expansion
x = torch.randn(1, 128)
linear = nn.Linear(128, 512)
analyze("Linear Expansion", linear, x)

# Linear Reduction
x = torch.randn(1, 512)
linear = nn.Linear(512, 32)
analyze("Linear Reduction", linear, x)

# Conv2d Chain: Expansion -> Reduction
x = torch.randn(1, 3, 16, 16)

conv_chain = nn.Sequential(
    nn.Conv2d(3, 24, kernel_size=1),
    nn.Conv2d(24, 8, kernel_size=3, stride=2, padding=1),
)

analyze("Conv2d Chain", conv_chain, x)
