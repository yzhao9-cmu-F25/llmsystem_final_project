"""Compare causal FP32 attention core calls on the V100 lab benchmark shape."""

from statistics import median
import time

from project.benchmark_attention import CudaKernelOps, attention, minitorch, np, torch
from project.flash_attention import FlashAttention


def timed(operation):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = operation()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


def main():
    shape = (1, 8, 512, 32)
    batch, heads, length, _ = shape
    backend = minitorch.TensorBackend(CudaKernelOps)
    rng = np.random.default_rng(1234)
    arrays = [rng.standard_normal(shape).astype(np.float32) for _ in range(4)]

    def mini(array):
        return minitorch.tensor_from_numpy(array.copy(), backend=backend)

    q, k, v, dout = map(mini, arrays)
    for tensor in (q, k, v):
        tensor.requires_grad_(True)
    causal_mask = np.triu(np.ones((length, length), dtype=np.float32), 1) * -1e8
    mask = mini(np.broadcast_to(causal_mask, (batch, heads, length, length)))
    pad = minitorch.zeros((batch, 1, 1, length), backend=backend)

    flash = FlashAttention(shape, causal=True)
    flash.upload(*map(torch.from_numpy, arrays[:3]))
    expected_out = flash.forward()[0].cpu().numpy()
    expected_grads = [g.cpu().numpy() for g in flash.backward(torch.from_numpy(arrays[3]))]

    print(f"{torch.cuda.get_device_name()} | shape={shape} | causal FP32")
    print("implementation forward_ms backward_ms")
    for mode in ("flash", "unfused", "hw4_fused_softmax"):
        samples = []
        for iteration in range(7):
            if mode == "flash":
                _, forward_ms = timed(flash.forward)
                _, backward_ms = timed(flash.backward)
            else:
                for tensor in (q, k, v):
                    tensor.zero_grad_()
                out, forward_ms = timed(
                    lambda: attention(q, k, v, mask, pad, mode == "hw4_fused_softmax")
                )
                _, backward_ms = timed(lambda: out.backward(dout))
                if iteration == 0:
                    np.testing.assert_allclose(out.to_numpy(), expected_out, rtol=1e-4, atol=1e-5)
                    for tensor, grad in zip((q, k, v), expected_grads):
                        np.testing.assert_allclose(tensor.grad.to_numpy(), grad, rtol=1e-3, atol=1e-4)
            if iteration >= 2:
                samples.append((forward_ms, backward_ms))
        forward, backward = map(median, zip(*samples))
        print(f"{mode} {forward:.3f} {backward:.3f}", flush=True)


if __name__ == "__main__":
    main()
