
import numpy as np
import pyopencl as cl
import argparse

from pathlib import Path


class GPUBackend:

    def __init__(self, device_hint="NVIDIA"):

        self.tile_size = 16

        # Find the requested OpenCL GPU.
        selected_device = None

        for platform in cl.get_platforms():

            for device in platform.get_devices():

                if not (device.type & cl.device_type.GPU):
                    continue

                description = (
                    platform.name + " " + device.name
                ).lower()

                if device_hint.lower() in description:
                    selected_device = device
                    break

            if selected_device is not None:
                break

        if selected_device is None:
            raise RuntimeError(
                f"GPU not found: {device_hint}"
            )

        self.device = selected_device

        if (
            self.device.max_work_group_size < 256
            or min(self.device.max_work_item_sizes[:2]) < 16
            or self.device.local_mem_size < 2048
        ):
            raise RuntimeError(
                "Device does not support required tile size"
            )

        self.context = cl.Context([self.device])

        self.queue = cl.CommandQueue(self.context)

        root = Path(__file__).resolve().parents[1]

        kernel_path = root / "kernels/matmul.cl"

        kernel_source = kernel_path.read_text()

        self.program = cl.Program(
            self.context, kernel_source
        ).build()

        self.kernel = cl.Kernel(
            self.program, "matmul_gpu"
        )

        print("OpenCL GPU:", self.device.name)

    def matmul(self, A, B):

        A = np.ascontiguousarray(
            A, dtype=np.float32
        )

        B = np.ascontiguousarray(
            B, dtype=np.float32
        )

        if A.ndim != 2 or B.ndim != 2:
            raise ValueError("Inputs must be 2D")

        if A.size == 0 or B.size == 0:
            raise ValueError("Empty matrix")

        if A.shape[1] != B.shape[0]:
            raise ValueError("Incompatible dimensions")

        M, K = A.shape
        N = B.shape[1]

        C = np.empty((M, N), dtype=np.float32)

        mf = cl.mem_flags

        # Allocate buffers and copy input matrices.
        A_buffer = cl.Buffer(
            self.context,
            mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=A
        )

        B_buffer = cl.Buffer(
            self.context,
            mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=B
        )

        C_buffer = cl.Buffer(
            self.context,
            mf.WRITE_ONLY,
            C.nbytes
        )

        tile = self.tile_size

        global_size = (
            ((N + tile - 1) // tile) * tile,
            ((M + tile - 1) // tile) * tile
        )

        local_size = (tile, tile)

        # Execute the GPU kernel.
        self.kernel(
            self.queue,
            global_size,
            local_size,
            A_buffer,
            B_buffer,
            C_buffer,
            np.int32(M),
            np.int32(K),
            np.int32(N)
        )

        # Copy the result back to host memory.
        cl.enqueue_copy(
            self.queue,
            C,
            C_buffer,
            is_blocking=True
        )

        return C


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        default="NVIDIA"
    )

    args = parser.parse_args()

    gpu = GPUBackend(args.device)

    rng = np.random.default_rng(42)

    shapes = [
        (2, 3, 2),
        (64, 64, 64),
        (129, 257, 131),
        (256, 256, 256)
    ]

    for M, K, N in shapes:

        A = rng.random(
            (M, K), dtype=np.float32
        )

        B = rng.random(
            (K, N), dtype=np.float32
        )

        result = gpu.matmul(A, B)

        reference = A @ B

        np.testing.assert_allclose(
            result,
            reference,
            rtol=1e-4,
            atol=1e-4
        )

        error = np.max(
            np.abs(result - reference)
        )

        print(
            f"Shape {M}x{K}x{N}: PASSED "
            f"| Max error: {error:.8f}"
        )

    print("\nAll OpenCL GPU tests passed!")
