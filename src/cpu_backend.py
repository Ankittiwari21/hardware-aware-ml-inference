
import ctypes
import numpy as np
from pathlib import Path

# Locate and load the DLL.
dll_path = Path("src\matmul64.dll").resolve().parent / "matmul64.dll"
lib = ctypes.CDLL(str(dll_path))

# Define a contiguous 2D float32 array argument.
FloatArray = np.ctypeslib.ndpointer(
    dtype=np.float32,
    ndim=2,
    flags="C_CONTIGUOUS"
)

# Specify the C++ function's parameter types.
lib.matmul_cpu.argtypes = [
    FloatArray,
    FloatArray,
    FloatArray,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int
]

# The C++ function returns void.
lib.matmul_cpu.restype = None


def matmul_cpp(A, B):

    # Convert inputs to contiguous float32 arrays.
    A = np.ascontiguousarray(A, dtype=np.float32)
    B = np.ascontiguousarray(B, dtype=np.float32)

    # TODO 1: Validate that both inputs are 2D,
    # nonempty matrices with compatible dimensions.
    if A.ndim!= 2 or B.ndim!= 2:
        raise ValueError("Inputs must be 2D")

    if A.size == 0 or B.size == 0:
     raise ValueError("Matrices must not be empty")

    if A.shape[1] !=B.shape[0]:
        raise ValueError("Incompatible dimensions")

    # TODO 2: Extract M, K and N using .shape
    M,K=A.shape
    N=B.shape[1]

    # TODO 3: Create an output matrix C of shape
    # (M, N) with dtype=np.float32
    C=np.zeros((M,N),dtype=np.float32)

    # Call the compiled C++ function.
    # Uncomment after completing the TODOs.
    lib.matmul_cpu(A, B, C, M, K, N)

    # TODO 4: Return C.
    return C


if __name__ == "__main__":

    A = [[1, 2, 3], [4, 5, 6]]
    B = [[7, 8], [9, 10], [11, 12]]

    result = matmul_cpp(A, B)

    print("C++ result:")
    print(result)

    print("NumPy reference:")
    print(np.matmul(A, B))

    np.testing.assert_allclose(result, np.matmul(A, B))

    print("Test passed!")
