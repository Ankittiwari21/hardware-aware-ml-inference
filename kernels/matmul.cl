
#define TILE_SIZE 16

__kernel void matmul_gpu(
    __global const float* A,
    __global const float* B,
    __global float* C,
    const int M,
    const int K,
    const int N
) {
    int col = get_global_id(0);
    int row = get_global_id(1);

    int local_col = get_local_id(0);
    int local_row = get_local_id(1);

    __local float tile_A[TILE_SIZE][TILE_SIZE];
    __local float tile_B[TILE_SIZE][TILE_SIZE];

    float sum = 0.0f;

    for (int t = 0; t < K; t += TILE_SIZE) {

        int a_col = t + local_col;
        int b_row = t + local_row;

        // Load a tile of A into local memory.
        if (row < M && a_col < K)
            tile_A[local_row][local_col] =
                A[row * K + a_col];
        else
            tile_A[local_row][local_col] = 0.0f;

        // Load a tile of B into local memory.
        if (b_row < K && col < N)
            tile_B[local_row][local_col] =
                B[b_row * N + col];
        else
            tile_B[local_row][local_col] = 0.0f;

        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < TILE_SIZE; k++) {
            sum += tile_A[local_row][k] *
                   tile_B[k][local_col];
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}
