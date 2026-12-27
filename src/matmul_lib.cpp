
extern "C" {

    __declspec(dllexport)
    void matmul_cpu(
        const float* A,
        const float* B,
        float* C,
        int M,
        int K,
        int N
    ) {
        // A: input array of M * K floats
        // B: input array of K * N floats
        // C: preallocated output array of M * N floats

        // Caller must provide valid pointers,
        // positive dimensions and valid buffer sizes.

        
        // of C to zero.
        for (int i = 0; i < M * N; i++) {
              C[i] = 0.0f;
}

        
        // loops from your flat matrix implementation.

        // Accumulate multiplication results into C.
        for (int i = 0; i < M; i++) {          // row of A
        for (int j = 0; j < N; j++) {      // column of B
            for (int k = 0; k < K; k++) {  // shared size
                C[i*N+j]+= A[i * K + k] * B[k * N + j];
            }
        }
    }
} 

__declspec(dllexport)
void matmul_cpu_optimized(
    const float* A,
    const float* B,
    float* C,
    int M,
    int K,
    int N
) {
    // Input: A (M x K), B (K x N)
    // Output: C (M x N)

    
    for (int i = 0; i < M * N; i++) {
              C[i] = 0.0f;
}

   
    // i -> j -> k to i -> k -> j.
    for (int i = 0; i < M; i++) {            // row of A
        for (int k = 0; k < K; k++) {        // shared size
            float a = A[i * K + k];          // same for every j
            for (int j = 0; j < N; j++) {    // column of B
                C[i * N + j] += a * B[k * N + j];
            }
        }
    }

    
}


}
