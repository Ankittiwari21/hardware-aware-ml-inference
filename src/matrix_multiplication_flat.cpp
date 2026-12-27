
#include <iostream>
#include <vector>
#include <stdexcept>

using namespace std;

vector<float> matmul_flat(
    const vector<float>& A,
    const vector<float>& B,
    int M, int K, int N
) {
    // A dimensions: M x K
    
    // B dimensions: K x N

    // Output dimensions: M x N

    
    // check the sizes of A and B.
    // Throw invalid_argument for invalid inputs.
    
if (M <= 0 || K <= 0 || N <= 0)
    throw invalid_argument("Dimensions must be positive");

if (A.size() != static_cast<size_t>(M) * K)
    throw invalid_argument("Size of A must be M * K");

if (B.size() != static_cast<size_t>(K) * N)
    throw invalid_argument("Size of B must be K * N");

    
    // containing M * N zeros.
    vector<float> result(M * N, 0.0f);

    
    // Calculate the flat indices for A, B and result.
    // Accumulate the corresponding products.
       for (int i = 0; i < M; i++) {          // row of A
        for (int j = 0; j < N; j++) {      // column of B
            for (int k = 0; k < K; k++) {  // shared size
                result[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }

    

    return result;
}

int main() {
    vector<float> A = {1, 2, 3, 4, 5, 6};
    vector<float> B = {7, 8, 9, 10, 11, 12};

    int M = 2;
    int K = 3;
    int N = 2;

    vector<float> result = matmul_flat(A, B, M, K, N);

    for (float value : result) {
        cout << value << " ";
    }

    return 0;
}
