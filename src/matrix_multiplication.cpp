
#include <iostream>
#include <vector>
#include <stdexcept>

using namespace std;

vector<vector<float>> matmul_naive(
    const vector<vector<float>>& A,
    const vector<vector<float>>& B
) {
    if (A.empty() || B.empty())
    throw invalid_argument("Matrices must not be empty");
    // Determine rows and columns of A and B.
    int row_A=A.size();
    int col_A=A[0].size();

    int row_B=B.size();
    int col_B=B[0].size();

    //  Check dimension compatibility.
    // Throw invalid_argument if incompatible.
    if (col_A != row_B)
        throw invalid_argument("Columns of A must equal rows of B");

    //  Initialize the output matrix with zeros.
    // Its dimensions should be rows_A x columns_B.
    vector<vector<float>> result(
    row_A, vector<float>(col_B, 0.0f)
);

    //  Implement multiplication using three loops.
    for (int i = 0; i < row_A; i++){
        for (int j = 0; j < col_B; j++){
            for (int k = 0; k < row_B; k++){
                result[i][j] += A[i][k] * B[k][j];
            }    
        }        
    }
    // Return the resulting matrix.
    

    return result;
}

int main() {

    vector<vector<float>> A = {
        {1, 2},
        {3, 4}
    };

    vector<vector<float>> B = {
        {5, 6},
        {7, 8}
    };

    vector<vector<float>> result = matmul_naive(A, B);

    for (const auto& row : result) {
        for (float value : row) {
            cout << value << " ";
        }
        cout << endl;
    }

    return 0;
}
