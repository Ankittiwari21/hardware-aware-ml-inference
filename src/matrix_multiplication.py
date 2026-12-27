
def matmul_naive(A, B):
    """
    Multiply two matrices from scratch.

    Input:
        A: Non-empty rectangular 2D list
        B: Non-empty rectangular 2D list

    Output:
        C: Resultant matrix as a 2D list
    """

    # TODO 1: Determine dimensions of A and B.
    row_A=len(A)
    col_A=len(A[0])

    row_B=len(B)
    col_B=len(B[0])

    # TODO 2: Check whether the matrices can be multiplied.
    # Raise ValueError for incompatible dimensions.
    if col_A!=row_B:
        raise ValueError("invalid dimension")

    # TODO 3: Initialize the result matrix with zeros.
    result=[]
    for i in range(row_A):
        row=[0]*col_B
        result.append(row)



    # TODO 4: Calculate each element of the result matrix.
    for i in range(row_A):              
        for j in range(col_B):          
            for k in range(row_B):    
                result[i][j] += A[i][k] * B[k][j]

    # TODO 5: Return the result matrix.

    return result


if __name__ == "__main__":

    assert matmul_naive(
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
) == [[19, 22], [43, 50]]

assert matmul_naive(
    [[1, 2, 3], [4, 5, 6]],
    [[1], [2], [3]]
) == [[14], [32]]

assert matmul_naive([[5]], [[4]]) == [[20]]

assert matmul_naive([[0, 0]], [[2], [3]]) == [[0]]

try:
    matmul_naive([[1, 2]], [[3, 4]])
except ValueError:
    pass
else:
    raise AssertionError("Invalid dimensions not detected")

print("All tests passed!")
