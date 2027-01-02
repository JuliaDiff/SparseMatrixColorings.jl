module SparseMatrixColoringsGPUArraysExt

using GPUArrays: AbstractGPUSparseMatrix
using SparseArrays: SparseMatrixCSC, nonzeros
import SparseMatrixColorings as SMC

SMC.matrix_versions(A::AbstractGPUSparseMatrix) = (A,)

## Compression (slow, through CPU)

function copy_compressed(A::AbstractGPUSparseMatrix, B::AbstractMatrix)
    return copyto!(similar(nonzeros(A), eltype(B), size(B)), B)
end

function SMC.compress(
    A::AbstractGPUSparseMatrix, result::SMC.AbstractColoringResult{structure,:column}
) where {structure}
    A_cpu = SparseMatrixCSC(A)
    B_cpu = SMC.compress(A_cpu, result)
    return copy_compressed(A, B_cpu)
end

function SMC.compress(
    A::AbstractGPUSparseMatrix, result::SMC.AbstractColoringResult{structure,:row}
) where {structure}
    A_cpu = SparseMatrixCSC(A)
    B_cpu = SMC.compress(A_cpu, result)
    return copy_compressed(A, B_cpu)
end

function SMC.compress(
    A::AbstractGPUSparseMatrix, result::SMC.AbstractColoringResult{structure,:bidirectional}
) where {structure}
    A_cpu = SparseMatrixCSC(A)
    Br_cpu, Bc_cpu = SMC.compress(A_cpu, result)
    return copy_compressed(A, Br_cpu), copy_compressed(A, Bc_cpu)
end

## Decompression

function SMC.decompress!(
    A::AbstractGPUSparseMatrix,
    B::AbstractMatrix,
    result::SMC.TreeSetColoringResult,
    uplo::Symbol=:F,
)
    return throw(
        SMC.UnsupportedDecompressionError(
            "Symmetric decompression by substitution is not supported on GPU matrices"
        ),
    )
end

function SMC.decompress!(
    A::AbstractGPUSparseMatrix,
    Br::AbstractMatrix,
    Bc::AbstractMatrix,
    result::SMC.TreeSetBicoloringResult,
)
    return throw(
        SMC.UnsupportedDecompressionError(
            "Bidirectional decompression by substitution is not supported on GPU matrices"
        ),
    )
end

end
