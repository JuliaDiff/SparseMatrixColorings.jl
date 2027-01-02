# CPU-backed GPU arrays, to test the GPUArrays extension without a GPU.
# Decompression is not covered because it is implemented by each GPU backend.
using JLArrays: JLArrays, JLSparseMatrixCSC, JLSparseMatrixCSR
using LinearAlgebra
using SparseArrays
using SparseMatrixColorings
using StableRNGs
using Test

include("utils.jl")

JLArrays.allowscalar(false)

rng = StableRNG(63)

algo = GreedyColoringAlgorithm(; postprocessing=false, decompression=:direct)

asymmetric_params = [(10, 20, 0.0), (10, 20, 0.2), (20, 10, 0.4), (100, 200, 0.03)]
symmetric_params = [(10, 0.0), (10, 0.4), (100, 0.03)]

@testset "$T" for T in (JLSparseMatrixCSC, JLSparseMatrixCSR)
    @testset "Nonsymmetric, $partition" for partition in (:column, :row, :bidirectional)
        problem = ColoringProblem(; structure=:nonsymmetric, partition)
        @testset "$((; m, n, p))" for (m, n, p) in asymmetric_params
            A = T(sprand(rng, m, n, p))
            test_gpu_compression(A, coloring(A, problem, algo))
        end
    end
    @testset "Symmetric, column" begin
        problem = ColoringProblem(; structure=:symmetric, partition=:column)
        @testset "$((; n, p))" for (n, p) in symmetric_params
            A = T(sparse(Symmetric(sprand(rng, n, n, p))))
            test_gpu_compression(A, coloring(A, problem, algo))
        end
    end
end;
