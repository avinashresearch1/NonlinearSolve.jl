using SimpleNonlinearSolve
using SciMLBase
using Test

@testset "Singular correction" begin
    f(x, p) = @. (x + 1) * (x^2 + 1)
    for (u0, root) in ((0.0, -1.0), ([0.0, -1.0], [-1.0, -1.0]))
        prob = NonlinearProblem(f, u0)
        sol = solve(prob, SimpleHalley(); maxiters = 1)
        @test sol.u == root
        @test iszero(f(sol.u, nothing))

        sol = solve(prob, SimpleHalley())
        @test SciMLBase.successful_retcode(sol)
        @test sol.u == root
    end

    sol = solve(NonlinearProblem(f, -1.0), SimpleHalley())
    @test SciMLBase.successful_retcode(sol)
    @test sol.u == -1.0
end

@testset "Overflowing Halley correction" begin
    f(x, p) = 1.0e200 + x
    prob = NonlinearProblem(f, 0.0)
    sol = solve(prob, SimpleHalley(); maxiters = 1)
    @test sol.u == -1.0e200
    @test iszero(f(sol.u, nothing))
end

@testset "Nonfinite Newton direction" begin
    f(x, p) = 1.0 + 1.0e-320 * x
    sol = solve(NonlinearProblem(f, 0.0), SimpleHalley())
    @test sol.retcode == SciMLBase.ReturnCode.Unstable
    @test iszero(sol.u)
    @test sol.resid == 1.0
end

@testset "Parameter reinitialization" begin
    f(x, p) = @. x + p * x^2 - 1
    alg = SimpleHalley()
    for u0 in (1.0, [1.0])
        prob = NonlinearProblem(f, u0, 1.0)
        cache = init(prob, alg; maxiters = 1)
        first = solve!(cache)
        SciMLBase.reinit!(cache, u0; p = 2.0)
        reinitialized = solve!(cache)
        fresh = solve(remake(prob; p = 2.0), alg; maxiters = 1)
        @test reinitialized.u ≈ fresh.u
        @test !(reinitialized.u ≈ first.u)
        if u0 isa Vector
            @test only(reinitialized.u) ≈ 11 / 21
        end
    end
end
