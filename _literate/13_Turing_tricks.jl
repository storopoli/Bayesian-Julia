# # Computational Tricks with Turing \\ (Non-Centered Parametrization \\ and QR Decomposition)

# There are some computational tricks that we can employ with Turing.
# I will cover here three computational tricks:

# 1. **QR Decomposition**
# 2. **Non-Centered Parametrization**
# 3. **Changing the Automatic Differentiation Backend**

# The first two have the same idea behind them: the sampler has a hard time with some posterior geometries, so we
# rewrite the model in a way that is easier for the sampler, and then transform the parameters back to the ones that we care about.

# ## QR Decomposition

# Back in "Linear Algebra 101" we've learned that any matrix (even rectangular ones) can be factored
# into the product of two matrices:

# * $\mathbf{Q}$: a matrix with orthonormal columns (its columns are orthogonal unit vectors, meaning $\mathbf{Q}^T \cdot \mathbf{Q} = \mathbf{I}$).
# * $\mathbf{R}$: an upper triangular matrix.

# This is commonly known as the [**QR Decomposition**](https://en.wikipedia.org/wiki/QR_decomposition):

# $$ \mathbf{A} = \mathbf{Q} \cdot \mathbf{R} $$

# Let me show you an example with a random matrix $\mathbf{A} \in \mathbb{R}^{3 \times 2}$:

using Random: seed!
seed!(123)

A = rand(3, 2)

# Now let's factor `A` using `LinearAlgebra`'s `qr()` function:

using LinearAlgebra

Q, R = qr(A)
Q = Matrix(Q)

#-

R

# `Q` is a 3x2 matrix, the same size as `A`, and `R` is a 2x2 upper triangular matrix.
# This is the "thin" QR decomposition. There is also a "fat" one in which `Q` is a square 3x3 matrix and `R` is 3x2 with a last row full of zeros.
# They give the same product, but the fat one is a waste of memory. Imagine `Q` for a dataset with 10,000 rows:
# it would be a 10,000x10,000 matrix.
# Let's check that the product gives us `A` back:

Q * R ≈ A

# And that the columns of `Q` are orthonormal, $\mathbf{Q}^T \cdot \mathbf{Q} = \mathbf{I}$ (identity matrix):

Q' * Q ≈ I

# This is nice. But what can we do with QR decomposition? When the columns of $\mathbf{X}$, *i.e.* the independent variables, are strongly
# correlated, so are their coefficients in the posterior: if one goes up the other can go down and the predictions barely change.
# The posterior becomes a long and narrow valley that HMC or other MCMC samplers have to explore with lots of tiny steps.
# If we replace $\mathbf{X}$ with $\mathbf{Q}$, which has uncorrelated columns, the valley becomes a nice round bowl.

# Let's see it in action. We go back to the `kidiq` example in [6. **Bayesian Linear Regression**](/pages/06_linear_reg/), with the same model
# and the same centered variables in the same units:

using Turing
using Statistics: mean, std
setprogress!(false) # hide

@model function linreg(X, y)
    #priors
    α ~ Normal(100, 15)
    β ~ filldist(Normal(0, 10), size(X, 2))
    σ ~ Exponential(20)

    #likelihood
    y ~ MvNormal(α .+ X * β, σ^2 * I)
end;

# But I will add one more variable. Maybe the relationship between the mother's age and the child's IQ is not a straight line, so let's
# include the square of the mother's age:

using CSV
using DataFrames

url = "https://raw.githubusercontent.com/storopoli/Bayesian-Julia/master/datasets/kidiq.csv"
kidiq = CSV.read(download(url), DataFrame)

mom_iq = kidiq.mom_iq ./ 15     # one unit is 15 IQ points
mom_age = kidiq.mom_age ./ 5    # one unit is 5 years
X = [kidiq.mom_hs mom_iq mom_age mom_age .^ 2]
X = X .- mean(X; dims=1)
y = kidiq.kid_score

round.(cor(X); digits=2)

# Age and age squared have a correlation of almost 1, since between 17 and 29 years the curve of $x^2$ is almost a straight line.
# This is the kind of problem that we are looking for.

# Now let's do the QR decomposition of the data matrix. I will also multiply $\mathbf{Q}$ by $\sqrt{n-1}$ and divide $\mathbf{R}$ by
# the same number, where $n$ is the number of rows of $\mathbf{X}$. This is not a part of the QR decomposition. It is a convenient
# choice, because the columns of $\mathbf{X}$ are centered, and then the columns of the new $\mathbf{Q}^*$ are uncorrelated and have
# all a standard deviation of 1:

# $$
# \begin{aligned}
# \mathbf{X} &= \mathbf{Q}^* \cdot \mathbf{R}^* \\
# \mathbf{Q}^* &= \mathbf{Q} \cdot \sqrt{n - 1} \\
# \mathbf{R}^* &= \frac{1}{\sqrt{n - 1}} \cdot \mathbf{R}\\
# \boldsymbol{\mu}
# &= \alpha + \mathbf{X} \cdot \boldsymbol{\beta}
# \\
# &= \alpha + \mathbf{Q}^* \cdot (\mathbf{R}^* \cdot \boldsymbol{\beta})
# \\
# &= \alpha + \mathbf{Q}^* \cdot \widetilde{\boldsymbol{\beta}}
# \\
# \end{aligned}
# $$

# where $\boldsymbol{\mu}$ is the mean of the likelihood. Then we can recover the original $\boldsymbol{\beta}$ with:

# $$ \boldsymbol{\beta} = \mathbf{R}^{*-1} \cdot \widetilde{\boldsymbol{\beta}} $$

n = size(X, 1)
Q, R = qr(X)
Q_ast = Matrix(Q) * sqrt(n - 1)
R_ast = R / sqrt(n - 1);

# In Turing, we can use the same `linreg` with a different data matrix, so the sampler, the number of iterations and the number of chains stay the same
# (the prior does not, as we will see below). The first call is only for Julia to compile everything,
# otherwise the first model would pay for it:

sample(linreg(X, y), NUTS(), MCMCThreads(), 10, 4; verbose=false)

chain = sample(linreg(X, y), NUTS(), MCMCThreads(), 1_000, 4)
chain_qr = sample(linreg(Q_ast, y), NUTS(), MCMCThreads(), 1_000, 4);

# Let's compare the two. Seconds depend on my computer, so I also show the average number of leapfrog steps that NUTS took
# for each draw, which is what costs time, and the smallest effective sample size among the parameters that each model samples:

using FlexiChains

function performance(chain)
    (;
        seconds=maximum(FlexiChains.sampling_time(chain)),
        steps_per_draw=mean(chain[:n_steps]),
        min_ess=minimum(DataFrame(summarystats(chain)).ess_bulk),
    )
end

DataFrame([(; model="X", performance(chain)...), (; model="QR", performance(chain_qr)...)])

# With the original data matrix NUTS needs around 4 times more steps for each draw, and it still gives us fewer effective samples.
# All of that only by changing the data matrix.

# \note{
# Don't forget to center your variables, with or without QR. Without centering, the coefficients are also correlated with the intercept
# and the columns of $\mathbf{Q}$ are no longer uncorrelated. If your independent variables are not strongly correlated, like in the original model with `mom_hs`, `mom_iq` and `mom_age`,
# then centering alone already does most of the job and QR won't make much of a difference.
# }

# Now we have to reconstruct our $\boldsymbol{\beta}$s. We do it for every draw of $\widetilde{\boldsymbol{\beta}}$, and compare the 95% credible intervals
# with the ones from the original model:

β = vec(chain[@varname(β)])                       # a vector with 4,000 draws of β
β_qr = [R_ast \ β̃ for β̃ in vec(chain_qr[@varname(β)])]

intervals(β) = [round.(quantile(getindex.(β, k), [0.025, 0.975]); digits=1) for k in 1:4]
DataFrame(;
    variable=["mom_hs", "mom_iq", "mom_age", "mom_age²"], X=intervals(β), QR=intervals(β_qr)
)

# The intervals for `mom_hs` and `mom_iq` are practically the same, and they agree with what we found in
# [6. **Bayesian Linear Regression**](/pages/06_linear_reg/). But look at the two terms for age: the intervals in the QR version are more than twice as
# wide. What happened?

# There is a price for this trick. Our prior is $\text{Normal}(0, 10)$ for each one of the coefficients, but in the QR version the coefficients are $\widetilde{\boldsymbol{\beta}}$
# and not $\boldsymbol{\beta}$. So we **have changed the prior** for $\boldsymbol{\beta}$. When the data have a lot to say about a coefficient this doesn't matter, like in
# `mom_hs` and `mom_iq`. But the data cannot separate age from age squared, and there the prior makes a difference.

# In this case it is not a problem, because neither coefficient means anything without the other. What matters is the curve that they make together.
# Let's plot the expected IQ for a child with an average mother of different ages, with both models:

using CairoMakie
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))

ages = 17:0.5:29
function curve(α, β, age)
    α + β[3] * (age / 5 - mean(mom_age)) + β[4] * ((age / 5)^2 - mean(mom_age .^ 2))
end

f = Figure()
ax = Axis(f[1, 1]; xlabel="mother's age (years)", ylabel="expected child's IQ")
for (label, α, β) in [("X", vec(chain[:α]), β), ("QR", vec(chain_qr[:α]), β_qr)]
    curves = [curve.(α, β, age) for age in ages]
    band!(ax, ages, quantile.(curves, 0.025), quantile.(curves, 0.975); alpha=0.3, label)
    lines!(ax, ages, median.(curves); label)
end
axislegend(ax; position=:lt, merge=true)
save(joinpath(@OUTPUT, "qr_curves.svg"), f); # hide

# \figalt{Expected child's IQ as a function of the mother's age for both models. The two curves are almost the same, rising slightly from around 85 to around 88, and the QR band is wider at the youngest and oldest ages}{qr_curves}
# \center{*Posterior median and 95% credible interval for the expected IQ in both models*} \\

# The two models tell the same story: the line goes up a bit and we are very unsure about it. They only disagree at the youngest and oldest
# ages, where there are few mothers. There the QR version is less certain, since its prior allows more curvature in the age terms.

# So use QR when your independent variables are strongly correlated and you don't have strong prior information about their individual coefficients. If you do have it,
# you want your prior on $\boldsymbol{\beta}$ and not on $\widetilde{\boldsymbol{\beta}}$, and then you should stay with the original $\mathbf{X}$.

# ## Non-Centered Parametrization

# Now let us explore **Non-Centered Parametrization** (NCP). This is useful when the posterior's
# geometry is very difficult to explore, with regions in which the HMC sampler would need very different step sizes $\epsilon$. I've shown one of the most infamous
# cases in [5. **Markov Chain Monte Carlo (MCMC)**](/pages/05_MCMC/): Neal's Funnel (Neal, 2003):

funnel_y = rand(Normal(0, 3), 10_000)
funnel_x = rand(Normal(), 10_000) .* exp.(funnel_y / 2)

limits = (-50, 50, -12, 12)
f = Figure()
ax = Axis(f[1, 1]; xlabel="x", ylabel="y", limits)
scatter!(ax, funnel_x, funnel_y; color=(:steelblue, 0.3), markersize=5)
save(joinpath(@OUTPUT, "funnel.png"), f; px_per_unit=2); # hide

# \figalt{Scatter plot of Neal's funnel: wide at the top and very narrow at the bottom}{funnel}
# \center{*Neal's Funnel*} \\

# In the upper part of the funnel there is plenty of space and HMC can take big steps. In the lower part, the neck, the
# space is so narrow that HMC needs tiny steps, otherwise it crashes into the walls. But HMC has a single step size $\epsilon$ for the whole posterior.
# If it is small enough for the neck, it takes forever to explore the top. If it is good for the top, it will never enter the neck.

# To see the devil's funnel (how it is known in some Bayesian circles) in action, let's code it in Turing and then sample:

@model function funnel()
    y ~ Normal(0, 3)
    x ~ Normal(0, exp(y / 2))
end

chain_funnel = sample(funnel(), NUTS(), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain_funnel))

# Wow, take a look at those `rhat` values... That sucks: they are above `1.01` even with 4 parallel chains with 1,000
# iterations! And from 4,000 draws we have an effective sample size of less than 200. Let's also count the divergent transitions, which are the draws in which HMC crashed into the walls:

sum(chain_funnel[:numerical_error])

# Hundreds of them!

# How do we deal with that? We **reparameterize**! Note that any normal distribution can be written as a standard normal that we have stretched and shifted:

# $$ \text{Normal}(\mu, \sigma) = \mu + \sigma \cdot \text{Normal}(0, 1) $$

# So instead of sampling $x$, whose scale depends on $y$, we sample a standard normal $\tilde{x}$ that has nothing to do with $y$, and
# only then compute $x$. This is why it is called Non-Centered Parametrization: we "decouple" the parameters
# for the sampler and reconstruct the original ones afterwards.

@model function ncp_funnel()
    x̃ ~ Normal()
    ỹ ~ Normal()
    y := 3 * ỹ             # implies y ~ Normal(0, 3)
    x := exp(y / 2) * x̃    # implies x ~ Normal(0, exp(y / 2))
end

chain_ncp_funnel = sample(ncp_funnel(), NUTS(), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain_ncp_funnel))

# The sampler only sees `x̃` and `ỹ`, and the `:=` saves `x` and `y` in the chain for us, computed in every draw.

# Much better now: all `rhat` are well below `1.01` and the effective sample sizes are in the thousands. And the divergent transitions?

sum(chain_ncp_funnel[:numerical_error])

# All gone.

# Let's see where the draws are in each case. The divergent transitions are in red:

f = Figure(; size=(800, 450))
for (i, title, draws) in
    [(1, "centered", chain_funnel), (2, "non-centered", chain_ncp_funnel)]
    xs, ys = vec(draws[:x]), vec(draws[:y])
    divergent = vec(draws[:numerical_error])
    panel = Axis(f[1, i]; title, xlabel="x", ylabel="y", limits)
    scatter!(panel, xs, ys; color=(:steelblue, 0.3), markersize=5)
    scatter!(panel, xs[divergent], ys[divergent]; color=:red, markersize=5)
end
save(joinpath(@OUTPUT, "funnel_ncp.png"), f; px_per_unit=2); # hide

# \figalt{Two scatter plots of the draws from the funnel. In the centered version the draws stop before the neck of the funnel, where there are many red divergent transitions. In the non-centered version the draws cover the whole funnel}{funnel_ncp}
# \center{*Draws from NUTS with the centered and the non-centered parametrizations*} \\

# With the centered parametrization the chains stop before the neck of the funnel, and the divergent transitions pile up there. This is worse than being slow. The sampler
# is telling us that the neck doesn't exist, so our estimates are **wrong** and not only imprecise. We can check it, because here we know the right answer. How often is $y$ below $-5$?

P_neck(chain) = mean(chain[:y] .< -5)
(;
    centered=P_neck(chain_funnel),
    non_centered=P_neck(chain_ncp_funnel),
    exact=cdf(Normal(0, 3), -5),
)

# It should be in almost 5% of the draws. The centered chains have never been there.

# How would we implement this in a real-world model in Turing? Let's go back to the `cheese` random-intercept model
# in [12. **Multilevel Models (a.k.a. Hierarchical Models)**](/pages/12_multilevel_models/). A multilevel model
# has its own funnel: the group-level intercepts `αⱼ` have a standard deviation `τ` which is also a parameter. Here was the
# approach that we took, also known as Centered Parametrization (CP):

@model function varying_intercept(X, u, idx, y)
    J = length(unique(idx))                  # number of groups

    #priors
    α ~ Normal(70, 20)                       # population-level intercept
    β ~ filldist(Normal(0, 20), size(X, 2))  # population-level coefficients
    γ ~ Normal(0, 20)                        # coefficient of the group-level predictor
    σ ~ Exponential(10)                      # residual SD
    #hyperprior
    τ ~ Exponential(5)                       # SD of the group-level intercepts
    αⱼ ~ filldist(Normal(0, τ), J)           # CP group-level intercepts

    #likelihood
    y ~ MvNormal(α .+ αⱼ[idx] .+ γ * u .+ X * β, σ^2 * I)
end;

# To perform a Non-Centered Parametrization (NCP) in this model we do as following:

@model function varying_intercept_ncp(X, u, idx, y)
    J = length(unique(idx))                  # number of groups

    #priors
    α ~ Normal(70, 20)                       # population-level intercept
    β ~ filldist(Normal(0, 20), size(X, 2))  # population-level coefficients
    γ ~ Normal(0, 20)                        # coefficient of the group-level predictor
    σ ~ Exponential(10)                      # residual SD
    #hyperprior
    τ ~ Exponential(5)                       # SD of the group-level intercepts
    zⱼ ~ filldist(Normal(0, 1), J)           # standard normals
    αⱼ := τ .* zⱼ                            # NCP group-level intercepts

    #likelihood
    y ~ MvNormal(α .+ αⱼ[idx] .+ γ * u .+ X * β, σ^2 * I)
end;

# Here we are using a NCP with the `zⱼ`s following a standard normal and we reconstruct the
# group-level intercepts by multiplying the `zⱼ`s by `τ`. Since the original `αⱼ`s had a prior
# centered on 0 with standard deviation `τ`, we only have to use the multiplication by `τ`
# to get back the `αⱼ`s. Note that this happens in every draw: the `zⱼ`s of a draw are multiplied by the `τ` of the same draw. Never do this with the posterior mean of `τ`,
# since you would be throwing away all the uncertainty that we have about it.

# Now let's see how NCP compares to the CP. The data are the same as before. The groups are the 20 raters, with 8 ratings each, and their background is the group-level predictor.
# The sampler is also the same, `NUTS(0.8)`:

url = "https://raw.githubusercontent.com/storopoli/Bayesian-Julia/master/datasets/cheese.csv"
cheese = CSV.read(download(url), DataFrame)

X = cheese.cheese .== ["B" "C" "D"]
X = X .- mean(X; dims=1)
y = cheese.y
u = ifelse.(cheese.background .== "urban", 0.5, -0.5)
idx = cheese.rater .+ ifelse.(cheese.background .== "urban", 10, 0);

chain_cp = sample(varying_intercept(X, u, idx, y), NUTS(0.8), MCMCThreads(), 1_000, 4)
chain_ncp = sample(varying_intercept_ncp(X, u, idx, y), NUTS(0.8), MCMCThreads(), 1_000, 4)

function diagnostics(chain)
    (;
        divergences=sum(chain[:numerical_error]),
        ess_τ=ess(chain[@varname(τ)]),
        ess_α₁=ess(chain[@varname(αⱼ[1])]),
    )
end

DataFrame([
    (; model="CP", diagnostics(chain_cp)...), (; model="NCP", diagnostics(chain_ncp)...)
])

# Surprise! The NCP did not help here. Neither of them has divergent transitions, and for `τ` the CP has almost three times the effective samples of the NCP.
# For the intercept of the first rater it is the other way around in this run, but that number changes a lot from one run to another: when I repeated the comparison with other seeds,
# the two were about the same for the `αⱼ`s, and the CP was always 2 to 4 times better for `τ`. So don't apply NCP blindly. It depends on how much the data say about each group:

# * **the data say a lot about each group**: the data pin down the `αⱼ`s for all the values of `τ` that are plausible, so the sampler rarely visits the narrow part of the funnel. Use the CP. This is our `cheese` case. We have only 8 ratings for each rater,
#   but that is enough to know the average of a rater with a standard error of around 1.6 points ($\sigma / \sqrt{8}$, with $\sigma$ around 4.6), and the raters are much more different than that (`τ` is around 5.6).
# * **the data say little about each group**, because there are few or noisy observations, or because the groups are very similar (`τ` close to zero): the `αⱼ`s depend mostly on the prior, which is a funnel. Use the NCP.
#   This is closer to what happens with the slopes of the same raters in [12. **Multilevel Models (a.k.a. Hierarchical Models)**](/pages/12_multilevel_models/), since each rater has only 2 ratings of each cheese. That is why I used the NCP for them:
#   when I tried the CP in the slopes, I got around 20 divergent transitions.

# When in doubt try both, and compare divergences and effective sample sizes as we did here. Now you know how to apply both parametrizations in Turing.
# And if a few divergent transitions remain, you can increase the target acceptance rate, *e.g.* `NUTS(0.95)`, for smaller and more careful steps.
# We will need all of this in [14. **Sparse Regression**](/pages/14_sparse_regression/), where the priors have one funnel for each coefficient.

# ## Changing the Automatic Differentiation Backend

# HMC and NUTS need the gradient of the log posterior in every step, and most of the sampling time is spent computing it.
# Turing does it for you with **automatic differentiation** (AD). By default it uses
# [`ForwardDiff.jl`](https://github.com/JuliaDiff/ForwardDiff.jl), which is fast and works with almost any Julia code. But it is
# a *forward-mode* AD: the more parameters you have, the more passes over the model it needs.
# *Reverse-mode* AD gets the whole gradient with a single backward pass, no matter how many parameters there are. It has a larger fixed cost, so it only pays off in models
# with lots of parameters.

# You choose the backend with the `adtype` argument of the sampler. The package of the backend has to be loaded, except for `ForwardDiff.jl`:

# * `NUTS(; adtype=AutoForwardDiff())`: the default.
# * `NUTS(; adtype=AutoReverseDiff())`: reverse-mode with [`ReverseDiff.jl`](https://github.com/JuliaDiff/ReverseDiff.jl).
# * `NUTS(; adtype=AutoMooncake())`: reverse-mode with [`Mooncake.jl`](https://github.com/chalk-lab/Mooncake.jl), which takes a while to compile the first time but is faster afterwards.

# Let's compare them in our `linreg` model with simulated data, first with 5 and then with 100 independent variables. As before, I run each one twice
# and only measure the second time:

import Mooncake
import ReverseDiff

timings = DataFrame()
for variables in [5, 100]
    X_sim = randn(500, variables)
    y_sim = 100 .+ X_sim * randn(variables) .+ randn(500)
    model = linreg(X_sim, y_sim)
    for adtype in [AutoForwardDiff(), AutoReverseDiff(), AutoMooncake()]
        sample(model, NUTS(; adtype), 10; verbose=false)
        seconds = @elapsed sample(model, NUTS(; adtype), 500; verbose=false)
        push!(timings, (; variables, backend=nameof(typeof(adtype)), seconds))
    end
end
timings

# With 5 variables the default is as fast as any of the others. With 100 variables it is the slowest by far, and `Mooncake.jl` is the best choice. So stay with the default for small models like
# the ones in these tutorials, and try a reverse-mode backend when your model has many parameters, for example a multilevel model
# with hundreds of groups. The backend changes only the speed: the posterior is the same.

# ## References

# Neal, Radford M. (2003). Slice Sampling. The Annals of Statistics, 31(3), 705–741. Retrieved from https://www.jstor.org/stable/3448413
