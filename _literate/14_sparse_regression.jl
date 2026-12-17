# # Sparse Regression

# Sometimes we have lots of candidate predictors and a suspicion that only a few of them matter. A survey with 50 questions and one
# outcome, dozens of characteristics of a school, a long list of "maybe this one too" variables that the committee asked for. This is
# **sparsity**: most of the coefficients in our regression are zero, or so close to zero that we don't care about the difference. The
# problem is that we don't know *which* ones.

# One way out is to throw predictors away before the analysis, for example by keeping only those with a "significant" correlation with
# the outcome. Don't do that. Data is *information*, and a predictor that looks useless alone can matter when the others are in the
# model. A better idea is to keep everything and tell the model what we believe: "most of these coefficients are zero, please find out which
# ones are not". In Bayesian statistics we already have a place for what we believe before seeing the data. It is the prior. This
# tutorial is about priors that say exactly that.

# ## Simulated Data

# I will simulate the data, because then we know the truth and can check what each prior recovers. We have 100 observations and 50
# predictors. Only the first 5 predictors matter. Some have large coefficients, the last two are small, and the other 45 are exactly zero:

using LinearAlgebra
using Statistics: mean, std, quantile
using Random: seed!
seed!(123)

N, K = 100, 50
X = randn(N, K)
X = (X .- mean(X; dims=1)) ./ std(X; dims=1)

β_true = zeros(K)
β_true[1:5] = [0.6, -0.5, 0.4, 0.2, -0.15]
y = X * β_true .+ 0.5 .* randn(N)

mean(y), std(y)

# All the predictors are standardized: mean 0 and standard deviation 1. We will need this, since our priors will treat all the coefficients in the same way, and
# that only makes sense if they all have the same units. I chose the coefficients and the errors (standard deviation of 0.5) so that $\mathbf{y}$ is already close to mean 0
# and standard deviation 1. With real data you would standardize it too, and the priors below would work without any change.

# ## A Regression with Wide Priors

# First, the model that we already know from [6. **Bayesian Linear Regression**](/pages/06_linear_reg/), with the same wide normal prior for each coefficient:

using Turing
setprogress!(false) # hide

@model function normal_reg(X, y)
    #priors
    α ~ Normal(0, 1)
    β ~ filldist(Normal(0, 1), size(X, 2))
    σ ~ Exponential(1)

    #likelihood
    y ~ MvNormal(α .+ X * β, σ^2 * I)
end;

# The priors are easy to choose when everything is standardized. The intercept $\alpha$ is the expected outcome for an average observation, so it has to be close to 0.
# A coefficient of 1 moves the outcome by a full standard deviation, so $\text{Normal}(0, 1)$ is wide. And $\sigma$ can hardly be larger than the standard
# deviation of $\mathbf{y}$, around 1, which is the mean of our $\text{Exponential}(1)$.

# One wide prior is innocent, but 50 of them together are not. The variances add up, so before seeing any data this model expects predictions with a standard deviation of $\sqrt{50} \approx 7$, for an outcome with a standard deviation of 1.

# In this tutorial I will use the same sampler for all the models, and it is not the default one. The first argument of `NUTS()` is the target acceptance rate. We need 0.99, and you will soon
# see why. The second is the automatic differentiation backend. In [13. **Computational Tricks with Turing**](/pages/13_Turing_tricks/) we saw that `Mooncake.jl` is the fastest
# when there are many parameters, and our models will have between 52 and 153 of them. In my computer the horseshoe below is several times faster with it than with the default:

using FlexiChains
import Mooncake

sampler = NUTS(0.99; adtype=AutoMooncake())
chain_normal = sample(normal_reg(X, y), sampler, MCMCThreads(), 1_000, 4);

# A summary table with all the parameters would be endless, so let's have two small functions. The first one looks for trouble in all of
# the parameters at once. Besides the usual `rhat`, effective sample sizes and divergences, it counts how many draws stopped at the maximum tree depth. NUTS doubles the length of its path until it makes a U-turn,
# and gives up after 10 doublings, which are 1,023 steps. This doesn't make the draws wrong, as divergences can do, but it makes them slow:

using DataFrames

function diagnostics(chain)
    summary = DataFrame(summarystats(chain))
    return (;
        max_rhat=maximum(summary.rhat),
        min_ess_bulk=minimum(summary.ess_bulk),
        min_ess_tail=minimum(summary.ess_tail),
        divergences=sum(chain[:numerical_error]),
        max_tree_depth=sum(chain[:tree_depth] .== 10),
        steps_per_draw=mean(chain[:n_steps]),
    )
end

diagnostics(chain_normal)

# No problems here. The second function gives us the posterior mean and the 95% credible interval of each coefficient, next to the truth. We look at the first eight: the five that
# matter (the **signals**) and three of the zeros:

function coefficients(chain)
    draws = [vec(chain[@varname(β[k])]) for k in 1:K]
    return DataFrame(;
        k=1:K,
        truth=β_true,
        mean=mean.(draws),
        lower=quantile.(draws, 0.025),
        upper=quantile.(draws, 0.975),
    )
end

first(coefficients(chain_normal), 8)

# The signals are there, but all the intervals have about the same width, between 0.23 and 0.31. The model is as unsure about a zero as it is about a signal, and it
# has no idea that most of the coefficients should be zero. How could it? We never said so.

# ## The Frequentist View: Ridge, Lasso and Elastic Net

# The frequentist solution stays in the world of optimization. We minimize the sum of squares as always, but with a *budget*
# for the size of the coefficients. The most famous one is the **lasso**, *least absolute shrinkage and selection operator* (Tibshirani, 1996):

# $$ \min_{\alpha, \boldsymbol{\beta}} \sum_{i=1}^N \left( y_i - \alpha - \mathbf{x}_i^T \boldsymbol{\beta} \right)^2 \quad \text{subject to} \quad \| \boldsymbol{\beta} \|_1 \leq t $$

# where $\| \boldsymbol{\beta} \|_1 = \sum_k |\beta_k|$ is the $L_1$ norm and $t$ is the budget. If we measure the size with the squared $L_2$ norm instead,
# $\| \boldsymbol{\beta} \|_2^2 = \sum_k \beta_k^2 \leq t$, we have the **ridge** regression (Hoerl & Kennard, 1970). It seems like a detail, but it isn't. Here it is with only two coefficients:

using CairoMakie
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))

β_ls = [0.4, 1.6]                                  # least-squares estimate
loss(β) = (β - β_ls)' * [1 0.3; 0.3 1] * (β - β_ls)
angles = range(0, 2π; length=1_001)
circle = [[cos(a), sin(a)] for a in angles]        # ‖β‖₂ = 1
diamond = [b ./ sum(abs, b) for b in circle]       # ‖β‖₁ = 1

f = Figure(; size=(800, 450))
for (i, title, border) in [(1, "lasso", diamond), (2, "ridge", circle)]
    best = argmin(loss, border)
    ax = Axis(f[1, i]; title, xlabel="β₁", ylabel="β₂", aspect=DataAspect())
    poly!(ax, Point2f.(border); color=(:steelblue, 0.3))
    contour!(
        ax,
        -1.2:0.01:1.8,
        -1.2:0.01:2.9,
        (b₁, b₂) -> loss([b₁, b₂]);
        levels=loss(best) .* [0.25, 1, 2],
        color=:gray,
        linewidth=1.5,
    )
    vlines!(ax, 0; color=:black, linewidth=1)
    hlines!(ax, 0; color=:black, linewidth=1)
    scatter!(ax, β_ls...; color=:black, markersize=14)
    scatter!(ax, best...; color=:red, markersize=14)
end
save(joinpath(@OUTPUT, "lasso_ridge.svg"), f); # hide

# \figalt{Two panels with the ellipses of the sum of squares around the least-squares estimate. On the left the budget is a diamond, and the ellipses touch it at the top corner, where β₁ is zero. On the right the budget is a circle, and the ellipses touch it at a point where both coefficients are different from zero}{lasso_ridge}
# \center{*Least-squares estimate (black) and the best point within the budget (red). Along each gray line the sum of squares is the same*} \\

# The best point is where the ellipses first touch the budget. The diamond has corners, the corners are on the axes, and an ellipse that comes from outside easily hits a corner first. There one of the coefficients
# is **exactly zero**. The circle has no corners, so the ridge makes the coefficients smaller but doesn't make them zero.

# You will also find the same problems in their *Lagrangian* form. Instead of a fixed budget, every unit of size has a price $\gamma$, which we add to the sum of squares. Each budget has its price, so both forms give the same solutions:

# $$ \min_{\alpha, \boldsymbol{\beta}} \sum_{i=1}^N \left( y_i - \alpha - \mathbf{x}_i^T \boldsymbol{\beta} \right)^2 + \gamma_1 \| \boldsymbol{\beta} \|_1 + \gamma_2 \| \boldsymbol{\beta} \|_2^2 $$

# With $\gamma_2 = 0$ this is the lasso and with $\gamma_1 = 0$ it is the ridge. If both are positive we have the **elastic net** (Zou & Hastie, 2005), which mixes the two.

# ### A Penalty Is a Prior

# Now look at the logarithm of the posterior of our regression, with a prior $P(\beta_k)$ for each coefficient, a flat prior for $\alpha$ and a known $\sigma$:

# $$ \log P(\alpha, \boldsymbol{\beta} \mid \mathbf{y}) = -\frac{1}{2 \sigma^2} \sum_{i=1}^N \left( y_i - \alpha - \mathbf{x}_i^T \boldsymbol{\beta} \right)^2 + \sum_{k=1}^K \log P(\beta_k) + \text{constant} $$

# It is a sum of squares and a penalty! Multiply everything by $-2 \sigma^2$ and compare:

# * With $\beta_k \sim \text{Normal}(0, s)$ the penalty is $\frac{\sigma^2}{s^2} \| \boldsymbol{\beta} \|_2^2$. The ridge estimate is the **mode** of the posterior with a normal prior.
# * With $\beta_k \sim \text{Laplace}(0, b)$, whose density is $\frac{1}{2b} e^{-|\beta_k| / b}$, the penalty is $\frac{2 \sigma^2}{b} \| \boldsymbol{\beta} \|_1$. The lasso estimate is the **mode** of the posterior with a Laplace prior.

# So, in a way, the frequentists had priors all along. But the mode is a single point. The zeros of the lasso come from the sharp peak of the Laplace at zero, and they exist only in the mode.
# We want the whole posterior, so let's choose priors that make sense for the whole posterior.

# ## Spike-and-Slab

# What would be the perfect prior for our problem? With some probability the coefficient is zero, otherwise it comes from a wide distribution. This is the
# **spike-and-slab** prior (Mitchell & Beauchamp, 1988). Here is the version with a normal slab:

# $$
# \begin{aligned}
# \beta_k \mid \lambda_k &\sim \text{Normal}(0, \lambda_k \cdot c) \\
# \lambda_k &\sim \text{Bernoulli}(p)
# \end{aligned}
# $$

# The $\lambda_k$ is either 0 or 1. If it is 0 the standard deviation is zero, so $\beta_k$ is exactly zero (the *spike*). If it is 1, which happens with probability $p$, the coefficient comes from a normal with standard deviation $c$ (the *slab*).

# This is the right description of sparsity (Carvalho et al., 2009). The trouble is in the computation. NUTS follows gradients, and a $\lambda_k$ that jumps between 0 and 1 doesn't have one. Summing each $\lambda_k$ out on its own
# doesn't help: what is left is a coefficient that is exactly zero with some probability, and that is no better for NUTS. To get rid of the zeros we would have to go through all the combinations of which coefficients are in and which are out, and with 50 predictors there are $2^{50} \approx 10^{15}$ of them.
# There are samplers for discrete parameters, but NUTS is not one of them. (We will come back to discrete parameters in [15. **Latent Variables and Marginalization**](/pages/15_latent_variables/).)

# ## Shrinkage Priors

# If the jump is the problem, let's remove the jump. In a **shrinkage prior** the $\lambda_k$ is a continuous positive number. It can be close to
# zero or very large, and everything in between. So NUTS has its gradients back, and no coefficient is ever *exactly* zero, only very close to it.

# The most famous one is the **horseshoe** (Carvalho et al., 2009):

# $$
# \begin{aligned}
# \beta_k \mid \lambda_k, \tau &\sim \text{Normal}(0, \lambda_k \cdot \tau) \\
# \lambda_k &\sim \text{Cauchy}^+(0, 1) \\
# \tau &\sim \text{Cauchy}^+(0, 1)
# \end{aligned}
# $$

# where:

# * $\tau$ -- **global** shrinkage, shared by all the coefficients. A small $\tau$ pulls everything to zero.
# * $\lambda_k$ -- **local** shrinkage, one for each coefficient. With a large $\lambda_k$ the coefficient $k$ escapes from the pull of $\tau$.
# * $\text{Cauchy}^+$ -- Cauchy truncated to only positive numbers (or half-Cauchy). Half of its probability is below 1, but its tail is very long.

# It is the same structure as the spike-and-slab, but the coin flip is now a half-Cauchy. And the Laplace prior belongs to the same family: if we choose $\lambda_k^2 \sim \text{Exponential}(2)$ (with a mean of 2) and $\tau = 1$, instead of the half-Cauchies,
# then $\beta_k \sim \text{Laplace}(0, 1)$. The only difference is the distribution of the $\lambda_k$s. Does it matter that much?

# ### Spikes and Tails

# Let's see what these priors say about a coefficient, with $\tau = 1$. The density of the horseshoe is an average of normal densities over all the possible values of $\lambda_k$. There is no simple formula for it, but we can calculate
# it with that definition. I take 10,000 values of $\lambda$ that cut the half-Cauchy in slices of equal probability, and average:

half_cauchy = truncated(Cauchy(0, 1); lower=0)
λ_grid = quantile.(half_cauchy, ((1:10_000) .- 0.5) ./ 10_000)
horseshoe_pdf(β) = mean(pdf.(Normal.(0, λ_grid), β))

densities = [
    ("horseshoe", horseshoe_pdf),
    ("Laplace", β -> pdf(Laplace(0, 1), β)),
    ("Cauchy", β -> pdf(Cauchy(0, 1), β)),
]

f = Figure()
ax1 = Axis(f[1, 1]; xlabel="β", ylabel="density", title="around zero")
ax2 = Axis(f[1, 2]; xlabel="β", title="tails")
for (label, density) in densities
    lines!(ax1, -3.005:0.01:3.005, density; label)
    lines!(ax2, 3:0.05:8, density; label)
end
Legend(f[2, 1:2], ax1; orientation=:horizontal)
save(joinpath(@OUTPUT, "densities.svg"), f); # hide

# \figalt{Two panels with the densities of the horseshoe, the Laplace and the Cauchy. Around zero the horseshoe has a spike that is much taller than the other two. Between 3 and 8 the horseshoe and the Cauchy are still well above zero, while the Laplace disappears}{densities}
# \center{*Prior density of a coefficient. Mind the different scales: in the tails the densities are tiny, but they are not the same*} \\

# On the left, the horseshoe has a spike at zero. The plot has to stop somewhere, but the density actually goes to infinity there. This is for the coefficients
# that should be zero. On the right, its tail is as heavy as the one of a Cauchy, while the Laplace gives up quickly. This is for the signals: a large coefficient is not a surprise, so there is no
# reason to pull it back.

# ### Why It Is Called a Horseshoe

# The same story can be told in terms of *how much* we shrink, and this is the picture that you should remember from this tutorial. Take the simplest problem that you can imagine: one observation for each coefficient,
# $y_k \sim \text{Normal}(\beta_k, 1)$, and again $\tau = 1$. If we know $\lambda_k$, everything is normal and the posterior mean of the coefficient is:

# $$ E(\beta_k \mid y_k, \lambda_k) = \frac{\lambda_k^2}{1 + \lambda_k^2} y_k = (1 - \kappa_k) \cdot y_k, \quad \text{where} \quad \kappa_k = \frac{1}{1 + \lambda_k^2} $$

# The data say $y_k$, the prior says 0, and $\kappa_k$ is the weight that we give to the zero. It is always between 0 and 1:

# * $\kappa_k$ close to 0 -- the coefficient is **left alone**. This is what we want for the signals.
# * $\kappa_k$ close to 1 -- the coefficient is **shrunk to zero**. This is what we want for all the others.

# A prior for $\lambda_k$ is also a prior for $\kappa_k$, since one is a function of the other. With a half-Cauchy $\lambda_k$ we have $\kappa_k \sim \text{Beta}(1/2, 1/2)$. With
# $\lambda_k^2 \sim \text{Exponential}(2)$, *i.e.* the Laplace, a change of variables gives us the density $\frac{1}{2 \kappa_k^2} \exp\left(-\frac{1}{2} \left(\frac{1}{\kappa_k} - 1\right)\right)$:

κ_laplace_pdf(κ) = exp(-(1 / κ - 1) / 2) / (2κ^2)

f = Figure()
ax1 = Axis(f[1, 1]; xlabel="κ", ylabel="density", title="horseshoe")
lines!(ax1, 0.005:0.005:0.995, κ -> pdf(Beta(0.5, 0.5), κ))
ax2 = Axis(f[1, 2]; xlabel="κ", title="Laplace")
lines!(ax2, 0.005:0.005:1, κ_laplace_pdf)
linkaxes!(ax1, ax2)
ylims!(ax1, 0, 4)
save(joinpath(@OUTPUT, "kappa.svg"), f); # hide

# \figalt{Two panels with the prior density of κ. Under the horseshoe it has the shape of a U, very high at 0 and at 1 and low in the middle. Under the Laplace it is zero at 0, has a bump around 0.25 and goes down to 0.5 at 1}{kappa}
# \center{*Prior of the shrinkage coefficient: 0 means "left alone" and 1 means "shrunk to zero"*} \\

# There it is, the horseshoe. A priori it expects two kinds of coefficients: those that should be left alone and those that should be shrunk to zero. It has little interest in
# the middle ground. That is sparsity!

# The Laplace is a compromise. At $\kappa = 0$ it has no density at all, so no coefficient is really left alone and the signals pay for the sins of the zeros.
# At $\kappa = 1$ it has some density, but nothing like the horseshoe, so it can't shrink the zeros as hard. In numbers,
# the horseshoe gives 20% of its probability to $\kappa$ below 0.1 and another 20% to $\kappa$ above 0.9. The Laplace gives them only 1% and 5%.

# With $\tau = 1$ the two ends of the horseshoe have the same weight. In a regression the $\tau$ moves that balance: with a small $\tau$ most of the $\kappa_k$s go to 1, and only
# those with a really large $\lambda_k$ stay close to 0. So $\tau$ decides *how many* coefficients survive, and the $\lambda_k$s decide *which ones*.

# ## Horseshoe

# Now let's code it. The $\beta_k$s have a standard deviation that is itself a parameter, so we have a funnel, and this time we have 50 of them. We know what to do from
# [13. **Computational Tricks with Turing**](/pages/13_Turing_tricks/): use the non-centered parametrization. We sample standard normals `z` and multiply them by their standard deviations:

@model function horseshoe_reg(X, y)
    #priors
    α ~ Normal(0, 1)
    σ ~ Exponential(1)
    τ ~ truncated(Cauchy(0, 1); lower=0)                           # global shrinkage
    λ ~ filldist(truncated(Cauchy(0, 1); lower=0), size(X, 2))     # local shrinkage
    z ~ filldist(Normal(0, 1), size(X, 2))
    β := z .* λ .* τ                                               # NCP coefficients

    #likelihood
    y ~ MvNormal(α .+ X * β, σ^2 * I)
end

chain_horseshoe = sample(horseshoe_reg(X, y), sampler, MCMCThreads(), 1_000, 4)
first(coefficients(chain_horseshoe), 8)

# Compare it with the first table. The intervals of the three zeros are around half as wide as before, or even narrower, and their means are closer to zero. The signals are still there. Even their intervals are narrower, by a quarter or so: a model
# that does not have to worry about 45 useless coefficients knows more about the other 5.

# (Yes, the interval of the third coefficient misses the truth in both models. In these 100 observations that predictor looks stronger than it is, just by chance, and no prior in this tutorial will change that.)

# So far, so good. And now the bad news:

diagnostics(chain_horseshoe)

# The `rhat` and the effective sample sizes are fine, but we have divergent transitions, even with a target acceptance rate of 0.99. In other runs I got between 20 and 75 of them, and with `NUTS(0.95)` between 80 and 160, so now you know why we are not using it. And don't even
# think about the centered parametrization: when I tried it, the `rhat` went up to 1.5 and almost every draw stopped at the maximum tree depth.

# So the non-centered parametrization helps a lot, but it is not enough. Piironen & Vehtari (2017) point to the long tails of the half-Cauchies: the prior allows $\tau \lambda_k$ to be enormous, and the sampler has a hard time
# in those regions. These divergences don't make the estimates useless, and we will see that they agree with those of the models that don't have any. But they are a warning that some part of the posterior was not explored, and I would not ignore it in a real analysis.

# ## Horseshoe&plus;

# If one half-Cauchy is good, what about two? The **horseshoe+** (Bhadra et al., 2017) was made for *ultra-sparse* problems, in which only a tiny fraction of the coefficients matters. It gives to each coefficient an additional half-Cauchy $\eta_k$:

# $$
# \begin{aligned}
# \beta_k \mid \lambda_k &\sim \text{Normal}(0, \lambda_k) \\
# \lambda_k \mid \eta_k, \tau &\sim \text{Cauchy}^+(0, \tau \cdot \eta_k) \\
# \eta_k &\sim \text{Cauchy}^+(0, 1) \\
# \tau &\sim \text{Cauchy}^+(0, 1 / K)
# \end{aligned}
# $$

# Note that here $\lambda_k$ is the full standard deviation of the coefficient, with $\tau$ already inside. The product of two half-Cauchies has even more probability close to zero *and* even longer
# tails, so the horseshoe shape gets more extreme at both ends.
# The scale $1/K$ of the global shrinkage, one over the number of coefficients, is one of the two options that the authors try in their simulations, and the one that works better in most of them. It is much smaller than the scale of 1 in our horseshoe, so a priori we are
# also asking for more sparsity.

# We use the same trick twice. The Cauchy is like the normal in this respect: we can sample it with scale 1 and multiply.

@model function horseshoe_plus_reg(X, y)
    K = size(X, 2)

    #priors
    α ~ Normal(0, 1)
    σ ~ Exponential(1)
    τ_unit ~ truncated(Cauchy(0, 1); lower=0)
    τ := τ_unit / K                                       # τ ~ Cauchy⁺(0, 1 / K)
    η ~ filldist(truncated(Cauchy(0, 1); lower=0), K)
    λ_unit ~ filldist(truncated(Cauchy(0, 1); lower=0), K)
    λ = λ_unit .* η .* τ                                  # λ ~ Cauchy⁺(0, τ * η)
    z ~ filldist(Normal(0, 1), K)
    β := z .* λ

    #likelihood
    y ~ MvNormal(α .+ X * β, σ^2 * I)
end

chain_horseshoe_plus = sample(horseshoe_plus_reg(X, y), sampler, MCMCThreads(), 1_000, 4)
diagnostics(chain_horseshoe_plus)

# The divergences are still here, and now we have a new problem: around half of the draws stopped at the maximum tree depth (in another run it was a quarter). With around 800 steps per draw this is the slowest model of the tutorial. And for what? We will see
# in the comparison that its coefficients are practically the same as those of the horseshoe. To be fair, our problem is sparse but not *ultra-sparse*: 1 in every 10 coefficients is a signal.

# ## Regularized Horseshoe

# The horseshoe has two weak points, and the **regularized horseshoe** (Piironen & Vehtari, 2017) fixes both. It is also known as the Finnish horseshoe, guess why.

# ### The Slab

# The first weak point is the tails. A Cauchy tail means that a coefficient of 1,000 is perfectly possible. If the data are strong enough they rule it out. If they are not, nothing does, and the sampler gets lost in
# those regions. The spike-and-slab doesn't have this problem, since its slab has a width $c$. So let's give a slab to the horseshoe:

# $$
# \begin{aligned}
# \beta_k \mid \lambda_k, \tau, c &\sim \text{Normal}(0, \tilde{\lambda}_k \cdot \tau) \\
# \tilde{\lambda}_k^2 &= \frac{c^2 \lambda_k^2}{c^2 + \tau^2 \lambda_k^2} \\
# \lambda_k &\sim \text{Cauchy}^+(0, 1) \\
# c^2 &\sim \text{Inverse-Gamma}\left(\frac{\nu}{2}, \frac{\nu s^2}{2}\right) \\
# \tau &\sim \text{Cauchy}^+(0, \tau_0 \cdot \sigma)
# \end{aligned}
# $$

# The $\tilde{\lambda}_k$ looks scary but it only does one thing. Compare the standard deviation that the horseshoe wants, $\tau \lambda_k$, with the width of the slab $c$:

# * If $\tau \lambda_k$ is much smaller than $c$, then $\tilde{\lambda}_k \approx \lambda_k$. We have the original horseshoe, and the small coefficients are shrunk as before.
# * If $\tau \lambda_k$ is much larger than $c$, then $\tilde{\lambda}_k \approx c / \tau$, and the coefficient has a $\text{Normal}(0, c)$ prior. It is a signal, but it still has a reasonable prior.

# We don't know $c$ either, so it has its own prior. With that inverse gamma, the slab becomes a Student-$t$ with $\nu$ degrees of freedom and scale $s$. I will use $\nu = 4$ and $s = 1$: our variables are standardized,
# so signals with a coefficient of 1 are fine and with a coefficient of 10 are nonsense.

# ### How Many Predictors Do You Expect?

# The second weak point is $\tau \sim \text{Cauchy}^+(0, 1)$. It looks like an innocent default, but remember that $\tau$ decides how many coefficients survive. In a regression with $N$ observations and standardized predictors that are not
# correlated, the shrinkage coefficient is approximately

# $$ \kappa_k = \frac{1}{1 + N \tau^2 \lambda_k^2 / \sigma^2} $$

# Since $1 - \kappa_k$ is close to 1 for the coefficients that are left alone and close to 0 for the others, the sum of all of them is an **effective number of non-zero coefficients**,
# $m_\text{eff} = \sum_k (1 - \kappa_k)$. Let's ask our prior how many it expects, using the $\sigma = 0.5$ of our simulation:

function prior_m_eff(τ_scale)
    σ = 0.5
    return map(1:10_000) do _
        τ = τ_scale * rand(half_cauchy)
        λ = rand(half_cauchy, K)
        sum(1 .- 1 ./ (1 .+ N .* τ^2 .* λ .^ 2 ./ σ^2))
    end
end

quantile(prior_m_eff(1), [0.05, 0.5, 0.95])

# Half of the time it expects 48 or more relevant predictors out of 50! We wanted a prior for sparsity, and we have told the model that nearly everything matters. Our data are good enough to correct it,
# but that will not always be the case.

# Piironen & Vehtari (2017) turn this around. For a given $\tau$ and $\sigma$, the expected value of $m_\text{eff}$ with half-Cauchy $\lambda_k$s is

# $$ E(m_\text{eff} \mid \tau, \sigma) = K \cdot \frac{\tau \sqrt{N} / \sigma}{1 + \tau \sqrt{N} / \sigma} $$

# Take your guess $p_0$ for the number of relevant predictors, make it equal to this expected value, and solve for $\tau$:

# $$ \tau = \frac{p_0}{K - p_0} \cdot \frac{\sigma}{\sqrt{N}} = \tau_0 \cdot \sigma, \quad \text{where} \quad \tau_0 = \frac{p_0}{(K - p_0) \sqrt{N}} $$

# This is the scale of the half-Cauchy prior for $\tau$ in the model above. I know that the right answer is 5, but that would be cheating, so let's say that my guess is $p_0 = 10$:

p₀ = 10
τ₀ = p₀ / ((K - p₀) * sqrt(N))
quantile(prior_m_eff(τ₀ * 0.5), [0.05, 0.5, 0.95])

# Now the median is around our guess, and the prior is still open to anything between one and almost 40 predictors. A rough guess is all that we need.

# The model is the mathematical definition, line by line. As in the horseshoe+, the half-Cauchies have scale 1 and we multiply afterwards:

@model function regularized_horseshoe_reg(X, y; p₀=10, ν=4, s=1)
    N, K = size(X)
    τ₀ = p₀ / ((K - p₀) * sqrt(N))

    #priors
    α ~ Normal(0, 1)
    σ ~ Exponential(1)
    τ_unit ~ truncated(Cauchy(0, 1); lower=0)
    τ := τ_unit * τ₀ * σ                                  # τ ~ Cauchy⁺(0, τ₀ * σ)
    λ ~ filldist(truncated(Cauchy(0, 1); lower=0), K)
    c² ~ InverseGamma(ν / 2, ν * s^2 / 2)                 # squared width of the slab
    λ̃ = sqrt.(c² .* λ .^ 2 ./ (c² .+ τ^2 .* λ .^ 2))
    z ~ filldist(Normal(0, 1), K)
    β := z .* λ̃ .* τ

    #likelihood
    y ~ MvNormal(α .+ X * β, σ^2 * I)
end

chain_regularized = sample(
    regularized_horseshoe_reg(X, y), sampler, MCMCThreads(), 1_000, 4
)
diagnostics(chain_regularized)

# No divergences, and no problems with the tree depth either. The coefficients are, again, almost the same. So for this dataset the regularized horseshoe does not change our conclusions. What it gives us is the same answer from a sampler that is not complaining.

# I was curious about which one of the two fixes did the job, so I tried them one at a time, three runs each. With $\tau_0$ but without the slab the divergences came back: 12 in one run, 21 in another and 225 in the worst one.
# With the slab but with the old $\tau \sim \text{Cauchy}^+(0, 1)$ there were none. So it was the slab. And the guess? With $p_0 = 2$ or $p_0 = 20$ the coefficients are practically
# the same as with $p_0 = 10$. Here the data have the last word about $\tau$, but with fewer observations or more predictors the guess will matter more.

# ## R2-D2

# The last one starts from a different question. Maybe you have no idea of how many predictors matter, but you have a good idea of how well your model can explain the outcome. This is what the
# $R^2$ measures: the proportion of the variance of $\mathbf{y}$ that the predictors explain. The **R2-D2** prior (Zhang et al., 2022), which stands for *$R^2$-induced Dirichlet Decomposition* (and for the
# best robot in the galaxy), puts a prior on $R^2$ and then shares it out among the coefficients:

# $$
# \begin{aligned}
# R^2 &\sim \text{Beta}(a, b) \\
# \tau^2 &= \sigma^2 \frac{R^2}{1 - R^2} \\
# \boldsymbol{\phi} &\sim \text{Dirichlet}(a_\pi, \dots, a_\pi) \\
# \beta_k \mid \phi_k, \tau &\sim \text{Normal}\left(0, \sqrt{\phi_k} \cdot \tau\right)
# \end{aligned}
# $$

# Read it from top to bottom. The variance that we expect the predictors to explain, $\tau^2$, and the variance of the errors, $\sigma^2$, have to respect the $R^2$: solve $R^2 = \tau^2 / (\tau^2 + \sigma^2)$ for
# $\tau^2$ and you get the second line. Then $\boldsymbol{\phi}$ is a vector of proportions that sum to 1, and $\phi_k$ is the slice of the cake that goes to the coefficient $k$. For this we need standardized predictors, since only then the variance of the
# coefficients is also the variance of what they explain. Mind the word *expect*: $\tau^2$ is the total variance of the coefficients in the prior, so it is what the predictors explain on average, and not in every draw.

# So $\tau$ is our global shrinkage again, and the $\phi_k$s do the local one. The numbers $a$, $b$ and $a_\pi$ are:

# * $a$ and $b$ -- I find it easier to think about the mean $\mu_{R^2}$ of the $R^2$ and its precision $\varphi_{R^2}$ (larger means more concentrated around the mean), with $a = \mu_{R^2} \varphi_{R^2}$ and $b = (1 - \mu_{R^2}) \varphi_{R^2}$. With a mean of 0.5 and a precision of 1 we have a $\text{Beta}(1/2, 1/2)$, the same U shape that we saw for $\kappa$: anything from 0 to 1 is possible, and the two ends get more weight than the middle.
# * $a_\pi$ -- concentration of the Dirichlet. With $a_\pi = 1$ all the ways of sharing the cake are equally probable. Below 1, a few coefficients get almost everything and the others get crumbs. The smaller, the sparser. I will use 0.2.

# \note{
# This is not exactly the prior in Zhang et al. (2022). Theirs has a Laplace distribution in the last line, and ties the two parts together with $a = K \cdot a_\pi$. Here I use a normal distribution and
# choose $a_\pi$ freely, which is also what the R package [`brms`](https://paulbuerkner.com/brms/reference/R2D2.html) does. The theorems in the paper are about their version.
# But the two properties that we care about also hold here. The tails behave like $1 / |\beta_k|^{1 + 2b}$, so with our $b = 0.5$ they are as heavy as those of a Cauchy. And the density at zero is infinite when $a_\pi \leq 0.5$ (or when $a \leq 0.5$, which is also our case).
# }

# In the code, I write the Dirichlet as Gamma variables divided by their sum, which is the same distribution but easier to sample when $a_\pi$ is small. With Turing's `Dirichlet` I got hundreds of divergences:

@model function r2d2_reg(X, y; mean_R²=0.5, precision_R²=1, a_π=0.2)
    K = size(X, 2)

    #priors
    α ~ Normal(0, 1)
    σ ~ Exponential(1)
    R² ~ Beta(mean_R² * precision_R², (1 - mean_R²) * precision_R²)
    τ = σ * sqrt(R² / (1 - R²))
    ϕ_unnormalized ~ filldist(Gamma(a_π, 1), K)
    ϕ = ϕ_unnormalized ./ sum(ϕ_unnormalized)             # ϕ ~ Dirichlet(a_π, ..., a_π)
    z ~ filldist(Normal(0, 1), K)
    β := z .* sqrt.(ϕ) .* τ

    #likelihood
    y ~ MvNormal(α .+ X * β, σ^2 * I)
end

chain_r2d2 = sample(r2d2_reg(X, y), sampler, MCMCThreads(), 1_000, 4)
diagnostics(chain_r2d2)

# No divergences, and it needs fewer steps per draw than any of the horseshoes. But the smallest effective sample sizes are the lowest of the tutorial. Whose are they?

first(sort(DataFrame(summarystats(chain_r2d2)), :ess_tail), 3)

# They don't belong to a coefficient. They belong to the two variables behind a borderline one, the `ϕ_unnormalized` and the `z` of predictor 24 in this run
# (in others it was predictor 5, our smallest signal). The model hesitates between leaving such a coefficient alone and shrinking it, and these two variables are where that shows. The coefficients themselves do better: I checked, and the smallest `ess_tail` among the 50 $\beta_k$s is above 1,000.

# ## Comparing the Priors

# Now all of them together, with the 50 coefficients:

chains = [
    "wide normal" => chain_normal,
    "horseshoe" => chain_horseshoe,
    "horseshoe+" => chain_horseshoe_plus,
    "regularized horseshoe" => chain_regularized,
    "R2-D2" => chain_r2d2,
]

f = Figure(; size=(800, 1000))
axes = [
    Axis(f[i, 1]; title=name, titlealign=:left, ylabel="β") for
    (i, (name, _)) in enumerate(chains)
]
for (ax, (_, chain)) in zip(axes, chains)
    estimates = coefficients(chain)
    hlines!(ax, 0; color=(:gray, 0.5), linewidth=1)
    for (label, group) in [("95% interval, zeros", 6:K), ("95% interval, signals", 1:5)]
        rows = estimates[group, :]
        rangebars!(ax, rows.k, rows.lower, rows.upper; label)
    end
    scatter!(ax, 1:K, β_true; color=:black, markersize=5, label="truth")
end
linkaxes!(axes...)
hidexdecorations!.(axes[1:4]; grid=false)
axes[5].xlabel = "coefficient"
Legend(f[6, 1], axes[1]; orientation=:horizontal)
save(joinpath(@OUTPUT, "comparison.svg"), f); # hide

# \figalt{Five panels, one for each prior, with the 95% credible intervals of the 50 coefficients and the true values. With the wide normal prior all the intervals have the same width. With the other four priors the intervals of the zeros are much narrower and closer to zero, and the intervals of the five signals are a bit narrower}{comparison}
# \center{*95% credible intervals and true values of the 50 coefficients*} \\

# And in numbers. The error is the root mean squared error of the posterior means against the truth, separately for the zeros and for the signals. I also
# count the false alarms, the zeros with a 95% interval that doesn't include zero:

comparison = map(chains) do (name, chain)
    estimates = coefficients(chain)
    squared_error = (estimates.mean .- β_true) .^ 2
    false_alarm = (estimates.lower .> 0) .| (estimates.upper .< 0)
    (; divergences, max_tree_depth, steps_per_draw) = diagnostics(chain)
    (;
        prior=name,
        error_zeros=sqrt(mean(squared_error[6:K])),
        error_signals=sqrt(mean(squared_error[1:5])),
        false_alarms=sum(false_alarm[6:K]),
        divergences,
        max_tree_depth,
        steps_per_draw,
    )
end
DataFrame(comparison)

# What do we see?

# * **The zeros improve a lot.** All four shrinkage priors cut the error in the zeros to less than half of what we had with the wide prior. This is what we came for.
# * **The signals did not pay for it here, but don't count on that.** I repeated everything with three other simulated datasets. The zeros always improved, but in two of them the error in the signals went up with the horseshoes, from around 0.05 to 0.07. One of the two small
#   coefficients was shrunk almost to zero. That is the price: a coefficient of 0.15 that we can only measure with a standard error of around 0.07 looks a lot like noise.
# * **They don't do miracles.** The false alarm that remains is predictor 28 in all four of them. By chance it looks like a signal in our data, as large as the two small ones, and nothing in these priors can see the difference.
# * **The four shrinkage priors tell the same story.** The three horseshoes are almost identical. The R2-D2 with $a_\pi = 0.2$ is a bit gentler: it shrinks the zeros slightly less, here and in the other datasets that I tried, and this time it was kinder to the small signals. The larger differences
#   are in the computation: divergences in the horseshoe and the horseshoe+, none in the other two.

# And the Laplace prior? I left it out of the table, but I tried it on the same four datasets, with a scale that the model learns from the data as it learns $\tau$. Its error in the zeros was between 1.5 and 3.3 times the error of the regularized horseshoe: it doesn't shrink them as hard,
# as the $\kappa$ figure suggested. In the signals it did better in three of the four, since it was also gentler with the small ones.

# So which one should you use? All of them give similar answers here, so I choose the ones that give them without divergences, and between those two I look at what I know before seeing the data:

# * If you can guess **how many predictors matter**, use the **regularized horseshoe**. The question is easy to ask to an expert, and the guess can be rough. This is the one that I would try first.
# * If you can guess **how much of the outcome the predictors explain**, use the **R2-D2**. After years of reading papers in your field you probably have a good idea of which $R^2$ is plausible and which one is too good to be true. Put it in `mean_R²`, and increase `precision_R²` if you are sure about it.

# ## Before You Go

# * **Standardize your predictors.** All of these priors pull the coefficients with the same $\tau$. If one predictor is in grams and another in tons, how much they are shrunk depends on the units and not on what matters. The rule for $\tau_0$ and the $R^2$ of the R2-D2
#   also assume a standard deviation of 1.
# * **Shrinkage is not variable selection.** The posterior of a coefficient is never exactly zero, and the model does not give you a list of the predictors that matter. If you need a short list, look for *projection predictive variable selection* (Piironen et al., 2020), which starts
#   from a full model like ours and searches for a small set of predictors that predicts almost as well.
# * **Sparsity is an assumption.** Our data are sparse because I made them so. In the social sciences it is often more plausible that many things have a small effect than that five things matter and all the others are exactly zero. If that is what you believe, say it in the prior:
#   for example, an R2-D2 with a larger $a_\pi$ shares the $R^2$ among many coefficients instead of giving it to a few.

# ## References

# Bhadra, A., Datta, J., Polson, N. G., & Willard, B. (2017). The Horseshoe+ Estimator of Ultra-Sparse Signals. Bayesian Analysis, 12(4), 1105–1131. https://doi.org/10.1214/16-BA1028
#
# Carvalho, C. M., Polson, N. G., & Scott, J. G. (2009). Handling Sparsity via the Horseshoe. Proceedings of the Twelfth International Conference on Artificial Intelligence and Statistics, Proceedings of Machine Learning Research, 5, 73–80. https://proceedings.mlr.press/v5/carvalho09a.html
#
# Hoerl, A. E., & Kennard, R. W. (1970). Ridge Regression: Biased Estimation for Nonorthogonal Problems. Technometrics, 12(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634
#
# Mitchell, T. J., & Beauchamp, J. J. (1988). Bayesian Variable Selection in Linear Regression. Journal of the American Statistical Association, 83(404), 1023–1032. https://doi.org/10.1080/01621459.1988.10478694
#
# Piironen, J., Paasiniemi, M., & Vehtari, A. (2020). Projective inference in high-dimensional problems: Prediction and feature selection. Electronic Journal of Statistics, 14(1), 2155–2197. https://doi.org/10.1214/20-EJS1711
#
# Piironen, J., & Vehtari, A. (2017). Sparsity information and regularization in the horseshoe and other shrinkage priors. Electronic Journal of Statistics, 11(2), 5018–5051. https://doi.org/10.1214/17-EJS1337SI
#
# Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso. Journal of the Royal Statistical Society: Series B (Methodological), 58(1), 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x
#
# Zhang, Y. D., Naughton, B. P., Bondell, H. D., & Reich, B. J. (2022). Bayesian Regression Using a Prior on the Model Fit: The R2-D2 Shrinkage Prior. Journal of the American Statistical Association, 117(538), 862–874. https://doi.org/10.1080/01621459.2020.1825449
#
# Zou, H., & Hastie, T. (2005). Regularization and Variable Selection via the Elastic Net. Journal of the Royal Statistical Society Series B: Statistical Methodology, 67(2), 301–320. https://doi.org/10.1111/j.1467-9868.2005.00503.x
