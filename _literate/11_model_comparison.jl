# # Model Comparison

# In the last two tutorials we fitted two models to the same data and then had to choose. In
# [9. **Bayesian Regression with Count Data**](/pages/09_count_reg/) it was easy: one look at the posterior predictive check and
# the Poisson was out. In [10. **Robust Bayesian Regression**](/pages/10_robust_reg/) the same kind of figure
# did not help much, since both likelihoods seemed to describe the data reasonably well.

# Posterior predictive checks are great at telling us *what* is wrong with a model. But as a way of ranking models they depend on
# which figure you choose to draw and on who is looking at it. And the Bayesian workflow (Gelman et al., 2020) leaves us with lots of
# models: we change a prior, a likelihood, add a predictor, and fit everything again. It would be nice to have a number that says
# "this model predicts better than that one", and also to know how far we can trust that number. This tutorial is about both.

# ## Why Not Just Measure the Fit?

# The obvious idea is to check which model fits the observed data better. The problem is that the model has already seen these data.
# It is like grading students with the same questions that they had as homework: those who memorized the answers
# get the same grade as those who understood the subject.

# Let's see it happen. I will simulate 30 observations from a curve plus normal noise. They are
# simulated because I want to know the truth, and because I can simulate as many *new* observations as I want:

using Distributions
using Statistics: mean, var, quantile
using Random: seed!
seed!(123)

curve(x) = sin(3x)

x_toy = rand(Uniform(-1, 1), 30)
y_toy = rand.(Normal.(curve.(x_toy), 0.3))
x_new = rand(Uniform(-1, 1), 10_000)
y_new = rand.(Normal.(curve.(x_new), 0.3));

# Now I fit polynomials of degree 1 (a straight line) to 8 (very flexible). To keep it fast and simple these are least-squares fits,
# no priors yet. The grade of each polynomial is the average **log density** that it gives to some
# observations. If the model expected what happened, the density is high and so is its logarithm:

powers(x, degree) = x .^ (0:degree)'

function log_score(degree, x, y, x_test, y_test)
    β = powers(x, degree) \ y
    σ = sqrt(mean(abs2, y .- powers(x, degree) * β))
    return mean(logpdf.(Normal.(powers(x_test, degree) * β, σ), y_test))
end

degrees = 1:8
score_seen = [log_score(d, x_toy, y_toy, x_toy, y_toy) for d in degrees]
score_new = [log_score(d, x_toy, y_toy, x_new, y_new) for d in degrees];

# On the left we have three of the polynomials. On the right, their grades in the data that they have seen and in the new data:

using CairoMakie
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))

f = Figure()
ax1 = Axis(f[1, 1]; xlabel="x", ylabel="y", limits=(-1, 1, -2, 2))
for d in (1, 3, 8)
    β = powers(x_toy, d) \ y_toy
    lines!(ax1, -1 .. 1, x -> evalpoly(x, β); label="$d")
end
scatter!(ax1, x_toy, y_toy; color=:black)
Legend(f[2, 1], ax1, "degree"; orientation=:horizontal, titleposition=:left)
ax2 = Axis(f[1, 2]; xlabel="degree", ylabel="average log density", xticks=degrees)
scatterlines!(ax2, degrees, score_seen; label="data already seen")
scatterlines!(ax2, degrees, score_new; label="new data")
Legend(f[2, 2], ax2; orientation=:horizontal)
save(joinpath(@OUTPUT, "overfitting.svg"), f); # hide

# \figalt{Two panels. On the left, 30 points with polynomials of degree 1, 3 and 8; the straight line misses the curve, while the other two follow the points and look very similar. On the right, the average log density against the degree: for the data already seen it always goes up, for new data it is highest at degree 3}{overfitting}
# \center{*Left: polynomials fitted to 30 simulated observations. Right: how well they predict, higher is better*} \\

# The straight line is clearly wrong, but can you tell by eye which one is better, degree 3 or degree 8? I can't. The right side can.
# In the data already seen (blue), more flexibility **never** makes it worse. It cannot be otherwise: a polynomial of
# degree 8 can do everything that one of degree 3 can, and more. But in the new data (orange) the best grade is the one of degree 3, and
# the more flexible polynomials do worse. They are learning the noise of these 30 points. This is **overfitting**.

# So what we want is the orange line. The catch is that in real life we don't have 10,000 new observations.

# ## Predictive Accuracy

# Let's bring back Bayes. A Bayesian model does not predict with a single value of the parameters. It predicts with the
# **posterior predictive distribution**, which averages the likelihood of a new observation $\tilde{y}_i$ over the whole posterior:

# $$ P(\tilde{y}_i \mid \mathbf{y}) = \int P(\tilde{y}_i \mid \boldsymbol{\theta}) P(\boldsymbol{\theta} \mid \mathbf{y}) \, d\boldsymbol{\theta} $$

# The higher the probability (or density) that it gives to what really happens, the better the model predicts. Now take the logarithm,
# average over everything that could happen, and sum over the $N$ observations. This is the **expected log pointwise predictive density**, or
# $\text{elpd}$ for its friends:

# $$ \text{elpd} = \sum_{i=1}^N \int P_t(\tilde{y}_i) \log P(\tilde{y}_i \mid \mathbf{y}) \, d\tilde{y}_i $$

# Here $P_t$ is the true data generating process, the one that decides how often each $\tilde{y}_i$ happens. For counts, as in our
# roaches, the integral over $\tilde{y}_i$ is a sum. **The higher the $\text{elpd}$, the better.** Its absolute value means
# little, and it is usually negative. What we care about is the *difference* between two models on the same data.

# There is just one problem: if we knew $P_t$ we would not need a model. What we can compute, with $S$ draws
# $\boldsymbol{\theta}^s$ from the posterior, is the same thing in the observed data. This is the **log pointwise predictive density**:

# $$ \widehat{\text{lppd}} = \sum_{i=1}^N \log \left( \frac{1}{S} \sum_{s=1}^S P(y_i \mid \boldsymbol{\theta}^s) \right) $$

# This is the Bayesian version of the blue line of our figure: it uses each $y_i$ twice, first to fit the model and then to grade it. Everything that
# follows is a way of getting from the blue line to the orange one.

# ## A Bit of History: AIC and DIC

# Why the logarithm? It comes from information theory. The **entropy** $H(P_t) = -\sum P_t \log P_t$ measures how unpredictable the world is, even
# for those who know the true $P_t$. If instead we predict with a model $P_M$, we are more surprised than necessary, and that excess is
# the Kullback-Leibler divergence:

# $$ D(P_t, P_M) = \sum P_t \log P_t - \sum P_t \log P_M = -H(P_t) - \sum P_t \log P_M $$

# The entropy does not depend on the model. So the model with the smallest divergence from the truth is the one with the highest
# $\sum P_t \log P_M$, and that is the expected log score that we have just defined.

# In the past nobody had the computing power to evaluate this for a full posterior, so the first criteria used a single point estimate of the
# parameters and a correction for the number of parameters. They live on the *deviance* scale, *i.e.* multiplied by $-2$, for historical
# reasons. There, **lower** is better. The oldest one is the AIC (Akaike, 1973), with the maximum likelihood estimate and the number of free parameters $k$:

# $$ \text{AIC} = -2 \log P(\mathbf{y} \mid \hat{\boldsymbol{\theta}}_\text{mle}) + 2k $$

# See the shape of it: the fit to the data already seen, and a penalty for flexibility. As an approximation to the out-of-sample deviance of a Bayesian model,
# the AIC is only reliable when the priors are flat or overwhelmed by the data, the posterior is approximately a
# multivariate normal, and $N \gg k$ (McElreath, 2020).

# The DIC (Spiegelhalter et al., 2002) replaces the maximum likelihood estimate by the posterior mean
# $\hat{\boldsymbol{\theta}}_\text{Bayes}$, and counts the parameters with the help of the posterior:

# $$
# \begin{aligned}
# \text{DIC} &= -2 \log P(\mathbf{y} \mid \hat{\boldsymbol{\theta}}_\text{Bayes}) + 2 p_\text{DIC} \\
# p_\text{DIC} &= 2 \left( \log P(\mathbf{y} \mid \hat{\boldsymbol{\theta}}_\text{Bayes}) - \frac{1}{S} \sum_{s=1}^S \log P(\mathbf{y} \mid \boldsymbol{\theta}^s) \right)
# \end{aligned}
# $$

# Now the priors can be informative, but the posterior still has to be close to a multivariate normal, with much more data than effective parameters ($N \gg p_\text{DIC}$). And it still
# grades a point estimate and not the whole posterior, which is the source of some of its known problems (van der Linde, 2005). You will find both
# in older papers. Today we can do better.

# ## Leave-One-Out Cross-Validation (LOO)

# If we don't have new data, let's pretend. Hide one observation, fit the model to the others, and see how well it predicts the one that
# was hidden. Repeat it for every observation and sum everything. This is **leave-one-out cross-validation**:

# $$ \text{elpd}_\text{loo} = \sum_{i=1}^N \log P(y_i \mid \mathbf{y}_{-i}) $$

# where $\mathbf{y}_{-i}$ are the data without the observation $i$ and

# $$ P(y_i \mid \mathbf{y}_{-i}) = \int P(y_i \mid \boldsymbol{\theta}) P(\boldsymbol{\theta} \mid \mathbf{y}_{-i}) \, d\boldsymbol{\theta} $$

# Does it work? Let's do it with our polynomials. Each one is fitted 30 times and always graded on the point that it has not seen:

function loo_score(degree)
    return mean(eachindex(y_toy)) do i
        rest = setdiff(eachindex(y_toy), i)
        log_score(degree, x_toy[rest], y_toy[rest], x_toy[[i]], y_toy[[i]])
    end
end

f = Figure()
ax = Axis(f[1, 1]; xlabel="degree", ylabel="average log density", xticks=degrees)
scatterlines!(ax, degrees, score_seen; label="data already seen")
scatterlines!(ax, degrees, score_new; label="new data")
scatterlines!(ax, degrees, loo_score.(degrees); linestyle=:dash, label="leave-one-out")
Legend(f[2, 1], ax; orientation=:horizontal)
save(joinpath(@OUTPUT, "overfitting_loo.svg"), f); # hide

# \figalt{The average log density against the degree of the polynomial. The leave-one-out line has its highest point at degree 3, like the line of the new data, while the line of the data already seen only goes up}{overfitting_loo}
# \center{*Leave-one-out uses only the 30 observations that we have, and it also picks the polynomial of degree 3*} \\

# It is not perfect, we only have 30 observations after all, but it finds the same peak as the 10,000 new observations, and it did not
# need any of them.

# The difference between the grade in the data already seen and the honest one tells us how much the model adapts to the data. We call it the **effective number of
# parameters**:

# $$ \hat{p}_\text{loo} = \widehat{\text{lppd}} - \widehat{\text{elpd}}_\text{loo} $$

# If it goes well, it is similar to or smaller than the number of parameters in the model. If it is much larger, something is wrong. Keep this in mind for later.

# ### Two Alternatives: WAIC and K-fold

# The **WAIC**, *Widely Applicable Information Criterion* (Watanabe, 2010), also estimates the $\text{elpd}$, but without leaving anything out. It is a penalty again,
# as in the AIC and the DIC, but now it uses the full posterior distribution:

# $$
# \begin{aligned}
# \widehat{\text{elpd}}_\text{waic} &= \widehat{\text{lppd}} - \hat{p}_\text{waic} \\
# \hat{p}_\text{waic} &= \sum_{i=1}^N V_{s=1}^S \left( \log P(y_i \mid \boldsymbol{\theta}^s) \right)
# \end{aligned}
# $$

# where $V_{s=1}^S$ is the sample variance over the $S$ draws, $V_{s=1}^S a_s = \frac{1}{S-1} \sum_{s=1}^S (a_s - \bar{a})^2$. The intuition is that
# if the posterior can't decide how probable $y_i$ is, then it depends a lot on $y_i$ itself. WAIC and LOO are asymptotically equal, but with finite data LOO
# is more robust (Vehtari et al., 2017).

# In **$K$-fold cross-validation** we split the data in $K$ parts and leave out one part at a time, instead of one observation at a time. We have to
# fit the model $K$ times, typically 10.

# ## Doing LOO with a Single Fit

# LOO has an obvious drawback: for our 262 apartments we would have to sample from 262 posteriors. For the polynomials it took no time. For a model that takes
# one hour, it would take 11 days.

# But removing one observation among many should barely change the posterior. So maybe we can reuse the draws that we already have
# and only *adjust* them a bit. This is **importance sampling**: we have draws from one distribution (the full posterior), we want averages over another
# (the posterior without $y_i$), and we correct for the mismatch by giving a weight to each draw.

# If the observations are independent given the parameters, then the posterior is proportional to $P(\boldsymbol{\theta} \mid \mathbf{y}_{-i}) \cdot P(y_i \mid \boldsymbol{\theta})$.
# To remove $y_i$ we just divide by its likelihood (Gelfand et al., 1992):

# $$ r_i^s = \frac{1}{P(y_i \mid \boldsymbol{\theta}^s)} \propto \frac{P(\boldsymbol{\theta}^s \mid \mathbf{y}_{-i})}{P(\boldsymbol{\theta}^s \mid \mathbf{y})} $$

# The draws for which $y_i$ was a surprise gain weight, since without $y_i$ they would be more common. Then LOO is a weighted average:

# $$ P(y_i \mid \mathbf{y}_{-i}) \approx \frac{\sum_{s=1}^S r_i^s P(y_i \mid \boldsymbol{\theta}^s)}{\sum_{s=1}^S r_i^s} $$

# No need to fit the model again. But there is a catch. The posterior without $y_i$ tends to be wider than the full posterior, so it needs draws from regions in which we have
# very few of them. The few that we have there get enormous weights, and the result ends up depending on a handful of draws. The
# variance of the weights can even be infinite.

# ### Pareto Smoothing

# The solution is **Pareto smoothed importance sampling** (PSIS) by Vehtari et al. (2017, 2024). For each observation, we fit a generalized Pareto distribution, which is a
# distribution made for long tails, to the largest weights. Then we replace those weights by the values that we would expect
# from the fitted distribution, so a single lucky draw does not have the final word, and we truncate what is still too large. With the
# smoothed weights $w_i^s$ we have the **PSIS-LOO**:

# $$ \widehat{\text{elpd}}_\text{psis-loo} = \sum_{i=1}^N \log \left( \frac{\sum_{s=1}^S w_i^s P(y_i \mid \boldsymbol{\theta}^s)}{\sum_{s=1}^S w_i^s} \right) $$

# The best part is that this comes with its own alarm. The shape parameter $k$ of a generalized Pareto distribution measures how long its tail is:

# * $k < 0.5$ -- the variance is finite, and averages converge quickly.
# * $0.5 \leq k < 1$ -- the variance is infinite, but the mean exists.
# * $k \geq 1$ -- not even the mean exists.

# We have one estimate $\hat{k}$ for each observation, and it tells us how the weights of that observation behave *in the draws that we have*.
# Below 0.5 everything is fine, the smoothed estimate still works well until around 0.7, and with $\hat{k} \geq 1$ the weights behave as if
# they had no mean: don't trust the estimate.

# In practice we want $\hat{k} < \min\left(1 - \frac{1}{\log_{10}(S)}, 0.7\right)$ (Vehtari et al., 2024). The first term matters when we have few draws. With our usual
# $S = 4{,}000$ it is around 0.72, so the limit is 0.7.

# A high $\hat{k}$ means that the posterior changes a lot when we remove that single observation. So it is not only a computational
# detail, it also points to the observations with the most influence on your model.

# ## Example - Roaches Extermination, Again

# Let's go back to the roaches of [9. **Bayesian Regression with Count Data**](/pages/09_count_reg/), with the same data preparation:

using CSV
using DataFrames

url = "https://raw.githubusercontent.com/storopoli/Bayesian-Julia/master/datasets/roaches.csv"
roaches = CSV.read(download(url), DataFrame)

roaches.roach100 = roaches.roach1 ./ 100
X = Matrix(select(roaches, [:roach100, :treatment, :senior]))
y = roaches.y
offset = log.(roaches.exposure2);

# And these are the same two models, the Poisson and the negative binomial, with the same priors:

using Turing
setprogress!(false) # hide

@model function poissonreg(X, y, offset)
    #priors
    α ~ Normal(0, 2.5)
    β ~ filldist(TDist(3), size(X, 2))

    #likelihood
    y ~ arraydist(LogPoisson.(α .+ X * β .+ offset))
end

function NegativeBinomial2(μ, ϕ)
    return NegativeBinomial(ϕ, ϕ / (ϕ + μ); check_args=false)
end

@model function negbinreg(X, y, offset)
    #priors
    α ~ Normal(0, 2.5)
    β ~ filldist(TDist(3), size(X, 2))
    ϕ⁻ ~ Exponential(1)
    ϕ = 1 / ϕ⁻

    #likelihood
    y ~ arraydist(NegativeBinomial2.(exp.(α .+ X * β .+ offset), ϕ))
end;

# ### Too Many Zeros?

# More than a third of the apartments had no roaches at all. A natural suspicion is that there are two kinds of zeros. Some
# apartments have roaches but we were lucky and caught none. Others simply don't have roaches, and no trap would ever change that. This is called
# **zero inflation**. With probability $\gamma$ we have a *structural* zero, otherwise the count comes from our usual distribution:

# $$
# P(y_i) =
# \begin{cases}
# \gamma + (1 - \gamma) \cdot P_\text{count}(0) & \text{if } y_i = 0 \\
# (1 - \gamma) \cdot P_\text{count}(y_i) & \text{if } y_i > 0
# \end{cases}
# $$

# where $P_\text{count}$ is either the Poisson or the negative binomial. `Distributions.jl` does not have a zero-inflated distribution, but it is easy to create our own. We need a type, its
# log probability and a way to simulate from it:

using Random: AbstractRNG
using StatsFuns: logaddexp

struct ZeroInflated{T<:Real,D<:DiscreteUnivariateDistribution} <:
       DiscreteUnivariateDistribution
    γ::T
    count::D
end

function Distributions.logpdf(d::ZeroInflated, y::Real)
    from_count = log1p(-d.γ) + logpdf(d.count, y)
    return y == 0 ? logaddexp(log(d.γ), from_count) : from_count
end

Base.rand(rng::AbstractRNG, d::ZeroInflated) = rand(rng) < d.γ ? 0 : rand(rng, d.count)
Base.minimum(d::ZeroInflated) = 0
Base.maximum(d::ZeroInflated) = maximum(d.count)

# `log1p(-γ)` is $\log(1 - \gamma)$, and `logaddexp(a, b)` is $\log(e^a + e^b)$, both without losing precision. A quick sanity check: the
# probabilities should sum to 1, and for $\gamma = 0.3$ and a Poisson with mean 5 the probability of zero should be $0.3 + 0.7 \cdot e^{-5} \approx 0.305$:

toy = ZeroInflated(0.3, Poisson(5))
sum(pdf.(toy, 0:100)), pdf(toy, 0), mean(rand(toy, 10_000) .== 0)

# You may have seen zero-inflated models in Turing written with `@addlogprob!`, which adds any number to the log probability of the model. It is fine for
# sampling, but not for model comparison: LOO needs to know the likelihood of **each observation**, and Turing can only tell us that if they are written with a `~`.

# Now the models. They are the same as before with an additional $\gamma \sim \text{Beta}(1, 1)$, a uniform distribution between 0 and 1:

@model function zi_poissonreg(X, y, offset)
    #priors
    α ~ Normal(0, 2.5)
    β ~ filldist(TDist(3), size(X, 2))
    γ ~ Beta(1, 1)

    #likelihood
    y ~ arraydist(ZeroInflated.(γ, LogPoisson.(α .+ X * β .+ offset)))
end

@model function zi_negbinreg(X, y, offset)
    #priors
    α ~ Normal(0, 2.5)
    β ~ filldist(TDist(3), size(X, 2))
    ϕ⁻ ~ Exponential(1)
    ϕ = 1 / ϕ⁻
    γ ~ Beta(1, 1)

    #likelihood
    y ~ arraydist(ZeroInflated.(γ, NegativeBinomial2.(exp.(α .+ X * β .+ offset), ϕ)))
end;

# Since we have four models, I will put them in a named tuple and use `map()` to sample from all of them. The `NUTS(0.9)` asks for smaller steps than the
# default, which avoids the stray divergent transitions that we have discussed in the count regression tutorial:

using FlexiChains

models = (;
    poisson=poissonreg(X, y, offset),
    negbin=negbinreg(X, y, offset),
    zi_poisson=zi_poissonreg(X, y, offset),
    zi_negbin=zi_negbinreg(X, y, offset),
)
chains = map(model -> sample(model, NUTS(0.9), MCMCThreads(), 1_000, 4), models)

summaries = [DataFrame(summarystats(chain)) for chain in chains]
DataFrame(;
    model=collect(keys(chains)),
    max_rhat=[maximum(s.rhat) for s in summaries],
    min_ess_bulk=[minimum(s.ess_bulk) for s in summaries],
    min_ess_tail=[minimum(s.ess_tail) for s in summaries],
    divergences=[sum(chain[:numerical_error]) for chain in chains],
)

# All the `rhat` are below `1.01`, with plenty of effective samples and no divergences. And what do the two new models say about the proportion of structural zeros?

γ_draws = [vec(chains[name][@varname(γ)]) for name in (:zi_poisson, :zi_negbin)]
DataFrame(;
    model=["zi_poisson", "zi_negbin"],
    lower=quantile.(γ_draws, 0.025),
    median=quantile.(γ_draws, 0.5),
    upper=quantile.(γ_draws, 0.975),
)

# They disagree. The Poisson can hardly produce zeros by itself, so it uses $\gamma$ to explain nearly all of the 36% that we observed. The negative binomial already knows how to produce lots
# of zeros, and it has little use for $\gamma$. Is it worth having it there?

# ### PSIS-LOO in Julia

# The function is `loo()` from `PosteriorStats.jl`. We give it the model and the chain. It gets the likelihood of each observation for
# each draw and does all that we have seen above:

using PosteriorStats

loos = map((model, chain) -> loo(model, chain; factorize=true).loo, models, chains)
loos.negbin

# \warn{Don't forget the `factorize=true`. Our likelihood is a single statement, `y ~ arraydist(...)`, so by default Turing thinks that the 262 apartments are **one** observation. LOO then leaves out the whole dataset at once,
# and you get an `elpd` that looks reasonable and is meaningless. The clues are a summary that says `1 parameters` instead of `262 parameters`, and a `NaN` as the standard error. If you write the likelihood as a loop with `y[i] ~ ...` you don't need it.}

# We have the `elpd` (rounded, around -900), its standard error and the effective number of parameters `p`, followed by a summary of the $\hat{k}$ values.
# For the negative binomial `p` is around 6, not far from its 5 parameters.

# By the way, if you find older material that uses `ParetoSmooth.jl`: its repository is now archived, and its `loo` and `loo_compare` became `loo` and `compare` in `PosteriorStats.jl`.

# Is this number right? We can calculate the WAIC by hand with a few lines, straight from the formulas, and compare. The function
# `pointwise_loglikelihoods()` gives us $\log P(y_i \mid \boldsymbol{\theta}^s)$ for every draw and every apartment, and it needs the same `factorize=true`:

function log_likelihood(model, chain)
    return pointwise_loglikelihoods(model, chain; factorize=true)[@varname(y), stack = true]
end

log_lik = log_likelihood(models.negbin, chains.negbin) # iterations × chains × apartments
lppd = sum(log.(mean(exp.(log_lik); dims=(1, 2))))
p_waic = sum(var(log_lik; dims=(1, 2)))
DataFrame(; lppd, p_waic, elpd_waic=lppd - p_waic, elpd_loo=loos.negbin.estimates.elpd)

# Two different roads and almost the same place. (I wrote the `lppd` as in the formula. If your log-likelihoods are very negative,
# `exp()` can underflow to zero, and `logsumexp()` from `StatsFuns.jl` is the safe way to do it.)

# ### Can We Trust It?

# When you run `loo()` you will also see warnings about Pareto shape values. Let's count how many apartments are above 0.7 in each model, together
# with `p` and the real number of parameters:

pareto_k = map(result -> vec(result.pointwise.pareto_shape), loos)
DataFrame(;
    model=collect(keys(loos)),
    parameters=[4, 5, 5, 6],
    p=[result.estimates.p for result in loos],
    bad_k=[count(>(0.7), k) for k in pareto_k],
    max_k=[maximum(k) for k in pareto_k],
)

#-

f = Figure(; size=(700, 600))
positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
for (position, name) in zip(positions, keys(pareto_k))
    panel = Axis(
        f[position...];
        title=string(name),
        xlabel="roaches caught",
        ylabel="Pareto k",
        xscale=Makie.pseudolog10,
        xticks=[0, 1, 10, 100],
    )
    hlines!(panel, 0.7; color=:gray, linestyle=:dash)
    scatter!(panel, y, pareto_k[name]; alpha=0.6)
end
linkaxes!(contents(f[1:2, 1:2])...)
save(joinpath(@OUTPUT, "pareto_k.svg"), f); # hide

# \figalt{Four panels, one for each model, with the Pareto k of each apartment against the number of roaches caught. In the two Poisson models several apartments, most of them with more than 100 roaches, are far above the line at 0.7. In the two negative binomial models almost all are below it}{pareto_k}
# \center{*Pareto $\hat{k}$ of each apartment. Above the dashed line (0.7) we should not trust the approximation*} \\

# The two Poisson models are full of problems, and most of them are apartments with lots of roaches. The Poisson can't accept a count that is far from its mean,
# so each of these apartments drags the coefficients in its direction, and without it the posterior would be somewhere else. Also look at `p`: the Poisson has 4 parameters and behaves as if it had close to 300.
# Here, both point to what the posterior predictive check of the count regression tutorial had already shown us: **the model is bad**. PSIS is only the messenger.

# We can look inside the worst case and see what share of the total (raw) weight belongs to its largest weight:

worst = argmax(pareto_k.poisson)
log_weights = -log_likelihood(models.poisson, chains.poisson)[:, :, worst]
weights = exp.(log_weights .- maximum(log_weights))
(; apartment=worst, roaches=y[worst], largest_share=maximum(weights) / sum(weights))

# (Subtracting the largest log weight before the `exp` avoids an overflow and does not change the shares.) We have 4,000 draws, and in
# this run a single one of them carries around half of the weight. This is hardly an average anymore.

# ### What to Do When Pareto k Is High

# If the model is clearly bad, as the Poisson is, nothing: throw it away. But a high $\hat{k}$ also shows up in good models, when
# a single observation carries a lot of information: an unusual apartment, as in our negative binomial, or a group with few
# observations in a multilevel model. If it is a model that you care about, you have some options:

# * Sample more. With few draws the limit is lower than 0.7, and $\hat{k}$ is itself an estimate, so a value that is only a bit above the limit may clear up. A really long tail will not go away.
# * Improve the model, for example with a likelihood that has longer tails.
# * If there are only a few, do those the honest way: refit the model without the observation and see how well it predicts it.
# * If there are many, use $K$-fold cross-validation.

# The third option is easy to write. We fit the model without the apartment $i$, and then calculate the likelihood of the apartment $i$ for each draw:

function refit_elpd(model, i)
    rest = setdiff(eachindex(y), i)
    model_rest = model(X[rest, :], y[rest], offset[rest])
    chain = sample(model_rest, NUTS(0.9), MCMCThreads(), 1_000, 4)
    model_i = model(X[[i], :], y[[i]], offset[[i]])
    return log(mean(exp.(log_likelihood(model_i, chain))))
end

worst_negbin = argmax(pareto_k.negbin)
DataFrame(;
    model=["negbin", "zi_negbin"],
    apartment=worst_negbin,
    pareto_k=[pareto_k.negbin[worst_negbin], pareto_k.zi_negbin[worst_negbin]],
    psis_loo=[
        loos.negbin.pointwise.elpd[worst_negbin],
        loos.zi_negbin.pointwise.elpd[worst_negbin],
    ],
    refit=[refit_elpd(negbinreg, worst_negbin), refit_elpd(zi_negbinreg, worst_negbin)],
)

# This is the apartment with the highest $\hat{k}$ in the negative binomial, and I did the same for its zero-inflated version. In both, PSIS-LOO
# is within a tenth of a unit of the refit, so the comparison between the two negative binomials stands. (The refit is a simulation too, so it has its own noise.)

# I would not try this with the worst apartment of the Poisson. It is so far from what that model expects that the 4,000 draws of the refit
# would not reach the region that matters either.

# ## Comparing the Models

# Now we put everything together with `compare()`:

comparison = DataFrame(compare(loos))
select(comparison, :name, :elpd, :se_elpd, :elpd_diff, :se_elpd_diff, :weight)

# The best model comes first, and `elpd_diff` is how far each of the others is **behind** it.

# \warn{Mind the sign. Julia's `compare()` shows the differences of the worse models as positive numbers. In R, `loo_compare()` shows them as negative numbers. In both cases the best model has
# a difference of 0.}

# A difference is an estimate from 262 apartments, so it has a standard error. If $d_i$ is the difference between the two models in the
# apartment $i$:

# $$ \text{elpd}_\text{diff} = \sum_{i=1}^N d_i, \quad \text{se}_\text{diff} = \sqrt{N \cdot V_{i=1}^N d_i} $$

# Always use this one, and not the `se_elpd` of each model. When two models are similar, the apartments that are difficult for one are
# also difficult for the other, and the difference is known much better than each `elpd`. Look at the two negative binomials: a standard error of
# around 37 for each `elpd`, and less than 1 for the difference.

# So how do we read the table? [Vehtari's cross-validation FAQ](https://users.aalto.fi/~ave/CV-FAQ.html) has a rule of thumb:

# 1. If the difference is **smaller than 4**, it is small. The models predict about equally well, even if the standard error is small too.
# 2. If it is larger than 4, compare it with its standard error. It should be several times larger for us to be confident. This works well with more than 100 observations and models that are not badly wrong (Sivula et al., 2025).

# We have both situations in our table.

# ### The Easy Case

# Both Poisson models are *thousands* of units behind, and several standard errors away. Because of all those high $\hat{k}$ their own `elpd` is not reliable,
# and neither is the standard error when a model is this wrong. But an error of a few hundred units would not save them. For the Poisson it is the same conclusion
# that we took from the posterior predictive check.

# ### The Close Call

# The two negative binomials are around 1 unit apart. That is well below 4, so we **can't say** that one predicts better than the other. There is no clear gain from the zero inflation in these apartments.

# The `elpd` is a sum over apartments, so we can also ask who decides each comparison. Positive values are apartments that the negative binomial predicts better:

elpd_i = map(result -> vec(result.pointwise.elpd), loos)

f = Figure()
for (i, other) in enumerate((:poisson, :zi_negbin))
    panel = Axis(
        f[1, i];
        title="negbin against $other",
        xlabel="roaches caught",
        ylabel="difference in elpd",
        xscale=Makie.pseudolog10,
        xticks=[0, 1, 10, 100],
    )
    hlines!(panel, 0; color=:gray, linestyle=:dash)
    scatter!(panel, y, elpd_i.negbin .- elpd_i[other]; alpha=0.6)
end
save(joinpath(@OUTPUT, "elpd_diff.svg"), f); # hide

# \figalt{Two panels with the difference in elpd of each apartment against the number of roaches caught. Against the Poisson the differences reach more than 300 for the apartments with more than 100 roaches. Against the zero-inflated negative binomial all of them are between -0.2 and 0.2, negative for many apartments with zero roaches and positive for those with a few}{elpd_diff}
# \center{*Difference in elpd for each apartment, negative binomial minus the other model. Beware: the two vertical scales are very different*} \\

# On the left, the negative binomial wins big in the apartments with many roaches. Around two dozen apartments are responsible for more than half of the total difference. On the right, the differences are tiny. The zero-inflated model
# gains a bit in some of the apartments without roaches, as expected, and pays for it in those that have just a few of them.

# So which one should we use? When two models predict equally well I prefer the simpler one, here the negative binomial without zero inflation. But this is not a law.
# If you have good reasons to believe in structural zeros, or if $\gamma$ is the reason for your research, keep the larger model. Its posterior
# for $\gamma$ already tells you that it can be close to zero.

# And what about the `weight`? These are **stacking weights** (Yao et al., 2018). They answer a different question: if we could mix the
# predictions of our $M$ models, which proportions would predict best?

# $$ \max_{w} \sum_{i=1}^N \log \sum_{m=1}^M w_m P(y_i \mid \mathbf{y}_{-i}, \text{model}_m), \quad w_m \geq 0, \quad \sum_{m=1}^M w_m = 1 $$

# They are **not** the probability of each model being true. The zero-inflated negative binomial has a weight of practically zero, and it is the second best model! Its predictions are nearly the same as those of the negative binomial, so
# adding it to the mix does not improve anything. The two Poisson models are terrible, but they have sharp predictions, and in the apartments where they
# happen to be right they do better than the others. So they get a small share. (With all their high $\hat{k}$, don't read much into the exact values.)

# ## What LOO Can't Tell You

# * **It measures prediction, not truth.** The best model in the table is only the best of those that you had the idea of fitting. All of them can be bad, so keep doing posterior predictive checks. In the count regression tutorial we saw that the negative binomial exaggerates the worst infestations, and nothing in our table shows that.
# * **It does not know about causes.** A variable that should not be in a causal model can improve the predictions, and the model with the best `elpd` can have a treatment effect that is completely wrong. Choose what to control for with your knowledge of the problem, not with LOO.
# * **Leaving one observation out has to match your prediction problem.** In time series and spatial data the neighbors of an observation tell us a lot about it, so leaving out only one is usually too easy. If your goal is to predict the future or new places, leave out the future or whole blocks. Also, the shortcut that removes an observation by dividing by its likelihood needs observations that are independent given the parameters, as we assume for our apartments.
# * **The models need the same outcome**: the same observations, on the same scale. You can't compare a Poisson for $y$ with a normal regression for $\log(y)$ just by looking at their `elpd`.

# Finally, all of this is for comparing a few models that make sense to you. If you try hundreds of them, the best one will be there partly by luck, and we are back to overfitting.

# ## References

# Akaike, H. (1973). Information theory and an extension of the maximum likelihood principle. In B. N. Petrov & F. Csáki (Eds.), Second International Symposium on Information Theory (pp. 267–281). Akadémiai Kiadó.
#
# Gelfand, A. E., Dey, D. K., & Chang, H. (1992). Model determination using predictive distributions with implementation via sampling-based methods. In J. M. Bernardo, J. O. Berger, A. P. Dawid, & A. F. M. Smith (Eds.), Bayesian Statistics 4 (pp. 147–167). Oxford University Press.
#
# Gelman, A., Vehtari, A., Simpson, D., Margossian, C. C., Carpenter, B., Yao, Y., … Modrák, M. (2020, November 3). Bayesian Workflow. Retrieved February 4, 2021, from http://arxiv.org/abs/2011.01808
#
# McElreath, R. (2020). *Statistical rethinking: A Bayesian course with examples in R and Stan* (2nd ed.). CRC press.
#
# Sivula, T., Magnusson, M., Matamoros, A. A., & Vehtari, A. (2025). Uncertainty in Bayesian Leave-One-Out Cross-Validation Based Model Comparison. Bayesian Analysis. Advance online publication. https://doi.org/10.1214/25-BA1569
#
# Spiegelhalter, D. J., Best, N. G., Carlin, B. P., & van der Linde, A. (2002). Bayesian measures of model complexity and fit. Journal of the Royal Statistical Society: Series B (Statistical Methodology), 64(4), 583–639. https://doi.org/10.1111/1467-9868.00353
#
# van der Linde, A. (2005). DIC in variable selection. Statistica Neerlandica, 59(1), 45–56. https://doi.org/10.1111/j.1467-9574.2005.00278.x
#
# Vehtari, A., Gelman, A., & Gabry, J. (2017). Practical Bayesian model evaluation using leave-one-out cross-validation and WAIC. Statistics and Computing, 27(5), 1413–1432. https://doi.org/10.1007/s11222-016-9696-4
#
# Vehtari, A., Simpson, D., Gelman, A., Yao, Y., & Gabry, J. (2024). Pareto Smoothed Importance Sampling. Journal of Machine Learning Research, 25(72), 1–58. https://jmlr.org/papers/v25/19-556.html
#
# Watanabe, S. (2010). Asymptotic equivalence of Bayes cross validation and widely applicable information criterion in singular learning theory. Journal of Machine Learning Research, 11(116), 3571–3594. https://jmlr.org/papers/v11/watanabe10a.html
#
# Yao, Y., Vehtari, A., Simpson, D., & Gelman, A. (2018). Using stacking to average Bayesian predictive distributions (with discussion). Bayesian Analysis, 13(3), 917–1007. https://doi.org/10.1214/17-BA1091
