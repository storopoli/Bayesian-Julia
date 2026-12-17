# # Latent Variables and Marginalization

# The Old Faithful geyser, in Yellowstone, erupts many times a day, and the visitors want to know how long they have to wait for the next eruption.
# Here are 272 of these waits, in minutes (Härdle, 1991; a more complete version of these data is in Azzalini & Bowman, 1990):

using CSV
using DataFrames
using CairoMakie
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))

url = "https://raw.githubusercontent.com/storopoli/Bayesian-Julia/master/datasets/faithful.csv"
faithful = CSV.read(download(url), DataFrame)
waiting = faithful.waiting

f, ax, h = hist(
    waiting;
    bins=42:3:99,
    strokewidth=1,
    strokecolor=:white,
    axis=(; xlabel="waiting time (minutes)", ylabel="number of waits"),
)
save(joinpath(@OUTPUT, "waits.svg"), f); # hide

# \figalt{Histogram of 272 waiting times between 43 and 96 minutes, with two separate humps: a smaller one around 55 minutes and a larger one around 80 minutes}{waits}
# \center{*Waiting time until the next eruption of Old Faithful*} \\

# Two humps. It looks like there are *short waits* and *long waits*, and everything would be easy if we had a column in our data that says which wait is of which kind.
# We don't. Nobody wrote it down. But we can still put that column in the model, and let Bayes fill it in. That is a **latent variable**, and this tutorial is about what to do with them.

# ## What Are Latent Variables?

# A **latent variable** is a variable that is part of the model but is not observed (from the Latin *latere*, to lie hidden). The social sciences are full of them:

# * The **group** that somebody belongs to, when nobody recorded it: voters who had already decided and voters who had not.
# * A **value that is missing**: the respondent who left the income question blank does have an income.
# * The **moment when something changed**: we have the number of strikes in each year, but not the year in which the mood turned.

# You may say that the parameters of a model are not observed either, and you are right. In Bayesian statistics both are unknown and both get a probability distribution, so
# the line between them is only a convention. We usually call *parameters* the **global** quantities, shared by all the observations, and *latent variables* the **local** ones, which belong to one observation or to one group. I will write
# $\boldsymbol{\theta}$ for all the parameters and $z_n$ for the latent variable of the observation $y_n$.

# The model tells the story of how the data came to be. First comes the latent variable, and then the observation that depends on it:

# $$ P(\mathbf{y}, \mathbf{z}, \boldsymbol{\theta}) = P(\boldsymbol{\theta}) \prod_{n=1}^N P(z_n \mid \boldsymbol{\theta}) P(y_n \mid z_n, \boldsymbol{\theta}) $$

# We only see $\mathbf{y}$. Everything else goes to the posterior, $P(\boldsymbol{\theta}, \mathbf{z} \mid \mathbf{y})$.

# By the way, you have already met some of them:

# | **Tutorial**                                                  | **Latent variable**                                  | **Type**   | **What we did with it**                         |
# |---------------------------------------------------------------|------------------------------------------------------|------------|-------------------------------------------------|
# | [11. **Model Comparison**](/pages/11_model_comparison/)       | is this zero a structural one?                       | discrete   | it disappeared inside our `ZeroInflated`        |
# | [12. **Multilevel Models**](/pages/12_multilevel_models/)     | the intercept $\alpha_j$ of each group               | continuous | sampled with NUTS                               |
# | [14. **Sparse Regression**](/pages/14_sparse_regression/)     | horseshoe: the local shrinkage $\lambda_k$           | continuous | sampled with NUTS                               |
# | [14. **Sparse Regression**](/pages/14_sparse_regression/)     | spike-and-slab: is the coefficient in or out?        | discrete   | gave up, and used the horseshoe instead         |

# See the pattern? The **continuous** ones are no trouble at all. NUTS samples them like any other parameter. The **discrete** ones never showed up in a model of ours.

# ## NUTS and Discrete Parameters

# In [5. **Markov Chain Monte Carlo (MCMC)**](/pages/05_MCMC/) we saw how Hamiltonian Monte Carlo and NUTS move around: at every step they look at the *gradient* of the log posterior, which tells them how it changes when a
# parameter moves a tiny bit, and follow it. But what is a tiny bit for a variable that is either 1 or 2?

f = Figure(; size=(800, 350))
ax1 = Axis(f[1, 1]; xlabel="θ", ylabel="log posterior", title="continuous")
lines!(ax1, -3 .. 3, θ -> -θ^2 / 2)
lines!(ax1, 0.5 .. 2.5, θ -> -1.125 - 1.5 * (θ - 1.5); color=:red)
scatter!(ax1, 1.5, -1.125; color=:red, markersize=14)
ax2 = Axis(f[1, 2]; xlabel="z", ylabel="probability", title="discrete", xticks=1:3)
barplot!(ax2, 1:3, [0.2, 0.55, 0.25]; width=0.1)
save(joinpath(@OUTPUT, "gradient.svg"), f); # hide

# \figalt{Two panels. On the left a smooth curve, the log posterior of a continuous parameter, with its tangent line at one point. On the right three thin bars at 1, 2 and 3, the probabilities of a discrete variable, with nothing between them}{gradient}
# \center{*Left: there is a slope to follow. Right: there is nothing between 1 and 2*} \\

# Let's see what Turing says about it. This is the model for our waits as I would like to write it. Each wait is a short one ($z_n = 1$) with probability $w$ or a long one ($z_n = 2$) with probability $1 - w$, and each kind has its own normal distribution
# ($\sigma$ is always a standard deviation):

# $$
# \begin{aligned}
# y_n \mid z_n &\sim \text{Normal}(\mu_{z_n}, \sigma_{z_n}) \\
# z_n &\sim \text{Categorical}(w, 1 - w) \\
# \mu_1, \mu_2 &\sim \text{Normal}(0, 1) \\
# \sigma_1, \sigma_2 &\sim \text{LogNormal}(\log 0.5, 0.5) \\
# w &\sim \text{Beta}(2, 2)
# \end{aligned}
# $$

# I standardize the waits, so $y_n$ has mean 0 and standard deviation 1 and the priors are easy to choose:

# * $\mu_k \sim \text{Normal}(0, 1)$ -- the two means have to be somewhere among the data, so one or two standard deviations away from 0 at most.
# * $\sigma_k \sim \text{LogNormal}(\log 0.5, 0.5)$ -- each hump is narrower than all the data together. The median is 0.5, and 95% of the probability is between 0.19 and 1.33. Why not the usual exponential? There is a trap there, and I will show it when we get to the results.
# * $w \sim \text{Beta}(2, 2)$ -- any proportion is possible, but I believe that both kinds exist, so 0 and 1 are not.

using Turing
using Statistics: mean, std, quantile
using Random: seed!
seed!(123)
setprogress!(false) # hide

y = (waiting .- mean(waiting)) ./ std(waiting)

short_or_long(p) = Distributions.Categorical([p, 1 - p]; check_args=false)

@model function mixture_z(y; μ_prior=filldist(Normal(0, 1), 2))
    #priors
    μ ~ μ_prior
    σ ~ filldist(LogNormal(log(0.5), 0.5), 2)
    w ~ Beta(2, 2)

    #latent variables
    z ~ filldist(short_or_long(w), length(y))

    #likelihood
    y ~ arraydist(Normal.(μ[z], σ[z]))
end;

# (The prior of `μ` is an argument because later I want to change it. And the `check_args=false` is the same trick as in [9. **Bayesian Regression with Count Data**](/pages/09_count_reg/): when NUTS tries an extreme value and
# the computer rounds a probability to exactly 1, the check can stop everything with an error. Without the check the value is just rejected.)

# It reads like the maths, it is a perfectly good model, and if you run `sample(mixture_z(y), NUTS(), 1_000)` this is what you get:

# ```plaintext
# Warning: Variable z is sampled from a discrete distribution (Product). Discrete distributions are
# not differentiable, and thus not compatible with approaches that require gradient information,
# e.g. HMC / NUTS or optimisation.
# ERROR: ArgumentError: The model mixture_z has one or more issues that may cause inference to fail.
# ```

# At least it is a clear message. We have three ways out:

# 1. **Marginalize**: remove the discrete variable from the model by summing over all its values. What is left only has continuous parameters, and NUTS is happy.
# 2. **Mix samplers**: sample $\mathbf{z}$ with an algorithm that doesn't need gradients, and everything else with NUTS.
# 3. **Change the model**: replace the discrete variable by a continuous one. This is what the horseshoe did to the spike-and-slab.

# The first one is usually the best and most of this tutorial is about it. We will try the second one at the end.

# ## Marginalization

# Think about a single wait of 60 minutes. How probable is it? If I knew that it is a short one, I would use the first normal. If I knew that it is a long one, I would use the second. I don't know, so I take both, each one with its
# probability:

# $$ P(y_n \mid \boldsymbol{\theta}) = w \cdot \text{Normal}(y_n \mid \mu_1, \sigma_1) + (1 - w) \cdot \text{Normal}(y_n \mid \mu_2, \sigma_2) $$

# And $z_n$ is gone. That is all there is to **marginalization**. It is the *sum rule* of probability: to get rid of a variable, sum over everything that it could have been. For a $z_n$ with $K$ possible values:

# $$ P(y_n \mid \boldsymbol{\theta}) = \sum_{k=1}^K P(y_n, z_n = k \mid \boldsymbol{\theta}) = \sum_{k=1}^K P(z_n = k \mid \boldsymbol{\theta}) P(y_n \mid z_n = k, \boldsymbol{\theta}) $$

# **Nothing is approximated here.** The posterior of $\boldsymbol{\theta}$ is exactly the same as in the model that has $\mathbf{z}$ in it. We are only doing with a sum what a sampler would do by jumping between the values of $\mathbf{z}$.

# ### From Many Combinations to Small Sums

# There is a step here that is easy to miss. We don't have one latent variable, we have one for each observation. Strictly speaking we should sum over every possible *combination* of the $z_n$s: the first wait is short and all the others are long, the first two are short, and so
# on. With $N$ observations there are $K^N$ combinations. For our $N = 272$ waits and $K = 2$ kinds this is $2^{272} \approx 7.6 \times 10^{81}$, which is more than the atoms in the observable universe (around $10^{80}$).

# We are saved by the *independence*. If we know the parameters, what happens in one wait says nothing about the others, and then the enormous sum of products becomes a product of small sums:

# $$ P(\mathbf{y} \mid \boldsymbol{\theta}) = \sum_{z_1} \dots \sum_{z_N} \prod_{n=1}^N P(z_n \mid \boldsymbol{\theta}) P(y_n \mid z_n, \boldsymbol{\theta}) = \prod_{n=1}^N \sum_{k=1}^K P(z_n = k \mid \boldsymbol{\theta}) P(y_n \mid z_n = k, \boldsymbol{\theta}) $$

# It looks like magic but it is the distributive law from school, $ac + ad + bc + bd = (a + b)(c + d)$. Read it with two waits: $a$ and $b$ are the two possibilities for the first one, $c$ and $d$ are those for the second. On the left we
# have the 4 combinations, on the right two small sums. With 272 waits, the right side has only $272 \cdot 2 = 544$ terms.

# ### On the Log Scale

# Turing works with logarithms of probabilities, since a product of many small numbers would soon be rounded to zero. So we need the logarithm of a sum, and here we have to be careful. Let's call $\text{lp}_k$ the logarithm of each term:

# $$ \text{lp}_k = \log P(z_n = k \mid \boldsymbol{\theta}) + \log P(y_n \mid z_n = k, \boldsymbol{\theta}) $$

# The obvious way is to undo the logarithms, sum, and take the logarithm again. It breaks when the numbers are very negative. So first we take out the largest one, $m = \max_k \text{lp}_k$, which is the **log-sum-exp** trick:

# $$ \log P(y_n \mid \boldsymbol{\theta}) = \log \sum_{k=1}^K e^{\text{lp}_k} = m + \log \sum_{k=1}^K e^{\text{lp}_k - m} $$

# Both sides are the same number, but not for the computer:

using StatsFuns: logaddexp, logsumexp, softmax

lp = [-800, -801]
(; obvious=log(sum(exp.(lp))), logsumexp=logsumexp(lp))

# $e^{-800}$ is so small that it is rounded to zero, and the logarithm of zero is $-\infty$. The `logsumexp()` from `StatsFuns.jl` doesn't have this problem. For only two terms there is also `logaddexp(a, b)`. (If you come from Stan: it is the same as `log_sum_exp`.)

# If `logaddexp` sounds familiar, it is because you have **already marginalized** a latent variable. Remember the zero-inflated models of [11. **Model Comparison**](/pages/11_model_comparison/)? An apartment without roaches was either a structural zero, with probability $\gamma$, or an
# ordinary zero from the count distribution. We didn't know which one, so we summed both: `logaddexp(log(γ), log1p(-γ) + logpdf(count, 0))`. I just didn't tell you its name.

# ### Getting the Latent Variable Back

# But what if $z_n$ is what I want to know? Summing it out does not lose it. Given the parameters, Bayes' rule tells us the probability of each value, and it uses the same terms that we already have:

# $$ P(z_n = k \mid y_n, \boldsymbol{\theta}) = \frac{e^{\text{lp}_k}}{\sum_{j=1}^K e^{\text{lp}_j}} $$

# Each term divided by the sum of all of them. This is the function `softmax()`. We don't have *the* parameters, we have $S$ draws $\boldsymbol{\theta}^s$ from their posterior, so we calculate this in each draw and take the average:

# $$ P(z_n = k \mid \mathbf{y}) \approx \frac{1}{S} \sum_{s=1}^S \frac{e^{\text{lp}_k^s}}{\sum_{j=1}^K e^{\text{lp}_j^s}} $$

# \warn{
# The order matters: **first divide in each draw, then average**. If you average the $e^{\text{lp}_k^s}$ over the draws and only then divide, each draw gets a weight of $\sum_j e^{\text{lp}_j^s} = P(y_n \mid \boldsymbol{\theta}^s)$. That is
# the likelihood of $y_n$, and the draws come from a posterior that already has it. You would be counting the same data twice. In easy problems the two results can be close, which only makes the mistake harder to notice.
# }

# ## Example 1 - Old Faithful

# Back to the geyser. A model in which every observation comes from one of a few distributions, and we don't know which, is a **finite mixture** (Gelman et al., 2013, chapter 22). First, the two terms of the sum for each wait:

function log_terms(y, μ, σ, w)
    lp_short = log(w) .+ logpdf.(Normal(μ[1], σ[1]), y)
    lp_long = log1p(-w) .+ logpdf.(Normal(μ[2], σ[2]), y)
    return lp_short, lp_long
end;

# And now the model. The priors are the same as before, but there is no `z`. Since our likelihood is a number that we calculate ourselves, we give it to Turing with `@addlogprob!`, which adds anything that you want to the log probability of the model:

@model function mixture(y; μ_prior=filldist(Normal(0, 1), 2))
    #priors
    μ ~ μ_prior
    σ ~ filldist(LogNormal(log(0.5), 0.5), 2)
    w ~ Beta(2, 2)

    #likelihood, with z summed out
    lp_short, lp_long = log_terms(y, μ, σ, w)
    lp_wait = logaddexp.(lp_short, lp_long)
    @addlogprob! sum(lp_wait)

    #the latent variable: P(short) for each wait
    return exp.(lp_short .- lp_wait)
end;

# The last line is Bayes' rule, in logarithms. Turing doesn't use the `return` of a model for sampling, but it is a good place to leave quantities that we want to calculate later. Let's sample. As in the model comparison tutorial I use `NUTS(0.9)`, since with the default I sometimes got a stray divergent transition:

using FlexiChains

chain_unordered = sample(mixture(y), NUTS(0.9), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain_unordered))

# NUTS doesn't complain about the model anymore. But look at the `rhat`! It is far from 1, and `μ` and `w` have a ridiculous effective sample size.

# ### Label Switching

# Here is what happened. The model has a component number 1 and a component number 2, and I said that number 1 is the short waits. But I only said it to you, not to the model. Exchange $(w, \mu_1, \sigma_1)$ with $(1 - w, \mu_2, \sigma_2)$ and the likelihood is
# exactly the same. So the posterior has two identical peaks, one the mirror image of the other (with $K$ components each peak has $K!$ copies), and each chain goes to one of them by chance. This is called **label switching** (Stan Development Team, 2026).

# The solution is to tell the model too: number 1 is the one with the *smaller mean*. The function `ordered()` from `Bijectors.jl` takes the prior of a vector and only allows its values in increasing order:

using Bijectors: ordered

ordered_means = ordered(filldist(Normal(0, 1), 2))
chain_mixture = sample(
    mixture(y; μ_prior=ordered_means), NUTS(0.9), MCMCThreads(), 1_000, 4
)
DataFrame(summarystats(chain_mixture))

#-

f = Figure(; size=(900, 350))
titled_chains = ["without order" => chain_unordered, "μ₁ < μ₂" => chain_mixture]
for (i, (title, chain)) in enumerate(titled_chains)
    panel = Axis(f[1, i]; title, xlabel="iteration", ylabel="μ₁")
    ylims!(panel, -1.6, 1.1)
    for c in 1:4
        lines!(panel, vec(chain[@varname(μ[1])][:, c]); linewidth=1, label="$c")
    end
    i == 2 && Legend(f[1, 3], panel, "chain")
end
save(joinpath(@OUTPUT, "label_switching.png"), f; px_per_unit=2); # hide

# \figalt{Two trace plots of the first mean. On the left, without order, some of the chains stay around -1.2 and the others around 0.7, and none of them moves from one value to the other. On the right, with order, the four chains overlap around -1.2}{label_switching}
# \center{*Trace plots of $\mu_1$ (standardized waiting time)*} \\

# On the left, each chain is fine on its own, but they don't agree on who is number 1, and the posterior mean in the first table is a number between the two humps that describes neither of them. On the right the problem is gone: all the `rhat` are below `1.01` and the effective sample sizes are in the
# thousands. With another seed all the chains can land on the same peak by luck, and then you would see no warning at all. So don't wait for the warning, break the symmetry yourself.

# An order works well when the components are far apart in the parameter that you order, as here. And if you only want predictions you don't even need it, since the labels don't change the density of the data.

# ### What Do We Learn?

# First, the parameters in minutes. We undo the standardization in each draw:

means = [mean(waiting) .+ std(waiting) .* chain_mixture[@varname(μ[k])] for k in 1:2]
sds = [std(waiting) .* chain_mixture[@varname(σ[k])] for k in 1:2]
w = chain_mixture[@varname(w)]

DataFrame(;
    kind=["short", "long"],
    mean=mean.(means),
    lower=[quantile(vec(m), 0.025) for m in means],
    upper=[quantile(vec(m), 0.975) for m in means],
    standard_deviation=mean.(sds),
)

# The short waits take around 55 minutes and the long ones around 80, and both kinds have a standard deviation of about 6 minutes. From the `w` in the table above, a bit more than a third of the waits are short.

# Now the latent variable. The function `returned()` runs the model again for each draw and collects what it returns. For us this is a matrix, iterations × chains, in which each element is a vector with 272 probabilities. Its mean is the average over
# the draws, exactly as in the formula:

p_short = mean(returned(mixture(y; μ_prior=ordered_means), chain_mixture))

minutes = 40:0.25:100
component_density(weight, μ, σ) = [mean(weight .* pdf.(Normal.(μ, σ), m)) for m in minutes]

f = Figure(; size=(700, 600))
ax1 = Axis(f[1, 1]; ylabel="density")
hist!(ax1, waiting; bins=42:3:99, normalization=:pdf, color=(:gray, 0.4))
lines!(ax1, minutes, component_density(w, means[1], sds[1]); label="short")
lines!(ax1, minutes, component_density(1 .- w, means[2], sds[2]); label="long")
axislegend(ax1; position=:lt)
ax2 = Axis(f[2, 1]; xlabel="waiting time (minutes)", ylabel="P(short)")
scatter!(ax2, waiting, p_short; color=:black)
linkxaxes!(ax1, ax2)
hidexdecorations!(ax1; grid=false)
rowsize!(f.layout, 2, Relative(0.35))
save(joinpath(@OUTPUT, "mixture.svg"), f); # hide

# \figalt{Two panels. On top, the histogram of the waits with the two fitted normal curves, a small one around 55 minutes and a large one around 80 minutes. At the bottom, the probability that each wait is a short one: it is close to 1 until around 60 minutes, falls quickly and is close to 0 after around 75 minutes}{mixture}
# \center{*Top: the waits and the two components, each with its proportion. Bottom: probability that each wait is a short one*} \\

# The column that nobody wrote down is there at the bottom. For most of the waits the model has no doubts. Only a few of them, in the valley between the two humps, could be of either kind:

count(p -> 0.1 < p < 0.9, p_short)

# And is it right? We don't have the true kinds, but the data have another variable, which the model has not seen: the duration of the eruption *before* each wait. Let's cross it with our probabilities:

check = DataFrame(; eruption_under_3min=faithful.eruptions .< 3, short_wait=p_short .> 0.5)
sort(combine(groupby(check, [:eruption_under_3min, :short_wait]), nrow => :waits))

# Almost perfect. After a short eruption comes a short wait, after a long eruption comes a long wait, and only 6 of the 272 waits don't follow the rule. Without any help, the model found two kinds that agree with something that it has never seen.

# \warn{
# Now the trap that I promised, the prior of $\sigma$. Our waits are whole minutes, and 15 of them are exactly 78. Put the mean of one component on that value, let its $\sigma$ shrink to zero, and the density of these 15 waits grows without limit, while the other component takes care of all the rest.
# With a prior like $\text{Exponential}(1)$, which has nothing against a $\sigma$ of almost zero, it grows so fast that the area under the posterior is infinite: it is not even a proper distribution. You may never notice, since NUTS hardly finds such a narrow hole. But I also tried that prior with a Gibbs sampler like the one that we will see at the end, with the default `NUTS()` inside, and in one of eight runs a chain fell into it and stayed there, with
# a $\sigma$ of around 0.000004. (With `NUTS(0.9)` it didn't happen in 20 runs, but the hole is still there.) The density of the $\text{LogNormal}$ goes to zero so quickly near zero that the hole is closed. A prior that merely prefers a larger $\sigma$ is not enough, so in a mixture give $\sigma$ a prior like this one, or an $\text{InverseGamma}$.
# }

# ### The Same Model with a Distribution

# In the [tutorial on model comparison](/pages/11_model_comparison/) I said that `@addlogprob!` is fine for sampling but leaves `loo()` with nothing to work with. The same goes for `predict()`: a number that we add by hand doesn't tell Turing how to simulate new data. For mixtures we don't
# even need to write our own distribution, since `Distributions.jl` has a `MixtureModel`. It takes the components and their probabilities, and sums exactly as we did:

@model function mixture_dist(y; μ_prior=filldist(Normal(0, 1), 2))
    #priors
    μ ~ μ_prior
    σ ~ filldist(LogNormal(log(0.5), 0.5), 2)
    w ~ Beta(2, 2)

    #likelihood
    for n in eachindex(y)
        y[n] ~ MixtureModel(Normal.(μ, σ), short_or_long(w))
    end
end;

# The parameters and the posterior are the same, so I don't have to sample again. I can give the chain that we already have to this model:

using PosteriorStats

loo(mixture_dist(y; μ_prior=ordered_means), chain_mixture).loo

# And our usual posterior predictive check:

import FlexiChains.Makie as FM

y_missing = fill(missing, length(y))
y_rep = predict(mixture_dist(y_missing; μ_prior=ordered_means), chain_mixture)

f = FM.pushforward_hist(
    y_rep, @varname(y); observed=y, axis=(; xlabel="waiting time (standardized)")
)
save(joinpath(@OUTPUT, "ppc.svg"), f); # hide

# \figalt{Histogram of the replicated waiting times with uncertainty bands and the observed waiting times on top. Both have the same two humps}{ppc}
# \center{*Posterior predictive check: the waits that the model simulates have the same two humps*} \\

# So when should you use each one? If the latent variable belongs to a single observation and there is a distribution for the sum, use the distribution: the code is shorter, and you get `loo()` and `predict()` for free. Write the sum by hand when
# there is no such distribution, or when you want the terms themselves, as we did to get $P(z_n \mid \mathbf{y})$.

# ## Example 2 - The Missing Oxen

# The second example is a story by McElreath (2018). In a village, children are not allowed to drink tea in the evening before they have put the family ox in the stable. You are the inspector. In some houses you can see the stable. In others you can't, and knocking on
# the door to check on a child who did everything right would be embarrassing for everybody. But you can see who is drinking tea. Is there a door that is worth knocking on?

url = "https://raw.githubusercontent.com/storopoli/Bayesian-Julia/master/datasets/oxen.csv"
oxen = CSV.read(download(url), DataFrame)
sort(combine(groupby(oxen, [:s_obs, :tea]), nrow => :children), [:s_obs, :tea])

# Here `s_obs` is 1 if the ox is in the stable, 0 if it isn't, and `missing` if we could not see it. These are 51 *simulated* children, made with the recipe of the original post: each child stables the ox with probability 0.75, and then drinks tea for sure if the ox is in the stable, and with
# probability 0.5 if it isn't. The truth about the 21 hidden stables is in another column, `s`, which I will only use to check our answer.

# A missing value is a latent variable like any other. If the income of somebody is missing, we have a continuous one, and NUTS can deal with it. Here it is discrete, so we sum it out. The model:

# $$
# \begin{aligned}
# \text{tea}_n \mid s_n &\sim
# \begin{cases}
# \text{Bernoulli}(p_\text{drink}) & \text{if } s_n = 1 \\
# \text{Bernoulli}(p_\text{cheat}) & \text{if } s_n = 0
# \end{cases} \\
# s_n &\sim \text{Bernoulli}(\sigma) \\
# p_\text{drink}, p_\text{cheat}, \sigma &\sim \text{Beta}(2, 2)
# \end{aligned}
# $$

# Beware: $\sigma$ is the name in the original post, and here it is the *probability* that a child has stabled the ox, not a standard deviation. The $\text{Beta}(2, 2)$ is a mild prior: it prefers the middle a bit, and finds probabilities very close to 0 or 1 less plausible. And now there are two kinds of children:

# * **We see the stable.** Both $s_n$ and $\text{tea}_n$ are data, and we use the model as it is written.
# * **We don't see the stable.** We only have the tea, and we sum over the two possibilities:

# $$ P(\text{tea}_n = 1) = \sigma \cdot p_\text{drink} + (1 - \sigma) \cdot p_\text{cheat} $$

# This is a single probability for something that happens or not, so it is a Bernoulli again, and we can write it with a `~`. No logarithms this time. And Bayes' rule gives us what the inspector wants, with the same terms:

# $$
# \begin{aligned}
# P(\text{ox} \mid \text{tea}) &= \frac{\sigma \cdot p_\text{drink}}{\sigma \cdot p_\text{drink} + (1 - \sigma) \cdot p_\text{cheat}} \\
# P(\text{ox} \mid \text{no tea}) &= \frac{\sigma \cdot (1 - p_\text{drink})}{\sigma \cdot (1 - p_\text{drink}) + (1 - \sigma) \cdot (1 - p_\text{cheat})}
# \end{aligned}
# $$

# In the code, the `if` asks first whether the stable is hidden. When a `missing` value gets to the left side of a `~`, Turing turns it into a parameter, which is nice for continuous variables, but here NUTS would refuse the model again. So the hidden stables never get to `s[n] ~ ...`:

tea = oxen.tea
s = oxen.s_obs

yes_or_no(p) = Bernoulli(p; check_args=false)

@model function missing_oxen(tea, s)
    #priors
    p_drink ~ Beta(2, 2)   # P(tea | ox)
    p_cheat ~ Beta(2, 2)   # P(tea | no ox)
    σ ~ Beta(2, 2)         # P(ox)

    #likelihood
    p_tea = σ * p_drink + (1 - σ) * p_cheat
    for n in eachindex(tea)
        if ismissing(s[n])
            tea[n] ~ yes_or_no(p_tea)      # s[n] summed out
        else
            s[n] ~ yes_or_no(σ)
            tea[n] ~ yes_or_no(s[n] == 1 ? p_drink : p_cheat)
        end
    end

    #the latent variable
    p_ox_tea := σ * p_drink / p_tea
    p_ox_no_tea := σ * (1 - p_drink) / (1 - p_tea)
end

chain_oxen = sample(missing_oxen(tea, s), NUTS(0.9), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain_oxen))

# The sampling went well. The true values of `p_cheat` (0.5) and `σ` (0.75) are well inside of their intervals. For `p_drink` the truth is 1. We only saw 23 stabled oxen, all of them with tea, and the prior pulls a bit to the middle, so the posterior stays a little below. And since there are only two possible answers, I used the `:=` to keep them in the chain, instead of a `return`. Let's look at them:

f = Figure()
ax = Axis(f[1, 1]; xlabel="P(ox in the stable)", ylabel="posterior density")
blue, orange = Makie.wong_colors()[1:2]
for (name, color, label) in [(:p_ox_no_tea, blue, "no tea"), (:p_ox_tea, orange, "tea")]
    draws = vec(chain_oxen[name])
    hist!(ax, draws; bins=0:0.025:1, normalization=:pdf, color=(color, 0.5), label)
end
axislegend(ax; position=:lt)
save(joinpath(@OUTPUT, "oxen.svg"), f); # hide

# \figalt{Two histograms of the posterior of the probability that the ox is in the stable. For children who drink tea it is concentrated between 0.7 and 1. For children who don't it is wide, from 0 to around 0.6, with its peak around 0.2}{oxen}
# \center{*Posterior of the probability that the ox is in a stable that we can't see*} \\

# And this is the report for the inspector, with the truth in the last column:

hidden = oxen[ismissing.(s), :]
p_ox = [mean(chain_oxen[@varname(p_ox_no_tea)]), mean(chain_oxen[@varname(p_ox_tea)])]
children = [count(==(t), hidden.tea) for t in 0:1]
DataFrame(;
    tea=["no", "yes"],
    children,
    p_ox,
    expected_empty=children .* (1 .- p_ox),
    really_empty=[count(hidden.s[hidden.tea .== t] .== 0) for t in 0:1],
)

# A child who drinks tea has most probably stabled the ox, so leave those 17 alone. If a child is *not* drinking tea, the ox is probably still outside. Those 4 doors are the ones worth knocking on: we expect an empty stable behind about 3 of them, and behind only about 2 of the other 17. With so few children
# we are not very sure about the probability without tea, as the wide histogram shows (its `q95` in the table is around 0.5). But it stays well below the one with tea, so the advice doesn't change.

# There is an assumption that I have not mentioned yet. We treated the hidden stables as if being hidden told us nothing about the ox or the tea. This is called **missing completely at random**, and it is true here because I know how the data were simulated. (What we really
# need is a bit less, **missing at random**: being hidden may depend on the tea, which we see, as long as it says nothing more about the ox once we know the tea.) If the lazy children were the ones who hide their stables, the model would need another part, for what makes a value go missing.

# ## Example 3 - Coal-Mining Disasters

# Our third latent variable is different. It is a single one, shared by all the observations. These are the coal-mining disasters in the United Kingdom, explosions with 10 or more deaths, in each year from 1851 to 1962 (Jarrett, 1979). The record ends in March 1962, so the last year is not a complete one, which hardly changes anything here:

url = "https://raw.githubusercontent.com/storopoli/Bayesian-Julia/master/datasets/coal.csv"
coal = CSV.read(download(url), DataFrame)

f = Figure(; size=(800, 350))
ax = Axis(f[1, 1]; xlabel="year", ylabel="disasters", xticks=1850:20:1960)
barplot!(ax, coal.year, coal.disasters)
save(joinpath(@OUTPUT, "coal.svg"), f); # hide

# \figalt{Bar plot of the number of disasters in each year. Until around 1890 most years have between 2 and 6 disasters, afterwards most years have 0 or 1}{coal}
# \center{*Coal-mining disasters in the United Kingdom, by year*} \\

# At some point the disasters became rarer. *When?* In a **change-point model** they happen at an early rate until some year, and at a late rate from the year number $s$ on. This is the version of the Stan User's Guide (Stan Development Team, 2026):

# $$
# \begin{aligned}
# \text{disasters}_t \mid s &\sim
# \begin{cases}
# \text{Poisson}(\text{early}) & \text{if } t < s \\
# \text{Poisson}(\text{late}) & \text{if } t \geq s
# \end{cases} \\
# s &\sim \text{Uniform}\{1, \dots, T\} \\
# \text{early}, \text{late} &\sim \text{Exponential}(1)
# \end{aligned}
# $$

# with $T = 112$ years. The exponential has a mean of 1 disaster per year, and leaves room for several. Since all the years share the same $s$, we can't split the sum year by year. But we don't need to: there are only 112 possible values. The likelihood is one sum of $T$ terms, each with all the years inside:

# $$ P(\textbf{disasters} \mid \text{early}, \text{late}) = \sum_{s=1}^T \frac{1}{T} \prod_{t=1}^{s-1} \text{Poisson}(\text{disasters}_t \mid \text{early}) \prod_{t=s}^{T} \text{Poisson}(\text{disasters}_t \mid \text{late}) $$

# `MixtureModel` does not help us now, so we go back to `logsumexp()`, `@addlogprob!`, and the `softmax()` in the `return`:

@model function change_point(disasters)
    T = length(disasters)

    #priors
    early ~ Exponential(1)
    late ~ Exponential(1)

    #likelihood, with s summed out
    lp_early = logpdf.(Poisson(early), disasters)
    lp_late = logpdf.(Poisson(late), disasters)
    lp = [-log(T) + sum(lp_early[1:(s - 1)]) + sum(lp_late[s:T]) for s in 1:T]
    @addlogprob! logsumexp(lp)

    #the latent variable: P(s) for each year
    return softmax(lp)
end

chain_coal = sample(change_point(coal.disasters), NUTS(0.9), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain_coal))

# Note that I calculate the log probability of each year only twice, once for each rate, and then only sum. I also tried it with the `logpdf` inside of the sum, for all the $112^2$ pairs of $s$ and $t$, and it took more than 20 times longer. (For a much longer series, `cumsum()` would also avoid repeating the sums.)

# From about 3 disasters per year to less than 1. And the year of the change:

p_change = mean(returned(change_point(coal.disasters), chain_coal))

f = Figure()
ax = Axis(
    f[1, 1]; xlabel="first year at the late rate", ylabel="probability", xticks=1880:4:1900
)
barplot!(ax, coal.year, p_change)
xlims!(ax, 1879, 1901)
save(joinpath(@OUTPUT, "change_point.svg"), f); # hide

# \figalt{Bar plot of the posterior probability of each year being the first one at the late rate. Nearly everything is between 1886 and 1897, with the highest bar at 1892}{change_point}
# \center{*Posterior probability of the year of the change*} \\

change = DataFrame(; year=coal.year, probability=p_change)
first(sort(change, :probability; rev=true), 3)

#-

sum(change.probability[1886 .<= change.year .<= 1897])

# The most probable first year at the late rate is 1892, with a probability of around 1 in 4, followed by the two years before it. All the years from 1886 to 1897 together have about 99%. This is a much better answer than a single year.

# In this model we can even check the answer. With exponential priors the two rates can be integrated out with pen and paper, and that gives the exact posterior of $s$. I compared it with five runs of our model, and no year was off by more than 0.002.

# (Careful with the Stan User's Guide here: the formula in the text of version 2.40 averages first and divides later, the wrong order of the warning above, although its advice to use `softmax(lp)` is right. In this example the mistake is small: 0.249 for 1892, and the exact value is 0.245.)

# ## Sampling the Discrete Variable Anyway

# The model with $\mathbf{z}$ in it is a perfectly good model, so why not use a sampler that can deal with it? In a **Gibbs** sampler we update one block of variables at a time, while the others stay fixed. And each block can have its own sampler: NUTS for the
# continuous parameters, and something without gradients for $\mathbf{z}$.

# For `mixture_z` that something can be very simple. If the parameters are fixed, we know exactly how to draw $z_n$: it is Bayes' rule, again with the same two terms. We give this distribution to `GibbsConditional()`, which draws from it. Our function receives the current values of everything else in the model, the data included:

function conditional_z(values)
    μ, σ, w = values[@varname(μ)], values[@varname(σ)], values[@varname(w)]
    lp_short, lp_long = log_terms(values[@varname(y)], μ, σ, w)
    p = exp.(lp_short .- logaddexp.(lp_short, lp_long))
    return arraydist(short_or_long.(p))
end

gibbs = Gibbs(:z => GibbsConditional(conditional_z), (:μ, :σ, :w) => NUTS(0.9));

# I sample each model twice, first with only a few draws, so that the compilation doesn't count for the time:

function timed_sample(model, sampler; kwargs...)
    sample(model, sampler, MCMCThreads(), 10, 4; kwargs...)
    seconds = @elapsed chain = sample(model, sampler, MCMCThreads(), 1_000, 4; kwargs...)
    return chain, seconds
end

chain_z, seconds_z = timed_sample(
    mixture_z(y; μ_prior=ordered_means), gibbs; nadapts=500, discard_initial=500
)
chain_sum, seconds_sum = timed_sample(mixture(y; μ_prior=ordered_means), NUTS(0.9));

# \warn{
# Don't forget `nadapts` and `discard_initial`. When NUTS works alone, Turing takes care of its warmup. Inside a `Gibbs()` it doesn't: without these two arguments NUTS keeps the first step size that it guessed, and the first draws are not thrown away.
# }

parameters = [@varname(μ), @varname(σ), @varname(w)]

function efficiency(chain, seconds)
    summary = DataFrame(summarystats(chain[parameters]))
    min_ess_bulk = minimum(summary.ess_bulk)
    return (;
        μ₁=summary.mean[1],
        μ₂=summary.mean[2],
        w=summary.mean[5],
        max_rhat=maximum(summary.rhat),
        min_ess_bulk,
        seconds,
        ess_per_second=min_ess_bulk / seconds,
    )
end

comparison = DataFrame([efficiency(chain_sum, seconds_sum), efficiency(chain_z, seconds_z)])
insertcols!(comparison, 1, :sampler => ["z summed out, NUTS", "z sampled, Gibbs"])

# Both get the same posterior. But the sum is faster *and* each of its draws is worth more, so in the end it gives several times more effective samples per second (roughly 6 to 9 times more in ten other runs). And this is the good case for the Gibbs sampler, in
# which we knew the exact distribution of $z_n$. Notice what we needed for that: the same two terms of the sum. If you can write `conditional_z`, you can also sum $\mathbf{z}$ out.

# What if you can't write it? Turing has a general sampler for discrete variables, the **particle Gibbs**, `PG()`. I tried it on this mixture, with the `z[n] ~ ...` inside of a `for` loop, `PG(20)` for $\mathbf{z}$ and the default `NUTS()` for the rest. In two runs of the same size as ours it took more than a quarter of an hour, and the result was
# wrong: the largest `rhat` were 2.8 and 1.7, and the proportion of short waits came out as 0.58 and 0.75 instead of 0.36. This is what I think happened. The 20 particles go through the waits from the first to the last, the bad ones are replaced by copies of the good ones, and one of them always repeats the previous draw. After 272 waits nearly all of them share the same beginning, the one of the previous draw, so the first $z_n$s
# hardly ever change. It fits what I saw: of the $z_n$s that kept a single value in all the 1,000 draws of a chain, around 70% were in the first half of the data. To be fair, particle Gibbs was made for models in which each state depends on the previous one, and 20 particles are few for 272 waits. More particles would help, and would take even longer.

# There is one more reason to prefer the sum. The first wait in the data took 79 minutes, so it is very unlikely to be a short one. How unlikely?

times_drawn_as_short = count(==(1), chain_z[@varname(z[1])])
(; minutes=waiting[1], summed_out=p_short[1], times_drawn_as_short)

# When we sum, every draw uses *both* values of $z_1$, each one with its probability. When we sample, every draw is a single value, a 1 or a 2, and we have to count. With 4,000 draws, something that happens 4 times in 10,000 shows up only once or twice. In ten
# other runs I got between 0 and 4. Averaging probabilities is less noisy than averaging the coin flips that come from them, which is the idea behind the Rao-Blackwell theorem, and it is for the rare values that the difference matters the most.

# ## When the Sum Doesn't Split

# The small sums came from the independence of the $z_n$s. Sometimes they depend on each other. In a **hidden Markov model** the latent state $z_t$ depends on the previous one, $z_{t-1}$: the mood of the economy this month depends on its mood last month. The sum over the $K^T$ possible paths doesn't split
# into small sums anymore, but it doesn't have to be calculated path by path either. The **forward algorithm** goes through the series once, and for each state $k$ it only keeps the joint probability of the data so far and of being in that state now:

# $$
# \begin{aligned}
# \alpha_1(k) &= P(z_1 = k \mid \boldsymbol{\theta}) P(y_1 \mid z_1 = k, \boldsymbol{\theta}) \\
# \alpha_t(k) &= P(y_t \mid z_t = k, \boldsymbol{\theta}) \sum_{j=1}^K \alpha_{t-1}(j) P(z_t = k \mid z_{t-1} = j, \boldsymbol{\theta}) \\
# P(\mathbf{y} \mid \boldsymbol{\theta}) &= \sum_{k=1}^K \alpha_T(k)
# \end{aligned}
# $$

# That is around $T K^2$ operations instead of $K^T$ paths. In Julia, [`HiddenMarkovModels.jl`](https://github.com/JuliaStats/HiddenMarkovModels.jl) implements it.

# And sometimes there is no way around it:

# * **Too many combinations that don't split.** The spike-and-slab of [14. **Sparse Regression**](/pages/14_sparse_regression/) has $2^K$ of them for $K$ coefficients, and all the coefficients are in the same likelihood. There we changed the model.
# * **No upper limit.** If the latent variable is a count, such as the size of a population, the sum has infinitely many terms. You can stop at a number beyond which the terms are negligible. Then raise that number, and check that the results don't change.

# ## A Recipe

# 1. Write the model **with** the latent variable, as the story of how the data came to be.
# 2. Find what is independent given the parameters, so that the big sum splits into small ones.
# 3. For each possible value $k$ of the latent variable calculate $\text{lp}_k = \log P(z = k \mid \boldsymbol{\theta}) + \log P(y \mid z = k, \boldsymbol{\theta})$.
# 4. Sum the probabilities over $k$. On the log scale this is `logsumexp(lp)`, not `sum(lp)`. If there is a distribution that already does it, such as `MixtureModel`, or if the sum is again a distribution that you know, as in the oxen, use it with a `~`. Otherwise use `@addlogprob!`, with one `logsumexp(lp)` for each independent piece: each wait of the geyser, but the whole series of the coal mines.
# 5. Get the latent variable back with `softmax(lp)` **in each draw**, and only then average.
# 6. Check the chains as always. If it is a mixture, put the components in order, and give their standard deviations a prior that closes the hole at zero.

# One last thing. Ecologists have a classic example, which Joseph (2020) explains step by step. You visit each of many places $J$ times, and count in how many visits $y_i$ you saw a certain animal. If you never saw it, either it doesn't live there or you were unlucky $J$ times. With a probability
# $\psi$ that it lives there, and $p$ of seeing it in one visit if it does, summing out what you don't know gives:

# $$
# P(y_i \mid \psi, p) =
# \begin{cases}
# \psi \cdot \text{Binomial}(y_i \mid J, p) & \text{if } y_i > 0 \\
# \psi (1 - p)^J + (1 - \psi) & \text{if } y_i = 0
# \end{cases}
# $$

# Does it ring a bell? It is our zero-inflated model, with a binomial instead of a Poisson. Two kinds of zeros, or two kinds of waits, or two kinds of stables: once you see the latent variable, it is always the same sum. And when each observation has its own latent variable, the $\log P(y_n \mid \boldsymbol{\theta})$
# that comes out of it is the log-likelihood of one observation, which is all that `loo()` asks for in [11. **Model Comparison**](/pages/11_model_comparison/). (Not in the coal mines, where one sum has all the years inside.)

# ## References

# Azzalini, A., & Bowman, A. W. (1990). A Look at Some Data on the Old Faithful Geyser. Journal of the Royal Statistical Society: Series C (Applied Statistics), 39(3), 357–365. https://doi.org/10.2307/2347385
#
# Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013). *Bayesian Data Analysis*. Chapman and Hall/CRC.
#
# Härdle, W. (1991). *Smoothing Techniques: With Implementation in S*. Springer.
#
# Jarrett, R. G. (1979). A note on the intervals between coal-mining disasters. Biometrika, 66(1), 191–193. https://doi.org/10.1093/biomet/66.1.191
#
# Joseph, M. B. (2020, April 28). A step-by-step guide to marginalizing over discrete parameters for ecologists using Stan. https://mbjoseph.github.io/posts/2020-04-28-a-step-by-step-guide-to-marginalizing-over-discrete-parameters-for-ecologists-using-stan/
#
# McElreath, R. (2018, January 29). Algebra and the Missing Oxen. https://elevanth.org/blog/2018/01/29/algebra-and-missingness/
#
# Stan Development Team. (2026). Stan User's Guide, Version 2.40. Chapters "Finite Mixtures" and "Latent Discrete Parameters". https://mc-stan.org/docs/2_40/stan-users-guide/
