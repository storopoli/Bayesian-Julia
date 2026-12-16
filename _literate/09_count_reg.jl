# # Bayesian Regression with Count Data

# Leaving the universe of linear models, we start to venture into generalized linear models (GLM). The third of these is
# **regression with count data** (also called Poisson regression).

# A regression with count data behaves exactly like a linear model: it makes a prediction simply by computing a weighted
# sum of the independent variables $\mathbf{X}$ by the estimated coefficients $\boldsymbol{\beta}$, plus an intercept
# $\alpha$. However, instead of returning the expected value of $y$, such as linear regression, it returns the **natural
# log** of the expected value of $y$.

# We use regression with count data when our dependent variable is restricted to non-negative integers,
# *i.e.* $y \in \{0, 1, 2, \dots\}$. Zero is a perfectly valid count, and as we will see it can be a very common one.
# See the figure below for a graphical intuition of the exponential function:

using CairoMakie
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))

f, ax, l = lines(-6 .. 6, exp; axis=(; xlabel=L"x", ylabel=L"e^x"))
save(joinpath(@OUTPUT, "exponential.svg"), f); # hide

# \figalt{The exponential curve: close to zero for negative x, 1 at zero, and growing very fast for positive x}{exponential}
# \center{*Exponential Function*} \\

# As we can see, the exponential function is basically a mapping of any real number to a
# positive real number in the range between 0 and $+\infty$ (non-inclusive):

# $$ \exp : \mathbb{R} \to (0, +\infty) $$

# That is, the exponential function is the ideal candidate for when we need to convert something continuous without restrictions
# to something continuous restricted to taking positive values only. And that is what we need here: the counts can be zero,
# but their *average* has to be positive.

# ## Comparison with Linear Regression

# Linear regression follows the following mathematical formulation:

# $$ \text{Linear} = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \ldots + \theta_n x_n $$

# * $\theta$ - model parameters
#   * $\theta_0$ - intercept
#   * $\theta_1, \theta_2, \dots$ - independent variables $x_1, x_2, \dots$ coefficients
# * $n$ - total number of independent variables

# Regression with count data uses the linear term as the logarithm of the expected count, which we call $\lambda$:

# $$ \log(\lambda) = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \ldots + \theta_n x_n $$

# which is the same as:

# $$ \lambda = e^{(\theta_0 + \theta_1 x_1 + \theta_2 x_2 + \ldots + \theta_n x_n)} = e^{\theta_0} \cdot e^{\theta_1 x_1} \cdot e^{\theta_2 x_2} \cdot \ldots \cdot e^{\theta_n x_n} $$

# So what is a sum on the log scale is a product on the scale of the counts. This is why we interpret the coefficients as
# *multipliers*: increasing $x_1$ by one unit multiplies the expected count by $e^{\theta_1}$. We call $e^{\theta_1}$ a
# **rate ratio**. A rate ratio of 1 means no association, 2 means twice the count and 0.5 means half the count.

# ## Bayesian Regression with Count Data

# We can model regression with count data in two ways. The first option with a **Poisson likelihood** function
# and the second option with a **negative binomial likelihood** function.

# With the **Poisson likelihood** we model a count $y$ by assuming that events occur independently
# at a constant average rate. It has a single parameter, the expected count $\lambda$, and it makes a strong assumption:
# the variance of the counts is **equal to** their mean.

# Real counts are often more variable than that, a phenomenon called *overdispersion* (variance larger than the mean).
# The **negative binomial likelihood** has a second parameter that lets the variance be larger than the mean, which makes it a
# **robust option to replace a Poisson likelihood**. When that extra variance vanishes we recover the Poisson.

# ### Using Poisson Likelihood

# $$
# \begin{aligned}
# \mathbf{y} &\sim \text{Poisson}\left( e^{(\alpha + \mathbf{X} \cdot \boldsymbol{\beta})} \right) \\
# \alpha &\sim \text{Normal}(\mu_\alpha, \sigma_\alpha) \\
# \boldsymbol{\beta} &\sim \text{Student-}t(\nu_{\boldsymbol{\beta}}, \mu_{\boldsymbol{\beta}}, \sigma_{\boldsymbol{\beta}})
# \end{aligned}
# $$

# where:

# * $\mathbf{y}$ -- dependent variable, a vector of counts.
# * $e$ -- Euler's number, the base of the natural logarithm.
# * $\alpha$ -- intercept.
# * $\boldsymbol{\beta}$ -- coefficient vector.
# * $\mathbf{X}$ -- data matrix.

# As we can see, the linear predictor $\alpha + \mathbf{X} \cdot \boldsymbol{\beta}$ is the logarithm of the expected value of
# $y$. So we need to apply the exponential function to the values of the linear predictor:

# $$
# \begin{aligned}
# \log(\boldsymbol{\lambda}) &= \alpha + \mathbf{X} \cdot \boldsymbol{\beta} \\
# \boldsymbol{\lambda} &= e^{\alpha + \mathbf{X} \cdot \boldsymbol{\beta}} \\
# \boldsymbol{\lambda} &= e^{\alpha} \cdot e^{\left( \mathbf{X} \cdot \boldsymbol{\beta} \right) }
# \end{aligned}
# $$

# The intercept $\alpha$ and coefficients $\boldsymbol{\beta}$ are much easier to interpret after exponentiation.

# #### Exposure and Offsets

# Counts are often collected over different amounts of time, area or people: a trap that stays in place for two days should
# catch, on average, twice as many roaches as a trap that stays for one day. We call this amount the **exposure**, and what we want to
# model is the *rate*, *i.e.* the expected count per unit of exposure. Multiplying the rate by the exposure is the same as adding
# $\log(\text{exposure})$ to the linear predictor:

# $$
# \begin{aligned}
# \boldsymbol{\lambda} &= \text{exposure} \cdot e^{\alpha + \mathbf{X} \cdot \boldsymbol{\beta}} \\
# \log(\boldsymbol{\lambda}) &= \alpha + \mathbf{X} \cdot \boldsymbol{\beta} + \log(\text{exposure})
# \end{aligned}
# $$

# This extra term is called an **offset**. It is like a predictor, but its coefficient is fixed at 1 instead of being
# estimated.

# What remains is to specify the model parameters' prior distributions:

# * Prior Distribution of $\alpha$ -- Knowledge we possess regarding the model's intercept.
# * Prior Distribution of $\boldsymbol{\beta}$  -- Knowledge we possess regarding the model's independent variables' coefficients.

# Our goal is to instantiate a regression with count data using the observed data ($\mathbf{y}$ and $\mathbf{X}$) and find the posterior
# distribution of our model's parameters of interest ($\alpha$ and $\boldsymbol{\beta}$). This means to find the full posterior
# distribution of:

# $$ P(\boldsymbol{\theta} \mid \mathbf{y}) = P(\alpha, \boldsymbol{\beta} \mid \mathbf{y}) $$

# Note that contrary to the linear regression, which used a Gaussian/normal likelihood function, we don't have an error
# parameter $\sigma$. The Poisson doesn't have one: once we know the mean, we also know the variance.

# This is easily accomplished with Turing:

using Turing
using Random: seed!
seed!(123)
setprogress!(false) # hide

@model function poissonreg(X, y, offset)
    #priors
    α ~ Normal(0, 2.5)
    β ~ filldist(TDist(3), size(X, 2))

    #likelihood
    y ~ arraydist(LogPoisson.(α .+ X * β .+ offset))
end;

# Here I am specifying weakly informative priors. They live on the **log scale**, where small numbers already mean large changes:
# a coefficient of 1 multiplies the expected count by $e^1 \approx 2.7$ and a coefficient of 3 multiplies it by about 20.

# * $\alpha \sim \text{Normal}(0, 2.5)$ -- This means a normal distribution centered on 0 with a standard deviation of 2.5. For a baseline rate $e^\alpha$ this gives 95% prior probability to values between roughly 0.007 and 134, which should with ease cover all plausible values.
# * $\boldsymbol{\beta} \sim \text{Student-}t(3, 0, 1)$ -- The predictors all have a prior distribution of a Student-$t$ distribution with $\nu = 3$ degrees of freedom, centered on 0 with scale 1. (Scale is not variance: the variance of this distribution is 3.) Its wide tails allow for large coefficients if the data ask for them. Also the `filldist()` is a nice Turing's function which takes any univariate or multivariate distribution and returns another distribution that repeats the input distribution.

# For these priors to be really weak, a one-unit change in each predictor has to be a meaningful change. We will take care of that
# when we prepare the data.

# Turing's `arraydist()` function wraps an array of distributions returning a new distribution sampling from the individual
# distributions. And `LogPoisson` is Turing's Poisson distribution that takes the *logarithm* of the expected count, so we can give it the
# linear predictor directly, without the `exp()`.

# ### Using Negative Binomial Likelihood

# $$
# \begin{aligned}
# \mathbf{y} &\sim \text{Negative Binomial}\left( \text{exposure} \cdot e^{(\alpha + \mathbf{X} \cdot \boldsymbol{\beta})}, \phi \right) \\
# \alpha &\sim \text{Normal}(\mu_\alpha, \sigma_\alpha) \\
# \boldsymbol{\beta} &\sim \text{Student-}t(\nu_{\boldsymbol{\beta}}, \mu_{\boldsymbol{\beta}}, \sigma_{\boldsymbol{\beta}}) \\
# \phi^- &\sim \text{Exponential}(1) \\
# \phi &= \frac{1}{\phi^-}
# \end{aligned}
# $$

# where:

# * $\mathbf{y}$ -- dependent variable, a vector of counts.
# * $e$ -- Euler's number, the base of the natural logarithm.
# * $\alpha$ -- intercept.
# * $\boldsymbol{\beta}$ -- coefficient vector.
# * $\mathbf{X}$ -- data matrix.
# * $\phi$ -- dispersion.
# * $\phi^-$ -- reciprocal dispersion, $1 / \phi$.

# Note that when we compare with the Poisson model, we have a new positive parameter $\phi$. With mean $\mu$,
# the variance of the negative binomial is:

# $$ \mu + \frac{\mu^2}{\phi} = \mu + \phi^- \mu^2 $$

# The first term is the Poisson variance and the second one is the overdispersion. The names can be confusing, so beware:
# the **larger** $\phi$ is, the **less** overdispersed are the data, and when $\phi \to \infty$ (with $\mu$ fixed) we are back to the Poisson.
# This is why it is easier to think about (and to put a prior on) the reciprocal $\phi^-$, for which 0 means
# Poisson and larger values mean more overdispersion.

# The figure below shows three distributions with the **same mean of 5**. The smaller $\phi$ is, the more zeros and, at the same time,
# the more large counts we have:

f = Figure()
ax = Axis(f[1, 1]; xlabel="count", ylabel="probability")
scatterlines!(ax, 0:20, pdf.(Poisson(5), 0:20); label="Poisson")
for ϕ in (5, 0.5)
    scatterlines!(ax, 0:20, pdf.(NegativeBinomial(ϕ, ϕ / (ϕ + 5)), 0:20); label="ϕ = $ϕ")
end
axislegend(ax)
save(joinpath(@OUTPUT, "negative_binomial.svg"), f); # hide

# \figalt{Three distributions of counts with mean 5. The Poisson is concentrated around 5. With ϕ = 5 it is wider, and with ϕ = 0.5 the most probable count is 0 and the right tail is long}{negative_binomial}
# \center{*Poisson and negative binomial distributions, all with mean 5*} \\

# I am using $\phi^- \sim \text{Exponential}(1)$ as prior (McElreath, 2020). It has its highest density at 0, so it favors the simpler Poisson model,
# but it lets the data pull $\phi^-$ away from it.

# Another common choice in textbooks is a $\text{Gamma}(0.01, 0.01)$, but be careful. There the second parameter is a *rate*, while
# the second parameter of `Gamma` in `Distributions.jl` is a *scale*, the inverse of a rate. If you copy it as
# `Gamma(0.01, 0.01)` you get a prior with mean 0.0001, which practically rules out overdispersion before seeing any data.

# In this model the parameters of interest also include $\phi^-$, so the full posterior distribution is:

# $$ P(\boldsymbol{\theta} \mid \mathbf{y}) = P(\alpha, \boldsymbol{\beta}, \phi^- \mid \mathbf{y}) $$

# #### Alternative Negative Binomial Parameterization

# One last thing before we get into the details of the negative binomial distribution is to consider an alternative parameterization.
# Julia's `Distributions.jl` and, consequently, Turing's parameterization of the negative binomial distribution follows the [Wolfram reference](https://reference.wolfram.com/language/ref/NegativeBinomialDistribution.html):

# $$
# \text{Negative-Binomial}(k \mid r, p) = \frac{\Gamma(k+r)}{k! \Gamma(r)} p^r (1 - p)^k, \quad \text{for } k = 0, 1, 2, \ldots
# $$

# where:
# * $k$ -- number of failures before the $r$th success in a sequence of independent Bernoulli trials
# * $r$ -- number of successes (the formula also works if $r$ is not an integer)
# * $p$ -- probability of success in an individual Bernoulli trial

# This is not ideal for most of the modeling situations that we would employ the negative binomial distribution.
# In particular, we want to have a parameterization that is more appropriate for count data.
# What we need is a parameterization by the **mean** $\mu$ and the **dispersion** $\phi$.
# If we look in [Stan's documentation for the `neg_binomial_2` function](https://mc-stan.org/docs/functions-reference/nbalt.html), we have the following two equations
# for the mean and the variance:

# $$
# \begin{aligned}
# \mu &= \frac{r (1 - p)}{p} \label{negbin_mean} \\
# \mu + \frac{\mu^2}{\phi} &= \frac{r (1 - p)}{p^2}
# \end{aligned}
# $$

# With a little bit of algebra, we can substitute the first equation of \eqref{negbin_mean} into the right hand side of the second equation and get the following:

# $$
# \begin{aligned}
# \mu + \frac{\mu^2}{\phi} &= \frac{\mu}{p} \\
# 1 + \frac{\mu}{\phi} &= \frac{1}{p} \\
# p &= \frac{1}{1 + \frac{\mu}{\phi}} = \frac{\phi}{\phi + \mu}
# \end{aligned}
# $$

# Then in \eqref{negbin_mean} we have:

# $$
# \begin{aligned}
# \mu &= r \cdot \frac{1 - p}{p} = r \left( \frac{1}{p} - 1 \right) \\
# \mu &= r \left( \left(1 + \frac{\mu}{\phi} \right) - 1 \right) = r \cdot \frac{\mu}{\phi} \\
# r &= \phi
# \end{aligned}
# $$

# Hence, the resulting map is $\text{Negative-Binomial}(\mu, \phi) \equiv \text{Negative-Binomial} \left( r = \phi, p = \frac{\phi}{\phi + \mu} \right)$.
# I would like to point out that this implementation was done by [Tor Fjelde](https://github.com/torfjelde) in a [COVID-19 model with the code available in GitHub](https://github.com/cambridge-mlg/Covid19).
# So we can use this parameterization in our negative binomial regression model.
# But first, we need to define an alternative negative binomial distribution function:

function NegativeBinomial2(μ, ϕ)
    return NegativeBinomial(ϕ, ϕ / (ϕ + μ); check_args=false)
end;

# The `check_args=false` is for the sampler. While NUTS is still looking for a good step size it can try absurd parameter values, for which
# the probability `p` is so small that the computer rounds it to 0. With the check on, `Distributions.jl` would
# stop everything with an error. With the check off, the value just gets zero posterior probability and NUTS moves on.

# A quick sanity check with $\mu = 4$ and $\phi = 4$. The mean should be 4 and the variance $4 + 4^2 / 4 = 8$:

mean(NegativeBinomial2(4, 4)), var(NegativeBinomial2(4, 4))

# Now we create our Turing model with the alternative `NegativeBinomial2` parameterization:

@model function negbinreg(X, y, offset)
    #priors
    α ~ Normal(0, 2.5)
    β ~ filldist(TDist(3), size(X, 2))
    ϕ⁻ ~ Exponential(1)
    ϕ = 1 / ϕ⁻

    #likelihood
    y ~ arraydist(NegativeBinomial2.(exp.(α .+ X * β .+ offset), ϕ))
end;

# The priors for $\alpha$ and $\boldsymbol{\beta}$ are the same as in the Poisson model, and we have the additional
# $\phi^- \sim \text{Exponential}(1)$. Note that `NegativeBinomial2` takes the expected count and not its logarithm, so here we had to
# apply the `exp.()` function to the linear predictor.

# ## Example - Roaches Extermination

# For our example, I will use a famous dataset called `roaches` (Gelman & Hill, 2007), which is data on the efficacy of a
# pest management system at reducing the number of roaches in urban apartments.
# It has 262 observations (apartments) and the following variables:

# * `y` -- number of roaches caught.
# * `roach1` -- pretreatment number of roaches.
# * `treatment` -- binary/dummy (0 or 1) for treatment indicator.
# * `senior` -- binary/dummy (0 or 1) for only elderly residents in building.
# * `exposure2` -- number of days for which the roach traps were used

# Ok let's read our data with `CSV.jl` and output into a `DataFrame` from `DataFrames.jl`:

using CSV
using DataFrames

url = "https://raw.githubusercontent.com/storopoli/Bayesian-Julia/master/datasets/roaches.csv"
roaches = CSV.read(download(url), DataFrame)
describe(roaches)

# As you can see from the `describe()` output the average number of roaches caught is around 26 roaches, but the
# median is only 3.
# The average number of roaches pretreatment is around 42 roaches (oh boy...).
# 30% of the apartments are in buildings with only elderly residents and 60% of the apartments received a treatment by the pest management system.
# Also note that the traps were set in general for only 1 day and it ranges from 0.2 days (almost 5 hours) to 4.3 days
# (which is approximate 4 days and 7 hours).

# Before modeling, let's take a look at the data:

f = Figure()
ax1 = Axis(f[1, 1]; xlabel="roaches caught", ylabel="number of apartments")
hist!(ax1, roaches.y; bins=0:10:360)
ax2 = Axis(
    f[1, 2];
    xlabel="roaches before treatment",
    ylabel="roaches caught",
    xscale=Makie.pseudolog10,
    yscale=Makie.pseudolog10,
    xticks=[0, 1, 10, 100],
    yticks=[0, 1, 10, 100],
)
for (value, label) in ((0, "control"), (1, "treated"))
    group = roaches[roaches.treatment .== value, :]
    scatter!(ax2, group.roach1, group.y; label, alpha=0.6)
end
Legend(f[2, 2], ax2; orientation=:horizontal, tellwidth=false)
save(joinpath(@OUTPUT, "roaches_data.svg"), f); # hide

# \figalt{Two panels. A histogram where most apartments have fewer than 10 roaches and a few have more than 300, and a scatter plot where apartments with more roaches before the treatment also have more roaches caught}{roaches_data}
# \center{*Left: number of roaches caught per apartment. Right: roaches caught against roaches before treatment, in logarithmic scale*} \\

# Most apartments have few or no roaches and some apartments have hundreds of them. And having many roaches before the treatment is a
# bad omen for what comes next. Let's quantify this with the mean, the variance, their ratio, and the proportion of apartments with no roaches at all:

using Statistics: mean, var

(;
    mean=mean(roaches.y),
    variance=var(roaches.y),
    ratio=var(roaches.y) / mean(roaches.y),
    zeros=mean(roaches.y .== 0),
)

# The variance is around 100 times the mean, and more than a third of the apartments have zero roaches.
# A Poisson has a ratio of 1. Part of this variation comes from differences between apartments that our predictors can explain,
# so this is not yet proof that the Poisson fails, but we should be suspicious.

# Now we prepare the data. `roach1` goes from 0 to 450, so a one-unit change is a single roach. I prefer to count them by the
# hundred, which makes the coefficient readable and the prior weak. And the days of exposure enter as an offset, in logarithm:

roaches.roach100 = roaches.roach1 ./ 100
X = Matrix(select(roaches, [:roach100, :treatment, :senior]))
y = roaches.y
offset = log.(roaches.exposure2);

# ### Poisson Regression

# Let's first run the Poisson regression.
# First, we instantiate our model with the data:

model_poisson = poissonreg(X, y, offset);

# And, finally, we will sample from the Turing model. We will be using the default `NUTS()` sampler with `1_000` samples, with
# 4 Markov chains using multiple threads `MCMCThreads()`:

using FlexiChains

chain_poisson = sample(model_poisson, NUTS(), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain_poisson))

# We had no problem with the Markov chains: all the `rhat` are below `1.01`, and `ess_bulk` and `ess_tail` are in the thousands.
# If Turing warns you about a single divergent transition here, don't worry. The first sample that we keep still uses the last step size that NUTS was trying out in its
# warmup, and that step can be too large. With `NUTS(0.9)`, which asks for smaller steps, it goes away and the estimates stay the same.

# Note that the coefficients are in log scale. So we need to apply the exponential function to them, and we do it for
# **every draw** of the posterior. Only then we summarize the draws with the median and the 95% credible interval:

function rate_ratios(chain, model)
    draws = [exp.(vec(chain[@varname(β[j])])) for j in 1:3]
    return DataFrame(;
        model=model,
        predictor=["roach100", "treatment", "senior"],
        lower=quantile.(draws, 0.025),
        median=median.(draws),
        upper=quantile.(draws, 0.975),
    )
end

rr_poisson = rate_ratios(chain_poisson, "Poisson")

# And the same for the intercept:

quantile(exp.(vec(chain_poisson[@varname(α)])), [0.025, 0.5, 0.975])

# Let's analyze our results. The intercept is the expected number of roaches caught per day in an apartment with all the predictors at zero: no
# roaches before, no treatment, and not in a building for the elderly. It is around 22 roaches.
# The 95% credible intervals for the rate ratios can be interpreted as follows, always keeping the other predictors constant:

# * `roach100` -- 1.98 to 2.05. Each 100 **additional** roaches before the treatment are associated with around twice as many roaches caught.
# * `treatment` -- 0.57 to 0.63. If an apartment was treated with the pest management system then we expect around 40% **fewer** roaches caught.
# * `senior` -- 0.64 to 0.73. If an apartment building has only elderly residents then we expect around 30% **fewer** roaches caught.

# These are remarkably narrow intervals for such messy data. Hold that thought.

# ### Negative Binomial Regression

# Let's now run the negative binomial regression.

model_negbin = negbinreg(X, y, offset);

# We will also default `NUTS()` sampler with `1_000` samples, with 4 Markov chains using multiple threads `MCMCThreads()`:

chain_negbin = sample(model_negbin, NUTS(), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain_negbin))

# Again all the `rhat` are below `1.01` with plenty of effective samples. The trace plots tell the same story: the four
# chains overlap and look like "hairy caterpillars":

import FlexiChains.Makie as FM

f =
    FM.traceplot(chain_negbin; layout=(3, 2), linewidth=1, figure=(; size=(700, 700))).figure
save(joinpath(@OUTPUT, "traceplot.png"), f; px_per_unit=2); # hide

# \figalt{Trace plots of the five parameters, with the four chains overlapping and without any trend}{traceplot}
# \center{*Trace plots of the negative binomial regression*} \\

# The reciprocal dispersion `ϕ⁻` is not in log scale, so we do not apply the exponential function to it.
# It is around 3.6, very far from the 0 that would mean a Poisson. For an apartment with an expected count of 26 roaches,
# the variance is $26 + 3.6 \cdot 26^2$, around 2,500, while the Poisson insists on 26.

# The rate ratios are:

rr_negbin = rate_ratios(chain_negbin, "negative binomial")

# Let's compare the two models:

using AlgebraOfGraphics

plt = data(vcat(rr_poisson, rr_negbin)) * mapping(; color=:model, dodge_y=:model)
intervals =
    mapping(:predictor => presorted => "", :lower, :upper) * visual(Rangebars; direction=:x)
medians = mapping(:median, :predictor => presorted => "") * visual(Scatter; markersize=14)
no_association = mapping([1]) * visual(VLines; color=:gray, linestyle=:dash)
fg = draw(
    plt * (intervals + medians) + no_association,
    scales(; DodgeY=(; width=0.4));
    axis=(; xlabel="rate ratio", xscale=log2, xticks=[0.5, 1, 2, 4]),
    legend=(; position=:bottom),
)
save(joinpath(@OUTPUT, "rate_ratios.svg"), fg); # hide

# \figalt{Intervals of the three rate ratios. The Poisson intervals are tiny and the negative binomial ones are wide. For senior only the negative binomial interval includes 1}{rate_ratios}
# \center{*Posterior median and 95% credible interval of the rate ratios. The dashed line marks no association*} \\

# Our results show much more uncertainty in the coefficients than in the Poisson regression. And the conclusions change:
# the Poisson is sure that buildings for the elderly have fewer roaches, while in the negative binomial the interval for `senior` goes
# from a reduction by half to an increase of around 20%. The treatment is associated with fewer roaches in both models.

# ### Which Model Should We Use?

# It is tempting to prefer the model with the narrow intervals. **Don't**. A narrow interval only means that the model is confident,
# not that the model is right. The Poisson is confident *because* it assumes that the variance equals the mean.

# A better question is: can the model produce data that look like the data we have? This is a **posterior predictive check**.
# We instantiate the models again with `missing` in the place of `y`, and `predict()` simulates a new dataset of 262 apartments for each one of
# the 4,000 posterior draws:

rep_poisson = predict(poissonreg(X, missing, offset), chain_poisson)
rep_negbin = predict(negbinreg(X, missing, offset), chain_negbin);

# In each simulated dataset we calculate the two features that caught our eye in the data: the proportion of apartments with no
# roaches, and the proportion of apartments with more than 100 roaches.

prop_zeros(y_rep) = vec(mean(y_rep[@varname(y), stack = true] .== 0; dims=3))
prop_above_100(y_rep) = vec(mean(y_rep[@varname(y), stack = true] .> 100; dims=3))

f = Figure()
ax1 = Axis(f[1, 1]; xlabel="proportion of zeros", ylabel="proportion of simulated datasets")
ax2 = Axis(f[1, 2]; xlabel="proportion above 100 roaches")
for (y_rep, label) in ((rep_poisson, "Poisson"), (rep_negbin, "negative binomial"))
    hist!(ax1, prop_zeros(y_rep); bins=0:0.01:0.5, normalization=:probability, label)
    hist!(ax2, prop_above_100(y_rep); bins=0:0.004:0.16, normalization=:probability, label)
end
vlines!(ax1, mean(y .== 0); color=:black, label="observed data")
vlines!(ax2, mean(y .> 100); color=:black, label="observed data")
Legend(f[2, 1:2], ax1; orientation=:horizontal)
save(joinpath(@OUTPUT, "posterior_predictive.svg"), f); # hide

# \figalt{Two panels of histograms. The proportion of zeros is around 0 in the Poisson simulations and around 0.33 in the negative binomial ones, close to the observed 0.36. The proportion above 100 roaches is too low in the Poisson simulations}{posterior_predictive}
# \center{*Posterior predictive checks: simulated datasets (histograms) against the observed data (black line)*} \\

# The Poisson fails miserably. We observed around 36% of zeros, and the datasets that it simulates have almost none.
# It also produces too few apartments with serious infestations. The negative binomial gets both right: the observed values are
# within what it simulates.

# So the **negative binomial is the model to use in the `roaches` dataset**. Its wide intervals are the honest ones,
# and the narrow intervals of the Poisson are just overconfidence.

# The negative binomial is not perfect, though. Let's check the apartment with the most roaches in each simulated dataset:

max_negbin = vec(maximum(rep_negbin[@varname(y), stack = true]; dims=3))
(; observed=maximum(y), simulated=quantile(max_negbin, [0.025, 0.5, 0.975]))

# The worst apartment in our data had 357 roaches, while in the simulated datasets it typically has thousands of them.
# So the model exaggerates the most extreme infestations. If those were the focus of our research, we should
# keep improving the model.

# Here we have chosen between the two models by eye. In [11. **Model Comparison**](/pages/11_model_comparison/) we will come back to
# them and put a number on how much better the negative binomial predicts.

# ## References

# Gelman, A., & Hill, J. (2007). Data analysis using regression and multilevel/hierarchical models. Cambridge university press.
#
# McElreath, R. (2020). *Statistical rethinking: A Bayesian course with examples in R and Stan*. CRC press.
