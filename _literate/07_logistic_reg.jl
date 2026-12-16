# # Bayesian Logistic Regression

# Leaving the universe of linear models, we start to venture into generalized linear models (GLM). The first is
# **logistic regression** (a special case of binomial regression).

# A logistic regression starts exactly like a linear model: it computes a weighted
# sum of the independent variables $\mathbf{X}$ by the estimated coefficients $\boldsymbol{\beta}$, plus an intercept
# $\alpha$. This sum is called the **linear predictor**. However, instead of using the linear predictor as the mean of a
# continuous $y$, as linear regression does, it passes it through the **logistic function**, and the result is the
# probability that $y = 1$:

# $$ \text{Logistic}(x) = \frac{1}{1 + e^{-x}} $$

# We use logistic regression when our dependent variable is binary. It has only two distinct values, usually
# encoded as $0$ or $1$. See the figure below for a graphical intuition of the logistic function:

using CairoMakie
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))

function logistic(x)
    return 1 / (1 + exp(-x))
end

f = lines(-10 .. 10, logistic; axis=(; xlabel=L"x", ylabel=L"\mathrm{Logistic}(x)"))
f
save(joinpath(@OUTPUT, "logistic.svg"), f); # hide

# \figalt{S-shaped curve of the logistic function: close to 0 below -5, 0.5 at zero and close to 1 above 5}{logistic}
# \center{*Logistic Function*} \\

# As we can see, the logistic function is basically a mapping of any real number to a
# real number in the range between 0 and 1:

# $$ \text{Logistic}: \mathbb{R} \to (0, 1) $$

# That is, the logistic function is the ideal candidate for when we need to convert something continuous without restrictions
# to something continuous restricted between 0 and 1. That is why it is used when we need a model to output a probability
# (remembering that any real number between 0 and 1 is a valid probability). In the case of a binary dependent
# variable, this is the probability of the dependent variable taking the value 1.

# Notice also that the curve is steep in the middle and flat at the extremes. The same step in $x$ changes the probability
# a lot when we are around 50% and almost nothing when we are already close to 0% or 100%. Keep this in mind, we will need
# it to interpret the coefficients.

# ## Comparison with Linear Regression

# Linear regression follows the following mathematical formulation:

# $$ \text{Linear} = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \dots + \theta_n x_n $$

# * $\theta$ - model parameters
#   * $\theta_0$ - intercept
#   * $\theta_1, \theta_2, \dots$ - independent variables $x_1, x_2, \dots$ coefficients
# * $n$ - total number of independent variables

# Logistic regression would add the logistic function to the linear term:

# * $\hat{p} = \text{Logistic}(\text{Linear}) = \frac{1}{1 + e^{-\operatorname{Linear}}}$ - predicted probability of the observation being the value 1
# * $\hat{y}=\left\{\begin{array}{ll} 0 & \text { if } \hat{p} < 0.5 \\ 1 & \text { if } \hat{p} \geq 0.5 \end{array}\right.$ - predicted discrete value of $y$, in case you need a yes/no answer. The 0.5 threshold is a convention and it makes sense when both kinds of mistakes are equally bad

# **Example**:

# $$ \text{Probability of Death} = \text{Logistic} \big(-10 + 10 \cdot \text{cancer} + 12 \cdot \text{diabetes} + 8 \cdot \text{obesity} \big) $$

# ## Bayesian Logistic Regression

# We can model logistic regression in two ways. The first option with a **Bernoulli likelihood** function and the second option with
# a **binomial likelihood** function.

# With the **Bernoulli likelihood** we model a binary dependent variable $y$ which is the result of a Bernoulli trial with
# a certain probability $p$.

# With the **binomial likelihood** we model a discrete dependent variable $y$, a count from $0$ to $n$, which is the number
# of successes of $n$ independent Bernoulli trials that share the same probability $p$.

# ### Using Bernoulli Likelihood

# $$
# \begin{aligned}
# \mathbf{y} &\sim \text{Bernoulli}\left( \mathbf{p} \right) \\
# \mathbf{p} &= \text{Logistic}(\alpha + \mathbf{X} \cdot \boldsymbol{\beta}) \\
# \alpha &\sim \text{Normal}(\mu_\alpha, \sigma_\alpha) \\
# \boldsymbol{\beta} &\sim \text{Student-}t(\nu_{\boldsymbol{\beta}}, \mu_{\boldsymbol{\beta}}, \sigma_{\boldsymbol{\beta}})
# \end{aligned}
# $$

# where:

# * $\mathbf{y}$ -- binary dependent variable.
# * $\mathbf{p}$ -- vector with the probability of each $y$ taking the value $1$. It has an equals sign and not a $\sim$ because it is fully determined by $\alpha$, $\boldsymbol{\beta}$ and $\mathbf{X}$.
# * $\text{Logistic}$ -- logistic function.
# * $\alpha$ -- intercept. Its prior is a normal with mean $\mu_\alpha$ and standard deviation $\sigma_\alpha$.
# * $\boldsymbol{\beta}$ -- coefficient vector. Its prior is a Student-$t$ with $\nu_{\boldsymbol{\beta}}$ degrees of freedom, location $\mu_{\boldsymbol{\beta}}$ and scale $\sigma_{\boldsymbol{\beta}}$.
# * $\mathbf{X}$ -- data matrix.

# ### Using Binomial Likelihood

# $$
# \begin{aligned}
# \mathbf{y} &\sim \text{Binomial}\left( n, \mathbf{p} \right) \\
# \mathbf{p} &= \text{Logistic}(\alpha + \mathbf{X} \cdot \boldsymbol{\beta}) \\
# \alpha &\sim \text{Normal}(\mu_\alpha, \sigma_\alpha) \\
# \boldsymbol{\beta} &\sim \text{Student-}t(\nu_{\boldsymbol{\beta}}, \mu_{\boldsymbol{\beta}}, \sigma_{\boldsymbol{\beta}})
# \end{aligned}
# $$

# where:

# * $\mathbf{y}$ -- discrete dependent variable -- number of successes (from $0$ to $n$) in $n$ independent Bernoulli trials.
# * $n$ -- number of independent Bernoulli trials.
# * $\mathbf{p}$ -- vector with the probability of success of each observation, the same for all of its $n$ trials.
# * $\text{Logistic}$ -- logistic function.
# * $\alpha$ -- intercept. Its prior is a normal with mean $\mu_\alpha$ and standard deviation $\sigma_\alpha$.
# * $\boldsymbol{\beta}$ -- coefficient vector. Its prior is a Student-$t$ with $\nu_{\boldsymbol{\beta}}$ degrees of freedom, location $\mu_{\boldsymbol{\beta}}$ and scale $\sigma_{\boldsymbol{\beta}}$.
# * $\mathbf{X}$ -- data matrix.

# In both likelihood options, what remains is to specify the model parameters' prior distributions:

# * Prior Distribution of $\alpha$ -- Knowledge we possess regarding the model's intercept.
# * Prior Distribution of $\boldsymbol{\beta}$  -- Knowledge we possess regarding the model's independent variables' coefficients.

# Our goal is to instantiate a logistic regression with the observed data ($\mathbf{y}$ and $\mathbf{X}$) and find the posterior
# distribution of our model's parameters of interest ($\alpha$ and $\boldsymbol{\beta}$). This means to find the full posterior
# distribution of:

# $$ P(\boldsymbol{\theta} \mid \mathbf{y}) = P(\alpha, \boldsymbol{\beta} \mid \mathbf{y}) $$

# Note that contrary to the linear regression, which used a Gaussian/normal likelihood function, we don't have an error
# parameter $\sigma$ in our logistic regression. This is due to neither the Bernoulli nor binomial distributions having
# a "scale" parameter such as the $\sigma$ parameter in the Gaussian/normal distribution.

# Also note that the Bernoulli distribution is a special case of the binomial distribution where $n = 1$:

# $$ \text{Bernoulli}(p) = \text{Binomial}(1, p) $$

# This is easily accomplished with Turing:

using Turing
using Random: seed!
seed!(123)
setprogress!(false) # hide

@model function logreg(X, y)
    #priors
    α ~ Normal(0, 2.5)
    β ~ filldist(TDist(3), size(X, 2))
    odds_ratio := exp.(β)

    #likelihood
    y ~ arraydist(BernoulliLogit.(α .+ X * β))
end;

# Here I am specifying weakly informative priors:

# * $\alpha \sim \text{Normal}(0, 2.5)$ -- This means a normal distribution centered on 0 with a standard deviation of 2.5. Since $\text{Logistic}(-5) \approx 0.007$ and $\text{Logistic}(5) \approx 0.993$, this prior covers with ease everything from a very rare to an almost certain outcome.
# * $\boldsymbol{\beta} \sim \text{Student-}t(3, 0, 1)$ -- The predictors all have a prior distribution of a Student-$t$ distribution with degrees of freedom $\nu = 3$, centered on 0 and with scale 1. That wide-tailed $t$ distribution favors moderate effects but still allows big ones. The `filldist()` is a nice Turing's function which takes any univariate or multivariate distribution and returns another distribution that repeats the input distribution.

# These priors live on the scale of the linear predictor, where a change of 1 is already a big deal: it takes a probability of 50%
# to 73%. So "scale 1" is only weakly informative if one unit of each predictor is a meaningful change. Below we will choose
# the units of our predictors with that in mind.

# Turing's `arraydist()` function wraps an array of distributions returning a new distribution sampling from the individual
# distributions. Here the array is a `BernoulliLogit` broadcasted (that is the dot `.`) over `α` added to the product of the
# data matrix `X` and the `β` coefficient vector. `BernoulliLogit(x)` is the same as `Bernoulli(logistic(x))`,
# but numerically more stable. That is why you don't see the logistic function in our model.

# And what about the `odds_ratio := exp.(β)`? The `:=` does not change our model. It only tells Turing to also save this quantity
# for every draw. We will need it to interpret the coefficients.

# If your dependent variable `y` is a count that represents the number of successes of $n$ independent Bernoulli trials
# you can use the binomial likelihood in your model:

# ```julia
# y ~ arraydist(BinomialLogit.(n, α .+ X * β))
# ```

# ## Example - Contaminated Water Wells

# For our example, I will use a famous dataset called `wells` (Gelman & Hill, 2007), which is data from a survey of 3,020
# households in a small area of Bangladesh suffering from arsenic contamination of groundwater. Respondents with elevated
# arsenic levels in their wells had been encouraged to switch their water source to a safe public or private well in the nearby
# area and the survey was conducted several years later to learn which of the affected residents had switched wells.
# It has 3,020 observations and the following variables:

# * `switch` -- binary/dummy (0 or 1) for well-switching.
# * `arsenic` -- arsenic level in respondent's well (in hundreds of micrograms per liter).
# * `dist` -- distance (meters) from the respondent's house to the nearest well with safe drinking water.
# * `assoc` -- binary/dummy (0 or 1) if member(s) of household participate in community organizations.
# * `educ` -- years of education (head of household).

# Ok let's read our data with `CSV.jl` and output into a `DataFrame` from `DataFrames.jl`:
using DataFrames
using CSV

url = "https://raw.githubusercontent.com/storopoli/Bayesian-Julia/master/datasets/wells.csv"
wells = CSV.read(download(url), DataFrame)
describe(wells)

# As you can see from the `describe()` output 58% of the respondents switched wells and 42% of respondents
# somehow are engaged in community organizations. The average years of education of the household's head is approximately
# 5 years and ranges from 0 (no education at all) to 17 years. The distance to safe drinking water is measured in meters
# and averages 48m ranging from less than 1m to 339m. Regarding arsenic, every well in this dataset is above 0.5, which is
# the limit for drinking water in Bangladesh (50 micrograms per liter), and the worst one has almost 20 times the limit.
# Here, we believe that all of those variables somehow influence the probability of a respondent switching to a safe well.

# One meter is a tiny change if you are deciding whether to walk to another well. A coefficient "per meter" would be a very
# small number, hard to read and nowhere near the scale 1 of our prior. So let's measure distance in units of 100 meters.
# The other predictors are fine: one unit is 100 micrograms per liter of arsenic, being or not in a community
# organization, and one year of education.

wells.dist100 = wells.dist ./ 100;

# Before modeling, let's look at the data. A scatter plot of a binary variable is just two stripes of dots. It is
# better to split the households into 15 groups of similar size, from the lowest to the highest value of a predictor, and
# plot the proportion that switched wells in each group. The `cut()` function from `CategoricalArrays.jl` creates the groups:

using CategoricalArrays: cut

f = Figure(; size=(800, 380))
for (i, (predictor, xlabel)) in enumerate([
    :dist => "distance to the nearest safe well (m)", :arsenic => "arsenic level (100 μg/L)"
])
    groups = groupby(transform(wells, predictor => (x -> cut(x, 15)) => :group), :group)
    proportions = combine(groups, predictor => mean => :x, :switch => mean => :switch)
    panel = Axis(
        f[1, i]; xlabel, ylabel="proportion that switched", limits=(nothing, (0.2, 0.95))
    )
    scatter!(panel, proportions.x, proportions.switch)
end
f
save(joinpath(@OUTPUT, "wells_data.svg"), f); # hide

# \figalt{Two scatter plots of the proportion of households that switched wells: it falls for distances above 80 meters and rises with the arsenic level}{wells_data}
# \center{*Proportion of households that switched wells by distance and arsenic level. Each dot is around 200 households*} \\

# Just what we would expect: people switch less when the safe well is far away (more or less from 80 meters on) and more when
# their own well is more contaminated.

# Now let's instantiate our model with the data:

X = Matrix(select(wells, [:arsenic, :dist100, :assoc, :educ]))
y = wells.switch
model = logreg(X, y);

# And, finally, we will sample from the Turing model. We will be using the default `NUTS()` sampler with `1_000` samples, with
# 4 Markov chains using multiple threads `MCMCThreads()`:

using FlexiChains
chain = sample(model, NUTS(), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain))

# We had no problem with the Markov chains: all the `rhat` are below `1.01`, and `ess_bulk` and `ess_tail` tell us that
# our 4,000 draws are worth more than 2,000 independent ones for every parameter.
# (I told you that `odds_ratio` would be saved too. There it is.) The trace plot says the same.
# All chains overlap and wander around the same values:

import FlexiChains.Makie as FM

f = FM.traceplot(
    chain, [@varname(α), @varname(β)]; figure=(; size=(700, 1_100)), linewidth=1
)
save(joinpath(@OUTPUT, "wells_trace.png"), f; px_per_unit=2); # hide

# \figalt{Trace plots of the intercept and the four coefficients: the four chains overlap completely}{wells_trace}
# \center{*Trace plot of the 4 Markov chains*} \\

# ## Interpreting the Coefficients

# The coefficients are in the log-odds scale. Odds are defined as:

# $$ \text{odds} = \frac{p}{1-p} $$

# where $p$ is a probability. So log-odds[^logit] are defined as:

# $$ \log(\text{odds}) = \log \left( \frac{p}{1-p} \right) $$

# The interpretation of odds is the same as in betting games. Odds of 1 means that $y$ is equally likely to be $1$ or $0$,
# odds of 3 (or "3 to 1") means that $y=1$ is three times as likely as $y=0$, i.e. $p = 0.75$.

# The logistic function is the inverse of the log-odds. So our model says that the log-odds of switching wells is the linear predictor:

# $$ \log \left( \frac{p}{1-p} \right) = \alpha + \beta_1 x_1 + \beta_2 x_2 + \dots $$

# ### Odds Ratios

# Now increase $x_1$ by one unit and keep everything else fixed. The log-odds change by $\beta_1$. If we undo the log with
# an exponentiation, the sum becomes a product:

# $$ \text{new odds} = e^{\beta_1} \cdot \text{old odds} $$

# So $e^\beta$ is an **odds ratio**: how many times the odds are multiplied when the predictor increases by one unit.
# An odds ratio above 1 means that $y=1$ becomes more likely as the predictor increases, below 1 less likely,
# and exactly 1 means no association.

# To get the posterior of the odds ratios we have to take the exponential of every draw of $\boldsymbol{\beta}$, and only
# then we summarize. This is exactly what the `odds_ratio := exp.(β)` in our model did for us. So we just need to
# ask for the 95% credible intervals, with the `eti()` function (**e**qual-**t**ailed **i**nterval) from `PosteriorStats.jl`:

using PosteriorStats
DataFrame(eti(chain[[@varname(odds_ratio)]]; prob=0.95, split_interval=true))

# And a figure is always better than a table:

f = FM.forestplot(
    chain,
    @varname(odds_ratio);
    pool_chains=true,
    levels=(0.5, 0.95),
    axis=(; xlabel="odds ratio (log scale)", xscale=log10, xticks=[0.4, 0.5, 0.7, 1, 1.5]),
    figure=(; size=(700, 300)),
)
f.axis.yticks = (
    4:-1:1,
    [
        "arsenic (+100 μg/L)",
        "distance (+100 m)",
        "community org. (yes)",
        "education (+1 year)",
    ],
)
vlines!(f.axis, 1; color=:gray, linestyle=:dash)
f
save(joinpath(@OUTPUT, "wells_odds_ratios.svg"), f); # hide

# \figalt{Forest plot of the odds ratios: arsenic and education are above 1, distance is below 1 and community organization crosses 1}{wells_odds_ratios}
# \center{*Posterior median, 50% (thick) and 95% (thin) credible intervals of the odds ratios. The dashed line is no association*} \\

# The 95% credible intervals tell us:

# * `odds_ratio[1]` -- `arsenic`: each additional 100 micrograms per liter of arsenic multiplies the odds of switching by 1.5 to 1.7.
# * `odds_ratio[2]` -- `dist100`: each additional 100 meters to the nearest safe well multiplies the odds of switching by 0.33 to 0.50. In other words, it cuts the odds at least roughly in half.
# * `odds_ratio[3]` -- `assoc`: the interval goes from 0.76 to just above 1. Households engaged in community organizations seem to have somewhat lower odds of switching, but our data is also compatible with no association at all. So this one is inconclusive.
# * `odds_ratio[4]` -- `educ`: each additional year of education multiplies the odds of switching by 1.02 to 1.06. It looks tiny, but remember that the unit is a single year. For 10 more years we have to multiply 10 times, $e^{10 \beta}$, and the median becomes around 1.5.

# So you cannot compare the sizes of these coefficients without looking at their units.

# ### Probabilities

# Since I am not a gambling man, let's talk about probabilities. Here we need to be careful. **You cannot apply the logistic function to a
# single coefficient** and call the result a probability. The logistic function takes the whole linear predictor. As we saw in
# the first figure, how much the probability changes depends on where in the curve we start.

# There is a nice rule of thumb, though. The curve is steepest at 50%, where its slope is $\frac{\beta}{4}$. So divide a coefficient
# by 4 and you get (approximately) the **biggest** change in probability that one unit of that predictor can make. The coefficient of `arsenic`
# is around 0.47, so one more unit of arsenic changes the probability of switching by at most 12 percentage points or so.

# What about the intercept? $\text{Logistic}(\alpha)$ is a probability, of a household with zero in all predictors:
# living on top of a safe well, with an arsenic-free well, no education and no participation in community organizations. No such household exists in our data, so it is not very interesting.

# The solution is to choose a concrete (hypothetical) household and ask the model for its probability of switching.
# First, let me organize the draws from the 4 chains: `α` becomes a vector with 4,000 draws and `β` a matrix
# with 4,000 rows and one column for each predictor. Then, a function calculates the probability for all draws.
# If we don't specify a predictor, it uses the average of our data:

α = vec(chain[@varname(α)])
β = reshape(Array(chain[@varname(β), stack = true]), :, 4)

function switch_probability(;
    arsenic=mean(wells.arsenic),
    dist100=mean(wells.dist100),
    assoc=mean(wells.assoc),
    educ=mean(wells.educ),
)
    return logistic.(α .+ β * [arsenic, dist100, assoc, educ])
end;

# I will also create a small function that returns the median and the 95% credible interval of a vector of draws:

function interval(draws)
    lower, median, upper = quantile(draws, [0.025, 0.5, 0.975])
    return (; median, lower, upper)
end;

# Now we can compare a household right next to a safe well (0 m) with a household 100 meters away, both average in
# everything else. The difference is also computed draw by draw, so it comes with its own uncertainty:

near = switch_probability(; dist100=0)
far = switch_probability(; dist100=1)
distance_effect = DataFrame(interval.([near, far, far .- near]))
insertcols!(
    distance_effect,
    1,
    :quantity => ["P(switch) at 0 m", "P(switch) at 100 m", "difference"],
)

# The household next to the safe well has a probability of switching around 68%, and the one 100 meters away around 47%.
# So 100 meters costs us about 21 percentage points, with a 95% credible interval from 17 to 26 points.

# Is it always 21 points? No. Let's do the same for a household with a heavily contaminated well, with an arsenic
# level of 4:

near = switch_probability(; arsenic=4, dist100=0)
far = switch_probability(; arsenic=4, dist100=1)
distance_effect = DataFrame(interval.([near, far, far .- near]))
insertcols!(
    distance_effect,
    1,
    :quantity => ["P(switch) at 0 m", "P(switch) at 100 m", "difference"],
)

# The odds ratio of distance is exactly the same, but now 100 meters costs around 14 points, because this household is in the
# flatter part of the logistic curve. The figure below shows the probability of switching by distance for both households:

f = Figure()
ax = Axis(
    f[1, 1];
    xlabel="distance to the nearest safe well (m)",
    ylabel="probability of switching",
    limits=(0, 300, 0, 1),
)
for (arsenic, label, color) in [
    (4, "arsenic 4", :darkorange),
    (mean(wells.arsenic), "average arsenic (1.7)", :dodgerblue),
]
    curve = DataFrame([
        interval(switch_probability(; arsenic, dist100)) for dist100 in 0:0.1:3
    ])
    band!(ax, 0:10:300, curve.lower, curve.upper; color=(color, 0.3), label)
    lines!(ax, 0:10:300, curve.median; color, label)
end
axislegend(ax; merge=true)
f
save(joinpath(@OUTPUT, "wells_probability.svg"), f); # hide

# \figalt{Two decreasing curves of the probability of switching wells by distance, the one for high arsenic is always above the one for average arsenic}{wells_probability}
# \center{*Probability of switching wells by distance: median and 95% credible interval. Other predictors at their averages*} \\

# ## Posterior Predictive Check

# Last, but not least, does our model describe the data well? We simulate new outcomes for the same households from our
# posterior, using `predict()` with `missing` in the place of `y`:

predictions = predict(logreg(X, missing), chain)
y_rep = reshape(Array(predictions[@varname(y), stack = true]), :, length(y));

# `y_rep` has one row for each of the 4,000 draws and one column for each household. A histogram of zeros and ones would not tell us
# much. So let's do what we did when we looked at the data: split the households into 15 groups and, for each group,
# compare the proportion that switched in the real data with the same proportion in the simulated datasets. First, we split by
# the predicted probability of switching. This is called a **calibration plot**: when our model says 60%, do around 60% of the households switch?
# Then we split by arsenic level:

function check(x)
    group = cut(x, 15)
    proportions = map(unique(group)) do g
        members = group .== g
        replicated = vec(mean(y_rep[:, members]; dims=2))
        (; x=mean(x[members]), observed=mean(y[members]), interval(replicated)...)
    end
    return DataFrame(proportions)
end

f = Figure(; size=(800, 430))
p_switch = vec(mean(y_rep; dims=1))
for (i, (x, xlabel)) in enumerate([
    p_switch => "predicted probability of switching",
    wells.arsenic => "arsenic level (100 μg/L)",
])
    df = check(x)
    panel = Axis(
        f[1, i]; xlabel, ylabel="proportion that switched", limits=(nothing, (0.2, 0.95))
    )
    rangebars!(
        panel, df.x, df.lower, df.upper; color=:gray, label="replicated (95% interval)"
    )
    scatter!(panel, df.x, df.observed; label="observed")
    i == 1 && ablines!(panel, 0, 1; color=:gray, linestyle=:dash)
    i == 2 && Legend(f[2, 1:2], panel; orientation=:horizontal)
end
f
save(joinpath(@OUTPUT, "wells_check.svg"), f); # hide

# \figalt{Observed and replicated proportions of switching by predicted probability and by arsenic level: most observed dots are inside the intervals, except for the households with the lowest arsenic level}{wells_check}
# \center{*Posterior predictive check: observed versus replicated proportions of households that switched wells*} \\

# Most of the observed proportions are inside their intervals, so as a whole the model looks well calibrated on the data that it was fitted to. But
# look at the first group in the arsenic plot. These are the households just above the safety limit: around 30% of them switched, while
# our model expects around 50%. The model assumes that the log-odds increase along a straight line with arsenic, and the data
# says that they climb quickly at the beginning and slowly afterwards. A good next step would be to use the logarithm of
# arsenic as a predictor. It is a one-line change in `X` and it gets closer to the data, although it still overestimates this
# first group. Try it yourself!

# ## Footnotes

# [^logit]: actually the [logit](https://en.wikipedia.org/wiki/Logit) function or the log-odds is the logarithm of the odds $\frac{p}{1-p}$ where $p$ is a probability.

# ## References

# Gelman, A., & Hill, J. (2007). Data analysis using regression and multilevel/hierarchical models. Cambridge university press.
