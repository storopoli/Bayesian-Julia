# # Bayesian Linear Regression

# > "All models are wrong but some are useful"
# > \\ \\
# > George Box (Box, 1979)

# This tutorial begins with a very provocative quote from the statistician
# [George Box](https://en.wikipedia.org/wiki/George_E._P._Box) (figure below)
# on statistical models. Yes, all models are somehow wrong. But they are very useful.
# The idea is that the reality is too complex for us to understand when analyzing it in
# a naked and raw way. We need to somehow simplify it into individual components and analyze
# their relationships. But there is a danger here: any simplification of reality promotes loss
# of information in some way. Therefore, we always have a delicate balance between simplifications
# of reality through models and the inherent loss of information. Now you ask me:
# "how are they useful?" Imagine that you are in total darkness and you have a very powerful
# flashlight but with a narrow beam. Are you going to throw the flashlight away because it
# can't light everything around you and stay in the dark? You must use the flashlight to aim
# at interesting places in the darkness in order to illuminate them. You will never find a
# flashlight that illuminates everything with the clarity you need to analyze all the fine details
# of reality. Just as you will never find a unique model that will explain the whole reality around
# you. You need different flashlights just like you need different models. Without them you will
# be in total darkness.

# ![George Box](/pages/images/george_box.jpg)
#
# \center{*George Box*} \\

# ## Linear Regression

# Let's talk about a class of model known as linear regression. The idea here is to model a continuous dependent variable
# with a linear combination of independent variables.

# $$ \mathbf{y} = \alpha +  \mathbf{X} \boldsymbol{\beta} + \boldsymbol{\epsilon} \label{linear reg} $$

# where:

# * $\mathbf{y}$ -- dependent variable
# * $\alpha$ -- intercept
# * $\boldsymbol{\beta}$ -- coefficient vector
# * $\mathbf{X}$ -- data matrix
# * $\boldsymbol{\epsilon}$ -- model errors, one for each observation, $\epsilon_i \sim \text{Normal}(0, \sigma)$

# Those normal errors are what gives us a Gaussian/normal likelihood function.
# Mathematically the Bayesian regression model is:

# $$
# \begin{aligned}
# \mathbf{y} &\sim \text{Normal}\left( \alpha + \mathbf{X} \cdot \boldsymbol{\beta}, \sigma \right) \\
# \alpha &\sim \text{Normal}(\mu_\alpha, \sigma_\alpha) \\
# \boldsymbol{\beta} &\sim \text{Normal}(\mu_{\boldsymbol{\beta}}, \sigma_{\boldsymbol{\beta}}) \\
# \sigma &\sim \text{Exponential}(\theta_\sigma)
# \end{aligned}
# $$

# A word on notation, which holds for all of the tutorials: in $\text{Normal}(\mu, \sigma)$ the second parameter is
# always a **standard deviation**, not a variance, because that is how `Distributions.jl` (and Turing) does it.
# For the same reason the parameter of $\text{Exponential}(\theta)$ is its **mean**, not its rate.

# Here we see that the likelihood function $P(\mathbf{y} \mid \boldsymbol{\theta})$ is a normal distribution in which $\mathbf{y}$
# depends on the parameters of the model $\alpha$ and $\boldsymbol{\beta}$, in addition to having an
# error with standard deviation $\sigma$. The observed data $\mathbf{X}$ come in through
# $\alpha + \mathbf{X} \cdot \boldsymbol{\beta}$, the linear predictor of the model, which is the mean $\mu$ of the
# model's Normal likelihood function. What remains is to specify which are the priors of the model parameters:

# * Prior Distribution of $\alpha$ -- Knowledge we possess regarding the model's intercept.
# * Prior Distribution of $\boldsymbol{\beta}$  -- Knowledge we possess regarding the model's independent variables' coefficients.
# * Prior Distribution of $\sigma$ -- Knowledge we possess regarding the size of the model's errors. The errors themselves can be positive or negative, but their standard deviation $\sigma$ can only be positive. In addition, it is intuitive to place a distribution that gives greater weight to values close to zero, but that also allows values that are far from zero. Candidate distributions are $\text{Exponential}$, which is only supported on positive real numbers, or $\text{Cauchy}^+$, a Cauchy truncated to only positive numbers which has a much longer tail (remembering that the distribution Cauchy is Student's $t$ with degrees of freedom $\nu = 1$).

# Our goal is to instantiate a linear regression with the observed data ($\mathbf{y}$ and $\mathbf{X}$) and find the posterior
# distribution of our model's parameters of interest ($\alpha$ and $\boldsymbol{\beta}$). This means to find the full posterior
# distribution of:

# $$ P(\boldsymbol{\theta} \mid \mathbf{y}) = P(\alpha, \boldsymbol{\beta}, \sigma \mid \mathbf{y}) $$

# This is easily accomplished with Turing:

using Turing
using LinearAlgebra: I
using Statistics: mean, std
using Random: seed!
seed!(123)
setprogress!(false) # hide

@model function linreg(X, y)
    #priors
    α ~ Normal(100, 15)
    β ~ filldist(Normal(0, 10), size(X, 2))
    σ ~ Exponential(20)

    #likelihood
    y ~ MvNormal(α .+ X * β, σ^2 * I)
end;

# The numbers in the priors are not magic numbers, they come from what we know about the outcome of our example below:
# the IQ of children. IQ tests are designed so that people score 100 on average with a standard deviation of 15.

# * $\alpha \sim \text{Normal}(100, 15)$ -- We will center the independent variables, *i.e.* subtract the mean from each one of them. This makes the intercept the expected IQ of an average child, and for that we have a very good idea even before seeing any data.
# * $\boldsymbol{\beta} \sim \text{Normal}(0, 10)$ -- All of the coefficients have a normal prior centered on 0, so we don't favor positive or negative associations, with a standard deviation of 10 IQ points. A difference of 5 or 10 points is perfectly fine, one of 40 points would be a big surprise. Also the `filldist()` is a nice Turing's function which takes any univariate or multivariate distribution and returns another distribution that repeats the input distribution.
# * $\sigma \sim \text{Exponential}(20)$ -- A positive-only distribution with mean of 20 IQ points, which is the same order of magnitude as the differences between people in an IQ test.

# These are **weakly informative** priors: they rule out absurd values and let the data decide about the rest.
# Note that a prior is only "weak" or "strong" in relation to the scale of the data.
# A standard deviation of 1 for $\boldsymbol{\beta}$ looks innocent, but for an outcome measured in IQ points it says that a difference
# of 5 points between two groups of children is almost impossible, and it would pull our estimates toward zero.

# Also, we are using the `MvNormal` construction where we specify both
# a vector of means (first positional argument)
# and a covariance matrix (second positional argument).
# Regarding the covariance matrix `σ^2 * I`,
# it uses the model's errors `σ`, here parameterized as a standard deviation,
# squares it to produce a variance parameterization,
# and multiplies by `I`, which is Julia's `LinearAlgebra` standard module implementation
# to represent an identity matrix of any size.

# ## Example - Children's IQ Score

# For our example, I will use a famous dataset called `kidiq` (Gelman & Hill, 2007), which is data from a survey of adult American women and their respective children. It has 434 observations and 4 variables:

# * `kid_score`: child's score on an IQ test
# * `mom_hs`: binary/dummy (0 or 1) if the child's mother has a high school diploma
# * `mom_iq`: mother's IQ
# * `mom_age`: mother's age

# Ok let's read our data with `CSV.jl` and output into a `DataFrame` from `DataFrames.jl`:

using CSV
using DataFrames

url = "https://raw.githubusercontent.com/storopoli/Bayesian-Julia/master/datasets/kidiq.csv"
kidiq = CSV.read(download(url), DataFrame)
describe(kidiq)

# As you can see from the `describe()` output, the mean children's IQ is around 87 while the mother's is 100. Also the mother's
# range from 17 to 29 years with mean of around 23 years old. Finally, note that 79% of mothers have a high school diploma.

# Before any model, let's look at the data. I will plot the children's IQ against the two continuous variables and use
# color for the mother's diploma. The lines are simple least-squares fits, one for each color:

using CairoMakie
using AlgebraOfGraphics
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))

diploma = :mom_hs => renamer(0 => "no", 1 => "yes") => "high school diploma"
iq =
    data(kidiq) *
    mapping(:mom_iq => "mother's IQ", :kid_score => "child's IQ"; color=diploma)
age =
    data(kidiq) *
    mapping(:mom_age => "mother's age (years)", :kid_score => "child's IQ"; color=diploma)
layers = visual(Scatter; alpha=0.4) + linear(; interval=nothing)

f = Figure()
grid = draw!(f[1, 1], iq * layers)
draw!(f[1, 2], age * layers)
legend!(f[2, 1:2], grid; orientation=:horizontal, titleposition=:left)
save(joinpath(@OUTPUT, "kidiq_data.svg"), f); # hide

# \figalt{Two scatter plots of the children's IQ, against the mother's IQ and against the mother's age, with one color and one least-squares line for each diploma group}{kidiq_data}
# \center{*Children's IQ against the mother's IQ and age*} \\

# The mother's IQ clearly matters. The children of mothers with a diploma tend to score higher, but these are also
# the mothers with higher IQ, so we need a model to separate the two. For the mother's age there is not much to see: the clouds
# are wide and the lines do not even agree on the direction. Also notice that in the left plot the lines have different slopes.
# The linear regression in this tutorial ignores that and uses the same slope for both groups.

# Now let's prepare the data matrix `X`. Besides centering the variables, I will also change the units of the mother's IQ and age. One IQ point
# or one year are very small differences between two mothers, so our units will be 15 IQ points (one standard deviation
# of an IQ test) and 5 years. This way a coefficient is the difference in the child's IQ for a difference between the mothers that is worth talking about:

predictors = ["mom_hs", "mom_iq", "mom_age"]
units = [1, 15, 5]
X = Matrix(kidiq[:, predictors]) ./ units'
X = X .- mean(X; dims=1)
y = kidiq[:, :kid_score];

# ## Prior Predictive Check

# Are these priors any good? We don't need to guess. We can simulate children's IQs using only the priors and see if they look reasonable. This is the
# **prior predictive check** from [4. **How to use Turing**](/pages/04_Turing/). We instantiate the model with `missing` in the place
# of `y`, so Turing does not see any data, and sample from the prior:

import FlexiChains.Makie as FM

prior_chain = sample(linreg(X, missing), Prior(), 1_000)
f = FM.pushforward_hist(
    prior_chain,
    @varname(y);
    nbins=100,
    axis=(;
        xlabel="child's IQ",
        ylabel="number of children",
        limits=(-50, 250, nothing, nothing),
    ),
)
save(joinpath(@OUTPUT, "prior_check.svg"), f); # hide

# \figalt{Histogram of the children's IQ simulated from the prior, with wide uncertainty bands, centered around 100}{prior_check}
# \center{*Prior predictive distribution. The line is the median of the simulated datasets and the bands contain 80% of them*} \\

# And 95% of the simulated children have an IQ between:

quantile(vec(prior_chain[@varname(y), stack = true]), [0.025, 0.975])

# This is wider than what we see in real life, and that is what we want from a weakly informative prior: the plausible values are all there, and
# impossible ones, such as a negative IQ, are rare. If most of our simulated children had an IQ of -300 or 800,
# we would go back and fix the priors.

# ## Sampling from the Posterior

# Now let us instantiate our model with the data:

model = linreg(X, y);

# And, finally, we will sample from the Turing model. We will be using the default `NUTS()` sampler with `1_000` samples, but
# now we will sample from 4 Markov chains using multiple threads `MCMCThreads()`:

chain = sample(model, NUTS(), MCMCThreads(), 1_000, 4);

# The `summarystats()` function, from `FlexiChains.jl`, summarizes the chains:

using FlexiChains
DataFrame(summarystats(chain))

# Before reading any estimate, we check if we can trust the Markov chains.
# All the `rhat` are below `1.01`, so the four chains agree with each other. The effective sample sizes `ess_bulk` and `ess_tail`
# are all above 1,000, so we have plenty of (almost) independent draws both for the center and for the tails
# of the posterior. The last thing to check is the divergent transitions. Turing warns you about them after sampling, and we can also count them:

sum(chain[:numerical_error])

# None. We can also see it with our own eyes in a trace plot. This is what healthy chains look like: "hairy caterpillars"
# in which you cannot tell one chain from the other:

f = FM.traceplot(chain; linewidth=1, layout=(3, 2), figure=(; size=(900, 700)))
save(joinpath(@OUTPUT, "trace.png"), f.figure; px_per_unit=2); # hide

# \figalt{Trace plots for the five parameters, in which the four chains overlap completely}{trace}
# \center{*Trace plot of the four Markov chains*} \\

# Now we can interpret the model. The error `σ` is a standard deviation of around 18 IQ points. So
# around 68% of the children should be within $\pm 18$ points of what the model expects for them, and around 95%
# within $\pm 36$ points. That is a lot: knowing these three things about the mother still leaves most of the
# variation between children unexplained.

# The intercept `α` is the expected IQ for an average child, since we have centered the independent variables: around 87 points. Our prior
# was centered on 100, so the data had no trouble in convincing the model of something else.

# The interesting part is the coefficients $\boldsymbol{\beta}$. To get the uncertainty around their
# estimates we use 95% credible intervals, which the `eti()` function (*e*qual-*t*ailed *i*nterval) from `PosteriorStats.jl`
# computes from the 2.5% and 97.5% quantiles of the posterior. Don't use the `q5` and `q95` columns from `summarystats()`
# for this, since they give you a 90% interval:

using PosteriorStats
DataFrame(eti(chain; prob=0.95, split_interval=true))

# And here are the same coefficients as a forest plot, with their names. The dots are the posterior medians, the thick lines are the
# 50% credible intervals and the thin lines are the 95% credible intervals:

f = FM.forestplot(
    chain,
    @varname(β);
    pool_chains=true,
    levels=(0.5, 0.95),
    axis=(; xlabel="difference in the child's IQ (points)"),
    figure=(; size=(700, 300)),
)
f.axis.yticks = (3:-1:1, ["diploma", "mother's IQ (+15)", "mother's age (+5 years)"])
vlines!(f.axis, 0; color=:gray, linestyle=:dash)
save(joinpath(@OUTPUT, "forest.svg"), f); # hide

# \figalt{Forest plot of the three coefficients: diploma and mother's IQ are positive, mother's age is around zero}{forest}
# \center{*Posterior medians with 50% and 95% credible intervals*} \\

# Each coefficient compares children whose mothers differ in one variable, but are equal in the other two:

# * `β[1]` -- `mom_hs`. Children of mothers with a high school diploma score on average around 5 points higher. The 95% credible interval goes from around 1 to 10 points: the difference is most likely positive, but it can be anything from negligible to quite large.
# * `β[2]` -- `mom_iq`. For every additional 15 points in the mother's IQ we expect around 8 additional points in the child's IQ, with a 95% credible interval from around 6.5 to 10. This is the association that we know best.
# * `β[3]` -- `mom_age`. For every additional 5 years in the mother's age the 95% credible interval goes from around -2 to 4 points, including zero. We cannot tell even the sign of this association.

# These are associations and not causal effects: the model knows nothing about *why* mothers with a diploma have
# children with higher scores.

# We can also put the fitted line back on top of the data. Let's take a mother with a diploma and average age and let only her IQ change.
# Every draw of the posterior gives one line, so for each IQ we have 4,000 expected values that we can summarize. We only have to remember
# to transform the new values in the same way as we did with the data:

iqs = range(70, 140; length=50)
α, β = chain[:α], chain[@varname(β), stack = true]   # β is iterations × chains × coefficients
x_hs = 1 - mean(kidiq.mom_hs)
fitted = [
    α .+ β[:, :, 1] .* x_hs .+ β[:, :, 2] .* (iq - mean(kidiq.mom_iq)) / 15 for iq in iqs
]

f = Figure()
ax = Axis(f[1, 1]; xlabel="mother's IQ", ylabel="child's IQ")
with_diploma = kidiq[kidiq.mom_hs .== 1, :]
scatter!(
    ax, with_diploma.mom_iq, with_diploma.kid_score; color=(:gray, 0.5), label="children"
)
band!(
    ax,
    iqs,
    quantile.(vec.(fitted), 0.025),
    quantile.(vec.(fitted), 0.975);
    alpha=0.5,
    label="95% interval",
)
lines!(ax, iqs, median.(fitted); label="posterior median")
axislegend(ax; position=:rb)
save(joinpath(@OUTPUT, "fitted_line.svg"), f); # hide

# \figalt{Scatter plot of child's IQ against mother's IQ with a rising fitted line and a narrow uncertainty band}{fitted_line}
# \center{*Expected IQ for children of mothers with a diploma and average age*} \\

# The band is narrow and the children are all over the place. These are two different uncertainties: we are quite sure about the **average** IQ
# of children with similar mothers (the band), but not at all about the IQ of one particular **child** (the dots). The latter
# is what $\sigma$ measures.

# ## Posterior Predictive Check

# Does our model describe the data well? The estimates cannot tell us, because they assume that the model is right.
# But we can do the same as we did with the prior, now with the posterior: ask the model to generate data.
# If the model is good, the generated (or *replicated*) datasets should look like the one that we have observed.

# We give to `predict()` the model with `missing` in the place of `y` and our chain:

y_rep = predict(linreg(X, missing), chain);

# This gives us 4,000 replicated datasets, one for each draw of the posterior, each one with 434 children.
# Let's compare their histograms with the histogram of the observed data:

f = FM.pushforward_hist(
    y_rep,
    @varname(y);
    observed=y,
    axis=(; xlabel="child's IQ", ylabel="number of children"),
)
save(joinpath(@OUTPUT, "posterior_check.svg"), f); # hide

# \figalt{Histogram of the observed children's IQ on top of the histogram predicted by the model; the observed one is skewed to the left}{posterior_check}
# \center{*Observed data (black) against the posterior predictive distribution (blue, bands contain 80% of the replicated datasets)*} \\

# The model gets the center and the spread right, but not the shape. The observed data are skewed to the left: there are more children
# a bit above 100, and more children with very low scores around 40, than the model generates. Our model, with its symmetric normal errors
# around the regression line, produces too little of that skew. If all you want is to compare the average scores
# of groups of children, you can probably live with that. If you want to predict the score of an individual child, especially a low one,
# you should look for a better likelihood.

# ## References

# Box, G. E. P. (1979). Robustness in the Strategy of Scientific Model Building. In R. L. Launer & G. N. Wilkinson (Eds.), Robustness in Statistics (pp. 201–236). Academic Press. https://doi.org/10.1016/B978-0-12-438150-6.50018-2
#
# Gelman, A., & Hill, J. (2007). Data analysis using regression and multilevel/hierarchical models. Cambridge university press.
