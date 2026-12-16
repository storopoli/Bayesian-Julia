# # Robust Bayesian Regression

# The next model keeps everything that we know from linear regression and changes a single piece: the likelihood. This is
# **robust regression**.

# A robust regression behaves exactly like a linear model: it makes a prediction simply by computing a weighted
# sum of the independent variables $\mathbf{X}$ by the estimated coefficients $\boldsymbol{\beta}$, plus an intercept
# $\alpha$. However, instead of using a Gaussian/normal likelihood function, it uses a **Student-$t$ likelihood function**.

# We use robust regression in the same context as linear regression: our dependent variable is continuous. But robust regression
# allows us to **better handle outliers** in our data.

# Before we dive in the nuts and bolts of robust regression let's remember the Gaussian/normal curve that has a bell shape
# (figure below). It does not have a "fat tail" (or sometimes known as "long tail"). In other words, observations
# far from the mean are extremely improbable. When we use this distribution as a likelihood function, an outlier
# (an observation quite far from what the model expects) is almost impossible, unless the model accommodates it. And the model has
# only two ways of doing so: it can "shift" the mean towards the outlier, changing the coefficients, or it can
# increase the standard deviation, making everything more uncertain. Either way a few observations can have a large influence on
# the whole inference.

# So we need a more "malleable" distribution as a likelihood function. A distribution that is more robust to outliers.
# A distribution similar to Normal but that has "fatter" (or "longer") tails to precisely contemplate observations very
# far from the average without having to "shift" the mean's position (or location). For that we have the Student-$t$ distribution.

# ## Comparison Between Normal vs Student-$t$

# Take a look at the tails in the comparison below. On the right we have the same two distributions, but with the **logarithm** of the density:

using CairoMakie
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))
using Distributions

f = Figure()
ax1 = Axis(f[1, 1]; xlabel=L"x", ylabel="density")
ax2 = Axis(f[1, 2]; xlabel=L"x", ylabel="log density")
for (dist, label) in ((Normal(0, 1), "Normal"), (TDist(2), "Student-t with ν = 2"))
    lines!(ax1, -6 .. 6, x -> pdf(dist, x); label)
    lines!(ax2, -6 .. 6, x -> logpdf(dist, x); label)
end
Legend(f[2, 1:2], ax1; orientation=:horizontal)
save(joinpath(@OUTPUT, "comparison_normal_student.svg"), f); # hide

# \figalt{Two panels with the density and the log density of a normal and of a Student-t. Away from the center the log density of the normal falls faster and faster, while the one of the Student-t flattens}{comparison_normal_student}
# \center{*Comparison between Normal and Student-$t$ Distributions*} \\

# The right side shows why one is robust and the other is not. Think of the slope of these curves as the force with which an observation pulls the mean
# towards itself. In the normal distribution the curve gets steeper and steeper: the farther away an observation is, the **harder** it pulls.
# In the Student-$t$ the curve flattens: from some point on, the farther away an observation is, the **weaker** it pulls. The model gives up on it.

# ## Bayesian Robust Regression

# The standard approach for modeling a continuous dependent variable is with a Gaussian/normal likelihood function.
# This implies that the model errors, the differences between the observed $\mathbf{y}$ and the predicted
# $\alpha + \mathbf{X} \cdot \boldsymbol{\beta}$, follow a normal distribution with standard deviation $\sigma$:

# $$
# \begin{aligned}
# \mathbf{y} &\sim \text{Normal}\left( \alpha + \mathbf{X} \cdot \boldsymbol{\beta}, \sigma \right) \\
# \alpha &\sim \text{Normal}(\mu_\alpha, \sigma_\alpha) \\
# \boldsymbol{\beta} &\sim \text{Normal}(\mu_{\boldsymbol{\beta}}, \sigma_{\boldsymbol{\beta}}) \\
# \sigma &\sim \text{Exponential}(\theta_\sigma)
# \end{aligned}
# $$

# From a Bayesian point of view, there is nothing special about the Gaussian/normal likelihood function.
# It is just a probabilistic distribution specified in a model. We can make the model more robust
# by using a Student-$t$ distribution as a likelihood function. This implies that the model errors
# do not follow a normal distribution, instead they follow a Student-$t$ distribution with scale $\sigma$:

# $$
# \begin{aligned}
# \mathbf{y} &\sim \text{Student-}t\left( \nu, \alpha + \mathbf{X} \cdot \boldsymbol{\beta}, \sigma \right) \\
# \alpha &\sim \text{Normal}(\mu_\alpha, \sigma_\alpha) \\
# \boldsymbol{\beta} &\sim \text{Normal}(\mu_{\boldsymbol{\beta}}, \sigma_{\boldsymbol{\beta}}) \\
# \sigma &\sim \text{Exponential}(\theta_\sigma) \\
# \nu &\sim \text{Log-Normal}(2, 1)
# \end{aligned}
# $$

# I always write the three parameters of the Student-$t$ in the same order: degrees of freedom, location (center) and scale.

# Here are some differences:

# 1. Student-$t$ likelihood function requires one additional parameter: $\nu$, degrees of freedom. These control how "fat" (or "long") the tails will be. With small values, like 2 or 3, outliers are expected. For values of $\nu > 20$ or so the Student-$t$ distribution becomes very similar to a normal distribution.
# 2. The scale $\sigma$ is no longer the standard deviation of the errors. The fat tails add to the spread, so the standard deviation is larger than $\sigma$ (and with $\nu \leq 2$ it is not even finite).
# 3. There is nothing special about $\nu$. It is just another parameter for the model to estimate. So just specify a prior on it. In this case, I am using a Log-Normal distribution, where 2 and 1 are the mean and standard deviation of the **logarithm** of $\nu$. The median of $\nu$ is $e^2 \approx 7.4$, and 95% of the prior probability is between 1 and 52. So this prior is open to both very fat tails and almost normal tails.

# Don't confuse this with using a Student-$t$ as a **prior** for the coefficients $\boldsymbol{\beta}$. You can do that too, but it
# only says that large coefficients are possible. What makes the regression robust to outliers is the Student-$t$ **likelihood**.

# Our goal is to instantiate a robust regression using the observed data ($\mathbf{y}$ and $\mathbf{X}$) and find the posterior
# distribution of our model's parameters of interest ($\alpha$, $\boldsymbol{\beta}$, $\sigma$ and $\nu$). This means to find the full posterior
# distribution of:

# $$ P(\boldsymbol{\theta} \mid \mathbf{y}) = P(\alpha, \boldsymbol{\beta}, \sigma, \nu \mid \mathbf{y}) $$

# This is easily accomplished with Turing. First, the linear regression with a normal likelihood, to have something to compare with:

using Turing
using LinearAlgebra: I
using Statistics: mean
using Random: seed!
seed!(123)
setprogress!(false) # hide

@model function linreg(X, y)
    #priors
    α ~ Normal(50, 25)
    β ~ filldist(Normal(0, 2), size(X, 2))
    σ ~ Exponential(20)

    #likelihood
    y ~ MvNormal(α .+ X * β, σ^2 * I)
end;

# And now the robust regression:

@model function robustreg(X, y)
    #priors
    α ~ Normal(50, 25)
    β ~ filldist(Normal(0, 2), size(X, 2))
    σ ~ Exponential(20)
    ν ~ LogNormal(2, 1)

    #likelihood
    y ~ arraydist(α .+ X * β .+ σ * TDist(ν))
end;

# Here I am specifying weakly informative priors. Priors have to make sense on the scale of the data, so a spoiler: in our example all the variables are
# percentages, from 0 to 100, and I will subtract the mean of each independent variable (this is called **centering**). After that, the intercept is the value
# of `y` that the model predicts for an average observation.

# * $\alpha \sim \text{Normal}(50, 25)$ -- A normal distribution with mean 50 and standard deviation 25. The average observation can be almost anywhere between 0 and 100.
# * $\boldsymbol{\beta} \sim \text{Normal}(0, 2)$ -- A coefficient of 1 means that one additional percentage point in the independent variable goes along with one additional percentage point in `y`. That would already be a strong association, so with a standard deviation of 2 we allow for a lot more than what we expect. Also the `filldist()` is a nice Turing's function which takes any univariate or multivariate distribution and returns another distribution that repeats the input distribution.
# * $\sigma \sim \text{Exponential}(20)$ -- A positive-only distribution with mean 20. Beware that `Distributions.jl` uses the mean and not the rate as the parameter of the exponential.
# * $\nu \sim \text{Log-Normal}(2, 1)$ -- Only in the robust regression, as explained above.

# Take special care with the prior for $\sigma$. If it is too tight, for example $\text{Exponential}(1)$, the model is not allowed to have large errors, and the only way to
# explain them is with a small $\nu$. You would conclude that the data have fat tails, when they were actually created by your prior.

# Turing's `arraydist()` function wraps an array of distributions returning a new distribution sampling from the individual
# distributions. `σ * TDist(ν)` is the distribution of the errors, and by adding it to each one of the predicted values with the broadcasting operator `.+`
# we have one Student-$t$ distribution for each observation, with location `α .+ X * β` and scale `σ`.

# ## Example - Duncan's Prestige

# For our example, I will use a famous dataset called `duncan` (Duncan, 1961), which is data from occupation's prestige with
# some well-known outliers.
# It has 45 observations and the following variables:

# * `profession`: name of the profession.
# * `type`: type of occupation. A qualitative variable:
#      * `prof` - professional or management.
#      * `wc` - white-collar.
#      * `bc` - blue-collar.
# * `income`: percentage of people in the occupation earning U\$ 3,500 or more per year in 1950 (more or less U\$ 36,000 in 2017).
# * `education`: percentage of people in the occupation who had a high school diploma in 1950 (which, being cynical, we can say is somewhat equivalent to a PhD degree in 2017).
# * `prestige`: percentage of respondents in a survey who rated the occupation as at least "good" with respect to prestige.

# Ok let's read our data with `CSV.jl` and output into a `DataFrame` from `DataFrames.jl`:

using CSV
using DataFrames

url = "https://raw.githubusercontent.com/storopoli/Bayesian-Julia/master/datasets/duncan.csv"
duncan = CSV.read(download(url), DataFrame)
describe(duncan)

# As you can see from the `describe()` output, on average around 48% of the respondents classified an occupation
# as at least "good" with respect to prestige. But `prestige` is very dispersed, it goes from 3% to 97%.
# Let's see how it relates to `income` and `education`. I am also highlighting some occupations that stand out from the crowd:

outliers = filter(:profession => in(["minister", "reporter", "conductor"]), duncan)
types = ("prof" => "professional", "wc" => "white-collar", "bc" => "blue-collar")

f = Figure()
for (i, predictor) in enumerate([:income, :education])
    panel = Axis(f[1, i]; xlabel="$predictor (%)", ylabel="prestige (%)")
    for (type, label) in types
        group = duncan[duncan.type .== type, :]
        scatter!(panel, group[:, predictor], group.prestige; label)
    end
    scatter!(
        panel,
        outliers[:, predictor],
        outliers.prestige;
        color=:transparent,
        strokewidth=2,
        markersize=18,
    )
    if predictor == :income
        text!(
            panel,
            outliers.income,
            outliers.prestige;
            text=outliers.profession,
            align=(:center, :bottom),
            offset=(0, 10),
        )
    end
    xlims!(panel, 0, 105)
end
Legend(f[2, 1:2], content(f[1, 1]); orientation=:horizontal)
save(joinpath(@OUTPUT, "duncan_data.svg"), f); # hide

# \figalt{Two scatter plots of prestige, against income and against education. Both show a positive association. The minister, the reporter and the conductor are circled, and in the income plot they are far from the other occupations}{duncan_data}
# \center{*Prestige of the 45 occupations against income and education. The same three occupations are circled in both plots*} \\

# Occupations with higher income and more education have more prestige, and the type of occupation goes along with both of them.
# Now look at the outliers. A minister has a lot of prestige for such a low income. The conductor is the opposite: a lot of
# income and not so much prestige. And the reporter has a lot less prestige than the other occupations with the same education.

# Now let's center our independent variables and instantiate our models with the data:

X = Matrix(select(duncan, [:income, :education]))
X = X .- mean(X; dims=1)
y = duncan.prestige
model_normal = linreg(X, y)
model_robust = robustreg(X, y);

# And, finally, we will sample from the Turing models. We will be using the default `NUTS()` sampler with `1_000` samples, with
# 4 Markov chains using multiple threads `MCMCThreads()`. First the linear regression:

using FlexiChains

chain_normal = sample(model_normal, NUTS(), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain_normal))

# And then the robust regression:

chain_robust = sample(model_robust, NUTS(), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain_robust))

# We had no problem with the Markov chains as all the `rhat` are below `1.01`, and both `ess_bulk` and `ess_tail` are above 1,000.
# The trace plots of the robust regression agree, with the four chains overlapping:

import FlexiChains.Makie as FM

f =
    FM.traceplot(chain_robust; layout=(3, 2), linewidth=1, figure=(; size=(700, 700))).figure
save(joinpath(@OUTPUT, "traceplot.png"), f; px_per_unit=2); # hide

# \figalt{Trace plots of the five parameters, with the four chains overlapping and without any trend. The one of ν has occasional spikes to very large values}{traceplot}
# \center{*Trace plots of the robust regression*} \\

# Now the 95% credible intervals of the robust regression:

using PosteriorStats

DataFrame(eti(chain_robust; prob=0.95, split_interval=true))

# * `α` -- the predicted prestige of an occupation with average income and average education is around 48%.
# * `β[1]` -- first column of `X`, `income`, has a 95% credible interval from around 0.4 to 0.95. So, comparing occupations with the same education, one additional percentage point of people earning U\$ 3,500 or more is associated with 0.4 to 0.95 additional percentage points of prestige.
# * `β[2]` -- second column of `X`, `education`, has a 95% credible interval from around 0.3 to 0.7. So, comparing occupations with the same income, one additional percentage point of people with a high school diploma is associated with 0.3 to 0.7 additional percentage points of prestige.
# * `σ` -- the scale of the errors is around 11. Roughly two thirds of the occupations should be less than 11 percentage points away from what the model expects.

# And what about `ν`? Its 95% credible interval goes from less than 2, which means very fat tails, to around 45, which is practically a normal distribution.
# So with only 45 observations our data **cannot tell** whether the errors have fat tails or not.

# By the way, the mean of `ν` in the summary table is misleading. Its distribution has a long tail to the right, so the mean is
# a lot higher than the median, which is the `q50` column.

# ### Did It Make a Difference?

# Let's compare the coefficients of the two regressions. I am also including a third one, a linear regression from which I have
# removed the minister:

not_minister = duncan.profession .!= "minister"
model_no_minister = linreg(X[not_minister, :], y[not_minister])
chain_no_minister = sample(model_no_minister, NUTS(), MCMCThreads(), 1_000, 4)

function coefficients(chain, model)
    draws = [vec(chain[@varname(β[j])]) for j in 1:2]
    return DataFrame(;
        model=model,
        predictor=["income", "education"],
        lower=quantile.(draws, 0.025),
        median=median.(draws),
        upper=quantile.(draws, 0.975),
    )
end

vcat(
    coefficients(chain_normal, "Normal"),
    coefficients(chain_robust, "Student-t"),
    coefficients(chain_no_minister, "Normal, no minister"),
)

# The robust regression gives a bit more weight to `income` and a bit less to `education` than the linear regression.
# And this is where the linear regression also goes if we delete the minister. So the robust regression pays less attention to the minister,
# but without us having to delete anyone.

# However, these differences are small when compared with the width of the intervals. Our conclusions would be the same
# with either model, so **for this dataset the Student-$t$ likelihood is not essential**. Think of it as cheap insurance: it costs one
# additional parameter and, if there is nothing wrong with the data, the results barely change.

# So when do we need the insurance?

# ### A Real Outlier

# Let's suppose that whoever typed the data made a mistake, and added a zero to the prestige of the minister. Instead of 87 we
# have 870. (An impossible value like this is easy to spot, and we should just fix it. But not all the mistakes are so obvious.)

y_typo = copy(y)
y_typo[duncan.profession .== "minister"] .= 870

chain_normal_typo = sample(linreg(X, y_typo), NUTS(), MCMCThreads(), 1_000, 4)
chain_robust_typo = sample(robustreg(X, y_typo), NUTS(), MCMCThreads(), 1_000, 4);

# If Turing warns you about a single divergent transition in these fits, it is the same harmless first-draw effect that I explained in
# [9. **Bayesian Regression with Count Data**](/pages/09_count_reg/).

# We now have two models and two versions of the data. Let's compare the coefficients:

using AlgebraOfGraphics

original = vcat(
    coefficients(chain_normal, "Normal"), coefficients(chain_robust, "Student-t")
)
typo = vcat(
    coefficients(chain_normal_typo, "Normal"), coefficients(chain_robust_typo, "Student-t")
)
original.dataset .= "original data"
typo.dataset .= "one typo"

plt =
    data(vcat(original, typo)) *
    mapping(; col=:dataset => presorted, color=:model, dodge_y=:model)
intervals =
    mapping(:predictor => presorted => "", :lower, :upper) * visual(Rangebars; direction=:x)
medians = mapping(:median, :predictor => presorted => "") * visual(Scatter; markersize=14)
no_association = mapping([0]) * visual(VLines; color=:gray, linestyle=:dash)
fg = draw(
    plt * (intervals + medians) + no_association,
    scales(; DodgeY=(; width=0.4));
    axis=(; xlabel="coefficient"),
    legend=(; position=:bottom),
)
save(joinpath(@OUTPUT, "coefficients.svg"), fg); # hide

# \figalt{Intervals of the coefficients of income and education in two panels. With the original data the two models agree. With the typo, the normal model has huge intervals and a negative coefficient for income, and the Student-t model is close to where it was}{coefficients}
# \center{*Posterior median and 95% credible interval of the coefficients*} \\

# With the original data the two models agree. With a single typo, the linear regression falls apart: the estimate for `income` becomes **negative**,
# the one of `education` is much larger than before, and the uncertainty is huge. In the robust regression the coefficients move just a little,
# and they stay inside the intervals that we had with the original data.

# We can also see it in the regression lines. They show the prestige that each model predicts (the center of its likelihood) for different values of `income`, for an occupation with average `education`.
# As our variables are centered, the term of `education` is zero:

income_grid = 0:5:100

function regression_line(chain)
    α = vec(chain[@varname(α)])
    β = vec(chain[@varname(β[1])])
    return [α .+ β .* (income - mean(duncan.income)) for income in income_grid]
end

f = Figure()
panels = (
    ("original data", y, chain_normal, chain_robust),
    ("one typo", y_typo, chain_normal_typo, chain_robust_typo),
)
for (i, (title, prestige, normal, robust)) in enumerate(panels)
    panel = Axis(f[1, i]; title, xlabel="income (%)", ylabel="prestige (%)")
    ylims!(panel, -50, 200)
    scatter!(panel, duncan.income, prestige; color=:gray)
    for (chain, label) in ((normal, "Normal"), (robust, "Student-t"))
        draws = regression_line(chain)
        lower = quantile.(draws, 0.025)
        upper = quantile.(draws, 0.975)
        band!(panel, income_grid, lower, upper; alpha=0.3, label)
        lines!(panel, income_grid, median.(draws); label)
    end
end
Legend(f[2, 1:2], content(f[1, 1]); orientation=:horizontal, merge=true)
save(joinpath(@OUTPUT, "regression_lines.svg"), f); # hide

# \figalt{Regression lines of prestige on income in two panels. With the original data both lines go up and are almost the same. With the typo the line of the normal model goes down, with a very wide band, and the line of the Student-t still goes up through the points}{regression_lines}
# \center{*Predicted prestige for an occupation with average education: posterior median and 95% credible interval. The typo is way above the limits of the right panel*} \\

# And how does the robust regression do it? Look at the posterior of `ν`:

posteriors_ν = (
    (chain_robust, "posterior, original data"), (chain_robust_typo, "posterior, one typo")
)

f = Figure()
ax = Axis(f[1, 1]; xlabel="ν (degrees of freedom)", ylabel="density")
lines!(ax, 0.01 .. 40, LogNormal(2, 1); color=:gray, linestyle=:dash, label="prior")
for (chain, label) in posteriors_ν
    ν = vec(chain[@varname(ν)])
    stephist!(ax, ν; bins=0:0.5:500, normalization=:pdf, label)
end
limits!(ax, 0, 40, 0, nothing)
axislegend(ax)
save(joinpath(@OUTPUT, "nu.svg"), f); # hide

# \figalt{Prior and two posteriors of the degrees of freedom. With the original data the posterior is wide and similar to the prior. With the typo it is concentrated between 1 and 3}{nu}
# \center{*Prior and posterior of the degrees of freedom*} \\

# With the original data the posterior is similar to the prior: the data have little to say about the tails.
# With the typo, the posterior goes straight to values below 3. The model learned **by itself** that it needs very fat tails,
# and we did not have to tell it which observation was the outlier, or that there was one.

# ## Posterior Predictive Check

# To finish, let's check if our models can simulate data similar to the original data. We instantiate the models with `missing` in place of `y`, and
# `predict()` simulates new `prestige` values for the 45 occupations, for each one of the posterior draws:

rep_normal = predict(linreg(X, missing), chain_normal)
rep_robust = predict(robustreg(X, missing), chain_robust);

# Since the Student-$t$ can simulate values that are really far away, a histogram is not a good idea. Instead I will use the cumulative distribution,
# which tells us the proportion of occupations with a prestige less than or equal to each value. Each thin line is one simulated dataset:

f = Figure()
for (i, (title, y_rep)) in enumerate((("Normal", rep_normal), ("Student-t", rep_robust)))
    panel = Axis(f[1, i]; title, xlabel="prestige (%)", ylabel="proportion of occupations")
    y_sim = y_rep[@varname(y), stack = true] # iterations × chains × occupations
    for iteration in 20:20:1_000
        ecdfplot!(
            panel,
            y_sim[iteration, 1, :];
            color=(:steelblue, 0.3),
            linewidth=1,
            label="simulated datasets",
        )
    end
    ecdfplot!(panel, y; color=:black, label="observed data")
    limits!(panel, -50, 150, 0, 1)
end
Legend(f[2, 1:2], content(f[1, 1]); orientation=:horizontal, merge=true)
save(joinpath(@OUTPUT, "posterior_predictive.svg"), f); # hide

# \figalt{Cumulative distributions of prestige in two panels, one for each likelihood. In both, the line of the observed data is inside the bundle of 50 lines of simulated datasets, but some simulated values are below 0 or above 100}{posterior_predictive}
# \center{*Posterior predictive check: 50 simulated datasets from each model against the observed data*} \\

# In both models the observed data are mostly inside the bundle of simulated datasets, so both describe the distribution of prestige reasonably well.
# Both also share a defect: they simulate occupations with prestige below 0% or above 100%, which is impossible. Neither
# likelihood knows that our dependent variable is a percentage.

# A figure like this one cannot tell us which of the two models predicts better. For that we need the tools of the next
# tutorial, [11. **Model Comparison**](/pages/11_model_comparison/).

# ## References

# Duncan, O. D. (1961). A socioeconomic index for all occupations. In A. J. Reiss (Ed.), Occupations and Social Status. Free Press.
