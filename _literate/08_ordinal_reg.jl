# # Bayesian Ordinal Regression

# Leaving the universe of linear models, we start to venture into generalized linear models (GLM). The second is
# **ordinal regression**.

# An ordinal regression starts exactly like a linear model: it computes a weighted
# sum of the independent variables $\mathbf{X}$ by the estimated coefficients $\boldsymbol{\beta}$,
# but now we have not only one intercept but several intercepts $\alpha_k$.

# We use ordinal regression when our dependent variable is ordinal.
# That means it has different values that have a **"natural order"**.
# Most important, the distance between values does not need to be the same.
# For example, imagine a pain score scale that goes from 1 to 10.
# The distance between 1 and 2 may be different from the distance between 9 and 10.
# Another example is opinion polls with their ubiquitous disagree-agree range
# of plausible values.
# These are also known as Likert scale variables.
# The distance between "disagree" and "not agree or disagree" may be different
# from the distance between "agree" and "strongly agree".

# If we use linear regression on such a variable, we are assuming that the distances between
# neighboring values are all the same.
# This is what we call the "metric" assumption,
# also called the equidistant assumption.
# An ordinal dependent variable gives us no guarantee that this holds, and most of the time it doesn't.
# Thus, we cannot blindly employ linear regression here.

# ## How to deal with an Ordered Discrete Dependent Variable?

# So, how do we deal with ordered discrete responses in our dependent variable?
# This is similar to the previous [logistic regression](/pages/07_logistic_reg/) approach.
# We do not model the values of the dependent variable, we model their **probabilities**, after a **non-linear transformation**.

# ### Cumulative Distribution Function (CDF)

# In the case of **ordinal regression**, we first need to work with **cumulative** probabilities.
# We need the **cumulative distribution function** (CDF) of our dependent variable:

# $$P(Y \leq k) = \sum^k_{i=1} P(Y = i)$$

# The **CDF never decreases** and gives the **probability of our random variable $Y$ taking values less than or equal to a certain value**.
# In our case, the discrete ordinal case, the values can be represented as positive integers ranging from $1$ to $K$, the number of possible values.
# For instance, a 6-categorical ordered response variable will have $K = 6$ possible values, and all their CDFs will lie between 0 and 1.
# Furthermore, the last one is always 1, $P(Y \leq K) = 1$, since it is the total probability of the variable taking any of the possible values, i.e. 100%.

# ### Log-cumulative-odds

# That is still not enough. A probability is stuck between 0 and 1, and we want to add effects freely. So we need to apply the **logit function to the CDF**:

# $$\mathrm{logit}(x) = \mathrm{logistic}^{-1}(x) = \ln\left(\frac{x}{1 -x}\right)$$

# where $\ln$ is the natural logarithm function.

# The logit is the **inverse of the logistic transformation**,
# it takes as an input any number between 0 and 1
# (where a probability is the perfect candidate) and outputs a real number,
# which we call the **log-odds**.

# Since we are taking the log-odds of the CDF, we can call this complete transformation as
# **log-odds of the CDF**, or **log-cumulative-odds**.

# ### $K-1$ Intercepts

# Now, the next question is: what do we do with the log-cumulative-odds?

# **We need the log-cumulative-odds because it allows us to construct different intercepts for the possible values of our ordinal dependent variable**.
# We create a unique intercept $\alpha_k$ for each possible outcome $k$, which is the log-cumulative-odds of that outcome:

# $$\alpha_k = \mathrm{logit}\left(P(Y \leq k)\right)$$

# Notice that the highest possible value of $Y$ always has a cumulative probability of 1, and the log-odds grow without limit as $p$ gets closer to 1:

# $$\lim_{p \to 1} \ln \frac{p}{1-p} = \infty$$

# There is nothing to estimate there. Thus, we only need $K-1$ intercepts for the $K$ possible values of our dependent variable.
# These are known as **cut points**. Since cumulative probabilities never decrease, the cut points are always ordered:
# $\alpha_1 < \alpha_2 < \dots < \alpha_{K-1}$.

# Nothing forces the cut points to be equally spaced.
# This is what allows us to **drop the equidistant assumption**.

# To go back from the cut points to the probability of each value we make the same trip in reverse.
# First, we convert the **log-cumulative-odds back to a cumulative probability**.
# This is done by undoing the logit transformation and applying the logistic function:

# $$P(Y \leq k) = \mathrm{logistic}(\alpha_k) = \frac{1}{1 + e^{-\alpha_k}}$$

# Then, finally, we remove the **"cumulative" from "cumulative probability"** by
# **subtracting from each cumulative probability the cumulative probability of the previous value**:

# $$P(Y=k) = P(Y \leq k) - P(Y \leq k-1)$$

# with $P(Y \leq 0) = 0$ and $P(Y \leq K) = 1$.

# Let me show you an example with some synthetic data.

using CairoMakie
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))
using Distributions
using StatsFuns: logit, logistic

# Here we have a discrete variable `x` with 6 possible ordered values as response.
# The values range from 1 to 6 having probability, respectively:
# 10%, 15%, 33%, 25%, 10%, and 7%;
# represented with the `probs` vector.
# The underlying distribution is represented by a
# `Distributions.Categorical` distribution (the package name is there because Makie also has a `Categorical`),
# which takes a vector of probabilities as parameters (`probs`).

# For each value we are calculating:

# 1. **P**robability **M**ass **F**unction with the `pdf` function
# 2. **C**umulative **D**istribution **F**unction with the `cdf` function
# 3. **Log-cumulative-odds** with the `logit` transformation of the CDF, for all values except the last one

probs = [0.10, 0.15, 0.33, 0.25, 0.10, 0.07]
example = Distributions.Categorical(probs)
cumulative = cdf.(example, 1:6)
α = logit.(cumulative[1:5])

f = Figure(; size=(900, 300))
barplot(
    f[1, 1], 1:6, pdf.(example, 1:6); axis=(; xlabel="k", ylabel="P(Y = k)", xticks=1:6)
)
scatterlines(f[1, 2], 1:6, cumulative; axis=(; xlabel="k", ylabel="P(Y ≤ k)", xticks=1:6))
scatterlines(
    f[1, 3], 1:5, α; axis=(; xlabel="k", ylabel="log-cumulative-odds (αₖ)", xticks=1:6)
)
f
save(joinpath(@OUTPUT, "logodds.svg"), f); # hide

# \figalt{Three plots of the same ordinal variable: bars with the probability of each of the 6 values, the cumulative probability rising to 1, and the 5 log-cumulative-odds at unequal distances}{logodds}
# \center{*The same ordinal variable as probabilities (left), CDF (center) and log-cumulative-odds (right)*} \\

# As we can see, we have $K-1$ (in our case $6-1=5$) cut points in log-cumulative-odds.
# The spacing between them is not the same, it varies. A model that treats $Y$ as a number
# would not allow that.

# ## Adding Coefficients $\boldsymbol{\beta}$

# Ok, the $K-1$ intercepts $\boldsymbol{\alpha}$ are done.
# Now let's add coefficients to act as covariate effects in our ordinal regression model.

# We transformed everything into log-odds scale so that we can combine effects
# (coefficients multiplying a covariate) and basal rates (intercepts).
# For each observation $i$ and each cut point $k \in \{1, \dots, K-1\}$, we calculate:

# $$\phi_{i,k} = \alpha_k - \mathbf{x}_i \cdot \boldsymbol{\beta} = \alpha_k - (\beta_1 x_{i,1} + \beta_2 x_{i,2} + \dots)$$

# where $\alpha_k$ is the $k$th cut point, $\mathbf{x}_i$ is the row of the data matrix $\mathbf{X}$ with the covariates of observation $i$,
# and $\boldsymbol{\beta}$ is the vector of coefficients.
# Finally, $\phi_{i,k}$ is the log-cumulative-odds of $Y_i \leq k$ once we take the covariates into account.

# **Why the minus sign?** The cut points are about $Y \leq k$, i.e. about *low* values of $Y$.
# By subtracting, a positive $\beta$ makes low values less probable and **moves probability to the higher values**.
# So a positive coefficient means a positive association, as we are used to.

# The same $\mathbf{x}_i \cdot \boldsymbol{\beta}$ is subtracted from all cut points. So they never get out of order.

# ### The Cut Points Slice a Logistic Distribution

# There is a nice way of seeing all of this. Imagine that behind our ordinal $Y$ there is a continuous score that we cannot observe.
# It follows a logistic distribution centered on $\eta = \mathbf{x}_i \cdot \boldsymbol{\beta}$.
# The cut points slice this distribution, and the area of each slice is the probability of each value of $Y$.

# Let's do it with the cut points from our example. On the left we have $\eta = 0$, and
# on the right the covariates moved the distribution to $\eta = 1$:

edges = [-7; α; 8]
colors = cgrad(:viridis, 6; categorical=true)
f = Figure(; size=(800, 350))
for (i, η) in enumerate([0, 1])
    panel = Axis(f[1, i]; title="η = $η", xlabel="unobserved score", ylabel="density")
    for k in 1:6
        score = range(edges[k], edges[k + 1]; length=100)
        band!(panel, score, 0, pdf.(Logistic(η), score); color=colors[k], label="Y = $k")
    end
    vlines!(panel, α; color=:black, linestyle=:dash)
    i == 2 && Legend(f[1, 3], panel)
end
f
save(joinpath(@OUTPUT, "cutpoints.svg"), f); # hide

# \figalt{Two logistic densities, centered on 0 and on 1, sliced into 6 colored areas by the same 5 dashed lines: on the right one the areas of the high values are bigger}{cutpoints}
# \center{*The dashed lines are the cut points and the area of each color is the probability of each value of $Y$*} \\

# The cut points stay where they are. It is the distribution that moves to the right, and all the probabilities change at the same time:
# the areas of the low values shrink and the areas of the high values grow.

# ### How to Interpret Coefficient $\boldsymbol{\beta}$?

# Now, suppose we have found our values for $\boldsymbol{\beta}$.
# **How would we interpret them?**

# In the [logistic regression tutorial](/pages/07_logistic_reg/) we saw that $e^\beta$ is an odds ratio.
# Here it is the same, but for **cumulative** odds. If we flip the sign of $\phi_k$ we get the log-odds of $Y$ being **above** $k$:

# $$\ln \frac{P(Y > k)}{P(Y \leq k)} = \mathbf{x} \cdot \boldsymbol{\beta} - \alpha_k$$

# So if we increase $x_1$ by one unit, and keep everything else fixed, the odds of $Y$ being above $k$ are multiplied by $e^{\beta_1}$.

# Look carefully: there is no $k$ in $e^{\beta_1}$. The odds ratio is the same for all cut points. It doesn't matter if we
# are asking about $Y > 1$ or $Y > 5$. This is called the **proportional odds assumption**, and it is what allows us
# to use a single coefficient for each covariate. It is an assumption, so it can be wrong, and we should check it against the data.

# Any positive value of $\beta$ means that there exists a positive association between $x$ and $y$, while any negative values indicate a negative association between $x$ and $y$.
# A value close to 0 means that, in this model, a one-unit change in $x$ barely changes the odds.

# ## Likelihood

# We have almost everything we need for our ordinal regression.
# We are only missing a final touch.
# If we apply the logistic function to the $\phi_{i,k}$ we get $K-1$ cumulative probabilities.
# By subtracting each one from the next we get $K$ probabilities, one for each possible value, and these do sum to 1.

# We need a **likelihood that can handle a vector of probabilities and outputs a single
# discrete value**.
# The **categorical distribution is the perfect candidate**.

# ## Bayesian Ordinal Regression

# Now we have all the components for our Bayesian ordinal regression specification:

# $$
# \begin{aligned}
# y_i &\sim \text{Categorical}(\mathbf{p}_i) \\
# p_{i,1} &= \text{Logistic}(\phi_{i,1}) \\
# p_{i,k} &= \text{Logistic}(\phi_{i,k}) - \text{Logistic}(\phi_{i,k-1}) \quad \text{for} \quad 1 < k < K \\
# p_{i,K} &= 1 - \text{Logistic}(\phi_{i,K-1}) \\
# \phi_{i,k} &= \alpha_k - \mathbf{x}_i \cdot \boldsymbol{\beta} \\
# \alpha_k &\sim \text{Normal}(\mu_\alpha, \sigma_\alpha) \quad \text{with} \quad \alpha_1 < \alpha_2 < \dots < \alpha_{K-1} \\
# \boldsymbol{\beta} &\sim \text{Student-}t(\nu_{\boldsymbol{\beta}}, \mu_{\boldsymbol{\beta}}, \sigma_{\boldsymbol{\beta}})
# \end{aligned}
# $$

# where:

# * $y_i$ -- ordered discrete dependent variable of observation $i$.
# * $\mathbf{p}_i$ -- probability vector of length $K$.
# * $K$ -- number of possible values $y_i$ can take, i.e. number of ordered discrete values.
# * $\phi_{i,k}$ -- log-cumulative-odds, i.e. cut points considering the covariates effect.
# * $\alpha_k$ -- cut points: intercepts in log-cumulative-odds for each $k \in \{1, \dots, K-1\}$. Their prior is a normal with mean $\mu_\alpha$ and standard deviation $\sigma_\alpha$, restricted to ordered values.
# * $\mathbf{x}_i$ -- covariates of observation $i$, i.e. the $i$th row of the data matrix $\mathbf{X}$.
# * $\boldsymbol{\beta}$ -- coefficient vector of the same length as the number of columns in $\mathbf{X}$. Its prior is a Student-$t$ with $\nu_{\boldsymbol{\beta}}$ degrees of freedom, location $\mu_{\boldsymbol{\beta}}$ and scale $\sigma_{\boldsymbol{\beta}}$.
# * $\text{Logistic}$ -- logistic function.

# What remains is to specify the model parameters' prior distributions:

# * Prior Distribution of $\boldsymbol{\alpha}$ -- Knowledge we possess regarding the model's intercepts.
# * Prior Distribution of $\boldsymbol{\beta}$  -- Knowledge we possess regarding the model's independent variables' coefficients.

# Our goal is to instantiate an ordinal regression with the observed data ($\mathbf{y}$ and $\mathbf{X}$) and find the posterior
# distribution of our model's parameters of interest ($\boldsymbol{\alpha}$ and $\boldsymbol{\beta}$). This means to find the full posterior
# distribution of:

# $$ P(\boldsymbol{\theta} \mid \mathbf{y}) = P(\boldsymbol{\alpha}, \boldsymbol{\beta} \mid \mathbf{y}) $$

# Note that contrary to the linear regression, which used a Gaussian/normal likelihood function, we don't have an error
# parameter $\sigma$ in our ordinal regression. This is due to the Categorical distribution not having
# a "scale" parameter such as the $\sigma$ parameter in the Gaussian/normal distribution.

# This is easily accomplished with Turing:

using Turing
using Bijectors: ordered
using Random: seed!
seed!(123)
setprogress!(false) # hide

@model function ordreg(X, y; ncateg=maximum(y))
    #priors
    cutpoints ~ ordered(filldist(Normal(0, 2.5), ncateg - 1))
    β ~ filldist(TDist(3), size(X, 2))
    odds_ratio := exp.(β)

    #likelihood
    y ~ arraydist(OrderedLogistic.(X * β, Ref(cutpoints)))
end;

# First, let's deal with the new stuff in our model: the **`ordered` function from `Bijectors.jl`**.
# As I've said in the [4. **How to use Turing**](/pages/04_Turing/),
# Turing has a rich ecosystem of packages.
# Bijectors implements a set of functions for transforming constrained random variables
# (e.g. simplexes, intervals) to Euclidean space.
# Here we are defining `cutpoints` as a vector of `ncateg - 1` normal distributions
# with mean 0 and standard deviation 2.5, and `ordered` restricts it to ordered vectors,
# such that $\alpha_1 < \alpha_2 < \dots < \alpha_{K-1}$.
# Remember that we only need $K-1$ cut points for our $K$ possible values.

# As before, we are giving $\boldsymbol{\beta}$ a weakly informative prior of a
# Student-$t$ distribution with degrees of freedom $\nu = 3$, centered on 0 and with scale 1.
# Both priors are on the log-odds scale. There, a change of 1 is already big and a cut point of
# -5 or 5 means a probability of almost 0 or almost 1, so these priors cover with ease all reasonable values.
# The `filldist()` is a nice Turing's function which takes any univariate or multivariate distribution and returns another distribution that repeats the input distribution.

# Finally, in the likelihood,
# Turing's `OrderedLogistic(η, cutpoints)` does all the work of our equations above: it subtracts `η` from the cut points, applies the logistic function
# and turns the cumulative probabilities into the probabilities of each value.
# We broadcast it over the linear predictor `X * β`. The `Ref()` tells Julia to use the whole `cutpoints` vector for every observation
# instead of also broadcasting over it.
# And `arraydist()` wraps an array of distributions returning a new distribution sampling from the individual
# distributions.

# The `odds_ratio := exp.(β)` tells Turing to also save this quantity for every draw, as in the [logistic regression tutorial](/pages/07_logistic_reg/).

# ## Example - Esoph

# For our example, I will use a famous dataset called `esoph` (Breslow & Day, 1980),
# which is data from a case-control study of (o)esophageal cancer in Ille-et-Vilaine, France.
# It has records for 88 age/alcohol/tobacco combinations:

# * `agegp`: Age group
#    * `1`:  25-34 years
#    * `2`:  35-44 years
#    * `3`:  45-54 years
#    * `4`:  55-64 years
#    * `5`:  65-74 years
#    * `6`:  75+ years
# * `alcgp`: Alcohol consumption
#    * `1`:  0-39 g/day
#    * `2`: 40-79 g/day
#    * `3`: 80-119 g/day
#    * `4`: 120+ g/day
# * `tobgp`: Tobacco consumption
#    * `1`: 0-9 g/day
#    * `2`: 10-19 g/day
#    * `3`: 20-29 g/day
#    * `4`: 30+ g/day
# * `ncases`: Number of cases (people with cancer)
# * `ncontrols`: Number of controls (people without cancer)

# Our question is: **are age and alcohol consumption associated with tobacco consumption?**

# Ok let's read our data with `CSV.jl` and output into a `DataFrame` from `DataFrames.jl`:
using DataFrames
using CSV

url = "https://raw.githubusercontent.com/storopoli/Bayesian-Julia/master/datasets/esoph.csv"
esoph = CSV.read(download(url), DataFrame)
first(esoph, 5)

# Be careful here. A row is not a person, it is a combination of age, alcohol and tobacco with `ncases + ncontrols` people in it.
# The first row alone has 40 people. If we gave these 88 rows to our model, 40 people would count the same as a single one.
# So let's repeat each row as many times as there are people in it:

rows = reduce(vcat, fill.(1:nrow(esoph), esoph.ncases .+ esoph.ncontrols))
people = esoph[rows, [:agegp, :alcgp, :tobgp]]
nrow(people)

# Now we have 975 rows, one for each person.

# \note{In a case-control study the researchers choose how many people with and without cancer they want.
# Here 200 out of 975 people have cancer, far more than in the general population.
# So don't take the results below as estimates for the population of Ille-et-Vilaine. I am using this data only to illustrate a regression with an ordinal outcome.
# (In case you are wondering, fitting our model only to the 775 controls gives almost the same result for alcohol.)}

# Next, we tell Julia the order of the groups, with `CategoricalArrays.jl`:

using CategoricalArrays

age_groups = ["25-34", "35-44", "45-54", "55-64", "65-74", "75+"]
alcohol_groups = ["0-39g/day", "40-79", "80-119", "120+"]
tobacco_groups = ["0-9g/day", "10-19", "20-29", "30+"]

people.agegp = categorical(people.agegp; levels=age_groups)
people.alcgp = categorical(people.alcgp; levels=alcohol_groups)
people.tobgp = categorical(people.tobgp; levels=tobacco_groups);

# Before modeling, let's look at the data. For each group of alcohol and age, which share of the people is in each tobacco group?

using AlgebraOfGraphics

function tobacco_shares(predictor)
    counts = combine(groupby(people, [predictor, :tobgp]), nrow => :n)
    return transform(groupby(counts, predictor), :n => (n -> n ./ sum(n)) => :share)
end

f = Figure(; size=(900, 400))
palette = scales(; Color=(; palette=from_continuous(:viridis)))
for (i, (predictor, xlabel)) in
    enumerate([:alcgp => "alcohol (g/day)", :agegp => "age (years)"])
    bars =
        data(tobacco_shares(predictor)) *
        mapping(
            predictor => xlabel, :share; color=:tobgp => "tobacco (g/day)", stack=:tobgp
        ) *
        visual(BarPlot)
    grid = draw!(f[1, i], bars, palette)
    i == 2 && legend!(f[1, 3], grid)
end
f
save(joinpath(@OUTPUT, "esoph_data.svg"), f); # hide

# \figalt{Stacked bars with the share of each tobacco group: the share of the lowest tobacco group falls as alcohol consumption increases and has no clear trend with age}{esoph_data}
# \center{*Share of people in each tobacco group by alcohol and age groups*} \\

# The more people drink, the more they smoke: the share of the lowest tobacco group goes down from one alcohol group to the next.
# For age there is no clear trend.

# Now let's instantiate our model with the data.
# `levelcode` converts the groups into integers. For the predictors I subtract 1, so that 0 is the first group.
# This way the cut points are about people that do exist in our data: 25-34 years old that drink 0-39 g/day.

X = [levelcode.(people.agegp) levelcode.(people.alcgp)] .- 1
y = levelcode.(people.tobgp)
model = ordreg(X, y);

# Notice that we are now making an assumption about our predictors: each step, from one age or alcohol group to the next, has the same effect.
# Yes, it is the equidistant assumption again, but now for the independent variables. It keeps our example simple, and we will check it at the end.

# And, finally, we will sample from the Turing model. We will be using the default `NUTS()` sampler with `1_000` samples, with
# 4 Markov chains using multiple threads `MCMCThreads()`:

using FlexiChains
chain = sample(model, NUTS(), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain))

# We had no problem with the Markov chains: all the `rhat` are below `1.01`, and both `ess_bulk` and `ess_tail` are around 2,000 or more for
# every parameter. Let's also count the divergent transitions, the ones where the Hamiltonian simulation went wrong:

sum(chain[:numerical_error])

# When you run this code, Turing will warn you about it. Here it is a single one out of 4,000 draws, the very first of one of the chains,
# when NUTS has just finished tuning its step size. With everything else in order, this is nothing to worry about: if you ask for smaller steps with `NUTS(0.9)` it goes away, and the estimates do not change.
# If you find many of them, then you should worry.

# And in the trace plot all chains overlap and wander around the same values:

import FlexiChains.Makie as FM

f = FM.traceplot(
    chain, [@varname(cutpoints), @varname(β)]; figure=(; size=(700, 1_100)), linewidth=1
)
save(joinpath(@OUTPUT, "esoph_trace.png"), f; px_per_unit=2); # hide

# \figalt{Trace plots of the three cut points and the two coefficients: the four chains overlap completely}{esoph_trace}
# \center{*Trace plot of the 4 Markov chains*} \\

# ## Interpreting the Results

# As in the [logistic regression tutorial](/pages/07_logistic_reg/), we do all the transformations draw by draw, and only then we summarize.
# So let's organize the draws from the 4 chains into matrices with 4,000 rows, and create a function that returns the median and
# the 95% credible interval:

cutpoints = reshape(Array(chain[@varname(cutpoints), stack = true]), :, 3)
β = reshape(Array(chain[@varname(β), stack = true]), :, 2)

function interval(draws)
    lower, median, upper = quantile(draws, [0.025, 0.5, 0.975])
    return (; median, lower, upper)
end;

# ### Cut Points

# The cut points are log-cumulative-odds for a person with zero in all predictors. The logistic function
# turns them into cumulative probabilities:

cumulative_probs = DataFrame(interval.(eachcol(logistic.(cutpoints))))
insertcols!(
    cumulative_probs, 1, :tobacco => ["≤ 0-9 g/day", "≤ 10-19 g/day", "≤ 20-29 g/day"]
)

# So among the 25-34 years old that drink 0-39 g/day, we expect around 58% of them in the lowest tobacco group,
# around 81% in the first two groups and around 93% in the first three. The remaining 7% are in the highest tobacco group.

# ### Coefficients

# For the coefficients we want the cumulative odds ratios $e^\beta$, which our model already calculated for every draw:

using PosteriorStats
DataFrame(eti(chain[[@varname(odds_ratio)]]; prob=0.95, split_interval=true))

#-

f = FM.forestplot(
    chain,
    @varname(odds_ratio);
    pool_chains=true,
    levels=(0.5, 0.95),
    axis=(; xlabel="cumulative odds ratio (log scale)", xscale=log10, xticks=0.8:0.2:1.6),
    figure=(; size=(700, 220)),
)
f.axis.yticks = (2:-1:1, ["age (+1 group)", "alcohol (+1 group)"])
vlines!(f.axis, 1; color=:gray, linestyle=:dash)
f
save(joinpath(@OUTPUT, "esoph_odds_ratios.svg"), f); # hide

# \figalt{Forest plot of the cumulative odds ratios: age crosses 1 and alcohol is well above 1}{esoph_odds_ratios}
# \center{*Posterior median, 50% (thick) and 95% (thin) credible intervals of the cumulative odds ratios. The dashed line is no association*} \\

# * `odds_ratio[1]` -- first column of `X`, `agegp`, has a 95% credible interval that includes 1. So the association between age and tobacco consumption is inconclusive, at least as a trend that always goes in the same direction.
# * `odds_ratio[2]` -- second column of `X`, `alcgp`, has a 95% credible interval from around 1.25 to 1.6. Each step to a higher alcohol group multiplies the odds of being in a higher tobacco group by that much. And, because of the proportional odds assumption, that is true for any cut point: the odds of smoking more than 0-9 g/day, more than 10-19 g/day, or more than 20-29 g/day.

# ### Probabilities

# Odds ratios are hard to grasp. So let's calculate the probability of each tobacco group for concrete people.
# The function below is our model in code: subtract $\mathbf{x} \cdot \boldsymbol{\beta}$ from the cut points, apply the logistic function,
# and then take the differences between the cumulative probabilities, which start at 0 and end at 1:

function tobacco_probabilities(; age, alcohol)
    η = β * [age, alcohol]
    cumulative = logistic.(cutpoints .- η)
    return diff([zero(η) cumulative one.(η)]; dims=2)
end;

# We compare two persons between 45 and 54 years old (`age=2`), one in the lowest alcohol group (`alcohol=0`) and the other in the highest (`alcohol=3`):

f = Figure()
ax = Axis(
    f[1, 1];
    xlabel="tobacco (g/day)",
    ylabel="probability",
    xticks=(1:4, tobacco_groups),
    limits=(nothing, (0, 0.8)),
)
for (alcohol, label, shift) in
    [(0, "alcohol 0-39 g/day", -0.1), (3, "alcohol 120+ g/day", 0.1)]
    probabilities = DataFrame(interval.(eachcol(tobacco_probabilities(; age=2, alcohol))))
    rangebars!(ax, (1:4) .+ shift, probabilities.lower, probabilities.upper; label)
    scatter!(ax, (1:4) .+ shift, probabilities.median; label)
end
axislegend(ax; merge=true)
f
save(joinpath(@OUTPUT, "esoph_probabilities.svg"), f); # hide

# \figalt{Probability of each tobacco group for two people: the one in the highest alcohol group is less probable to be in the lowest tobacco group and more probable to be in the other three}{esoph_probabilities}
# \center{*Probability of each tobacco group for a 45-54 years old: posterior median and 95% credible interval*} \\

# The probability of being in the lowest tobacco group goes from around 61% to around 35%, and the probability of being in the highest one
# goes from around 6% to around 16%. A single coefficient moved all four probabilities at the same time, like in our figure with the sliced distribution.

# ## Posterior Predictive Check

# Last, but not least, does our model describe the data well? We simulate new outcomes for the same people from our
# posterior, using `predict()` with `missing` in the place of `y`. Since the model cannot count the categories of a `missing`, we have to
# tell it that there are 4:

predictions = predict(ordreg(X, missing; ncateg=4), chain)
y_rep = reshape(Array(predictions[@varname(y), stack = true]), :, length(y));

# `y_rep` has one row for each of the 4,000 draws and one column for each person. Now, for every alcohol and age group, we compare the share
# of people in each tobacco group in the real data with the same share in the simulated datasets:

f = Figure(; size=(1_000, 600))
for (row, (predictor, groups, xlabel)) in enumerate([
    (people.alcgp, alcohol_groups, "alcohol (g/day)"),
    (people.agegp, age_groups, "age (years)"),
])
    for (k, tobacco) in enumerate(tobacco_groups)
        panel = Axis(
            f[row, k];
            title="tobacco $tobacco",
            xlabel,
            ylabel="share of people",
            xticks=(1:length(groups), groups),
            xticklabelrotation=π / 4,
        )
        ylims!(panel, 0, nothing)
        for (i, group) in enumerate(groups)
            members = predictor .== group
            replicated = interval(vec(mean(y_rep[:, members] .== k; dims=2)))
            rangebars!(panel, [i], replicated.lower, replicated.upper; color=:gray)
            scatter!(panel, i, mean(y[members] .== k); color=:dodgerblue)
        end
    end
end
f
save(joinpath(@OUTPUT, "esoph_check.svg"), f); # hide

# \figalt{Eight plots with observed and replicated shares of each tobacco group by alcohol group and by age group}{esoph_check}
# \center{*Posterior predictive check: observed shares (blue dots) versus 95% intervals of the replicated shares (gray bars)*} \\

# We have 40 observed shares, and all but two are inside their 95% intervals. A few dots outside are no surprise,
# a 95% interval is supposed to miss now and then. But it is always worth looking at which ones are outside. In the bottom right corner, only 2.5% of the 65-74 years old
# are in the highest tobacco group, less than our model expects. Remember that we assumed that each step in age has the same effect. If you don't
# want to assume that, you can give each age group its own coefficient, with one dummy variable for each group except the first.

# ## References

# Breslow, N. E. & Day, N. E. (1980). **Statistical Methods in Cancer Research. Volume 1: The Analysis of Case-Control Studies**. IARC Lyon / Oxford University Press.
