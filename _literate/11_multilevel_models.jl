# # Multilevel Models (a.k.a. Hierarchical Models)

# Bayesian hierarchical models (also called multilevel models) are a statistical model written at *multiple* levels
# (hierarchical form) that estimates the parameters of the posterior distribution using the Bayesian approach.
# The sub-models combine to form the hierarchical model, and Bayes' theorem is used to integrate them with the
# observed data and to account for all the uncertainty that is present. The result of this integration is the
# posterior distribution, also known as an updated probability estimate, as additional evidence of the likelihood
# function is integrated together with the prior distribution of the parameters.

# Hierarchical modeling is used when information is available at several different levels of observation units.
# The hierarchical form of analysis and organization helps to understand multiparameter problems and also plays
# an important role in the development of computational strategies.

# Hierarchical models are mathematical statements that involve several parameters, so that the estimates of some parameters
# depend significantly on the values of other parameters. The figure below shows a hierarchical model with $N$ groups in which there is a
# $\phi$ hyperparameter that parameterizes the parameters $\theta_1, \theta_2, \dots, \theta_N$, one for each group, which in turn
# generate the observed data of each group $y_1, y_2, \dots, y_N$. From the observed data we infer the posterior of everything that is above them:
# the $\theta$s and $\phi$.

# ![Hierarchical model: phi points to every theta and each theta points to the data of its group](/pages/images/hierarchical.png)
#
# \center{*Hierarchical Model*} \\

# ## When to use Multilevel Models?

# Multilevel models are particularly suitable for research projects where participant data is organized at more than one level, *i.e.* nested data.
# Units of analysis are usually individuals (at a lower level) that are nested in contextual/aggregate units (at a higher level).
# An example is when we are measuring the performance of individuals and we have additional information about belonging to different
# groups such as sex, age group, hierarchical level, educational level or housing status.

# There is a main assumption in multilevel models which is **exchangeability** (de Finetti, 1974; Nau, 2001).
# Yes, this is the same assumption that we discussed in [2. **What is Bayesian Statistics?**](/pages/02_bayes_stats/).
# This assumption says that the groups are exchangeable: before seeing the data, and besides the independent variables that are already in the model,
# there is nothing that we know about the groups that tells them apart.
# The figure below shows a graphical representation of the exchangeability.
# The groups are shown as "cups" that contain observations shown as "balls". If we do know something that makes a group different from the others, we should
# include it in the model as a variable that describes the groups. If we cannot do that and the assumption is not reasonable, then
# the groups should not be pooled together and we cannot trust the inferences of the multilevel model.

# ![Exchangeability: groups of observations as cups with balls](/pages/images/exchangeability-1.png)
# ![Exchangeability: the groups can trade places](/pages/images/exchangeability-2.png)
#
# \center{*Exchangeability -- Images from [Michael Betancourt](https://betanalpha.github.io/)*} \\

# ## Hyperpriors

# In a multilevel model the parameters of the groups share the same prior, and the parameters of this prior (the hyperparameters, one level up) are not
# fixed numbers. They have their own priors, which are called **hyperpriors**, and are estimated from the data. This makes one group's estimates help the model to better estimate the other groups
# by providing more **robust and stable estimates**.

# Think about it as a compromise between two extremes. We could ignore the groups and estimate a single parameter for everyone (**complete pooling**).
# Or we could estimate each group on its own, as if the others had nothing to teach us (**no pooling**).
# Multilevel models do **partial pooling**: the estimate of each group is pulled toward the average of all groups. The pull is strong for groups
# with few or noisy observations, and weak for groups with lots of data. And the model learns from the data how similar the groups are:
# the more similar they are, the stronger the pull.

# We call the global parameters as **population effects** (or population-level effects, also sometimes called fixed effects)
# and the parameters of each group as **group effects** (or group-level effects, also sometimes called random effects).
# That is why multilevel models are also known as mixed models in which we have both fixed effects and random effects.

# ## Four Approaches to Multilevel Models

# Multilevel models generally fall into four approaches:

# 1. **Random-intercept model**: each group receives a **different intercept** in addition to the global intercept.
# 2. **Random-slope model**: each group receives **different coefficients** for each (or a subset of) independent variable(s), which vary around the global coefficients.
# 3. **Random-intercept-slope model**: each group receives **both a different intercept and different coefficients** for each independent variable, which vary around the global ones.
# 4. **Correlated-Random-intercept-slope model**: same as the previous one, while also taking into account the **correlation/covariance amongst intercept/coefficients**.

# ### Random-Intercept Model

# The first approach is the **random-intercept model** in which we specify a different intercept for each group,
# in addition to the global intercept. These group-level intercepts are sampled from a common prior, which has its own hyperprior.

# To illustrate a multilevel model, I will use the linear regression example with a Gaussian/normal likelihood function.
# I will write $j[i]$ for the group $j$ to which the observation $i$ belongs.
# Mathematically a Bayesian multilevel random-intercept linear regression model is:

# $$
# \begin{aligned}
# y_i &\sim \text{Normal}\left( \alpha + \alpha_{j[i]} + \gamma \cdot u_{j[i]} + \mathbf{x}_i \cdot \boldsymbol{\beta}, \sigma \right) \\
# \alpha &\sim \text{Normal}(\mu_\alpha, \sigma_\alpha) \\
# \alpha_j &\sim \text{Normal}(0, \tau) \quad \text{for} \quad j \in \{ 1, \dots, J \} \\
# \boldsymbol{\beta} &\sim \text{Normal}(\mu_{\boldsymbol{\beta}}, \sigma_{\boldsymbol{\beta}}) \\
# \gamma &\sim \text{Normal}(\mu_\gamma, \sigma_\gamma) \\
# \tau &\sim \text{Exponential}(\theta_\tau)\\
# \sigma &\sim \text{Exponential}(\theta_\sigma)
# \end{aligned}
# $$

# The global intercept $\alpha$, global coefficients $\boldsymbol{\beta}$ and error $\sigma$, along with
# the Gaussian/normal likelihood on $\mathbf{y}$ are the same as in the linear regression model.
# But now we have **new parameters**. The first are the **group intercepts** $\alpha_j$: every group
# $1, 2, \dots, J$ has its own intercept sampled from a normal distribution centered on 0 with a standard deviation $\tau$.
# This group intercept is added to the linear predictor inside the Gaussian/normal likelihood function, so it tells us how much the group is above or below
# what the rest of the model expects for it. The second is the **group intercepts' standard deviation** $\tau$, which has a hyperprior (being a prior of a prior).
# There is a single $\tau$ for all groups and it controls the pooling. If $\tau$ is close to zero, all the $\alpha_j$ are almost zero and the groups share the global intercept (complete pooling),
# and if $\tau$ is huge, each group is free to go anywhere (no pooling). Since $\tau$ is estimated from all of the groups,
# the model uses information from one group to infer something about the others.

# \note{
# You will often see $\tau \sim \text{Cauchy}^+(0, \psi)$ as the hyperprior, which is a Cauchy (a Student-$t$ with $\nu = 1$) constrained to positive values.
# Here $0$ is the **location** and $\psi$ is the **scale**. They are *not* a mean and a standard deviation: the tails of the Cauchy are so
# long that it doesn't have either of them. With only a few groups the data cannot rule out the enormous values of $\tau$ that
# such long tails allow, so I prefer an $\text{Exponential}$, which is better behaved.
# }

# Finally, there is the term $\gamma \cdot u_{j[i]}$. Sometimes we know something about the groups themselves, and not about the single observations. Our groups
# will be people who rate cheeses, and we know if each person has a rural or an urban background. This is a **group-level predictor**: $u_j$ has the same value for all the observations
# of a group, and it helps to explain why some groups are above others. It has a single population-level coefficient $\gamma$, without a $j$, because each group
# has only one value of $u_j$ and cannot tell us what would happen with another one. With $u_j$ in the model, $\alpha_j$ and $\tau$ describe the differences between the groups that $u_j$ doesn't explain.

# This is easily accomplished with Turing. The numbers in the priors are for the example that we will see below, in which $\mathbf{y}$ are ratings
# of cheeses that go up to 91, with a mean of 70 and a standard deviation of 12, and the groups are the people who rated them:

using Turing
using LinearAlgebra
using Statistics: mean, std
using Random: seed!
seed!(123)
setprogress!(false) # hide

@model function varying_intercept(X, u, idx, y)
    J = length(unique(idx))                  # number of groups

    #priors
    α ~ Normal(70, 20)                       # population-level intercept
    β ~ filldist(Normal(0, 20), size(X, 2))  # population-level coefficients
    γ ~ Normal(0, 20)                        # coefficient of the group-level predictor
    σ ~ Exponential(10)                      # residual SD
    #hyperprior
    τ ~ Exponential(5)                       # SD of the group-level intercepts
    αⱼ ~ filldist(Normal(0, τ), J)           # group-level intercepts

    #likelihood
    y ~ MvNormal(α .+ αⱼ[idx] .+ γ * u .+ X * β, σ^2 * I)
end;

# The vector `idx` has the group of each observation, so `αⱼ[idx]` is a vector with the group intercept of each observation.
# The vector `u` has the group-level predictor, already repeated for each observation.

# Regarding the priors: an average rating anywhere between 30 and 100 is fine for `α`; cheeses can easily be 20 points apart, hence `β`, and the
# same goes for the two backgrounds, hence `γ`; and we expect ratings for the same cheese and person to vary around 10 points, hence `σ`. In the same way, `τ` says that we expect
# people to be a few points above or below the average. Remember that the parameter of `Exponential` is its mean.

# ### Random-Slope Model

# The second approach is the **random-slope model** in which we specify a different slope for each group,
# around the global slope. These group-level slopes are sampled from a common prior, which has its own hyperprior.

# Mathematically a Bayesian multilevel random-slope linear regression model is:

# $$
# \begin{aligned}
# y_i &\sim \text{Normal}\left( \alpha + \gamma \cdot u_{j[i]} + \mathbf{x}_i \cdot \boldsymbol{\beta}_{j[i]}, \sigma \right) \\
# \beta_{k,j} &= \beta_k + \tau_k \cdot z_{k,j} \quad \text{for} \quad k \in \{ 1, \dots, K \} \quad \text{and} \quad j \in \{ 1, \dots, J \} \\
# \alpha &\sim \text{Normal}(\mu_\alpha, \sigma_\alpha) \\
# \beta_k &\sim \text{Normal}(\mu_{\beta}, \sigma_{\beta}) \\
# \gamma &\sim \text{Normal}(\mu_\gamma, \sigma_\gamma) \\
# z_{k,j} &\sim \text{Normal}(0, 1) \\
# \tau_k &\sim \text{Exponential}(\theta_\tau)\\
# \sigma &\sim \text{Exponential}(\theta_\sigma)
# \end{aligned}
# $$

# Here we have a similar situation from before, but now for the coefficients. Each group $j$ has its own coefficient $\beta_{k,j}$ for each of the $K$ independent variables.
# The coefficients of the groups are spread around the global coefficient $\beta_k$ with standard deviation $\tau_k$. There is one $\tau$ for each
# independent variable, shared by all groups, because groups can be very similar in one variable and very different in another.

# The second line of the model deserves a closer look. If $z$ is a standard normal, then $\beta + \tau \cdot z$ is a normal with mean $\beta$ and
# standard deviation $\tau$. So this is the same as writing $\beta_{k,j} \sim \text{Normal}(\beta_k, \tau_k)$, but here it is easier for the sampler.
# It is called **non-centered parametrization** and it has its own section in
# [12. **Computational Tricks with Turing**](/pages/12_Turing_tricks/).

# In Turing we can accomplish this as:

@model function varying_slope(X, u, idx, y)
    K = size(X, 2)                           # number of independent variables
    J = length(unique(idx))                  # number of groups

    #priors
    α ~ Normal(70, 20)                       # population-level intercept
    β ~ filldist(Normal(0, 20), K)           # population-level slopes
    γ ~ Normal(0, 20)                        # coefficient of the group-level predictor
    σ ~ Exponential(10)                      # residual SD
    #hyperprior
    τ ~ filldist(Exponential(5), K)          # SDs of the group-level slopes
    Zⱼ ~ filldist(Normal(0, 1), K, J)        # standard normals
    βⱼ := β .+ τ .* Zⱼ                       # group-level slopes, one column per group

    #likelihood
    ŷ = α .+ γ * u .+ sum(X[:, k] .* βⱼ[k, idx] for k in 1:K)
    y ~ MvNormal(ŷ, σ^2 * I)
end;

# Two things are new here. First, the `:=` operator: `βⱼ` is not a new random variable, since it is computed from `β`, `τ` and `Zⱼ`, and `:=` tells Turing
# to save it in the chain together with the parameters. Second, the linear predictor: `βⱼ[k, idx]` picks, for every observation, the slope of variable `k` in the group of that observation.
# It is the same trick as `αⱼ[idx]`, and we just need to sum over the variables.

# ### Random-Intercept-Slope Model

# The third approach is the **random-intercept-slope model** in which we specify a different intercept
# and slope for each group, around the global intercept and slopes.

# Mathematically a Bayesian multilevel random-intercept-slope linear regression model is:

# $$
# \begin{aligned}
# y_i &\sim \text{Normal}\left( \alpha + \alpha_{j[i]} + \gamma \cdot u_{j[i]} + \mathbf{x}_i \cdot \boldsymbol{\beta}_{j[i]}, \sigma \right) \\
# \alpha_j &\sim \text{Normal}(0, \tau_{\alpha}) \\
# \beta_{k,j} &= \beta_k + \tau_{\beta_k} \cdot z_{k,j} \\
# \alpha &\sim \text{Normal}(\mu_\alpha, \sigma_\alpha) \\
# \beta_k &\sim \text{Normal}(\mu_{\beta}, \sigma_{\beta}) \\
# \gamma &\sim \text{Normal}(\mu_\gamma, \sigma_\gamma) \\
# z_{k,j} &\sim \text{Normal}(0, 1) \\
# \tau_{\alpha} &\sim \text{Exponential}(\theta_\tau)\\
# \tau_{\beta_k} &\sim \text{Exponential}(\theta_\tau)\\
# \sigma &\sim \text{Exponential}(\theta_\sigma)
# \end{aligned}
# $$

# There is nothing new here, we just fused the random-intercept and random-slope models together.

# In Turing we can accomplish this as:

@model function varying_intercept_slope(X, u, idx, y)
    K = size(X, 2)                           # number of independent variables
    J = length(unique(idx))                  # number of groups

    #priors
    α ~ Normal(70, 20)                       # population-level intercept
    β ~ filldist(Normal(0, 20), K)           # population-level slopes
    γ ~ Normal(0, 20)                        # coefficient of the group-level predictor
    σ ~ Exponential(10)                      # residual SD
    #hyperpriors
    τₐ ~ Exponential(5)                      # SD of the group-level intercepts
    τᵦ ~ filldist(Exponential(5), K)         # SDs of the group-level slopes
    αⱼ ~ filldist(Normal(0, τₐ), J)          # group-level intercepts
    Zⱼ ~ filldist(Normal(0, 1), K, J)        # standard normals
    βⱼ := β .+ τᵦ .* Zⱼ                      # group-level slopes

    #likelihood
    ŷ = α .+ αⱼ[idx] .+ γ * u .+ sum(X[:, k] .* βⱼ[k, idx] for k in 1:K)
    y ~ MvNormal(ŷ, σ^2 * I)
end;

# In all of the models so far,
# we are using the `MvNormal` construction where we specify both
# a vector of means (first positional argument)
# and a covariance matrix (second positional argument).
# Regarding the covariance matrix `σ^2 * I`,
# it uses the model's errors `σ`, here parameterized as a standard deviation,
# squares it to produce a variance parameterization,
# and multiplies by `I`, which is Julia's `LinearAlgebra` standard module implementation
# to represent an identity matrix of any size.

# ### Correlated-Random-Intercept-Slope Model

# The fourth approach is the **correlated-random-intercept-slope model** in which we specify a different intercept
# and slope for each group, around the global intercept and slopes.
# Finally, we also model the correlation/covariance amongst the intercepts and slopes.
# We assume that they are not independent anymore, rather they are correlated.
# For example, the groups with a higher intercept could also be the ones with steeper slopes.

# In order to model the correlation between parameters,
# we need a prior on correlation/covariance matrices.
# There are several ways to define priors on covariance matrices.
# In some ancient time, "Bayesian elders" used distributions such as
# the [Wishart distribution](https://en.wikipedia.org/wiki/Wishart_distribution)
# and the [Inverse Wishart distribution](https://en.wikipedia.org/wiki/Inverse-Wishart_distribution).
# However, priors on covariance matrices are not that intuitive,
# and can be hard to translate into real-world scenarios.
# That's why I much prefer to construct my covariances matrices from a
# correlation matrix and a vector of standard deviations.
# Remember that every covariance matrix $\boldsymbol{\Sigma}$ can be decomposed into:

# $$\boldsymbol{\Sigma}=\text{diag}_\text{matrix}(\boldsymbol{\tau}) \cdot \boldsymbol{\Omega} \cdot \text{diag}_\text{matrix}(\boldsymbol{\tau})$$

# where $\boldsymbol{\Omega}$ is a correlation matrix with
# $1$s in the diagonal and the off-diagonal elements $\rho$ between $-1$ and $1$.
# $\boldsymbol{\tau}$ is a vector composed of the variables' standard deviations, *i.e.* the square roots of
# $\boldsymbol{\Sigma}$'s diagonal, since the diagonal of a covariance matrix has the variances.

# These are much more intuitive and easy to work with,
# specially if you are not working together with some "Bayesian elders".
# This approach leaves us with the need to specify a prior on correlation matrices.
# Luckily, we have the [LKJ distribution](https://en.wikipedia.org/wiki/Lewandowski-Kurowicka-Joe_distribution):
# distribution for positive definite matrices with unit diagonals
# (exactly what a correlation matrix is). It has a single parameter $\eta$. With $\eta = 1$ all correlation matrices are equally likely,
# and the more $\eta$ goes above 1 the more the prior prefers correlations close to zero.

# Mathematically a Bayesian multilevel correlated-random-intercept-slope linear regression model is:

# $$
# \begin{aligned}
# y_i                  & \sim \text{Normal}(\gamma \cdot u_{j[i]} + \mathbf{x}_i \cdot \boldsymbol{\beta}_{j[i]}, \sigma) \\
# \boldsymbol{\beta}_j & \sim \text{Multivariate Normal}(\boldsymbol{\mu}, \boldsymbol{\Sigma})
# \quad \text{for}\quad j \in \{ 1, \dots, J \}                                                   \\
# \boldsymbol{\mu}     & = (\alpha, \beta_1, \dots, \beta_{K-1})                                  \\
# \boldsymbol{\Sigma}  & = \text{diag}_\text{matrix}(\boldsymbol{\tau}) \cdot \boldsymbol{\Omega} \cdot \text{diag}_\text{matrix}(\boldsymbol{\tau}) \\
# \boldsymbol{\Omega}  & \sim \text{LKJ}(\eta)                                                    \\
# \boldsymbol{\tau}    & \sim \text{Exponential}(\theta_\tau)                                     \\
# \alpha               & \sim \text{Normal}(\mu_\alpha, \sigma_\alpha)                            \\
# \beta_k              & \sim \text{Normal}(\mu_{\beta}, \sigma_{\beta})                          \\
# \gamma               & \sim \text{Normal}(\mu_\gamma, \sigma_\gamma)                          \\
# \sigma               & \sim \text{Exponential}(\theta_\sigma)
# \end{aligned}
# $$

# We don't have any $\alpha_j$s.
# If we want a varying intercept, we just insert a column filled with $1$s in the data matrix $\mathbf{X}$.
# Mathematically, this makes the column behave like an "identity" variable
# (because the number $1$ in the multiplication operation $1 \cdot \beta$ is the identity element.
# It maps $x \to x$ keeping the value of $x$ intact) and, consequently,
# we can interpret the column's coefficient as the model's intercept.
# The vector $\boldsymbol{\mu}$ has the global intercept and coefficients, around which the groups are spread.
# The group-level predictor stays outside of $\boldsymbol{\beta}_j$, because its coefficient doesn't vary by group.

# In Turing we can accomplish this as:

@model function correlated_varying_intercept_slope(X, u, idx, y)
    K = size(X, 2)                           # number of columns, including the 1s
    J = length(unique(idx))                  # number of groups

    #priors
    α ~ Normal(70, 20)                       # population-level intercept
    β ~ filldist(Normal(0, 20), K - 1)       # population-level slopes
    γ ~ Normal(0, 20)                        # coefficient of the group-level predictor
    σ ~ Exponential(10)                      # residual SD
    #hyperpriors
    τ ~ filldist(Exponential(5), K)          # SDs of the group-level intercepts and slopes
    Ω ~ LKJCholesky(K, 2.0)                  # Cholesky factor of their correlation matrix
    Zⱼ ~ filldist(Normal(0, 1), K, J)        # standard normals
    βⱼ := [α; β] .+ Diagonal(τ) * Ω.L * Zⱼ   # group-level intercepts and slopes

    #likelihood
    ŷ = γ * u .+ sum(X[:, k] .* βⱼ[k, idx] for k in 1:K)
    y ~ MvNormal(ŷ, σ^2 * I)
end;

# In the `correlated_varying_intercept_slope` model,
# we are using the efficient [Cholesky decomposition](https://en.wikipedia.org/wiki/Cholesky_decomposition)
# version of the LKJ prior with `LKJCholesky`. Instead of the correlation matrix $\boldsymbol{\Omega}$, it gives us
# a lower triangular matrix $\mathbf{L}$ such that $\boldsymbol{\Omega} = \mathbf{L} \cdot \mathbf{L}^T$. You can think of $\mathbf{L}$ as the "square root" of the correlation matrix.
# And that is exactly what we need, since it is the same trick as in the previous models. To get a normal with variance $\tau^2$ we multiply
# a standard normal by $\tau$, the square root of the variance. To get a *multivariate* normal with covariance $\boldsymbol{\Sigma}$ we multiply a
# vector of standard normals by $\text{diag}_\text{matrix}(\boldsymbol{\tau}) \cdot \mathbf{L}$, the "square root" of $\boldsymbol{\Sigma}$.
# Compare the line with `βⱼ` in this model with the previous one: the only new thing is `Ω.L`. Without it, the correlations would all be zero.

# ## Example - Cheese Ratings

# For our example, I will use a dataset called `cheese`, which is data from cheese ratings. The design of the experiment is the one in Example 12.2
# of Oehlert (2010).
# A group of 10 rural and 10 urban raters rated 4 types of different cheeses (A, B, C and D) in two samples.
# So we have $4 \cdot 20 \cdot 2 = 160$ observations and 4 variables:

# * `cheese`: type of cheese from `A` to `D`
# * `rater`: id of the rater from `1` to `10` inside each background (rural rater `1` and urban rater `1` are different people)
# * `background`: type of rater, either `rural` or `urban`
# * `y`: rating of the cheese

# OK, let's read our data with `CSV.jl` and output into a `DataFrame` from `DataFrames.jl`:

using CSV
using DataFrames

url = "https://raw.githubusercontent.com/storopoli/Bayesian-Julia/master/datasets/cheese.csv"
cheese = CSV.read(download(url), DataFrame)
describe(cheese)

# As you can see from the `describe()` output, the mean cheese ratings is around 70 ranging from 33 to 91.

# The groups in these data are the **20 raters**. Each one of them gave 8 ratings (4 cheeses, twice each), and ratings from the same person are
# more alike than ratings from different people. The `background` is a variable that describes the rater, so it is our group-level predictor.
# You could think of the two backgrounds as the groups, but it would be a poor multilevel model: we would be trying to learn how much groups vary from only two of them.

# The raters are numbered from `1` to `10` inside each background, so first I need a unique number for each one. Rural raters stay
# with the numbers from `1` to `10`, and urban raters get the numbers from `11` to `20`. This is the vector `idx` with the group memberships that our models need,
# and Turing will use it to index the group-level parameters, *e.g.* `αⱼ[idx]`:

idx = cheese.rater .+ ifelse.(cheese.background .== "urban", 10, 0);

# Let's plot the data before we model it:

using CairoMakie
using AlgebraOfGraphics
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))

ratings =
    data(cheese) * mapping(:cheese, :y => "rating"; color=:background, dodge=:background)
f = draw(ratings * visual(BoxPlot))
save(joinpath(@OUTPUT, "cheese_data.svg"), f); # hide

# \figalt{Box plots of the ratings of the four cheeses for rural and urban raters. Cheese B has the lowest ratings and urban raters give higher ratings to every cheese}{cheese_data}
# \center{*Ratings by type of cheese and background of the rater*} \\

# We can already see two things. Cheese `B` is the least liked. And the urban raters give higher ratings than the rural raters, by more or less
# the same amount in all cheeses.

# Now the same ratings, but by rater:

colors = Makie.wong_colors()[1:2]
backgrounds = [("rural", 1:10, colors[1]), ("urban", 11:20, colors[2])]

f = Figure(; size=(900, 450))
ax = Axis(f[1, 1]; xlabel="rater", ylabel="rating", xticks=1:20)
for (label, raters, color) in backgrounds
    rows = in(raters).(idx)
    scatter!(ax, idx[rows], cheese.y[rows]; color=(color, 0.5), markersize=10)
    averages = [mean(cheese.y[idx .== j]) for j in raters]
    scatter!(ax, raters, averages; color, marker=:hline, markersize=30, label)
end
Legend(f[1, 2], ax, "average of the rater")
save(joinpath(@OUTPUT, "cheese_raters.svg"), f); # hide

# \figalt{The 8 ratings of each one of the 20 raters, with their averages. The averages go from 57 to 83 and there are generous and harsh raters in both backgrounds}{cheese_raters}
# \center{*The 8 ratings of each rater (dots) and their average (horizontal line)*} \\

# Some people are just more generous than others, with averages from less than 60 to more than 80. Being urban or rural explains a part of it, but there are generous and
# harsh raters in both backgrounds. This is what our groups are for.

# The type of cheese is the independent variable.
# To prepare the data for Turing, I will convert it to dummy variables.
# With 4 types of cheese we need only 3 dummies. A fourth one would be redundant with the intercept, since the four of them always sum to 1, and then
# there would be infinitely many combinations of intercept and coefficients with exactly the same predictions.
# So cheese `A` is our reference, and each coefficient is the difference between a cheese and cheese `A`.
# I also center the dummies, which makes the intercepts the average rating over the four cheeses.
# The background gets the same treatment: with -0.5 for rural and 0.5 for urban, `γ` is the difference between urban and rural raters, and `α` is in the middle of the two:

X = cheese.cheese .== ["B" "C" "D"]
X = X .- mean(X; dims=1)
u = ifelse.(cheese.background .== "urban", 0.5, -0.5)
y = cheese.y;

# ### Results of the Random-Intercept Model

# The first model is the `varying_intercept`:

using FlexiChains

model_intercept = varying_intercept(X, u, idx, y)
chain_intercept = sample(model_intercept, NUTS(0.8), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain_intercept[[:α, :β, :γ, :τ, :σ]]))

# Notice that I am not using the default `NUTS()`. I am asking for a target acceptance rate of 0.8 (the default is 0.65), which makes
# NUTS take slightly smaller and more careful steps. The default is almost good enough here, but when I tried it with different seeds it gave me a few divergent transitions in some of the runs.
# Multilevel models have posteriors with difficult geometries, so they are the first place where I would look for divergent transitions. I use the same sampler for the four models, and we will count them at the end.

# I left the 20 group-level intercepts `αⱼ` out of the table, and we will look at them in a figure later. All the `rhat` are below `1.01` and the effective sample sizes are in the hundreds or above, which is enough for what we want. They are smaller for `α` and `γ` than for the
# rest, because they compete with the `αⱼ`s: if we move `α` up and all the `αⱼ`s down, the predictions are the same. Let's also take a look at the trace plots of `α` and `τ`:

import FlexiChains.Makie as FM

f = FM.traceplot(
    chain_intercept,
    [@varname(α), @varname(τ)];
    linewidth=1,
    layout=(1, 2),
    figure=(; size=(900, 350)),
)
save(joinpath(@OUTPUT, "trace.png"), f.figure; px_per_unit=2); # hide

# \figalt{Trace plots of alpha and tau: the four chains overlap}{trace}
# \center{*Trace plots of the population-level intercept and of the standard deviation of the group intercepts*} \\

# The four chains explore the same region.

# Here we can see that the model has a population-level intercept `α` along with population-level coefficients `β`s for each `cheese`
# dummy variable. Cheese `B` is around 18 points below cheese `A` (`β[1]`), cheese `C` is around 5 points above it (`β[2]`),
# and cheese `D` is 2 or 3 points below it (`β[3]`).

# Then we have the coefficient of our group-level predictor. This is its 95% credible interval:

quantile(vec(chain_intercept[:γ]), [0.025, 0.5, 0.975])

# So urban raters give ratings around 7 points higher than rural raters, but anything from around 2 to around 12 or 13 points is plausible. It is a wide interval for a dataset with 160 ratings.
# The reason is that the background belongs to the rater, so for this question what counts is that we have 10 raters of each kind, and not that we have 80 ratings of each kind.

# And what about `τ`? It is the standard deviation of the raters' intercepts, for raters with the same background. Let's compare its posterior with its prior:

f = Figure()
ax = Axis(f[1, 1]; xlabel="τ (rating points)", ylabel="density", limits=(0, 20, 0, nothing))
density!(ax, vec(chain_intercept[:τ]); color=(:steelblue, 0.5), label="posterior")
grid = range(0, 20; length=200)
lines!(ax, grid, pdf.(Exponential(5), grid); color=:black, linestyle=:dash, label="prior")
axislegend(ax)
save(joinpath(@OUTPUT, "tau.svg"), f); # hide

# \figalt{Prior and posterior densities of tau. The prior is spread from zero to 20 and the posterior is concentrated between 4 and 8}{tau}
# \center{*Prior and posterior of the standard deviation of the group intercepts*} \\

# The prior says that `τ` is probably somewhere between 0 and 15, and after seeing 20 raters the model is quite sure that it is between 4 and 8 points.
# The prior doesn't matter much here: I also tried means of 2.5, 10 and 20 in the `Exponential`, and the posterior median stayed between 5 and 6.
# So two raters with the same background can easily have averages 6 points apart, which is almost as much as the difference between the two backgrounds.
# With only two or three groups the posterior would be much closer to the prior, since we would be estimating a standard deviation from two or three values.

# ### Results of the Random-Slope Model

# Now let's go to the second model, `varying_slope`. With 20 raters and 3 slopes for each one, we have 60 group-level slopes `βⱼ`, so
# I will only show the population-level parameters in the table:

model_slope = varying_slope(X, u, idx, y)
chain_slope = sample(model_slope, NUTS(0.8), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain_slope[[:α, :β, :γ, :τ, :σ]]))

# Here we can see that the model has still a population-level intercept `α`, population-level coefficients `β`s and the coefficient `γ` of the background. But now we have one `τ` for each
# cheese dummy variable: they tell us how much the raters disagree about the difference between that cheese and cheese `A`.
# The group-level coefficients `βⱼ` are in the chain. Their first index denotes the 3 dummy `cheese` variables and the second index is the rater.
# So, for example `βⱼ[1, 12]` is the difference between cheese `B` and cheese `A` for rater 12.

# This model has a problem. We saw that some raters are more generous than others with *all* cheeses. This is a
# difference in intercepts and not in slopes, and this model has no place for it, so it goes
# to the error. Compare `σ`, which is around 7, with the previous model, where it was between 4 and 5. And now look at the interval for the difference between urban and rural raters:

quantile(vec(chain_slope[:γ]), [0.025, 0.5, 0.975])

# It is less than half as wide as before. It looks like a better result, but it is the opposite. The model doesn't know that a rater can be generous in general,
# so it takes the 160 ratings as 160 independent pieces of evidence about the backgrounds, and it is **overconfident**. This is what happens when you forget about the groups in your data.

# ### Results of the Random-Intercept-Slope Model

# Now let's go to the third model, `varying_intercept_slope`:

model_intercept_slope = varying_intercept_slope(X, u, idx, y)
chain_intercept_slope = sample(model_intercept_slope, NUTS(0.8), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain_intercept_slope[[:α, :β, :γ, :τₐ, :τᵦ, :σ]]))

# Now we have fused the previous models in one. We have a population-level intercept `α` and
# group-level intercepts for each of the raters `αⱼ`s along with their standard
# deviation `τₐ`. We also have the population-level `β`s and the group-level coefficients `βⱼ`s with their standard deviations `τᵦ`s.
# The parameters are interpreted exactly as in the previous cases.

# The interval for `γ` is wide again, as it should be. `σ` is now only around 3 points, because the model has a place for both things: some raters are more generous, and raters have different tastes.
# They disagree the most about cheese `D` (`τᵦ[3]` is around 6), and the least about cheese `C` (`τᵦ[2]` is around 2).

# This model is also a good opportunity to see **partial pooling** in action. For each rater, let's look at the average rating and at the differences between each cheese and cheese `A`,
# estimated in three ways:

# * **no pooling**: the raw averages of the rater, each rater on its own.
# * **complete pooling**: the raw averages of everyone, as if all the raters were the same person. For the average rating I do it inside each background, since the background is also in our model.
# * **partial pooling**: the estimate of our multilevel model, with its 95% credible interval.

α, γ = chain_intercept_slope[:α], chain_intercept_slope[:γ]
αⱼ = chain_intercept_slope[@varname(αⱼ), stack = true]   # iterations × chains × raters
βⱼ = chain_intercept_slope[@varname(βⱼ), stack = true]   # iterations × chains × variables × raters

rater_average(y) = [mean(y[idx .== j]) for j in 1:20]
rating(c) = [mean(y[(idx .== j) .& (cheese.cheese .== c)]) for j in 1:20]   # only 2 ratings!

no_pooling = [
    "average rating" => rater_average(y),
    "cheese B - cheese A" => rating("B") .- rating("A"),
    "cheese C - cheese A" => rating("C") .- rating("A"),
    "cheese D - cheese A" => rating("D") .- rating("A"),
]
partial_pooling = [
    [vec(α .+ γ .* (j > 10 ? 0.5 : -0.5) .+ αⱼ[:, :, j]) for j in 1:20],
    [vec(βⱼ[:, :, 1, j]) for j in 1:20],
    [vec(βⱼ[:, :, 2, j]) for j in 1:20],
    [vec(βⱼ[:, :, 3, j]) for j in 1:20],
];

# The average rating of a rater is the sum of `α`, `αⱼ` and the term for the background, because our dummies are centered. Now the figure:

f = Figure(; size=(1000, 750))
panels = [f[1, 1], f[1, 2], f[2, 1], f[2, 2]]
for (i, (title, raw)) in enumerate(no_pooling)
    panel = Axis(panels[i]; title, xlabel="rater", ylabel="rating points")
    draws = partial_pooling[i]
    for (_, raters, color) in backgrounds
        complete = i == 1 ? mean(raw[raters]) : mean(raw)
        lines!(panel, raters, fill(complete, 10); color=:gray)
        lower, upper = quantile.(draws[raters], 0.025), quantile.(draws[raters], 0.975)
        rangebars!(panel, raters, lower, upper; color)
        scatter!(panel, raters, mean.(draws[raters]); color, markersize=12)
        scatter!(panel, raters, raw[raters]; color=:black, marker=:xcross, markersize=10)
    end
end
elements = [
    MarkerElement(; marker=:circle, color=:black, markersize=12),
    MarkerElement(; marker=:xcross, color=:black, markersize=10),
    LineElement(; color=:gray),
    PolyElement(; color=colors[1]),
    PolyElement(; color=colors[2]),
]
labels = ["partial pooling", "no pooling", "complete pooling", "rural", "urban"]
Legend(f[3, 1:2], elements, labels; orientation=:horizontal)
save(joinpath(@OUTPUT, "pooling.svg"), f); # hide

# \figalt{Four panels with the 20 raters: average rating, and difference of cheeses B, C and D from cheese A. In the average ratings partial pooling and no pooling are almost the same. In the differences the partial pooling estimates are in general closer to the complete pooling line than the raw ones, most of all for cheese C}{pooling}
# \center{*Three ways of estimating the average rating and the preferences of each rater. The bars are 95% credible intervals*} \\

# Complete pooling is clearly wrong: in the average ratings most of the bars don't even touch the gray line. Between the other two it depends on the panel:

# * **average rating**: no pooling and partial pooling are almost the same. We have 8 ratings for each rater and the raters are very different from one another, so the model sees no reason to pull them
#   together. The pull is less than 1 point for everyone.
# * **cheese `C`**: here the pull is strong. Rater 11 gave cheese `C` 13.5 points more than cheese `A`, but that comes from only 2 ratings of each cheese. The model has seen
#   that most of the raters have a difference around 5 points, so it is skeptical and says that it is more like 7 or 8 points.
# * **cheeses `B` and `D`**: something in between. We also have only 2 ratings of each cheese, but here the raters do disagree, specially about cheese `D`, and the model lets them.

# I didn't choose how strong the pull is in each panel. The model learned it from the data, through `τₐ` and the three `τᵦ`s. This is the beauty of multilevel models.

# ### Results of the Correlated-Random-Intercept-Slope Model

# Now let's go to the fourth model, `correlated_varying_intercept_slope`.
# Here we are going to add a column of $1$s into the data matrix `X`:

X_correlated = hcat(ones(size(X, 1)), X)
model_correlated = correlated_varying_intercept_slope(X_correlated, u, idx, y)
chain_correlated = sample(model_correlated, NUTS(0.8), MCMCThreads(), 1_000, 4)
DataFrame(summarystats(chain_correlated[[:α, :β, :γ, :τ, :σ]]))

# Since the intercept is now the first column of `X`, `τ[1]` is the standard deviation of the intercepts and `βⱼ[1, 12]` is the intercept of rater 12 (the model still adds `γ * u` to it to get the average rating of that rater). The standard deviations of
# the slopes start at `τ[2]`. The estimates are close to the ones in the previous model, with `γ` around 1 point higher.

# What about the correlations? The chain has the Cholesky factors `Ω`, and `Matrix()` converts them back
# into correlation matrices. This is the posterior mean, with the rows and columns in the order intercept, `B`, `C` and `D`:

Ω = chain_correlated[:Ω]
round.(mean(Matrix, Ω); digits=2)

# And these are the 95% credible intervals for the correlations between the intercept and each one of the slopes:

ρ = [quantile([Matrix(L)[1, k] for L in vec(Ω)], [0.025, 0.5, 0.975]) for k in 2:4]
DataFrame(;
    slope=["B", "C", "D"],
    lower=getindex.(ρ, 1),
    median=getindex.(ρ, 2),
    upper=getindex.(ρ, 3),
)

# For comparison, our $\text{LKJ}(2)$ prior says that, before seeing any data, each one of these correlations is between -0.7 and 0.7 with 95% probability. So we did learn something, but not much.
# The largest one is for cheese `C`: it seems that the raters with higher intercepts give cheese `C` a smaller advantage over cheese `A`. But zero is inside all of the three intervals, so
# I would not bet on it. Correlations between group-level parameters are hard to estimate: each rater counts as a single point, and 20 points are not a lot for a correlation. If you care about them, you need many more groups.

# This was the last model, so let's check the sampler in all four of them. I count the divergent transitions and take the worst `rhat` among *all* the parameters,
# including the ones that I left out of the tables:

chains = [chain_intercept, chain_slope, chain_intercept_slope, chain_correlated]
rhats = [filter(!isnan, DataFrame(summarystats(chain)).rhat) for chain in chains]   # constants have no rhat
DataFrame(;
    model=["intercept", "slope", "intercept-slope", "correlated"],
    divergences=[sum(chain[:numerical_error]) for chain in chains],
    worst_rhat=maximum.(rhats),
)

# No divergent transitions, and all the `rhat` are below `1.01`. Our sampler did its job.

# ## Posterior Predictive Check

# Finally, let's check the models against the data. We could compare the histogram of the observed ratings with the replicated ones, as we
# did in [6. **Bayesian Linear Regression**](/pages/06_linear_reg/). But a posterior predictive check is much more useful when it aims at something that
# the model might have missed. I said that the random-slope model doesn't know that some raters are more generous than others. Let's see if the check can find it.

# We take the average rating of each one of the 20 raters and see how different the raters are from one another, using the standard deviation of these averages. We do
# this for the observed data and for each one of the datasets replicated by the second model (without rater intercepts) and by the third model (with them):

sd_raters(y) = std(rater_average(y))
function replicate(model, chain)
    y_rep = predict(model, chain)[@varname(y), stack = true]   # iterations × chains × observations
    return [sd_raters(y_rep[i, c, :]) for i in 1:1_000 for c in 1:4]
end
sd_slope = replicate(varying_slope(X, u, idx, missing), chain_slope)
sd_intercept_slope = replicate(
    varying_intercept_slope(X, u, idx, missing), chain_intercept_slope
)

f = Figure()
ax = Axis(
    f[1, 1];
    xlabel="standard deviation of the 20 raters' averages",
    ylabel="number of replicated datasets",
)
hist!(ax, sd_slope; bins=40, color=(colors[1], 0.5), label="random-slope")
hist!(
    ax, sd_intercept_slope; bins=40, color=(colors[2], 0.5), label="random-intercept-slope"
)
vlines!(ax, sd_raters(y); color=:black, label="observed data")
Legend(f[2, 1], ax; orientation=:horizontal)
save(joinpath(@OUTPUT, "ppc_raters.svg"), f); # hide

# \figalt{Histograms of the standard deviation of the raters' averages in the replicated datasets. For the random-slope model they are centered around 4.5, far below the observed value of 6.8. For the random-intercept-slope model they are centered at the observed value}{ppc_raters}
# \center{*Posterior predictive check: how different are the raters from one another?*} \\

# The check has found it. In the observed data the raters are more different from one another than in almost all of the 4,000 datasets replicated by the random-slope model.
# It fails the check, and this is the same problem that made it overconfident about the two backgrounds. The random-intercept-slope model replicates the differences between raters without any problem.

# Be careful with the conclusion, though. The third model has one intercept for each rater, so it is no surprise that it can replicate the averages of the raters. Passing this
# check means that we have fixed this problem, and not that the model is right in everything else.

# So what have we learned about cheese? Cheese `B` is the least liked, around 18 points below cheese `A`, and it has the lowest average in all of the 20 raters. Urban raters tend to give higher ratings than rural raters, but with 10 raters of each kind
# we don't know very well by how much. And the differences between people with the same background are about as large as the difference between the two backgrounds.

# ## References

# de Finetti, B. (1974). Theory of Probability (Volume 1). New York: John Wiley & Sons.
#
# Nau, R. F. (2001). De Finetti was Right: Probability Does Not Exist. Theory and Decision, 51(2), 89–124. https://doi.org/10.1023/A:1015525808214
#
# Oehlert, G. W. (2010). A First Course in Design and Analysis of Experiments. http://users.stat.umn.edu/~gary/Book.html
