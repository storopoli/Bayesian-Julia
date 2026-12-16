# # Common Probability Distributions

# Bayesian statistics uses probability distributions as the inference "engine" for the estimation of the parameter values
# along with their uncertainties.

# Imagine that probability distributions are small pieces of "Lego". We can build whatever we want with these little pieces.
# We can make a castle, a house, a city; literally anything we want. The same is true for probabilistic models in Bayesian
# statistics. We can build models from the simplest to the most complex using probability distributions and their relationships
# to each other. In this tutorial we will give a brief overview of the main probabilistic distributions, their mathematical
# notation and their main uses in Bayesian statistics.

# A probability distribution is the mathematical function that gives the probabilities of occurrence
# of different possible outcomes for an experiment. It is a mathematical description of a random phenomenon in terms of its
# sample space and the probabilities of events (subsets of the sample space).

# We generally use the notation `X ~ Dist (par1, par2, ...)`. Where `X` is the variable, `Dist` is the name of the distribution,
# and `par` are the parameters that define how the distribution behaves. Any probabilistic distribution can be "parameterized"
# by specifying parameters that allow us to shape some aspects of the distribution for some specific purpose.

# Let's start with discrete distributions and then we'll address the continuous ones.

# ## Discrete

# Discrete probability distributions are those where the results are separate values that we can count, usually integers:
# $\dots, -2, -1, 0, 1, 2, \dots$. In discrete distributions we call the probability that
# a distribution takes a certain value "mass". The probability mass function $\text{PMF}$ is the function that
# specifies the probability of the random variable $X$ taking the value $x$:

# $$ \text{PMF}(x) = P(X = x) $$

# ### Discrete Uniform

# The discrete uniform distribution is a symmetric probability distribution in which a finite number of values are equally
# likely to be observed. Each of the $n$ values has an equal probability $\frac{1}{n}$. Another way of saying
# "discrete uniform distribution" would be "a known and finite number of results equally likely to happen".

# The discrete uniform distribution has two parameters and its notation is $\text{DiscreteUniform}(a, b)$:

# * Lower Bound ($a$)
# * Upper Bound ($b$)

# Example: a 6-sided dice.

using CairoMakie
using Distributions
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))

f = Figure()
ax = Axis(
    f[1, 1];
    title="6-sided dice",
    xlabel="x",
    ylabel="Mass",
    xticks=1:6,
    limits=(nothing, (0, 0.3)),
)
barplot!(ax, DiscreteUniform(1, 6))
save(joinpath(@OUTPUT, "discrete_uniform.svg"), f); # hide

# \figalt{Bar chart with six bars of equal height, one for each face of a dice}{discrete_uniform}
# \center{*Discrete Uniform between 1 and 6*} \\

# ### Bernoulli

# Bernoulli's distribution describes an experiment with two possible results. We usually represent $0$ as failure and $1$
# as success, so the result of a Bernoulli distribution is a binary variable $X \in \{ 0, 1 \}$.

# The Bernoulli distribution is widely used to model discrete binary outcomes in which there are only two possible results.

# Bernoulli's distribution has only a single parameter and its notation is $\text{Bernoulli}(p)$:

# * Success Probability ($p$)

# Example: Whether the patient survived or died or whether the customer completes their purchase or not.

f = Figure()
ax1 = Axis(f[1, 1]; title="p = 0.5", xlabel="x", ylabel="Mass", xticks=0:1)
ax2 = Axis(f[1, 2]; title="p = 0.2", xlabel="x", ylabel="Mass", xticks=0:1)
barplot!(ax1, Bernoulli(0.5))
barplot!(ax2, Bernoulli(0.2))
linkaxes!(ax1, ax2)
save(joinpath(@OUTPUT, "bernoulli.svg"), f); # hide

# \figalt{Two bar charts of the Bernoulli distribution. With p = 0.5 both bars are equal and with p = 0.2 the bar of 0 is four times higher than the bar of 1}{bernoulli}
# \center{*Bernoulli with $p = \{ 0.5, 0.2 \}$*} \\

# ### Binomial

# The binomial distribution describes the number of successes in a sequence of $n$ **independent** experiment(s),
# each asking a yes-no question with a probability of success $p$. Note that the Bernoulli distribution is a special case
# of the binomial distribution where the number of experiments is $1$.

# The binomial distribution has two parameters and its notation is $\text{Binomial}(n, p)$:

# * Number of Experiment(s) ($n$)
# * Probability of Success ($p$)

# Example: number of heads in 5 coin flips.

f = Figure()
ax1 = Axis(f[1, 1]; title="p = 0.5", xlabel="x", ylabel="Mass", xticks=0:5)
ax2 = Axis(f[1, 2]; title="p = 0.2", xlabel="x", ylabel="Mass", xticks=0:5)
barplot!(ax1, Binomial(5, 0.5))
barplot!(ax2, Binomial(5, 0.2))
linkaxes!(ax1, ax2)
save(joinpath(@OUTPUT, "binomial.svg"), f); # hide

# \figalt{Two bar charts of the number of successes in 5 experiments. With p = 0.5 it is symmetric and with p = 0.2 it is concentrated on 0, 1 and 2}{binomial}
# \center{*Binomial with $n=5$ and $p = \{ 0.5, 0.2 \}$*} \\

# We will use the Bernoulli and the binomial as likelihoods in [7. **Bayesian Logistic Regression**](/pages/07_logistic_reg/).

# ### Poisson

# The Poisson distribution expresses the probability that a given number of events will occur in a fixed interval of time
# or space if those events occur with a known constant average rate and regardless of the time since the last event. The
# Poisson distribution can also be used for the number of events at other specified intervals, such as distance, area or volume.

# The Poisson distribution has one parameter and its notation is $\text{Poisson}(\lambda)$:

# * Rate ($\lambda$): the average number of events in the interval, which is also the variance of the distribution

# Example: Number of emails you receive daily. Number of holes you find on the street.

f = Figure()
ax1 = Axis(f[1, 1]; title="λ = 1", xlabel="x", ylabel="Mass")
ax2 = Axis(f[1, 2]; title="λ = 4", xlabel="x", ylabel="Mass")
barplot!(ax1, Poisson(1))
barplot!(ax2, Poisson(4))
linkaxes!(ax1, ax2)
save(joinpath(@OUTPUT, "poisson.svg"), f); # hide

# \figalt{Two bar charts of the Poisson distribution. With λ = 1 it is concentrated on 0 and 1 and with λ = 4 it is wider and centered around 4}{poisson}
# \center{*Poisson with $\lambda = \{ 1, 4 \}$*} \\

# ### Negative Binomial

# The negative binomial distribution describes the number of failures before the $k$th success in a sequence of independent experiments,
# each asking a yes-no question with probability of success $p$. Here the number of successes is fixed, and the number of experiments is not:
# we continue until we get $k$ successes.

# The mean of the distribution is $\mu = k \frac{1 - p}{p}$ and its variance is $\mu + \frac{\mu^2}{k}$, which is always greater than the mean,
# whereas in a Poisson distribution they are equal.
# This makes the negative binomial a robust option to replace a Poisson
# distribution to model phenomena with *overdispersion* (excess variation in data compared to what a Poisson expects).
# Note that the excess $\frac{\mu^2}{k}$ vanishes as $k$ grows: if we keep the mean $\mu$ fixed, the negative binomial becomes identical to the Poisson distribution with $\lambda = \mu$ at the limit of $k \to \infty$.

# The negative binomial distribution has two parameters and its notation is $\text{NegativeBinomial}(k, p)$:

# * Number of Success(es) ($k$)
# * Probability of Success ($p$)

# Any phenomenon that can be modeled with a Poisson distribution, can be modeled with a negative binomial distribution
# (Gelman et al., 2013; 2020).

# Example: Annual count of tropical cyclones.

# The two negative binomials below have the same mean of 4. Compare them with the Poisson with $\lambda = 4$ in the figure above:
# with $k=10$ they are already similar, but with $k=1$ there are many more zeros and many more large values.

μ = 4
p(k) = k / (k + μ) # the probability of success that gives a mean of μ

f = Figure()
ax1 = Axis(f[1, 1]; title="k = 1", xlabel="x", ylabel="Mass")
ax2 = Axis(f[1, 2]; title="k = 10", xlabel="x", ylabel="Mass")
barplot!(ax1, NegativeBinomial(1, p(1)))
barplot!(ax2, NegativeBinomial(10, p(10)))
linkaxes!(ax1, ax2)
xlims!(ax1, -1, 20)
save(joinpath(@OUTPUT, "negbinomial.svg"), f); # hide

# \figalt{Two bar charts of negative binomials with mean 4. With k = 1 it decreases from 0 with a long tail and with k = 10 it looks like a Poisson}{negbinomial}
# \center{*Negative Binomial with mean 4 and $k = \{ 1, 10 \}$*} \\

# We will use the Poisson and the negative binomial as likelihoods in [9. **Bayesian Regression with Count Data**](/pages/09_count_reg/).

# ## Continuous

# Continuous probability distributions are those where the results are values in a continuous range (also called real numbers):
# $(-\infty, +\infty) = \mathbb{R}$, or a part of it. There are infinitely many values in any range, so the probability that a random variable
# $X$ takes *exactly* the value $x$ is always $0$. What we can ask for is
# the probability that $X$ takes values in a **range** $[a,b]$. For this we use a "density": the probability
# density function $\text{PDF}$, usually written $f(x)$, is the function whose **area** over a range is the probability of that range:

# $$ P(a \leq X \leq b) = \int_a^b f(x) dx $$

# The total area is always $1$. Beware that a density is not a probability: the value of $f(x)$ tells us how concentrated the probability is around $x$,
# and it can be greater than $1$.

# ### Normal / Gaussian

# This distribution is generally used in the social and natural sciences to represent continuous variables whose
# distributions are not known. This is often justified by the central limit theorem. The central limit theorem states that,
# in some conditions, the average of many independent observations of a random variable with finite mean and variance
# has a distribution that gets closer and closer to a normal distribution (around the true mean, and narrower and narrower)
# as the number of observations increases, no matter what the distribution of the original variable is.
# Therefore, physical quantities that are expected to be the sum of many independent processes (such as measurement errors)
# often have distributions that are expected to be nearly normal. Note that the theorem is about averages and sums: it does not say that the observations
# themselves become normal if we collect many of them.

# The normal distribution has two parameters and its notation is $\text{Normal}(\mu, \sigma)$:

# * Mean ($\mu$): distribution mean which is also both the mode and the median of the distribution
# * Standard Deviation ($\sigma$): a measure of the dispersion of the observations in relation to the mean (its square, $\sigma^2$, is the variance of the distribution)

# \warn{Many books write $\text{N}(\mu, \sigma^2)$, with the variance as the second parameter. In these tutorials I follow `Distributions.jl`, where the
# second parameter of `Normal(μ, σ)` is the **standard deviation**. The exception is the multivariate normal: `MvNormal(μ, Σ)` takes a covariance matrix $\Sigma$,
# which has variances in its diagonal.}

# Example: Height, Weight, etc.

x = range(-4, 4; length=500)
f = Figure()
ax = Axis(f[1, 1]; xlabel="x", ylabel="Density")
for σ in [0.5, 1, 2]
    lines!(ax, x, pdf.(Normal(0, σ), x); label="σ = $σ")
end
axislegend(ax)
save(joinpath(@OUTPUT, "normal.svg"), f); # hide

# \figalt{Three bell-shaped curves centered on 0. The larger the σ, the lower and wider the curve}{normal}
# \center{*Normal with $\mu=0$ and $\sigma = \{ 0.5, 1, 2 \}$*} \\

# ### Log-normal

# The Log-normal distribution is a continuous probability distribution of a random variable whose logarithm is normally
# distributed. Thus, if a random variable $X$ has a log-normal distribution, then $Y = \log(X)$ has
# a normal distribution.

# A random variable with log-normal distribution accepts only positive real values. It is a convenient and useful model
# for measurements in the physical sciences and engineering, as well as medicine, economics and other fields,
# eg. for energies, concentrations, lengths, incomes, prices and other values.

# While the normal appears when we *add* many small independent effects, the log-normal appears (approximately) when we *multiply* many of them,
# each one being positive.

# The log-normal distribution has two parameters and its notation is $\text{LogNormal}(\mu, \sigma)$. Careful: they describe $\log(X)$, and not $X$ itself:

# * Mean of the logarithm ($\mu$): the mean of $\log(X)$. The median of $X$ is $e^\mu$, and its mean is $e^{\mu + \sigma^2 / 2}$
# * Standard Deviation of the logarithm ($\sigma$): the standard deviation of $\log(X)$

# Example: the income of a population.

x = range(0, 3; length=500)
f = Figure()
ax = Axis(f[1, 1]; xlabel="x", ylabel="Density")
for σ in [0.25, 0.5, 1]
    lines!(ax, x, pdf.(LogNormal(0, σ), x); label="σ = $σ")
end
axislegend(ax)
save(joinpath(@OUTPUT, "lognormal.svg"), f); # hide

# \figalt{Three curves over positive values. The larger the σ, the more asymmetric the curve and the longer its right tail}{lognormal}
# \center{*Log-Normal with $\mu=0$ and $\sigma = \{ 0.25, 0.5, 1 \}$*} \\

# ### Exponential

# The exponential distribution is the probability distribution of time between events
# that occur continuously and independently at a constant average rate.

# The exponential distribution has one parameter and its notation is $\text{Exponential}(\theta)$:

# * Scale ($\theta$): the mean of the distribution, *i.e.* the average time between events

# \warn{Many books use the rate $\lambda = \frac{1}{\theta}$ (how many events per unit of time) as the parameter, and write $\text{Exp}(\lambda)$.
# `Distributions.jl`, and these tutorials, use the **scale**: `Exponential(2)` has a mean of 2, and not of $\frac{1}{2}$.}

# Example: How long until the next earthquake. How long until the next bus arrives.

x = range(0, 5; length=500)
f = Figure()
ax = Axis(f[1, 1]; xlabel="x", ylabel="Density")
for θ in [0.5, 1, 2]
    lines!(ax, x, pdf.(Exponential(θ), x); label="θ = $θ")
end
axislegend(ax)
save(joinpath(@OUTPUT, "exponential.svg"), f); # hide

# \figalt{Three decreasing curves over positive values. The larger the scale θ, the slower they decrease}{exponential}
# \center{*Exponential with scale $\theta = \{ 0.5, 1, 2 \}$*} \\

# We will use it a lot as a prior for standard deviations, which cannot be negative, starting in [6. **Bayesian Linear Regression**](/pages/06_linear_reg/).

# ### Student-$t$ distribution

# Student-$t$ distribution appears when estimating the average of a population normally distributed in situations
# where the sample size is small and the population standard deviation is unknown.

# If we take a sample of $n$ observations from a normal distribution, then the distribution
# Student-$t$ with $\nu = n-1$ degrees of freedom can be defined as the distribution of the location of the
# sample mean relative to the true mean, divided by the standard deviation of the sample, after multiplying by
# the standardizing term $\sqrt{n}$.

# The Student-$t$ distribution is symmetrical and bell-shaped, like the normal distribution, but has longer tails,
# which means that it is more likely to produce values that are far from its center.

# The Student-$t$ distribution has one parameter and its notation is $\text{Student}(\nu)$:

# * Degrees of Freedom ($\nu$): controls how much it resembles a normal distribution

# In `Distributions.jl` it is called `TDist(ν)`, and it is centered on $0$ with a scale of $1$. To have another center $\mu$ and another scale $\sigma$ we just shift and stretch it:
# `μ + σ * TDist(ν)`. We will use this a lot. Note that $\sigma$ is not the standard deviation here, because the long tails make the standard deviation larger than the scale (and with $\nu \leq 2$ the tails are so long that the standard deviation is not even finite).

# Example: A database full of outliers.

x = range(-5, 5; length=500)
f = Figure()
ax = Axis(f[1, 1]; xlabel="x", ylabel="Density")
for ν in [2, 8, 30]
    lines!(ax, x, pdf.(TDist(ν), x); label="ν = $ν")
end
axislegend(ax)
save(joinpath(@OUTPUT, "tdist.svg"), f); # hide

# \figalt{Three bell-shaped curves centered on 0 that are very similar. The lower the ν, the lower the peak and the higher the tails}{tdist}
# \center{*Student-$t$ with $\nu = \{ 2, 8, 30 \}$*} \\

# It is hard to see the long tails in this figure, because the densities are very small there. A logarithmic scale helps. Here is the Student-$t$
# with $\nu = 2$ against a normal distribution:

x = range(-6, 6; length=500)
f = Figure()
ax = Axis(
    f[1, 1]; xlabel="x", ylabel="Density (log scale)", yscale=log10, yticks=LogTicks(-8:2:0)
)
lines!(ax, x, pdf.(Normal(0, 1), x); label="Normal")
lines!(ax, x, pdf.(TDist(2), x); label="Student-t, ν = 2")
axislegend(ax; position=:cb)
save(joinpath(@OUTPUT, "tails.svg"), f); # hide

# \figalt{Density of a normal and of a Student-t on a logarithmic scale. Far from the center the normal falls many orders of magnitude below the Student-t}{tails}
# \center{*The tails of the normal and of the Student-$t$*} \\

# What is the probability of a value farther than 5 from the center in each of them?

2 * ccdf(Normal(0, 1), 5), 2 * ccdf(TDist(2), 5)

# For the normal it is less than one in a million, so an observation like this is a disaster for a model that uses it. For the Student-$t$ it is almost 4%, nothing to worry about.

# This is why we will use it as a likelihood in [10. **Robust Bayesian Regression**](/pages/10_robust_reg/).

# ### Beta Distribution

# The beta distribution is a natural choice to model anything that is constrained to take values between 0 and 1.
# So it is a good candidate for probabilities and proportions.

# The beta distribution has two parameters and its notation is $\text{Beta}(a, b)$:

# * Shape parameter ($a$ or sometimes $\alpha$): controls how much the shape is shifted towards 1
# * Shape parameter ($b$ or sometimes $\beta$): controls how much the shape is shifted towards 0

# If $a = b = 1$ all values between 0 and 1 are equally likely. A good way to read the parameters is to start from this uniform distribution and add
# the successes to $a$ and the failures to $b$.

# Example: A basketball player has already scored 5 free throws while missing 3 in a total of 8 attempts.
# If we knew nothing about this player before the attempts, what we know now about the probability that the player scores a free throw is
# $\text{Beta}(1 + 5, 1 + 3) = \text{Beta}(6, 4)$.

x = range(0, 1; length=500)
f = Figure()
ax = Axis(f[1, 1]; xlabel="x", ylabel="Density")
for (a, b) in [(1, 1), (6, 4), (2, 3)]
    lines!(ax, x, pdf.(Beta(a, b), x); label="a = $a, b = $b")
end
axislegend(ax; position=:lt)
save(joinpath(@OUTPUT, "beta.svg"), f); # hide

# \figalt{Three curves between 0 and 1. A flat line for a = b = 1, a curve shifted towards 1 for a = 6 and b = 4, and another one shifted towards 0 for a = 2 and b = 3}{beta}
# \center{*Beta with different values of $a$ and $b$*} \\

# ## Distribution Zoo

# I did not cover all existing distributions. There is a whole plethora of probabilistic distributions.

# To access the entire "distribution zoo" use this tool from [Ben Lambert](https://ben-lambert.com/bayesian/)
# (statistician from *Imperial College of London*): <https://ben18785.shinyapps.io/distribution-zoo/>

# ## References

# Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013). Bayesian Data Analysis. Chapman and Hall/CRC.
#
# Gelman, A., Hill, J., & Vehtari, A. (2020). Regression and other stories. Cambridge University Press.
