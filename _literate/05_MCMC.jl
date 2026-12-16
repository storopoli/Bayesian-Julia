# # Markov Chain Monte Carlo (MCMC)

# The main computational barrier for Bayesian statistics is the denominator $P(\text{data})$ of the Bayes formula:

# $$ P(\theta \mid \text{data})=\frac{P(\theta) \cdot P(\text{data} \mid \theta)}{P(\text{data})} \label{bayes} $$

# In discrete cases we can turn the denominator into a sum over all values of the parameters. We start from the chain rule of probability:

# $$ P(A,B \mid C)=P(A \mid B,C) \times P(B \mid C) \label{chainrule} $$

# which here gives us $P(\text{data}, \theta) = P(\text{data} \mid \theta) \times P(\theta)$. Then we sum over all possible values of $\theta$.
# This is called marginalization:

# $$ P(\text{data})=\sum_{\theta} P(\text{data} \mid \theta) \times P(\theta) \label{discretemarginalization} $$

# However, in the continuous cases the denominator $P(\text{data})$ becomes a very large and complicated integral to calculate:

# $$ P(\text{data})=\int_{\theta} P(\text{data} \mid \theta) \times P(\theta)d \theta \label{continuousmarginalization} $$

# In many cases this integral becomes *intractable* (incalculable) and therefore we must find other ways to calculate
# the posterior probability $P(\theta \mid \text{data})$ in \eqref{bayes} without using the denominator $P(\text{data})$.

# ## What is the denominator $P(\text{data})$ for?

# Quick answer: to normalize the posterior in order to make it a valid probability distribution. This means that the probabilities
# of all possible values of $\theta$ must add up to 1:

# - in the case of discrete probability distribution:  $\sum_{\theta} P(\theta \mid \text{data}) = 1$
# - in the case of continuous probability distribution: $\int_{\theta} P(\theta \mid \text{data})d \theta = 1$

# ## What if we remove this denominator?

# When we remove the denominator $P(\text{data})$ we have that the posterior $P(\theta \mid \text{data})$ is **proportional** to the
# prior multiplied by the likelihood $P(\theta) \cdot P(\text{data} \mid \theta)$[^propto].

# $$ P(\theta \mid \text{data}) \propto P(\theta) \cdot P(\text{data} \mid \theta) \label{proptobayes} $$

# This [YouTube video](https://youtu.be/8FbqSVFzmoY) explains the denominator problem very well, see below:

# \youtube{8FbqSVFzmoY}{Why is it difficult to calculate the denominator of Bayes' rule in practice?}

# ## Markov Chain Monte Carlo (MCMC)

# This is where Markov Chain Monte Carlo comes in. MCMC is a broad class of computational tools for approximating integrals and generating samples from
# a posterior probability (Brooks, Gelman, Jones & Meng, 2011). MCMC is used when it is not possible to sample $\theta$ directly from the posterior
# distribution $P(\theta \mid \text{data})$. Instead, we sample in an iterative manner such that at each step of the process we expect the
# distribution from which we sample $P^* (\theta^* \mid \text{data})$ (here $*$ means simulated) to become increasingly similar to the posterior
# $P(\theta \mid \text{data})$. All of this is to eliminate the (often impossible) calculation of the denominator $P(\text{data})$.

# The idea is to define an ergodic Markov chain (roughly speaking, a chain that can reach every region, does not go around in fixed cycles, and
# has a stationary distribution that it approaches from wherever it starts) of which the set of possible states
# is the sample space and the stationary distribution is the distribution to be approximated (or sampled). Let $X_0, X_1, \dots, X_n$ be a
# simulation of the chain. The Markov chain converges to the stationary distribution from any initial state $X_0$: after a large enough number
# of iterations $r$, the distribution of the state $X_r$ will be similar to the stationary distribution, so we can use it as a sample.
# Markov chains have a property that the probability distribution of the next state depends only on the current state and not on the
# sequence of events that preceded: $P(X_{n+1}=x \mid X_{0},X_{1},X_{2},\ldots ,X_{n}) = P(X_{n+1}=x \mid X_{n})$. This property is
# called Markovian, after the mathematician [Andrey Markov](https://en.wikipedia.org/wiki/Andrey_Markov) (see figure below).
# Similarly, repeating this argument with $X_r$ as the starting point, we can use $X_{2r}$ as a sample, and so on.
# We can then use the state sequence $X_r, X_{2r}, X_{3r}, \dots$ as almost independent samples of the stationary distribution
# of the Markov chain. In practice we keep all the states after $X_r$: they are correlated with each other, but they are still
# samples from the stationary distribution, and further ahead we will measure how much that correlation costs us.

# ![Andrey Markov](/pages/images/andrey_markov.jpg)
#
# \center{*Andrey Markov*} \\

# The effectiveness of this approach depends on:

# 1. how big $r$ must be to ensure a suitably good sample; and

# 2. computational power required for each iteration of the Markov chain.

# In addition, it is customary to discard the first iterations of the algorithm as they are usually not representative
# of the distribution to be approximated. In the initial iterations of MCMC algorithms, generally the Markov chain is
# in a *warm-up* process[^warmup] and its state is far from ideal to start a reliable sampling. A common recommendation is
# to discard half of the iterations (Gelman, Carlin, Stern, Dunson, Vehtari, & Rubin, 2013). For example:
# if the Markov chain has 4,000 iterations, we discard the first 2,000 as warm-up.

# ### Monte Carlo Method

# Stanislaw Ulam (figure below), who participated in the Manhattan project and when trying to calculate the neutron diffusion
# process for the hydrogen bomb ended up creating a class of methods called **_Monte Carlo_**.

# ![Stanislaw Ulam](/pages/images/stanislaw.jpg)
#
# \center{*Stanislaw Ulam*} \\

# Monte Carlo methods have the underlying concept of using randomness to solve problems that can be deterministic in principle.
# They are often used in physical and mathematical problems and are most useful when it is difficult or impossible to use other approaches.
# Monte Carlo methods are used mainly in three classes of problems: optimization, numerical integration and generating sample from a
# probability distribution.

# The idea for the method came to Ulam while playing solitaire during his recovery from surgery, as he thought about playing hundreds
# of games to statistically estimate the probability of a successful outcome. As he himself mentions in Eckhardt (1987):
#
# > "The first thoughts and attempts I made to practice [the Monte Carlo method] were suggested by a question which occurred to me
# > in 1946 as I was convalescing from an illness and playing solitaires. The question was what are the chances that a Canfield solitaire
# > laid out with 52 cards will come out successfully? After spending a lot of time trying to estimate them by pure combinatorial
# > calculations, I wondered whether a more practical method than "abstract thinking" might not be to lay it out say one hundred times and
# > simply observe and count the number of successful plays. This was already possible to envisage with the beginning of the new era of
# > fast computers, and I immediately thought of problems of neutron diffusion and other questions of mathematical physics, and more
# > generally how to change processes described by certain differential equations into an equivalent form interpretable as a succession
# > of random operations. Later... [in 1946, I ] described the idea to John von Neumann and we began to plan actual calculations."

# Because it was secret, von Neumann and Ulam's work required a codename. A colleague of von Neumann and Ulam, Nicholas Metropolis
# (figure below), suggested using the name "Monte Carlo", which refers to Casino Monte Carlo in Monaco, where Ulam's uncle
# (Michał Ulam) borrowed money from relatives to gamble.

# ![Nicholas Metropolis](/pages/images/nicholas_metropolis.png)
#
# \center{*Nicholas Metropolis*} \\

# The [applications of the Monte Carlo method](https://en.wikipedia.org/wiki/Monte_Carlo_method#Applications) are numerous:
# physical sciences, engineering, climate change, computational biology, computer graphics, applied statistics, artificial intelligence,
# search and rescue, finance and business and law. In the scope of these tutorials we will focus on applied statistics and specifically
# in the context of Bayesian inference: providing a random sample of the posterior distribution.

# ### Simulations

# I will do some simulations to illustrate MCMC algorithms and techniques. So, here's the initial setup:

using CairoMakie
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))
using Distributions
using Random: seed!

seed!(123);

# Let's start with a toy problem of a multivariate normal distribution of $X$ and $Y$, where

# $$
# \begin{bmatrix}
# X \\
# Y
# \end{bmatrix} \sim \text{Multivariate Normal} \left(
# \begin{bmatrix}
# \mu_X \\
# \mu_Y
# \end{bmatrix}, \mathbf{\Sigma}
# \right) \\
# \mathbf{\Sigma} =
# \begin{pmatrix}
# \sigma^2_{X} & \sigma_{X}\sigma_{Y} \rho \\
# \sigma_{X}\sigma_{Y} \rho & \sigma^2_{Y}
# \end{pmatrix}
# \label{mvnormal}
# $$

# If we assign $\mu_X = \mu_Y = 0$ and $\sigma_X = \sigma_Y = 1$ (mean 0 and standard deviation 1
# for both $X$ and $Y$), we have the following formulation from \eqref{mvnormal}:

# $$
# \begin{bmatrix}
# X \\
# Y
# \end{bmatrix} \sim \text{Multivariate Normal} \left(
# \begin{bmatrix}
# 0 \\
# 0
# \end{bmatrix}, \mathbf{\Sigma}
# \right), \\
# \mathbf{\Sigma} =
# \begin{pmatrix}
# 1 & \rho \\
# \rho & 1
# \end{pmatrix}
# \label{stdmvnormal}
# $$

# All that remains is to assign a value for $\rho$ in \eqref{stdmvnormal} for the correlation between $X$ and $Y$.
# For our example we will use correlation of 0.8 ($\rho = 0.8$):

# $$
# \mathbf{\Sigma} =
# \begin{pmatrix}
# 1 & 0.8 \\
# 0.8 & 1
# \end{pmatrix}
# \label{Sigma}
# $$

μ = [0, 0]
Σ = [1 0.8; 0.8 1]

mvnormal = MvNormal(μ, Σ)

# This distribution plays the role of the posterior: $X$ and $Y$ are our two parameters $\theta_1$ and $\theta_2$.
# Of course we don't need MCMC to sample from a normal distribution. But since we know the right answer,
# we can check whether our samplers find it.

# In the figure below it is possible to see a contour plot of the PDF of a multivariate normal distribution composed of two normal
# variables $X$ and $Y$, both with mean 0 and standard deviation 1.
# The correlation between $X$ and $Y$ is $\rho = 0.8$:

x = -3:0.05:3
y = -3:0.05:3
dens_mvnormal = [pdf(mvnormal, [i, j]) for i in x, j in y]
f, ax, c = contourf(
    x,
    y,
    dens_mvnormal;
    axis=(; xlabel=L"X", ylabel=L"Y", aspect=1),
    figure=(; size=(560, 450)),
)
Colorbar(f[1, 2], c; label="PDF")
save(joinpath(@OUTPUT, "contour_mvnormal.svg"), f); # hide

# \figalt{Contour plot of the bivariate normal density: tilted ellipses around zero, longer along the diagonal}{contour_mvnormal}
# \center{*Contour Plot of the PDF of a Multivariate Normal Distribution*} \\

# Also a surface plot can be seen below for you to get a 3-D intuition of what is going on:

f, ax, s = surface(
    x,
    y,
    dens_mvnormal;
    axis=(type=Axis3, xlabel=L"X", ylabel=L"Y", zlabel="PDF", azimuth=pi / 8),
)
save(joinpath(@OUTPUT, "surface_mvnormal.png"), f; px_per_unit=2); # hide

# \figalt{3-D surface of the bivariate normal density: a single hill stretched along the diagonal}{surface_mvnormal}
# \center{*Surface Plot of the PDF of a Multivariate Normal Distribution*} \\

# ### Metropolis and Metropolis-Hastings

# The first MCMC algorithm widely used to generate samples from Markov chain originated in physics in the 1950s
# (at Los Alamos, the laboratory of the Manhattan project) and is called **Metropolis**
# (Metropolis, Rosenbluth, Rosenbluth, Teller, & Teller, 1953) in honor of the first author [Nicholas Metropolis](https://en.wikipedia.org/wiki/Nicholas_Metropolis)
# (figure above). In summary, the Metropolis algorithm is an adaptation of a random walk with
# an acceptance/rejection rule to converge to the target distribution.

# The Metropolis algorithm uses a **proposal distribution** $J_t(\theta^* \mid \theta^{t-1})$ ($J$ stands for *jumping distribution*
# and $t$ indicates which state of the Markov chain we are in) to define next values of the distribution
# $P^*(\theta^* \mid \text{data})$. This distribution must be symmetrical:

# $$ J_t (\theta^* \mid \theta^{t-1}) = J_t(\theta^{t-1} \mid \theta^*) \label{symjump} $$

# In the 1970s, a generalization of the Metropolis algorithm emerged that **does not** require that the proposal distributions
# be symmetric. The generalization was proposed by [Wilfred Keith Hastings](https://en.wikipedia.org/wiki/W._K._Hastings)
# (Hastings, 1970) (figure below) and is called **Metropolis-Hastings algorithm**.

# ![Wilfred Hastings](/pages/images/hastings.jpg)
#
# \center{*Wilfred Hastings*} \\

# #### Metropolis Algorithm

# The essence of the algorithm is a random walk through the parameters' sample space, where the probability of the Markov chain
# accepting a proposed state is defined as:

# $$ P_{\text{change}} = \min \left( {\frac{P (\theta_{\text{proposed}} \mid \text{data})}{P (\theta_{\text{current}} \mid \text{data})}}, 1 \right) \label{proposal} $$

# Notice that the denominator $P(\text{data})$ of the Bayes formula is the same above and below the fraction line, so it cancels out.
# This is the trick: we only need the prior multiplied by the likelihood. There are two situations:

# 1. When the posterior probability of the parameters proposed by the random walk is **greater** than that of the parameters of the current state, we change with 100% probability: the ratio is greater than 1 and the function $\min$ chooses the value 1.
# 2. When the posterior probability of the parameters proposed by the random walk is **less** than that of the parameters of the current state, we change with a probability equal to the ratio. For example, if the proposed state is half as probable as the current one, we accept it 50% of the time.

# At each iteration of the Metropolis algorithm, whether the Markov chain changes state or not, we record the parameter
# $\theta$. That is, if the chain does not change to a new state, $\theta$ will be recorded twice (or
# more if the chain stays longer in the same state).

# The Metropolis-Hastings algorithm can be described in the following way [^metropolis] ($\theta$ is the parameter, or set of
# parameters, of interest and $y$ is the data):

# 1. Define a starting point $\theta^0$ of which $p(\theta^0 \mid y) > 0$, or sample it from an initial distribution $p_0(\theta)$. $p_0(\theta)$ can be a normal distribution or a prior distribution of $\theta$ ($p(\theta)$).
#
# 2. For $t = 1, 2, \dots$:

# 2.1. Sample a proposed $\theta^*$ from a proposal distribution in time $t$, $J_t (\theta^* \mid \theta^{t-1})$.

# 2.2. Calculate the ratio of probabilities. For **Metropolis**:

# $$ r = \frac{p(\theta^* \mid y)}{p(\theta^{t-1} \mid y)} $$

# and for **Metropolis-Hastings**, which corrects for the asymmetry of the proposal distribution:

# $$ r = \frac{p(\theta^* \mid y) / J_t(\theta^* \mid \theta^{t-1})}{p(\theta^{t-1} \mid y) / J_t(\theta^{t-1} \mid \theta^*)} $$

# 2.3. Assign:

# $$
# \theta^t =
# \begin{cases}
# \theta^* & \text{with probability } \min (r, 1) \\
# \theta^{t-1} & \text{otherwise}
# \end{cases}
# $$

# #### Limitations of the Metropolis Algorithm

# The limitations of the Metropolis-Hastings algorithm are mainly computational. With randomly generated proposals,
# it usually takes a large number of iterations to enter areas of higher (more likely) posterior densities, and there is a
# dilemma in the size of the jumps. Small jumps are almost always accepted but explore slowly, large jumps are
# almost always rejected. For random-walk proposals in idealized high-dimensional problems, the best compromise accepts only about 23% of the proposals (Roberts, Gelman & Gilks, 1997).
# In lower-dimensional situations, the increased computational power can compensate for the lower efficiency to some extent.
# But in higher-dimensional and more complex modeling situations, bigger and faster computers alone are rarely
# enough to overcome the challenge.

# #### Metropolis -- Implementation

# In our toy example we will assume that $J_t (\theta^* \mid \theta^{t-1})$ is symmetric, thus
# $J_t(\theta^* \mid \theta^{t-1}) = J_t (\theta^{t-1} \mid \theta^*)$, so I'll just implement
# the Metropolis algorithm (not the Metropolis-Hastings algorithm).

# Below I created a Metropolis sampler for our toy example. At the end it prints the acceptance rate of
# the proposals. Here I am using the same proposal distribution for both $X$ and $Y$: a uniform distribution
# around the current value, that goes at most `width` to each side:

# $$
# \begin{aligned}
# x_{\text{proposed}} &\sim \text{Uniform} \left( x_{\text{current}} - \text{width}, x_{\text{current}} + \text{width} \right) \\
# y_{\text{proposed}} &\sim \text{Uniform} \left( y_{\text{current}} - \text{width}, y_{\text{current}} + \text{width} \right)
# \end{aligned}
# $$

# I will use the `logpdf()` function from `Distributions.jl` to calculate the log of the PDF of the proposed and current $\theta$s. It is easier to work with
# probability logs than with the absolute values[^numerical]. Mathematically we will compute:

# $$
# \begin{aligned}
# r &= \frac{
# \operatorname{PDF}\left(
# \begin{bmatrix}
# x_{\text{proposed}} \\
# y_{\text{proposed}}
# \end{bmatrix}
# \,\Bigg|\,
# \begin{bmatrix}
# \mu_X \\
# \mu_Y
# \end{bmatrix}, \mathbf{\Sigma}
# \right)}
# {
# \operatorname{PDF}\left(
# \begin{bmatrix}
# x_{\text{current}} \\
# y_{\text{current}}
# \end{bmatrix}
# \,\Bigg|\,
# \begin{bmatrix}
# \mu_X \\
# \mu_Y
# \end{bmatrix}, \mathbf{\Sigma}
# \right)}\\
# &=\frac{\operatorname{PDF}_{\text{proposed}}}{\operatorname{PDF}_{\text{current}}}\\
# &= \exp\Big(
# \log\left(\operatorname{PDF}_{\text{proposed}}\right)
# -
# \log\left(\operatorname{PDF}_{\text{current}}\right)
# \Big)
# \end{aligned}
# $$

# Here is a simple implementation in Julia:

function metropolis(target, S, width; start=[-2.5, 2.5])
    draws = zeros(S, 2)
    draws[1, :] = start
    accepted = 0
    for s in 2:S
        θ = draws[s - 1, :]                        # current state
        θ_ = θ + rand(Uniform(-width, width), 2)   # proposed state
        r = exp(logpdf(target, θ_) - logpdf(target, θ))
        if r > rand()
            draws[s, :] = θ_
            accepted += 1
        else
            draws[s, :] = θ
        end
    end
    println("Acceptance rate is: $(round(accepted / (S - 1); digits=3))")
    return draws
end

# `rand()` without arguments is a uniform draw between 0 and 1, so `r > rand()` happens with probability $\min(r, 1)$.

# Now let's run our `metropolis()` algorithm for the bivariate normal case with
# `S = 10_000` and `width = 2.75`. Our target is the `mvnormal` that we defined above:

S = 10_000
width = 2.75

X_met = metropolis(mvnormal, S, width);

# Take a quick peek into `X_met`, we'll see it's a matrix of $X$ and $Y$ values as columns and the time $t$ as rows.
# A row that repeats the previous one is a rejected proposal:

X_met[1:10, :]

# Also note that only around 20% of the proposals were accepted. This depends on our choice of `width`. Try it with a smaller `width`
# and the acceptance rate goes up, but the steps get smaller. So a high acceptance rate is not a goal in itself.

# The first draws are not representative of the target: the chain started at $(-2.5, 2.5)$, which is a very
# improbable place. So we discard the first 1,000 iterations as warm-up:

warmup = 1_000
draws_met = X_met[(warmup + 1):end, :];

# Now we can summarize our Markov chain. Besides the mean and the standard deviation, I want to know how much information
# the chain carries. Each state of a Markov chain looks like the previous one, so 9,000 correlated draws are worth less than
# 9,000 independent draws. The **effective sample size** (ESS) tells us how much less: it is, roughly, the number of *independent* draws that would
# tell us as much about the center of the distribution. We get it from the `ess()` function of `FlexiChains.jl`[^flexichains].
# Dividing the ESS by the number of draws gives us the efficiency of the sampler:

# $$ \text{efficiency} = \frac{\text{ESS}}{\text{draws}} \label{ESS} $$

using DataFrames
using FlexiChains: ess

function summarize(draws)
    return DataFrame(;
        parameter=["X", "Y"],
        mean=mean.(eachcol(draws)),
        std=std.(eachcol(draws)),
        ess=ess.(eachcol(draws)),
        efficiency=ess.(eachcol(draws)) ./ size(draws, 1),
    )
end

summarize(draws_met)

# Both `X` and `Y` have mean close to 0 and standard deviation close to 1 (which
# are the theoretical values). The correlation should be close to 0.8:

cor(draws_met)[1, 2]

# But look at the `efficiency` column: less than 10%. Our 9,000 draws are worth only some hundreds of independent draws.
# Which, in my honest opinion, *sucks*...(😂)

# ##### Metropolis -- Visual Intuition

# I believe that a good visual intuition, even if you have not understood any mathematical formula, is the key for you to start a
# fruitful learning journey. So I made some animations!

# All of them use the same background: an ellipse that represents
# the 90% HPD of our toy example's bivariate normal distribution.
# `HPD` stands for *Highest Posterior Density*: the smallest region that holds 90% of the probability.
# For a normal distribution it is a circle that was stretched and tilted by the covariance matrix, and this is
# what `cholesky(Σ).L` does below:

using LinearAlgebra: cholesky

function hpd_ellipse(μ, Σ; prob=0.9)
    radius = sqrt(quantile(Chisq(2), prob))
    L = cholesky(Σ).L
    return [Point2f(μ + radius * L * [cos(t), sin(t)]) for t in range(0, 2π; length=100)]
end

function target_axis(position; title="")
    ax = Axis(
        position;
        title,
        xlabel=L"\theta_1",
        ylabel=L"\theta_2",
        limits=(-4, 4, -4, 4),
        aspect=1,
    )
    lines!(ax, hpd_ellipse(μ, Σ); color=:black, label="90% HPD")
    return ax
end

# The function below animates one or more Markov chains. Each frame shows one more iteration. `frame` is an `Observable`:
# when its value changes, Makie redraws everything that depends on it.

function animate(file, chains; framerate=5)
    f = Figure(; size=(580, 450))
    ax = target_axis(f[1, 1])
    frame = Observable(1)
    for (i, draws) in enumerate(chains)
        path = @lift(Point2f.(eachrow(draws[1:($frame), :])))
        color = (Makie.wong_colors()[i], 0.5)
        scatterlines!(ax, path; color, linewidth=1.5, label="chain $i")
    end
    Legend(f[1, 2], ax)
    return record(f, file, axes(first(chains), 1); framerate) do s
        frame[] = s
    end
end;

# The animation in figure below shows the first 100 iterations of the Metropolis algorithm used to generate `X_met`.
# Note that in several iterations the proposal is rejected and nothing moves: the algorithm records the parameters $\theta_1$ and $\theta_2$
# of the previous state once more.

animate(joinpath(@OUTPUT, "met_anim.gif"), [X_met[1:100, :]]);

# \figalt{Animation of one Metropolis chain jumping from the upper left corner into the 90% ellipse, with pauses when proposals are rejected}{met_anim}
# \center{*Animation of the First 100 Iterations of the Metropolis Algorithm*} \\

# Now let's take a look at the draws after the warm-up of 1,000 iterations. First the first 1,000 of them, and then all the 9,000:

function plot_draws(draws)
    f = Figure(; size=(800, 430))
    for (i, n) in enumerate([1_000, size(draws, 1)])
        ax = target_axis(f[1, i]; title="$n draws after warm-up")
        scatter!(ax, draws[1:n, :]; color=(:red, 0.2), markersize=5)
        axislegend(ax; position=:rb)
    end
    return f
end

f = plot_draws(draws_met)
save(joinpath(@OUTPUT, "met_draws.png"), f; px_per_unit=2); # hide

# \figalt{Two scatter plots with 1,000 and 9,000 Metropolis draws filling the 90% ellipse, with dark dots where the chain stayed for several iterations}{met_draws}
# \center{*Draws from the Metropolis Algorithm after warm-up*} \\

# The dark dots are places where the chain stayed for several iterations, because the proposals were rejected.

# ### Gibbs

# To circumvent the problem of low acceptance rate of the Metropolis (and Metropolis-Hastings) algorithm,
# we can use the Gibbs algorithm, which does not have an acceptance/rejection rule for new proposals
# to change the state of the Markov chain. **All proposals are accepted**.

# The algorithm was described by brothers Stuart and Donald Geman in 1984 (Geman & Geman, 1984). They named it after
# the physicist Josiah Willard Gibbs (figure below), about eight decades after his death, because of
# an analogy between their problem and statistical physics: the distributions that they were sampling from are known as Gibbs distributions.

# ![Josiah Gibbs](/pages/images/josiah_gibbs.jpg)
#
# \center{*Josiah Gibbs*} \\

# The Gibbs algorithm is very useful in multidimensional sample spaces. It is also known as **alternating conditional sampling**, since we always sample
# a parameter **conditioned** on the current values of the other parameters.

# The Gibbs algorithm can be seen as a **special case** of the Metropolis-Hastings algorithm (Gelman, 1992). The proposal for each parameter
# is its own posterior distribution given the other parameters. With such a proposal the ratio $r$ is always 1, and that is why all proposals
# are accepted.

# #### Gibbs Algorithm

# The essence of Gibbs' algorithm is an iterative sampling of parameters conditioned on the other parameters
# $P(\theta_1 \mid \theta_2, \dots, \theta_n, \text{data})$.

# Gibbs's algorithm can be described in the following way[^gibbs] ($\theta_1, \dots, \theta_n$ are the parameters
# of interest and $y$ is the data):

# 1. Find the conditional posterior distribution of each parameter given all the others: $p(\theta_1 \mid \theta_2, \dots, \theta_n, y)$, and so on.

# 2. Define a starting point $\theta^0_1, \theta^0_2, \dots, \theta^0_n$. We usually sample it from a normal distribution or from the prior distribution of the parameters.

# 3. For $t = 1, 2, \dots$:

# $$
# \begin{aligned}
# \theta^t_1 &\sim p(\theta_1 \mid \theta^{t-1}_2, \theta^{t-1}_3, \dots, \theta^{t-1}_n, y) \\
# \theta^t_2 &\sim p(\theta_2 \mid \theta^{t}_1, \theta^{t-1}_3, \dots, \theta^{t-1}_n, y) \\
# &\vdots \\
# \theta^t_n &\sim p(\theta_n \mid \theta^{t}_1, \theta^{t}_2, \dots, \theta^{t}_{n-1}, y)
# \end{aligned}
# $$

# Pay attention to the superscripts: as soon as a parameter is updated, the following ones already use its new value.

# #### Limitations of the Gibbs Algorithm

# The main limitation of the Gibbs algorithm is the alternating conditional sampling itself.

# In our Metropolis algorithm we propose a new value for all the parameters at once. As you saw in the Metropolis' figures,
# in a 2-D space (as is our example's bivariate
# normal distribution), when there is a change of state in the Markov chain, the new location changes
# both $\theta_1$ and $\theta_2$, causing **diagonal** movement in the 2-D sample space.

# In the case of the Gibbs algorithm, in our toy example, this movement occurs only in a single parameter,
# *i.e* single dimension, as we sample sequentially and conditionally on the other parameter. This causes **horizontal**
# movements (in the case of $\theta_1$) and **vertical movements** (in the case of $\theta_2$), but never
# diagonal movements like the ones we saw in the Metropolis algorithm. If the parameters are strongly correlated, the posterior is a narrow
# diagonal ridge, and it takes a lot of tiny horizontal and vertical steps to walk along it.

# #### Gibbs -- Implementation

# Here are some new things compared to the Metropolis algorithm implementation. To conditionally
# sample the parameters $P(\theta_1 \mid \theta_2)$ and $P(\theta_2 \mid \theta_1)$ of a bivariate normal distribution, we need
# two new variables `β` and `λ`. They are regression slopes: the correlation between $X$ and $Y$ ($\theta_1$
# and $\theta_2$ respectively) scaled by the ratio of their standard deviations. We also need the standard deviation
# that is left in one parameter once we know the other one:

# $$
# \begin{aligned}
# \beta &= \rho \cdot \frac{\sigma_Y}{\sigma_X} \\
# \lambda &= \rho \cdot \frac{\sigma_X}{\sigma_Y} \\
# \sigma_{Y \mid X} &= \sigma_Y \sqrt{1 - \rho^2} \\
# \sigma_{X \mid Y} &= \sigma_X \sqrt{1 - \rho^2} \\
# \theta_1 \mid \theta_2 &\sim \text{Normal} \bigg( \mu_X + \lambda \cdot (\theta_2 - \mu_Y), \sigma_{X \mid Y} \bigg) \\
# \theta_2 \mid \theta_1 &\sim \text{Normal} \bigg( \mu_Y + \beta \cdot (\theta_1 - \mu_X), \sigma_{Y \mid X} \bigg)
# \end{aligned}
# $$

# As everywhere in these tutorials, $\text{Normal}(\mu, \sigma)$ takes a mean and a standard deviation, just like `Normal(μ, σ)` in `Distributions.jl`.

function gibbs(S, ρ; μ_x=0, μ_y=0, σ_x=1, σ_y=1, start=[-2.5, 2.5])
    β = ρ * σ_y / σ_x
    λ = ρ * σ_x / σ_y
    σ_y_given_x = σ_y * sqrt(1 - ρ^2)
    σ_x_given_y = σ_x * sqrt(1 - ρ^2)
    draws = zeros(S, 2)
    draws[1, :] = start
    for s in 2:S
        x, y = draws[s - 1, :]
        if iseven(s)
            y = rand(Normal(μ_y + β * (x - μ_x), σ_y_given_x))
        else
            x = rand(Normal(μ_x + λ * (y - μ_y), σ_x_given_y))
        end
        draws[s, :] = [x, y]
    end
    return draws
end

# Generally a Gibbs sampler is not implemented in this way. Here I coded the Gibbs algorithm so that each row updates only one parameter.
# Normally one iteration updates all the parameters. I did it on purpose because I want
# to show in the animations the real trajectory of the Gibbs sampler in the sample space (vertical and horizontal, not diagonal).
# So to have the same 10,000 iterations as before I will ask `gibbs()` for double the amount of `S` (20,000 rows in total).
# Also take notice that there is no acceptance/rejection rule here.

ρ = 0.8

X_gibbs = gibbs(S * 2, ρ);

# As before let's take a quick peek into `X_gibbs`, we'll see it's a matrix of $X$ and $Y$ values as columns. Only one of them changes from one row to the next:

X_gibbs[1:10, :]

# Again, we discard the first 1,000 iterations (2,000 rows) as warm-up. From there on we take every second row, so that each draw is one
# full iteration, with both parameters updated:

draws_gibbs = X_gibbs[(2 * warmup + 1):2:end, :]
summarize(draws_gibbs)

#

cor(draws_gibbs)[1, 2]

# Both `X` and `Y` have mean close to 0, standard deviation close to 1 and correlation close to 0.8.
# The efficiency is now a little over 20%, more than twice what we had with Metropolis, without any `width` to choose.
# For this toy problem we can even calculate what to expect: $\frac{1 - \rho^2}{1 + \rho^2} \approx 0.22$. Put a $\rho$ closer to 1 in
# this formula and you will see the limitation of Gibbs: with $\rho = 0.99$ the efficiency is only 1%.

# ##### Gibbs -- Visual Intuition

# Oh yes, we have animations for Gibbs also!

# The animation in figure below shows the first 100 iterations (200 moves) of the Gibbs algorithm used to generate `X_gibbs`.
# Note that there are no rejections now, so the chain moves in every frame, but only horizontally or vertically.

animate(joinpath(@OUTPUT, "gibbs_anim.gif"), [X_gibbs[1:200, :]]; framerate=10);

# \figalt{Animation of one Gibbs chain moving only horizontally and vertically inside the 90% ellipse}{gibbs_anim}
# \center{*Animation of the First 100 Iterations of the Gibbs Algorithm*} \\

# And here are the draws after warm-up:

f = plot_draws(draws_gibbs)
save(joinpath(@OUTPUT, "gibbs_draws.png"), f; px_per_unit=2); # hide

# \figalt{Two scatter plots with 1,000 and 9,000 Gibbs draws filling the 90% ellipse}{gibbs_draws}
# \center{*Draws from the Gibbs Algorithm after warm-up*} \\

# ### What happens when we run Markov chains in parallel?

# Since the Markov chains are **independent**, we can run them in **parallel**. It is a good idea to
# **define different starting points for each Markov chain**: if chains that started far from each other end up
# exploring the same region, we have more reasons to trust them. We will use the same toy example of a bivariate normal
# distribution $X$ and $Y$ that we used in the previous examples, but now with **4 Markov chains
# with different starting points**[^markovparallel].

# First, let's define 4 different pairs of starting points, one in each corner:

starts = [[-2.5, 2.5], [2.5, 2.5], [-2.5, -2.5], [2.5, -2.5]]

# Also, I will restrict this simulation to 100 iterations:

S_parallel = 100

chains_met = [metropolis(mvnormal, S_parallel, width; start) for start in starts];

# The acceptance rates now vary more from chain to chain.
# This is due to the low number of iterations (only 100 for each Markov chain). In longer chains we would see
# all of them close to the 20% of the previous example.

# Now let's take a look on how those 4 Metropolis Markov chains sample the parameter space starting from different positions.
# Each chain has its own color, so that we can see their different behavior:

animate(joinpath(@OUTPUT, "parallel_met.gif"), chains_met);

# \figalt{Animation of four Metropolis chains that start in the four corners and end up in the same ellipse}{parallel_met}
# \center{*Animation of 4 Parallel Metropolis Markov Chains*} \\

# Now we'll do the same for Gibbs, with the same starting points:

chains_gibbs = [gibbs(S_parallel * 2, ρ; start) for start in starts];

animate(joinpath(@OUTPUT, "parallel_gibbs.gif"), chains_gibbs; framerate=10);

# \figalt{Animation of four Gibbs chains that start in the four corners and end up in the same ellipse}{parallel_gibbs}
# \center{*Animation of 4 Parallel Gibbs Markov Chains*} \\

# No matter where they start, all the chains end up in the same ellipse. This is what we want to see.

# ## Hamiltonian Monte Carlo -- HMC

# The problems of low acceptance rates of proposals for Metropolis techniques and the low performance of the Gibbs algorithm
# in multidimensional problems (in which the posterior's topology is quite complex) led to the emergence of a new MCMC technique
# using Hamiltonian dynamics (in honor of the Irish physicist [William Rowan Hamilton](https://en.wikipedia.org/wiki/William_Rowan_Hamilton)
# (1805-1865) (figure below)). The name for this technique is *Hamiltonian Monte Carlo* -- HMC.

# ![William Rowan Hamilton](/pages/images/hamilton.png)
#
# \center{*William Rowan Hamilton*} \\

# The HMC is an adaptation of the Metropolis technique and employs a guided scheme for generating new proposals:
# this improves the proposal's acceptance rate and, consequently, efficiency. More specifically, the HMC uses
# the gradient of the log posterior to guide each proposal along the shape of the posterior, so that it can land far away from the current
# state and still be accepted. As a result, a Markov chain with a well-adjusted HMC algorithm will accept proposals at a much higher
# rate than the traditional Metropolis algorithm.

# HMC was first described in the physics literature (Duane, Kennedy, Pendleton & Roweth, 1987) (which they called the
# *"Hybrid" Monte Carlo* -- HMC). Soon after, HMC was applied to statistical problems by Neal (1994), and with time
# the name changed to *Hamiltonian Monte Carlo* -- HMC. For an in-depth discussion regarding HMC (which is not the focus of this tutorial),
# I recommend Neal (2011) and Betancourt (2017).

# HMC uses Hamiltonian dynamics applied to particles exploring the topology of a posterior density. As a rule of thumb from idealized
# high-dimensional problems, the best acceptance rate is around 23% for Metropolis (Roberts et al., 1997) and around 65% for HMC (Beskos et al., 2013; Neal, 2011). In addition to better
# exploring the posterior's topology, HMC is usually much more efficient than Metropolis and
# suffers much less than Gibbs from the correlation between parameters.

# For each component $\theta_j$, the HMC adds a momentum variable $\phi_j$. The posterior density $P(\theta \mid y)$
# is augmented by an independent distribution $P(\phi)$ of the momentum, thus defining a joint distribution:

# $$ P(\theta, \phi \mid y) = P(\phi) \cdot P(\theta \mid y) \label{hmcjoint} $$

# You can think of a marble that rolls inside a bowl. The bowl is the posterior turned upside down: the bottom is the region
# with the highest density. At each iteration we give the marble a push in a random direction (the momentum), let it roll for a while,
# and propose the place where it stopped. The slope of the bowl, which is the *gradient*, bends the path of the marble.
# When it climbs a wall it slows down and returns, so it hardly ever ends in very improbable places. But it does not simply fall to the bottom
# either, because of the push. In the Metropolis algorithm, the proposals are centered on the current position and know nothing
# about the shape of the bowl.

# For high-dimensional posterior densities that have *narrow diagonal valleys* and even *curved valleys*,
# the HMC dynamics will find proposed positions that are much more **promising** than a naive symmetric proposal distribution,
# and more promising than the Gibbs sampling, which can only move parallel to the axes.

# The probability of the Markov chain accepting a proposal in the HMC algorithm is defined as:

# $$
# P_{\text{change}} = \min\left({\frac{P(\theta_{\text{proposed}} \mid \text{data}) \cdot
# P(\phi_{\text{proposed}})}{P(\theta_{\text{current}} \mid \text{data})\cdot P(\phi_{\text{current}})}}, 1\right) \label{hmcproposal}
# $$

# where $\phi$ is the momentum.

# ### Momentum Distribution -- $P(\phi)$

# We normally give $\phi$ a normal multivariate distribution with a mean of 0 and a covariance of $\mathbf{M}$, a "mass matrix".
# To keep things a little bit simpler, we use a diagonal mass matrix $\mathbf{M}$. This makes the components of $\phi$ independent,
# each one with variance $M_{jj}$: $\phi_j \sim \text{Normal}(0, \sqrt{M_{jj}})$.

# ### HMC Algorithm

# The HMC algorithm is very similar to the Metropolis algorithm but with the inclusion of the momentum $\phi$, which is updated
# by the gradient of the log posterior:

# 1. Sample $\phi$ from a $\text{Multivariate Normal}(0, \mathbf{M})$.

# 2. Starting from the current $\theta$, move $\theta$ and $\phi$ together with $L$ *leapfrog steps*, each scaled by a factor $\epsilon$. In a *leapfrog step*, both $\theta$ and $\phi$ are changed, in relation to each other. Repeat the following steps $L$ times:

# 2.1. Use the gradient of log posterior of $\theta$ to produce a *half-step* of $\phi$:

# $$\phi \leftarrow \phi + \frac{1}{2} \epsilon \frac{d \log p(\theta \mid y)}{d \theta}$$

# 2.2 Use the momentum vector $\phi$ to update the parameter vector $\theta$:

# $$ \theta \leftarrow \theta + \epsilon \mathbf{M}^{-1} \phi $$

# 2.3. Use again the gradient of log posterior of $\theta$ to another *half-step* of $\phi$:

# $$ \phi \leftarrow \phi + \frac{1}{2} \epsilon \frac{d \log p(\theta \mid y)}{d \theta} $$

# 3. Assign $\theta^{t-1}$ and $\phi^{t-1}$ as the values of the parameter vector and the momentum vector, respectively, at the beginning of the *leapfrog* process (step 2) and $\theta^*$ and $\phi^*$ as the values after $L$ steps. As an acceptance/rejection rule calculate:

# $$ r = \frac{p(\theta^* \mid y) p(\phi^*)}{p(\theta^{t-1} \mid y) p(\phi^{t-1})} $$

# 4. Assign:

# $$\theta^t =
# \begin{cases}
# \theta^* & \text{with probability } \min (r, 1) \\
# \theta^{t-1} & \text{otherwise}
# \end{cases}$$

# ### HMC -- Implementation

# Alright let's code the HMC algorithm for our toy example's bivariate normal distribution. We'll need the gradient of the log posterior,
# and for this I am using the `gradient()` function from
# [`ForwardDiff.jl`](https://github.com/JuliaDiff/ForwardDiff.jl) (Revels, Lubin & Papamarkou, 2016)
# which is Julia's package for forward mode auto differentiation (autodiff).
# The `gradient()` function accepts a function $f$ and a vector $\mathbf{x}$, and
# returns the gradient $\nabla f(\mathbf{x})$.
# This is one of the advantages of Julia: I don't need to derive by hand the gradient of the `logpdf()` of our distribution, and the same
# works for the other continuous distributions from `Distributions.jl`. You can also try reverse mode autodiff with
# [`ReverseDiff.jl`](https://github.com/JuliaDiff/ReverseDiff.jl) if you want to.
# Let me show you an example of a gradient of a log PDF
# evaluated at some value. I will use our `mvnormal` bivariate normal distribution as an example and evaluate its gradient
# at $x = 1$ and $y = -1$:

using ForwardDiff: gradient

gradient(θ -> logpdf(mvnormal, θ), [1, -1])

# So at the point $(1, -1)$ the partial derivative of the log PDF with respect to $x$ is $-5$
# and with respect to $y$ is $5$. In other words, the log PDF grows if we decrease $x$ and increase $y$, which is the way back to the
# ridge where most of the probability is.

# First the leapfrog steps. I use the identity matrix as the mass matrix $\mathbf{M}$, so $\mathbf{M}^{-1} \phi$ is just $\phi$.
# There is one shortcut: the half-step of $\phi$ that ends a leapfrog step and the half-step that begins the next one use the same gradient,
# so I do both at once as a full step.

function leapfrog(target, θ, ϕ; L, ϵ)
    ∇(θ) = gradient(q -> logpdf(target, q), θ)
    ϕ += ϵ / 2 * ∇(θ)    # first half-step of ϕ
    for l in 1:(L - 1)
        θ += ϵ * ϕ
        ϕ += ϵ * ∇(θ)    # two half-steps of ϕ
    end
    θ += ϵ * ϕ
    ϕ += ϵ / 2 * ∇(θ)    # last half-step of ϕ
    return θ, ϕ
end

# And now the sampler[^reversible], which looks a lot like `metropolis()`:

function hmc(target, S; L, ϵ, start=[-2.5, 2.5])
    momentum = MvNormal([0, 0], [1 0; 0 1])
    log_p(θ, ϕ) = logpdf(target, θ) + logpdf(momentum, ϕ)
    draws = zeros(S, 2)
    draws[1, :] = start
    accepted = 0
    for s in 2:S
        θ = draws[s - 1, :]                        # current state
        ϕ = rand(momentum)                         # new random momentum
        θ_, ϕ_ = leapfrog(target, θ, ϕ; L, ϵ)      # proposed state
        r = exp(log_p(θ_, ϕ_) - log_p(θ, ϕ))
        if r > rand()
            draws[s, :] = θ_
            accepted += 1
        else
            draws[s, :] = θ
        end
    end
    println("Acceptance rate is: $(round(accepted / (S - 1); digits=3))")
    return draws
end

# Before running it, let's see what these leapfrog steps do. Below I start at the same point (the black dot) 5 times,
# each time with a different random momentum $\phi$, and draw the position after each one of the $L = 10$ steps:

θ_start = [-1.5, -1.5]
f = Figure(; size=(500, 500))
ax = target_axis(f[1, 1])
for i in 1:5
    ϕ = randn(2)
    path = [first(leapfrog(mvnormal, θ_start, ϕ; L=l, ϵ=0.2)) for l in 1:10]
    scatterlines!(ax, Point2f.([θ_start, path...]); linewidth=1.5)
end
scatter!(ax, Point2f(θ_start); color=:black, markersize=15)
axislegend(ax; position=:rb)
save(joinpath(@OUTPUT, "leapfrog.svg"), f); # hide

# \figalt{Five curved leapfrog trajectories that leave the same black dot in different directions and bend back towards the 90% ellipse}{leapfrog}
# \center{*5 Leapfrog Trajectories from the Same Starting Point*} \\

# The gradient bends the trajectories. Those that were pushed out of the ellipse slow down and turn back, and those that were pushed along the ellipse
# go a long way. The last dot of each trajectory is the proposal. Wherever it ends, it is in a region with a reasonable probability,
# so it will most likely be accepted.

# Now let's run our HMC Markov chain.
# We are going to use $L = 10$ and (don't ask me how I found out) $\epsilon = 0.2$:

X_hmc = hmc(mvnormal, S; L=10, ϵ=0.2);

# Almost all of the proposals are accepted! And these are not small steps.
# As before let's take a quick peek into `X_hmc`, we'll see it's a matrix of $X$ and $Y$ values as columns and the time $t$ as rows:

X_hmc[1:10, :]

# Again, we discard the first 1,000 iterations as warm-up and summarize the rest:

draws_hmc = X_hmc[(warmup + 1):end, :]
summarize(draws_hmc)

#

cor(draws_hmc)[1, 2]

# Once more `X` and `Y` have mean close to 0, standard deviation close to 1 and correlation close to 0.8.
# But now the efficiency is more than 80%: each draw is almost as good as an independent draw.
# Less than 10% for Metropolis, a little over 20% for Gibbs and more than 80% for a simple naïve (and not well-calibrated[^calibrated]) HMC. Great! 😀

# To be fair, HMC does more work in each iteration: here it calculates 11 gradients, while Metropolis only calculates the density at the proposed state and at the current one.
# So in this tiny example with 2 parameters HMC is not faster in seconds. The advantage appears with more parameters,
# where Metropolis needs smaller and smaller steps to have its proposals accepted, and the extra work of HMC pays off.

# #### HMC -- Visual Intuition

# This wouldn't be complete without animations for HMC!

# The animation in figure below shows the first 100 iterations of the HMC algorithm used to generate `X_hmc`.
# Each line connects one draw to the next one (the leapfrog steps in between are not shown).
# Since we have a gradient-guided proposal at each iteration, the animation resembles
# a very lucky random-walk Metropolis[^luckymetropolis], with long jumps and almost all of them accepted.

animate(joinpath(@OUTPUT, "hmc_anim.gif"), [X_hmc[1:100, :]]);

# \figalt{Animation of one HMC chain making long jumps across the 90% ellipse in almost every frame}{hmc_anim}
# \center{*Animation of the First 100 Iterations of the HMC Algorithm*} \\

# As usual, let's take a look at the draws after warm-up:

f = plot_draws(draws_hmc)
save(joinpath(@OUTPUT, "hmc_draws.png"), f; px_per_unit=2); # hide

# \figalt{Two scatter plots with 1,000 and 9,000 HMC draws filling the 90% ellipse}{hmc_draws}
# \center{*Draws from the HMC Algorithm after warm-up*} \\

# With 9,000 draws the three samplers give us the same cloud of points, as they should. The difference is in how fast they get there.
# We can see it if we follow only $\theta_1$. On the left are the first 300 draws after warm-up. On the right is the autocorrelation:
# the correlation between each draw and the one that comes $k$ iterations later. The faster it falls to zero, the higher the ESS.

autocorrelation(x, k) = cor(x[1:(end - k)], x[(1 + k):end])

f = Figure(; size=(800, 600))
for (i, (name, draws)) in
    enumerate(["Metropolis" => draws_met, "Gibbs" => draws_gibbs, "HMC" => draws_hmc])
    axis = (; title=name, xlabel="iteration after warm-up", ylabel=L"\theta_1")
    lines(f[i, 1], draws[1:300, 1]; axis, linewidth=1.5)
    axis = (;
        title=name, xlabel=L"k", ylabel="autocorrelation", limits=(-1, 31, -0.1, 1.05)
    )
    stem(f[i, 2], 0:30, [autocorrelation(draws[:, 1], k) for k in 0:30]; axis)
end
save(joinpath(@OUTPUT, "compare_traces.svg"), f); # hide

# \figalt{Traces on the left and autocorrelations on the right for the three samplers: Metropolis has flat pieces and a slow decay, Gibbs decays faster, and HMC looks like noise with autocorrelation near zero from the first lag}{compare_traces}
# \center{*Traces and Autocorrelation of $\theta_1$ for each Algorithm after warm-up*} \\

# Metropolis gets stuck (the flat pieces) and wanders slowly, Gibbs never gets stuck but still wanders,
# and HMC goes from one side of the distribution to the other all the time. A Metropolis draw still remembers where the chain was
# 10 iterations before, while HMC has forgotten it almost completely after a single iteration. This is what an efficiency of
# less than 10%, a little over 20% and more than 80% looks like.

# ### HMC -- Complex Topologies

# The more parameters we have, and the more correlated they are, the more HMC will be better than Metropolis or Gibbs.
# But it does not solve everything. There are posterior topologies that are difficult to explore for all of these algorithms.

# The first example is a bimodal posterior density, such as this mixture of two normal distributions with equal weights:

# $$
# \begin{bmatrix}
# X \\
# Y
# \end{bmatrix} \sim
# \frac{1}{2} \cdot \text{Multivariate Normal} \left(
# \begin{bmatrix}
# 10 \\
# 2
# \end{bmatrix},
# \begin{bmatrix}
# 1 & 0 \\
# 0 & 1
# \end{bmatrix}
# \right) +
# \frac{1}{2} \cdot \text{Multivariate Normal} \left(
# \begin{bmatrix}
# 0 \\
# 0
# \end{bmatrix},
# \begin{bmatrix}
# 8.4 & 2.0 \\
# 2.0 & 1.7
# \end{bmatrix}
# \right)
# $$

d1 = MvNormal([10, 2], [1 0; 0 1])
d2 = MvNormal([0, 0], [8.4 2.0; 2.0 1.7])

d = MixtureModel([d1, d2])

x = -8:0.1:14
y = -4:0.1:6
dens_mixture = [pdf(d, [i, j]) for i in x, j in y]

f, ax, s = surface(
    x,
    y,
    dens_mixture;
    axis=(type=Axis3, xlabel=L"X", ylabel=L"Y", zlabel="PDF", azimuth=pi / 4),
)
save(joinpath(@OUTPUT, "bimodal.png"), f; px_per_unit=2); # hide

# \figalt{3-D surface of the mixture density: a tall narrow hill and a low wide hill separated by a valley}{bimodal}
# \center{*Mixture of Two Multivariate Normals*} \\

# To go from one mode to the other, the chain has to cross the region of low density between them. Gradients don't help here, since they
# point back to the mode where we already are. The farther apart the modes, the rarer the crossings, and
# a chain can spend all of its iterations in only one of them without giving any sign of it. This is one more
# reason to run several chains from different starting points.

# And to finish an example of Neal's funnel (Neal, 2003) in the figure below. This is a very difficult posterior to be sampled
# even for HMC, as the width in the dimension $X$ depends on the value of $Y$. At the bottom of the image (the narrow neck of the funnel)
# the HMC sampler needs a small scaling factor $\epsilon$, or else it jumps over the walls, and so it needs a lot of *leapfrog steps* $L$
# to go anywhere. At the top of the image (the wide mouth of the funnel) we want the opposite: large $\epsilon$ and small $L$.
# There is no single $\epsilon$ that is good for both.

funnel_y = rand(Normal(0, 3), 10_000)
funnel_x = rand(Normal(), 10_000) .* exp.(funnel_y / 2)

f, ax, s = scatter(
    funnel_x,
    funnel_y;
    color=(:steelblue, 0.3),
    axis=(; xlabel=L"X", ylabel=L"Y", limits=(-100, 100, nothing, nothing)),
)
save(joinpath(@OUTPUT, "funnel.png"), f; px_per_unit=2); # hide

# \figalt{Scatter plot of Neal's funnel: a wide cloud at the top that narrows into a thin neck at the bottom}{funnel}
# \center{*Neal's Funnel*} \\

# The way out is to change the model instead of the sampler. I will show you how in
# [13. **Computational Tricks with Turing**](/pages/13_Turing_tricks/).

# ## "I understood nothing..."

# If you haven't understood anything by now, don't despair. Skip all the formulas and get the visual intuition of the algorithms.
# See the limitations of Metropolis and Gibbs and compare the animations and figures with those of the HMC. All of them arrive at the
# target distribution, but HMC needs far fewer iterations to cover it, because its draws have low autocorrelation (high ESS).

# In addition, you will probably **never** have to code your HMC algorithm (Gibbs, Metropolis or any other MCMC) by hand.
# For that there are packages like Turing's [`AdvancedHMC.jl`](https://github.com/TuringLang/AdvancedHMC.jl).
# `AdvancedHMC` has a modified HMC with a technique called **N**o-**U**-**T**urn **S**ampling (NUTS)[^nuts]
# (Hoffman & Gelman, 2014) that selects automatically the values of $\epsilon$ (scaling factor) and $L$ (*leapfrog steps*).
# The performance of the HMC is highly sensitive to these two "hyperparameters" (parameters that must be specified by the user).
# In particular, if $L$ is too small, the algorithm exhibits undesirable behavior of a random walk, while if $L$ is too large,
# the algorithm wastes computational efficiency. NUTS calibrates $\epsilon$ during the warm-up, aiming at a target acceptance rate,
# and then keeps it fixed. As for $L$, at every iteration NUTS lets the trajectory grow until it starts to go back and retrace its steps
# (that's why *No U-turn*), and then picks the next state from the points of that trajectory.

# ## MCMC Metrics

# All Markov chains have some convergence and diagnostics metrics that you should be aware of. Note that this is still an ongoing
# area of intense research and new metrics are constantly being proposed
# (*e.g.* Lambert & Vehtari (2020) or Vehtari, Gelman, Simpson, Carpenter & Bürkner (2021)).
# To show MCMC metrics let me recover our six-sided dice example from [4. **How to use Turing**](/pages/04_Turing/):

using Turing
setprogress!(false) # hide

@model function dice_throw(y)
    ## Our prior belief about the probability of each result in a six-sided dice.
    ## p is a vector of length 6 with probabilities that sum up to 1.
    p ~ Dirichlet(6, 1)

    ## Each outcome of the six-sided dice has a probability p.
    y ~ filldist(Distributions.Categorical(p), length(y))
end;

# This time let's generate 1,000 throws of a six-sided dice:

data_dice = rand(DiscreteUniform(1, 6), 1_000);

# Like before we'll sample using `NUTS()` and 1,000 iterations, but now with 4 chains in parallel. `MCMCThreads()` takes care of giving each chain its own
# starting point and its own random numbers. Turing has other samplers too: `MH()` is a Metropolis-Hastings
# sampler, `HMC(ϵ, L)` is HMC with a step size and a number of leapfrog steps that you choose, and `Gibbs()` combines different samplers for different parameters. You can check all Turing's different MCMC samplers in
# [Turing's documentation](https://turinglang.org/docs/usage/sampler-visualisation/).

using FlexiChains

model = dice_throw(data_dice)
chain = sample(model, NUTS(), MCMCThreads(), 1_000, 4);
DataFrame(summarystats(chain))

# We have the following columns with MCMC metrics:

# * `mcse`: **M**onte **C**arlo **S**tandard **E**rror, the uncertainty about the `mean` due to having only a finite number of draws.
# * `ess_bulk` and `ess_tail`: **E**ffective **S**ample **S**ize, how many *independent* draws our correlated draws are worth. It is calculated from the autocorrelation of the chains: the more each draw resembles the previous ones, the lower the ESS. `ess_bulk` tells how well we know the center of the distribution, and `ess_tail` how well we know its tails (the 5% and 95% quantiles).
# * `rhat`: compares the variation *between* chains with the variation *within* each chain. If all the chains are exploring the same distribution, both are the same and `rhat` is close to 1. If the chains disagree, `rhat` is greater than 1.

# The most important metric to take into account is the `rhat`. Each chain is also split into two halves that are compared as if they were different chains,
# so a chain that is still drifting gives a high `rhat` too. The recommendation is to run at least 4 chains and only use the results if
# `rhat` is less than 1.01 (Vehtari et al., 2021)[^rhat]. A high `rhat` is a sure sign of trouble, but a low `rhat`
# is not a proof of convergence: if all the chains are stuck in the same mode of a bimodal posterior, they agree with each other.

# Note that all of our model's parameters have a nice ESS and, more important, `rhat` in the desired range: no sign
# that the Markov chains have not converged to the posterior distribution. And don't be surprised that `ess_bulk` is larger than our
# 4,000 draws. NUTS is so good in this simple model that each draw tends to fall on the opposite side of the previous one. The errors
# cancel out, and the mean is estimated even better than with independent draws.

# ### What looks like when your model doesn't converge

# Depending on the model and data, it is possible that HMC (even with NUTS) will not achieve convergence.
# One sign of trouble is **divergences**: leapfrog trajectories that went so wrong that the simulation is not
# reliable anymore. They happen either due to a very pathological posterior density topology
# or if you supply bad settings to the sampler. When there are divergences NUTS could not explore some region of the posterior, and the estimates
# can be biased. To exemplify let me run a "bad" chain by passing the `NUTS()` constructor
# a target acceptance rate of `0.3` (the default is `0.65`). With such a low target NUTS chooses an $\epsilon$ that is too large.
# I also use only 500 iterations (after a warm-up of 250, since Turing uses half of the number of iterations, up to 1,000):

bad_chain = sample(model, NUTS(0.3), MCMCThreads(), 500, 4)
DataFrame(summarystats(bad_chain))

# Here we can see that the ESS and `rhat` of the `bad_chain` are *really* bad!
# It also has several divergences (Turing warns you about them after sampling). We can count them with the column `numerical_error` of the chain:

sum(bad_chain[:numerical_error])

# The "good" `chain` has none:

sum(chain[:numerical_error])

# We can also look at the column `acceptance_rate`: for every iteration, the average acceptance probability along the trajectory that NUTS simulated. This is the mean for the `bad_chain`:

mean(bad_chain[:acceptance_rate])

# And now the "good" `chain`:

mean(chain[:acceptance_rate])

# What a difference huh? The good chain is comfortably above the default target of 65%. The bad one is at a few percent,
# not even the 30% that we asked for: with steps that large almost every trajectory goes wrong.

# ### MCMC Visualizations

# Besides the `rhat` values, we can also visualize the Markov chains with a *traceplot*.
# The *traceplot* shows the sampled values of each parameter (vertical axis) along the iterations (horizontal axis), with one color for each chain.
# The iterations of the warm-up were already discarded, so the first number is not 1.
# The idea is that the chains overlap and that there is no slope or visual pattern along the iterations: a "hairy caterpillar".
# The chains should not settle on a single value. They converge to a *distribution*, and keep moving through it until the end.
# We can do that with `FlexiChains.jl`'s function `traceplot()`. I'll show only the first two parameters.
# Let's look at the "good" `chain` first:

import FlexiChains.Makie as FM

p_12 = [@varname(p[1]), @varname(p[2])]
f = FM.traceplot(chain, p_12; linewidth=1).figure
save(joinpath(@OUTPUT, "traceplot_chain.png"), f; px_per_unit=2); # hide

# \figalt{Trace plots of two parameters where the four chains overlap completely and look like noise}{traceplot_chain}
# \center{*Traceplot for `chain`*} \\

# And now the `bad_chain`:

f = FM.traceplot(bad_chain, p_12; linewidth=1).figure
save(joinpath(@OUTPUT, "traceplot_bad_chain.png"), f; px_per_unit=2); # hide

# \figalt{Trace plots of two parameters where the four chains have long flat stretches at different values}{traceplot_bad_chain}
# \center{*Traceplot for `bad_chain`*} \\

# The four chains of the `bad_chain` are doing four different things. The long flat lines are stretches where
# the chain was stuck at the same value.

# Another useful visualization is the *rank plot* (Vehtari et al., 2021). We put the draws of all the chains together, rank them from the smallest to the largest, and then make
# a histogram of the ranks of each chain. If all the chains are exploring the same distribution, each one has its fair share of small, middle and large
# values, and all the histograms are nearly flat:

rank_axis = (; ylabel="number of draws", limits=(nothing, (0, nothing)))
f = FM.rankplot(chain, p_12; overlay=true, axis=rank_axis).figure
save(joinpath(@OUTPUT, "rankplot_chain.svg"), f); # hide

# \figalt{Rank histograms of two parameters that are nearly flat for all four chains}{rankplot_chain}
# \center{*Rank plot for `chain`*} \\

# In the `bad_chain` the histograms are full of spikes and gaps. Each chain spent too much time in some regions and too little in others:

f = FM.rankplot(bad_chain, p_12; overlay=true, axis=rank_axis).figure
save(joinpath(@OUTPUT, "rankplot_bad_chain.svg"), f); # hide

# \figalt{Rank histograms of two parameters with tall spikes and empty gaps that differ between the four chains}{rankplot_bad_chain}
# \center{*Rank plot for `bad_chain`*} \\

# ## How to make your Markov chains converge

# **First**: Before making fine adjustments to the number of chains or the number of iterations (among others ...)
# know that Turing's NUTS sampler is very efficient and effective in exploring the most diverse and complex "crazy"
# topologies of posteriors' target distributions. The standard arguments `NUTS()` work well for the vast majority of models
# (even complex ones). That said, **most of the time when you have sampling and computational problems in your
# Bayesian model, the problem is in the model specification and not in the MCMC sampling algorithm**.
# This is known as *Folk Theorem* (Gelman, 2008). In the words of Andrew Gelman:

# > "When you have computational problems, often there's a problem with your model".
# > \\ \\
# > Andrew Gelman (Gelman, 2008)

# If your Bayesian model has problems with convergence there are some steps that can be tried[^QR].
# Listed here from the simplest to the most complex:

# 1. **Increase the number of iterations and chains**: First option is to increase the number of MCMC iterations and it is also possible to increase the number of parallel chains to be sampled. This helps with a low ESS, but it does not cure divergences. For those, try first a higher target acceptance rate, such as `NUTS(0.95)`, which makes the leapfrog steps smaller.
# 2. **Model reparameterization**: the second option is to reparameterize the model. The most common case is to go from a centered parameterization (CP) to a non-centered parameterization (NCP). NCP is most useful in Multilevel Models, therefore we will cover NCP in [12. **Multilevel Models**](/pages/12_multilevel_models/).
# 3. **Collect more data**: sometimes the model is too complex and we need a larger sample to get stable estimates.
# 4. **Rethink the model**: convergence failure when we have adequate sampling is usually due to a specification of priors and likelihood function that are not compatible with the data. In this case, it is necessary to rethink the data's generative process in which the model's assumptions are anchored.

# ## Footnotes
# [^propto]: the symbol $\propto$ (`\propto`) should be read as "proportional to".
# [^warmup]: some references call this process *burnin*.
# [^metropolis]: if you want a better explanation of the Metropolis and Metropolis-Hastings algorithms I suggest to see Chib & Greenberg (1995).
# [^numerical]: Probabilities are numbers between 0 and 1. If we multiply a lot of them the result gets so small that the computer rounds it to zero. This is called [numeric underflow](https://en.wikipedia.org/wiki/Arithmetic_underflow), and to avoid it we generally use sums of logs instead of multiplications.
# [^flexichains]: this is the package that Turing uses to store and summarize its Markov chains. I recommend you to take a look into [4. **How to use Turing**](/pages/04_Turing/).
# [^gibbs]: if you want a better explanation of the Gibbs algorithm I suggest to see Casella & George (1992).
# [^markovparallel]: here I run one chain after the other, which gives the same result. If you really run them at the same time, each chain also needs its own stream of random numbers. Turing takes care of this for you.
# [^calibrated]: as detailed in the following sections, HMC is quite sensitive to the choice of $L$ and $\epsilon$ and I haven't tried to get the best possible combination of those.
# [^reversible]: strictly speaking the algorithm also flips the sign of $\phi^*$ at the end of the trajectory, so that the way back is as probable as the way forth. Since $p(\phi^*) = p(-\phi^*)$ and we sample a new $\phi$ in the next iteration, this changes nothing in the code.
# [^luckymetropolis]: or a not-drunk random-walk Metropolis 😂.
# [^nuts]: NUTS is an algorithm that uses the leapfrog integrator and builds a binary tree whose leaf nodes are the states of the simulated particle. At each stage it doubles the size of the trajectory, with steps forward or backward in time. Once the simulated particle starts to retrace its trajectory, the tree construction is interrupted, and the next state of the Markov chain is drawn from the states in the tree. So the simulated particle never "turns around" so "No U-turn". For more details on the algorithm and how it relates to Hamiltonian dynamics see Hoffman & Gelman (2014).
# [^rhat]: older references, such as Gelman & Rubin (1992) and Brooks & Gelman (1998), tolerate values up to 1.1 or 1.2.
# [^QR]: furthermore, if you have high-correlated variables in your model, you can try a QR decomposition of the data matrix $X$. I will cover QR decomposition and other Turing's computational "tricks of the trade" in [13. **Computational Tricks with Turing**](/pages/13_Turing_tricks/).

# ## References

# Beskos, A., Pillai, N., Roberts, G., Sanz-Serna, J.-M., & Stuart, A. (2013). Optimal tuning of the hybrid Monte Carlo algorithm. Bernoulli, 19(5A), 1501–1534. https://doi.org/10.3150/12-BEJ414
#
# Betancourt, M. (2017, January 9). A Conceptual Introduction to Hamiltonian Monte Carlo. Retrieved November 6, 2019, from http://arxiv.org/abs/1701.02434
#
# Brooks, S., Gelman, A., Jones, G., & Meng, X.-L. (2011). Handbook of Markov Chain Monte Carlo. Retrieved from https://books.google.com?id=qfRsAIKZ4rIC
#
# Brooks, S. P., & Gelman, A. (1998). General Methods for Monitoring Convergence of Iterative Simulations. Journal of Computational and Graphical Statistics, 7(4), 434–455. https://doi.org/10.1080/10618600.1998.10474787
#
# Casella, G., & George, E. I. (1992). Explaining the gibbs sampler. The American Statistician, 46(3), 167–174. https://doi.org/10.1080/00031305.1992.10475878
#
# Chib, S., & Greenberg, E. (1995). Understanding the Metropolis-Hastings Algorithm. The American Statistician, 49(4), 327–335. https://doi.org/10.1080/00031305.1995.10476177
#
# Duane, S., Kennedy, A. D., Pendleton, B. J., & Roweth, D. (1987). Hybrid Monte Carlo. Physics Letters B, 195(2), 216–222. https://doi.org/10.1016/0370-2693(87)91197-X
#
# Eckhardt, R. (1987). Stan Ulam, John von Neumann, and the Monte Carlo Method. Los Alamos Science, 15(30), 131–136.
#
# Gelman, A. (1992). Iterative and Non-Iterative Simulation Algorithms. Computing Science and Statistics (Interface Proceedings), 24, 457–511. PROCEEDINGS PUBLISHED BY VARIOUS PUBLISHERS.
#
# Gelman, A. (2008). The folk theorem of statistical computing. Retrieved from https://statmodeling.stat.columbia.edu/2008/05/13/the_folk_theore/
#
# Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013). Basics of Markov Chain Simulation. In Bayesian Data Analysis. Chapman and Hall/CRC.
#
# Gelman, A., & Rubin, D. B. (1992). Inference from Iterative Simulation Using Multiple Sequences. Statistical Science, 7(4), 457–472. https://doi.org/10.1214/ss/1177011136
#
# Geman, S., & Geman, D. (1984). Stochastic Relaxation, Gibbs Distributions, and the Bayesian Restoration of Images. IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-6(6), 721–741. https://doi.org/10.1109/TPAMI.1984.4767596
#
# Hastings, W. K. (1970). Monte Carlo sampling methods using Markov chains and their applications. Biometrika, 57(1), 97–109. https://doi.org/10.1093/biomet/57.1.97
#
# Hoffman, M. D., & Gelman, A. (2014). The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo. Journal of Machine Learning Research, 15(1), 1593–1623. Retrieved from http://arxiv.org/abs/1111.4246
#
# Lambert, B., & Vehtari, A. (2020). $R^*$: A robust MCMC convergence diagnostic with uncertainty using decision tree classifiers. ArXiv:2003.07900 [Stat]. http://arxiv.org/abs/2003.07900
#
# Metropolis, N., Rosenbluth, A. W., Rosenbluth, M. N., Teller, A. H., & Teller, E. (1953). Equation of State Calculations by Fast Computing Machines. The Journal of Chemical Physics, 21(6), 1087–1092. https://doi.org/10.1063/1.1699114
#
# Neal, Radford M. (1994). An Improved Acceptance Procedure for the Hybrid Monte Carlo Algorithm. Journal of Computational Physics, 111(1), 194–203. https://doi.org/10.1006/jcph.1994.1054
#
# Neal, Radford M. (2003). Slice Sampling. The Annals of Statistics, 31(3), 705–741. Retrieved from https://www.jstor.org/stable/3448413
#
# Neal, Radford M. (2011). MCMC using Hamiltonian dynamics. In S. Brooks, A. Gelman, G. L. Jones, & X.-L. Meng (Eds.), Handbook of markov chain monte carlo.
#
# Revels, J., Lubin, M., & Papamarkou, T. (2016). Forward-Mode Automatic Differentiation in Julia. ArXiv:1607.07892 [Cs]. http://arxiv.org/abs/1607.07892
#
# Roberts, G. O., Gelman, A., & Gilks, W. R. (1997). Weak convergence and optimal scaling of random walk Metropolis algorithms. Annals of Applied Probability, 7(1), 110–120. https://doi.org/10.1214/aoap/1034625254
#
# Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). Rank-Normalization, Folding, and Localization: An Improved Rˆ for Assessing Convergence of MCMC. Bayesian Analysis, 16(2), 667–718. https://doi.org/10.1214/20-BA1221
