# # How to use Turing

# [**Turing**](https://turinglang.org/) is an ecosystem of Julia packages for Bayesian Inference using
# [probabilistic programming](https://en.wikipedia.org/wiki/Probabilistic_programming).
# Turing provides an easy and intuitive way of specifying models.

# ## Probabilistic Programming

# What is **probabilistic programming** (PP)? It is a **programming paradigm** in which probabilistic models
# are specified and inference for these models is performed **automatically** (Hardesty, 2015). In more clear terms,
# PP and PP Languages (PPLs) allow us to specify **variables as random variables** (like Normal, Binomial etc.) with
# **known or unknown parameters**. Then, we **construct a model** using these variables by specifying how the variables
# are related to each other, and finally **automatic inference of the variables' unknown parameters** is then performed.

# In a Bayesian approach this means specifying **priors**, **likelihoods** and letting the PPL compute the **posterior**.
# Since the denominator in the posterior is often intractable, we use Markov Chain Monte Carlo[^MCMC] and some fancy
# algorithm that uses the posterior geometry to guide the MCMC proposal using Hamiltonian dynamics called
# Hamiltonian Monte Carlo (HMC) to approximate the posterior. This involves, besides a suitable PPL, automatic differentiation,
# MCMC chains interface, and also an efficient HMC algorithm implementation. In order to provide all of these features,
# Turing has a whole ecosystem to address each and every one of these components.

# ## Turing's Ecosystem

# Before we dive into how to specify models in Turing, let's discuss Turing's **ecosystem**.
# We have several Julia packages under Turing's GitHub organization [TuringLang](https://github.com/TuringLang),
# but I will focus on the ones that you will meet in these tutorials (the second one lives in its own organization):

# * [`Turing.jl`](https://github.com/TuringLang/Turing.jl)
# * [`FlexiChains.jl`](https://github.com/JuliaBayes/FlexiChains.jl)
# * [`DynamicPPL.jl`](https://github.com/TuringLang/DynamicPPL.jl)
# * [`AdvancedHMC.jl`](https://github.com/TuringLang/AdvancedHMC.jl)
# * [`Bijectors.jl`](https://github.com/TuringLang/Bijectors.jl)

# The first one is [`Turing.jl`](https://github.com/TuringLang/Turing.jl) (Ge, Xu & Ghahramani, 2018)
# itself, the main package that we use to
# **interface with all the Turing ecosystem** of packages and the backbone of the PPL Turing.

# The second, [`FlexiChains.jl`](https://github.com/JuliaBayes/FlexiChains.jl), **stores the samples** that Turing gives us and has the functions
# to **summarize** them, to calculate **diagnostics** and to make **visualizations**. If you find older Turing code around,
# it will probably use [`MCMCChains.jl`](https://github.com/TuringLang/MCMCChains.jl) for this, which was the default until Turing 0.45.

# The third package is [`DynamicPPL.jl`](https://github.com/TuringLang/DynamicPPL.jl) (Tarek, Xu, Trapp, Ge & Ghahramani, 2020)
# which specifies a domain-specific language and backend for Turing (which itself is a PPL). The main feature of `DynamicPPL.jl`
# is that it is entirely written in Julia and also it is modular.

# The fourth package, [`AdvancedHMC.jl`](https://github.com/TuringLang/AdvancedHMC.jl) (Xu, Ge, Tebbutt, Tarek, Trapp & Ghahramani, 2020) provides a robust,
# modular and efficient implementation
# of advanced HMC algorithms. The state-of-the-art HMC algorithm is the **N**o-**U**-**T**urn **S**ampler
# (NUTS)[^MCMC] (Hoffman & Gelman, 2014) which is available in `AdvancedHMC.jl`.

# Finally, [`Bijectors.jl`](https://github.com/TuringLang/Bijectors.jl) implements a set of functions for transforming constrained
# random variables (e.g. positive numbers, intervals, simplexes, ordered vectors) to Euclidean space, where HMC can move freely without
# hitting any border. Turing does this for us behind the scenes, and gives us back the samples in the original space.

# There is one more ingredient. HMC needs the derivatives of our model, and nobody wants to calculate them by hand. This is the job of the **automatic differentiation** (AD) packages,
# such as [`ForwardDiff.jl`](https://github.com/JuliaDiff/ForwardDiff.jl), which is what Turing uses by default, and
# [`Mooncake.jl`](https://github.com/chalk-lab/Mooncake.jl), which is usually faster for models with a lot of parameters.
# They are a big part of the "automatic inference" in the definition of a PPL.

# Most of the time we will not be dealing with these packages directly, since `Turing.jl` will take care of the interfacing
# for us. So let's talk about `Turing.jl`.

# ## `Turing.jl`

# `Turing.jl` is the main package in the Turing ecosystem and the backbone that glues all the other packages together.
# Turing's "workflow" begins with a model specification. We specify the model inside a macro `@model` where we can assign variables
# in three ways:

# * using `~`: which means that a variable follows some probability distribution (Normal, Binomial etc.) and its value is random under that distribution
# * using `=`: which means that a variable is just calculated from other values, with no randomness of its own (like the normal `=` assignment in programming languages)
# * using `:=`: which is the same as `=`, but the value is also stored together with the samples, so that we can summarize it afterwards

# What Turing does with a variable on the left of a `~` depends on whether we have data for it. If we do, the `~` adds to the **likelihood**.
# If we don't, the variable is an unknown **parameter**, the `~` is its **prior**, and Turing will perform automatic inference on it.

# Here is a simple example of how we would model a six-sided dice. Note that a "fair" dice will be distributed as a discrete uniform
# probability with the lower bound as 1 and the upper bound as 6:

# $$ X \sim \text{DiscreteUniform}(1,6) \label{uniformdice} $$

# Note that the expectation of a random variable $X \sim \text{DiscreteUniform}(a,b)$ is $\frac{a+b}{2}$, so for our dice:

# $$ E(X) = \frac{1+6}{2} = \frac{7}{2} = 3.5 \label{expectationdice} $$

# Graphically this means:

using CairoMakie
using Distributions
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))

dice = DiscreteUniform(1, 6)
f = Figure()
ax = Axis(f[1, 1]; xlabel="x", ylabel="Mass", xticks=1:6, limits=(nothing, (0, 0.3)))
barplot!(ax, dice; label="six-sided dice")
vlines!(ax, mean(dice); linewidth=5, color=:red, label="E(X)")
axislegend(ax)
save(joinpath(@OUTPUT, "dice.svg"), f); # hide

# \figalt{Bar chart with six bars of equal height, one for each face of the dice, and a vertical line at the expectation of 3.5}{dice}
# \center{*A "fair" six-sided Dice: Discrete Uniform between 1 and 6*} \\

# So let's specify our first Turing model. It will be named `dice_throw` and will have a single argument `y`
# which is a $N$-dimensional vector of integers representing the observed data, *i.e.* the outcomes of $N$ six-sided dice throws.
# The parameter that we want to infer is `p`, the probabilities of the six faces:

using Turing

@model function dice_throw(y)
    #Our prior belief about the probability of each result in a six-sided dice.
    #p is a vector of 6 probabilities that sums up to 1.
    p ~ Dirichlet(6, 1)

    #Each throw of the six-sided dice is a draw from the six faces with probabilities p.
    for i in eachindex(y)
        y[i] ~ Distributions.Categorical(p)
    end
end;

# (I've written `Distributions.Categorical` instead of just `Categorical` because `CairoMakie` also exports something with this name,
# and Julia would not know which one we want. If you don't load a plotting package, `Categorical` is enough.)

# Here we are using the [Dirichlet distribution](https://en.wikipedia.org/wiki/Dirichlet_distribution) which
# is the multivariate generalization of the [Beta distribution](https://en.wikipedia.org/wiki/Beta_distribution).
# The Dirichlet distribution is often used as the conjugate prior for Categorical or Multinomial distributions. Our dice
# is modelled as a [Categorical distribution](https://en.wikipedia.org/wiki/Categorical_distribution)
# with six possible results $y \in \{ 1, 2, 3, 4, 5, 6 \}$ with some probability vector
# $\mathbf{p} = (p_1, \dots, p_6)$. Since one, and only one, of the faces has to come up, the probabilities
# must sum up to 1 -- $\sum^6_{j=1} p_j = 1$. We could have used a vector of six Beta random variables but it would be hard and
# inefficient to enforce this constraint. Instead, I've opted for a Dirichlet, which only generates vectors that respect it.

# `Dirichlet(6, 1)` is the **uniform** distribution over all the possible dice: every vector of six probabilities that sums up to 1 is equally plausible before we see the data.
# It does not favor a "fair" dice. On average no face is favored over the others:

mean(Dirichlet(6, 1))

# But the individual dice that the prior considers plausible can be very loaded. Let's set a seed for the pseudo-random number generator, so that you get the same results
# as me, and draw three dice from the prior. Each column is one dice:

using Random: seed!
seed!(123)

rand(Dirichlet(6, 1), 3)

# If you want to tell the model that you are confident that the dice is close to fair, use a larger second parameter. We will come back to this below.

# ### Simulating Data

# Now let's simulate 2,000 throws of a fair six-sided dice:

my_data = rand(DiscreteUniform(1, 6), 2_000);

# The vector `my_data` is a 2,000-length vector of `Int`s ranging from 1 to 6, just like how a regular six-sided dice outcome would be:

first(my_data, 5)

# Once the model is specified we instantiate the model with the argument `y` as the simulated `my_data`:

model = dice_throw(my_data);

# ### Sampling

# Next, we call Turing's `sample()` function that takes a Turing model as a first argument, along with a
# sampler as the second argument. Here, I will use the `NUTS()` sampler from
# `AdvancedHMC.jl`. The other arguments say that we want 4 independent Markov chains with 1,000 iterations each, running
# in parallel with `MCMCThreads()` (start Julia with `julia -t 4` to have 4 threads):

setprogress!(false) # hide
chain = sample(model, NUTS(), MCMCThreads(), 1_000, 4)

# Please note that `NUTS()` needs some iterations to adapt itself to the model, the so-called *warmup*. By default, these are half of the number of iterations
# that you ask for, with a maximum of 1,000, and they are discarded. So here each chain runs for 500 warmup iterations
# and then gives us the 1,000 samples from iteration 501 until iteration 1,500, as you can see in the output above.

# The result is a `FlexiChain`, the type defined by `FlexiChains.jl` to store the samples. It has
# our parameter `p`, which is a vector with 6 elements, and some extra information about the sampler[^visualization].

# ### Summarizing the chain

# Now let's inspect the chain. The function `summarystats()` calculates the most important statistics of every parameter,
# and a `DataFrame` is a nice way to show them:

using FlexiChains
using DataFrames
summaries = DataFrame(summarystats(chain))

# You will see this table in all the next tutorials, so here is what the columns mean:

# * `mean` and `std`: mean and standard deviation of the posterior of each parameter
# * `mcse`: *Monte Carlo Standard Error*, how far the `mean` can be from the one that we would get with infinite samples
# * `ess_bulk` and `ess_tail`: *Effective Sample Size*, how many independent samples our correlated samples are worth, for estimates of the center and of the tails of the posterior. The higher the better
# * `rhat`: a comparison between the chains. It should be very close to 1 (less than 1.01), which means that the chains agree with each other[^visualization]
# * `q5`, `q50` and `q95`: the 5%, 50% (the median) and 95% percentiles of the posterior. So there is a 90% probability that the parameter is between `q5` and `q95`

# Here `p` is a 6-dimensional vector of probabilities, each one associated with a mutually exclusive outcome of a six-sided
# dice throw. As we expected, the probabilities are close to $\frac{1}{6} \approx 0.167$, like the "fair" six-sided dice that we simulated
# data from (sampling from `DiscreteUniform(1, 6)`). They are not exactly $\frac{1}{6}$ because 2,000 throws are never perfectly balanced, and the `std` tells us
# how uncertain we still are. Indeed, just for a sanity check, the mean of the estimates of `p` sums up to 1:

sum(summaries.mean)

# ### Using the samples

# Most of the time we want more than the table. We can get the samples of any parameter by indexing the chain with its name inside the macro `@varname`.
# The result has one row for each iteration and one column for each chain:

p_1 = chain[@varname(p[1])]
size(p_1)

# With samples, answering questions about the parameters is just counting. For example, what is the probability that the face 1 comes up more often than
# in a fair dice? It is the proportion of samples where this happens:

mean(p_1 .> 1 / 6)

# In the future if you have some crazy huge models and you just want a **subset** of parameters from your chains?
# Just index with a vector of names:

DataFrame(summarystats(chain[[@varname(p[1]), @varname(p[2])]]))

# And, finally let's compute the expectation of the estimated six-sided dice, using the standard
# definition of expectation for a discrete random variable:

# $$ E(X) = \sum_{x=1}^6 x \cdot P(X = x) $$

# Every sample of `p` is a possible dice, so we calculate the expectation of each one of them. This gives us the whole posterior
# distribution of the expectation, and not only a single number:

expectation = [sum((1:6) .* p) for p in chain[@varname(p)]]
mean(expectation)

# And a 95% credible interval:

quantile(vec(expectation), [0.025, 0.975])

# Bingo! The estimated expectation is very *close* to the theoretical expectation of $\frac{7}{2} = 3.5$, as we've shown
# in \eqref{expectationdice}, which is inside the credible interval.

# This is a recipe that we will use in all tutorials: do the calculation for **every sample**, and only then summarize the results.
# There is much more that you can do with a `FlexiChain`. See the [`FlexiChains.jl` documentation](https://juliabayes.org/FlexiChains.jl/stable).

# ### Visualizations

# `FlexiChains.jl` also knows how to plot a chain with `Makie`. If we just call `plot()` on it we get two plots for each parameter (the `with_theme` is only to have thinner lines):

f = with_theme(; linewidth=1) do
    Makie.plot(chain; figure=(; size=(800, 1_200)))
end
save(joinpath(@OUTPUT, "chain.png"), f; px_per_unit=2); # hide

# \figalt{For each of the six probabilities, a traceplot on the left and a density on the right, with one color for each of the four chains. The chains overlap}{chain}
# \center{*Visualization of a MCMC Chain simulation*} \\

# On the figure above we can see, for each parameter in the model, on the left the
# parameter's traceplot (the value of each sample, in the order in which they were drawn) and on the right the parameter's density, with one color for each chain.
# This is what we want to see: the four chains overlap, and the traceplots look like a "hairy caterpillar" without any trend[^visualization].

# There are functions for each type of plot (and many others) in `FlexiChains.Makie`. For example, this is how to get only the traceplot of a single parameter:

import FlexiChains.Makie as FM

f = FM.traceplot(chain, @varname(p[1]); figure=(; size=(700, 350)), linewidth=1)
save(joinpath(@OUTPUT, "traceplot.png"), f; px_per_unit=2); # hide

# \figalt{Traceplot of the probability of face 1, with the four chains overlapping around 0.17 without any trend}{traceplot}
# \center{*Traceplot of a single parameter*} \\

# And if you want to make your own plots, `DataFrame(chain)` gives you a table with all the samples, ready for
# any plotting package, such as [`AlgebraOfGraphics.jl`](https://aog.makie.org/stable/).

# ## How much does the prior matter?

# I promised to talk about priors. The prior is where you tell the model what you know **before** seeing the data, and
# the question that everybody asks is how much it influences the results. The answer is: it depends on how strong the prior is and on how much data you have.
# Let's see it with our dice. This is the same model as before, but now the second parameter of the Dirichlet is an argument:

@model function dice_throw_prior(y, a)
    p ~ Dirichlet(6, a)
    for i in eachindex(y)
        y[i] ~ Distributions.Categorical(p)
    end
end;

# With $a = 1$ we have the uniform prior, where all dice are equally plausible. With $a = 100$ we are almost sure that the dice is fair: it
# is as strong as the information from about 100 throws of *each* face. We sample from the posterior with both of them, using first only 10 throws and
# then all the 2,000 throws, and keep the samples of the probability of the face 6 (`verbose=false` only silences the messages of the sampler):

function face_6(n, a)
    model = dice_throw_prior(my_data[1:n], a)
    chain = sample(model, NUTS(), MCMCThreads(), 1_000, 4; verbose=false)
    return vec(chain[@varname(p[6])])
end

f = Figure()
ax1 = Axis(f[1, 1]; title="10 throws", xlabel="Probability of face 6", ylabel="Density")
ax2 = Axis(f[1, 2]; title="2,000 throws", xlabel="Probability of face 6")
for (ax, n) in [(ax1, 10), (ax2, 2_000)], a in [1, 100]
    density!(ax, face_6(n, a); alpha=0.6, label="Dirichlet(6, $a)")
end
linkaxes!(ax1, ax2)
axislegend(ax2)
save(joinpath(@OUTPUT, "priors.svg"), f); # hide

# \figalt{Two panels with the posterior density of the probability of face 6 with a weak and a strong prior. With 10 throws they are very different and with 2,000 throws they are almost the same}{priors}
# \center{*Posterior of the probability of face 6 with a weak and a strong prior*} \\

# How many times did the face 6 come up in the first 10 throws?

count(==(6), my_data[1:10])

# With only 10 throws the prior makes all the difference. With the uniform prior we are still very uncertain. The strong prior
# practically ignores the 10 throws, and the posterior stays around $\frac{1}{6}$. With 2,000 throws both posteriors are almost the same.
# Our strong prior is worth about 600 throws (100 for each one of the six faces), so now there is more information in the data than in the prior. It also helps that they agree
# with each other, because our dice really is fair. With a loaded dice we would need more throws to overcome such a strong prior.

# So if you have a lot of data (for the number of parameters in your model) you can worry much less about the details of the prior. If you don't, the prior matters, and this is not a defect: it is
# your knowledge doing its job. In these tutorials I will mostly use **weakly informative priors**, which only rule out absurd values, and I will
# always tell you where the numbers come from. And when in doubt, do what we did here: try another reasonable prior and see if your conclusions change.

# ## Prior and Posterior Predictive Checks

# Predictive checks are a great way to **validate a model**.
# The idea is to **generate data from the model** using **parameters from draws from the prior or posterior**.
# **Prior predictive check** is when we simulate data using model parameter values drawn from the **prior** distribution,
# and **posterior predictive check** is when we simulate data using model parameter values drawn from the **posterior**
# distribution.

# The workflow we do when specifying and sampling Bayesian models is not linear or acyclic (Gelman et al., 2020). This means
# that we need to iterate several times between the different stages in order to find a model that captures
# best the data generating process with the desired assumptions. The figure below demonstrates the workflow [^workflow].

# ![Bayesian Workflow](/pages/images/bayesian_workflow.png)
#
# \center{*Bayesian Workflow. Adapted from Gelman et al. (2020)*} \\

# This is quite easy in Turing. Our six-sided dice model already has a **posterior distribution** which is the object `chain`.
# We need to create a **prior distribution** for our model. To accomplish this, instead of supplying a MCMC sampler like
# `NUTS()`, we supply the "sampler" `Prior()` inside Turing's `sample()` function:

prior_chain = sample(model, Prior(), 1_000);

# Now we can perform predictive checks using both the prior (`prior_chain`) or posterior (`chain`) distributions.
# To draw from the prior and posterior predictive distributions we instantiate a "predictive model", *i.e.* a Turing model but with the observations set to `missing`,
# and then call `predict()` on the predictive model and the previously drawn samples:

missing_data = similar(my_data, Missing) # vector of `missing`
model_missing = dice_throw(missing_data) # instantiate the "predictive model"
prior_check = predict(model_missing, prior_chain);
posterior_check = predict(model_missing, chain);

# Here we are creating a `missing_data` object which is a `Vector` of the same length as the `my_data` and populated with type `missing` as values.
# We then instantiate a new `dice_throw` model with the `missing_data` vector as the `y` argument. Since now there is no data for `y`, Turing
# generates it. For every sample of `p`, `predict()` throws a dice with these probabilities 2,000 times.

# The result is also a `FlexiChain`, and `y` is now inside it. So we have one simulated dataset for every sample of the prior (or of the posterior):

size(posterior_check[@varname(y)])

# A predictive check is a comparison between these simulated datasets and the real one. We cannot look at thousands of datasets, so we choose something that we can calculate from a dataset and that we care about.
# For a dice this is the proportion of throws of each face:

proportions(y) = [mean(y .== face) for face in 1:6]

# Let's calculate it in all the simulated datasets and draw, for each face, an interval that has 90% of them. If the model is good, the observed
# proportions should look like just another simulated dataset:

function plot_check!(ax, check)
    simulated = stack([proportions(y) for y in vec(check[@varname(y)])]) # faces × datasets
    low = [quantile(face, 0.05) for face in eachrow(simulated)]
    high = [quantile(face, 0.95) for face in eachrow(simulated)]
    rangebars!(ax, 1:6, low, high; linewidth=8, label="Simulated (90% interval)")
    return scatter!(ax, 1:6, proportions(my_data); color=:black, label="Observed")
end

f = Figure()
ax1 = Axis(f[1, 1]; title="Prior", xlabel="Face", ylabel="Proportion of throws", xticks=1:6)
ax2 = Axis(f[1, 2]; title="Posterior", xlabel="Face", xticks=1:6)
plot_check!(ax1, prior_check)
plot_check!(ax2, posterior_check)
linkaxes!(ax1, ax2)
axislegend(ax2)
save(joinpath(@OUTPUT, "predictive_checks.svg"), f); # hide

# \figalt{Two panels with the interval of the simulated proportions for each face of the dice and the observed proportion. The prior intervals go from almost 0 to about 0.45 and the posterior intervals are short and surround the observed proportions}{predictive_checks}
# \center{*Prior and Posterior Predictive Checks*} \\

# On the left, before seeing any data, the model thinks that almost anything can happen: a face may never come up, or come up in almost half
# of the throws. The observed data is inside the intervals, so our prior does not rule out what really happened. On the right, after seeing the data,
# the simulated datasets are very similar to the observed one: the model has learned how our dice behaves.

# ## Conclusion

# This is the basic overview of Turing usage. I hope that I could show you how simple and intuitive is to
# specify probabilistic models using Turing. First, specify a **model** with the macro `@model`, then **sample from it** by
# specifying the **data**, **sampler** and **number of iterations**. All **probabilistic parameters** (the ones that you've specified
# using `~` and have no data) will be **inferred** with a full **posterior density**. Finally, you inspect the **parameters' statistics** like
# **mean** and **standard deviation**, along with **convergence diagnostics** like `rhat`. Conveniently, you can **plot** stuff
# easily if you want to. You can also do **predictive checks** using either the **posterior** or **prior** model's distributions.

# ## Footnotes
#
# [^MCMC]: see [5. **Markov Chain Monte Carlo (MCMC)**](/pages/05_MCMC/).
# [^visualization]: we'll cover the sampler information, those plots and the diagnostics in [5. **Markov Chain Monte Carlo (MCMC)**](/pages/05_MCMC/).
# [^workflow]: note that this workflow is an extremely simplified adaptation from the original workflow on which it was based. I suggest the reader to consult the original workflow of Gelman et al. (2020).

# ## References

# Ge, H., Xu, K., & Ghahramani, Z. (2018). Turing: A Language for Flexible Probabilistic Inference. International Conference on Artificial Intelligence and Statistics, 1682–1690. http://proceedings.mlr.press/v84/ge18b.html
#
# Gelman, A., Vehtari, A., Simpson, D., Margossian, C. C., Carpenter, B., Yao, Y., … Modrák, M. (2020, November 3). Bayesian Workflow. Retrieved February 4, 2021, from http://arxiv.org/abs/2011.01808
#
# Hardesty (2015).  "Probabilistic programming does in 50 lines of code what used to take thousands". phys.org. April 13, 2015. Retrieved April 13, 2015. https://phys.org/news/2015-04-probabilistic-lines-code-thousands.html
#
# Hoffman, M. D., & Gelman, A. (2014). The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo. Journal of Machine Learning Research, 15(1), 1593–1623. Retrieved from http://arxiv.org/abs/1111.4246
#
# Tarek, M., Xu, K., Trapp, M., Ge, H., & Ghahramani, Z. (2020). DynamicPPL: Stan-like Speed for Dynamic Probabilistic Models. ArXiv:2002.02702 [Cs, Stat]. http://arxiv.org/abs/2002.02702
#
# Xu, K., Ge, H., Tebbutt, W., Tarek, M., Trapp, M., & Ghahramani, Z. (2020). AdvancedHMC.jl: A robust, modular and efficient implementation of advanced HMC algorithms. Symposium on Advances in Approximate Bayesian Inference, 1–10. http://proceedings.mlr.press/v118/xu20a.html
