# # Why Julia?

# [Julia](https://www.julialang.org) (Bezanson, Edelman, Karpinski & Shah, 2017) is a relatively new language,
# first released in 2012, that aims to be both **high-level** and **fast**.
# Julia is a fast dynamic-typed language that just-in-time (JIT) compiles into native code using LLVM.
# It ["runs like C but reads like Python"](https://www.nature.com/articles/d41586-019-02310-3),
# meaning that it is *blazing* fast, easy to prototype and read/write code.
# It is **multi-paradigm**, combining features of imperative, functional, and object-oriented programming.

# \note{I wrote this essay in 2021 and revised it in December 2026, when the stable release was Julia 1.13 and the
# long-term support release was Julia 1.10. I also ran all of my timings again in December 2026, all of them on the same computer.
# The versions that I used are in the footnotes.
# Read the timings as an illustration, and not as a ranking: on your computer they will be different.}

# **Why was Julia created?** Definitely read this now impressively
# [old post by Julia founders](https://julialang.org/blog/2012/02/why-we-created-julia/).
# Here is a clarifying quote:

# > We want the speed of C with the dynamism of Ruby. We want a language that's homoiconic, with true macros like Lisp, but with obvious,
# > familiar mathematical notation like Matlab. We want something as usable for general programming as Python, as easy for statistics as R,
# > as natural for string processing as Perl, as powerful for linear algebra as Matlab, as good at gluing programs together as the shell.
# > Something that is dirt simple to learn, yet keeps the most serious hackers happy. We want it interactive and we want it compiled.

# **Why this needs to be an extra language?** Why cannot Python (or R) be made that fast for instance?
# See the official compact answer to this in the
# [Julia manual FAQ](https://docs.julialang.org/en/v1/manual/faq/#Why-don't-you-compile-Matlab/Python/R/%E2%80%A6-code-to-Julia?):

# > The basic issue is that there is nothing special about Julia's compiler:
# > we use a commonplace compiler (LLVM) with no "secret sauce" that other language developers don't know about.
# > Julia's performance advantage derives almost entirely from its front-end: its language semantics allow a well-written Julia program
# > to give more opportunities to the compiler to generate efficient code and memory layouts.
# > If you tried to compile Matlab or Python code to Julia,
# > our compiler would be limited by the semantics of Matlab or
# > Python to producing code no better than that of existing compilers for those languages (and probably worse).
# >
# > Julia's advantage is that good performance is not limited to a small subset of "built-in" types and operations,
# > and one can write high-level type-generic code that works on arbitrary user-defined types while remaining fast and memory-efficient.
# > Types in languages like Python simply don't provide enough information to the compiler for similar capabilities,
# > so as soon as you used those languages as a Julia front-end you would be stuck.

# These are the "official" answers from the Julia community.
# Now let me share with you my opinion.
# From my point-of-view Julia has **three main features that make it a unique language to work with**,
# especially in scientific computing:

# * **Speed**
# * **Ease of Use**
# * **Multiple Dispatch**

# Now let's dive into each one of those three features.

# ## Speed

# Yes, Julia is **fast**. **Very fast!** It was made for speed from the drawing board.
# The first time that you call a function, Julia infers the types of everything inside it and uses the LLVM compiler to translate it
# into native machine code, specialized for the types of your arguments.
# Compare this with R and with Python's standard implementation (CPython), where your code is run by an interpreter and the fast parts
# are usually written in another language, such as C, C++ or FORTRAN.
# So, if you need to write your own loop or your own algorithm, Julia has a major speed advantage over
# the other languages that are common in data science and statistics.

# There is a price to pay: the first call of a function has to wait for the compiler.
# When I first wrote this, the wait for the first plot was a famous complaint about Julia.
# It is much better now: [since Julia 1.9](https://julialang.org/blog/2023/04/julia-1.9-highlights/) packages can store native code when they are
# installed, instead of compiling it again in every session. You'll still notice some latency, for example the
# first time that you sample from a new Turing model.

# One notable example: the astronomers who measured the
# [seven rocky planets of the TRAPPIST-1 system](https://science.nasa.gov/universe/exoplanets/seven-rocky-trappist-1-planets-may-be-made-of-similar-stuff/)
# wrote much of [their analysis](https://github.com/ericagol/TRAPPIST1_Spitzer) in Julia.
# Also, you can find [benchmarks](https://julialang.org/benchmarks/) for a range of common code patterns,
# such as function calls, string parsing, sorting, numerical loops, random number generation, recursion,
# and array operations using Julia and also several other languages such as C, Rust, Go, JavaScript, R, Python, Fortran and Java.
# The figure below is the one that [Julia's website](https://julialang.org/benchmarks/) was showing in December 2026.
# The website doesn't say when these benchmarks were run or with which version of Julia, only that all languages ran on the same machine
# (the [Microbenchmarks site](https://julialang.github.io/Microbenchmarks/dev/benchmarks/) has the exact timings and versions of the latest run).
# Each point is a benchmark, the time is relative to C (in a log scale), and lower is better. Julia's compilation time is not included.
# As you can see Julia is **indeed** fast:

# ![Common Benchmarks](/pages/images/benchmarks.svg)
#
# \center{*Common Benchmarks, as shown on Julia's website in December 2026*} \\

# Let me demonstrate how fast Julia is.
# Here is a simple "groupby" operation using random stuff to emulate common data analysis
# "split-apply-combine" operations in three languages. These are my timings from December 2026[^updatedversion].
# Each one is the median of many runs (`@btime` prints the minimum instead, which was 0.32ms for Julia, and `%timeit` prints the mean):
#
# * Julia: using [`DataFrames.jl`](https://dataframes.juliadata.org/stable/) - 0.48ms
# * Python: using `Pandas` and `NumPy` - 1.79ms
# * R: using `{dplyr}` - 4.9ms

# Here is Julia:

# ```julia
# using Random
# using Statistics
# using DataFrames
# using BenchmarkTools
# using Chain
# Random.seed!(123)
#
# n = 10_000
#
# df = DataFrame(
#     x=rand(["A", "B", "C", "D"], n),
#     y=rand(n),
#     z=randn(n),
# )
#
# @btime @chain $df begin  # `$` so that we don't time the access to a global variable
#     groupby(:x)
#     combine(:y => median, :z => mean)
# end
# ```

# Here is Python:

# ```python
# import pandas as pd
# import numpy as np
#
# n = 10000
#
# df = pd.DataFrame({'x': np.random.choice(['A', 'B', 'C', 'D'], n, replace=True),
#                    'y': np.random.rand(n),
#                    'z': np.random.randn(n)})
#
# %timeit df.groupby('x').agg({'y': 'median', 'z': 'mean'})
# ```

# Here is R:

# ```r
# library(dplyr)
#
# n <- 10e3
# df <- tibble(
#     x = sample(c("A", "B", "C", "D"), n, replace = TRUE),
#     y = runif(n),
#     z = rnorm(n)
# )
#
# bench::mark(
#     df %>%
#         group_by(x) %>%
#         summarize(
#             median(y),
#             mean(z)
#         )
# )
# ```

# So clearly **Julia was the winner here**, being **almost 4x faster than Python** and about **10x faster than R**.
# One caveat: `groupby()` in `DataFrames.jl` does not sort the groups unless you ask for it, while `Pandas` and `{dplyr}` do.
# With `groupby(:x; sort=true)` the Julia version takes 0.66ms, which is still more than 2.5x faster than Python and 7x faster than R.
# Also note that the heavy work in `Pandas` (along with `NumPy`) and in `{dplyr}` is done by compiled code,
# while `DataFrames.jl` is written in Julia.
# This is a small dataset on a single computer and, as always with `@btime`, the compilation time is not included.
# So don't generalize too much. For larger data and for newer tools that I did not cover, such as Polars and DuckDB,
# see the [database-like ops benchmark](https://duckdblabs.github.io/db-benchmark/).

# ## Ease of Use

# What is most striking is that Julia can be as fast as C in many applications
# while **having a very simple and intelligible syntax**.
# This feature along with its speed is what Julia creators denote as **"the two language problem"** that Julia addresses.
# The **"two language problem" is a very typical situation in scientific computing**
# where a researcher or computer scientist devises an algorithm or a solution, prototypes it
# in an easy to code language (like Python) and, if it works,
# codes it again in a fast language that is not easy to code (C or FORTRAN).
# Thus, we have two languages involved in the process of developing a new solution.
# One which is easy to prototype but is not suited for implementation (mostly due to being slow).
# And another one which is not so easy to code (and, consequently, not easy to prototype)
# but suited for implementation (mostly because it is fast).
# Julia comes to **eliminate such situations** by being the **same language** that you **prototype** (ease of use)
# and **implement the solution** (speed).

# Also, Julia lets you use **unicode characters as variables or parameters**.
# This means no more using `sigma` or `sigma_i`, and instead just use `σ` or `σᵢ` as you would in mathematical notation.
# When you see code for an algorithm or for a mathematical equation you see a **one-to-one relation to code and math**.
# This is a **powerful** feature.

# I think that the "two language problem" and the one-to-one code and math relation are best described by
# one of the creators of Julia, Alan Edelman, in a **TED Talk** (see the video below):

# \youtube{qGW0GT1rCvs}{A programming language to heal the planet together: Julia, Alan Edelman at TEDxMIT}

# I will try to exemplify what would be the "two language problem" by showing you how I would code a simple
# [**Metropolis algorithm**](https://en.wikipedia.org/wiki/Metropolis%E2%80%93Hastings_algorithm)
# for a **bivariate normal distribution**. I would mostly prototype it in a dynamically-typed language such as R or Python.
# Then, deploy the algorithm using a fast but hard to code language such as C++. This is exactly what I'll do now.
# The algorithm will be coded in **Julia**, **R**, **C++** and [**`Stan`**](https://mc-stan.org).
# There are two caveats.
# First, I am coding the **original 1950s Metropolis version**, not the **1970s Metropolis-Hastings**,
# which implies **symmetrical proposal distributions** just for the sake of the example.
# Second, the proposals come from a **uniform distribution** around the current values: the current values ± a certain `width`.
#
# Let's start with **Julia** which uses the [`Distributions.jl`](https://juliastats.org/Distributions.jl/stable/)
# package for its probabilistic distributions along with `logpdf()` defined methods for all of the distributions.

# ```julia
# using Distributions
#
# function metropolis(S, width, ρ; μ_x=0.0, μ_y=0.0, σ_x=1.0, σ_y=1.0)
#     Σ = [σ_x^2 ρ*σ_x*σ_y; ρ*σ_x*σ_y σ_y^2]
#     binormal = MvNormal([μ_x, μ_y], Σ)
#     draws = zeros(S, 2)
#     x, y = randn(), randn()
#     accepted = 0
#     for s in 1:S
#         x_ = rand(Uniform(x - width, x + width))
#         y_ = rand(Uniform(y - width, y + width))
#         r = exp(logpdf(binormal, [x_, y_]) - logpdf(binormal, [x, y]))
#         if r > rand()
#             x, y = x_, y_
#             accepted += 1
#         end
#         draws[s, :] = [x, y]
#     end
#     println("Acceptance rate is $(accepted / S)")
#     return draws
# end
# ```

# Now let's go to the **R version** (from now on no more fancy names like `μ` or `σ` 😭).
# Since this is a bivariate normal I am using the package [`{mnormt}`](https://cran.r-project.org/web/packages/mnormt/index.html)
# to compute the logpdf of the multivariate normal distribution. Note that `dmnorm()` decomposes the covariance matrix again in every call,
# while the Julia version above does it only once, when it creates the `MvNormal`.

# ```r
# metropolis <- function(S, width,
#                        mu_X = 0, mu_Y = 0,
#                        sigma_X = 1, sigma_Y = 1,
#                        rho) {
#    Sigma <- matrix(c(sigma_X^2, rho * sigma_X * sigma_Y,
#                      rho * sigma_X * sigma_Y, sigma_Y^2), nrow = 2)
#    draws <- matrix(nrow = S, ncol = 2)
#    x <- rnorm(1)
#    y <- rnorm(1)
#    accepted <- 0
#    for (s in 1:S) {
#       x_ <- runif(1, x - width, x + width)
#       y_ <- runif(1, y - width, y + width)
#       r <- exp(mnormt::dmnorm(c(x_, y_), mean = c(mu_X, mu_Y), varcov = Sigma, log = TRUE) -
#                         mnormt::dmnorm(c(x, y), mean = c(mu_X, mu_Y), varcov = Sigma, log = TRUE))
#       if (r > runif(1, 0, 1)) {
#         x <- x_
#         y <- y_
#         accepted <- accepted + 1
#       }
#       draws[s, 1] <- x
#       draws[s, 2] <- y
#    }
#    print(paste0("Acceptance rate is ", accepted / S))
#    return(draws)
# }
# ```

# Now **C++**.
# Here I am using the [`Eigen`](https://libeigen.gitlab.io/) library.
# Note that, since C++ is a very powerful language to be used as "close to the metal" as possible,
# I don't have any convenient predefined multivariate normal to use.
# So I will have to create this from zero[^mvnimplem].\
# Ok, be **ready**!
# This is a mouthful:

# ```cpp
# #include <Eigen/Eigen>
# #include <cmath>
# #include <iostream>
# #include <random>
#
# using std::cout;
# std::random_device rd{};
# std::mt19937 gen{rd()};
#
# // Random Number Generator Stuff
# double random_normal(double mean = 0, double std = 1) {
#   std::normal_distribution<double> d{mean, std};
#   return d(gen);
# };
#
# double random_unif(double min = 0, double max = 1) {
#   std::uniform_real_distribution<double> d{min, max};
#   return d(gen);
# };
#
# // Multivariate Normal
# struct Mvn {
#   Mvn(const Eigen::VectorXd &mu, const Eigen::MatrixXd &s)
#       : mean(mu), sigma(s) {}
#   double pdf(const Eigen::VectorXd &x) const;
#   double lpdf(const Eigen::VectorXd &x) const;
#   Eigen::VectorXd mean;
#   Eigen::MatrixXd sigma;
# };
#
# double Mvn::pdf(const Eigen::VectorXd &x) const {
#   double n = x.rows();
#   double sqrt2pi = std::sqrt(2 * M_PI);
#   double quadform = (x - mean).transpose() * sigma.inverse() * (x - mean);
#   double norm = std::pow(sqrt2pi, -n) * std::pow(sigma.determinant(), -0.5);
#
#   return norm * exp(-0.5 * quadform);
# }
#
# double Mvn::lpdf(const Eigen::VectorXd &x) const {
#   double n = x.rows();
#   double sqrt2pi = std::sqrt(2 * M_PI);
#   double quadform = (x - mean).transpose() * sigma.inverse() * (x - mean);
#   double norm = std::pow(sqrt2pi, -n) * std::pow(sigma.determinant(), -0.5);
#
#   return log(norm) + (-0.5 * quadform);
# }
#
# Eigen::MatrixXd metropolis(int S, double width, double mu_X = 0,
#                                  double mu_Y = 0, double sigma_X = 1,
#                                  double sigma_Y = 1, double rho = 0.8) {
#   Eigen::MatrixXd sigma(2, 2);
#   sigma << sigma_X * sigma_X, rho * sigma_X * sigma_Y,
#            rho * sigma_X * sigma_Y, sigma_Y * sigma_Y;
#   Eigen::VectorXd mean(2);
#   mean << mu_X, mu_Y;
#   Mvn binormal(mean, sigma);
#
#   Eigen::MatrixXd out(S, 2);
#   double x = random_normal();
#   double y = random_normal();
#   double accepted = 0;
#   for (size_t i = 0; i < S; i++) {
#     double xmw = x - width;
#     double xpw = x + width;
#     double ymw = y - width;
#     double ypw = y + width;
#
#     double x_ = random_unif(xmw, xpw);
#     double y_ = random_unif(ymw, ypw);
#
#     double r = std::exp(binormal.lpdf(Eigen::Vector2d(x_, y_)) -
#                         binormal.lpdf(Eigen::Vector2d(x, y)));
#     if (r > random_unif()) {
#       x = x_;
#       y = y_;
#       accepted++;
#     }
#     out(i, 0) = x;
#     out(i, 1) = y;
#   }
#   cout << "Acceptance rate is " << accepted / S << '\n';
#
#   return out;
# }
# ```

# Note that the [PDF for a multivariate normal](https://en.wikipedia.org/wiki/Multivariate_normal_distribution) is:
#
# $$ \text{PDF}(\mathbf{x}; \boldsymbol{\mu}, \boldsymbol{\Sigma}) = (2\pi)^{-{\frac{k}{2}}}\det({\boldsymbol{\Sigma}})^{-{\frac {1}{2}}}e^{-{\frac{1}{2}}(\mathbf{x}-{\boldsymbol{\mu}})^{T}{\boldsymbol{\Sigma }}^{-1}(\mathbf{x} -{\boldsymbol{\mu}})} \label{mvnpdf} , $$
#
# where $\boldsymbol{\mu}$ is a vector of means, $k$ is the number of dimensions, $\boldsymbol{\Sigma}$ is a covariance matrix,
# $\det$ is the determinant and $\mathbf{x}$ is a vector of values that the PDF is evaluated for.

# **SPOILER ALERT**: Julia beat this C++ Eigen implementation by being about 2x faster.
# (One reason is that my simple C++ code inverts the matrix again in every evaluation, while `Distributions.jl` factorizes it only once.)
# So I will try to *help* C++ beat Julia (😂) by making a bivariate normal class `BiNormal`, only for means 0 and standard deviations 1,
# in order to avoid the expensive operation of inverting a covariance matrix and
# computing determinants in every logpdf proposal evaluation.
# Also since we are not doing linear algebra computations I've removed Eigen and used C++ STL's `<vector>`:

# ```cpp
# #define M_PI 3.14159265358979323846 /* pi */
#
# // Bivariate Normal
# struct BiNormal {
#   BiNormal(const std::vector<double> &mu, const double &rho)
#       : mean(mu), rho(rho) {}
#   double pdf(const std::vector<double> &x) const;
#   double lpdf(const std::vector<double> &x) const;
#   std::vector<double> mean;
#   double rho;
# };
#
# double BiNormal::pdf(const std::vector<double> &x) const {
#   double x_ = x[0];
#   double y_ = x[1];
#   return std::exp(-((std::pow(x_, 2) - (2 * rho * x_ * y_) + std::pow(y_, 2)) /
#                     (2 * (1 - std::pow(rho, 2))))) /
#          (2 * M_PI * std::sqrt(1 - std::pow(rho, 2)));
# }
#
# double BiNormal::lpdf(const std::vector<double> &x) const {
#   double x_ = x[0];
#   double y_ = x[1];
#   return (-((std::pow(x_, 2) - (2 * rho * x_ * y_) + std::pow(y_, 2))) /
#           (2 * (1 - std::pow(rho, 2)))) -
#          std::log(2) - std::log(M_PI) - log(std::sqrt(1 - std::pow(rho, 2)));
# }
# ```

# This means that, for means equal to 0, I've simplified the PDF[^mathbinormal] from equation \eqref{mvnpdf} into:
#
# $$ \text{PDF}(x, y)= \frac{1}{2 \pi \sqrt{1 - \rho^2 } \sigma_X \sigma_Y} e^{-\frac{\frac{x^{2}}{\sigma_{X}^{2}}-2 \rho \frac{x y}{\sigma_{X} \sigma_{Y}}+\frac{y^{2}}{\sigma_{Y}^{2}}}{2\left(1-\rho^{2}\right)}} \label{bvnpdf} .$$
#
# Since $\sigma_{X} = \sigma_{Y} = 1$, equation \eqref{bvnpdf} boils down to:
#
# $$ \text{PDF}(x, y)=\frac{1}{2 \pi \sqrt{1 - \rho^2 }} e^{-\frac{x^{2} -2 \rho x y+y^{2}}{2\left(1-\rho^{2}\right)}} .$$
#
# No more determinants or matrix inversions. Easy-peasy for C++.

# Now let's go to the last,
# but not least: [`Stan`](https://mc-stan.org) is a probabilistic language for specifying probabilistic models (does the same as `Turing.jl` does)
# and comes also with a very fast C++-based MCMC sampler.
# `Stan` is a personal favorite of mine and I have a [whole graduate course of Bayesian statistics using `Stan`](https://storopoli.github.io/Bayesian-Statistics/).
# Here's the `Stan` implementation:

# ```stan
# functions {
#     real binormal_lpdf(array[] real xy, real mu_X, real mu_Y, real sigma_X, real sigma_Y, real rho) {
#     real beta = rho * sigma_Y / sigma_X; real sigma = sigma_Y * sqrt(1 - square(rho));
#     return normal_lpdf(xy[1] | mu_X, sigma_X) +
#            normal_lpdf(xy[2] | mu_Y + beta * (xy[1] - mu_X), sigma);
#   }
#
#   matrix metropolis_rng(int S, real width,
#                         real mu_X, real mu_Y,
#                         real sigma_X, real sigma_Y,
#                         real rho) {
#     matrix[S, 2] out; real x = normal_rng(0, 1); real y = normal_rng(0, 1); real accepted = 0;
#     for (s in 1:S) {
#       real xmw = x - width; real xpw = x + width; real ymw = y - width; real ypw = y + width;
#       real x_ = uniform_rng(xmw, xpw); real y_ = uniform_rng(ymw, ypw);
#       real r = exp(binormal_lpdf({x_, y_} | mu_X, mu_Y, sigma_X, sigma_Y, rho) -
#                             binormal_lpdf({x , y } | mu_X, mu_Y, sigma_X, sigma_Y, rho));
#       if (r > uniform_rng(0, 1)) {
#         x = x_; y = y_; accepted += 1;
#       }
#       out[s, 1] = x;  out[s, 2] = y;
#     }
#     print("Acceptance rate is ", accepted / S);
#     return out;
#   }
# }
# ```

# Wow, that was a lot...
# Now let's go to the results, also from December 2026[^metropolisversion].
# I've benchmarked R and `Stan` code using `{bench}` and `{rstan}` packages, C++ using `catch2`, Julia using `BenchmarkTools.jl`.
# The two C++ versions were compiled with optimizations turned on and assertions turned off (`-O2 -DNDEBUG`, as `{rstan}` does for the `Stan` function).
# For `BiNormal`, I used the same `metropolis()` function as above, only with `<vector>` instead of Eigen.
# For all benchmarks the parameters were: `S = 10_000` simulations, `width = 2.75` and `ρ = 0.8`.
# From fastest to slowest (these are medians again):
#
# * C++ `BiNormal` - 0.91ms
# * `Stan` - 1.1ms
# * Julia - 3.6ms
# * C++ `MvNormal` - 7.8ms
# * R - 1.55s which means 1550ms

# **Conclusion**: a naïve Julia implementation beat my naïve C++ by about 2x, and it was more than 400x faster than my R version.
# But Julia did not win this one. The C++ math-helped implementation was 4x faster than Julia, and `Stan`,
# a highly specialized probabilistic language that compiles and runs on C++ with lots of contributors,
# funding and development time invested, was more than 3x faster.
# Both of them use a formula that only works for a bivariate normal,
# while the Julia code uses the general multivariate normal from `Distributions.jl`.
# When I write the same bivariate formula in Julia, without creating a vector in every iteration, it takes 0.58ms.
# Of course, a C++ expert could write something even faster. My point is how far you can get in Julia with code that looks like the math.

# \note{In the 2021 version of this essay Julia also beat the C++ `BiNormal`, and it was almost 100x faster than the C++ `MvNormal`.
# The likely explanation is that the C++ code was compiled without optimizations back then. When I do that today (`-O0`), `BiNormal` takes 11ms and `MvNormal` takes 344ms,
# which is the same pattern as my timings from 2021 (17ms and 592ms). So, always check your compiler flags before you say that you beat C++.}

# Despite being *blazing* fast, Julia also **codes very easily**.\
# You can write and read code without much effort.

# ## Multiple Dispatch

# I think that this is the **real game changer of Julia language**:
# The ability to define **function behavior** across many combinations of argument types via [**multiple dispatch**](https://en.wikipedia.org/wiki/Multiple_dispatch).
# **Multiple dispatch** is a feature that allows a function or method to be **dynamically dispatched** based on the run-time (dynamic) type or,
# in the more general case, some other attribute of more than one of its arguments.
# This is a **generalization of single-dispatch polymorphism** where a function or method call is dynamically dispatched based on the derived type of
# the object on which the method has been called. Multiple dispatch routes the dynamic dispatch to the
# implementing function or method using the combined characteristics of one or more arguments.

# Most languages have single-dispatch polymorphism that rely on the first parameter of a method in order to
# determine which method should be called. But what Julia differs is that **multiple parameters are taken into account**.
# This enables multiple definitions of similar functions that have the same initial parameter.
# I think that this is best explained by one of the creators of Julia, Stefan Karpinski, at JuliaCon 2019 (see the video below):

# \youtube{kc9HwsxE1OY}{The Unreasonable Effectiveness of Multiple Dispatch, Stefan Karpinski at JuliaCon 2019}
#
# ### Example: Dogs and Cats
#
# I will reproduce Karpinski's example. In the talk, Karpinski designs a structure of classes which are very common in object-oriented programming (OOP).
# In Julia, we don't have classes but we have **structures** (`struct`) that are meant to be "structured data":
# they define the kind of information that is embedded in the structure,
# that is a set of fields (aka "properties" or "attributes" in other languages),
# and then individual instances (or "objects") can be produced each with its own specific values for the fields defined by the structure.
#
# We create an abstract `type` called `Pet`.
# Then, we proceed by creating two derived `struct` from `Pet` that has one field `name` (a `String`).
# These derived `struct` are `Dog` and `Cat`.
# We also define some methods for what happens in an "encounter" by defining a generic function `meets()`
# and several specific methods of `meets()` that will be multiple dispatched by Julia in runtime
# to define the action that one type `Pet` takes when it meets another `Pet`:

abstract type Pet end
struct Dog <: Pet
    name::String
end
struct Cat <: Pet
    name::String
end

function encounter(a::Pet, b::Pet)
    verb = meets(a, b)
    println("$(a.name) meets $(b.name) and $verb")
end

meets(a::Dog, b::Dog) = "sniffs";
meets(a::Dog, b::Cat) = "chases";
meets(a::Cat, b::Dog) = "hisses";
meets(a::Cat, b::Cat) = "slinks";

# Let's see what happens when we instantiate objects from `Dog` and `Cat` and
# call `encounter` on them in Julia:

fido = Dog("Fido");
rex = Dog("Rex");
whiskers = Cat("Whiskers");
spots = Cat("Spots");

encounter(fido, rex)
encounter(rex, whiskers)
encounter(spots, fido)
encounter(whiskers, spots)

# It works as expected.
# Now let's translate this to modern C++ as literally as possible.
# Let's define a class `Pet` with a member variable `name` -- in C++ we can do this.
# Then we define a base function `meets()`,
# a function `encounter()` for two objects of the type `Pet`, and finally, define derived classes `Dog` and `Cat` and
# overload `meets()` for them:
#
# ```cpp
# #include <iostream>
# #include <string>
#
# using std::string;
# using std::cout;
#
# class Pet {
#     public:
#         string name;
# };
#
# string meets(Pet a, Pet b) { return "FALLBACK"; } // If we use `return meets(a, b)` doesn't work
#
# void encounter(Pet a, Pet b) {
#     string verb = meets(a, b);
#     cout << a.name << " meets "
#          << b.name << " and " << verb << '\n';
# }
#
# class Cat : public Pet {};
# class Dog : public Pet {};
#
# string meets(Dog a, Dog b) { return "sniffs"; }
# string meets(Dog a, Cat b) { return "chases"; }
# string meets(Cat a, Dog b) { return "hisses"; }
# string meets(Cat a, Cat b) { return "slinks"; }
# ```

# Now we add a `main()` function to the C++ script:
#
# ```cpp
# int main() {
#     Dog fido;      fido.name     = "Fido";
#     Dog rex;       rex.name      = "Rex";
#     Cat whiskers;  whiskers.name = "Whiskers";
#     Cat spots;     spots.name    = "Spots";
#
#     encounter(fido, rex);
#     encounter(rex, whiskers);
#     encounter(spots, fido);
#     encounter(whiskers, spots);
#
#     return 0;
# }
# ```

# And this is what we get:
#
# ```bash
# g++ main.cpp && ./a.out
#
# Fido meets Rex and FALLBACK
# Rex meets Whiskers and FALLBACK
# Spots meets Fido and FALLBACK
# Whiskers meets Spots and FALLBACK
# ```
#
# Doesn't work... 🤷🏼
# C++ chooses which `meets()` to call when it **compiles** `encounter()`, and there all it knows is that it has two `Pet`s.
# Julia chooses with the types that the objects actually have.
#
# ### Example: One-hot Vector
#
# Now let's change to another nice example of creating a [one-hot vector](https://en.wikipedia.org/wiki/One-hot).
# One-hot vector is a vector of integers in which all elements are zero (0) except for a single one that is one (1).
# In machine learning, one-hot encoding is a frequently used method to deal with categorical data. Because many machine
# learning models need their input variables to be numeric, categorical variables need to be transformed in the pre-processing part.
# The example below is heavily inspired by a [post from Vasily Pisarev](https://habr.com/ru/articles/468609/)[^onehotpost].
#
# How we would represent one-hot vectors in Julia? Simple: we create a new type `OneHotVector` in Julia using the `struct` keyword
# and define two fields `len` and `ind`, which represents the `OneHotVector` length and which index is the entry 1
# (*i.e.* which index is "hot"). Then, we define new methods for the `Base` functions `size()` and `getindex()` for our newly defined
# `OneHotVector`.

struct OneHotVector <: AbstractVector{Int}
    len::Int
    ind::Int
end

Base.size(v::OneHotVector) = (v.len,)
Base.getindex(v::OneHotVector, i::Integer) = Int(i == v.ind)

# Since `OneHotVector` is a `struct` derived from `AbstractVector` we can use all of the methods previously defined for
# `AbstractVector` and it simply works right off the bat. Here we are constructing an `Array` with a list comprehension:

using Random: seed!
seed!(123)

onehot = [OneHotVector(3, rand(1:3)) for _ in 1:4]

# Now I define a new function `inner_sum()` that computes $\mathbf{v}^T \mathbf{A} \mathbf{v}$ for several vectors $\mathbf{v}$ and sums the results.
# Here `A` -- this is something matrix-like (although I did not indicate the types, and you can guess something only by the name),
# and `vs` is a vector of some vector-like elements. For each vector-like element `v` of `vs`, the function multiplies the "matrix" by `v`,
# takes the dot product of the result with `v` and accumulates the value.
# This is all a generic definition without specifying any types.
# Generic programming here consists in this very function call `inner()` in a loop.

using LinearAlgebra

function inner_sum(A, vs)
    t = zero(eltype(A))
    for v in vs
        t += inner(v, A, v) # multiple dispatch!
    end
    return t
end

inner(v, A, w) = dot(v, A * w) # very general definition

# So, "look mom, it works":

A = rand(3, 3)
vs = [rand(3) for _ in 1:4]
inner_sum(A, vs)

# Since `OneHotVector` is a subtype of `AbstractVector`:

supertype(OneHotVector)

# We can use `inner_sum` and it will do what it is supposed to do:

inner_sum(A, onehot)

# But this default implementation is **slow**:

using BenchmarkTools

@btime inner_sum($A, $onehot);

# We can greatly optimize this procedure. Now let's redefine matrix multiplication by `OneHotVector`
# with a simple column selection. We do this by defining a new method of the `*` function (multiplier function)
# of `Base` Julia. Additionally we also create a new optimized method of `inner()` for dealing with `OneHotVector`:

Base.:*(A::AbstractMatrix, v::OneHotVector) = A[:, v.ind]
inner(v::OneHotVector, A, w::OneHotVector) = A[v.ind, w.ind]

# That's it! Simple, huh? Now let's benchmark:

@btime inner_sum($A, $onehot);

# **Huge gains** of speed! 🚀
# And look at the allocations: the new version doesn't need to allocate any memory.
# We didn't touch `inner_sum()`, we only taught Julia what to do with our new type.

# ## Julia: the right approach

# Here are some more thoughts on why I believe Julia is the right approach to scientific computation.

# Below is a very opinionated image that divides the scientific computing languages that we've spoken so far in a 2x2
# diagram with two axes: *Slow-Fast* and *Easy-Hard*. I've put C++ and FORTRAN in the hard and fast quadrant. R and Python go into
# the easy and slow quadrant. Julia is the only language in the easy and fast quadrant. I don't know any language that would want
# to be hard and slow, so this quadrant is empty.

# ![Scientific Computing Language Comparisons](/pages/images/language_comparisons.svg)
#
# \center{*Scientific Computing Language Comparisons*} \\

# What I want to say with this image is that if you want to **code fast and easy** use Julia.

# One other thing to note that I find quite astonishing is that most Julia packages are written entirely in Julia (some do wrap libraries from other
# languages). This is less common in other scientific computing languages, where the parts that need to be fast are often written in something else.
# For example, a large part of `NumPy` is written in C, `SciPy` has a lot of C and C++, `Scikit-Learn` uses Cython for its fast parts,
# and several R packages of the `{tidyverse}` rely on C and C++.

# See the figure below where I compare the GitHub's "Languages" stack bar of
# [`PyTorch`](https://github.com/pytorch/pytorch), [`TensorFlow`](https://github.com/tensorflow/tensorflow) and
# [`Flux.jl`](https://github.com/FluxML/Flux.jl) (a Julia deep learning package), as they were in 2021. This figure I would call *"Python my a**!"* 😂:

# ![Python my ass](/pages/images/ML_code_breakdown.svg)
#
# \center{*Python my a**! (GitHub, 2021)*} \\

# To be fair, this has changed: when I checked in December 2026, about two thirds of `PyTorch` was Python.
# `TensorFlow` was still more than half C++, and `Flux.jl` was still 100% Julia.

# \note{On the other hand, language *interoperability* is extremely useful:
# we want to exploit existing high-quality code in other languages from Julia (and vice versa)!
# The Julia community has worked hard on this, from the built-in intrinsic Julia `ccall` function (to call C and Fortran libraries)
# to [JuliaInterop](https://github.com/JuliaInterop)[^interop] packages that connect Julia to Python, R, Matlab, C++, and more.}

# Another example comes from a Julia podcast that unfortunately I cannot recollect either what podcast was nor who was being interviewed.
# While being asked about how he joined the Julia bandwagon, he replied something in the likes:
#
# > *"Well, I was doing some crazy calculation using a library that was a wrapper to an algorithm
# > coded in FORTRAN and I was trying to get help with a bug. I opened an issue and after 2 weeks of no reply
# > I've dived into the FORTRAN code (despite having no knowledge of FORTRAN). There I saw a comment from the original author
# > describing exactly the same bug that I was experiencing and saying that he would fix this in the future. The comment
# > was dated from 1992. At the same time a colleague of mine suggested that I could try to code the algorithm in some
# > new language called Julia.
# > I thought 'me?! code an algorithm?!'. So, I coded the algorithm in Julia and it was faster than the FORTRAN implementation
# > and also without the evil bug. One thing to note that it was really easy to code the algorithm in Julia."*
#
# Having stuff in different language and wrappers can hinder further research as you can see from this example.

# As you saw from the [Karpinski's talk](https://youtu.be/kc9HwsxE1OY) above, **multiple dispatch empowers users to define their
# own types (if necessary)** and also allows them to **extend functions and types from other users** to their own special use.
# This results in an ecosystem that stimulates code sharing and code reuse in scientific computing that is
# hard to match. For instance, if I plug a differential equation from [`OrdinaryDiffEq.jl`](https://docs.sciml.ai/OrdinaryDiffEq/stable/) into
# a [`Turing.jl`](https://turinglang.org/) model I get a Bayesian differential equation model, *e.g.* a **Bayesian SIR model
# for infectious disease**, which we'll do in [13. **Epidemiological Models using ODE Solvers in Turing**](/pages/13_epi_models/).
# If I plug a [`Flux.jl`](https://fluxml.ai/) neural network into a [`Turing.jl`](https://turinglang.org/)
# model I get a **Bayesian neural network**! When I saw this type of code sharing I was blown away (and I still am).
#
# \note{This is the **true power** of a scientific computing language like Julia. It brings so much **power** and **flexibility** to the
# user and allows different ways of **sharing**, **contributing**, **extending**, **mixing** and **implementing** code and science.
# I hope this short dive into Julia has somehow sent you **towards** Julia.}
#
# ## Footnotes
#
# [^updatedversion]: these are the versions that I used in December 2026: Julia 1.13.5 with `DataFrames.jl` version 1.8.3; Python 3.14.4 with `Pandas` version 3.1.2 and `NumPy` version 2.5.5; R 4.6.2 with `{dplyr}` version 1.2.1. All languages ran with their default settings on the same Linux virtual machine with an AMD EPYC (Rome) processor. We did not cover R's `{data.table}` here.
# [^mvnimplem]: which of course I did not. The `Mvn` class is inspired by [Iason Sarantopoulos' implementation](https://web.archive.org/web/20211026115817/http://blog.sarantop.com/notes/mvn) (archived copy).
# [^metropolisversion]: on the same computer and with the same versions of Julia and R as in the first comparison, plus `Distributions.jl` version 0.25.136, `{mnormt}` version 2.1.2, `Stan` version 2.39.0 (from `{rstan}` version 2.39.1), and Eigen version 5.0.1. The C++ code and the `Stan` function were compiled with `g++` version 15.3.0.
# [^mathbinormal]: you can find all the math [here](http://www.athenasc.com/Bivariate-Normal.pdf).
# [^onehotpost]: the post in Russian, I've "Google Translated" it to English.
# [^interop]: Julia has a lot of interoperability between languages. Check out: [`PythonCall.jl`](https://github.com/JuliaPy/PythonCall.jl) and [`PyCall.jl`](https://github.com/JuliaPy/PyCall.jl) for Python; [`RCall.jl`](https://juliainterop.github.io/RCall.jl/stable/) for R; [`CxxWrap.jl`](https://github.com/JuliaInterop/CxxWrap.jl) for C++; [`Clang.jl`](https://github.com/JuliaInterop/Clang.jl) for libclang and C; [`ObjectiveC.jl`](https://github.com/JuliaInterop/ObjectiveC.jl) for Objective-C; [`JavaCall.jl`](https://juliainterop.github.io/JavaCall.jl/) for Java; [`MATLAB.jl`](https://github.com/JuliaInterop/MATLAB.jl) for MATLAB; [`MathLink.jl`](https://github.com/JuliaInterop/MathLink.jl) for Mathematica/Wolfram Engine; and [`ZMQ.jl`](https://juliainterop.github.io/ZMQ.jl/stable/) for ZeroMQ.

# ## References

# Bezanson, J., Edelman, A., Karpinski, S., & Shah, V. B. (2017). Julia: A fresh approach to numerical computing. SIAM Review, 59(1), 65–98.
