# # Bonus: Epidemiological Models using ODE Solvers in Turing

# Ok, now this is something that really makes me very excited with Julia's
# ecosystem. If you want to use an Ordinary Differential Equation (ODE) solver
# in your Turing model, you don't need to code it from scratch. You can just
# **borrow a pre-made one** from [`OrdinaryDiffEq.jl`](https://docs.sciml.ai/OrdinaryDiffEq/stable/).
# This is what makes Julia so great. We can use functions and types
# defined in one package inside another package and it will probably work either
# straight away or without much effort!

# For this tutorial I'll be using Brazil's COVID data from [Brasil.IO](https://brasil.io/dataset/covid19/caso_full/),
# a volunteer project that collected the daily bulletins of the state health departments.
# Their file is big (about 90 MB) because it has every Brazilian city on every day. So I added up the new confirmed cases
# and the population of the 27 states to get the national numbers, kept April to December 2020, and saved the result in a small file:

using CSV
using DataFrames

url = "https://raw.githubusercontent.com/storopoli/Bayesian-Julia/master/datasets/covid_br.csv"
br = CSV.read(download(url), DataFrame);

# Let's take a look in the first observations

first(br, 5)

# Also the bottom rows

last(br, 5)

# Here is a plot of the data:

using CairoMakie
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))

f, ax, l = lines(
    br.date,
    br.new_confirmed / 1_000;
    linewidth=2,
    axis=(; ylabel="new confirmed cases per day (thousands)"),
)
save(joinpath(@OUTPUT, "infected.svg"), f); # hide

# \figalt{Line chart of the new confirmed COVID cases per day in Brazil. Cases grow from April to August, fall until early November and grow again until December, with a sharp drop every week}{infected}
# \center{*New confirmed cases of COVID per day in Brazil, April to December 2020*} \\

# The saw-tooth pattern is the week: far fewer cases are reported on Sundays and Mondays. Also notice that there are **two waves**.
# Keep that in mind, we'll come back to it.

# ## The SIR Model

# The Susceptible-Infected-Recovered (SIR) model (Grinsztajn, Semenova, Margossian & Riou, 2021) splits
# the population in three time-dependent compartments:
# the susceptible, the infected (and infectious), and the
# recovered (and not infectious) compartments. When a susceptible individual comes into contact with an infectious individual,
# the former can become infected for some time, and then recover and become immune. The dynamics can be summarized in a system of ODEs:

# ![SIR Model](/pages/images/SIR.png)
#
# \center{*Susceptible-Infected-Recovered (SIR) model*} \\

# $$
# \begin{aligned}
# \frac{dS}{dt} &= -\beta  S \frac{I}{N}\\
# \frac{dI}{dt} &= \beta  S  \frac{I}{N} - \gamma  I \\
# \frac{dR}{dt} &= \gamma I
# \end{aligned}
# $$

# where:
# * $S(t)$ -- the number of people susceptible to becoming infected (no immunity)
# * $I(t)$ -- the number of people currently infected (and infectious)
# * $R(t)$ -- the number of recovered people (we assume they remain immune indefinitely)
# * $N = S(t) + I(t) + R(t)$ -- the size of the population, which does not change
# * $\beta$ -- the transmission rate: contacts per day times the probability of infection in each contact
# * $\gamma$ -- the recovery rate. An infected person is infectious for $\frac{1}{\gamma}$ days on average

# The ratio of the two rates is the famous **basic reproduction number** that was all over the news:
#
# $$ R_0 = \frac{\beta}{\gamma} . $$
#
# It is how many people each infected person infects when everybody is still susceptible.
# If $R_0 > 1$ the epidemic grows, if $R_0 < 1$ it dies out.
# (Don't mix it up with $R(0)$, the number of recovered people at the start. Yes, the notation is unfortunate.)

# ## How to code an ODE in Julia?

# It's very easy:

# 1. Use [`OrdinaryDiffEq.jl`](https://docs.sciml.ai/OrdinaryDiffEq/stable/)
# 2. Create an ODE function
# 3. Choose:
#     * Initial Conditions -- $u_0$
#     * Time Span -- $t$
#     * Parameters -- $p$
#     * [Solver](https://docs.sciml.ai/DiffEqDocs/stable/solvers/ode_solve/) -- `Tsit5()` is a good first choice

# PS: If you like SIR models checkout [`epirecipes/sir-julia`](https://github.com/epirecipes/sir-julia)

# The following function provides the derivatives of the model, which it changes in-place.
# Compare it with the equations above:

using OrdinaryDiffEq

function sir_ode!(du, u, p, t)
    S, I, R = u
    β, γ = p
    N = S + I + R
    infection = β * S * I / N
    recovery = γ * I
    du[1] = -infection            # Susceptible
    du[2] = infection - recovery  # Infected
    du[3] = recovery              # Recovered
    return nothing
end;

# This is what an epidemic would look like with **made-up** values `β = 0.5` and `γ = 0.05` (so $R_0 = 10$),
# in a country with the population of Brazil where 1,000 people are infected on day 0:

N = first(br.population)
u₀ = [N - 1_000.0, 1_000.0, 0.0]
prob = ODEProblem(sir_ode!, u₀, (0.0, 100.0), [0.5, 0.05])
sol = solve(prob, Tsit5(); saveat=1.0)

f = Figure(; size=(900, 400))
ax1 = Axis(f[1, 1]; xlabel="day", ylabel="millions of people")
lines!(ax1, sol.t, sol[1, :] / 1e6; label="S")
lines!(ax1, sol.t, sol[2, :] / 1e6; label="I")
lines!(ax1, sol.t, sol[3, :] / 1e6; label="R")
axislegend(ax1; position=:lc)
ax2 = Axis(f[1, 2]; xlabel="day", ylabel="millions of people")
lines!(ax2, sol.t, sol[2, :] / 1e6; label="currently infected", color=Cycled(2))
lines!(
    ax2,
    sol.t[2:end],
    -diff(sol[1, :]) / 1e6;
    label="new infections per day",
    color=Cycled(4),
)
axislegend(ax2; position=:rt)
save(joinpath(@OUTPUT, "ode_solve.svg"), f); # hide

# \figalt{Two panels over 100 days. On the left, the susceptible fall from 210 million to almost zero, the infected rise and fall, and the recovered grow. On the right, the curve of people currently infected is much higher than the curve of new infections per day}{ode_solve}
# \center{*Illustration of the SIR model with β = 0.5 and γ = 0.05, not the epidemic in Brazil*} \\

# The panel on the right is very important for what comes next. $I(t)$ is how many people are infected **right now** (epidemiologists
# call this **prevalence**). Our data is the number of **new** cases on each day (**incidence**).
# These are very different quantities! Since people only leave $S$ by getting infected, the new infections
# on day $t$ are just how much $S$ dropped since the day before:
#
# $$ \text{new infections}_t = S(t - 1) - S(t) . $$
#
# In code this is `-diff(sol[1, :])`.

# ## How to use an ODE solver in a Turing Model

# We need two more ingredients. First, in 2020 many infected people were never tested,
# so only a fraction $\rho$ of the new infections shows up in the data as confirmed cases (I assume that this fraction is constant and that cases are reported without delay).
# Second, we don't know how many people were infected when our data starts, so $I_0$ is also a parameter.
# Let's say that day 0 is March 31, that nobody had recovered yet, and that everybody else is susceptible:
# $R(0) = 0$ and $S(0) = N - I_0$. This is not exactly true, but the error is tiny for a population of 210 million.

# This is the whole model:
#
# $$
# \begin{aligned}
# \text{cases}_t &\sim \text{Negative-Binomial}(\mu_t, \phi) \\
# \mu_t &= \rho \cdot (S(t - 1) - S(t)) \\
# S(t), I(t), R(t) &= \text{solution of the SIR equations with } \beta = R_0 \cdot \gamma \\
# R_0 &\sim \text{Log-Normal}(\log(2.5), 0.5) \\
# \gamma &\sim \text{Log-Normal}(\log(1/7), 0.25) \\
# I_0 &\sim \text{Log-Normal}(\log(50000), 1) \\
# \rho &\sim \text{Beta}(1, 2) \\
# \phi^- &\sim \text{Exponential}(1) \\
# \phi &= \frac{1}{\phi^-}
# \end{aligned}
# $$

# The median of a $\text{Log-Normal}(\log(m), \sigma)$ is $m$, so the priors are easy to read:
#
# * $R_0$ -- around 2.5, which is close to the first estimates for COVID, but anything from 1 to 6.5 is plausible
# * $\gamma$ -- a person is infectious for about a week, probably between 4 and 11 days. This one is **informative on purpose**, see below
# * $I_0$ -- somewhere between 7 thousand and 350 thousand people. Brazil had almost 6 thousand confirmed cases by March 31
# * $\rho$ -- any fraction is possible, but smaller ones are more plausible
# * $\phi^-$ -- the same prior and the same negative binomial parameterization as in [9. **Bayesian Regression with Count Data**](/pages/09_count_reg/)

# Why do I need an informative prior for $\gamma$? Because the case counts alone have a hard time telling apart the duration of the infection, how fast it spreads,
# how many people were infected at the start and how many infections are reported: different combinations of them produce very similar curves.
# So the duration has to come from outside knowledge, and for this we have priors.

# Now this is the fun part. It's easy: just stick the solver inside!

using Turing
using FlexiChains
using Random: seed!
seed!(123)
setprogress!(false) # hide

function NegativeBinomial2(μ, ϕ)
    return NegativeBinomial(ϕ, ϕ / (ϕ + μ); check_args=false)
end

@model function bayes_sir(cases, days, N)
    #priors
    R₀ ~ LogNormal(log(2.5), 0.5)
    γ ~ LogNormal(log(1 / 7), 0.25)
    I₀ ~ LogNormal(log(50_000), 1)
    ρ ~ Beta(1, 2)
    ϕ⁻ ~ Exponential(1)
    ϕ = 1 / ϕ⁻
    β := R₀ * γ

    #ODE stuff
    prob = ODEProblem(sir_ode!, [N - I₀, I₀, 0.0], (0.0, days), [β, γ])
    sol = solve(prob, Tsit5(); saveat=1.0)
    new_infections = -diff(sol[1, :])
    μ = max.(ρ .* new_infections, 1e-4) # rounding errors can make a tiny number negative

    #likelihood
    cases ~ arraydist(NegativeBinomial2.(μ, ϕ))
end;

# Notice that NUTS needs the gradient of the log posterior, so Turing is differentiating **through the ODE solver**.
# And the solver doesn't even know that it is inside a Bayesian model!

# Now run the model and inspect our parameter estimates. There are two small differences from the other tutorials.
# Most random parameter values produce an epidemic that has nothing to do with Brazil's, and NUTS can get lost if it starts there.
# So I give each of the four chains a reasonable, but different, starting point with `InitFromParams`.
# And with `NUTS(1_000, 0.9)` I ask for 1,000 warm-up iterations and a target acceptance rate of 90%, which means smaller steps:

model_sir = bayes_sir(br.new_confirmed, nrow(br), N)
starts = [
    InitFromParams((; R₀=R₀, γ=1 / 7, I₀=50_000, ρ=0.3, ϕ⁻=1.0)) for
    R₀ in [1.5, 2.0, 2.5, 3.0]
]
chain_sir = sample(
    model_sir, NUTS(1_000, 0.9), MCMCThreads(), 1_000, 4; initial_params=starts
)
DataFrame(summarystats(chain_sir))

# The `rhat`s are all close to 1 and the `ess_bulk`s and `ess_tail`s are in the hundreds, so the four chains agree although they started in different places.
# And here are the 95% credible intervals:

using PosteriorStats

DataFrame(eti(chain_sir; prob=0.95, split_interval=true))

# $R_0$ is only a bit above 1, although the first estimates for COVID were between 2 and 3. And our model says
# that only about one in five infections was reported.
# But before we believe any of this, look at $\gamma$. Compare the interval in the table with the 95% interval of the prior:

quantile(LogNormal(log(1 / 7), 0.25), [0.025, 0.975])

# They are almost the same. The data taught us almost nothing about the duration of the infection, exactly as we expected. So our estimates of
# $R_0$ and $\rho$ are only as good as the assumption that people are infectious for about a week.

# Here is the posterior of $R_0$:

f, ax, d = density(vec(chain_sir[:R₀]); axis=(; xlabel=L"R_0", ylabel="density"))
save(joinpath(@OUTPUT, "r0.svg"), f); # hide

# \figalt{Density of the posterior of the basic reproduction number. All of it is above 1 and most of it is between 1.05 and 1.25}{r0}
# \center{*Posterior of the basic reproduction number*} \\

# ## Does the model fit?

# So far we only know that the diagnostics show no problem with the chains, *i.e.* that we seem to have good samples from the posterior of **this** model.
# It says nothing about the model being any good. So let's simulate the daily cases
# from the posterior with `predict()`, passing `missing` in place of the cases, and compare them with the real ones:

pred = predict(bayes_sir(missing, nrow(br), N), chain_sir)
cases_rep = pred[@varname(cases), stack = true] # iterations × chains × days
daily_quantile(q) = [quantile(vec(cases_rep[:, :, t]), q) for t in 1:nrow(br)]

f = Figure()
ax = Axis(f[1, 1]; ylabel="new confirmed cases per day (thousands)")
rangebars!(
    ax,
    br.date,
    daily_quantile(0.025) / 1_000,
    daily_quantile(0.975) / 1_000;
    color=:lightblue,
    label="95% predicted",
)
lines!(ax, br.date, daily_quantile(0.5) / 1_000; label="median predicted")
scatter!(
    ax, br.date, br.new_confirmed / 1_000; color=:black, markersize=5, label="observed"
)
axislegend(ax; position=:lt)
save(joinpath(@OUTPUT, "ppc.svg"), f); # hide

# \figalt{Observed daily cases as dots over the predicted median and a wide 95% band. The predicted curve has a single wave that peaks around the end of September, while the observed cases have a first peak in late July and August, fall until November and rise again}{ppc}
# \center{*Posterior predictive check: observed and predicted daily cases*} \\

# Not really! Our model has a single wave with a peak around the end of September, exactly when the real cases were falling between the two waves.
# The band covers most of the points only because it is huge: the negative binomial dispersion absorbs everything that the SIR curve gets wrong.

# The main suspect is the **constant $\beta$**. It says that the virus was transmitted at the same rate from April to December,
# as if there were no lockdowns, no masks, no reopening and no elections. This is a very strong simplification, and a SIR model
# with a constant $\beta$ can only produce **one** wave. So please don't read our $R_0$ and $\rho$ as facts about COVID in Brazil.
# The natural next step is to let $\beta$ change over time, for example with one value per month.
# And this is the beauty of the approach: you would only need to change the ODE function and the priors, Turing takes care of the rest.

# I hope that you have learned some new Bayesian computational skills and also took notice
# of the amazing potential of Julia's ecosystem of packages.

# ## References

# Grinsztajn, L., Semenova, E., Margossian, C. C., & Riou, J. (2021). Bayesian workflow for disease transmission modeling in Stan. ArXiv:2006.02985 [q-Bio, Stat]. http://arxiv.org/abs/2006.02985
