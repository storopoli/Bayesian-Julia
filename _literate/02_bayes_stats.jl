# # What is Bayesian Statistics?

# **Bayesian statistics** is an approach to inferential statistics based on Bayes' theorem, where available knowledge about
# parameters in a statistical model is updated with the information in observed data. The background knowledge is expressed
# as a prior distribution and combined with observational data in the form of a likelihood function to determine the posterior
# distribution. The posterior can also be used for making predictions about future events.

# **Bayesian statistics** is a departure from classical inferential statistics, also known as frequentist statistics, which
# prohibits probability statements about parameters and judges its procedures by how they would behave if we could sample
# infinitely many times from a theoretical population. Mostly notorious is null-hypothesis significance testing (NHST) based on *p*-values.
# Bayesian statistics **incorporates uncertainty** (and prior knowledge) by allowing probability statements about parameters,
# and the process of parameter value inference is a direct result of the **Bayes' theorem**.

# Bayesian statistics is **revolutionizing all fields of evidence-based science**[^evidencebased] (van de Schoot et al., 2021).
# Dissatisfaction with traditional methods of statistical inference (frequentist statistics) and the advent of computers with exponential
# growth in computing power[^computingpower] provided a rise in Bayesian statistics because it is an approach aligned with the human
# intuition of uncertainty and free of arbitrary significance thresholds, but computationally intensive.

# But before we get into Bayesian statistics, we have to talk about **probability**: the engine of Bayesian inference.

# ## What is Probability?

# > PROBABILITY DOES NOT EXIST! \\ \\ de Finetti (1974)[^deFinetti]

# These are the first words in the preface to the famous book by [Bruno de Finetti](https://en.wikipedia.org/wiki/Bruno_de_Finetti)
# (figure below), one of the most important mathematicians and philosophers of probability.
# Yes, probability does not exist. Or rather, probability as a physical quantity, objective chance, **does NOT exist**.
# De Finetti showed that, in a precise sense, if we dispense with the question of objective chance *nothing is lost*.
# The mathematics of inductive reasoning remains **exactly the same**.

# ![De Finetti](/pages/images/finetti.jpg)
#
# \center{*Bruno de Finetti*} \\

# Consider tossing a weighted coin whose bias we do not know. The tosses exhibit an
# important property: **the order does not matter**. To say that order does not matter is to say that if you take any
# finite sequence of heads and tails and shuffle the results however you want,
# the resulting sequence will have the same probability. We say that this probability is
# **invariant under permutations**.

# Or, to put it another way, for a given number of tosses the only thing that matters is the relative frequency.
# Results that have the same frequency of heads and tails consequently have the same probability.
# The frequency is considered a **sufficient statistic**. Saying that order doesn't matter or saying
# that the only thing that matters is frequency are two ways of saying exactly the same thing.
# This property is called **exchangeability** by de Finetti. Note that it asks for less than independent and identically distributed tosses: since we do not know
# the bias, every toss teaches us something about the next one. What de Finetti proved is that if we judge an endless sequence of tosses
# to be exchangeable, then our probabilities behave *as if* the coin had an unknown parameter $\theta$ (its bias), about which we
# have a probability distribution, and the tosses were independent once $\theta$ is given. That is exactly a Bayesian model with a prior
# on $\theta$. So exchangeability is what makes it possible for us to manipulate probability mathematically (or philosophically) even
# if it does not exist as a physical "thing".

# Still developing the argument:
# > "Probabilistic reasoning - always understood as subjective - stems
# > merely from our being uncertain about something. It makes no difference whether the uncertainty
# > relates to an unforeseeable future [^subjective], or to an unnoticed past, or to a past doubtfully reported
# > or forgotten [^objective]... The only relevant thing is uncertainty - the extent of our own knowledge and ignorance.
# > The actual fact of whether or not the events considered are in some sense determined, or known by other people,
# > and so on, is of no consequence." (de Finetti, 1974)

# In conclusion: no matter what the probability is, you can use it anyway, even if it is a relative frequency
# (ex: I have never ridden my bike naked, so the observed frequency of that event is ZERO) or a subjective guess
# (ex: that it never happened does not make it impossible, so maybe my probability for tomorrow is not ZERO, but 0.00000000000001;
# very unlikely, but not impossible).

# ### Mathematical Definition

# With the philosophical intuition of probability elaborated, we move on to **mathematical intuitions**.
# The probability of an event is a real number[^realnumber] between 0 and 1, where, roughly,
# 0 indicates the impossibility of the event and 1 indicates the certainty of the event. The greater the probability of an event,
# the more certain we are that it will occur. A simple example is the tossing of a fair (impartial) coin. Since the coin is fair,
# both results ("heads" and "tails") are equally likely; the probability of "heads" is equal to the probability of "tails";
# and since no other result is possible[^mutually], the probability of each of them is $\frac{1}{2}$
# (which can also be written as 0.5 or 50%).

# Regarding notation, we define $A$ as an event and $P(A)$ as the probability of event $A$, thus:

# $$ 0 \leq P(A) \leq 1 . $$

# This means that the probability of an event is a real number between 0 and 1; including 0 and 1.
# In addition, we have three axioms[^axioms], originated from Kolmogorov (1933) (figure below):

# 1. **Non-negativity**: For every event $A$, $P(A) \geq 0$. No probability is negative, regardless of the event.
# 2. **Additivity**: For two mutually exclusive events $A$ and $B$ (they cannot occur at the same time[^mutually2]): $P(A \text{ or } B) = P(A) + P(B)$. The same holds for any sequence of mutually exclusive events $A_1, A_2, \dots$: the probability that one of them occurs is $\sum_n P(A_n)$.
# 3. **Normalization**: The probability that *something* in the sample space $\Omega$ (the set of all possible outcomes) occurs is 1: $P(\Omega) = 1$. So, if $A_1, A_2, \dots$ are mutually exclusive and together cover all possible outcomes, then $\sum_n P(A_n) = 1$.

# ![Andrey Nikolaevich Kolmogorov](/pages/images/kolmogorov.jpg)
#
# \center{*Andrey Nikolaevich Kolmogorov*} \\

# With these three simple (and intuitive) axioms, we are able to **derive and construct all the mathematics of probability**.

# ### Conditional Probability

# An important concept is the **conditional probability** that we can define as the "probability that one event will occur given that
# another has occurred". The notation we use is $P(A \mid B)$, which reads as "the probability that we observe $A$ given
# that we have already observed $B$". It is defined, for $P(B) > 0$, as the share of the probability of $B$ in which $A$ also occurs:

# $$ P(A \mid B) = \frac{P(A, B)}{P(B)} . $$

# A good example is the [Texas Hold'em Poker game](https://en.wikipedia.org/wiki/Texas_hold_%27em),
# where the player receives two cards and can use five "community cards" to set up
# his "hand". Let $A$ be the event "the first card you receive is an Ace" and $K$ the event "the second card you receive is a King".
# Before you look at any card, every card in the deck is equally likely to be in any position, so the probability of the King is $\frac{4}{52}$:

# $$ P(K) = \left(\frac{4}{52}\right) = \left(\frac{1}{13}\right) \label{king} . $$

# And the probability of the Ace is also the same as \eqref{king}, $\frac{4}{52}$:

# $$ P(A) = \left(\frac{4}{52}\right) = \left(\frac{1}{13}\right) \label{ace} . $$

# However, the probability that you are dealt a King as a second card given that you have been dealt an Ace as a first card is:

# $$ P(K \mid A) = \left(\frac{4}{51}\right) \label{kingace} . $$

# Since we have one less card ($52 - 1 = 51$) because you have been dealt already an Ace (thus $A$ has been observed),
# and we have 4 Kings still in the deck, \eqref{kingace} is $\frac{4}{51}$.

# ### Joint Probability

# Conditional probability leads us to another important concept: joint probability. **Joint probability
# is the "probability that two events will both occur"**. Continuing with our Poker example, the probability
# that you will receive an Ace as the first card ($A$) and a King as the second card ($K$) is:

# $$
# \begin{aligned}
# P(A,K) &= P(A) \cdot P(K \mid A) \label{aceandking}\\
# &= \frac{1}{13} \cdot \frac{4}{51}\\
# &= \frac{4}{663} \\
# &\approx 0.006 .
# \end{aligned}
# $$

# (If you do not care about the order, "a King and then an Ace" has the same probability and you have to add the two: $\approx 0.012$.)

# Note that $P(A,K) = P(K,A)$: both are the probability that $A$ and $K$ occur, and it does not matter which one we write first.
# So we can also start from the King:

# $$
# \begin{aligned}
# P(K,A) &= P(K) \cdot P(A \mid K) \label{kingandace}\\
# &= \frac{1}{13} \cdot \frac{4}{51}\\
# &= \frac{4}{663} \\
# &\approx 0.006 .
# \end{aligned}
# $$

# This symmetry of the joint probability **always** exists, and it gives us the following identity:

# $$ P(A) \cdot P(K \mid A) = P(K) \cdot P(A \mid K) . $$

# What is *not* symmetric in general is the conditional probability. Look at the identity: $P(K \mid A)$ and $P(A \mid K)$ can only be equal
# if the baseline rates are also equal[^nulljoint]:

# $$ P(A) = P(K). $$

# Which is what happens in our example, but it is very rare in the real world.

# #### Conditional Probability is not "commutative"

# In general:

# $$ P(A \mid B) \neq P(B \mid A) \label{noncommutative} $$

# Let's see a practical example. For example, I'm feeling good and start coughing in line at the supermarket.
# What do you think will happen? Everyone will think I have COVID. The question they have to answer is "how probable is COVID, given the cough?",
# which is $P(\text{COVID} \mid \text{cough})$. But what they have in mind is $P(\text{cough} \mid \text{COVID})$:
# seeing the most common symptoms of COVID, **if you have COVID, the chance of
# coughing is very high**. But we actually cough a lot more often than we have COVID -- $P(\text{cough}) \neq P(\text{COVID})$, so:

# $$ P(\text{COVID} \mid \text{cough}) \neq P(\text{cough} \mid \text{COVID}) . $$

# It is easier to see this if we count people. Let's invent some numbers: 2% of the people have COVID, 60% of them cough, and 10% of everybody else
# coughs for other reasons. So, in a supermarket with 1,000 people, 20 have COVID and 12 of them cough. Of the other 980, 98 cough.
# If you have COVID, the probability of coughing is $\frac{12}{20} = 0.60$. But if you cough, you are one of
# $12 + 98 = 110$ people, and the probability that you have COVID is only $\frac{12}{110} \approx 0.11$.

# ### Bayes' Theorem

# This is the last concept of probability that we need to address before diving into Bayesian statistics,
# but it is the most important. Note that it is not a semantic coincidence that Bayesian statistics and Bayes' theorem
# have the same prefix.

# [Thomas Bayes](https://en.wikipedia.org/wiki/Thomas_Bayes) (1701 - 1761, figure below) was an English Presbyterian statistician,
# philosopher and minister known for formulating a specific case of the theorem that bears his name: Bayes' theorem.
# Bayes never published what would become his most famous accomplishment; his notes were edited and published
# after his death by his friend Richard Price[^thomaspricelaplace]. In his later years, Bayes was deeply interested in probability.
# Some speculate that he was motivated to refute David Hume's argument against belief in miracles based on evidence from the testimony in "An Inquiry Concerning Human Understanding".

# ![Thomas Bayes](/pages/images/thomas_bayes.gif)
#
# \center{*Thomas Bayes*} \\

# Let's move on to the theorem. Remember that we have the following identity in probability:

# $$
# \begin{aligned}
# P(A,B) &= P(B,A) \\
# P(A) \cdot P(B \mid A) &= P(B) \cdot P(A \mid B) \label{jointidentity} .
# \end{aligned}
# $$

# Ok, now move $P(B)$ in the right of \eqref{jointidentity} to the left as a division:

# $$
# \begin{aligned}
# P(A) \cdot P(B \mid A) &= \overbrace{P(B)}^{\text{this goes to $\leftarrow$}} \cdot P(A \mid B) \\
# &\\
# \frac{P(A) \cdot P(B \mid A)}{P(B)} &= P(A \mid B) \\
# P(A \mid B) &= \frac{P(A) \cdot P(B \mid A)}{P(B)}.
# \end{aligned}
# $$

# And the final result is:

# $$ P(A \mid B) = \frac{P(A) \cdot P(B \mid A)}{P(B)}. $$

# Bayesian statistics uses this theorem as **inference engine** of **parameters** of a model
# **conditioned** on **observed data**.

# ### Discrete vs Continuous Variables

# Everything that has been exposed so far is easier to picture with quantities that can only take separate values, like cards or coins.
# This was done in order to provide a better intuition of what is probability. But we do not always work with discrete quantities.
# They can be continuous, for example: age, height, weight, or the parameters of most models. But don't despair, all the rules and axioms of
# probability are also valid for continuous variables. We have to do two things. The first is to replace probabilities of single values by a
# probability **density** $p(x)$: it is not a probability, and it can even be greater than 1; what is a probability is
# the *area* under it between two values. The second is to exchange all the sums $\sum$ for integrals $\int$.
# For example, the third axiom of **Normalization** for a continuous random variable becomes:

# $$ \int_{-\infty}^{\infty} p(x) dx = 1 . $$

# To keep the notation light I will write $P$ for both probabilities and densities.

# ## Bayesian Statistics

# Now that you know what probability is and what Bayes' theorem is, I will propose the following model:

# $$
# \underbrace{P(\theta \mid y)}_{\text{Posterior}} = \frac{\overbrace{P(y \mid  \theta)}^{\text{Likelihood}} \cdot \overbrace{P(\theta)}^{\text{Prior}}}{\underbrace{P(y)}_{\text{Normalizing Constant}}} \label{bayesianstats} ,
# $$

# where:

# * $\theta$ -- parameter(s) of interest;
# * $y$ -- observed data;
# * **Prior** -- previous probability of the parameter value(s)[^prior] $\theta$;
# * **Likelihood** -- probability of the observed data $y$ conditioned on the parameter value(s) $\theta$;
# * **Posterior** -- posterior probability of the parameter value(s) $\theta$ after observing the data $y$; and
# * **Normalizing Constant** -- the probability of the data averaged over everything the prior considers possible, $P(y) = \int P(y \mid \theta) P(\theta) d\theta$ (a sum if $\theta$ is discrete), also known as **marginal likelihood** or **evidence**. It does not depend on $\theta$. Its role is to make the posterior sum (or integrate) to 1, so that it is a valid probability distribution. We will talk more about this constant in [5. **Markov Chain Monte Carlo (MCMC)**](/pages/05_MCMC/).

# Bayesian statistics allow us **to directly quantify the uncertainty** related to the value of one or more parameters of our model
# conditioned on the observed data. This is the **main feature** of Bayesian statistics, for we are directly estimating
# $P(\theta \mid y)$ using Bayes' theorem. The resulting estimate is totally intuitive: it simply quantifies the uncertainty
# we have about the value of one or more parameters conditioned on the data, the assumptions of our model (likelihood) and
# the previous probability (prior) we have about such values.

# Let's see Bayes' theorem at work. Suppose that you flip a coin 10 times and get 8 heads, and you want to know $\theta$, the
# probability of heads. Before flipping it, you believed that the coin was probably not too far from fair,
# which I will encode as a $\text{Beta}(5, 5)$ prior (more on this distribution in [3. **Common Probability Distributions**](/pages/03_prob_dist/)).
# We only need to multiply the prior by the likelihood for many values of $\theta$, and then divide by $P(y)$:

using CairoMakie
using Distributions
update_theme!(; fontsize=16, linewidth=3, size=(700, 450))

θ = range(0, 1; length=1_001)
prior = pdf.(Beta(5, 5), θ)
likelihood = pdf.(Binomial.(10, θ), 8)
p_y = sum(likelihood .* prior) * step(θ) # the integral, as a sum of thin rectangles
posterior = likelihood .* prior ./ p_y

f = Figure()
ax = Axis(f[1, 1]; xlabel="θ (probability of heads)", ylabel="Density")
lines!(ax, θ, prior; label="Prior")
lines!(ax, θ, likelihood ./ (sum(likelihood) * step(θ)); label="Likelihood (rescaled)")
lines!(ax, θ, posterior; label="Posterior")
axislegend(ax; position=:lt)
save(joinpath(@OUTPUT, "bayes_rule.svg"), f); # hide

# \figalt{Three curves over the probability of heads. The prior peaks at 0.5, the likelihood at 0.8, and the posterior lies between them and is narrower than the prior}{bayes_rule}
# \center{*Bayes' theorem at work: 8 heads in 10 coin flips*} \\

# The prior peaks at 0.5 and the likelihood at 0.8, the proportion of heads that we have observed. The posterior is a compromise between
# the two, and peaks at about 0.67. It is also narrower than the prior: we have learned something from the data.
# With more coin flips the likelihood would be narrower and would pull the posterior even closer to it.
# (The likelihood is not a probability distribution over $\theta$, so I've rescaled it to have an area of 1 and fit in the same figure.)

# ## Frequentist Statistics

# To contrast with Bayesian statistics, let's look at the frequentist statistics, also known as "classical statistics".
# And already take notice: **it is not something intuitive** like the Bayesian statistics.

# For frequentist statistics, the researcher is **prohibited from making probabilistic conjectures about parameters**.
# Parameters are fixed quantities. The only issue is that we do not
# directly observe them, but they are not random and do not have a probability distribution. Therefore, for
# the frequentist approach, parameters are unobserved quantities of interest about which we do not make probabilistic conjectures.

# What, then, is uncertain in frequentist statistics? Short answer: **the observed data**. For the frequentist approach, the
# sample is uncertain. Thus, we can only make probabilistic conjectures about our sample. Therefore, the uncertainty is expressed
# in the probability that I will obtain data similar to those that I obtained if I sampled from a population of interest infinite
# samples of the same size as my sample[^warning]. In other words, uncertainty
# only exists if I consider an infinite sampling process and extract a frequency from that process. **The probability only
# exists if it represents a frequency**. Frequentist statistics is based on an "infinite sampling process of a population that
# I have never seen", strange as it may sound.

# For the frequentist approach, there is no *posterior* or *prior* probability since both involve parameters, and we saw that this
# is a no-no on frequentist soil. Everything that is necessary for statistical inference comes from **how the data would vary from sample to sample**
# if the parameters were fixed, that is, from $P(y \mid \theta)$ seen as a distribution of $y$[^likelihoodsubj].

# In addition, for reasons of ease of computation, since most of these methods were invented in the first half of the 20th century
# (without any help of a computer), very often only the parameter value(s) that maximize(s) the likelihood function is(are)
# computed[^likelihoodopt]. From this optimization process we extract the **mode** of the likelihood function
# (*i.e.* the place where it has its maximum value). The maximum likelihood estimate (MLE) is the parameter value under which the data that
# you've collected are more probable than under any other parameter value:

# $$ \hat{\theta} = \arg\max_{\theta} P(y \mid \theta) . $$

# Note that the data $y$ are fixed here, and what we vary is $\theta$. In our coin example, the MLE is the place where the likelihood peaks: 0.8.
# And how do we express uncertainty? By imagining what would happen to $\hat{\theta}$ if we could repeat the whole study,
# infinite times, with new $N$-sized samples from the same population[^warning2].

# Summarizing a whole function by its mode works well in the fairytale world where everything is symmetric and bell-shaped, like a normal distribution, in which the mode is equal
# to the median and to the mean -- $\text{mean} = \text{median} = \text{mode}$. For simple models and large samples the likelihood does look like that, as a function of $\theta$.
# There is only one problem, this is often not true (see figure below) with small samples, or when we are dealing with
# multiple parameters with complex relationships between them (complex models).

# ![Assumptions vs Reality](/pages/images/assumptions-vs-reality.jpeg)
#
# \center{*Assumptions vs Reality. Figure by [Katherine Hoffman](https://www.khstats.com/blog/tmle/tutorial/). Authorized Reproduction*} \\

# A brief sociological and computational explanation is worthwhile of why frequentist (classical) statistics prohibit probabilistic
# conjectures about parameters and we are mostly left with optimizing (finding the maximum value of a function) rather than exploring
# the **complete likelihood function** (in other words, "to pull up the whole file" of the likelihood
# instead of just the mode).

# On the sociological side of things, science at the beginning of the 20th century assumed that it should be strictly objective and
# all subjectivity must be banned. Therefore, since the estimation of the posterior probability of parameters involves
# elucidating a prior probability of parameters, such a method should not be allowed in science, as it brings subjectivity
# (we know today that nothing in human behavior is purely objective, and subjectivity permeates all human endeavors).

# Regarding the computational side of things, in the 1930s without computers it was much easier to use strong assumptions about
# the data to get a value from a statistical estimation using mathematical derivations than to calculate the statistical estimation
# by hand without depending on such assumptions. For example: Student's famous $t$ test is a test that indicates when we can
# reject that the mean of a certain variable of interest is equal between two groups (famous null hypothesis - $H_0$). This
# test starts from the assumptions that the variable of interest is distributed according to a normal distribution in each group (assumption 1
# -- normality of the dependent variable), that its variance is the same in both groups
# (assumption 2 -- homogeneity of the variances), and that the observations are independent (assumption 3
# -- independence). Then, if $H_0$ is true, the difference between the means of the groups divided by its standard error follows a
# Student-$t$ distribution (hence the name of the test).

# So statistical estimation comes down to calculating the average of two groups, the variance of both groups for a variable
# of interest and looking for the associated $p$-value in a table and see if we can reject the $H_0$. This was valid when
# everything we had to do was calculated by hand. Today, with a computer with 1 million times more memory than the Apollo 11 computer
# (one that took humanity to the moon) in your pocket [^computingpower], I don't know if it is still valid.

# ### $p$-values

# > $p$-values are hard to understand, $p < 0.05$.

# ![p-values are hard to understand](/pages/images/meme-pvalue2.jpg)

# Since I've mentioned the $p$ word, let me explain what it is. First, the correct[^booksp] statistics textbook definition:

# > $p$-value is the probability of obtaining test results at least as extreme as the results actually observed, under the assumption that the null hypothesis is correct.

# Unfortunately with frequentist statistics you have to choose one of two qualities for explanations: intuitive or accurate[^aschwanden].

# If you write this definition in any test, book or scientific paper, you are 100% accurate and correct in defining what a $p$-value is.
# Now, understanding this definition is complicated. For that, let's break this definition down into parts for a better understanding:

# * **"probability of obtaining test results.."**: notice that $p$-values are related to your data and not your theory or hypothesis.
# * **"...at least as extreme as the results actually observed..."**: we add up the probability of all the results that are as far as, or farther from, what the null hypothesis predicts than the result that we have actually observed. Don't confuse this with the threshold $\alpha$, which is not part of the definition. It is something that we choose *before* seeing the data in order to make a decision. We generally stipulate alpha at 5% ($\alpha = 0.05$) and, if the $p$-value is below it, we characterize the result as **significant**.
# * **"... under the assumption that the null hypothesis is correct."**: every statistical test that has a $p$-value has a null hypothesis (usually written as $H_0$). The null hypothesis is often, but not always, that there is **no effect**. For example, the null hypothesis of the Shapiro-Wilk test is "the data come from a Normal distribution", that of the Kolmogorov-Smirnov test is "the data come from this specific distribution" and that of the Levene test is "the group variances are equal". Whenever you see a $p$-value, ask yourself: "What is the null hypothesis that this test assumes is correct?".

# To understand the $p$-value of any statistical test first find out what is the null hypothesis behind that test. The
# definition of $p$-value will not change. In every test it is always the same. What changes with the test is the null hypothesis (and which results count as "extreme").
# Each test has its $H_0$. For example, some common statistical tests ($\text{D}^*$ = data at least as extreme as the results actually observed):

# * $t$ Test: $P(\text{D}^* \mid \text{there is no difference between the means of the two groups})$
# * ANOVA: $P(\text{D}^* \mid \text{there are no differences among the means of the groups})$
# * Regression: $P(\text{D}^* \mid \text{the coefficient is zero})$
# * Shapiro-Wilk: $P(\text{D}^* \mid \text{the data come from a normal distribution})$

# $p$-value is the probability of data at least as extreme as those you obtained given that the null hypothesis is true. For those who like
# mathematical formalism: $p = P(\text{D}^* \mid H_0)$. In English, this expression means "the probability of $\text{D}^*$ conditioned on $H_0$".
# Before moving on to an example that attempts to formalize an intuition about $p$-values, it is important to note that
# $p$-values say something about **data** and not **hypotheses**. For $p$-value, **the null hypothesis is true, and we are
# only evaluating whether the data conforms to this null hypothesis or not**. If you leave this tutorial armed with this intuition,
# the world will be rewarded with researchers better prepared to qualify and interpret evidence ($p <0.05$).

# \note{**Intuitive Example** of a $p$-value:
#
# Imagine that you have a coin that you suspect is biased towards a higher probability of flipping "heads" than "tails".
# (Your null hypothesis is then that the coin is fair.) You flip the coin 100 times and get 60 heads.
# The $p$-value will not tell you if the coin is fair, but it will tell you the probability of getting at least 60 heads
# if the coin were fair. That's it - nothing more.}

# We can compute and draw it. A fair coin produces a number of heads that follows a $\text{Binomial}(100, 0.5)$
# distribution, and the $p$-value is the sum of all the bars from 60 onwards:

fair_coin = Binomial(100, 0.5)
p_value = sum(pdf.(fair_coin, 60:100))

# About 0.03. This is a *one-sided* $p$-value, because we only suspected a bias towards heads. If we had no idea about the direction
# of the bias, results at least as far from 50 on the other side (40 heads or fewer) would also count as "at least as extreme",
# and the $p$-value would be twice as large:

2 * p_value

# So which results count as "extreme" is part of the test, and it must be decided before looking at the data.
# Here is the figure for the one-sided case:

f = Figure()
ax = Axis(
    f[1, 1]; xlabel="Number of heads in 100 flips", ylabel="Probability if the coin is fair"
)
barplot!(ax, 30:59, pdf.(fair_coin, 30:59); label="Less than 60 heads")
barplot!(ax, 60:70, pdf.(fair_coin, 60:70); label="60 heads or more (the p-value)")
axislegend(ax; position=:lt)
save(joinpath(@OUTPUT, "pvalue.svg"), f); # hide

# \figalt{Bar chart of the probability of each number of heads in 100 flips of a fair coin, centered on 50. The small bars from 60 heads onwards are highlighted}{pvalue}
# \center{*The $p$-value of 60 heads in 100 flips, when we suspect that the coin favors "heads"*} \\

# #### $p$-values -- A historical perspective

# There is no way to understand $p$-values if we do not understand its origins and historical trajectory.
# The idea of calculating such a probability was already present in the work of Karl Pearson (1900), but it was the statistician Ronald Fisher[^fisher] (figure below)
# who made it popular with his book *Statistical methods for research workers* (Fisher, 1925). Fisher saw
# the $p$-value as a measure of the strength of the evidence against the null hypothesis, and suggested 0.05 (5% significance) as a convenient level
# to conclude that there is evidence against the tested hypothesis, although not as an absolute rule. Fisher did not stop
# there but rated the strength of the evidence against the null hypothesis. He proposed "if $p$ is between 0.1 and 0.9 there
# is certainly no reason to suspect the hypothesis tested. If it is below 0.02 it is strongly indicated that the hypothesis fails
# to account for the whole of the facts. We shall not often be astray if we draw a conventional line at 0.05". Since Fisher made
# this statement almost 100 years ago, the 0.05 threshold has been used by researchers and scientists worldwide and it has become
# ritualistic to use 0.05 as a threshold as if other thresholds could not be used or even considered.

# ![Ronald Fisher](/pages/images/fisher.jpg)
#
# \center{*Ronald Fisher*} \\

# After that, the threshold of 0.05, now established as unquestionable, strongly influenced statistics and science. But there is
# no reason against adopting other thresholds ($\alpha$) like 0.1 or 0.01 (Lakens et al., 2018). If well argued, the choice of
# thresholds other than 0.05 can be welcomed by editors, reviewers and advisors. And remember that evidence does not come in steps.
# There is no reason to differentiate a $p$ of 0.049 against a $p$ of 0.051. The psychologists Ralph Rosnow and Robert Rosenthal
# already said "surely, God loves the .06 nearly as much as the .05" (Rosnow & Rosenthal, 1989).

# In the last year of his life, Fisher published an article (Fisher, 1962) examining the possibilities of Bayesian methods,
# but with prior probabilities to be determined experimentally. Some authors even speculate (Jaynes, 2003) that if Fisher
# were alive today, he would probably be a "Bayesian".

# ### What the $p$-value is not

# ![meme-pvalue](/pages/images/meme-pvalue.jpg)

# With the definition and a well-anchored intuition of what $p$-value is, we can move on to what the $p$-value **is not**!

# 1. **$p$-value is not the probability of the null hypothesis** - Famous confusion between $P(\text{D}^* \mid H_0)$ and $P(H_0 \mid \text{D})$. $p$-value is not the probability of the null hypothesis, but the probability of data at least as extreme as those you obtained if it were true. To get $P(H_0 \mid \text{D})$ you need Bayesian statistics.

# 2. **$p$-value is not the probability of the data being produced by chance** - No! Nobody said anything of "being produced by chance". Again: $p$-value is the probability to get results at least as extreme as those that were observed, given that the null hypothesis is true.

# 3. **$p$-value does not measure the size of the effect** - $p$-value does not say anything about the size of the effect. Just about whether the observed data differs from what is expected under the null hypothesis. It is clear that large effects are more likely to be statistically significant than small effects. But this is not a rule: with a large enough sample even a tiny and irrelevant effect will be significant. So never judge a finding by its $p$-value, but by its effect size. In addition, $p$-values can be "hacked" in a number of ways (Head et al., 2015).

# ### Confidence Intervals

# To conclude, let's talk about the famous **confidence intervals**. Despite the name, they do not tell us how probable it is that
# a parameter lies in some interval (remember probabilistic conjectures about parameters are prohibited in frequentist-land). Wait for it!
# Here is the definition of confidence intervals:

# > "An X% confidence interval for a parameter $\theta$ is an interval $(L, U)$ generated
# > by a procedure that in repeated sampling has an X% probability of containing the true value of $\theta$, for all possible
# > values of $\theta$."
# > \\ \\
# > Morey et al. (2016), after Jerzy Neyman, the "father" of confidence intervals (see figure below) (Neyman, 1937).

# ![Jerzy Neyman](/pages/images/neyman.jpeg)
#
# \center{*Jerzy Neyman*} \\

# Again the idea of sampling an infinite number of times from a population you have never seen. For example: let's say
# that you performed a statistical analysis to compare the effectiveness of a public policy in two groups and you obtained
# the difference between the average of those groups. You can express the uncertainty of this difference as a confidence interval. We generally
# choose 95% confidence (since it is analogous to $p < 0.05$). You then write in your paper that the "observed difference between
# groups is 17 (95% CI: 10.5 - 23.5)."
# This means that approximately 95 studies out of 100 would compute a confidence interval that contains the true mean difference
# -- but it says nothing about which ones those are (whereas the data might).
# In other words, 95% is a property of the *procedure*, not of the particular interval that you have in your hands.
# The interval from 10.5 to 23.5 either contains the true difference or does not, and frequentist statistics does not
# assign a probability to that. It does **not** say that there is a 95% probability that the true difference is between 10.5 and 23.5,
# which is what almost everybody thinks it says.

# We can do this repeated sampling in the computer, where we know the truth. Let's simulate 100 studies. Each one takes a sample of 20
# observations from a population with a mean of 10, and calculates a 95% confidence interval for the mean (with the Student-$t$ distribution):

using Random: seed!
seed!(123)

true_mean = 10
n = 20

samples = [rand(Normal(true_mean, 2), n) for study in 1:100]
means = mean.(samples)
margins = quantile(TDist(n - 1), 0.975) .* std.(samples) ./ sqrt(n)
misses = abs.(means .- true_mean) .> margins

f = Figure(; size=(700, 600))
ax = Axis(f[1, 1]; xlabel="95% confidence interval for the mean", ylabel="Study")
colors = [miss ? :red : :gray for miss in misses]
errorbars!(ax, means, 1:100, margins; direction=:x, color=colors, linewidth=2)
vlines!(ax, true_mean; color=:black)
save(joinpath(@OUTPUT, "confidence_intervals.svg"), f); # hide

# \figalt{One hundred horizontal intervals around a vertical line that marks the true mean. Almost all cross the line and a few, in red, do not}{confidence_intervals}
# \center{*Confidence intervals of 100 simulated studies. In red, those that do not contain the true mean (black line)*} \\

# And the number of studies whose interval does not contain the true mean is:

count(misses)

# It will not be exactly 5 in every 100 studies, but it gets closer and closer to 5% as we simulate more of them. Now put yourself in the shoes of one of these researchers. You only have
# one of the intervals, there is no black line, and nobody tells you if yours is gray or red.

# #### Confidence Intervals (Frequentist) vs Credible Intervals (Bayesian)

# Bayesian statistics have a concept similar to the confidence intervals of frequentist statistics. This concept is called
# **credible interval**. And, unlike the confidence interval, its definition is intuitive. A **credible interval** is
# an interval that contains the parameter of interest with a given probability, conditioned on the observed
# data, the likelihood - $P(y \mid \theta)$; and the prior probability of the parameter of interest - $P(\theta)$. It is basically a "slice" of
# the posterior probability of the parameter restricted to a certain level of probability. For example: there is a 95% probability that
# a 95% credible interval contains the value of our parameter of interest. That simple...

# But why do we need an interval at all? Why not report only the most probable value? As an example, imagine that the posterior of $\theta$ is
# the one in the figure below, a Log-Normal distribution with $\mu = 0$ and $\sigma = 2$ (these are the mean and the standard deviation of $\log \theta$,
# and not of $\theta$). The green dot
# shows the mode of the posterior, also known as the *maximum a posteriori* (MAP) estimate. It is the closest Bayesian relative of the MLE:
# the two coincide if the prior is uniform. And in
# the shaded area we have the 50% credible interval of the value of $\theta$, which is the interval between the 25% percentile
# and the 75% percentile of the probability density of $\theta$:

d = LogNormal(0, 2)
q25, q75 = quantile(d, [0.25, 0.75])

f = Figure()
ax = Axis(f[1, 1]; xlabel=L"\theta", ylabel="Density")
xs = 0:0.001:4
inside = range(q25, q75; length=100)
band!(
    ax, inside, 0, pdf.(d, inside); color=(:steelblue, 0.5), label="50% credible interval"
)
lines!(ax, xs, pdf.(d, xs); label="Posterior")
scatter!(ax, mode(d), pdf(d, mode(d)); color=:green, markersize=15, label="Mode (MAP)")
axislegend(ax)
save(joinpath(@OUTPUT, "lognormal.svg"), f); # hide

# \figalt{A very asymmetric density with a green dot at its peak, close to zero, and a shaded 50% interval to the right of it that does not include the peak}{lognormal}
# \center{_**Log-Normal**: Mode vs Credible Interval_} \\

# The mode and the limits of the interval are:

mode(d), q25, q75

# The mode is almost zero and is not even inside the 50% credible interval. It is the place where the density is highest, but there is
# very little probability around it. If we had reported only the mode, we would have given a very misleading idea of the plausible values of $\theta$.

# Now an example of a multimodal distribution[^multimodal]. The figure below shows a posterior with two modes,
# 2 and 10[^multimodal2]. The green dot again shows the mode of the posterior: even with 2 modes, optimization gives us, at best, the highest one[^multimodal3].
# And in the shaded area we have the 50% credible interval of the value of $\theta$, which is the interval between the
# 25% percentile and the 75% percentile of the probability density of $\theta$:

d = MixtureModel([Normal(2, 1), Normal(10, 1)], [0.6, 0.4])
q25, q75 = quantile(d, [0.25, 0.75])

# But there is another way of choosing the 50% of the probability that goes inside the interval: take the most probable values first. This is called the
# **highest density interval** (HDI), and it can have more than one piece. The package `PosteriorStats.jl` calculates it from samples of the posterior
# (don't worry, in the next tutorials we'll always have samples):

using PosteriorStats

draws = rand(d, 100_000)
hdis = hdi(draws; prob=0.5, method=:multimodal)

# Here are both, side by side:

xs = -2:0.01:14
f = Figure(; size=(700, 600))
ax1 = Axis(f[1, 1]; title="50% interval between percentiles", ylabel="Density")
ax2 = Axis(
    f[2, 1]; title="50% highest density interval", xlabel=L"\theta", ylabel="Density"
)

inside = range(q25, q75; length=100)
band!(ax1, inside, 0, pdf.(d, inside); color=(:steelblue, 0.5))
for piece in hdis
    x = range(minimum(piece), maximum(piece); length=100)
    band!(ax2, x, 0, pdf.(d, x); color=(:steelblue, 0.5))
end

for ax in [ax1, ax2]
    lines!(ax, xs, pdf.(d, xs); label="Posterior")
    scatter!(ax, 2, pdf(d, 2); color=:green, markersize=15, label="Mode (MAP)")
    axislegend(ax)
end
save(joinpath(@OUTPUT, "mixture.svg"), f); # hide

# \figalt{Two panels with the same density with two peaks, at 2 and 10. In the first, a single shaded interval covers the empty region between the peaks. In the second, there is one short shaded interval around each peak}{mixture}
# \center{_**Mixture**: Mode vs Credible Intervals_} \\

# The mode ignores the second group of plausible values, which holds 40% of the probability. The interval between percentiles is not a good summary
# either: it includes the region around 6, which has almost no probability. The highest density interval tells us that there are two groups of plausible values.
# The lesson is that any single number, and any single interval, is just a summary
# of the **complete posterior distribution**. And the complete distribution is precisely what Bayesian statistics gives us. So, always plot it!

# ## Bayesian Statistics vs Frequentist Statistics

# What we've seen so far can be summarized in the table below:

# |                   | **Bayesian Statistics**                           | **Frequentist Statistics**                                          |
# |-------------------|---------------------------------------------------|---------------------------------------------------------------------|
# | **Data**          | Fixed once observed                               | Uncertain -- Random                                                 |
# | **Parameters**    | Uncertain -- Random                               | Fixed -- Non-random                                                 |
# | **Inference**     | Uncertainty over parameter values                 | Uncertainty over hypothetical repetitions of the sampling procedure |
# | **Probability**   | Degree of belief (subjective)                     | Long-run frequency (objective, but with strong model assumptions)   |
# | **Uncertainty**   | Credible Interval -- 95% probability that it contains $\theta$, given $y$ | Confidence Interval -- 95% of the intervals built this way contain $\theta$ |

# ## Advantages of Bayesian Statistics

# Finally, I summarize the main **advantages of Bayesian statistics**:

# * Natural approach to express uncertainty
# * Ability to incorporate prior information
# * Greater model flexibility
# * Complete posterior distribution of parameters
#    * Credible Intervals instead of Confidence Intervals
# * Natural propagation of uncertainty

# And I believe that I also need to show the main **disadvantage**:

# * Slow model estimation speed (30 seconds instead of 3 seconds using the frequentist approach)

# ## The beginning of the end of Frequentist Statistics

# \center{*Götterdämmerung*} \\

# Dear reader, know that you are at a time in history when Statistics is undergoing **major changes**.
# I believe that frequentist statistics, especially the way we qualify evidence and hypotheses with $p$-values,
# will transform in a "significant" way. In 2016, the American Statistical Association (ASA, the world's
# largest professional statistical organization) published a statement on $p$-values (Wasserstein & Lazar, 2016).
# The statement warns against the same misunderstandings that we talk about here: $p$-values do not measure the probability that a hypothesis is true,
# nor the size or the importance of an effect, and scientific conclusions should not be based only on whether a $p$-value passes a specific threshold.
# Despite what many statistical books, teaching
# materials and published articles say, $p$-values below 0.05 do not "prove" the reality of anything. Nor, at this point,
# do the $p$-values above 0.05 refute anything. ASA's statement has thousands of citations causing significant impact.
# As an example, an international symposium was held in 2017 that led to a special open access edition of *The American
# Statistician* dedicated to practical ways to abandon $p <0.05$ (Wasserstein, Schirm & Lazar 2019).

# Soon after, more attempts and claims followed. In September 2017, *Nature Human Behaviour* published a comment signed by 72 researchers proposing
# that the default significance level for claims of new discoveries be reduced from $0.05$ to $0.005$ (Benjamin et al., 2018).
# They argue that this simple step would help
# tackle the problem of the science replicability crisis, which many believe is a consequence, at least in part, of the abusive use of
# $p$-values (Ioannidis, 2019). In addition, many have gone a step further and suggest that science abandons once and for all
# the idea of *statistical significance*, that is, the use of $p$-values to split results into "significant" and "not significant", but not necessarily
# the $p$-values themselves (Amrhein, Greenland & McShane, 2019; Nature, 2019). As for what should be the main inference tool, there is no consensus.
# Many suggest (myself included) Bayesian statistics (Goodman, 2016; see van de Schoot et al. (2021) for an overview).

# ## Turing

# [Turing](https://turinglang.org/) (Ge, Xu & Ghahramani, 2018) is a **probabilistic programming interface written in Julia**
# (Bezanson, Edelman, Karpinski & Shah, 2017). It enables **intuitive modeling syntax** with
# **flexible composable probabilistic programming inference**. Turing supports a wide range of
# **sampling based inference algorithms** by **combining model inference with differentiable
# programming interfaces** in Julia. Yes, Julia is that amazing. The same differentiable stuff that you develop
# for optimization in neural networks you can plug it in to a probabilistic programming framework and it will work
# *without* much effort and boiler-plate code. Most importantly, Turing inference is **composable**: it combines Markov chain
# sampling operations on subsets of model variables, e.g. using a combination of a Hamiltonian Monte Carlo (HMC) engine and
# a particle Gibbs (PG) engine. This composable inference engine allows the user to **easily switch** between black-box style
# inference methods such as HMC, and customized inference methods.

# I believe Turing is the most **important and popular probabilistic language framework in Julia**. It is what PyMC and Stan
# are for Python and R, but for Julia. Furthermore, you don't have to do "cartwheels" with PyTensor backends and tensors like
# in PyMC or learn a new language to declare your models like in Stan (or even have to debug C++ stuff).
# Turing is **all** Julia. It uses Julia arrays, Julia distributions, Julia autodiff, Julia plots, Julia random number generator,
# Julia MCMC algorithms etc. I think that developing and estimating Bayesian probabilistic models using Julia and Turing is
# **powerful**, **intuitive**, **fun**, **expressive** and allows **easily new breakthroughs** simply by being 100% Julia and
# embedded in Julia ecosystem. As discussed in [1. **Why Julia?**](/pages/01_why_Julia/), having multiple dispatch with
# LLVM's JIT compilation allows us to combine code, types and algorithms in a very powerful and yet simple way.
# By using Turing in this context, a researcher (or a curious Joe) can develop new methods and extend the frontiers
# of Bayesian inference with new models, samplers, algorithms, or any mix-match of those.

# ## Footnotes
#
# [^evidencebased]: personally, like a good Popperian, I don't believe there is science without being evidence-based; what does not use evidence can be considered as logic, philosophy or social practices (no less or more important than science, just a demarcation of what is science and what is not; eg, mathematics and law).
# [^computingpower]: your smartphone (iPhone 12 - 4GB RAM) has 1,000,000x (1 million) more memory than the computer that was aboard the Apollo 11 (4kB RAM) which took the man to the moon. Detail: this on-board computer was responsible for lunar module navigation, route and controls.
# [^deFinetti]: if the reader wants an in-depth discussion see Nau (2001).
# [^subjective]: my observation: related to the subjective Bayesian approach.
# [^objective]: my observation: related to the objective frequentist approach.
# [^realnumber]: a number that can be expressed as a point on a continuous line that goes from minus infinity to plus infinity $(-\infty, +\infty)$; for those who like computing it is (approximately) a floating point `float` or `double`.
# [^mutually]: *i.e.* the events are "mutually exclusive" (they cannot both occur) and "exhaustive" (one of them has to occur).
# [^axioms]: in mathematics, axioms are assumptions assumed to be true that serve as premises or starting points for the elaboration of arguments and theorems. Often we can exchange an axiom for another one and get a different theory, for example non-Euclidean geometry replaces Euclid's fifth axiom on parallel lines. The three axioms of probability are the standard foundation, although some people dispute details. De Finetti himself only accepted additivity for a finite number of events.
# [^mutually2]: for example, the result of a given coin is one of two mutually exclusive events: heads or tails.
# [^nulljoint]: or if $A$ and $K$ can never occur together, in which case both conditional probabilities are zero.
# [^thomaspricelaplace]: the theorem is sometimes called Bayes-Price-Laplace, as Thomas Bayes was the first to discover a special case of it, Richard Price edited his notes and presented them to the Royal Society of London in 1763, and Pierre-Simon Laplace rediscovered the theorem in 1774, apparently without knowing about Bayes' work, gave it its general form and used it for statistical inference with population data.
# [^prior]: I will cover prior probabilities in the content of tutorial [4. **How to use Turing**](/pages/04_Turing/).
# [^warning]: I warned you that it was not intuitive...
# [^likelihoodsubj]: something worth noting: choosing a likelihood also carries **a lot of subjectivity**.
# [^likelihoodopt]: for those who have a thing for mathematics (like myself), we calculate at which point of $\theta$ the derivative of the likelihood function is zero - $\mathcal{L}^\prime = 0$ (and check that it is the maximum). So we are talking really about an optimization problem that for some likelihood functions we can have a closed-form analytical solution.
# [^warning2]: did I forget to warn you that it is not so intuitive?
# [^booksp]: there are several textbooks that have wrong definitions of what a $p$-value is. If you don't believe me, see Cassidy et al. (2019), who looked at introductory psychology textbooks and found that 89% of those that define or explain statistical significance do so incorrectly.
# [^aschwanden]: this duality is from the science journalist Christie Aschwanden, who asked several scientists to explain $p$-values in plain words: ["You can get it right, or you can make it intuitive, but it's all but impossible to do both"](https://fivethirtyeight.com/features/not-even-scientists-can-easily-explain-p-values/).
# [^fisher]: Ronald Fisher's personality and life controversy deserves a footnote. His contributions were undoubtedly crucial to the advancement of science and statistics. His intellect was brilliant and his talent already flourished young: before turning 33 years old he had proposed the maximum likelihood estimation method (MLE) (Stigler, 2007) and also created the concept of degrees of freedom when proposing a correction in Pearson's chi-square test (Baird, 1983). He also invented the Analysis of Variance (ANOVA) and was the great promoter of randomization as a way of carrying out experiments. Not everything is golden in Fisher's life, he was a eugenicist and had a very strong view on ethnicity and race, advocating the superiority of certain ethnicities. Furthermore, he was extremely intransigent, and fought bitterly with the critics of his theories and publications. Among them were Jerzy Neyman and Egon Pearson, who proposed a rival way of testing hypotheses (Neyman & Pearson, 1933), with an alternative hypothesis, a threshold $\alpha$ fixed in advance and a decision at the end, instead of a $p$-value that measures evidence. What we see today in the monopoly of null hypothesis significance testing is a mix of both approaches, which neither side proposed.
# [^multimodal]: which is not uncommon to see in the real world.
# [^multimodal2]: for the curious it is a mixture of two normal distributions both with standard deviation 1, but with different means. To complete it assigns the weights of 60% for the distribution with an average of 2 and 40% for the distribution with an average of 10.
# [^multimodal3]: I say "at best" because the usual iterative maximization procedures only look around the place where they start, so there is a risk of them becoming stuck in the second -- lower-valued -- mode of the distribution.

# ## References
#
# Amrhein, V., Greenland, S., & McShane, B. (2019). Scientists rise up against statistical significance. *Nature*, 567(7748), 305–307. https://doi.org/10.1038/d41586-019-00857-9
#
# Baird, D. (1983). The fisher/pearson chi-squared controversy: A turning point for inductive inference. *The British Journal for the Philosophy of Science*, 34(2), 105–118.
#
# Benjamin, D. J., Berger, J. O., Johannesson, M., Nosek, B. A., Wagenmakers, E.-J., Berk, R., … Johnson, V. E. (2018). Redefine statistical significance. *Nature Human Behaviour*, 2(1), 6–10. https://doi.org/10.1038/s41562-017-0189-z
#
# Bezanson, J., Edelman, A., Karpinski, S., & Shah, V. B. (2017). Julia: A fresh approach to numerical computing. SIAM Review, 59(1), 65–98.
#
# Cassidy, S. A., Dimova, R., Giguère, B., Spence, J. R., & Stanley, D. J. (2019). Failing Grade: 89% of Introduction-to-Psychology Textbooks That Define or Explain Statistical Significance Do So Incorrectly. *Advances in Methods and Practices in Psychological Science*, 2(3), 233–239. https://doi.org/10.1177/2515245919858072
#
# de Finetti, B. (1974). *Theory of Probability*. New York: John Wiley & Sons.
#
# Eckhardt, R. (1987). Stan Ulam, John von Neumann, and the Monte Carlo Method. *Los Alamos Science*, 15(30), 131–136.
#
# Fisher, R. A. (1925). *Statistical methods for research workers*. Oliver; Boyd.
#
# Fisher, R. A. (1962). Some Examples of Bayes’ Method of the Experimental Determination of Probabilities A Priori. *Journal of the Royal Statistical Society. Series B (Methodological)*, 24(1), 118–124. Retrieved from https://www.jstor.org/stable/2983751
#
# Ge, H., Xu, K., & Ghahramani, Z. (2018). Turing: A Language for Flexible Probabilistic Inference. International Conference on Artificial Intelligence and Statistics, 1682–1690. http://proceedings.mlr.press/v84/ge18b.html
#
# Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013). *Bayesian Data Analysis*. Chapman and Hall/CRC.
#
# Goodman, S. N. (2016). Aligning statistical and scientific reasoning. *Science*, 352(6290), 1180–1181. https://doi.org/10.1126/science.aaf5406
#
# Head, M. L., Holman, L., Lanfear, R., Kahn, A. T., & Jennions, M. D. (2015). The extent and consequences of p-hacking in science. *PLoS Biol*, 13(3), e1002106.
#
# Ioannidis, J. P. A. (2019). What Have We (Not) Learnt from Millions of Scientific Papers with <i>P</i> Values? *The American Statistician*, 73(sup1), 20–25. https://doi.org/10.1080/00031305.2018.1447512
#
# It’s time to talk about ditching statistical significance. (2019). *Nature*, 567(7748, 7748), 283–283. https://doi.org/10.1038/d41586-019-00874-8
#
# Jaynes, E. T. (2003). *Probability theory: The logic of science*. Cambridge university press.
#
# Kolmogorov, A. N. (1933). *Foundations of the Theory of Probability*. Berlin: Julius Springer.
#
# Lakens, D., Adolfi, F. G., Albers, C. J., Anvari, F., Apps, M. A. J., Argamon, S. E., … Zwaan, R. A. (2018). Justify your alpha. *Nature Human Behaviour*, 2(3), 168–171. https://doi.org/10.1038/s41562-018-0311-x
#
# Morey, R. D., Hoekstra, R., Rouder, J. N., Lee, M. D., & Wagenmakers, E.-J. (2016). The fallacy of placing confidence in confidence intervals. *Psychonomic Bulletin & Review*, 23(1), 103–123. https://doi.org/10.3758/s13423-015-0947-8
#
# Nau, R. F. (2001). De Finetti was Right: Probability Does Not Exist. *Theory and Decision*, 51(2), 89–124. https://doi.org/10.1023/A:1015525808214
#
# Neyman, J. (1937). Outline of a theory of statistical estimation based on the classical theory of probability. *Philosophical Transactions of the Royal Society of London*. Series A, Mathematical and Physical Sciences, 236(767), 333–380.
#
# Neyman, J., & Pearson, E. S. (1933). On the problem of the most efficient tests of statistical hypotheses. *Philosophical Transactions of the Royal Society of London*. Series A, Containing Papers of a Mathematical or Physical Character, 231(694-706), 289–337.
#
# Pearson, K. (1900). On the criterion that a given system of deviations from the probable in the case of a correlated system of variables is such that it can be reasonably supposed to have arisen from random sampling. *Philosophical Magazine*, Series 5, 50(302), 157–175.
#
# Rosnow, R. L., & Rosenthal, R. (1989). Statistical procedures and the justification of knowledge in psychological science. *American Psychologist*, 44, 1276–1284.
#
# Stigler, S. M. (2007). The epic story of maximum likelihood. *Statistical Science*, 22(4), 598–620.
#
# van de Schoot, R., Depaoli, S., King, R., Kramer, B., Märtens, K., Tadesse, M. G., … Yau, C. (2021). Bayesian statistics and modelling. *Nature Reviews Methods Primers*, 1(1, 1), 1–26. https://doi.org/10.1038/s43586-020-00001-2
#
# Wasserstein, R. L., & Lazar, N. A. (2016). The ASA’s Statement on p-Values: Context, Process, and Purpose. *American Statistician*, 70(2), 129–133. https://doi.org/10.1080/00031305.2016.1154108
#
# Wasserstein, R. L., Schirm, A. L., & Lazar, N. A. (2019). Moving to a World Beyond "p < 0.05." *American Statistician*, 73, 1–19. https://doi.org/10.1080/00031305.2019.1583913
