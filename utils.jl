using Dates: Dates

# The one list of chapters. The sidebar, the previous/next links, the cards on the
# landing page, the page titles and the page descriptions are all made from it.
#
# To add a chapter:
#   1. create `_literate/NN_name.jl` with the text and code,
#   2. create `pages/NN_name.md` (copy another chapter's and change the file name),
#   3. add an entry here, where it should appear in the reading order.
#
# `slug` is the file name without its extension. The number before the first
# underscore is the chapter number that readers see.
const SECTIONS = [
    (
        title="Foundations",
        chapters=[
            (
                slug="01_why_Julia",
                title="Why Julia?",
                summary="Speed, ease of use and multiple dispatch, compared with Python, R, C++ and Stan.",
            ),
            (
                slug="02_bayes_stats",
                title="What is Bayesian Statistics?",
                summary="Probability, Bayes' theorem, and how Bayesian and frequentist inference differ.",
            ),
            (
                slug="03_prob_dist",
                title="Common Probability Distributions",
                summary="The discrete and continuous distributions that Bayesian models are built from.",
            ),
            (
                slug="04_Turing",
                title="How to use Turing",
                summary="Write, sample and check a first probabilistic model: a six-sided die.",
            ),
            (
                slug="05_MCMC",
                title="Markov Chain Monte Carlo (MCMC)",
                summary="Metropolis, Gibbs and Hamiltonian Monte Carlo, and how to tell whether chains converged.",
            ),
        ],
    ),
    (
        title="Regression models",
        chapters=[
            (
                slug="06_linear_reg",
                title="Bayesian Linear Regression",
                summary="Continuous outcomes. Example: children's IQ scores.",
            ),
            (
                slug="07_logistic_reg",
                title="Bayesian Logistic Regression",
                summary="Binary outcomes. Example: contaminated water wells in Bangladesh.",
            ),
            (
                slug="08_ordinal_reg",
                title="Bayesian Ordinal Regression",
                summary="Outcomes with ordered categories. Example: esophageal cancer in France.",
            ),
            (
                slug="09_count_reg",
                title="Bayesian Regression with Count Data",
                summary="Poisson and negative binomial likelihoods. Example: roach extermination.",
            ),
            (
                slug="10_robust_reg",
                title="Robust Bayesian Regression",
                summary="Outliers and the Student-t likelihood. Example: occupational prestige.",
            ),
            (
                slug="11_model_comparison",
                title="Model Comparison",
                summary="Predictive accuracy, cross-validation and PSIS-LOO. Example: four models for the roaches.",
            ),
        ],
    ),
    (
        title="Advanced topics",
        chapters=[
            (
                slug="12_multilevel_models",
                title="Multilevel Models",
                summary="Hierarchical models with group-level intercepts and slopes. Example: cheese ratings.",
            ),
            (
                slug="13_Turing_tricks",
                title="Computational Tricks with Turing",
                summary="QR decomposition and non-centered parametrization.",
            ),
            (
                slug="14_sparse_regression",
                title="Sparse Regression",
                summary="Many predictors, few that matter: the horseshoe family and the R2-D2 prior. Example: simulated data.",
            ),
            (
                slug="15_latent_variables",
                title="Latent Variables and Marginalization",
                summary="Discrete variables that nobody observed, summed out of the model. Examples: Old Faithful, missing data and coal-mining disasters.",
            ),
            (
                slug="16_epi_models",
                title="Bayesian Epidemiological Models",
                summary="Ordinary differential equations inside a Turing model. Example: COVID-19 in Brazil.",
            ),
        ],
    ),
]

const CHAPTERS = [chapter for section in SECTIONS for chapter in section.chapters]
const REPOSITORY = "https://github.com/storopoli/Bayesian-Julia"

chapter_number(chapter) = parse(Int, first(split(chapter.slug, '_')))
chapter_url(chapter) = "/pages/$(chapter.slug)/"

function escape_html(s)
    return replace(s, '&' => "&amp;", '<' => "&lt;", '>' => "&gt;", '"' => "&quot;")
end

"Position in `CHAPTERS` of the page being built, or `nothing` if it is not a chapter."
function current_index()
    path = replace(locvar(:fd_rpath), '\\' => '/')
    return findfirst(c -> path == "pages/$(c.slug).md", CHAPTERS)
end

is_home() = locvar(:fd_rpath) == "index.md"

# Navigation ----------------------------------------------------------------------------

function hfun_chapter_nav()
    current = current_index()
    io = IOBuffer()
    home = is_home() ? " aria-current=\"page\"" : ""
    print(io, "<a class=\"nav-home\" href=\"/\"$home>Home</a>")
    for section in SECTIONS
        title = escape_html(section.title)
        print(io, "<p class=\"nav-title\">$title</p><ul aria-label=\"$title\">")
        for chapter in section.chapters
            here = current !== nothing && CHAPTERS[current].slug == chapter.slug
            print(
                io,
                "<li><a href=\"$(chapter_url(chapter))\"",
                here ? " aria-current=\"page\"" : "",
                "><span class=\"number\">$(chapter_number(chapter))</span> ",
                "<span>$(escape_html(chapter.title))</span></a></li>",
            )
        end
        print(io, "</ul>")
    end
    return String(take!(io))
end

"Section and number shown above a chapter's title."
function hfun_chapter_kicker()
    i = current_index()
    i === nothing && return ""
    chapter = CHAPTERS[i]
    section = only(s for s in SECTIONS if chapter in s.chapters)
    return "<p class=\"kicker\">$(escape_html(section.title)), chapter $(chapter_number(chapter))</p>"
end

"Links to the previous and the next chapter, at the end of a chapter."
function hfun_chapter_pager()
    i = current_index()
    i === nothing && return ""
    link(chapter, rel, label) = string(
        "<a rel=\"$rel\" class=\"$rel\" href=\"$(chapter_url(chapter))\">",
        "<span class=\"label\">$label</span> ",
        "<span class=\"title\">$(chapter_number(chapter)). $(escape_html(chapter.title))</span></a>",
    )
    io = IOBuffer()
    print(io, "<nav class=\"pager\" aria-label=\"Previous and next chapter\">")
    i > firstindex(CHAPTERS) && print(io, link(CHAPTERS[i - 1], "prev", "Previous"))
    i < lastindex(CHAPTERS) && print(io, link(CHAPTERS[i + 1], "next", "Next"))
    print(io, "</nav>")
    return String(take!(io))
end

"The list of chapters on the landing page."
function hfun_chapter_cards()
    io = IOBuffer()
    print(io, "<div class=\"chapters\">")
    for section in SECTIONS
        print(io, "<section><h3>$(escape_html(section.title))</h3><ul>")
        for chapter in section.chapters
            print(
                io,
                "<li><a href=\"$(chapter_url(chapter))\">",
                "<span class=\"number\">$(chapter_number(chapter))</span> ",
                "<span class=\"title\">$(escape_html(chapter.title))</span> ",
                "<span class=\"summary\">$(escape_html(chapter.summary))</span></a></li>",
            )
        end
        print(io, "</ul></section>")
    end
    print(io, "</div>")
    return String(take!(io))
end

"The \"On this page\" panel. Pages without headings do not get one."
function hfun_page_toc()
    levels = string.([locvar(:mintoclevel), locvar(:maxtoclevel)])
    toc = Franklin.hfun_toc(levels)
    isempty(toc) && return ""
    return """
        <nav id="page-toc" class="page-toc" aria-label="On this page" popover>
          <p class="nav-title">On this page</p>
          $toc
        </nav>"""
end

"Button that opens the \"On this page\" panel where there is no room for it."
function hfun_page_toc_button()
    isempty(hfun_page_toc()) && return ""
    return "<button type=\"button\" class=\"button toc-button\" popovertarget=\"page-toc\">On this page</button>"
end

# Head and footer -----------------------------------------------------------------------

function page_heading()
    i = current_index()
    i === nothing || return CHAPTERS[i].title
    title = locvar(:title)
    return title === nothing ? globvar(:website_title) : title
end

hfun_page_heading() = escape_html(page_heading())

function hfun_page_title()
    is_home() && return escape_html(globvar(:website_title))
    return escape_html("$(page_heading()) | $(globvar(:website_title))")
end

function hfun_page_description()
    i = current_index()
    return escape_html(i === nothing ? globvar(:website_description) : CHAPTERS[i].summary)
end

hfun_canonical_url() = replace(locvar(:fd_full_url), r"index\.html$" => "")

"Files in the repository that the page is written in, the main one first."
function page_sources()
    path = replace(locvar(:fd_rpath), '\\' => '/')
    i = current_index()
    return i === nothing ? [path] : ["_literate/$(CHAPTERS[i].slug).jl", path]
end

hfun_source_url() = "$REPOSITORY/blob/master/$(first(page_sources()))"

"""
Date of the last commit that changed the page. The modification time that Franklin
offers is the one of the file on disk, which in CI is the time of the checkout.
"""
function hfun_last_modified()
    command = `git -C $(Franklin.path(:folder)) log -1 --format=%cs -- $(page_sources())`
    date = try
        Dates.Date(readchomp(pipeline(command; stderr=devnull)))
    catch
        locvar(:fd_mtime_raw)
    end
    return "<time datetime=\"$date\">$(Dates.format(date, "U d, yyyy"))</time>"
end
