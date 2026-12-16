<!--
Global page variables. The website_* ones feed the page titles, the descriptions
and the canonical links.
The list of chapters is in `utils.jl`.
-->
@def website_title = "Bayesian Statistics with Julia and Turing"
@def website_descr = "Bayesian Statistics Tutorials for Social Scientists and PhD Candidates"
@def website_url   = "https://storopoli.github.io/Bayesian-Julia/"

@def author = "Jose Storopoli"

<!-- Heading levels in the "On this page" panel. -->
@def mintoclevel = 2
@def maxtoclevel = 3

@def prepath = "Bayesian-Julia"

@def content_tag = "article"
@def generate_tags = false

<!--
Add here files or directories that should be ignored by Franklin, otherwise
these files might be copied and, if markdown, processed by Franklin which
you might not want. Indicate directories by ending the name with a `/`.
-->
@def ignore = ["node_modules/", "franklin", "franklin.pub", "datasets/"]

<!--
Global latex commands to use throughout the pages.

* \note{...} and \warn{...} make a callout.
* \center{*...*} after an image makes its caption.
* \youtube{id}{title} links to a video. With JavaScript a click plays it in the page.
  Nothing is requested from YouTube before that click, unlike with an iframe.
-->
\newcommand{\R}{\mathbb R}
\newcommand{\scal}[1]{\langle #1 \rangle}
\newcommand{\note}[1]{@@note @@title Note@@ @@content #1 @@ @@}
\newcommand{\warn}[1]{@@warning @@title Warning@@ @@content #1 @@ @@}
\newcommand{\center}[1]{@@text-center #1 @@}
\newcommand{\youtube}[2]{~~~
<p class="video"><a href="https://www.youtube.com/watch?v=!#1" data-youtube="!#1"><svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true"><path d="M5 3v14l12-7Z"/></svg> <span>Video: !#2</span></a></p>
~~~}
