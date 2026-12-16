// Extras on top of pages that already work without JavaScript: the theme button, the copy
// buttons, the current section in "On this page", and scrolling with the keyboard.
(function () {
  "use strict";
  const root = document.documentElement;

  // Theme. The stored choice is applied by a short script in head.html.
  const themeButton = document.querySelector(".theme-button");
  const systemDark = matchMedia("(prefers-color-scheme: dark)");
  const isDark = () => (root.dataset.theme ? root.dataset.theme === "dark" : systemDark.matches);
  const showTheme = () => themeButton.setAttribute("aria-pressed", String(isDark()));
  themeButton.addEventListener("click", () => {
    root.dataset.theme = isDark() ? "light" : "dark";
    try {
      localStorage.setItem("theme", root.dataset.theme);
    } catch (e) {
      // Storage can be blocked. The choice then lasts until the page is left.
    }
    showTheme();
  });
  systemDark.addEventListener("change", showTheme);
  showTheme();

  // Copy buttons on inputs, and on the citations, which are plain text.
  const languages = {
    bash: "Shell", c: "C", cpp: "C++", julia: "Julia", python: "Python",
    r: "R", shell: "Shell", stan: "Stan", toml: "TOML",
  };
  const status = document.createElement("div");
  status.className = "visually-hidden";
  status.setAttribute("role", "status");
  document.body.append(status);

  for (const code of document.querySelectorAll("pre > code")) {
    if (code.classList.contains("plaintext") && !code.closest(".citation")) continue;
    const tools = document.createElement("div");
    tools.className = "code-tools";
    const language = Object.keys(languages).find(
      (name) => code.classList.contains(name) || code.classList.contains("language-" + name)
    );
    // Nearly every block is Julia, so only the others say what they are.
    if (language && language !== "julia") tools.append(languages[language]);
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Copy";
    button.addEventListener("click", async () => {
      let message = "Copied";
      try {
        await navigator.clipboard.writeText(code.textContent.trimEnd());
      } catch (e) {
        getSelection().selectAllChildren(code);
        message = "Press Ctrl+C";
      }
      button.textContent = status.textContent = message;
      setTimeout(() => {
        button.textContent = "Copy";
        status.textContent = "";
      }, 2000);
    });
    tools.append(button);
    code.parentElement.append(tools);
  }

  // Videos made with \youtube play in the page, on request.
  for (const link of document.querySelectorAll("a[data-youtube]")) {
    link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      const player = document.createElement("iframe");
      player.src = "https://www.youtube-nocookie.com/embed/" + link.dataset.youtube + "?autoplay=1";
      player.title = link.textContent.trim();
      player.allow = "autoplay; fullscreen; picture-in-picture";
      link.replaceWith(player);
      player.focus();
    });
  }

  // Wide content scrolls inside its own box. Make those boxes reachable with the keyboard.
  const scrollers = document.querySelectorAll(
    "pre > code, .katex-display > .katex, .franklin-content table:not(.fndef)"
  );
  const inlineMaths = document.querySelectorAll(".franklin-content .katex");
  const checkWidths = () => {
    for (const maths of inlineMaths) {
      if (maths.parentElement.classList.contains("katex-display")) continue;
      maths.classList.remove("is-wide");
      const column = maths.closest("p, li, td, div, h1, h2, h3, h4, h5");
      const wide = maths.getBoundingClientRect().right > column.getBoundingClientRect().right + 1;
      maths.classList.toggle("is-wide", wide);
    }
    for (const box of scrollers) {
      const scrolls = box.scrollWidth > box.clientWidth + 1;
      box.classList.toggle("scrolls", scrolls);
      if (scrolls) box.tabIndex = 0;
      else box.removeAttribute("tabindex");
    }
  };
  let pending;
  addEventListener("resize", () => {
    clearTimeout(pending);
    pending = setTimeout(checkWidths, 150);
  });
  document.fonts.ready.then(checkWidths);

  // A link in an open panel leads to this same page or to another one: close the panel.
  for (const panel of document.querySelectorAll("[popover]")) {
    panel.addEventListener("click", (event) => {
      if (event.target.closest("a") && panel.matches(":popover-open")) panel.hidePopover();
    });
  }
  // Panels that turn into columns when the window grows must not stay open as popovers.
  for (const [query, id] of [["(min-width: 62rem)", "chapter-nav"], ["(min-width: 80rem)", "page-toc"]]) {
    matchMedia(query).addEventListener("change", (event) => {
      const panel = document.getElementById(id);
      if (event.matches && panel && panel.matches(":popover-open")) panel.hidePopover();
    });
  }

  // Keep the current chapter in view in the sidebar.
  const nav = document.getElementById("chapter-nav");
  const currentChapter = nav && nav.querySelector("li [aria-current]");
  const reveal = (box, item) => {
    const outer = box.getBoundingClientRect();
    const inner = item.getBoundingClientRect();
    if (inner.top < outer.top || inner.bottom > outer.bottom) {
      box.scrollTop += inner.top - outer.top - outer.height / 2;
    }
  };
  if (currentChapter) {
    reveal(nav, currentChapter);
    nav.addEventListener("toggle", () => reveal(nav, currentChapter));
  }

  // Mark the section being read: the last heading above the top third of the window.
  const toc = document.getElementById("page-toc");
  if (toc) {
    const links = new Map();
    for (const link of toc.querySelectorAll('a[href^="#"]')) {
      const heading = document.getElementById(decodeURIComponent(link.hash.slice(1)));
      if (heading) links.set(heading, link);
    }
    let marked;
    let queued = false;
    const markSection = () => {
      queued = false;
      let current;
      const atEnd = innerHeight + scrollY >= root.scrollHeight - 2;
      for (const heading of links.keys()) {
        if (atEnd || heading.getBoundingClientRect().top < innerHeight / 3) current = links.get(heading);
      }
      if (current === marked) return;
      if (marked) marked.removeAttribute("aria-current");
      marked = current;
      if (!marked) return;
      marked.setAttribute("aria-current", "true");
      reveal(toc, marked);
    };
    addEventListener("scroll", () => {
      if (!queued) requestAnimationFrame(markSection);
      queued = true;
    }, { passive: true });
    markSection();
  }
})();
