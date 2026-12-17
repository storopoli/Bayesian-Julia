# Prints, as Markdown, the package versions that differ between two manifests.
# Usage: julia manifest_changes.jl old/Manifest.toml new/Manifest.toml Project.toml
using TOML

function versions(path)
    deps = TOML.parsefile(path)["deps"]
    return Dict(name => get(first(entries), "version", "") for (name, entries) in deps)
end

old, new = versions(ARGS[1]), versions(ARGS[2])
direct = keys(TOML.parsefile(ARGS[3])["deps"])

changed = sort!([
    name for name in union(keys(old), keys(new)) if get(old, name, "") != get(new, name, "")
])
label(version) = isempty(version) ? "(none)" : version

function table(names)
    println("| Package | Before | After |")
    println("|---|---|---|")
    for name in names
        println("| $name | $(label(get(old, name, ""))) | $(label(get(new, name, ""))) |")
    end
    return println()
end

println("Monthly update of `Manifest.toml` with `Pkg.update()`.\n")
println("The checks wait for approval because a workflow opened this pull request:")
println("click \"Approve workflows to run\" at the bottom of the page.\n")
println("The numbers that the tutorials print can change with the package versions.")
println("Before merging, read the site preview that the `build` check uploads,")
println("and update the text where a number it quotes has moved.\n")

ours = filter(in(direct), changed)
others = filter(!in(direct), changed)
if !isempty(ours)
    println("## Packages that the tutorials load\n")
    table(ours)
end
if !isempty(others)
    println(
        "<details>\n<summary>Their dependencies ($(length(others)) packages)</summary>\n"
    )
    table(others)
    println("</details>")
end
