Fonts served with the site. Both families are under the SIL Open Font License.

source-serif-4-*.woff2
  Source Serif 4, variable weight, Latin and Latin Extended.
  Copied unchanged from the npm package @fontsource-variable/source-serif-4 5.3.2.

tutorial-mono.woff2
  A subset of JuliaMono 0.63.2 (https://github.com/cormullion/juliamono), from
  1 MB down to about 70 kB. It keeps Latin, Greek, sub/superscripts, arrows,
  mathematical operators and box drawing, which is what the code and the
  DataFrames output use. JuliaMono is a reserved font name, so the modified
  copy has another name, as the licence asks.

  To rebuild it with another character range, use fonttools:

    pyftsubset JuliaMono-Regular.woff2 --layout-features='' --flavor=woff2 \
      --output-file=tutorial-mono.woff2 \
      --unicodes='U+0020-007E,U+00A0-017F,U+02C6,U+02DC,U+0300-0304,U+0307,U+0308,U+0370-03FF,U+1D62-1D6A,U+2010-2027,U+2030-203A,U+202F,U+2070-209C,U+20AC,U+2102,U+2115,U+211D,U+2124,U+2190-2199,U+21A6,U+21D0-21D4,U+2200-222B,U+2234-22FF,U+23AF,U+2500-259F,U+25A0-25CF,U+27E8,U+27E9,U+2713,U+2717,U+2C7C'

  and then change the family name in its name table.
