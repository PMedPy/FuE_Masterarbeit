#!/bin/zsh
set -e
cd -- "$(dirname -- "$0")"
export PATH="/Library/TeX/texbin:/usr/bin:/bin:/usr/sbin:/sbin"
mkdir -p .build-cache/texmf-var .build-cache/biber
export TEXMFVAR="$PWD/.build-cache/texmf-var"
export TEXMFCACHE="$TEXMFVAR"
export PAR_GLOBAL_TEMP="$PWD/.build-cache/biber"
lualatex -interaction=nonstopmode -halt-on-error main.tex
# Use the installed command-line lipo to prepare a native copy of MacTeX's
# universal Biber. This avoids the system Xcode wrapper; no global settings change.
biber_command="$(command -v biber)"
if [[ -x /Library/Developer/CommandLineTools/usr/bin/lipo ]]; then
  native_biber=".build-cache/biber-native"
  if /Library/Developer/CommandLineTools/usr/bin/lipo -thin "$(uname -m)" "$biber_command" -output "$native_biber" 2>/dev/null; then
    chmod u+x "$native_biber"
    biber_command="$native_biber"
  fi
fi
"$biber_command" main
lualatex -interaction=nonstopmode -halt-on-error main.tex
lualatex -interaction=nonstopmode -halt-on-error main.tex
printf '\nFinished: main.pdf\nWord-count estimate: log_lua.txt\n'
