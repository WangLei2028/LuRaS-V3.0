#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cc="${CC:-cc}"
flags=(-lfftw3)
if [[ -n "${FFTW_PREFIX:-}" ]]; then
    flags=("-I$FFTW_PREFIX/include" "-L$FFTW_PREFIX/lib" "-Wl,-rpath,$FFTW_PREFIX/lib" -lfftw3)
elif command -v pkg-config >/dev/null && pkg-config --exists fftw3; then
    read -r -a flags <<< "$(pkg-config --cflags --libs fftw3)"
fi
"$cc" -O3 -std=c99 -fPIC -shared -o overlap.so overlap.c -lm
"$cc" -O3 -std=c99 -fPIC -shared -o updc_kernel.so updc_kernel.c "${flags[@]}" -lm

"$cc" -O3 -std=c99 -fPIC -shared -o areas.so areas.c -lm
