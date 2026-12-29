#!/bin/sh
# Builds the pinned waldo revision into ./bin and installs MLX into ./.venv.
set -eu
cd "$(dirname "$0")/.."
REV=c07ed8a41c144474a67f252952fe3dd32c672f89
[ -d vendor/waldo ] || git clone -q https://github.com/openwaldo/waldo.git vendor/waldo
git -C vendor/waldo fetch -q origin
git -C vendor/waldo checkout -q --detach "$REV"
mkdir -p bin
(cd vendor/waldo && go build -o ../../bin/waldo ./cmd/waldo)
python -m pip install -q -r requirements.txt
