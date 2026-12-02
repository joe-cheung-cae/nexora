#!/bin/sh
set -eu

git -C "$(dirname "$0")/.." config --local core.hooksPath .githooks
echo "Enabled Git hooks from .githooks."
