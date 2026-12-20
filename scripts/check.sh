#!/usr/bin/env bash
# Verification gate of jouleon-fem2d. Mirrors .github/workflows/ci.yml.
#
#   scripts/check.sh           fmt, clippy -D warnings, tests, build check for
#                              aarch64-linux-android and wasm32-unknown-unknown (skipped with a
#                              note when the target is not installed: rustup target add ...)
#   scripts/check.sh --deny    also cargo deny check (cargo install cargo-deny --locked)
#
# Checks across several Jouleon repos: scripts/check-all.sh in the umbrella repo jouleon/jouleon.
set -euo pipefail
cd "$(dirname "$0")/.."
step() { printf '\n==> %s\n' "$*"; }

step "cargo fmt --check"
cargo fmt --all --check
step "cargo clippy --all-targets -D warnings"
cargo clippy --all-targets -- -D warnings
step "cargo test"
cargo test
for t in aarch64-linux-android wasm32-unknown-unknown; do
  if rustup target list --installed 2>/dev/null | grep -qx "$t"; then
    step "cargo check --target $t "
    cargo check --target "$t" 
  else
    echo "skipped: target $t not installed"
  fi
done
if [[ "${1:-}" == "--deny" ]]; then
  step "cargo deny check"
  cargo deny check
fi
echo; echo "check passed"
