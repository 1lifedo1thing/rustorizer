#!/usr/bin/env sh
# Simple, one-step installer for Rustorizer.
# For options and flags, use ./setup.sh instead.
set -eu

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT_DIR"

say() { printf '%s\n' "$*"; }

say ""
say "Rustorizer installer"
say "===================="

# 1. Make sure Rust is available.
if ! command -v cargo >/dev/null 2>&1 && [ -x "$HOME/.cargo/bin/cargo" ]; then
  PATH="$HOME/.cargo/bin:$PATH"
  export PATH
fi

if ! command -v cargo >/dev/null 2>&1; then
  if ! command -v curl >/dev/null 2>&1; then
    say ""
    say "Rust is not installed, and curl is missing."
    say "Install Rust from https://rustup.rs and run this again."
    exit 1
  fi
  say ""
  say "Rust is not installed yet. Installing it now (a few minutes)..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path
  PATH="$HOME/.cargo/bin:$PATH"
  export PATH
fi

if ! command -v cargo >/dev/null 2>&1; then
  say ""
  say "Rust was installed but cargo is still not available."
  say "Open a new terminal and run ./install.sh again."
  exit 1
fi

# 2. Build and install the command.
say ""
say "Installing Rustorizer..."
cargo install --path services/cli --locked

# 3. Put the command on PATH for this and future shells.
CARGO_BIN_DIR="${CARGO_HOME:-$HOME/.cargo}/bin"
case ":$PATH:" in
  *":$CARGO_BIN_DIR:"*) ;;
  *) PATH="$CARGO_BIN_DIR:$PATH"; export PATH ;;
esac

persist_path() {
  rc_file=$1
  if [ -e "$rc_file" ]; then
    :
  else
    : >"$rc_file" 2>/dev/null || return 0
  fi
  if grep -q 'rustorizer >>>' "$rc_file" 2>/dev/null ||
    grep -q '\.cargo/env' "$rc_file" 2>/dev/null; then
    return 0
  fi
  cat >>"$rc_file" <<'EOF'

# >>> rustorizer >>>
if [ -f "$HOME/.cargo/env" ]; then
  . "$HOME/.cargo/env"
else
  case ":$PATH:" in
    *":$HOME/.cargo/bin:"*) ;;
    *) PATH="$HOME/.cargo/bin:$PATH"; export PATH ;;
  esac
fi
# <<< rustorizer >>>
EOF
  PATH_RC_UPDATED="$rc_file"
}

PATH_RC_UPDATED=""
case "$(basename "${SHELL:-sh}")" in
  zsh)
    persist_path "${ZDOTDIR:-$HOME}/.zshrc"
    ;;
  bash)
    persist_path "$HOME/.bashrc"
    if [ -f "$HOME/.bash_profile" ]; then
      persist_path "$HOME/.bash_profile"
    else
      persist_path "$HOME/.profile"
    fi
    ;;
esac

say ""
say "Done. Rustorizer is installed."
say ""

if [ -n "$PATH_RC_UPDATED" ]; then
  say "Open a new terminal (or run: source $PATH_RC_UPDATED) so the"
  say "'rustorizer' command is available everywhere."
  say ""
fi

say "Start the app:"
say ""
say "  rustorizer ui"
say ""
say "Convert an image:"
say ""
say "  rustorizer logo.png"
say ""

# Offer to launch the workbench when run interactively.
if [ -t 0 ] && [ -t 1 ]; then
  printf 'Start the app now? [Y/n] '
  read -r answer || answer=y
  case "$answer" in
    "" | y | Y | yes | YES)
      exec rustorizer ui
      ;;
  esac
fi
