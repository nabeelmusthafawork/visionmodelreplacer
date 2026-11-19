#!/bin/sh
# Installs the window-control GNOME Shell extension. On Wayland you must log out
# and back in once for GNOME to load a newly installed extension.
set -e
dst="$HOME/.local/share/gnome-shell/extensions"
mkdir -p "$dst"
cp -r "$(dirname "$0")/windowctl@visionmodelreplacer" "$dst/"
gnome-extensions enable windowctl@visionmodelreplacer || true
echo "Installed. Log out and back in, then run: flow --step 'focus:brave'"
