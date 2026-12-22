#!/bin/sh
# Double-click in Finder to start Studio or return to the running session.
cd "$(dirname "$0")/.." || exit 1
exec ./notebook orla
