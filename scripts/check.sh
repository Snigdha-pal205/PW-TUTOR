#!/bin/sh
set -eu
mkdir -p output
python3 -m unittest discover -q
node test_studio_ui.cjs
npm run test:web
npm run build
node --check dist/connection.js
node --check api/session.js
