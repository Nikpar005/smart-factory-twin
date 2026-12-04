#!/bin/sh
# Ξεκινά το Smart Factory Twin χωρίς internet. Χρειάζεται μόνο Python.
cd "$(dirname "$0")/docs" && (sleep 1; (xdg-open http://localhost:8611 || open http://localhost:8611) >/dev/null 2>&1 &) ; python3 -m http.server 8611
