#!/bin/sh
# qix container health check: GET /health on the address the entrypoint wrote. 200 means the server takes
# requests; 503 means it is still loading the model or is draining (docs/user/operations.md).
set -eu
host=127.0.0.1
port="${QIX_PORT:-8000}"
listen="${QIX_RUN_DIR:-/tmp}/qix-listen"
if [ -r "$listen" ]; then
    read -r host port < "$listen"
fi
case "$host" in
    *:*) host="[$host]" ;;
esac
exec curl -fsS --max-time 4 -o /dev/null "http://$host:$port/health"
