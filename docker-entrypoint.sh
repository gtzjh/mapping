#!/bin/bash
set -euo pipefail

mkdir -p /var/run/sshd
ssh-keygen -A

/usr/sbin/sshd

if [ "$#" -eq 0 ]; then
  set -- sleep infinity
elif [[ "$1" == -* ]]; then
  set -- /bin/bash "$@"
fi

exec "$@"
