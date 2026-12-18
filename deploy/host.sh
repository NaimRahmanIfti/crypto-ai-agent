#!/bin/bash
# Run as root on the private pilot instance after cloud-init completes.
set -euo pipefail
image=$(cat /etc/quant-image)
[[ $image =~ @sha256:[a-f0-9]{64}$ ]] || exit 2
base=(--pull never --init --read-only --user 10001:10001 --cap-drop ALL
      --security-opt no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,size=128m
      --pids-limit 160 --log-driver local --log-opt max-size=10m --log-opt max-file=3)
state=(-v quant-state:/data -v quant-cache:/cache -v quant-trial:/forward)
case "${1:-}" in
  admin) docker run --rm -it --network none "${base[@]}" "${state[@]}" "$image" python scripts/admin.py create ;;
  web) docker run -d --restart unless-stopped --name quant-web "${base[@]}" "${state[@]}" \
        -p 127.0.0.1:8000:8000 -e QUANT_STREAMS=0 -e QUANT_PAPER_AUTOSTART=0 "$image" ;;
  collector)
    docker run --rm --network none "${base[@]}" -v quant-trial:/forward "$image" python scripts/collect_forward.py --check
    docker run -d --restart unless-stopped --name quant-forward "${base[@]}" -v quant-trial:/forward \
        --health-cmd 'python scripts/collect_forward.py --health' --health-timeout 10s \
        "$image" python scripts/collect_forward.py --watch
    touch /etc/quant-forward-enabled ;;
  *) echo "Usage: $0 admin|web|collector" >&2; exit 2 ;;
esac
