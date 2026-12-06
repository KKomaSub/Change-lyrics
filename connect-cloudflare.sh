#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

if ! curl -fsS --max-time 5 -o /dev/null http://127.0.0.1:8765/healthz; then
    echo '먼저 다른 Ubuntu 창에서 bash start-cpu.sh를 실행하세요.' >&2
    exit 1
fi

if ! connector="$(command -v cloudflared)"; then
    case "$(uname -m)" in
        x86_64) arch=amd64 ;;
        aarch64) arch=arm64 ;;
        *) echo '이 CPU용 cloudflared를 설치한 후 다시 실행하세요.' >&2; exit 1 ;;
    esac
    mkdir -p .runtime
    connector="$PWD/.runtime/cloudflared"
    if [[ ! -x "$connector" ]]; then
        curl -fL --retry 2 \
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$arch" \
            -o "$connector.part"
        chmod 700 "$connector.part"
        mv -- "$connector.part" "$connector"
    fi
fi

read -r -s -p 'Cloudflare 터널 토큰(eyJ...)을 붙여넣고 Enter를 누르세요. ' token
printf '\n'
if [[ ! "$token" =~ ^eyJ[A-Za-z0-9_+/=-]+$ ]]; then
    echo 'Cloudflare의 Tunnel token 카드에서 eyJ로 시작하는 토큰을 복사하세요.' >&2
    exit 1
fi
export TUNNEL_TOKEN="$token"
unset token
exec "$connector" tunnel --protocol quic run
