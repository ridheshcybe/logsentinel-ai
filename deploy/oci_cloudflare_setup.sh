#!/usr/bin/env bash
# Turnkey Oracle Cloud (OCI) Always-Free Ubuntu + Cloudflare R2 + Cloudflare Tunnel setup
set -euo pipefail

echo "=== SentinelFusion 24/7 OCI + Cloudflare Bootstrap ==="

# 1. Add 2 GB swap safety net on small free-tier VMs
if ! swapon --show | grep -q "/swapfile"; then
  echo "[1/4] Creating 2 GB swapfile..."
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
else
  echo "[1/4] Swap already enabled."
fi

# 2. Install Docker + Compose plugin if missing
if ! command -v docker >/dev/null 2>&1; then
  echo "[2/4] Installing Docker..."
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER" || true
else
  echo "[2/4] Docker already installed."
fi

# 3. Ensure .env exists
if [ ! -f .env ]; then
  cp .env.example .env
  echo "[3/4] Created .env from .env.example — fill in SF_S3_* and CLOUDFLARE_TUNNEL_TOKEN for R2 + HTTPS."
else
  echo "[3/4] Using existing .env."
fi

# 4. Launch stack (with Cloudflare Tunnel HTTPS if token is set)
set -a
# shellcheck disable=SC1091
source .env
set +a

if [ -n "${CLOUDFLARE_TUNNEL_TOKEN:-}" ]; then
  echo "[4/4] Starting SentinelFusion + Cloudflare Tunnel HTTPS (24/7)..."
  docker compose --profile tunnel up -d --build
else
  echo "[4/4] Starting SentinelFusion on port 8000 (add CLOUDFLARE_TUNNEL_TOKEN in .env for free HTTPS)..."
  docker compose up -d --build
fi

sleep 5
curl -fsS http://127.0.0.1:8000/api/health && echo ""
echo "=== Deployment complete ==="
