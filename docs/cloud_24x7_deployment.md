# SentinelFusion — Free 24/7 Cloud Hosting & 3-Month `.ZIP` Archive Guide

## Why Not Ephemeral Free PaaS Hosts?
Platforms like free-tier Render/Railway/Fly sleep after idle timeouts and **wipe local disk on restart**, which destroys `.zip` archives. To run **24/7 at $0/month** and reliably retain threat `.zip` bundles for **at least 3 months (95 days)**, pair an always-free persistent VM with an always-free S3-compatible bucket.

---

## Recommended $0/Month Stack

| Role | Provider (Free Tier) | What You Get |
|---|---|---|
| **24/7 Compute** | **Oracle Cloud (OCI) Always Free** | Always-on Ubuntu VM (up to 4 ARM OCPUs / 24 GB RAM or 2 AMD Micro VMs) + **200 GB** persistent block volume — never sleeps. |
| **Alt. Compute** | **Google Cloud Always Free (`e2-micro`)** | 1 `e2-micro` VM (us-west1/central1/east1) + **30 GB** persistent disk (add 2 GB swap for PyTorch). |
| **3+ Month `.ZIP` Storage** | **Cloudflare R2 Free Tier** | **10 GB/month** free S3-compatible storage, **zero egress fees**. Set a Lifecycle Rule to delete after **95 days**. |
| **Free HTTPS Domain** | **Cloudflare Tunnel (`cloudflared`)** | Exposes `http://127.0.0.1:8000` over HTTPS with no open inbound firewall ports. |

---

## Quick Start on Any Always-Free Ubuntu VM

### 1. Run with Docker Compose (24/7 + Auto-Restart)
```bash
git clone <your-repo-url> sentinelFusion
cd sentinelFusion
docker compose up -d --build
```
The container automatically enables:
- `SF_BACKGROUND_SCAN=1` — polls free APIs every 35s with per-source rate limits & HTTP 429 backoff.
- `SF_RETENTION_DAYS=95` — keeps every threat `.zip` bundle (`incident_report.json`, `news_articles.json`, `what_happened.md`) for **95 days (3+ months)**, auto-pruning only expired files.
- Persistent volume `./ai/base/results:/app/ai/base/results`.

### 2. Enable Durable 95-Day Off-Host Storage (Cloudflare R2 Free Tier)
1. Create a free Cloudflare R2 bucket named `sentinelfusion-archives`.
2. Add an **Object Lifecycle Rule** on prefix `threat_archives/` to expire objects after **95 days**.
3. Create an R2 API token and export the env vars before `docker compose up -d`:
```bash
export SF_S3_ENDPOINT="https://<account_id>.r2.cloudflarestorage.com"
export SF_S3_BUCKET="sentinelfusion-archives"
export SF_S3_ACCESS_KEY="<access_key>"
export SF_S3_SECRET_KEY="<secret_key>"
export SF_S3_REGION="auto"
docker compose up -d
```
`ai/base/news_archiver.py` automatically uploads every newly generated `threat_*.zip` to R2 using stdlib AWS SigV4 (no extra SDK required).

### 3. Bare-Metal `systemd` Alternative (No Docker)
```bash
sudo cp deploy/systemd/sentinelfusion.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now sentinelfusion
```
