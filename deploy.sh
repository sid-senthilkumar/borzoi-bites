#!/usr/bin/env bash
# deploy.sh — Push this repo to the DGX Spark and run setup.
# Run from this machine once SSH access is restored.
#
# Usage:
#   SSH_USER=ubuntu SSH_HOST=spark.danger.tech bash deploy.sh
#
set -euo pipefail

SSH_USER="${SSH_USER:-ubuntu}"
SSH_HOST="${SSH_HOST:-spark.danger.tech}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/dgx_spark}"
REMOTE_DIR="${REMOTE_DIR:-/home/$SSH_USER/reward-hacking-transfer}"
SSH_OPTS="-i $SSH_KEY -o StrictHostKeyChecking=no -o ConnectTimeout=30"

echo "Deploying to $SSH_USER@$SSH_HOST:$REMOTE_DIR ..."

# Copy public key for passwordless access going forward
# (run once manually first with: ssh-copy-id -i $SSH_KEY.pub $SSH_USER@$SSH_HOST)

# Sync repo
rsync -avz --exclude='.git' --exclude='data/borzoi_corpus' \
    --exclude='checkpoints' --exclude='logs' \
    -e "ssh $SSH_OPTS" \
    ./ "$SSH_USER@$SSH_HOST:$REMOTE_DIR/"

# Run setup
ssh $SSH_OPTS "$SSH_USER@$SSH_HOST" \
    "cd $REMOTE_DIR && bash setup.sh"

echo "Deploy complete. To start Phase 1:"
echo "  ssh $SSH_OPTS $SSH_USER@$SSH_HOST 'cd $REMOTE_DIR && nohup bash run.sh --phase 1 > logs/run.log 2>&1 &'"
