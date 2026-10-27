FROM node:22-bookworm-slim

RUN apt-get update \
    && apt-get install --yes --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN npm install --global @anthropic-ai/claude-code@2.1.332 @openai/codex@0.169.0 \
    && npm cache clean --force

USER node
WORKDIR /home/node
