# Stable DevContainer for LLM Research (PyTorch + Joern)
# Prioritizes stability; no GPU/Java yet — add after base container works.

# Use versioned tag for reproducible builds (avoids BUILDKIT_INLINE_CACHE conflicts)
FROM mcr.microsoft.com/devcontainers/python:1-3.10-bookworm

# System deps: Joern requires Java 17; graphviz for viz; curl/unzip for tooling.
ENV DEBIAN_FRONTEND=noninteractive

# Fix yarn repository GPG key issue by removing the problematic yarn source
RUN rm -f /etc/apt/sources.list.d/yarn.list || true

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    unzip \
    graphviz \
    openjdk-17-jdk \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Python deps are installed via devcontainer.json postCreateCommand or requirements.txt
# Keep Dockerfile lean to reduce build failures and "spawn EINVAL" risk.
