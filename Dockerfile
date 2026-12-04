# Every input to this image is pinned, so the same commit always builds the
# same image and the same PCRs (measurements.txt, checked in CI): base images
# by digest, Debian packages from a fixed snapshot.debian.org date. A floating
# tag or a live apt mirror would change the measurements with no code change.
# To update one, bump it here and re-record measurements.txt
# (`make measurements`).

# Build nitriding from source (Go 1.24.13)
FROM golang:1.24@sha256:d2d2bc1c84f7e60d7d2438a3836ae7d0c847f4888464e7ec9ba3a1339a1ee804 as builder

WORKDIR /

# Clone the repository and build the stand-alone nitriding executable.
ARG NITRIDING_COMMIT=2b7dfefaee56819681b7f5a4ee8d66a417ad457d
RUN git clone https://github.com/brave/nitriding-daemon.git && \
    cd nitriding-daemon && git checkout ${NITRIDING_COMMIT}
ARG TARGETARCH
RUN ARCH=${TARGETARCH} make -C nitriding-daemon/ nitriding

# Copy startup script into builder for permission setting
COPY scripts/start.sh /bin/
RUN chown root:root /bin/start.sh
RUN chmod 0755 /bin/start.sh

# ---------- Final image ----------
FROM python:3.12.10-slim-bookworm@sha256:fd95fa221297a88e1cf49c55ec1828edd7c5a428187e67b5d1805692d11588db

# API keys are NOT set here — they are injected at runtime via POST /v1/keys
# after the enclave starts, keeping PCR measurements stable across deployments.

# Install necessary tools, from the Debian archive as it was at a fixed moment
# (see the top of this file). Check-Valid-Until is off because a snapshot's
# Release files expire by design.
ARG DEBIAN_SNAPSHOT=20261124T000000Z
RUN printf '%s\n' \
        'Types: deb' \
        "URIs: http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT}" \
        'Suites: bookworm bookworm-updates' \
        'Components: main' \
        'Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg' \
        '' \
        'Types: deb' \
        "URIs: http://snapshot.debian.org/archive/debian-security/${DEBIAN_SNAPSHOT}" \
        'Suites: bookworm-security' \
        'Components: main' \
        'Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg' \
        > /etc/apt/sources.list.d/debian.sources \
    && echo 'Dir::Log "/dev/null";' > /etc/apt/apt.conf.d/00no-log \
    && echo 'Dir::Log::Terminal "";' >> /etc/apt/apt.conf.d/00no-log \
    && echo 'Dir::Log::History "";' >> /etc/apt/apt.conf.d/00no-log \
    && ln -sf /dev/null /var/log/dpkg.log \
    && ln -sf /dev/null /var/log/alternatives.log \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get -o Acquire::Retries=5 -o Acquire::Check-Valid-Until=false update -qq \
    && apt-get install -y --no-install-recommends \
    wget \
    tar \
    build-essential \
    python3-dev \
    git \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && rm -f /var/cache/ldconfig/aux-cache \
    && find /usr/lib/python3* -type f -name "*.pyc" -delete \
    && find /usr/lib/python3* -depth -type d -name "__pycache__" -delete

# Copy nitriding and startup script from builder
COPY --from=builder /nitriding-daemon/nitriding /bin/nitriding
COPY --from=builder /bin/start.sh /bin/start.sh

# Install uv for deterministic dependency installation from lockfile
COPY --from=ghcr.io/astral-sh/uv:0.7.3@sha256:87a04222b228501907f487b338ca6fc1514a93369bfce6930eb06c8d576e58a4 /uv /usr/local/bin/uv

# Install Python dependencies from lockfile (exact versions + hashes)
# --chown=0:0 on every COPY from the build context
COPY --chown=0:0 pyproject.toml uv.lock /app/
ENV PYTHONDONTWRITEBYTECODE=1
RUN cd /app && uv sync --frozen --no-dev --no-install-project && uv cache clean
 
# Prepend the venv bin directory so python3/pip resolve to the venv
ENV PATH="/app/.venv/bin:$PATH"

# Copy the tee_gateway package (root-owned whoever builds; see above)
COPY --chown=0:0 tee_gateway /app/tee_gateway

# Set working directory to /app so `python -m tee_gateway` resolves correctly
WORKDIR /app

# Expose ports:
#   443  - nitriding (external TLS, proxied from EC2 host)
#   8080 - nitriding internal API (/enclave/ready, /enclave/hash)
#   8000 - Flask/connexion app (internal, proxied by nitriding to 443)
EXPOSE 443
EXPOSE 8080
EXPOSE 8000

CMD ["/bin/start.sh"]
