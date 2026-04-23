FROM autogluon/autogluon:1.3.1-cpu-framework-ubuntu22.04-py3.11

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    R_INSTALL_STAGED=false \
    NOT_CRAN=true \
    LIBARROW_BINARY=true \
    ARROW_USE_PKG_CONFIG=false

SHELL ["/bin/bash", "-lc"]
WORKDIR /app

COPY env.yml /app/env.yml
COPY test/test_container_python_env.py /app/test/test_container_python_env.py
COPY test/test_container_r_env.R /app/test/test_container_r_env.R
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN set -euxo pipefail && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      curl \
      dirmngr \
      gfortran \
      gnupg \
      cmake \
      openssh-server \
      pkg-config \
      software-properties-common \
      sudo \
      wget \
      lsb-release \
      libbz2-dev \
      libcairo2-dev \
      libcurl4-openssl-dev \
      libfontconfig1-dev \
      libfreetype6-dev \
      libfribidi-dev \
      libgdal-dev \
      libgeos-dev \
      libharfbuzz-dev \
      libicu-dev \
      libjpeg-dev \
      liblapack-dev \
      libpango1.0-dev \
      libpcre2-dev \
      libpng-dev \
      libproj-dev \
      libreadline-dev \
      libsqlite3-dev \
      libssl-dev \
      libtiff5-dev \
      libudunits2-dev \
      libxml2-dev \
      liblzma-dev \
      zlib1g-dev && \
    mkdir -p /var/run/sshd && \
    chmod 0755 /var/run/sshd && \
    useradd --create-home --shell /bin/bash --user-group mapping && \
    echo 'mapping:mapping' | chpasswd && \
    usermod -aG sudo mapping && \
    printf '%%sudo ALL=(ALL) NOPASSWD:ALL\n' > /etc/sudoers.d/90-sudo-nopasswd && \
    chmod 0440 /etc/sudoers.d/90-sudo-nopasswd && \
    sed -i 's/^#\\?PermitRootLogin.*/PermitRootLogin no/' /etc/ssh/sshd_config && \
    sed -i 's/^#\\?PasswordAuthentication.*/PasswordAuthentication yes/' /etc/ssh/sshd_config && \
    sed -i 's/^#\\?PubkeyAuthentication.*/PubkeyAuthentication no/' /etc/ssh/sshd_config && \
    grep -q '^UsePAM ' /etc/ssh/sshd_config || printf 'UsePAM yes\n' >> /etc/ssh/sshd_config && \
    chmod +x /usr/local/bin/docker-entrypoint.sh && \
    rm -rf /var/lib/apt/lists/*

RUN set -euxo pipefail && \
    wget -O /etc/apt/trusted.gpg.d/cran_ubuntu_key.asc \
      https://cloud.r-project.org/bin/linux/ubuntu/marutter_pubkey.asc && \
    test -s /etc/apt/trusted.gpg.d/cran_ubuntu_key.asc

RUN set -euxo pipefail && \
    add-apt-repository "deb https://cloud.r-project.org/bin/linux/ubuntu $(lsb_release -cs)-cran40/" && \
    grep -R "cloud.r-project.org" /etc/apt/sources.list /etc/apt/sources.list.d

RUN set -euxo pipefail && \
    pick_latest_version() { \
      local pkg="$1"; \
      local latest=""; \
      while read -r version; do \
        if [[ -z "$version" ]]; then \
          continue; \
        fi; \
        if [[ -z "$latest" ]] || dpkg --compare-versions "$version" gt "$latest"; then \
          latest="$version"; \
        fi; \
      done < <(apt-cache madison "$pkg" | awk '{print $3}'); \
      test -n "$latest"; \
      printf '%s' "$latest"; \
    }; \
    apt-get update && \
    apt-cache madison r-base && \
    apt-cache madison r-base-dev && \
    R_BASE_VERSION="$(pick_latest_version r-base)" && \
    R_BASE_DEV_VERSION="$(pick_latest_version r-base-dev)" && \
    R_VERSION_PLAIN="${R_BASE_VERSION%%-*}" && \
    printf 'R_BASE_VERSION=%s\nR_BASE_DEV_VERSION=%s\nR_VERSION_PLAIN=%s\n' \
      "$R_BASE_VERSION" "$R_BASE_DEV_VERSION" "$R_VERSION_PLAIN" > /tmp/r-versions.env && \
    cat /tmp/r-versions.env

RUN set -euxo pipefail && \
    source /tmp/r-versions.env && \
    echo "Installing r-base ${R_BASE_VERSION} and r-base-dev ${R_BASE_DEV_VERSION}" && \
    apt-get install -y --no-install-recommends \
      "r-base=${R_BASE_VERSION}" \
      "r-base-dev=${R_BASE_DEV_VERSION}" && \
    printf '%s\n' "$R_VERSION_PLAIN" > /app/test/expected_r_version.txt && \
    R --version | head -n 1 && \
    rm -rf /var/lib/apt/lists/*

RUN python - <<'PY'
from pathlib import Path
import subprocess
import sys


def load_env_dependencies(path: Path) -> list[str]:
    dependencies: list[str] = []
    in_dependencies = False

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()

        if not stripped or stripped.startswith("#"):
            continue

        if not in_dependencies:
            if stripped == "dependencies:":
                in_dependencies = True
            continue

        if not line.startswith("  - "):
            break

        dependencies.append(line.split("- ", 1)[1].strip())

    if not dependencies:
        raise RuntimeError(f"Could not parse dependencies from {path}")

    return dependencies


def normalize_for_pip(spec: str) -> str | None:
    normalized = spec.split("::", 1)[-1]
    package_name = normalized

    for operator in ("<=", ">=", "==", "!=", "~=", "=", "<", ">"):
        if operator in package_name:
            package_name = package_name.split(operator, 1)[0]
            break

    package_name = package_name.strip()

    if package_name in {"python", "pytorch"}:
        return None

    if "=" in normalized and not any(op in normalized for op in (">=", "<=", "==", "!=", "~=")):
        name, version = normalized.split("=", 1)
        normalized = f"{name}=={version}"

    return normalized


extra_pip_specs = [
    "earthengine-api",
    "geopandas",
    "pandas",
    "PyYAML",
    "requests",
    "tqdm",
]


env_file = Path("/app/env.yml")
pip_specs: list[str] = []
seen_specs: set[str] = set()

for dependency in load_env_dependencies(env_file):
    normalized = normalize_for_pip(dependency)
    if normalized is None or normalized in seen_specs:
        continue
    pip_specs.append(normalized)
    seen_specs.add(normalized)

for spec in extra_pip_specs:
    if spec in seen_specs:
        continue
    pip_specs.append(spec)
    seen_specs.add(spec)

subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
subprocess.check_call([sys.executable, "-m", "pip", "install", *pip_specs])
PY

EXPOSE 22

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
  CMD ["bash", "-lc", "exec 3<>/dev/tcp/127.0.0.1/22"]

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["sleep", "infinity"]
