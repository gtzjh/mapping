FROM autogluon/autogluon:1.3.1-cpu-framework-ubuntu22.04-py3.11

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    R_INSTALL_STAGED=false \
    NOT_CRAN=true \
    LIBARROW_BINARY=true \
    ARROW_USE_PKG_CONFIG=false \
    RENV_CONFIG_PPM_ENABLED=false \
    RENV_CONFIG_CONNECT_TIMEOUT=60 \
    RENV_CONFIG_CONNECT_RETRY=5

SHELL ["/bin/bash", "-lc"]
WORKDIR /app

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
      pkgconf \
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
      libwebp-dev \
      libudunits2-dev \
      libxml2-dev \
      liblzma-dev \
      zlib1g-dev && \
    mkdir -p /var/run/sshd /app/renv /app/test && \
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
    rm -rf /var/lib/apt/lists/*

RUN set -euxo pipefail && \
    wget -O /etc/apt/trusted.gpg.d/cran_ubuntu_key.asc \
      https://cloud.r-project.org/bin/linux/ubuntu/marutter_pubkey.asc && \
    test -s /etc/apt/trusted.gpg.d/cran_ubuntu_key.asc

RUN set -euxo pipefail && \
    add-apt-repository universe && \
    add-apt-repository "deb https://cloud.r-project.org/bin/linux/ubuntu $(lsb_release -cs)-cran40/" && \
    grep -R "cloud.r-project.org" /etc/apt/sources.list /etc/apt/sources.list.d

ARG R_VERSION_PREFIX=4.5

RUN set -euxo pipefail && \
    pick_matching_version() { \
      local pkg="$1"; \
      local prefix="$2"; \
      local latest=""; \
      while read -r version; do \
        if [[ -z "$version" ]]; then \
          continue; \
        fi; \
        if [[ "$version" != "${prefix}"* ]]; then \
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
    apt-cache madison r-base-core && \
    apt-cache madison r-base-dev && \
    apt-cache madison r-recommended && \
    R_BASE_CORE_VERSION="$(pick_matching_version r-base-core "$R_VERSION_PREFIX")" && \
    R_BASE_VERSION="$(pick_matching_version r-base "$R_VERSION_PREFIX")" && \
    R_BASE_DEV_VERSION="$(pick_matching_version r-base-dev "$R_VERSION_PREFIX")" && \
    R_RECOMMENDED_VERSION="$(pick_matching_version r-recommended "$R_VERSION_PREFIX")" && \
    printf 'R_BASE_CORE_VERSION=%s\nR_BASE_VERSION=%s\nR_BASE_DEV_VERSION=%s\nR_RECOMMENDED_VERSION=%s\nR_VERSION_PREFIX=%s\n' \
      "$R_BASE_CORE_VERSION" "$R_BASE_VERSION" "$R_BASE_DEV_VERSION" "$R_RECOMMENDED_VERSION" "$R_VERSION_PREFIX" && \
    echo "Installing R ${R_VERSION_PREFIX}.x package set" && \
    apt-get install -y --no-install-recommends \
      "r-base-core=${R_BASE_CORE_VERSION}" \
      "r-base=${R_BASE_VERSION}" \
      "r-base-dev=${R_BASE_DEV_VERSION}" \
      "r-recommended=${R_RECOMMENDED_VERSION}" && \
    R --version | head -n 1 && \
    rm -rf /var/lib/apt/lists/*

RUN R --vanilla -s -e "options(timeout = 300); install.packages('renv', repos = c(CRAN = 'https://cloud.r-project.org'))"

COPY .Rprofile /app/.Rprofile
COPY renv.lock /app/renv.lock
COPY renv/activate.R /app/renv/activate.R
COPY renv/settings.json /app/renv/settings.json

# Restore the project library during image build so runtime containers start ready to use.
RUN R --vanilla -s <<'RSCRIPT'
options(
  timeout = 300,
  renv.config.ppm.enabled = FALSE,
  renv.config.cache.symlinks = FALSE
)

coalesce_chr <- function(value, default = "") {
  if (is.null(value) || length(value) == 0L || is.na(value)) {
    return(default)
  }

  value
}

lockfile <- renv::lockfile_read("renv.lock")
repositories <- lockfile$R$Repositories

if (is.null(repositories)) {
  repositories <- list()
}

repos <- if (length(repositories)) {
  urls <- vapply(repositories, function(repo) coalesce_chr(repo$URL), character(1))
  names(urls) <- vapply(repositories, function(repo) coalesce_chr(repo$Name), character(1))
  urls[nzchar(urls) & nzchar(names(urls))]
} else {
  c(CRAN = "https://cloud.r-project.org")
}

repos["CRAN"] <- "https://cloud.r-project.org"

renv::restore(
  project = "/app",
  prompt = FALSE,
  repos = repos
)
RSCRIPT

COPY env.yml /app/env.yml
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

COPY test/test_container_python_env.py /app/test/test_container_python_env.py
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN chmod +x /usr/local/bin/docker-entrypoint.sh && \
    chown -R mapping:mapping /app

EXPOSE 22

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
  CMD ["bash", "-lc", "exec 3<>/dev/tcp/127.0.0.1/22"]

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["sleep", "infinity"]
