# Default build: NVIDIA GPU. For a CPU image, build with
#   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_SYSTEM_PYTHON=1 UV_NO_CACHE=1 PYTHONUNBUFFERED=1 HF_HOME=/models
WORKDIR /app

# Dependencies come first, at the locked versions, so that a code change does not reinstall them.
# PyTorch is installed on its own because its index depends on the hardware.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv export --frozen --no-dev --extra serve --no-emit-project --no-hashes -o locked.txt -q \
    && torch="$(sed -nE 's/^(torch==[0-9.]+).*/\1/p' locked.txt | head -n 1)" \
    && test -n "$torch" \
    && sed -i '/^torch==/d' locked.txt \
    && uv pip install "$torch" --index-url "$TORCH_INDEX" \
    && uv pip install --no-sources -r pyproject.toml --extra serve -c locked.txt

COPY src ./src
RUN uv pip install --no-deps .

RUN useradd --create-home specdec && mkdir -p /models && chown specdec /models
USER specdec
VOLUME /models
EXPOSE 8000

# Loading the models takes a while, more so when they are downloaded first.
HEALTHCHECK --interval=15s --timeout=5s --start-period=10m \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz')"]

# The server refuses to start on this address unless SPECDEC_API_KEY is set.
ENTRYPOINT ["specdec-serve", "--host", "0.0.0.0"]
