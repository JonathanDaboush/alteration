# ============================================================
# Base image: NVIDIA CUDA + Ubuntu, pinned to a specific
# CUDA runtime so it matches whatever CUDA build of PyTorch
# you install. Update the tag below to match your PyTorch
# CUDA version (check https://pytorch.org/get-started/locally/).
#
# Example: PyTorch built for CUDA 12.4 -> use a cuda12.4.x tag.
# ============================================================
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

# ------------------------------------------------------------
# System packages: Python 3.11 + JDK 17 (required by PySpark
# 4.x -- Spark needs Java at the OS level, pip cannot install it)
# ------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip \
    openjdk-17-jdk-headless \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# JAVA_HOME must be set for PySpark to find the JVM
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"

WORKDIR /app

# ------------------------------------------------------------
# Install CUDA-enabled torch/torchvision/torchaudio FIRST,
# pinned to the exact CUDA build matching the base image above.
# Adjust cu124 / torch version to match your GPU + driver.
# ------------------------------------------------------------
RUN python3.11 -m pip install --no-cache-dir \
    torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124

COPY requirements.txt .
RUN python3.11 -m pip install --no-cache-dir -r requirements.txt

# Spark config: pip-installed pyspark has no fixed SPARK_HOME/conf,
# so point it at our conf dir explicitly via SPARK_CONF_DIR.
COPY spark-defaults.conf /app/conf/spark-defaults.conf
ENV SPARK_CONF_DIR=/app/conf

COPY . .

CMD ["python3.11", "app.py"]
