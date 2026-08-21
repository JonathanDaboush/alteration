# ============================================================
# MULTIMODAL GENERATIVE AI SYSTEM
# HARD-CODED APPLICATION CONFIGURATION
# ============================================================
#
# This file contains project configuration that is NOT:
# - a secret
# - account-specific
# - machine-specific
#
# User/account/machine-specific values belong in .env.
# ============================================================


# ============================================================
# APPLICATION
# ============================================================

ENVIRONMENT = "development"


# ============================================================
# GRADIO
# ============================================================

GRADIO_SERVER_NAME = "127.0.0.1"
GRADIO_SERVER_PORT = 7860


# ============================================================
# FASTAPI
# ============================================================

API_HOST = "127.0.0.1"
API_PORT = 8000
API_WORKERS = 1
LOG_LEVEL = "info"


# ============================================================
# MLFLOW
# ============================================================

MLFLOW_TRACKING_URI = "./mlruns"
MLFLOW_EXPERIMENT_NAME = "multimodal-genai"


# ============================================================
# APACHE SPARK
# ============================================================

SPARK_LOCAL_DIRS = "./spark-tmp"
SPARK_WAREHOUSE_DIR = "./spark-warehouse"

SPARK_DRIVER_MEMORY = "4g"
SPARK_EXECUTOR_MEMORY = "4g"
SPARK_MASTER = "local[*]"


# ============================================================
# FAISS
# ============================================================

FAISS_INDEX_PATH = "./data/faiss_index"


# ============================================================
# KAFKA
# ============================================================

KAFKA_BOOTSTRAP_SERVERS = "localhost:9093"
KAFKA_LOCAL_SERVER = "localhost:9093"
KAFKA_PORT = 9093

KAFKA_TOPIC = "multimodal-events"
KAFKA_CLIENT_ID = "multimodal-genai"


# ============================================================
# AIRFLOW
# ============================================================

AIRFLOW_UID = 50000
AIRFLOW_USER = "admin"
AIRFLOW_PASSWORD = "admin"
AIRFLOW_EMAIL = "admin@example.com"
AIRFLOW_VERSION = "2.10.5"


# ============================================================
# AIRFLOW POSTGRESQL
# ============================================================

POSTGRES_USER = "airflow"
POSTGRES_PASSWORD = "airflow"
POSTGRES_DB = "airflow"


# ============================================================
# PROJECT DIRECTORIES
# ============================================================

DATA_DIR = "./data"
IMAGE_DIR = "./data/images"
AUDIO_DIR = "./data/audio"

CHECKPOINT_DIR = "./checkpoints"
OUTPUT_DIR = "./outputs"
LOG_DIR = "./logs"
MLRUNS_DIR = "./mlruns"

MODEL_CACHE_DIR = "./checkpoints"
IMAGE_MODEL_CACHE_DIR = "./checkpoints/image"
AUDIO_MODEL_CACHE_DIR = "./checkpoints/audio"
MULTIMODAL_MODEL_CACHE_DIR = "./checkpoints/multimodal"


# ============================================================
# MODEL CONFIGURATION
# ============================================================

IMAGE_GENERATION_MODEL = "Qwen/Qwen-Image"

# Not selected yet.
AUDIO_GENERATION_MODEL = None

# Not selected yet.
MULTIMODAL_BASELINE_MODEL = None


# ============================================================
# IMAGE CONFIGURATION
# ============================================================

IMAGE_SIZE = 512


# ============================================================
# AUDIO CONFIGURATION
# ============================================================

AUDIO_SAMPLE_RATE = 16_000
AUDIO_CHANNELS = 1
AUDIO_DURATION_SECONDS = 5

N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128

MEL_F_MIN = 20
MEL_F_MAX = 8_000


# ============================================================
# SHARED MULTIMODAL MODEL
# ============================================================

SHARED_LATENT_DIM = 768

NUM_TRANSFORMER_LAYERS = 12
NUM_ATTENTION_HEADS = 12
TRANSFORMER_DROPOUT = 0.1

MAX_SEQUENCE_LENGTH = 1024


# ============================================================
# TRAINING
# ============================================================

BATCH_SIZE = 8

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

NUM_EPOCHS = 10

GRADIENT_CLIP_VALUE = 1.0

SEED = 42


# ============================================================
# PRECISION
# ============================================================

USE_AMP = True
AMP_DTYPE = "float16"


# ============================================================
# GENERATION
# ============================================================

GENERATION_STEPS = 30
GUIDANCE_SCALE = 7.5
GENERATION_SEED = 42


# ============================================================
# SUPPORTED MODALITIES
# ============================================================

SUPPORTED_MODALITIES = {
    "image",
    "audio",
}


# ============================================================
# SUPPORTED TRANSLATION TASKS
# ============================================================

IMAGE_TO_IMAGE = "image_to_image"
IMAGE_TO_AUDIO = "image_to_audio"
AUDIO_TO_IMAGE = "audio_to_image"
AUDIO_TO_AUDIO = "audio_to_audio"

SUPPORTED_TASKS = {
    IMAGE_TO_IMAGE,
    IMAGE_TO_AUDIO,
    AUDIO_TO_IMAGE,
    AUDIO_TO_AUDIO,
}


# ============================================================
# API ENDPOINTS
# ============================================================

IMAGE_GENERATION_ENDPOINT = "/generate/image"
AUDIO_GENERATION_ENDPOINT = "/generate/audio"

IMAGE_TO_AUDIO_ENDPOINT = "/translate/image-to-audio"
AUDIO_TO_IMAGE_ENDPOINT = "/translate/audio-to-image"

SIMILARITY_ENDPOINT = "/similarity"


# ============================================================
# DEVELOPMENT FLAGS
# ============================================================

DEBUG = True

ENABLE_MLFLOW = True

# Disabled until the respective infrastructure is actually
# being used by the application.
ENABLE_SPARK = False
ENABLE_KAFKA = False
ENABLE_AIRFLOW = False