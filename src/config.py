"""
Configuration file: hyperparameters, API configuration, experiment switches
"""
# ==================== API Provider Switch ====================
# True = use GetGoAPI (gpt-3.5-turbo)
# False = use Alibaba DashScope
USE_GETGOAPI = False

# --- Alibaba DashScope Configuration ---
DASHSCOPE_API_KEY = "YOUR_DASHSCOPE_API_KEY"
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DASHSCOPE_MODEL = "qwen-plus"
# DASHSCOPE_MODEL = "qwen2.5-7b-instruct"  # robustness experiment: smaller model

# --- Alternative API (GetGoAPI / OpenAI-compatible) ---
GETGOAPI_API_KEY = "YOUR_GETGOAPI_API_KEY"
GETGOAPI_BASE_URL = "https://aigc.x-see.cn/v1"
GETGOAPI_MODEL = "gpt-5.1"


# --- Select actual configuration based on switch ---
if USE_GETGOAPI:
    LLM_API_KEY = GETGOAPI_API_KEY
    LLM_BASE_URL = GETGOAPI_BASE_URL
    LLM_MODEL = GETGOAPI_MODEL
else:
    LLM_API_KEY = DASHSCOPE_API_KEY
    LLM_BASE_URL = DASHSCOPE_BASE_URL
    LLM_MODEL = DASHSCOPE_MODEL

# API rate limits
RPM_LIMIT = 20000  # requests per minute
TPM_LIMIT = 3000000  # tokens per minute
MAX_RETRIES = 5  # maximum retry attempts

# ==================== Parallel Execution Configuration ====================
MAX_WORKERS = 8  # number of samples for parallel processing (suggested 3-5)
SPACY_MODEL = "en_core_web_sm"  # spaCy model to use by default
# ==================== Hyperparameters ====================
# Number of evidence items (based on complexity)
MEDIUM_EVIDENCE_NUM = 10
COMPLEX_EVIDENCE_NUM = 10

# Evidence truncation length (characters)
EVIDENCE_TRUNCATE_LEN = 3000

# BM25 parameters
BM25_K1 = 0.9
BM25_B = 0.4

# Retriever multi-query configuration
MAX_QUERIES_PER_SUBCLAIM = 3

# Complex/Gold path: whether to stop early and judge refutes if a sub-claim is NOT_SUPPORTED
COMPLEX_EARLY_STOP_ON_REFUTE = True

# ==================== Experiment Switches (for ablation experiments) ====================
# DAG_MODE controls claim decomposition strategy:
#   "dag"  : full system (sub-claim DAG + symbol propagation + shared knowledge base)
#   "flat" : independent decomposition (sub-claims without symbols/dependencies, each independently retrieves+reasons, no knowledge base sharing)
#   "none" : no decomposition (full claim goes directly to Retriever→Grapher→Reasoner)
DAG_MODE = "dag"
USE_LOGIC_GRAPH = True     # whether to use logic graph (False=ablation experiment: Reasoner uses raw evidence directly)
# Force all claims to take complex full path (to quantify Governor routing value)
FORCE_COMPLEX_ROUTING = False

DEBUG_TOKEN_STATS = False

# In Complex path, whether Reasoner receives raw evidence (False=only uses logic graph/historical knowledge)
COMPLEX_REASONER_USE_EVIDENCE = False
# Placeholder text provided to Reasoner when not using raw evidence (helps model understand evidence is compressed into logic graph)
COMPLEX_REASONER_EVIDENCE_PLACEHOLDER = "Evidence has been compressed into the logical graph and graph edges above; use them as the evidence source."

# ==================== Data Paths ====================
DATA_ROOT = "./data"
# EXAMPLE_CODE_DATA_ROOT = "./example-code/data"  # deprecated, data migrated to ./data
OUTPUT_DIR = "./output"

# Dataset index paths (for BM25 retrieval)
# Paths relative to code root directory (working directory when running src/run.py)
HOVER_INDEX_PATH = "./data/HOVER/corpus/index"
FEVEROUS_INDEX_PATH = "./data/FEVEROUS/corpus/index"
SCIFACT_INDEX_PATH = "./data/SciFact/corpus/index"

# ==================== Run Configuration ====================
DATASET = "HOVER"  # HOVER | FEVEROUS
MODE = "open"      # open | gold
SPLIT = "dev"      # train | dev

# ==================== LLM Parameters ====================
DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.0

# Governor specific
GOVERNOR_MAX_TOKENS = 512

# Structurer specific
STRUCTURER_MAX_TOKENS = 1024

# Contextualizer specific
CONTEXTUALIZER_MAX_TOKENS = 512

# Retriever query generation specific
RETRIEVER_QUERY_MAX_TOKENS = 256

# Grapher specific
GRAPHER_MAX_TOKENS = 1024

# Reasoner specific
REASONER_MAX_TOKENS = 1536

# Evidence Ranker specific
RANKER_MAX_TOKENS = 512
