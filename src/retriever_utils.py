"""
BM25 retrieval utility (standalone version, independent of example-code)

Uses mock torch to bypass pyserini's torch DLL import issues
"""
import os
import sys
import json
import types
import logging
import threading

logger = logging.getLogger(__name__)

_jvm_initialized = False
_jvm_lock = threading.Lock()

def _setup_java():
    """Find available Java in priority order, preferring JDK 21+ in conda environment"""
    global _jvm_initialized
    if _jvm_initialized:
        return

    with _jvm_lock:
        if _jvm_initialized:
            return

        if 'JAVA_HOME' in os.environ:
            _jvm_initialized = True
            return

        candidates = [
            # 1) JDK 21 built into conda environment (via conda install openjdk=21)
            os.path.join(sys.prefix, 'Library'),  # conda env (Windows)
            # 2) System-installed JDK 21+
            r"C:\Program Files\Java\jdk-21",
            r"C:\Program Files\Eclipse Adoptium\jdk-21",
            # 3) Older JDK (incompatible with pyserini 1.5.0, fallback only)
            r"C:\Program Files\Java\jdk-16.0.2",
        ]
        for java_home in candidates:
            java_bin = os.path.join(java_home, 'bin', 'java.exe')
            if os.path.exists(java_bin):
                os.environ['JAVA_HOME'] = java_home
                os.environ['PATH'] = f"{java_home}\\bin;{os.environ.get('PATH', '')}"
                logger.info(f"JAVA_HOME set to: {java_home}")
                _jvm_initialized = True
                return
        logger.warning("No JAVA_HOME found; pyserini may fail to initialize")
        _jvm_initialized = True # Mark as attempted to prevent redundant scans

_setup_java()


def _mock_torch_if_needed():
    """
    If torch import fails (DLL issue), create a minimal mock to allow pyserini to import.
    pyserini does not actually require torch for searching, only encoders do.
    """
    if 'torch' in sys.modules:
        return  # torch already imported normally

    try:
        import torch  # noqa
    except (OSError, ImportError):
        logger.info("torch import failed (DLL issue), creating mock for pyserini compatibility")

        # Create complete mock module
        # spaCy -> thinc -> torch, and spacy_curated_transformers -> curated_transformers
        # Import from torch.nn: Module, Dropout, Embedding, LayerNorm, Linear, Parameter, ...
        mock_torch = types.ModuleType('torch')
        mock_torch.__version__ = '2.0.0'  # Declare high version to avoid version check failures
        mock_torch.__file__ = 'mock'
        # __spec__ must be non-None, otherwise some import mechanisms will fail
        from importlib.machinery import ModuleSpec
        mock_torch.__spec__ = ModuleSpec('torch', None)
        mock_torch._C = types.ModuleType('torch._C')
        mock_torch._C._get_tracing_state = lambda: None

        # --- torch.Tensor ---
        _Tensor = type('Tensor', (), {
            '__init__': lambda s, *a, **k: None,
            'size': lambda s, *a: (0,),
            'dim': lambda s: 0,
            'to': lambda s, *a, **k: s,
            'cpu': lambda s: s,
            'numpy': lambda s: None,
            'item': lambda s: 0,
            'float': lambda s: s,
            'long': lambda s: s,
            'unsqueeze': lambda s, *a: s,
            'squeeze': lambda s, *a: s,
            'view': lambda s, *a: s,
            'contiguous': lambda s: s,
            'detach': lambda s: s,
            '__add__': lambda s, o: s,
            '__mul__': lambda s, o: s,
        })
        mock_torch.Tensor = _Tensor

        # --- torch.nn.Module (base class for all nn layers) ---
        _Module = type('Module', (), {
            '__init__': lambda s, *a, **k: None,
            'forward': lambda s, *a, **k: None,
            'train': lambda s, mode=True: s,
            'eval': lambda s: s,
            'to': lambda s, *a, **k: s,
            'parameters': lambda s: iter([]),
            'named_parameters': lambda s: iter([]),
            'state_dict': lambda s: {},
            'load_state_dict': lambda s, d, strict=True: None,
            '__call__': lambda s, *a, **k: None,
        })

        # --- torch.nn submodule ---
        mock_nn = types.ModuleType('torch.nn')
        mock_nn.Module = _Module
        mock_nn.Dropout = type('Dropout', (_Module,), {
            '__init__': lambda s, p=0.5, inplace=False: None})
        mock_nn.Embedding = type('Embedding', (_Module,), {
            '__init__': lambda s, num_embeddings=0, embedding_dim=0, **k: None})
        mock_nn.LayerNorm = type('LayerNorm', (_Module,), {
            '__init__': lambda s, normalized_shape=0, **k: None})
        mock_nn.Linear = type('Linear', (_Module,), {
            '__init__': lambda s, in_f=0, out_f=0, bias=True, **k: None})
        mock_nn.Parameter = lambda data=None, requires_grad=True: data
        mock_nn.ReLU = type('ReLU', (_Module,), {})
        mock_nn.GELU = type('GELU', (_Module,), {})
        mock_nn.Tanh = type('Tanh', (_Module,), {})
        mock_nn.Softmax = type('Softmax', (_Module,), {
            '__init__': lambda s, dim=None: None})
        mock_nn.CrossEntropyLoss = type('CrossEntropyLoss', (_Module,), {})
        mock_nn.MSELoss = type('MSELoss', (_Module,), {})
        mock_nn.ModuleList = type('ModuleList', (_Module,), {
            '__init__': lambda s, modules=None: None,
            '__iter__': lambda s: iter([]),
            '__len__': lambda s: 0})
        mock_nn.Sequential = type('Sequential', (_Module,), {
            '__init__': lambda s, *a: None})

        mock_nn_functional = types.ModuleType('torch.nn.functional')
        mock_nn_functional.relu = lambda x, inplace=False: x
        mock_nn_functional.gelu = lambda x: x
        mock_nn_functional.softmax = lambda x, dim=None: x
        mock_nn_functional.dropout = lambda x, p=0.5, training=False: x
        mock_nn_functional.cross_entropy = lambda *a, **k: None
        mock_nn.functional = mock_nn_functional

        mock_nn_init = types.ModuleType('torch.nn.init')
        mock_nn_init.xavier_uniform_ = lambda t, gain=1.0: t
        mock_nn_init.normal_ = lambda t, mean=0, std=1: t
        mock_nn_init.zeros_ = lambda t: t
        mock_nn_init.ones_ = lambda t: t
        mock_nn.init = mock_nn_init

        mock_nn_utils = types.ModuleType('torch.nn.utils')
        mock_nn.utils = mock_nn_utils

        mock_torch.nn = mock_nn

        # --- torch.cuda ---
        mock_cuda = types.ModuleType('torch.cuda')
        mock_cuda.is_available = lambda: False
        mock_cuda.device_count = lambda: 0
        mock_cuda.current_device = lambda: 0
        mock_torch.cuda = mock_cuda

        # --- torch.autograd ---
        mock_autograd = types.ModuleType('torch.autograd')
        mock_autograd.Function = type('Function', (), {})
        mock_torch.autograd = mock_autograd

        # --- torch.optim ---
        mock_optim = types.ModuleType('torch.optim')
        mock_optim.Adam = type('Adam', (), {'__init__': lambda s, *a, **k: None})
        mock_optim.SGD = type('SGD', (), {'__init__': lambda s, *a, **k: None})
        mock_torch.optim = mock_optim

        # --- torch.jit (curated_transformers needs @torch.jit.script) ---
        mock_jit = types.ModuleType('torch.jit')
        mock_jit.script = lambda fn=None, *a, **k: fn if fn is not None else (lambda f: f)
        mock_jit.export = lambda fn: fn
        mock_jit.ignore = lambda fn=None, **k: fn if fn is not None else (lambda f: f)
        mock_jit.ScriptModule = type('ScriptModule', (_Module,), {})
        mock_torch.jit = mock_jit

        # --- torch.utils.checkpoint ---
        mock_utils = types.ModuleType('torch.utils')
        mock_utils.checkpoint = types.ModuleType('torch.utils.checkpoint')
        mock_utils.checkpoint.checkpoint = lambda fn, *a, **k: fn(*a)
        mock_torch.utils = mock_utils

        # --- torch top-level functions and attributes ---
        mock_torch.device = lambda x='cpu': x
        mock_torch.no_grad = lambda: type('ctx', (), {
            '__enter__': lambda s: None, '__exit__': lambda s, *a: None})()
        mock_torch.float32 = 'float32'
        mock_torch.float64 = 'float64'
        mock_torch.float16 = 'float16'
        mock_torch.int32 = 'int32'
        mock_torch.int64 = 'int64'
        mock_torch.long = 'int64'
        mock_torch.bool = 'bool'
        mock_torch.zeros = lambda *a, **k: _Tensor()
        mock_torch.ones = lambda *a, **k: _Tensor()
        mock_torch.tensor = lambda *a, **k: _Tensor()
        mock_torch.as_tensor = lambda *a, **k: _Tensor()
        mock_torch.from_numpy = lambda x: _Tensor()
        mock_torch.is_tensor = lambda x: False
        mock_torch.cat = lambda tensors, dim=0: _Tensor()
        mock_torch.stack = lambda tensors, dim=0: _Tensor()
        mock_torch.arange = lambda *a, **k: _Tensor()
        mock_torch.empty = lambda *a, **k: _Tensor()
        mock_torch.rand = lambda *a, **k: _Tensor()
        mock_torch.randn = lambda *a, **k: _Tensor()
        mock_torch.set_grad_enabled = lambda mode: type('ctx', (), {
            '__enter__': lambda s: None, '__exit__': lambda s, *a: None})()

        # --- Register all submodules to sys.modules ---
        sys.modules['torch'] = mock_torch
        sys.modules['torch._C'] = mock_torch._C
        sys.modules['torch.nn'] = mock_nn
        sys.modules['torch.nn.functional'] = mock_nn_functional
        sys.modules['torch.nn.init'] = mock_nn_init
        sys.modules['torch.nn.utils'] = mock_nn_utils
        sys.modules['torch.cuda'] = mock_cuda
        sys.modules['torch.autograd'] = mock_autograd
        sys.modules['torch.optim'] = mock_optim
        sys.modules['torch.jit'] = mock_jit
        sys.modules['torch.utils'] = mock_utils
        sys.modules['torch.utils.checkpoint'] = mock_utils.checkpoint


# Handle torch issues before importing pyserini
_mock_torch_if_needed()


class PyseriniRetriever:
    """
    BM25 retriever based on Pyserini/Lucene
    Supports multi-threaded shared searcher instances
    """

    # Class-level cache to avoid redundant index loading and memory overhead
    _searcher_cache = {}
    _cache_lock = threading.Lock()
    
    def __init__(self, index_path: str, k1: float = 0.9, b: float = 0.4):
        from pyserini.search.lucene import LuceneSearcher

        with self._cache_lock:
            if index_path not in self._searcher_cache:
                searcher = LuceneSearcher(index_path)
                searcher.set_bm25(k1, b)
                self._searcher_cache[index_path] = searcher
                logger.info(f"Initialized shared LuceneSearcher with index: {index_path}")

            self.searcher = self._searcher_cache[index_path]
        
    def retrieve(self, query: str, topk: int = 10):
        """
        Retrieve relevant documents

        Returns:
            list of dict: [{"text": "...", "score": 0.xx, "docid": "..."}, ...]
        """
        hits = self.searcher.search(query, k=topk)

        results = []
        for hit in hits:
            doc = self.searcher.doc(hit.docid)
            raw = doc.raw() if doc else ""
            # raw is in JSON format, extract contents field
            try:
                parsed = json.loads(raw)
                contents = parsed.get('contents', raw)
                if isinstance(contents, list):
                    text = ' '.join([str(s) for s in contents if s])
                else:
                    text = contents
                title = parsed.get('title')
                if title:
                    title = str(title).strip()
                    if title:
                        text = f"{title}. {text}" if text else title
            except (json.JSONDecodeError, TypeError):
                text = raw
            results.append({
                "text": text,
                "score": hit.score,
                "docid": hit.docid
            })

        return results
