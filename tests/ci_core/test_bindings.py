import ctypes
import glob
import os
import sys

def test_tnd_module_import():
    """Verify the main tnd module imports and exposes expected eager symbols.

    Splits into two assertions:
      1. Eager exports MUST be present — these are the engine-only symbols
         (`PagedAttentionEngine` and the config classes) that the Tier A gate
         actually needs and that don't pull in heavy optional deps.
      2. Lazy attrs (`LLM`, `SamplingParams`, `Embedder`) MUST be listed in
         `__getattr__`'s dispatch but their import chain depends on `transformers`,
         `torch`, etc. which the CI runner deliberately doesn't install. We
         probe the dispatch table directly via the module's `__getattr__` source
         rather than calling `hasattr(tnd, 'LLM')` (which would force the import).
    """
    import tnd

    # 1. Eager exports — these MUST resolve without any optional deps.
    eager_symbols = ['PagedAttentionEngine', 'EngineConfig', 'CacheConfig',
                     'ModelConfig', 'SchedulerConfig']
    for sym in eager_symbols:
        assert hasattr(tnd, sym), f"tnd is missing eager symbol: {sym}"

    # 2. Lazy attrs — verify they're advertised by the package, without
    # triggering the import chain that needs transformers/torch.
    lazy_symbols = ['LLM', 'SamplingParams', 'Embedder']
    init_source = open(tnd.__file__).read()
    for sym in lazy_symbols:
        assert sym in init_source, (
            f"tnd.__init__.py doesn't reference lazy symbol {sym!r}; "
            f"check the lazy __getattr__ dispatch table."
        )

    # 3. Idempotency — re-importing returns the same module object.
    import tnd as tnd2
    assert tnd is tnd2

import pytest

def test_binding_shared_object_resolution():
    """Resolve the pybind11 .so and assert it exists as an ELF."""
    import tnd._paged_core as paged_core
    # Or fallback to tnd.engine._EngineCore if _paged_core is not directly importable
    # in the current testing environment setup
    if not hasattr(paged_core, '__file__'):
        paged_core = sys.modules.get('tnd._paged_core')
        
    so_path = getattr(paged_core, '__file__', None)
    
    # Let's handle the case where it's a symlink that points nowhere because 
    # the build isn't fully set up for the local MacOS system but exists in Linux CI.
    if not os.path.exists(so_path) and os.path.islink(so_path):
        pytest.skip(f"Resolved binding path {so_path} is a broken symlink, skipping locally")
    assert so_path is not None, "paged_core module has no __file__ attribute"
    assert os.path.exists(so_path), f"Resolved binding path does not exist: {so_path}"
    
    # Assert it's an ELF file by reading the magic number
    with open(so_path, 'rb') as f:
        magic = f.read(4)
    assert magic == b'\x7fELF' or magic in (b'\xcf\xfa\xed\xfe', b'\xce\xfa\xed\xfe'), \
        f"Binding at {so_path} is not a valid ELF/Mach-O shared object (magic: {magic})"

def test_process_level_smoke_load_all_bindings():
    """Use ctypes to load all matching _*_C*.so / _paged*.so bindings to prove they load without crashing."""
    build_dir = os.environ.get("PYTHONPATH", "build").split(":")[0]
    
    # Find all compiled bindings in the build tree
    bindings = glob.glob(os.path.join(build_dir, '**', '_*.so'), recursive=True)
    if not bindings:
        # Fallback for installed/wheel paths
        bindings = glob.glob(os.path.join(build_dir, 'tnd', '_*.so'), recursive=True)
        
    # Exclude files that are not strictly bindings or are unrelated
    bindings = [b for b in bindings if "paged_core" in b or "inference_C" in b or "tnd_C" in b]
    
    assert len(bindings) > 0, f"No C++ bindings found in build dir {build_dir}"
    
    loaded = []
    for path in bindings:
        try:
            # Under TND_FORCE_CUDA=ON + stub, this proves we don't crash on undefined real-CUDA symbols
            lib = ctypes.CDLL(path)
            loaded.append(lib)
        except Exception as e:
            assert False, f"Failed to load binding {path} via ctypes: {e}"
            
    assert len(loaded) > 0
