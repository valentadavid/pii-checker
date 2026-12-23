"""Reads pandas objects from pickle files without running code from the file.

A pickle names the functions and classes to call when it is loaded, so a
plain pickle.load() or pandas.read_pickle() on a file from a deposit runs
whatever the file's author chose. RestrictedUnpickler only lets a pickle use
the classes and functions that pandas and NumPy need to rebuild their own
objects (data frames, series, indexes, arrays, dtypes, timestamps and the
like). Anything else -- os.system, builtins.eval, pandas.read_pickle,
numpy.load, an arbitrary getattr -- is refused before it is imported or
called, and the whole file is refused with it.

Allowed classes and functions are themselves protected: a pickle cannot use
BUILD (or anything else) to set attributes on them, which would otherwise let
one file change how pandas behaves for every file read after it.

The allowlist was built from the names that pandas 3 / NumPy 2 pickles
actually reference, plus the older pandas names that pandas' own
pickle_compat maps to current ones. A pickle from a version that uses a name
not on the list is refused, not loaded: it is reported, never guessed at.
"""

import bz2
import copyreg
import gzip
import importlib
import io
import lzma
import pickle
import sys

import numpy as np
import pandas as pd

try:  # pandas' map of renamed classes (old pickles); internal, so optional
    from pandas.compat.pickle_compat import _class_locations_map as _PANDAS_RENAMES
except Exception:  # pragma: no cover
    _PANDAS_RENAMES = {}


class UnsafePickleError(pickle.UnpicklingError):
    """The pickle asked for a class or function that is not allowed."""


# --- the allowlist ---------------------------------------------------------

# Python 2 / protocol 0-2 module names that pickle maps to Python 3 ones
_MODULE_ALIASES = {'__builtin__': 'builtins', 'copy_reg': 'copyreg'}

# Exact names allowed outside pandas and NumPy. Constructors of plain value types only.
_SAFE_STDLIB = {
    ('builtins', 'slice'), ('builtins', 'range'), ('builtins', 'complex'),
    ('builtins', 'set'), ('builtins', 'frozenset'), ('builtins', 'bytearray'),
    ('builtins', 'bytes'), ('builtins', 'object'),
    ('copyreg', '_reconstructor'),            # protocol 0/1 objects; the classes it is given must come through find_class too
    ('datetime', 'date'), ('datetime', 'datetime'), ('datetime', 'time'),
    ('datetime', 'timedelta'), ('datetime', 'timezone'),
    ('decimal', 'Decimal'), ('fractions', 'Fraction'),
    ('collections', 'OrderedDict'),
    ('zoneinfo', 'ZoneInfo'),                 # validates the zone name itself
    ('dateutil.tz.tz', 'tzutc'), ('dateutil.tz.tz', 'tzoffset'),
    ('pytz', '_p'), ('pytz', '_UTC'),
}

# Functions (not classes) in pandas / NumPy that only rebuild objects
_SAFE_LIBRARY_FUNCTIONS = [
    ('numpy._core.multiarray', '_reconstruct'),
    ('numpy._core.multiarray', 'scalar'),
    ('numpy._core.numeric', '_frombuffer'),
    ('pandas._libs.internals', '_unpickle_block'),
    ('pandas._libs.arrays', '__pyx_unpickle_NDArrayBacked'),
    ('pandas._libs.interval', '__pyx_unpickle_IntervalMixin'),
    ('pandas._libs.tslibs.nattype', '_nat_unpickle'),
    ('pandas._libs.tslibs.timestamps', '_unpickle_timestamp'),
    ('pandas._libs.tslibs.timedeltas', '_timedelta_unpickle'),
    ('pandas.core.indexes.base', '_new_Index'),
    ('pandas.core.indexes.datetimes', '_new_DatetimeIndex'),
    ('pandas.core.indexes.timedeltas', '_new_TimedeltaIndex'),
    ('pandas.core.indexes.period', '_new_PeriodIndex'),
    ('pandas.core.indexes.interval', '_new_IntervalIndex'),
    ('pandas._libs.sparse', 'IntIndex'),          # sparse arrays' index of non-fill positions
    ('pandas._libs.sparse', 'BlockIndex'),
]

# Data-holding classes in pandas / NumPy (their constructors only build data)
_SAFE_LIBRARY_CLASSES = [
    pd.DataFrame, pd.Series, pd.Categorical, pd.Interval, pd.Period,
    pd.Timestamp, pd.Timedelta, pd.DateOffset,
    np.ndarray, np.dtype, np.generic,
]
# ...and their pandas subclasses, matched by base class so that new and renamed
# ones in other pandas versions are accepted too
_SAFE_LIBRARY_BASES = (
    pd.Index, pd.api.extensions.ExtensionArray, pd.api.extensions.ExtensionDtype,
    pd.tseries.offsets.BaseOffset, np.generic, np.dtype,
)


def _resolve(module, name):
    return getattr(importlib.import_module(module), name)


def _pandas_internals_managers():
    from pandas.core.internals import managers
    return [managers.BlockManager, managers.SingleBlockManager]


_SAFE_OBJECTS = set()
for _m, _n in _SAFE_LIBRARY_FUNCTIONS:
    try:
        _SAFE_OBJECTS.add(id(_resolve(_m, _n)))
    except Exception:  # not in this pandas / NumPy version
        pass
for _c in _SAFE_LIBRARY_CLASSES + _pandas_internals_managers() + [pd.NA.__class__]:
    _SAFE_OBJECTS.add(id(_c))
_SAFE_NA = {id(pd.NA), id(pd.NaT)}

_NP_RECONSTRUCT = np._core.multiarray._reconstruct
_PYX_UNPICKLERS = set()
for _m, _n in (('pandas._libs.arrays', '__pyx_unpickle_NDArrayBacked'),
               ('pandas._libs.interval', '__pyx_unpickle_IntervalMixin')):
    try:
        _PYX_UNPICKLERS.add(_resolve(_m, _n))
    except Exception:  # not in this pandas version
        pass


def _is_safe_library_object(obj):
    if id(obj) in _SAFE_OBJECTS or id(obj) in _SAFE_NA:
        return True
    if isinstance(obj, type) and issubclass(obj, _SAFE_LIBRARY_BASES):
        return obj.__module__.split('.')[0] in ('pandas', 'numpy')
    return False


def _safe_getattr(obj, attr, *default):
    # pickles of time zones call getattr(ZoneInfo, '_unpickle'); nothing else may
    import zoneinfo
    if obj is zoneinfo.ZoneInfo and attr == '_unpickle':
        return obj._unpickle
    raise UnsafePickleError(f"getattr({getattr(obj, '__name__', type(obj).__name__)}, {attr!r}) is not allowed")


def _safe_encode(obj, encoding='utf-8', errors='strict'):
    # protocol 0-2 pickles store bytes as codecs.encode(text, 'latin1')
    if str(encoding).lower().replace('_', '-') not in ('latin1', 'latin-1'):
        raise UnsafePickleError(f"_codecs.encode with encoding {encoding!r} is not allowed")
    return obj.encode(encoding, errors)


_MISSING = object()

def _fresh_from_reduce(func, args, result):
    """True if func(*args), which returned result, is certain to have made a new object, never a
    shared or cached one (pd.NaT, a cached time zone or dtype)."""
    if func is _NP_RECONSTRUCT or func in _PYX_UNPICKLERS:
        return True    # allocate a new array / pandas array, always
    if func is copyreg._reconstructor:
        return len(args) >= 2 and args[1] is object          # object.__new__(cls)
    if func is np.dtype:
        # np.dtype(spec, align, copy=True) from a type name; with a dtype object as
        # spec it can return that same object, which may be shared
        return (len(args) >= 3 and args[2] is True and isinstance(args[0], str)
                and result is not args[0])
    return False


def _fresh_from_newobj(cls):
    """cls.__new__(cls, ...) is a new object when __new__ is object's own."""
    return isinstance(cls, type) and cls.__new__ is object.__new__


class RestrictedUnpickler(pickle._Unpickler):
    """The pure-Python unpickler (the C one cannot have its opcodes changed),
    with find_class limited to the allowlist, and BUILD -- which sets an
    object's state -- allowed only on objects this pickle itself created.
    Without that, BUILD on a class, a function or a shared instance (pd.NaT,
    a cached time zone) would change it for everything read afterwards."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fresh = {}   # id -> object, for objects created by this pickle (kept alive so ids stay unique)

    def _mark_fresh(self, obj):
        if obj is not pd.NaT and obj is not pd.NA:
            self._fresh[id(obj)] = obj

    def find_class(self, module, name):
        return self._find_class(module, name)

    def load_reduce(self):
        func, args = self.stack[-2], self.stack[-1]
        super().load_reduce()
        if _fresh_from_reduce(func, args, self.stack[-1]):
            self._mark_fresh(self.stack[-1])

    def load_newobj(self):
        cls = self.stack[-2]
        super().load_newobj()
        if _fresh_from_newobj(cls):
            self._mark_fresh(self.stack[-1])

    def load_newobj_ex(self):
        cls = self.stack[-3]
        super().load_newobj_ex()
        if _fresh_from_newobj(cls):
            self._mark_fresh(self.stack[-1])

    def load_build(self):
        target = self.stack[-2]   # the top of the stack is the state; below it, what it is applied to
        if self._fresh.get(id(target)) is not target:
            raise UnsafePickleError(
                f"setting state on {getattr(target, '__qualname__', type(target).__name__)} is not "
                "allowed: it was not created by this pickle, so it may be shared by the whole program")
        super().load_build()

    dispatch = dict(pickle._Unpickler.dispatch)
    dispatch[pickle.REDUCE[0]] = load_reduce
    dispatch[pickle.NEWOBJ[0]] = load_newobj
    dispatch[pickle.NEWOBJ_EX[0]] = load_newobj_ex
    dispatch[pickle.BUILD[0]] = load_build

    def _find_class(self, module, name):
        module, name = _PANDAS_RENAMES.get((module, name), (module, name))
        module = _MODULE_ALIASES.get(module, module)
        full = f"{module}.{name}"
        if '.' in name:
            # protocol 4 dotted names reach attributes of attributes (methods, or
            # submodules that NumPy imports on first access): never needed for data
            raise UnsafePickleError(f"{full} is not allowed (dotted name)")
        if (module, name) == ('builtins', 'getattr'):
            return _safe_getattr
        if (module, name) == ('_codecs', 'encode'):
            return _safe_encode
        root = module.split('.')[0]
        if root in ('pandas', 'numpy'):
            # NumPy 1 pickles name numpy.core, which NumPy 2 renamed numpy._core
            if module == 'numpy.core' or module.startswith('numpy.core.'):
                module = 'numpy._core' + module[len('numpy.core'):]
            # only modules pandas / NumPy have already imported: importing other
            # submodules (their test suites, say) is not needed and not wanted
            if module not in sys.modules:
                raise UnsafePickleError(f"{full} is not allowed (module not loaded)")
            # look the name up in the module's own namespace: getattr would run the
            # module's __getattr__, which in NumPy imports submodules on first use
            obj = vars(sys.modules[module]).get(name, _MISSING)
            if obj is _MISSING:
                raise UnsafePickleError(f"{full} is not available")
            if _is_safe_library_object(obj):
                return obj
            raise UnsafePickleError(f"{full} is not allowed")
        if (module, name) in _SAFE_STDLIB:
            try:
                return _resolve(module, name)
            except Exception as e:
                raise UnsafePickleError(f"{full} is not available ({e})") from None
        # refused before importing anything: importing an arbitrary module can itself run code
        raise UnsafePickleError(f"{full} is not allowed")


_OPENERS = {'.gz': gzip.open, '.bz2': bz2.open, '.xz': lzma.open, '.lzma': lzma.open}


def is_pickle_name(path):
    """True for .pkl / .pickle files, also compressed with gzip, bz2 or xz."""
    name = path.lower()
    for ext in _OPENERS:
        if name.endswith(ext):
            name = name[:-len(ext)]
            break
    return name.endswith(('.pkl', '.pickle'))


def load(path):
    """Unpickles path with RestrictedUnpickler. Raises UnsafePickleError if the
    file needs anything not on the allowlist, and pickle.UnpicklingError or
    another exception if it is not a readable pickle."""
    lower = path.lower()
    opener = next((f for ext, f in _OPENERS.items() if lower.endswith(ext)), open)
    with opener(path, 'rb') as f:
        return RestrictedUnpickler(f).load()


def loads(data):
    return RestrictedUnpickler(io.BytesIO(data)).load()


def to_tables(obj):
    """The tables in an unpickled object, as [(name or None, DataFrame)], or None
    if it is not a DataFrame, a Series, or a dict / list / tuple of them."""
    if isinstance(obj, pd.DataFrame):
        return [(None, obj)]
    if isinstance(obj, pd.Series):
        return [(None, obj.to_frame(name=obj.name if obj.name is not None else 'value'))]
    if isinstance(obj, dict) and obj:
        items = [(str(k), v) for k, v in obj.items()]
    elif isinstance(obj, (list, tuple)) and obj:
        items = [(str(i), v) for i, v in enumerate(obj)]
    else:
        return None
    tables = []
    for key, value in items:
        sub = to_tables(value) if isinstance(value, (pd.DataFrame, pd.Series)) else None
        if sub is None:
            return None
        tables.append((key, sub[0][1]))
    return tables
