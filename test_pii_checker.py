# test_pii_checker.py
# Unit tests for the whole tool: model selection, folder argument, hashing, output sheets,
# pattern checks and GPS detection. No Ollama, network or real data needed.
# Run with: python -m pytest -q

import builtins
import os
import pytest

from llm_client import save_model_to_config
from interface import _parse_model_choice


def test_save_model_rewrites_existing_line_and_keeps_rest(tmp_path):
    cfg = tmp_path / "config.env"
    cfg.write_text("LLM_PROVIDER=ollama\nLLM_MODEL=gemma4:e4b\n\n# ollama settings\nOLLAMA_ENDPOINTS=http://x:11434\n")
    save_model_to_config("llama3:8b", path=str(cfg))
    assert cfg.read_text() == "LLM_PROVIDER=ollama\nLLM_MODEL=llama3:8b\n\n# ollama settings\nOLLAMA_ENDPOINTS=http://x:11434\n"


def test_save_model_appends_when_line_missing(tmp_path):
    cfg = tmp_path / "config.env"
    cfg.write_text("LLM_PROVIDER=ollama\n")
    save_model_to_config("llama3:8b", path=str(cfg))
    assert cfg.read_text() == "LLM_PROVIDER=ollama\nLLM_MODEL=llama3:8b\n"


def test_parse_model_choice_accepts_number():
    assert _parse_model_choice("2", ["a", "b", "c"], current="a") == "b"


def test_parse_model_choice_accepts_name():
    assert _parse_model_choice("c", ["a", "b", "c"], current="a") == "c"


def test_parse_model_choice_empty_returns_current():
    assert _parse_model_choice("", ["a", "b"], current="b") == "b"


def test_parse_model_choice_empty_without_current_is_invalid():
    assert _parse_model_choice("", ["a", "b"], current=None) is None


def test_parse_model_choice_rejects_out_of_range_and_unknown():
    assert _parse_model_choice("9", ["a", "b"], current="a") is None
    assert _parse_model_choice("zzz", ["a", "b"], current="a") is None


def test_resolve_folder_returns_existing_dir(tmp_path):
    from interface import _resolve_folder
    assert _resolve_folder(str(tmp_path)) == str(tmp_path)


def test_resolve_folder_exits_on_non_dir(tmp_path):
    import pytest
    from interface import _resolve_folder
    with pytest.raises(SystemExit):
        _resolve_folder(str(tmp_path / "nope"))


def test_sha256_file_matches_hashlib(tmp_path):
    import hashlib
    from find_duplicities import sha256_file
    f = tmp_path / "data.bin"
    f.write_bytes(b"hello world" * 5000)  # spans several read chunks
    assert sha256_file(str(f)) == hashlib.sha256(f.read_bytes()).hexdigest()
    assert len(sha256_file(str(f))) == 64


def test_unload_ollama_model_posts_keep_alive_zero(monkeypatch):
    import requests
    import llm_client
    from llm_client import unload_ollama_model

    calls = []

    class _Resp:
        def raise_for_status(self):
            pass

    monkeypatch.setattr(llm_client, "OLLAMA_ENDPOINTS", ["http://ollama.test:11434"])
    monkeypatch.setattr(requests, "post", lambda url, **kw: calls.append((url, kw)) or _Resp())

    assert unload_ollama_model("gemma4:e4b") is True
    (url, kw), = calls
    assert url == "http://ollama.test:11434/api/generate"
    assert kw["json"] == {"model": "gemma4:e4b", "keep_alive": 0}


def test_unload_ollama_model_returns_false_on_error(monkeypatch):
    import requests
    import llm_client
    from llm_client import unload_ollama_model

    def _boom(url, **kw):
        raise requests.exceptions.ConnectionError("down")

    monkeypatch.setattr(llm_client, "OLLAMA_ENDPOINTS", ["http://ollama.test:11434"])
    monkeypatch.setattr(requests, "post", _boom)
    assert unload_ollama_model("gemma4:e4b") is False


def test_version_flag_prints_version(capsys):
    import pytest
    import sys
    import interface
    from version import __version__
    sys.argv = ["interface.py", "--version"]
    with pytest.raises(SystemExit) as e:
        interface.main()
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"interface.py {__version__}"


def test_code_info_reports_https_url_and_commit():
    from main import _code_info
    info = _code_info()
    assert info['code_url'].startswith('https://github.com/') and info['code_url'].endswith('/pii-checker')
    assert len(info['code_commit']) >= 7


def test_save_results_writes_metadata_sheet(tmp_path):
    import pandas as pd
    from main import save_results
    out = tmp_path / "pii_checker_results.xlsx"
    save_results([{'file': 'a.csv', 'evaluation': 'not_pii'}], [], str(out),
                 metadata={'version': '9.9.9', 'started': '2026-01-01 00:00:00',
                           'package_name': 'pkg1', 'n_direct_pii': 2})
    sheets = pd.read_excel(out, sheet_name=None)
    assert list(sheets) == ['Overview', 'Results', 'Metadata']
    meta = dict(zip(sheets['Metadata']['key'], sheets['Metadata']['value']))
    assert meta['version'] == '9.9.9'
    overview = dict(zip(sheets['Overview']['Metric'], sheets['Overview']['Value']))
    assert overview['Package'] == 'pkg1'
    assert overview['Flagged: direct PII'] == 2
    assert 'Tool version' not in overview  # version lives in Metadata only
    assert overview['Run finished'] == 'not finished (partial results)'  # no 'ended' yet


def test_save_results_strip_details_writes_copy_without_values(tmp_path):
    import pandas as pd
    from main import save_results, nodetails_path
    out = tmp_path / "pii_checker_results.xlsx"
    rows = [{'file': 'a.csv', 'col_name': 'name', 'evaluation': 'direct_pii',
             'reasoning': 'names', 'tabulation': 'Jane Doe (1)'}]
    save_results(rows, [], str(out), metadata={'package_name': 'pkg1'}, strip_details=True)
    assert nodetails_path(str(out)) == str(tmp_path / "pii_checker_results-nodetails.xlsx")
    full = pd.read_excel(out, sheet_name='Results')
    stripped = pd.read_excel(nodetails_path(str(out)), sheet_name=None)
    assert full['tabulation'][0] == 'Jane Doe (1)'
    assert 'tabulation' not in stripped['Results'].columns
    assert stripped['Results']['evaluation'][0] == 'direct_pii'
    assert list(stripped) == ['Overview', 'Results', 'Metadata']
    assert rows[0]['tabulation'] == 'Jane Doe (1)'  # caller's rows untouched


def test_save_results_without_strip_details_writes_one_file(tmp_path):
    from main import save_results, nodetails_path
    out = tmp_path / "pii_checker_results.xlsx"
    save_results([{'file': 'a.csv', 'tabulation': 'x'}], [], str(out))
    assert out.exists() and not os.path.exists(nodetails_path(str(out)))


def test_pattern_checks_accept_integer_column_names():
    import pandas as pd
    from pii_patterns import evaluate_patterns, is_platform_id_candidate
    # 2-D MATLAB arrays / headerless files give integer column names; used to raise
    # AttributeError: 'int' object has no attribute 'lower'
    assert evaluate_patterns(pd.Series(['abc', 'def']), 1, 1)['floor_met'] is False
    assert is_platform_id_candidate(0, None) is False
    assert is_platform_id_candidate('WorkerId') is True


def test_gps_answer_parsing_ignores_punctuation_and_extra_words(monkeypatch):
    import pandas as pd
    import column_checker
    cases = {'yes': 'direct_pii', 'Yes!': 'direct_pii', 'No.': 'not_pii',
             "no, it's a score": 'not_pii', 'unclear': 'direct_pii', 'maybe': 'direct_pii'}
    for answer, expected in cases.items():
        monkeypatch.setattr(column_checker, '_call_llm_json',
                            lambda *a, answer=answer, **k: {'reasoning': 'r', 'looks_like_coordinate': answer})
        result = column_checker.check_column(pd.Series([45.4215, 40.7128]), 'c', 'c', 2, gps_candidate=True)
        assert result['evaluation'] == expected, answer


def test_count_results_skips_duplicates_and_counts_flags():
    from main import _count_results
    results = [
        {'evaluation': 'direct_pii', 'duplicate_of': ''},
        {'evaluation': 'direct_pii', 'duplicate_of': 'a.csv'},  # copied from a duplicate
        {'evaluation': 'internal_id', 'duplicate_of': ''},
        {'evaluation': 'not_pii', 'duplicate_of': ''},
    ]
    issues = [{'level': 'WARNING'}, {'level': 'ERROR'}, {'level': 'WARNING'}]
    c = _count_results(results, issues)
    assert c['n_columns_checked'] == 3
    assert c['n_direct_pii'] == 2 and c['n_internal_id'] == 1 and c['n_indirect'] == 0
    assert c['n_warnings'] == 2 and c['n_errors'] == 1


def test_llm_usage_accumulates_and_resets():
    import llm_client
    llm_client.reset_usage()
    llm_client._record_usage(prompt_tokens=10, completion_tokens=5, seconds=1.5)
    llm_client._record_usage(prompt_tokens=20, completion_tokens=1, seconds=0.5)
    u = llm_client.get_usage()
    assert u == {'llm_calls': 2, 'llm_prompt_tokens': 30, 'llm_completion_tokens': 6, 'llm_time_s': 2.0}
    llm_client.reset_usage()
    assert llm_client.get_usage()['llm_calls'] == 0


def test_http_client_request_logs_are_silenced():
    # one "HTTP Request: ... 200 OK" INFO line per LLM call floods the pipeline log
    import logging
    import main  # noqa: F401  (sets the levels at import)
    for name in ("httpx", "httpx2", "httpcore2", "openai"):
        assert not logging.getLogger(name).isEnabledFor(logging.INFO), name


@pytest.fixture(autouse=False)
def _restore_llm_client():
    yield
    import importlib
    import llm_client
    importlib.reload(llm_client)   # back to the real environment for later tests


def _reload_llm_client(monkeypatch, **env):
    """Re-imports llm_client with exactly these thinking-related variables set,
    ignoring any local config.env."""
    import importlib
    import llm_client
    for key in ('LLM_THINK', 'OLLAMA_THINK', 'OPENAI_BASE_URL'):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    real_exists = os.path.exists
    monkeypatch.setattr(os.path, 'exists',
                        lambda p: False if str(p).endswith('config.env') else real_exists(p))
    module = importlib.reload(llm_client)
    monkeypatch.setattr(os.path, 'exists', real_exists)
    return module


def test_think_defaults_off(_restore_llm_client, monkeypatch):
    lc = _reload_llm_client(monkeypatch, OPENAI_BASE_URL='http://localhost:11434/v1')
    assert lc.think_setting('ollama') is False
    assert lc.think_setting('openai') is False
    assert lc._openai_think_kwargs() == {
        'extra_body': {'chat_template_kwargs': {'enable_thinking': False}}}


def test_think_not_sent_to_openai_own_api_unless_set(_restore_llm_client, monkeypatch):
    lc = _reload_llm_client(monkeypatch)
    assert lc.think_setting('openai') is None
    assert lc._openai_think_kwargs() == {}
    lc = _reload_llm_client(monkeypatch, LLM_THINK='true')
    assert lc._openai_think_kwargs()['extra_body']['chat_template_kwargs']['enable_thinking'] is True


def test_llm_think_overrides_ollama_think(_restore_llm_client, monkeypatch):
    lc = _reload_llm_client(monkeypatch, OLLAMA_THINK='false', LLM_THINK='true')
    assert lc.think_setting('ollama') is True
    lc = _reload_llm_client(monkeypatch, OLLAMA_THINK='true')
    assert lc.think_setting('ollama') is True          # legacy setting still honoured
    lc = _reload_llm_client(monkeypatch, LLM_THINK='', OPENAI_BASE_URL='http://x/v1')
    assert lc.think_setting('openai') is None           # empty: leave it to the server
    assert lc.think_setting('ollama') is None


def test_call_openai_sends_think_setting(_restore_llm_client, monkeypatch):
    import sys, types
    lc = _reload_llm_client(monkeypatch, OPENAI_BASE_URL='http://x/v1', LLM_THINK='true')
    seen = {}

    class _Completions:
        def create(self, **kwargs):
            seen.update(kwargs)
            msg = types.SimpleNamespace(content='{"evaluation": "not_pii"}')
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=None)

    class _Client:
        def __init__(self, *a, **k):
            self.chat = types.SimpleNamespace(completions=_Completions())

    monkeypatch.setitem(sys.modules, 'openai', types.SimpleNamespace(OpenAI=_Client))
    assert 'not_pii' in lc._call_openai('prompt', 'm')
    assert seen['extra_body'] == {'chat_template_kwargs': {'enable_thinking': True}}
    assert lc.check_openai_works('m')


def _run_small_package(tmp_path, monkeypatch, caplog, **kwargs):
    import logging, re
    import main
    pkg = tmp_path / 'pkg'
    pkg.mkdir()
    (pkg / 'a.csv').write_text('code,city\n' + ''.join(f'{10000 + i},Town{i % 40}\n' for i in range(200)))
    monkeypatch.setattr(main, 'check_column',
                        lambda *a, **k: {'evaluation': 'not_pii', 'reasoning': 'r', 'tabulation': ''})
    (tmp_path / 'tmp').mkdir()
    with caplog.at_level(logging.INFO, logger='main'):
        main.run_package(str(pkg), str(tmp_path / 'out.xlsx'), temp_base=str(tmp_path / 'tmp'), **kwargs)
    return [r.getMessage() for r in caplog.records if r.name == 'main']


def test_progress_lines_have_timestamps_and_speed(tmp_path, monkeypatch, caplog):
    import re
    lines = _run_small_package(tmp_path, monkeypatch, caplog)
    processing = [l for l in lines if 'Processing:' in l]
    assert processing and all(re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d Processing: ', l) for l in processing)
    finished = [l for l in lines if 'Finished: a.csv' in l]
    assert len(finished) == 1
    assert re.search(r'Finished: a\.csv — 2 columns in .* \(.* s per column\)$', finished[0])
    so_far = [l for l in lines if 'Package so far:' in l]
    assert len(so_far) == 1
    assert re.search(r'\d\d:\d\d:\d\d Package so far: 2 columns in .* s per column\)$', so_far[0])


def test_no_progress_keeps_plain_lines(tmp_path, monkeypatch, caplog):
    lines = _run_small_package(tmp_path, monkeypatch, caplog, show_progress=False)
    assert any(l.startswith('Processing: a.csv') for l in lines)
    assert not any('Finished: ' in l or 'Package so far' in l for l in lines)


def test_fmt_duration():
    from main import _fmt_duration
    assert _fmt_duration(12.34) == '12.3 s'
    assert _fmt_duration(185) == '3 min 05 s'
    assert _fmt_duration(3720) == '1 h 02 min'


def test_prompt_puts_fixed_instructions_first_without_padding():
    import pandas as pd
    import column_checker
    s1 = pd.Series([f"Person {i}" for i in range(80)], name='a')
    s2 = pd.Series([12345678 + i for i in range(30)], name='b')
    p1 = column_checker._build_prompt(s1, 'a', 'name', 80, 'x.dta')
    p2 = column_checker._build_prompt(s2, 'b', 'id', 30, 'y.csv')
    # identical prefix across columns, so servers can cache it
    assert p1.startswith(column_checker._PROMPT_INSTRUCTIONS)
    assert p2.startswith(column_checker._PROMPT_INSTRUCTIONS)
    assert p1.index('Column name  : a') > len(column_checker._PROMPT_INSTRUCTIONS)
    assert '  12345678 | 1 (3.3%)' in p2
    assert '    ' not in p2.split('Value tabulation')[1]   # no alignment padding


def test_prompt_and_saved_tabulation_use_the_same_sample(monkeypatch):
    import pandas as pd
    import column_checker
    seen = {}
    def fake_call(prompt, *a, **k):
        seen['prompt'] = prompt
        return {'reasoning': 'r', 'evaluation': 'not_pii'}
    monkeypatch.setattr(column_checker, '_call_llm_json', fake_call)
    s = pd.Series([f"value number {i}" for i in range(500)], name='c')  # > MAX_UNIQUE_FULL: random sample
    result = column_checker.check_column(s, 'c', 'c', 500)
    assert seen['prompt'].endswith(result['tabulation'])


# --- safe pickle reader ------------------------------------------------------

def _sample_pickle_objects():
    import datetime, decimal, zoneinfo
    import numpy as np
    import pandas as pd
    n = 6
    df = pd.DataFrame({
        'i': np.arange(n), 'f': np.linspace(0, 1, n), 'b': [True, False] * 3, 's': list('abcdef'),
        'obj': [1, 'x', None, 2.5, (1, 2), [3]], 'cat': pd.Categorical(list('xyxyzz')),
        'dt': pd.date_range('2024-01-01', periods=n), 'dttz': pd.date_range('2024-01-01', periods=n, tz='UTC'),
        'dtzi': pd.date_range('2024-01-01', periods=n, tz=zoneinfo.ZoneInfo('America/New_York')),
        'td': pd.to_timedelta(np.arange(n), unit='h'), 'I64': pd.array([1, None, 3, 4, 5, 6], dtype='Int64'),
        'str': pd.array(list('abcdef'), dtype='string'), 'boolean': pd.array([True, None] * 3, dtype='boolean'),
        'F64': pd.array([1.5, None] * 3, dtype='Float64'), 'per': pd.period_range('2024-01', periods=n, freq='M'),
        'intv': pd.interval_range(0, n), 'u8': np.arange(n, dtype='uint8'), 'c': np.arange(n) + 1j,
        'pydt': [datetime.date(2024, 1, i + 1) for i in range(n)], 'dec': [decimal.Decimal('1.5')] * n,
        'scal': pd.Series([pd.Timestamp('2024-01-01'), pd.NaT, pd.Timedelta('1h'), pd.Period('2024-01', 'M'),
                           np.datetime64('2024-01-01'), b'bytes'], dtype=object),
    })
    return {
        'df': df, 'series': df['s'], 'multiindex': df.set_index(['s', 'i']), 'dtindex': df.set_index('dt'),
        'tdindex': pd.DataFrame({'x': range(3)}, index=pd.timedelta_range('1h', periods=3)),
        'pindex': pd.DataFrame({'x': range(3)}, index=pd.period_range('2024', periods=3, freq='Y')),
        'cindex': pd.DataFrame({'x': range(3)}, index=pd.CategoricalIndex(list('aab'))),
        'iindex': pd.DataFrame({'x': range(3)}, index=pd.interval_range(0, 3)),
        'colmulti': pd.DataFrame(np.ones((2, 2)), columns=pd.MultiIndex.from_tuples([('a', 1), ('b', 2)])),
        'sparse': pd.DataFrame({'sp': pd.arrays.SparseArray([0, 0, 1])}),
        'dict': {'a': df, 'b': df[['i']]},
    }


def test_safe_pickle_reads_pandas_objects_in_every_protocol():
    import pickle
    import pandas as pd
    import safe_pickle
    for name, obj in _sample_pickle_objects().items():
        for proto in range(0, pickle.HIGHEST_PROTOCOL + 1):
            back = safe_pickle.loads(pickle.dumps(obj, protocol=proto))
            if isinstance(obj, dict):
                for k in obj:
                    pd.testing.assert_frame_equal(back[k], obj[k])
            elif isinstance(obj, pd.Series):
                pd.testing.assert_series_equal(back, obj)
            else:
                pd.testing.assert_frame_equal(back, obj)


class _Evil:
    """Pickles to a call of func(*args) when loaded."""
    def __init__(self, func, args):
        self.func, self.args = func, args

    def __reduce__(self):
        return self.func, self.args


def test_safe_pickle_refuses_code_execution(tmp_path):
    import builtins, codecs, os, pickle, subprocess, sys
    import numpy as np
    import pandas as pd
    import pytest
    import safe_pickle
    marker = tmp_path / 'ran'
    attacks = [
        _Evil(os.system, (f'touch {marker}',)),
        _Evil(subprocess.call, (['touch', str(marker)],)),
        _Evil(builtins.eval, (f"open({str(marker)!r}, 'w')",)),
        _Evil(builtins.exec, (f"open({str(marker)!r}, 'w')",)),
        _Evil(pd.read_pickle, (str(tmp_path / 'other.pkl'),)),     # in pandas, but not allowed
        _Evil(pd.read_csv, ('/etc/passwd',)),
        _Evil(np.load, (str(tmp_path / 'other.npy'),)),
        _Evil(builtins.getattr, (_Evil(__import__, ('os',)), 'system')),  # getattr on anything but ZoneInfo
        _Evil(builtins.getattr, (pd.DataFrame, 'to_pickle')),
        _Evil(codecs.encode, ('x', 'rot13')),                     # only latin1 is used by pickle
        pd.DataFrame({'x': [_Evil(os.system, (f'touch {marker}',))]}, dtype=object),  # hidden in a cell
    ]
    for attack in attacks:
        data = pickle.dumps(attack, protocol=2)
        with pytest.raises(safe_pickle.UnsafePickleError):
            safe_pickle.loads(data)
    # a hand-written pickle for a dotted name reaching a method, and a module whose import has side effects
    for module, name in (('pandas', 'DataFrame.to_csv'), ('antigravity', 'x'), ('os', 'system')):
        data = b'\x80\x04\x95' + b'\x00' * 8 + pickle.SHORT_BINUNICODE + bytes([len(module)]) + module.encode() \
            + pickle.SHORT_BINUNICODE + bytes([len(name)]) + name.encode() + pickle.STACK_GLOBAL + pickle.STOP
        with pytest.raises(safe_pickle.UnsafePickleError):
            safe_pickle.loads(data)
    assert 'antigravity' not in sys.modules      # refused before it was imported
    assert not marker.exists()


def test_loader_reads_pickles_into_plain_tables(tmp_path):
    import bz2, os, pickle
    import pandas as pd
    from loader import load_data
    df = pd.DataFrame({'respondent': [101, 102], 'name': ['A B', 'C D']}).set_index('respondent')
    df.to_pickle(tmp_path / 'a.pkl')
    out = load_data(str(tmp_path / 'a.pkl'))
    assert len(out) == 1 and list(out[0][2].columns) == ['respondent', 'name']   # index kept as a column
    with bz2.open(tmp_path / 'b.pickle.bz2', 'wb') as f:
        pickle.dump({'main': df.reset_index(), 'extra': df['name']}, f)
    out = load_data(str(tmp_path / 'b.pickle.bz2'))
    assert [t[1] for t in out] == ['main', 'extra'] and out[0][4] == 2
    pd.to_pickle([1, 2, 3], tmp_path / 'c.pkl')
    assert load_data(str(tmp_path / 'c.pkl')) == 'unsupported'
    marker = tmp_path / 'ran'
    with open(tmp_path / 'd.pkl', 'wb') as f:
        pickle.dump(_Evil(os.system, (f'touch {marker}',)), f)
    assert load_data(str(tmp_path / 'd.pkl')) == 'unsupported'
    assert not marker.exists()


def test_long_file_steps_report_start_and_end(tmp_path, monkeypatch, caplog):
    import re
    import main
    monkeypatch.setattr(main, 'LOG_LOAD_MIN_BYTES', 0)
    lines = _run_small_package(tmp_path, monkeypatch, caplog)
    order = [next(i for i, l in enumerate(lines) if f'{word}: a.csv' in l)
             for word in ('Loading', 'Loaded', 'Inspecting', 'Inspected', 'Processing')]
    assert order == sorted(order)
    ts = r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d '
    assert any(re.match(ts + r'Loaded: a\.csv — 200 rows × 2 columns in .* s$', l) for l in lines)
    assert any(re.match(ts + r'Inspected: a\.csv — \d+ of 2 columns are candidates, in .* s$', l)
               for l in lines)


def test_small_file_steps_stay_quiet(tmp_path, monkeypatch, caplog):
    lines = _run_small_package(tmp_path, monkeypatch, caplog)
    assert not any(w in l for l in lines for w in ('Loading:', 'Loaded:', 'Inspecting:', 'Inspected:'))


def test_no_progress_hides_file_step_lines(tmp_path, monkeypatch, caplog):
    import main
    monkeypatch.setattr(main, 'LOG_LOAD_MIN_BYTES', 0)
    monkeypatch.setattr(main, 'LOG_INSPECT_MIN_CELLS', 0)
    lines = _run_small_package(tmp_path, monkeypatch, caplog, show_progress=False)
    assert not any(w in l for l in lines for w in ('Loading:', 'Loaded:', 'Inspecting:', 'Inspected:'))


def test_large_dta_read_in_parallel_matches_single_process(tmp_path, monkeypatch):
    import pandas as pd
    import pyreadstat
    import loader
    df = pd.DataFrame({'treat': [0, 1, 2] * 400, 'x': [0.5, 1.25, 3.0] * 400,
                       'name': [f"Person {i}" for i in range(1200)]})
    path = tmp_path / 'wide.dta'
    pyreadstat.write_dta(df, str(path), variable_value_labels={'treat': {0: 'control', 1: 'T1', 2: 'T2'}})
    single = loader.load_data(str(path))[0][2]
    monkeypatch.setattr(loader, 'DTA_MULTIPROCESS_MIN_BYTES', 0)   # force the parallel path
    calls = []
    real = pyreadstat.read_file_multiprocessing
    monkeypatch.setattr(pyreadstat, 'read_file_multiprocessing',
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    parallel = loader.load_data(str(path))[0][2]
    assert calls and parallel.equals(single)
    assert list(single['treat'][:3]) == ['control', 'T1', 'T2']
    assert len(loader.load_data(str(path), max_rows=10)[0][2]) == 10   # row limit: one process


def test_parallel_dta_read_falls_back_to_one_process(tmp_path, monkeypatch):
    import pandas as pd
    import pyreadstat
    import loader
    path = tmp_path / 'small.dta'
    pyreadstat.write_dta(pd.DataFrame({'a': [1, 2, 3]}), str(path))
    monkeypatch.setattr(loader, 'DTA_MULTIPROCESS_MIN_BYTES', 0)
    def boom(*a, **k):
        raise RuntimeError("pool broke")
    monkeypatch.setattr(pyreadstat, 'read_file_multiprocessing', boom)
    assert list(loader.load_data(str(path))[0][2]['a']) == [1, 2, 3]


def test_max_decimals_counts_distinct_values():
    import pandas as pd
    import column_filter
    assert column_filter._max_decimals(pd.Series([1.0, 2.0] * 1000)) == 0
    assert column_filter._max_decimals(pd.Series([0.5, 12.34567, 0.5, 3.0])) == 5
    assert column_filter._max_decimals(pd.Series([7.25] * 5000 + [7.123])) == 3


def test_safe_pickle_cannot_modify_shared_classes_or_functions():
    # BUILD on a class or function would change pandas for every later file
    import pickle
    import pandas as pd
    import pytest
    import safe_pickle

    def build(module, name, state_key):
        return (pickle.PROTO + b'\x02' + pickle.GLOBAL + f"{module}\n{name}\n".encode() + pickle.NONE
                + pickle.EMPTY_DICT + pickle.BINUNICODE + len(state_key).to_bytes(4, 'little') + state_key.encode()
                + pickle.NONE + pickle.SETITEM + pickle.TUPLE2 + pickle.BUILD + pickle.STOP)
    before_iter = pd.Index.__iter__
    for module, name, key in (('pandas', 'Index', '__iter__'), ('pandas', 'DataFrame', 'columns'),
                              ('pandas.core.indexes.base', '_new_Index', '__defaults__'),
                              ('pandas', 'NA', 'x'), ('datetime', 'date', 'today')):
        with pytest.raises(safe_pickle.UnsafePickleError):
            safe_pickle.loads(build(module, name, key))
    assert pd.Index.__iter__ is before_iter
    assert list(pd.DataFrame({'a': [1]}).columns) == ['a']


def test_safe_pickle_refuses_dotted_names_without_importing():
    # run in a fresh interpreter, so sys.modules shows exactly what the load imported
    import subprocess, sys, os
    code = r'''
import pickle, sys, safe_pickle
before = set(sys.modules)
for module, name in (('numpy', 'testing.TestCase'), ('numpy', 'testing'), ('pandas', 'DataFrame.to_csv')):
    m, n = module.encode(), name.encode()
    data = (pickle.PROTO + b'\x04' + pickle.SHORT_BINUNICODE + bytes([len(m)]) + m
            + pickle.SHORT_BINUNICODE + bytes([len(n)]) + n + pickle.STACK_GLOBAL + pickle.STOP)
    try:
        safe_pickle.loads(data)
        print('LOADED', module, name)
    except safe_pickle.UnsafePickleError:
        pass
print(sorted(m for m in set(sys.modules) - before if m.startswith(('numpy.testing', 'unittest'))))
'''
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.abspath(__file__)))
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == '[]', out.stdout


def test_flatten_pickled_frame_name_clashes():
    import pandas as pd
    from loader import _flatten_pickled_frame
    a = pd.DataFrame({'name': ['x', 'y'], 'v': [1, 2]}, index=pd.Index(['p', 'q'], name='name'))
    assert list(_flatten_pickled_frame(a).columns) == ['name', 'name.1', 'v']
    b = pd.DataFrame([[1, 2, 3]], columns=['a', 'a.1', 'a'])
    assert list(_flatten_pickled_frame(b).columns) == ['a', 'a.1', 'a.2']


def test_safe_pickle_cannot_modify_shared_objects_returned_by_constructors():
    # allowed constructors can return process-wide singletons (pd.NaT, cached time
    # zones, builtin dtypes); BUILD must not change them
    import pickle
    import pandas as pd
    import pytest
    import safe_pickle
    P = pickle

    def s(x):
        b = x.encode()
        return P.BINUNICODE + len(b).to_bytes(4, 'little') + b

    def reduce_then_build(module, name, args):
        return (P.PROTO + b'\x02' + P.GLOBAL + f"{module}\n{name}\n".encode() + args + P.REDUCE
                + P.EMPTY_DICT + s('marker') + s('POISONED') + P.SETITEM + P.BUILD + P.STOP)
    cases = [
        ('pandas._libs.tslibs.nattype', '_nat_unpickle', P.EMPTY_TUPLE),
        ('dateutil.tz.tz', 'tzutc', P.EMPTY_TUPLE),
        ('dateutil.tz.tz', 'tzoffset', P.MARK + s('X') + P.BININT + (3600).to_bytes(4, 'little') + P.TUPLE),
        ('numpy', 'dtype', P.MARK + s('f8') + P.NEWFALSE + P.NEWFALSE + P.TUPLE),   # copy=False: the shared dtype
        ('copyreg', '_reconstructor', P.MARK + P.GLOBAL + b'pandas\nDataFrame\n' + P.GLOBAL + b'pandas\nDataFrame\n'
         + P.NONE + P.TUPLE),                                                       # base not object
    ]
    for module, name, args in cases:
        with pytest.raises(safe_pickle.UnsafePickleError):
            safe_pickle.loads(reduce_then_build(module, name, args))
    assert not hasattr(pd.NaT, 'marker')
    from dateutil.tz import tzoffset, tzutc
    assert not hasattr(tzutc(), 'marker') and not hasattr(tzoffset('X', 3600), 'marker')
