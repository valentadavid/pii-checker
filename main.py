# main.py
# Main orchestrator for PII detection in replication packages. A library,
# invoked via interface.py — no __main__ entry point here.
#
# Two entry points:
#   1. Single package: run_package(folder_path, output_path)
#   2. Batch:          run_folder(folder_path) — auto-discovers package
#                      subfolders and maintains a resumable overview/status
#                      file (pii_checker_overview.xlsx) in that folder
#
# Pipeline per package (run_package):
#   0. Record archive info (SHA-256, size) before unzipping
#   1. Unzip any archive files in the folder
#   2. Clean junk files
#   3. Build file list and find duplicates
#   4. First pass — process primary files only
#   5. Second pass — copy results for duplicate files
#   6. Save results to both package folder and central folder

import os
import sys
import logging
import importlib.util

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s",
    stream=sys.stdout
)
logger = logging.getLogger(__name__)

# Core packages required for this project to run at all — kept in sync with requirements.txt.
_REQUIRED_PACKAGES = [
    "pandas", "numpy", "chardet", "pyreadstat", "pyreadr",
    "openpyxl", "xlrd", "odf", "rdata", "scipy", "requests", "py7zr", "global_land_mask",
]


def _check_core_packages():
    """Checks requirements.txt packages are installed before importing modules that need them."""
    missing = [pkg for pkg in _REQUIRED_PACKAGES if importlib.util.find_spec(pkg) is None]
    if missing:
        logger.error(
            "Missing required packages — install with:  pip install -r requirements.txt\n  Missing: %s",
            ", ".join(missing)
        )
        sys.exit(1)


_check_core_packages()

import shutil
import tempfile
import datetime
import time
import pandas as pd
from loader import load_data
from column_filter import is_candidate_column, find_gps_candidates
from column_checker import check_column, sanitize_for_excel
from unzip_package import unzip_folder, _get_handler
from find_duplicities import find_duplicities, sha256_file
from version import __version__
from clean_package import clean_folder
from llm_client import DEFAULT_PROVIDER, DEFAULT_MODEL, OLLAMA_ENDPOINTS, reset_usage, get_usage, get_ollama_model_memory, think_setting
import platform


# --- Issue collector — captures all warnings and errors from all modules ---
class IssueCollector(logging.Handler):
    def __init__(self):
        super().__init__()
        self.issues = []

    def emit(self, record):
        if record.levelno >= logging.WARNING:
            self.issues.append({
                'level'  : record.levelname,
                'message': record.getMessage(),
            })


def _check_dependencies(provider=None, model=None):
    """Checks the given LLM provider/model is actually usable before any processing
    begins (core packages are checked at import time). Defaults to the configured
    LLM_PROVIDER/LLM_MODEL if not given — but always pass the exact provider/model
    that will actually be used for the real run; validating a different one than
    what's actually invoked gives false confidence."""
    from llm_client import (
        check_ollama_reachable, check_model_available, check_model_works,
        check_anthropic_ready, check_openai_ready, check_openai_works, OLLAMA_ENDPOINTS,
    )
    provider = provider or DEFAULT_PROVIDER
    model = model or DEFAULT_MODEL

    if provider == 'ollama':
        if not check_ollama_reachable():
            logger.error("Could not reach Ollama — check OLLAMA_ENDPOINTS/OLLAMA_API_KEY and try again")
            sys.exit(1)

        if not check_model_available(model):
            logger.error("Model '%s' is not available on Ollama — check LLM_MODEL and try again", model)
            sys.exit(1)

        if not check_model_works(model):
            logger.error("Model '%s' failed a test call — check Ollama logs and try again", model)
            sys.exit(1)

        logger.info("Ollama is reachable at %s with model '%s' (verified working)", OLLAMA_ENDPOINTS[0], model)

    elif provider == 'anthropic':
        if not check_anthropic_ready():
            sys.exit(1)
        logger.info("Anthropic provider ready (model '%s')", model)

    elif provider == 'openai':
        if not check_openai_ready():
            sys.exit(1)
        if not check_openai_works(model):
            logger.error("Model '%s' failed a test call — check OPENAI_BASE_URL, LLM_MODEL and LLM_THINK", model)
            sys.exit(1)
        logger.info("OpenAI provider ready (model '%s', verified working)", model)

    else:
        logger.error("Unknown LLM_PROVIDER '%s' — expected ollama, anthropic, or openai", provider)
        sys.exit(1)

# HTTP client libraries log every request at INFO ("HTTP Request: POST ... 200 OK"),
# one line per LLM call. Recent openai/anthropic packages use the httpx2/httpcore2
# fork, which logs under its own names.
for _name in ("anthropic", "openai", "httpx", "httpcore", "httpx2", "httpcore2", "urllib3", "requests"):
    logging.getLogger(_name).setLevel(logging.WARNING)

issue_collector = IssueCollector()
logging.getLogger().addHandler(issue_collector)


# --- Throughput tracker — counts columns sent through check_column, bucketed by minute ---
class ThroughputTracker:
    def __init__(self, output_path):
        self.output_path = output_path
        self.counts = {}
        self._current_minute = None

    def record(self, n=1):
        now_minute = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
        self.counts[now_minute] = self.counts.get(now_minute, 0) + n
        if now_minute != self._current_minute:
            self._current_minute = now_minute
            self.flush()

    def flush(self):
        rows = [{'minute': m, 'columns_processed': c} for m, c in sorted(self.counts.items())]
        rows.append({'minute': 'TOTAL', 'columns_processed': sum(self.counts.values())})
        try:
            pd.DataFrame(rows).to_excel(self.output_path, sheet_name='Throughput', index=False)
        except PermissionError:
            logger.warning("Could not write throughput log (file open?) — will retry on next update")


def _get_archive_info(folder_path) -> dict:
    """Records SHA-256 and size of top-level archive files before extraction."""
    archives = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if os.path.isfile(os.path.join(folder_path, f))
        and _get_handler(f) is not None
        and not f.startswith('._')
    ]

    names, sizes, digests = [], [], []
    for path in archives:
        name = os.path.basename(path)
        logger.info("Hashing archive: %s", name)
        names.append(name)
        sizes.append(round(os.path.getsize(path) / 1024 / 1024, 2))
        digests.append(sha256_file(path))

    return {
        'archive_files'    : '; '.join(names),
        'archive_sizes_mb' : '; '.join(str(s) for s in sizes),
        'archive_sha256s'  : '; '.join(digests),
    }


def _code_info() -> dict:
    """Returns the git remote URL (normalised to https) and current commit of
    this checkout, so a results file records which code produced it. Fields are
    empty when the code is not a git checkout or git is unavailable."""
    import subprocess
    code_dir = os.path.dirname(os.path.abspath(__file__))

    def _git(*args):
        try:
            return subprocess.run(['git', *args], cwd=code_dir, capture_output=True,
                                  text=True, timeout=5, check=True).stdout.strip()
        except (subprocess.SubprocessError, FileNotFoundError):
            return ''

    url = _git('config', '--get', 'remote.origin.url')
    if url.startswith('git@'):                      # git@host:owner/repo.git -> https://host/owner/repo
        url = 'https://' + url[4:].replace(':', '/', 1)
    if url.endswith('.git'):
        url = url[:-4]

    commit = _git('rev-parse', '--short', 'HEAD')
    if commit and _git('status', '--porcelain'):
        commit += '+dirty'

    return {'code_url': url, 'code_commit': commit}


def _count_results(results, issues) -> dict:
    """Result counts shared by the Metadata/Overview sheets and the run_package() summary."""
    return {
        'n_columns_checked': sum(1 for r in results if r.get('duplicate_of') == ''),
        'n_direct_pii'     : sum(1 for r in results if r.get('evaluation') == 'direct_pii'),
        'n_indirect'       : sum(1 for r in results if r.get('evaluation') == 'possible_indirect'),
        'n_internal_id'    : sum(1 for r in results if r.get('evaluation') == 'internal_id'),
        'n_warnings'       : sum(1 for i in issues if i['level'] == 'WARNING'),
        'n_errors'         : sum(1 for i in issues if i['level'] == 'ERROR'),
    }


# Overview sheet: a short, readable selection of the metadata for reviewers (first tab).
# The Metadata sheet (last tab) holds everything, including these, under the raw keys.
_OVERVIEW_FIELDS = [
    ('package_name'      , 'Package'),
    ('n_files_total'     , 'Files found'),
    ('n_data_files'      , 'Data files loaded'),
    ('n_columns_checked' , 'Columns checked'),
    ('n_direct_pii'      , 'Flagged: direct PII'),
    ('n_indirect'        , 'Flagged: possible indirect PII'),
    ('n_internal_id'     , 'Flagged: internal ID'),
    ('n_warnings'        , 'Warnings'),
    ('n_errors'          , 'Errors'),
    ('model'             , 'LLM model'),
    ('ended'             , 'Run finished'),
]


def _build_overview(metadata) -> pd.DataFrame:
    rows = [{'Metric': label, 'Value': metadata.get(key, '')} for key, label in _OVERVIEW_FIELDS]
    for row in rows:
        if row['Metric'] == 'Run finished' and not row['Value']:
            row['Value'] = 'not finished (partial results)'
    return pd.DataFrame(rows)


# columns of the Results sheet holding values observed in the data
_DETAIL_COLUMNS = ['tabulation']


def nodetails_path(output_path):
    """pii_checker_results.xlsx -> pii_checker_results-nodetails.xlsx"""
    stem, ext = os.path.splitext(output_path)
    return f"{stem}-nodetails{ext}"


def save_results(results, issues, output_path, metadata=None, strip_details=False):
    """Writes the results workbook. With strip_details, also writes a copy
    without the observed data values (see nodetails_path) that can be shared
    where the data themselves must not go."""
    _write_results(results, issues, output_path, metadata)
    if strip_details:
        stripped = [{k: v for k, v in r.items() if k not in _DETAIL_COLUMNS} for r in results]
        _write_results(stripped, issues, nodetails_path(output_path), metadata)


def _write_results(results, issues, output_path, metadata):
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        if metadata:
            _build_overview(metadata).to_excel(writer, sheet_name='Overview', index=False)
        if results:
            pd.DataFrame(results).to_excel(writer, sheet_name='Results', index=False)
        else:
            pd.DataFrame([{'message': 'No variables were evaluated'}]).to_excel(
                writer, sheet_name='Results', index=False)
        if issues:
            pd.DataFrame(issues).to_excel(writer, sheet_name='Issues', index=False)
        if metadata:
            pd.DataFrame({'key': list(metadata), 'value': list(metadata.values())}).to_excel(
                writer, sheet_name='Metadata', index=False)
    logger.info("Results saved to %s", output_path)


def _stamp(show_progress):
    """Timestamp prefix for progress lines, or '' when progress output is off."""
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S ') if show_progress else ''


def _fmt_duration(seconds):
    """1 h 02 min / 3 min 05 s / 12.3 s"""
    seconds = max(0.0, seconds)
    if seconds >= 3600:
        return f"{int(seconds // 3600)} h {int(seconds % 3600 // 60):02d} min"
    if seconds >= 60:
        return f"{int(seconds // 60)} min {int(seconds % 60):02d} s"
    return f"{seconds:.1f} s"


# Loading and inspecting (GPS pairs, candidate filter) a file log nothing until they end,
# which for a large file can take many minutes. Above these sizes, their start and end
# are reported, so a long silence in the log is explained.
LOG_LOAD_MIN_BYTES = 10 * 1024 * 1024
LOG_INSPECT_MIN_CELLS = 5_000_000


def _fmt_size(n_bytes):
    return f"{n_bytes / 1024 / 1024:.0f} MB" if n_bytes >= 1024 * 1024 else f"{n_bytes / 1024:.0f} KB"


def _speed_lines(rel_path, n_file, file_secs, n_total, total_secs):
    """After a file: how long its columns took, and the package's running average
    (two short lines rather than one long one)."""
    def _cols(n):
        return f"{n} column{'s' if n != 1 else ''}"
    return (f"Finished: {rel_path} — {_cols(n_file)} in {_fmt_duration(file_secs)} "
            f"({file_secs / n_file:.1f} s per column)",
            f"Package so far: {_cols(n_total)} in {_fmt_duration(total_secs)} "
            f"({total_secs / n_total:.1f} s per column)")


def run_package(folder_path, output_path, central_output_path=None, temp_base=None,
                provider=DEFAULT_PROVIDER, model=DEFAULT_MODEL, tracker=None, track_throughput=False,
                strip_details=False, show_progress=True):
    """
    Processes a single package folder without modifying it.
    Archives are extracted directly into a temp dir; non-archive files are copied there.
    Temp dir is deleted when done. Results saved to output_path / central_output_path.
    track_throughput: if True (and no tracker is passed in), logs columns/minute to an
                       Excel file next to output_path. Off by default.
    tracker: optional ThroughputTracker to log columns/minute into (used by run_folder to
             share one tracker across packages); overrides track_throughput.
    strip_details: if True, every save also writes a copy without the observed
                   values (pii_checker_results-nodetails.xlsx).
    show_progress: if True (the default), "Processing" lines start with a timestamp, and
                   after each file a line gives its columns, time and seconds per column,
                   with the running total for the package. Loading a file of
                   LOG_LOAD_MIN_BYTES or more, and inspecting a sheet of
                   LOG_INSPECT_MIN_CELLS or more, are reported when they start and end.
    Returns a summary dict with counts.
    """

    # --- Step 0: record archive info from original folder (read-only) ---
    issue_collector.issues.clear()
    archive_info = _get_archive_info(folder_path)

    if tracker is None and track_throughput:
        throughput_path = os.path.join(os.path.dirname(output_path) or '.', 'throughput_log.xlsx')
        tracker = ThroughputTracker(throughput_path)

    # --- Step 0: run metadata (written to the Metadata sheet of pii_checker_results.xlsx, and a
    # selection of it to the Overview sheet) ---
    reset_usage()
    started_at = datetime.datetime.now()
    metadata = {
        'package_name'   : os.path.basename(os.path.abspath(folder_path)),
        'package_path'   : os.path.abspath(folder_path),
        **archive_info,
        'version'        : __version__,
        **_code_info(),
        'python_version' : platform.python_version(),
        'provider'       : provider,
        'model'          : model,
        'ollama_endpoint': OLLAMA_ENDPOINTS[0] if provider == 'ollama' and OLLAMA_ENDPOINTS else '',
        'llm_think'      : {True: 'on', False: 'off', None: 'server default'}[think_setting(provider)],
        'started'        : started_at.strftime('%Y-%m-%d %H:%M:%S'),
        'ended'          : '',
        'duration_s'     : '',
    }
    n_columns_total = 0
    n_columns_candidate = 0

    def _update_metadata(files, n_data_files, n_duplicates, results):
        """Refreshes the counts — called before every save, so a partial-results save
        mid-run shows the numbers so far."""
        metadata.update({
            'n_files_total'      : len(files),
            'n_data_files'       : n_data_files,
            'n_duplicates'       : n_duplicates,
            # every file is a duplicate (results copied from its primary), a loaded data
            # file, or neither — the last group is never checked for PII
            'n_files_not_loaded' : len(files) - n_duplicates - n_data_files,
            'n_columns_total'    : n_columns_total,
            'n_columns_candidate': n_columns_candidate,
            **_count_results(results, issue_collector.issues),
        })

    def _finalize_metadata(files, n_data_files, n_duplicates, results):
        ended_at = datetime.datetime.now()
        metadata['ended'] = ended_at.strftime('%Y-%m-%d %H:%M:%S')
        metadata['duration_s'] = round((ended_at - started_at).total_seconds(), 1)
        _update_metadata(files, n_data_files, n_duplicates, results)
        metadata.update(get_usage())
        if provider == 'ollama':
            metadata.update(get_ollama_model_memory(model))

    # --- Step 1: set up temp working dir ---
    temp_dir = tempfile.mkdtemp(dir=temp_base)
    logger.info("Working in temp dir: %s", temp_dir)

    # paths that may live inside folder_path itself and must not be copied into
    # temp (temp_base can be a subfolder of folder_path, and copying it would
    # copy temp_dir into itself, recursing forever)
    _skip_abs = {os.path.abspath(output_path)}
    if central_output_path:
        _skip_abs.add(os.path.abspath(central_output_path))
    if temp_base:
        _skip_abs.add(os.path.abspath(temp_base))

    try:
        # --- Step 2: populate temp dir ---
        # Archives: extract directly into temp (no copy needed)
        # Everything else: copy into temp
        for item in os.listdir(folder_path):
            src = os.path.join(folder_path, item)
            if item.startswith('._') or '__MACOSX' in item:
                continue
            if os.path.abspath(src) in _skip_abs:
                continue
            handler = _get_handler(item)
            if os.path.isfile(src) and handler is not None:
                logger.info("Extracting to temp: %s", item)
                try:
                    handler(src, dest_base=temp_dir)
                except Exception as e:
                    logger.error("Failed to extract %s: %s", item, e)
            elif os.path.isdir(src):
                shutil.copytree(src, os.path.join(temp_dir, item))
            else:
                shutil.copy2(src, temp_dir)

        # --- Step 3: clean junk files ---
        clean_folder(temp_dir)

        # --- Step 4: unzip any nested archives ---
        unzip_folder(temp_dir)

        # --- Step 5: build file list ---
        files = [
            os.path.join(root, f)
            for root, _, filenames in os.walk(temp_dir)
            for f in filenames
            if not f.startswith('._') and '__MACOSX' not in root
        ]

        if not files:
            logger.error("No files found in %s", folder_path)
            return {**archive_info, 'n_files_total': 0}

        logger.info("Found %d file(s) in %s", len(files), folder_path)

        # --- Step 6: find duplicates ---
        dup_lookup = find_duplicities(files)
        n_duplicates = sum(1 for p, pri in dup_lookup.items() if p != pri)

        results = []
        primary_results = {}
        n_data_files = 0

        # --- Step 7: first pass — process primaries ---
        checking_secs = 0.0   # time spent checking columns, for the progress lines
        n_checked_so_far = 0
        for file_path in files:
            if dup_lookup.get(file_path) != file_path:
                continue
            file_start = time.monotonic()
            n_checked_file = 0

            rel_path = os.path.relpath(file_path, temp_dir)
            try:
                file_bytes = os.path.getsize(file_path)
            except OSError:
                file_bytes = 0
            report_load = show_progress and file_bytes >= LOG_LOAD_MIN_BYTES
            if report_load:
                logger.info("%sLoading: %s (%s)", _stamp(True), rel_path, _fmt_size(file_bytes))
            loaded = load_data(file_path)

            if not loaded or isinstance(loaded, str):
                if report_load:
                    logger.info("%sNot loaded: %s — %s", _stamp(True), rel_path,
                                _fmt_duration(time.monotonic() - file_start))
                continue
            if report_load:
                n_cols = sum(len(item[2].columns) for item in loaded)
                n_rows = sum(item[4] for item in loaded)
                logger.info("%sLoaded: %s — %d rows × %d columns in %s", _stamp(True), rel_path,
                            n_rows, n_cols, _fmt_duration(time.monotonic() - file_start))

            n_data_files += 1
            file_results = []

            for fp, sheet_name, df, labels, nrows in loaded:
                where = f"{rel_path} [{sheet_name}]" if sheet_name else rel_path
                inspect_start = time.monotonic()
                report_inspect = show_progress and (report_load or
                                                    df.size >= LOG_INSPECT_MIN_CELLS)
                if report_inspect:
                    logger.info("%sInspecting: %s — %d columns (GPS pairs, candidate filter)",
                                _stamp(True), where, len(df.columns))

                try:
                    gps_candidates = find_gps_candidates(df)
                except Exception as e:
                    logger.error("GPS pair check failed in %s: %s", rel_path, e)
                    gps_candidates = {}

                candidates = []
                n_columns_total += len(df.columns)
                for col in df.columns:
                    try:
                        label = labels.get(col, col) if labels else col
                        if col in gps_candidates:
                            candidates.append((col, label, gps_candidates[col], True))
                            continue
                        is_candidate, filter_reason = is_candidate_column(df[col], label=label)
                        if is_candidate:
                            candidates.append((col, label, filter_reason, False))
                    except Exception as e:
                        logger.error("Skipping column '%s' in %s — filter error: %s", col, rel_path, e)
                        label = labels.get(col, col) if labels else col
                        err_row = {
                            'file': rel_path, 'sheet': sheet_name or '—',
                            'col_name': col, 'label': sanitize_for_excel(str(label)), 'n_rows': nrows,
                            'filter_reason': 'error', 'evaluation': 'error',
                            'reasoning': f"Filter error: {e}", 'tabulation': '', 'duplicate_of': '',
                        }
                        file_results.append(err_row)
                        results.append(err_row)

                n_candidates = len(candidates)
                n_columns_candidate += n_candidates
                if report_inspect:
                    logger.info("%sInspected: %s — %d of %d columns are candidates, in %s",
                                _stamp(True), where, n_candidates, len(df.columns),
                                _fmt_duration(time.monotonic() - inspect_start))
                if n_candidates == 0:
                    continue

                logger.info("%sProcessing: %s — 0/%d candidate columns",
                            _stamp(show_progress), rel_path, n_candidates)

                for i, (col, label, filter_reason, is_gps) in enumerate(candidates):
                    try:
                        if i > 0 and i % 10 == 0:
                            logger.info("%sProcessing: %s — %d/%d",
                                        _stamp(show_progress), rel_path, i, n_candidates)

                        evaluation = check_column(df[col], col, label, nrows,
                                                  file_name=os.path.basename(file_path),
                                                  provider=provider, model=model,
                                                  test_mode=False, gps_candidate=is_gps)
                        result_row = {
                            'file'          : rel_path,
                            'sheet'         : sheet_name or '—',
                            'col_name'      : col,
                            'label'         : sanitize_for_excel(str(label)),
                            'n_rows'        : nrows,
                            'filter_reason' : filter_reason,
                            'evaluation'    : evaluation['evaluation'],
                            'reasoning'     : evaluation['reasoning'],
                            'tabulation'    : evaluation.get('tabulation', ''),
                            'duplicate_of'  : '',
                        }
                        file_results.append(result_row)
                        results.append(result_row)
                    except Exception as e:
                        logger.error("Skipping column '%s' in %s — evaluation error: %s", col, rel_path, e)
                        err_row = {
                            'file': rel_path, 'sheet': sheet_name or '—',
                            'col_name': col, 'label': sanitize_for_excel(str(label)), 'n_rows': nrows,
                            'filter_reason': filter_reason, 'evaluation': 'error',
                            'reasoning': f"Evaluation error: {e}", 'tabulation': '', 'duplicate_of': '',
                        }
                        file_results.append(err_row)
                        results.append(err_row)
                    finally:
                        n_checked_file += 1
                        if tracker:
                            tracker.record()

            primary_results[file_path] = file_results

            if show_progress and n_checked_file:
                file_secs = time.monotonic() - file_start
                checking_secs += file_secs
                n_checked_so_far += n_checked_file
                for line in _speed_lines(rel_path, n_checked_file, file_secs,
                                         n_checked_so_far, checking_secs):
                    logger.info("%s%s", _stamp(True), line)

            if results:
                _update_metadata(files, n_data_files, n_duplicates, results)
                save_results(results, issue_collector.issues, output_path, metadata=metadata,
                             strip_details=strip_details)

        # --- Step 8: second pass — copy results for duplicates ---
        for file_path in files:
            primary = dup_lookup.get(file_path)
            if primary == file_path:
                continue

            rel_path = os.path.relpath(file_path, temp_dir)
            rel_primary = os.path.relpath(primary, temp_dir)

            if primary in primary_results:
                logger.info("Copying results for duplicate: %s (same as %s)", rel_path, rel_primary)
                for result_row in primary_results[primary]:
                    dup_row = result_row.copy()
                    dup_row['file']         = rel_path
                    dup_row['duplicate_of'] = rel_primary
                    results.append(dup_row)

        # --- Step 9: final save ---
        _finalize_metadata(files, n_data_files, n_duplicates, results)
        save_results(results, issue_collector.issues, output_path, metadata=metadata,
                     strip_details=strip_details)
        if central_output_path:
            save_results(results, issue_collector.issues, central_output_path, metadata=metadata,
                         strip_details=strip_details)

        # --- build summary ---
        counts = _count_results(results, issue_collector.issues)
        summary = {
            **archive_info,
            'n_files_total' : len(files),
            'n_data_files'  : n_data_files,
            'n_duplicates'  : n_duplicates,
            'n_checked'     : counts['n_columns_checked'],
            'n_direct_pii'  : counts['n_direct_pii'],
            'n_indirect'    : counts['n_indirect'],
            'n_internal_id' : counts['n_internal_id'],
            'n_warnings'    : counts['n_warnings'],
            'n_errors'      : counts['n_errors'],
            'model'         : f"{provider}/{model}",
            'version'       : __version__,
            'run_date'      : datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
            'output_path'   : output_path,
        }

        logger.info("Done. Total candidate columns checked: %d", summary['n_checked'])
        return summary

    finally:
        if tracker:
            tracker.flush()
        if _rmtree_retrying(temp_dir):
            logger.info("Temp dir deleted: %s", temp_dir)


def _rmtree_retrying(path, attempts=5, delay=0.5):
    """
    Deletes path, retrying on PermissionError/OSError (e.g. Windows still
    holding a file handle open — antivirus scan, a just-closed workbook).
    A plain shutil.rmtree(ignore_errors=True) gives up silently on the first
    failure and leaves the temp dir behind; this retries briefly instead and
    logs a warning if it still can't be removed.
    """
    for attempt in range(1, attempts + 1):
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if attempt < attempts:
                time.sleep(delay)
            else:
                logger.warning("Could not fully delete temp dir %s after %d attempts — "
                                "it may still contain locked files", path, attempts)
                return False


def _list_packages(folder):
    """Direct subfolders of folder, excluding __MACOSX."""
    return [
        os.path.join(folder, name)
        for name in sorted(os.listdir(folder))
        if os.path.isdir(os.path.join(folder, name)) and name != '__MACOSX'
    ]


def _save_overview(df, primary_path, max_fallbacks=5):
    """
    Saves df to primary_path (always tried first, so a later save naturally
    migrates back once the file is no longer locked). If primary_path is
    locked (PermissionError — e.g. open in Excel), falls back to numbered
    sibling files (<primary>.working.xlsx, <primary>.working2.xlsx, ...)
    until one write succeeds — a batch's progress is never lost to a locked
    overview file, just possibly saved under a different path until it's
    freed up. Once any save succeeds, other stale working-fallback files are
    superseded by it and get cleaned up; one that can't be deleted (e.g.
    also still open) is left alone and retried on a later save.
    """
    base, ext = os.path.splitext(primary_path)
    candidates = [primary_path] + [
        f"{base}.working{'' if i == 1 else i}{ext}" for i in range(1, max_fallbacks + 1)
    ]

    saved_path = None
    for path in candidates:
        try:
            df.to_excel(path, index=False)
            saved_path = path
            break
        except PermissionError:
            continue

    if saved_path is None:
        logger.warning("Could not save overview to %s or any fallback (all locked?) — will retry on next save", primary_path)
        return

    if saved_path != primary_path:
        logger.warning("Overview file locked — saved progress to %s instead", saved_path)

    for path in candidates:
        if path == saved_path or not os.path.exists(path):
            continue
        try:
            os.remove(path)
        except OSError:
            pass  # still locked/in use — leave it, cleaned up on a later successful save


_OVERVIEW_SUMMARY_COLUMNS = [
    'archive_files', 'archive_sizes_mb', 'archive_sha256s',
    'n_files_total', 'n_data_files', 'n_duplicates', 'n_checked',
    'n_direct_pii', 'n_indirect', 'n_internal_id', 'n_warnings', 'n_errors',
    'model', 'version', 'run_date', 'output_path',
]
_OVERVIEW_COLUMNS = ['package_path', 'status', 'notes'] + _OVERVIEW_SUMMARY_COLUMNS


def run_folder(folder_path, provider=DEFAULT_PROVIDER, model=DEFAULT_MODEL,
                track_throughput=False, strip_details=False, show_progress=True):
    """
    Discovers all package subfolders in folder_path, processes any row
    currently 'pending' (including one just reset from 'running'), and
    maintains a resumable overview/status file at
    folder_path/pii_checker_overview.xlsx. 'done', 'skip', and the terminal
    error states below are left untouched unless a human resets them back
    to 'pending' manually.

    Status values:
      pending  - not yet processed (default for newly discovered folders,
                 and the value a human sets manually to force a re-run of
                 a package that already has another terminal status)
      running  - currently being processed; reset to 'pending' on the next
                 run if found in this state (crash recovery)
      done     - finished successfully
      skip     - human-set only, never assigned by this function; excluded
                 from processing same as 'done', left untouched by
                 reconciliation
      '.rar archive present — extract manually or change archive format'
      'error — no files found'
      'error'
                 - terminal error states

    Columns: package_path, status, notes, plus every key in run_package's
    returned summary dict (archive_files, archive_sizes_mb, archive_sha256s,
    n_files_total, n_data_files, n_duplicates, n_checked, n_direct_pii,
    n_indirect, n_internal_id, n_warnings, n_errors, model, version, run_date,
    output_path).

    'notes' is a free-text column, never written by this function — purely
    for a human to record why a package was marked 'skip'.
    """
    overview_path = os.path.join(folder_path, "pii_checker_overview.xlsx")
    discovered = _list_packages(folder_path)

    def _blank_row(package_path):
        row = {col: None for col in _OVERVIEW_COLUMNS}
        row['package_path'] = package_path
        row['status'] = 'pending'
        return row

    if not os.path.exists(overview_path):
        overview = pd.DataFrame([_blank_row(p) for p in discovered], columns=_OVERVIEW_COLUMNS)
    else:
        overview = pd.read_excel(overview_path)
        for col in _OVERVIEW_COLUMNS:
            if col not in overview.columns:
                overview[col] = None
        # keep any extra column a human added (e.g. their own 'priority' column) —
        # standard columns first in a stable order, anything else preserved after
        extra_cols = [c for c in overview.columns if c not in _OVERVIEW_COLUMNS]
        overview = overview[_OVERVIEW_COLUMNS + extra_cols]

        # crash recovery: a package left 'running' by an interrupted run gets retried
        overview.loc[overview['status'] == 'running', 'status'] = 'pending'

        existing_paths = set(overview['package_path'])
        new_rows = [_blank_row(p) for p in discovered if p not in existing_paths]
        if new_rows:
            overview = pd.concat([overview, pd.DataFrame(new_rows, columns=_OVERVIEW_COLUMNS)], ignore_index=True)

    # object dtype on every column: avoids a crash writing mixed types (str/int/float)
    # into a column that round-tripped through Excel as all-empty float64
    for col in _OVERVIEW_COLUMNS:
        overview[col] = overview[col].astype(object)

    _save_overview(overview, overview_path)

    n_pending = int((overview['status'] == 'pending').sum())
    n_done = int((overview['status'] == 'done').sum())
    n_skipped = int((overview['status'] == 'skip').sum())
    logger.info("Overview: %d pending, %d done, %d skipped", n_pending, n_done, n_skipped)

    tracker = None
    if track_throughput:
        tracker = ThroughputTracker(os.path.join(folder_path, 'throughput_log.xlsx'))
        logger.info("Throughput log: %s", tracker.output_path)

    pending_indices = overview.index[overview['status'] == 'pending'].tolist()
    n_pending_total = len(pending_indices)

    for i, idx in enumerate(pending_indices, start=1):
        package_path = overview.at[idx, 'package_path']
        name = os.path.basename(os.path.normpath(package_path))
        output_path = os.path.join(package_path, "pii_checker_results.xlsx")
        temp_base = os.path.join(package_path, "temp_pii_scan")
        os.makedirs(temp_base, exist_ok=True)

        overview.at[idx, 'status'] = 'running'
        _save_overview(overview, overview_path)

        logger.info("[%d/%d] Starting package: %s", i, n_pending_total, name)
        try:
            summary = run_package(package_path, output_path, temp_base=temp_base,
                                  provider=provider, model=model, tracker=tracker,
                                  strip_details=strip_details, show_progress=show_progress)

            if summary:
                for key, val in summary.items():
                    overview.at[idx, key] = val
                rar_files = [f for f in summary.get('archive_files', '').split('; ') if f.lower().endswith('.rar')]
                if rar_files:
                    overview.at[idx, 'status'] = '.rar archive present — extract manually or change archive format'
                elif summary.get('n_files_total', 0) == 0:
                    overview.at[idx, 'status'] = 'error — no files found'
                else:
                    overview.at[idx, 'status'] = 'done'
            else:
                overview.at[idx, 'status'] = 'error — no files found'

        except Exception as e:
            logger.error("Package failed: %s — %s", name, e, exc_info=True)
            overview.at[idx, 'status'] = 'error'

        finally:
            _rmtree_retrying(temp_base)  # run_package already cleans up its own subdir; this catches any leftovers
            logger.info("[%d/%d] Finished package: %s", i, n_pending_total, name)

        _save_overview(overview, overview_path)

    if tracker:
        tracker.flush()

