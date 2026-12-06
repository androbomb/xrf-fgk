"""UI-independent worker boundary. The caller validates file uploads and owns job storage."""
from xrf_fgk import analyze_cube, save_analysis


def run_analysis_job(cube, *, output_path, source_metadata, parameters, mask=None, energy=None):
    """Use a fresh per-session path; do not pass an untrusted upload name as this path."""
    result = analyze_cube(cube, mask=mask, energy=energy, **parameters)
    save_analysis(result, output_path, metadata=source_metadata)
    return result
