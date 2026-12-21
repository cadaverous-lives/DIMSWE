"""Import JAX for DIMSWE's learned components, in double precision, with a persistent compilation cache.

Firedrake works in float64, and the learned components differentiate their networks up to third
order, so JAX's default float32 is not acceptable (Firedrake's JaxOperator also warns about it).

Compiling the fused operator evaluations and weight pullbacks takes 0.1-0.5 s each, a large part
of the first gradient and Hessian-vector product of a run. JAX's persistent compilation cache
keeps the compiled executables on disk, so later runs with the same networks, meshes and rank
counts load them instead (and identical programs within one run are compiled once). It is
configured here (plans/jax-nn-plan.md section 10):

- ``DIMSWE_JAX_COMPILATION_CACHE`` unset or empty: the cache is in
  ``$XDG_CACHE_HOME/dimswe/jax`` (default ``~/.cache/dimswe/jax``);
- ``DIMSWE_JAX_COMPILATION_CACHE=<directory>``: the cache is in that directory;
- ``DIMSWE_JAX_COMPILATION_CACHE=0`` (or ``off``, ``false``, ``no``): no persistent cache.

A cache directory the user already gave JAX (``JAX_COMPILATION_CACHE_DIR`` or
``jax.config.update``) is kept. Every program is cached, however fast it compiled, unless
``JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS`` says otherwise. The cache is never pruned (delete the
directory to clear it); JAX's ``JAX_COMPILATION_CACHE_MAX_SIZE`` (bytes, needs the ``filelock``
package) bounds it and also locks it between processes.
"""

import os

from .compat import IncompatibleFiredrakeError, incompatibility_message

#: Values of DIMSWE_JAX_COMPILATION_CACHE that disable the persistent compilation cache.
CACHE_OFF = ("0", "off", "false", "no")


def compilation_cache_dir(environ=None):
    """Return the persistent compilation cache directory DIMSWE should use, or None for none.

    Pure function of the environment (see the module docstring), so it can be tested without JAX.

    Args:
        environ: mapping of environment variables (default os.environ).
    """
    environ = os.environ if environ is None else environ
    setting = environ.get("DIMSWE_JAX_COMPILATION_CACHE", "").strip()
    if setting.lower() in CACHE_OFF:
        return None
    if setting:
        return os.path.expanduser(setting)
    cache_home = environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache_home, "dimswe", "jax")


def configure_compilation_cache(jax, environ=None):
    """Point JAX's persistent compilation cache at compilation_cache_dir(), unless JAX has one.

    Returns the directory in use (the user's own, DIMSWE's, or None when disabled). Calling it
    again changes nothing: the directory is already set.

    Args:
        jax: the jax module.
        environ: mapping of environment variables (default os.environ).
    """
    environ = os.environ if environ is None else environ
    current = jax.config.jax_compilation_cache_dir
    if current:
        return current
    directory = compilation_cache_dir(environ)
    if directory is None:
        return None
    jax.config.update("jax_compilation_cache_dir", directory)
    if "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in environ:
        # JAX's default (1 s) skips almost all of DIMSWE's programs, which compile in 0.1-0.5 s
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    return directory


def import_jax():
    """Import JAX, enable float64, configure the compilation cache and return the jax module.

    Raises:
        IncompatibleFiredrakeError: if JAX is not installed, with the same explanation as the
            Firedrake/UFL check (analytic models are unaffected).
    """
    try:
        import jax
    except ImportError as error:
        raise IncompatibleFiredrakeError(incompatibility_message(["JAX is not installed"])) from error
    jax.config.update("jax_enable_x64", True)
    configure_compilation_cache(jax)
    return jax
