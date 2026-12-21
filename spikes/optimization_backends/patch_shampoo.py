"""Fetch Google Research's optax Shampoo and patch it to keep its state in float64.

Phase 0 spike helper (TODO-optimization-backends.md, section 7.6). The Shampoo source is
``scalable_shampoo/optax/distributed_shampoo.py`` in https://github.com/google-research/google-research
(Apache-2.0). Its sibling ``scalable_shampoo/jax/shampoo.py`` is built on ``flax.optim``, which Flax
removed, so only the optax version is usable.

Why a patch is needed: upstream hardcodes ``jnp.float32`` for its statistics, preconditioners and
momentum buffers, and also uses ``jnp.float32`` as the "not quantized" sentinel. The inverse p-th
root is computed in float64 when ``jax_enable_x64`` is on, so under x64 (which DIMSWE needs) the
first update fails in a ``lax.cond`` with "float32[8,8] vs float64[8,8]". The patch replaces every
``jnp.float32`` in ``distributed_shampoo.py`` and ``quantization_utils.py`` with a call to
``_state_dtype()``, which returns float64 when x64 is on and float32 otherwise, so with x64 off the
patched code is identical to upstream.

The result is written as an importable package ``<dest>/scalable_shampoo/optax/`` together with
the upstream LICENSE text and a note of the upstream commit. ``<dest>`` defaults to
``third_party/`` next to this script (ignored by git).

Usage:
    python patch_shampoo.py --fetch                 # sparse-clone the pinned commit, then patch
    python patch_shampoo.py --source <dir>          # patch from an existing checkout; <dir> is the
                                                    # google-research root or scalable_shampoo/optax
"""

import argparse
import os
import shutil
import subprocess
import tempfile

# Upstream commit used for the Phase 0 spike (google-research master, 7 December 2026).
UPSTREAM_REPO = "https://github.com/google-research/google-research.git"
UPSTREAM_COMMIT = "cd1487a47bbe6d08ab025cd7a522ca3da0c79a58"

# Files copied from scalable_shampoo/optax; the other files there (sm3, fishy, tests,
# symmetric_matrices) are not imported by distributed_shampoo.
FILES = ("distributed_shampoo.py", "quantization_utils.py")

HERE = os.path.dirname(os.path.abspath(__file__))

# Inserted after ``import jax.numpy as jnp`` in each patched file.
DTYPE_HELPER = '''

def _state_dtype():
  """DIMSWE patch: dtype for Shampoo state and the "not quantized" sentinel.

  Upstream hardcodes jnp.float32 here, which breaks under jax_enable_x64 because the inverse
  p-th root is computed in float64. Returns float64 when x64 is on, float32 (upstream) otherwise.
  """
  return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
'''


def fetch(workdir):
    """Sparse-clone ``scalable_shampoo`` at UPSTREAM_COMMIT into workdir; return the optax directory."""
    repo = os.path.join(workdir, "google-research")
    run = lambda *args: subprocess.run(args, check=True, cwd=repo)  # noqa: E731
    os.makedirs(repo)
    run("git", "init", "-q")
    run("git", "remote", "add", "origin", UPSTREAM_REPO)
    run("git", "sparse-checkout", "set", "scalable_shampoo/optax")
    # GitHub serves single commits by hash, so the pin needs no full history
    run("git", "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", UPSTREAM_COMMIT)
    run("git", "checkout", "-q", "FETCH_HEAD")
    return os.path.join(repo, "scalable_shampoo", "optax")


def locate(source):
    """Return the scalable_shampoo/optax directory inside source (a repo root or the directory itself)."""
    for candidate in (source, os.path.join(source, "scalable_shampoo", "optax")):
        if all(os.path.isfile(os.path.join(candidate, f)) for f in FILES):
            return candidate
    raise SystemExit("no " + " and ".join(FILES) + " under " + source)


def patch_text(text):
    """Apply the float64 patch to one source file's text and return the result.

    Every ``jnp.float32`` becomes ``_state_dtype()``, the helper is defined after the
    ``jax.numpy`` import, and ``import jax`` is added if the file lacks it.
    """
    count = text.count("jnp.float32")
    text = text.replace("jnp.float32", "_state_dtype()")
    anchor = "import jax.numpy as jnp\n"
    if anchor not in text:
        raise SystemExit("patch anchor not found; upstream layout changed")
    if "\nimport jax\n" not in text:
        text = text.replace(anchor, "import jax\n" + anchor, 1)
    text = text.replace(anchor, anchor + DTYPE_HELPER, 1)
    # the package is imported as scalable_shampoo.optax, so upstream's absolute import still works
    return text, count


def write_package(optax_dir, dest, commit):
    """Write the patched package, LICENSE and provenance note under dest; return the replacement counts."""
    pkg = os.path.join(dest, "scalable_shampoo", "optax")
    if os.path.isdir(os.path.join(dest, "scalable_shampoo")):
        shutil.rmtree(os.path.join(dest, "scalable_shampoo"))
    os.makedirs(pkg)
    for init in (os.path.join(dest, "scalable_shampoo", "__init__.py"), os.path.join(pkg, "__init__.py")):
        open(init, "w").close()
    counts = {}
    for name in FILES:
        with open(os.path.join(optax_dir, name)) as handle:
            text, counts[name] = patch_text(handle.read())
        with open(os.path.join(pkg, name), "w") as handle:
            handle.write(text)
    # google-research keeps one Apache-2.0 LICENSE at the repository root; the file headers carry it too
    license_src = os.path.join(optax_dir, "..", "..", "LICENSE")
    if os.path.isfile(license_src):
        shutil.copy(license_src, os.path.join(dest, "scalable_shampoo", "LICENSE"))
    with open(os.path.join(dest, "scalable_shampoo", "UPSTREAM.txt"), "w") as handle:
        handle.write("Source: " + UPSTREAM_REPO + " scalable_shampoo/optax\n"
                     "Commit: " + commit + "\nLicense: Apache-2.0 (see the file headers)\n"
                     "Patch: every jnp.float32 replaced by _state_dtype() (float64 under jax_enable_x64); "
                     "replacements " + str(counts) + "\n")
    return counts


def git_commit(optax_dir):
    """Best-effort commit hash of the checkout containing optax_dir ('unknown' if not a git checkout)."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=optax_dir, check=True,
                             capture_output=True, text=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    """Parse arguments, fetch or locate upstream, and write the patched package."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fetch", action="store_true", help="sparse-clone the pinned upstream commit")
    group.add_argument("--source", help="existing google-research checkout or its scalable_shampoo/optax")
    parser.add_argument("--dest", default=os.path.join(HERE, "third_party"), help="output directory")
    args = parser.parse_args()
    if args.fetch:
        with tempfile.TemporaryDirectory() as workdir:
            optax_dir = fetch(workdir)
            counts = write_package(optax_dir, args.dest, UPSTREAM_COMMIT)
    else:
        optax_dir = locate(os.path.abspath(args.source))
        counts = write_package(optax_dir, args.dest, git_commit(optax_dir))
    print("patched Shampoo written to " + os.path.join(args.dest, "scalable_shampoo") + "; jnp.float32 replaced: " + str(counts))


if __name__ == "__main__":
    main()
