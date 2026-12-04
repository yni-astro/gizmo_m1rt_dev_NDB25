"""Shared helpers for the M1RT_ORDER2 test suite (build GIZMO, write ICs/parameter files, run, read snapshots).

Every test lives in its own directory (tests/m1rt/NN_name/run.py) and uses these helpers. Builds and run outputs go to
a work directory (default: tests/m1rt/_work, override with the environment variable M1RT_TEST_WORKDIR); figures and
a machine-readable summary of each test go to tests/m1rt/results/.
"""
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np

# ---------------------------------------------------------------------------------------------------------------
# physical constants (cgs). GIZMO's own constants (allvars.h) differ in the 4th-5th digit for some of these; the
# tests only depend on them at that level.
# ---------------------------------------------------------------------------------------------------------------
C_LIGHT = 2.9979e10            # GIZMO's C_LIGHT_CGS
K_BOLTZMANN = 1.38066e-16      # GIZMO's BOLTZMANN_CGS
M_PROTON = 1.6726e-24          # GIZMO's PROTONMASS_CGS
A_RAD = 7.565733e-15           # radiation constant used by M1RT_ORDER2 (M1RT_A_RAD_CGS)

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.abspath(os.path.join(TESTS_DIR, "..", ".."))
WORK_DIR = os.environ.get("M1RT_TEST_WORKDIR", os.path.join(TESTS_DIR, "_work"))
RESULTS_DIR = os.path.join(TESTS_DIR, "results")
SYSTYPE = os.environ.get("M1RT_SYSTYPE", "Homebrew")
MPIRUN = os.environ.get("M1RT_MPIRUN", "mpirun")
if sys.platform == "darwin" and "FI_PROVIDER" not in os.environ:
    # Homebrew's MPICH (ch4:ofi) may pick a VPN tunnel interface and fail; the udp provider works on a single machine
    os.environ["FI_PROVIDER"] = "udp"


def log(msg):
    print("[m1rt-tests %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# ---------------------------------------------------------------------------------------------------------------
# building
# ---------------------------------------------------------------------------------------------------------------
GENERATED_FILES = ("GIZMO_config.h", "compile_time_info.c", "compile_time_info_hdf5.c")  # written by GIZMO's make


def build_gizmo(name, config_lines, jobs=8, force=False):
    """Build GIZMO with the given Config.sh lines in WORK_DIR/build/<name>. Returns the path of the executable.

    The source tree is copied (rsync) so that builds with different configurations do not interfere; the build is
    skipped if an executable built from an identical source tree and configuration exists."""
    bdir = os.path.join(WORK_DIR, "build", name)
    src = os.path.join(bdir, "src")
    os.makedirs(bdir, exist_ok=True)
    excludes = [".git", "tests", "docs", "*.o", "GIZMO"] + list(GENERATED_FILES)
    subprocess.run(["rsync", "-a", "--delete"] + sum([["--exclude", e] for e in excludes], []) +
                   [SOURCE_DIR + "/", src + "/"], check=True)
    config = "\n".join(config_lines) + "\n"
    stamp_file = os.path.join(bdir, "build_stamp.txt")
    # stamp = configuration + checksum of the source files
    import hashlib
    h = hashlib.md5()
    for root, dirs, files in os.walk(src):
        dirs.sort()
        for fn in sorted(files):
            if fn in GENERATED_FILES:  # written by make: hashing them would invalidate the stamp after each build
                continue
            if fn.endswith((".c", ".h")) or fn.startswith("Makefile"):
                with open(os.path.join(root, fn), "rb") as fsrc:
                    h.update(fn.encode()); h.update(fsrc.read())
    stamp = config + "\nSYSTYPE=%s\n" % SYSTYPE + h.hexdigest()
    exe = os.path.join(bdir, "GIZMO")
    if (not force) and os.path.exists(exe) and os.path.exists(stamp_file) and open(stamp_file).read() == stamp:
        return exe
    with open(os.path.join(src, "Config.sh"), "w") as f:
        f.write(config)
    log("building %s" % name)
    subprocess.run(["make", "clean"], cwd=src, capture_output=True)
    with open(os.path.join(bdir, "build.log"), "w") as flog:
        r = subprocess.run(["make", "-j%d" % jobs, 'SYSTYPE="%s"' % SYSTYPE], cwd=src, stdout=flog, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not os.path.exists(os.path.join(src, "GIZMO")):
        raise RuntimeError("build of %s failed: see %s" % (name, os.path.join(bdir, "build.log")))
    shutil.copy2(os.path.join(src, "GIZMO"), exe + ".new")
    os.replace(exe + ".new", exe)  # atomic: a run still using the previous executable is not affected
    with open(stamp_file, "w") as f:
        f.write(stamp)
    return exe


# ---------------------------------------------------------------------------------------------------------------
# parameter files
# ---------------------------------------------------------------------------------------------------------------
BASE_PARAMS = {
    "InitCondFile": "ic", "OutputDir": "output", "ICFormat": 3, "SnapFormat": 3,
    "RestartFile": "restart", "SnapshotFileBase": "snapshot",
    "OutputListOn": 0, "OutputListFilename": "output_times.txt",
    "NumFilesPerSnapshot": 1, "NumFilesWrittenInParallel": 1,
    "TimeOfFirstSnapshot": 0, "TimeBetSnapshot": 1, "TimeLimitCPU": 1e7, "CpuTimeBetRestartFile": 1e7,
    "MaxMemSize": 2000, "PartAllocFactor": 5, "BufferSize": 100,
    "TimeBegin": 0, "TimeMax": 1, "MaxSizeTimestep": 1e30, "MinSizeTimestep": 0,
    "UnitLength_in_cm": 1, "UnitMass_in_g": 1, "UnitVelocity_in_cm_per_s": 1, "UnitMagneticField_in_gauss": 1,
    "GravityConstantInternal": 0, "ComovingIntegrationOn": 0, "BoxSize": 1,
    "Omega_Matter": 0, "Omega_Lambda": 0, "Omega_Baryon": 0, "HubbleParam": 1,
    "InitGasTemp": 0, "MinGasTemp": 0, "DesNumNgb": 32, "MaxHsml": 1e30, "MinGasHsmlFractional": 0,
    "TreeRebuild_ActiveFraction": 0.005,
    "Softening_Type0": 0.001, "Softening_Type1": 0, "Softening_Type2": 0, "Softening_Type3": 0,
    "Softening_Type4": 0, "Softening_Type5": 0,
    "M1RT_Kappa_Absorption": 0, "M1RT_Kappa_Scattering": 0,
}


def write_params(path, overrides):
    p = dict(BASE_PARAMS)
    p.update(overrides)
    with open(path, "w") as f:
        for k, v in p.items():
            f.write("%-40s %s\n" % (k, repr(v) if isinstance(v, float) else v))
    return p


# ---------------------------------------------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------------------------------------------
LOG_EVERY = int(os.environ.get("M1RT_LOG_EVERY", "1000"))
_LOG_ALERT = re.compile(rb"rror|RROR|arning|ARNING|nan|NaN|bort|ndrun|ailed|AILED")


def copy_gizmo_log(stream, flog, every=LOG_EVERY, tail=20):
    """Copy GIZMO's stdout (a binary stream) to flog, thinning out the per-timestep reports.

    GIZMO prints a report on every timestep (sync-point line, time-bin table, domain/tree messages), about 1 kB per
    step: more than 10 GB for the 1D shock runs with ~1e7 steps. Written are: all output before the first timestep;
    the report of every `every`-th step; every report containing an error/warning keyword, together with the `tail`
    reports before it; and the last report with the `tail` reports before it (end of the run or crash). every <= 1
    (environment variable M1RT_LOG_EVERY) writes everything."""
    if every <= 1:
        shutil.copyfileobj(stream, flog)
        return
    flog.write(b"[m1rt-tests: only every %d-th timestep report of GIZMO is logged (M1RT_LOG_EVERY), plus the last "
               b"ones and those with error/warning keywords]\n" % every)
    nstep, block, alert = 0, [], False
    skipped, nskip = collections.deque(maxlen=tail), 0  # reports skipped since the last written one

    def write_block(with_context):
        nonlocal nskip
        if with_context and nskip:
            if nskip > len(skipped):
                flog.write(b"[m1rt-tests: %d timestep reports not logged]\n" % (nskip - len(skipped)))
            for b in skipped:
                flog.writelines(b)
        flog.writelines(block)
        skipped.clear()
        nskip = 0

    for line in stream:
        if line.startswith(b"Sync-Point"):
            if nstep == 0 or alert or (nstep - 1) % every == 0:
                write_block(alert)
            else:
                skipped.append(block)
                nskip += 1
            nstep, block, alert = nstep + 1, [], False
        block.append(line)
        if not alert and _LOG_ALERT.search(line):
            alert = True
    write_block(True)
    flog.flush()


def run_gizmo(exe, run_dir, params, nproc=1, ic_writer=None, output_times=None, force=False):
    """Run GIZMO in run_dir with the given parameter overrides. ic_writer(path_without_ext) writes the ICs.
    Skips the run if run_dir/DONE exists and force=False."""
    os.makedirs(run_dir, exist_ok=True)
    done = os.path.join(run_dir, "DONE")
    if os.path.exists(done) and not force:
        return
    for d in ["output"]:
        if os.path.isdir(os.path.join(run_dir, d)):
            shutil.rmtree(os.path.join(run_dir, d))
    if ic_writer is not None:
        ic_writer(os.path.join(run_dir, "ic"))
    if output_times is not None:
        np.savetxt(os.path.join(run_dir, "output_times.txt"), np.asarray(output_times), fmt="%.10e")
        params = dict(params)
        params.update({"OutputListOn": 1, "OutputListFilename": "output_times.txt"})
    write_params(os.path.join(run_dir, "params.txt"), params)
    cmd = [MPIRUN, "-np", str(nproc), exe, "params.txt"] if nproc > 1 or MPIRUN else [exe, "params.txt"]
    log("running %s (np=%d)" % (run_dir, nproc))
    t0 = time.time()
    with open(os.path.join(run_dir, "gizmo.log"), "wb") as flog:
        proc = subprocess.Popen(cmd, cwd=run_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            copy_gizmo_log(proc.stdout, flog)
        except BaseException:  # e.g. Ctrl-C: do not leave GIZMO running
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
        returncode = proc.wait()
    if returncode != 0:
        if "Simulation ends." in open(os.path.join(run_dir, "gizmo.log"), errors="replace").read():
            log("  WARNING: non-zero exit code after a normal end of the run (MPI_Finalize problem?) -- accepted")
        else:
            raise RuntimeError("GIZMO failed in %s (see gizmo.log)" % run_dir)
    with open(done, "w") as f:
        f.write("wallclock %.1f s\n" % (time.time() - t0))
    log("  done in %.1f s" % (time.time() - t0))


# ---------------------------------------------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------------------------------------------
def write_ic(path_without_ext, pos, vel, mass, u, E=None, F=None, ids=None):
    """Write a GIZMO HDF5 IC file. E (PhotonEnergy) and F (PhotonFluxDensity, shape (N,3)) are the PHYSICAL radiation
    energy density and flux (code units), as read by M1RT_ORDER2 with READ_RT_FROM_IC."""
    n = len(mass)
    pos = np.asarray(pos, dtype=np.float64).reshape(n, 3)
    vel = np.asarray(vel, dtype=np.float64).reshape(n, 3)
    if ids is None:
        ids = np.arange(1, n + 1)
    with h5py.File(path_without_ext + ".hdf5", "w") as f:
        h = f.create_group("Header")
        npart = np.array([n, 0, 0, 0, 0, 0])
        h.attrs["NumPart_ThisFile"] = npart
        h.attrs["NumPart_Total"] = npart
        h.attrs["NumPart_Total_HighWord"] = 0 * npart
        h.attrs["MassTable"] = np.zeros(6)
        h.attrs["Time"] = 0.0
        h.attrs["Redshift"] = 0.0
        h.attrs["NumFilesPerSnapshot"] = 1
        h.attrs["Flag_DoublePrecision"] = 1
        p = f.create_group("PartType0")
        p.create_dataset("Coordinates", data=pos)
        p.create_dataset("Velocities", data=vel)
        p.create_dataset("ParticleIDs", data=np.asarray(ids, dtype=np.uint64))
        p.create_dataset("Masses", data=np.asarray(mass, dtype=np.float64) * np.ones(n))
        p.create_dataset("InternalEnergy", data=np.asarray(u, dtype=np.float64) * np.ones(n))
        if E is not None:
            p.create_dataset("PhotonEnergy", data=np.asarray(E, dtype=np.float64) * np.ones(n))
        if F is not None:
            p.create_dataset("PhotonFluxDensity", data=np.asarray(F, dtype=np.float64).reshape(n, 3))


def read_snapshot(fname, fields=("Coordinates", "Velocities", "Masses", "Density", "InternalEnergy",
                                 "PhotonEnergy", "PhotonFluxDensity", "ParticleIDs")):
    out = {}
    with h5py.File(fname, "r") as f:
        out["Time"] = f["Header"].attrs["Time"]
        out["header"] = dict(f["Header"].attrs)
        g = f["PartType0"]
        for k in fields:
            if k in g:
                out[k] = g[k][()]
    return out


def snapshot_list(run_dir):
    d = os.path.join(run_dir, "output")
    return sorted([os.path.join(d, x) for x in os.listdir(d) if x.startswith("snapshot_") and x.endswith(".hdf5")])


def gas_temperature(u, mu, gamma):
    return u * mu * (gamma - 1.0) * M_PROTON / K_BOLTZMANN


# ---------------------------------------------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------------------------------------------
def save_result(test_name, checks, extra=None):
    """checks: list of dicts {name, value, threshold, passed, comment}. Writes results/<test_name>.json"""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    passed = all(c["passed"] for c in checks)
    res = {"test": test_name, "passed": passed, "checks": checks, "extra": extra or {},
           "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(RESULTS_DIR, test_name + ".json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    for c in checks:
        log("  %-55s %-12.4g (threshold %s)  %s" % (c["name"], c["value"], c["threshold"], "PASS" if c["passed"] else "FAIL"))
    log("%s: %s" % (test_name, "PASSED" if passed else "FAILED"))
    return passed


def check(name, value, threshold, mode="<", comment=""):
    ok = (value < threshold) if mode == "<" else (value > threshold)
    return {"name": name, "value": float(value), "threshold": "%s %g" % (mode, threshold), "passed": bool(ok), "comment": comment}


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 11,
                         "axes.linewidth": 1.0, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True, "figure.dpi": 150, "savefig.dpi": 200,
                         "legend.frameon": False})
    return plt


def common_args(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--np", type=int, default=int(os.environ.get("M1RT_NP", "4")), help="MPI tasks for the larger runs")
    ap.add_argument("--force", action="store_true", help="re-run even if outputs exist")
    ap.add_argument("--rebuild", action="store_true", help="force rebuilding the executables")
    ap.add_argument("--analyze-only", action="store_true", help="only analyze existing outputs")
    ap.add_argument("--build-only", action="store_true",
                    help="only build the executables (e.g. on a cluster login node before submitting the runs)")
    return ap.parse_args(argv)
