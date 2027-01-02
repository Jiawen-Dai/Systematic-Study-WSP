"""Run the open-compute writer in a private Linux root with one optional GPU."""
import ctypes
import errno
import os
from pathlib import Path
import resource
import selectors
import signal
import subprocess
import sys
import tempfile
import time


CONDA = Path(os.environ.get("WSP_SANDBOX_ENV", Path.home() / ".venvs/wsp")).expanduser().resolve()
WALL_SECONDS = 900
OUTPUT_BYTES = 256 * 1024
LINUX_PYTHON = "/usr/bin/python3"


def mount(*args):
    subprocess.run(["/usr/bin/mount", "--no-mtab", *map(str, args)], check=True)


def bind(root, source, dest, *, readonly=True, device=False):
    source = Path(source)
    target = root / dest.lstrip("/")
    if source.is_dir():
        target.mkdir(parents=True, exist_ok=True)
    else:
        if not source.exists():
            raise FileNotFoundError(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    # A non-recursive bind never pulls submounts from the operator's machine.
    mount("--bind", source, target)
    flags = ["remount", "bind", "nosuid", "ro" if readonly else "rw"]
    if not device:
        flags.append("nodev")
    mount("-o", ",".join(flags), target)


def gpu_uuid():
    for f in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        fields = dict(line.split(":", 1) for line in f.read_text().splitlines() if ":" in line)
        if fields.get("Device Minor", "").strip() == "0":
            identifier = fields["GPU UUID"].strip()
            if identifier.startswith("GPU-"):
                return identifier, f.parent.name
    raise RuntimeError("Cannot identify the GPU associated with /dev/nvidia0.")


def drop_privileges(libc, seccomp):
    def prctl(option, arg):
        if libc.prctl(option, arg, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl failed")

    # Pin no_new_privs and prevent uid 0 in the user namespace from acquiring
    # capabilities again across exec. Drop the bounding set and all current caps.
    prctl(38, 1)
    prctl(28, 15)  # SECBIT_NOROOT, NO_SETUID_FIXUP and their locks.
    for cap in range(64):
        if libc.prctl(24, cap, 0, 0, 0) != 0 and ctypes.get_errno() != errno.EINVAL:
            raise OSError(ctypes.get_errno(), "Could not drop bounding capability")
    header = (ctypes.c_uint32 * 2)(0x20080522, 0)
    cap_data = (ctypes.c_uint32 * 6)()
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    capset = seccomp.seccomp_syscall_resolve_name(b"capset")
    if capset < 0 or libc.syscall(capset, ctypes.byref(header), ctypes.byref(cap_data)) != 0:
        raise OSError(ctypes.get_errno(), "capset failed")

    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = seccomp.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("Could not allocate seccomp filter")
    try:
        # The process needs array math and CUDA ioctls. It does not need
        # external networking, process tracing, privileged mount APIs or new namespaces.
        denied = """
            mount umount2 pivot_root chroot unshare setns open_tree move_mount
            fsopen fsconfig fsmount fspick mount_setattr ptrace process_vm_readv
            process_vm_writev pidfd_getfd open_by_handle_at name_to_handle_at
            bpf perf_event_open keyctl add_key request_key userfaultfd io_uring_setup
            setpgid setsid kexec_load init_module finit_module delete_module
        """.split()
        for name in denied:
            num = seccomp.seccomp_syscall_resolve_name(name.encode())
            if num >= 0 and seccomp.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, num, 0) < 0:
                raise RuntimeError("Could not configure seccomp rule: " + name)

        class Comparison(ctypes.Structure):
            _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int),
                        ("value", ctypes.c_uint64), ("value2", ctypes.c_uint64)]

        seccomp.seccomp_rule_add_array.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
            ctypes.POINTER(Comparison),
        ]
        # CUDA uses Unix-domain sockets. The net namespace isolates abstract
        # addresses and the private filesystem isolates pathname sockets.
        for name in (b"socket", b"socketpair"):
            non_unix = Comparison(0, 1, 1, 0)  # SCMP_CMP_NE, AF_UNIX
            num = seccomp.seccomp_syscall_resolve_name(name)
            if seccomp.seccomp_rule_add_array(ctx, 0x50000 | errno.EPERM, num, 1, ctypes.byref(non_unix)) < 0:
                raise RuntimeError("Could not constrain socket families")
        for flag in (0x00000080, 0x00020000, 0x02000000, 0x04000000,
                     0x08000000, 0x10000000, 0x20000000, 0x40000000):
            comparison = Comparison(0, 7, flag, flag)  # masked equality
            num = seccomp.seccomp_syscall_resolve_name(b"clone")
            if seccomp.seccomp_rule_add_array(ctx, 0x50000 | errno.EPERM, num, 1, ctypes.byref(comparison)) < 0:
                raise RuntimeError("Could not constrain clone")
        # libc falls back to clone for normal worker threads.
        clone3 = seccomp.seccomp_syscall_resolve_name(b"clone3")
        if clone3 >= 0 and seccomp.seccomp_rule_add(ctx, 0x50000 | errno.ENOSYS, clone3, 0) < 0:
            raise RuntimeError("Could not constrain clone3")
        if seccomp.seccomp_load(ctx) < 0:
            raise RuntimeError("Could not activate seccomp")
    finally:
        seccomp.seccomp_release(ctx)


def enter(work, data, root, gpu, train=None):
    if os.getpid() != 1 or os.geteuid() != 0:
        raise RuntimeError("Private PID and mapped-root user namespaces are required")
    libc = ctypes.CDLL(None, use_errno=True)
    seccomp = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    device_id, pci_id = gpu_uuid() if gpu else ("", "")
    mount("--make-rprivate", "/")
    mount("-t", "tmpfs", "-o", "size=1G,mode=755,nodev,nosuid", "tmpfs", root)
    for d in ("dev/shm", "tmp", "proc", "etc", "opt"):
        (root / d).mkdir(parents=True, exist_ok=True)
    os.chmod(root / "tmp", 0o1777)
    os.chmod(root / "dev/shm", 0o1777)
    # Some managed hosts disallow fresh procfs mounts in user namespaces.
    # Expose only CPU/memory facts and this writer's maps; never the host's
    # process tree, fd directory, root links or sysctl tree.
    for name in ("cpuinfo", "meminfo", "self/maps", "self/status"):
        bind(root, (Path("/proc") / name).resolve(strict=True), "/proc/" + name)
    (root / "proc/self/exe").symlink_to("/opt/wsp-env/bin/python")
    if gpu:
        bind(root, "/proc/self/ns/pid", "/proc/self/ns/pid")
        (root / "proc/1").symlink_to("self")
        # libcuda gives worker threads display names via /proc/self/task/TID/comm.
        # Store these non-computational labels in the private tmpfs instead of
        # mounting the host process tree. TIDs start at 1 in this fresh namespace.
        tasks = root / "proc/self/task"
        tasks.mkdir()
        for tid in range(1, 4097):
            (tasks / str(tid)).mkdir()
        for path in ("/proc/devices", "/proc/driver/nvidia/params", "/proc/driver/nvidia/version",
                     "/proc/driver/nvidia/gpus/" + pci_id, "/sys/module/nvidia_uvm/initstate",
                     "/sys/devices/system/memory/block_size_bytes", "/sys/bus/pci/devices/" + pci_id):
            if Path(path).exists():
                bind(root, Path(path).resolve(strict=True), path)
    bind(root, CONDA, "/opt/wsp-env")
    bind(root, "/usr/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu")
    (root / "lib").symlink_to("usr/lib")
    (root / "lib64").mkdir()
    (root / "lib64/ld-linux-x86-64.so.2").symlink_to("/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2")
    prefix = root / str(CONDA).lstrip("/")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.symlink_to("/opt/wsp-env")
    for d in ("cpu", "node"):
        path = "/sys/devices/system/" + d
        if Path(path).is_dir():
            bind(root, path, path)
    for name in ["null", "zero", "urandom", "random"] + (["nvidia0", "nvidiactl", "nvidia-uvm"] if gpu else []):
        bind(root, "/dev/" + name, "/dev/" + name, readonly=False, device=True)
    if gpu and Path("/dev/nvidia-uvm-tools").exists():
        bind(root, "/dev/nvidia-uvm-tools", "/dev/nvidia-uvm-tools", readonly=False, device=True)
    bind(root, data, "/data")
    if train is not None:
        bind(root, train, "/train")
    bind(root, work, "/work", readonly=False)
    os.chroot(root)
    os.chdir("/work")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 1024**3, 4 * 1024**3))
    os.umask(0o077)
    drop_privileges(libc, seccomp)
    environment = {
        "HOME": "/tmp", "TMPDIR": "/tmp", "PATH": "/opt/wsp-env/bin", "LD_LIBRARY_PATH": "/usr/lib/x86_64-linux-gnu",
        "LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "4", "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4", "CUDA_VISIBLE_DEVICES": device_id, "CUDA_CACHE_PATH": "/tmp/cuda-cache",
        "XDG_CACHE_HOME": "/tmp/cache", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }
    # Isolated interpreter ignores user startup and Python-related environment.
    # Add only the explicitly sandboxed workspace for importing inference.py.
    boot = ("import sys; sys.path.append('/work'); "
            "exec(compile(sys.stdin.buffer.read(), '<writer>', 'exec'), "
            "{'__name__':'__main__','__file__':'<writer>'})")
    os.execve("/opt/wsp-env/bin/python", ["python", "-IB", "-c", boot], environment)


def execute(work: Path, data: Path, code: str, *, gpu=True, train=None):
    """Run code with /work writable and the supplied data directories read-only."""
    work, data = Path(work), Path(data)
    if work.is_symlink() or data.is_symlink() or not work.is_dir() or not data.is_dir():
        raise ValueError("Expected real prepared directories")
    work, data = work.resolve(strict=True), data.resolve(strict=True)
    if work == data or work in data.parents or data in work.parents:
        raise ValueError("Workspace and dataset must be disjoint")
    if train is not None:
        train = Path(train)
        if train.is_symlink() or not train.is_dir():
            raise ValueError("Expected a real training split directory")
        train = train.resolve(strict=True)
        if (work == train or work in train.parents or train in work.parents
                or {p.name for p in train.iterdir()} != {"tokens.npy", "train.txt"}
                or any(p.is_symlink() or not p.is_file() for p in train.iterdir())):
            raise ValueError("Unexpected training mount")
    if len(code.encode()) > 256 * 1024:
        raise ValueError("Code exceeds 256 KiB")
    with tempfile.TemporaryDirectory(prefix="wsp-root-") as tmp, tempfile.TemporaryFile() as source:
        source.write(code.encode())
        source.seek(0)
        command = ["/usr/bin/unshare", "--user", "--map-root-user", "--mount", "--pid", "--fork",
                   "--kill-child=KILL", "--ipc", "--uts", "--net", LINUX_PYTHON, "-ISB",
                   str(Path(__file__).resolve()), str(work), str(data), tmp, "gpu" if gpu else "cpu"]
        if train is not None:
            command.append(str(train))
        proc = subprocess.Popen(command, stdin=source, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                cwd="/", env={"PATH": "/usr/bin:/bin", "LANG": "C"}, start_new_session=True)
        output = bytearray()
        deadline = time.monotonic() + WALL_SECONDS
        try:
            with proc.stdout, selectors.DefaultSelector() as sel:
                sel.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not sel.select(remaining):
                        return 124, bytes(output) + b"\nWriter call exceeded its time limit."
                    block = os.read(proc.stdout.fileno(), 64 * 1024)
                    if not block:
                        break
                    output.extend(block)
                    if len(output) > OUTPUT_BYTES:
                        return 125, bytes(output[:OUTPUT_BYTES]) + b"\nWriter output limit exceeded."
                return proc.wait(timeout=max(0.01, deadline - time.monotonic())), bytes(output)
        except subprocess.TimeoutExpired:
            return 124, bytes(output) + b"\nWriter call exceeded its time limit."
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


if __name__ == "__main__":
    enter(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] == "gpu",
          Path(sys.argv[5]) if len(sys.argv) == 6 else None)
