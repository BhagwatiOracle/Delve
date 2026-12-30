import asyncio
import os
import signal
import uuid
from pathlib import Path

from .safety import SECRET_ENV, is_secret


def docker_argv(root: Path, command: str, name: str, image: str) -> list[str]:
    '''It only prepares the complete Docker command'''
    
    argv = ["docker", "run", "--rm", "--name", name, "--network", "none",
            "--memory", "1g", "--cpus", "2", "--pids-limit", "256",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
            "-v", f"{root}:/work", "-w", "/work"]
    if (root / ".git").is_dir():
        argv += ["-v", f"{root / '.git'}:/work/.git:ro"]  # no planting git hooks
    for folder, _, files in os.walk(root):
        for f in files:
            rel = (Path(folder) / f).relative_to(root)
            if is_secret(rel) and not (root / rel).is_symlink():
                argv += ["-v", f"/dev/null:/work/{rel.as_posix()}:ro"]  # hide file secret contents inside docker container
    return argv + [image, "sh", "-c", command]


async def run(root: Path, command: str, timeout: float, sandbox: bool, image: str) -> str:
    name = f"harness-{uuid.uuid4().hex[:12]}"
    options = dict(stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, start_new_session=True)
    if sandbox:
        proc = await asyncio.create_subprocess_exec(*docker_argv(root, command, name, image), **options)
    else:
        env = {k: v for k, v in os.environ.items() if not k.endswith(SECRET_ENV)}
        proc = await asyncio.create_subprocess_shell(command, cwd=root, env=env, **options)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        os.killpg(proc.pid, signal.SIGKILL)
        if sandbox:  # killing the client does not stop the container
            killer = await asyncio.create_subprocess_exec(
                "docker", "kill", name, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            await killer.wait()
        await proc.wait()
        raise
    return f"exit code {proc.returncode}\n{out.decode(errors='replace')}"
