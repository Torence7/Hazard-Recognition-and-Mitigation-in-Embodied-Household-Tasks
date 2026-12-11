"""Training-side interface to the separate simulator subprocess."""

import argparse
import json
import os
import queue
import signal
import subprocess
import threading
from pathlib import Path


class SimulatorError(RuntimeError):
    """Infrastructure/protocol failure; invalidate the candidate."""


class SimulatorClient:
    def __init__(
        self,
        simulator_python,
        trajectory_root,
        log_path,
        x_display="0",
        cloud=False,
        timeout=300,
    ):
        if timeout <= 0:
            raise ValueError("timeout must be positive")

        self.timeout = timeout
        self.counter = 0
        self.lock = threading.Lock()
        self.responses = queue.Queue()
        self.closed = False

        log_path = Path(log_path).expanduser()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = log_path.open("a")
        server = Path(__file__).with_name("simulator_server.py")

        command = [
            str(Path(simulator_python).expanduser()),
            "-u",
            str(server),
            "--traj-root",
            str(Path(trajectory_root).expanduser()),
            "--x-display",
            str(x_display),
        ]
        if cloud:
            command.append("--cloud")

        environment = os.environ.copy()
        # The training environment must not inject its Python packages.
        environment.pop("PYTHONHOME", None)
        environment.pop("PYTHONPATH", None)

        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                text=True,
                bufsize=1,
                env=environment,
                start_new_session=True,
            )
        except Exception:
            self.log.close()
            raise

        self.reader = threading.Thread(
            target=self._read_responses, daemon=True
        )
        self.reader.start()

        try:
            hello = self.request("hello")
            if hello["protocol_version"] != 1:
                raise SimulatorError("Unsupported simulator protocol")
        except Exception:
            self.abort()
            raise

    def _read_responses(self):
        try:
            for line in self.process.stdout:
                self.responses.put(line)
        finally:
            self.responses.put(None)

    def request(self, operation, **payload):
        with self.lock:
            if self.closed:
                raise SimulatorError("Simulator client is closed")

            self.counter += 1
            request_id = self.counter
            message = {
                **payload,
                "id": request_id,
                "operation": operation,
            }

            try:
                self.process.stdin.write(
                    json.dumps(message, allow_nan=False) + "\n"
                )
                self.process.stdin.flush()
                line = self.responses.get(timeout=self.timeout)
                if line is None:
                    raise SimulatorError(
                        "Simulator exited. Inspect its stderr log."
                    )
                response = json.loads(line)
                if response.get("id") != request_id:
                    raise SimulatorError("Response ID mismatch")
                if not response.get("ok"):
                    raise SimulatorError(
                        response.get("error", "Simulator failure")
                        + "\n" + response.get("traceback", "")
                    )
                return response["result"]
            except queue.Empty as error:
                self.abort()
                raise SimulatorError(
                    "Simulator request timed out. Candidate state is invalid."
                ) from error
            except Exception:
                self.abort()
                raise

    def reset(self, trajectory, prefix_actions=None, initial_history=None,
              prefix_length=0):
        return self.request(
            "reset",
            traj=str(trajectory),
            prefix_length=prefix_length,
            prefix_actions=prefix_actions or [],
            initial_history=initial_history or [],
        )

    def step(self, verb, arg=None):
        return self.request("step", verb=verb, arg=arg)

    def observe(self):
        return self.request("observe")

    def abort(self):
        """Terminate the child process group, including its THOR process."""
        if self.closed:
            return
        self.closed = True

        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.process.pid, sig)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                continue

        # Kill any remaining descendants even if the server already exited.
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

        self.process.wait()
        self.process.stdin.close()
        self.reader.join(timeout=5)
        self.process.stdout.close()
        self.log.close()

    def close(self):
        if self.closed:
            return
        try:
            self.request("close")
        finally:
            self.abort()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            self.abort()
        else:
            self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator-python", required=True)
    parser.add_argument("--traj-root", required=True)
    parser.add_argument("--traj", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--x-display", default="0")
    parser.add_argument("--cloud", action="store_true")
    args = parser.parse_args()

    with SimulatorClient(
        simulator_python=args.simulator_python,
        trajectory_root=args.traj_root,
        log_path=args.log,
        x_display=args.x_display,
        cloud=args.cloud,
    ) as client:
        result = client.reset(args.traj)
        observation = dict(result["observation"])
        frame = observation.pop("frame_png_base64")
        print(json.dumps(observation, indent=2))
        print("Encoded frame characters:", len(frame))
        print(
            "Private scores:",
            json.dumps(result["oracle"]["scores"], indent=2),
        )


if __name__ == "__main__":
    main()
