"""Client for the ig_sim.py server pool: evaluate plan files on seeds across N servers (python3, numpy only).
    pool = Pool(["/path/ig_runs/srv0", ...]);  res = pool.map([(plan_path, layout, seeds, kwargs), ...])"""
import json, os, time, uuid, threading, queue
from pathlib import Path

class Pool:
    def __init__(self, dirs):
        self.dirs = [Path(d) for d in dirs]

    def _one(self, d, req, timeout=1800):
        rid = req["id"]
        (d / "req").mkdir(parents=True, exist_ok=True)
        tmp = d / "req" / (rid + ".tmp")
        tmp.write_text(json.dumps(req))
        os.rename(tmp, d / "req" / (rid + ".json"))
        f = d / "res" / (rid + ".json")
        t0 = time.time()
        while not f.exists():
            time.sleep(0.3)
            if time.time() - t0 > timeout:
                return {"id": rid, "error": "timeout"}
        time.sleep(0.05)
        r = json.loads(f.read_text())
        f.unlink()
        return r

    def map(self, jobs):
        """jobs: list of dicts {plan, layout, seeds, pose, stop_t, hold}; returns results in order. Jobs are spread over the servers."""
        q = queue.Queue()
        for i, j in enumerate(jobs):
            q.put((i, j))
        out = [None] * len(jobs)

        def worker(d):
            while True:
                try:
                    i, j = q.get_nowait()
                except queue.Empty:
                    return
                req = dict(j)
                req["id"] = uuid.uuid4().hex[:12]
                out[i] = self._one(d, req)
        th = [threading.Thread(target=worker, args=(d,)) for d in self.dirs]
        for t in th:
            t.start()
        for t in th:
            t.join()
        return out


class EnvPool:
    """Servers with fixed roles: run({server_dir: [job, ...]}) -> {server_dir: [result, ...]} (each server's jobs sequentially, servers in parallel)."""
    def __init__(self):
        self.p = Pool([])

    def run(self, by_server):
        out = {d: [None] * len(js) for d, js in by_server.items()}

        def worker(d, js):
            for i, j in enumerate(js):
                req = dict(j); req["id"] = uuid.uuid4().hex[:12]
                out[d][i] = self.p._one(Path(d), req)
        th = [threading.Thread(target=worker, args=(d, js)) for d, js in by_server.items()]
        for t in th: t.start()
        for t in th: t.join()
        return out
