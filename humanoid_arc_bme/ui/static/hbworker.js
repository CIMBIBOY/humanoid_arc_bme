// Clock of the simulator page's heartbeat: a dedicated worker's timer is not throttled like a background tab's main thread.
setInterval(() => postMessage(0), 100);
