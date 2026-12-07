"""Cooperative interruption at committed training/evaluation boundaries."""
import signal
_requested=False
class TrainingInterrupted(RuntimeError):
    pass
def install():
    def request(signum, frame):
        global _requested
        _requested=True
    signal.signal(signal.SIGUSR1,request)
    signal.signal(signal.SIGTERM,request)
def requested():
    return _requested
def check():
    if _requested:
        raise TrainingInterrupted("Scheduler requested checkpoint and resume")
