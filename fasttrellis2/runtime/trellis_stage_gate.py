"""Schedule continuations on one CoreX default stream, using host threads for CPU work."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from queue import Empty, Queue
import threading

from greenlet import getcurrent, greenlet


class StageGate:
    def __init__(self, depth):
        self.events = Queue()
        self.cpu_pool = ThreadPoolExecutor(max_workers=depth, thread_name_prefix='trellis-host')
        self.current_item = ContextVar('trellis_current_item', default=None)
        self.owner = None
        self.active = 0

    def host_call(self, fn, *args):
        task = getcurrent()
        if not self.active or threading.get_ident() != self.owner or task.parent is None:
            return fn(*args)
        future = self.cpu_pool.submit(fn, *args)
        future.add_done_callback(lambda _: self.events.put(task))
        task.parent.switch()
        return future.result()

    def checkpoint(self, *_):
        if self.active and threading.get_ident() == self.owner and not self.events.empty():
            task = getcurrent()
            if task.parent is not None:
                # Resume this generation before admitting a new generation.
                self.events.put(task)
                task.parent.switch()

    def run(self, resident):
        self.owner = threading.get_ident()
        try:
            # Every continuation enters with inference mode already enabled.
            # Nested inference guards therefore restore the same thread state.
            with resident.model.torch.inference_mode():
                assert resident.model.torch.cuda.current_stream() == resident.model.torch.cuda.default_stream()
                while self.active or not resident.stopping.is_set() or not resident.queue.empty():
                    try:
                        task = self.events.get_nowait()
                    except Empty:
                        if self.active < resident.stage_workers and resident.stage_slots.acquire(blocking=False):
                            try:
                                item = resident.queue.get_nowait()
                            except Empty:
                                resident.stage_slots.release()
                            else:
                                with resident.lock:
                                    resident.active += 1
                                self.active += 1
                                task = greenlet(lambda item=item: resident._prepare_and_export(item))
                                self._switch(resident, task)
                                continue
                        try:
                            task = self.events.get(timeout=.02)
                        except Empty:
                            continue
                    self._switch(resident, task)
        finally:
            self.cpu_pool.shutdown(wait=True)
            self.owner = None

    def _switch(self, resident, task):
        resident.gpu_active = 1
        try:
            task.switch()
        finally:
            resident.gpu_active = 0
            if task.dead:
                self.active -= 1

