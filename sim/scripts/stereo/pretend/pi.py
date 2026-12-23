"""Makes this computer enough of a Raspberry Pi for Picamera2 to run on it as
it is, over the libcamera that build.sh made.  To be imported before it."""
import os
import sys
import types


class Heap:
    """Memory to have pictures put in, which on a Pi comes out of /dev/dma_heap."""
    isValid = True

    def alloc(self, name, size):
        from picamera2.dma_heap import UniqueFD
        fd = os.memfd_create(name)
        os.ftruncate(fd, size)
        return UniqueFD(fd)

    def close(self):
        pass


class Screen:
    """Its pixel formats, by name.  Nothing is shown on it."""

    def __getattr__(self, name):
        return name


sys.modules.setdefault("kms", types.SimpleNamespace(PixelFormats=Screen()))
import picamera2.allocators.dmaallocator as dma          # noqa: E402

dma.DmaHeap = Heap
dma.fcntl = types.SimpleNamespace(ioctl=lambda *a: 0)          # nothing here has a cache of its own to be kept in step with
