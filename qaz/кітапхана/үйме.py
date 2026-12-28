"""үйме: басымдық кезегі (heap)."""
import heapq as _heapq


def қос(үйме, элемент):
    _heapq.heappush(үйме, элемент)


def ал(үйме):
    return _heapq.heappop(үйме)


def үймеле(тізім):
    _heapq.heapify(тізім)
